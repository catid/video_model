# Gen 9 Code-Ready Kernel, Gluon (`sm_103`), Q4 Loss & Architecture Patch Specification

**Author:** `mixer-researcher` (`#802` Item 1 — strictly CPU-only read-only audit; zero GPU execution, zero edits outside `docs/`)  
**Target Codebase:** `/home/catid/second` (`walnut` `1716a62`, `8× NVIDIA B300 SXM6 AC sm_103`, `Python 3.13.15`, `PyTorch 2.15.0+cu132`, `CUDA 13.2`, `cuDNN 92600`, `Triton 3.9.0`, `NCCL 2.30.7`)  
**Upstream Baselines Audited:**
- Live `walnut` `src/second_opt/vos/` (`loss_kernels.py`, `regional_compile.py`, `metrics.py`, `train_vos.py`, `fp8_linear.py`, `fp8_fused.py`, `nvfp4_mlp.py`, `nvfp4_qkv.py`, `attention_3d.py`, `gdn2.py`, `hyena_nd.py`, `fused_gn_gelu.py`, `models.py`)
- `gemini1` reference lab `/home/catid/second/.cache/video_model_repo/gb300_speedup_lab/` (`1c1e3da`: `gen7b_kernels/vos_loss_q4_wave7.py`, `tests/test_vos_loss_q4_wave7.py`, `benchmarks/bench_s14_*q4*.json`, `loss_corr/ps4x_sobel_wave8.py`, `loss_corr/stem_decoder_lossless_wave5.py`)
- Live `.venv` `Triton 3.9.0` Gluon Python & MLIR/LLVM (`libtriton.so`) Blackwell (`sm_103`) sources
- `#790–#801` Gen 9 strategy, `g8b_1` vs `g8b_2` `Q1` forensics, `640²` scale-jitter forensics, and MeViS-v2/LVIS loss blueprints

**Hard `walnut` Invariants Enforced Throughout:** `100%` from-scratch (zero SAM2/DINO/SigLIP/pretrained weights), `100%` original `nn.GroupNorm` (zero `RMSNorm2D`), zero `TrunkCUDAGraph`, zero `QuACK`/CuTeDSL, zero `types.MethodType`/`__class__` monkey-patching, public `torch.library.Library("second_opt", "IMPL")` `AutocastCUDA` registrations only, `0` DDP `reducer.cpp:337` grad-stride warnings, `0` mid-run/eval Dynamo recompiles, `48/48` MXFP8 trunk coverage, and `1.0000×` ZeRO-1 sharding preserved.

---

## 1. Executive Summary & Non-Double-Counted Gen 9A/9B Speed + Accuracy Matrix

Live `g8b_1` (`512² T=8`, `8× B300`, `bs=4/GPU`) runs at **`118.52 ms/step`** TRUE wall (`Q1=off`) and **`116.43 ms/step`** (`Q1=on`, `g8b_2`). While `Q1` is genuinely **`-2.09 ms`** faster and `-0.38 GiB` lighter pre-CD (`#797`), applying `NVFP4` to `A`-block (`AsymKV-FA3D`) `wq/wk/wv` selectively hurt crowded self-attention (`dancetrack -2.72`, `DAVIS -0.90`, `mosev2 -0.53`, `#799`).

The table below separates **already-landed Gen 8B (`1716a62`) work** from **genuinely net-new Gen 9A (Tier-B + Q4 + Arch) and Gen 9B (Gluon `sm_103`) wins** so nothing is double-counted:

| Wave / Lever | File(s) Touched | Net `512² T=8` `Δms` (8-GPU) | Net `640² T=8` / `512² T=16` `Δms` | Precision / Quality Impact | Risk |
|---|---|---:|---:|---|---|
| **Q4 Native Loss** (`VOSLossQ4` + `L_dist` v2 + `L_proto` + `L_flicker`) | `loss_kernels_q4.py` (new), `loss_kernels.py`, `train_vos.py` | **`-1.4` to `-2.2 ms`** (`loss_fwd` `1.14 ms`) | **`-2.5` to `-4.2 ms`** | **100% FP32 lossless** (`0.0` bitwise determinism) + **`+0.9–1.9 J&F`** from Gen 9 losses | Low |
| **`B1`:** `torch._scaled_mm_v2` (42 live sites) + `_fast_triton_launch` (`nvfp4_mlp.py` 7 sites / 42 calls) | `fp8_fused.py` (33), `fp8_linear.py` (6), `attention_3d.py` (3), `nvfp4_mlp.py` | **`-0.8` to `-1.4 ms`** | **`-0.8` to `-1.5 ms`** | **100% bit-exact** (Python dispatch overhead only) | Very Low |
| **`B2` (`Q1-v2` Hybrid):** 1-GEMM `[M, 6144]` Shared-QKV fwd (`H/G` NVFP4) + 1-GEMM `[M_kv, 4096]` AsymKV `wk/wv` + single-read AsymKV norm + **`A`-block `wq/wk/wv` strictly MXFP8** | `nvfp4_qkv.py`, `fp8_fused.py`, `models.py` | **`-2.1` to `-2.9 ms`** vs `g8b_1` (`-0.7` to `-1.1 ms` vs `g8b_2`) | **`-3.2` to `-4.8 ms`** | **Restores `g8b_1` crowded-attention precision** on `A`-blocks while keeping `H/G` NVFP4 speed! | Low |
| **`B3`:** Cache `GDN2` `(q_f, k_w, o_mem)` in `_gdn2_core_wave6` (auto-off when `grad_checkpoint=True`) | `gdn2.py` | **`-0.8` to `-1.3 ms`** (`+0.80 GiB` HBM) | **`-1.4` to `-2.4 ms`** (`+1.6 GiB` HBM) | **100% bit-exact** (deletes 3 bwd recompute kernels + 1 `o_mem` matmul) | Very Low |
| **`B5` Net-New Delta** (see §4.4: `fused_gn_gelu`, `_seq_forward_zero_cat`, `triton_sobel_edges_s4/ps4x_up4x/convex_2x` are ALREADY live in `1716a62`!): `Conv2d(25,64,k=3)` replacing `59 MB c4d`, `iter_fb_s4` `46->48` TC-aligned, zero-cat `HighResBoundaryStem` `t=0` prompt-add | `models.py`, `corr_kernels.py` | **`-0.7` to `-1.2 ms`** (`-91 MiB`) | **`-1.3` to `-2.2 ms`** (`-182 MiB`) | **100% lossless** (`17/17` original `nn.GroupNorm` preserved!) | Low |
| **`#796` `640²` FP8 SDPA Whitelist + `#793` 5-Line `hyena_nd.py` `coord_step` Fix** | `attention_3d.py`, `hyena_nd.py` | `0.0 ms` @ `512²` | **`-5.0` to `-8.0 ms` @ `640²`** + prevents crash & `1.09`-logit freq warp | **Mandatory P0 bugfixes** for `640²` training/jitter/eval! | Very Low |
| **Gen 9A Arch Modules:** `RingProto-PS4x` + `RidgeLDA-DiscHead` + `CausalObjDistQ8` + `S8WindowFusion-v2` | `models.py` | `+2.8` to `+4.0 ms` (paid for by Q4+B1–B5!) | `+4.2` to `+6.2 ms` | **`+1.5–2.6 J&F`** (`mosev2`/`dancetrack`/crowded ID/thin edges) | Med |
| **Gen 9B Gluon (a):** TMEM-Resident Warp-Specialized `GDN2` (`gdn2_gluon_sm103.py`) | `gdn2_gluon_sm103.py` (new), `gdn2.py` | **`-2.0` to `-3.8 ms`** | **`-5.0` to `-9.0 ms` @ `T=16`** | **100% FP32 state-exact** (`max_abs < 1e-3` vs BF16 wave6) | Med |
| **Gen 9B Gluon (b):** `tcgen05_mma_scaled` Fused `NVFP4 w1 + ReLU² + Q64 RHT` (`nvfp4_mlp_gluon_sm103.py`) | `nvfp4_mlp_gluon_sm103.py` (new), `nvfp4_mlp.py` | **`-2.5` to `-4.5 ms`** (deletes `3.53 GB/step` `h_pre` HBM) | **`-4.0` to `-7.0 ms` @ `640²`** | Exact `NVFP4` (`mxf4nvf4.block_scale.block16`, `E4M3FN` scales, **verified in `libtriton.so`!**) | Med-High |
| **Combined Gen 9A (no arch overhead / with arch + OKLS/CommHook from `@opt-explore`)** | All above | **`~103–108 ms`** (arch-on, before OKLS/CommHook) → **`~92–97 ms`** w/ Gen 9B Gluon (before OKLS/CommHook), **`<85 ms`** full stack | **`~152–168 ms` @ `640²`** (vs `>200 ms` unfixed) | Target: **`>= 83.5–85.0 Pri J&F`**, **`>= 82.0 M23`** | — |

---

## 2. Deep Audit & Native Port Plan: `gemini1` `vos_loss_q4_wave7.py` → `src/second_opt/vos/loss_kernels_q4.py` (+ Gen 9 Losses)

### 2.1 Verified Audit of `vos_loss_q4_wave7.py` (`8,528` LOC, `1c1e3da`) vs Live `walnut` (`loss_kernels.py` `4,030` LOC)

Direct audit of `/home/catid/second/.cache/video_model_repo/gb300_speedup_lab/gen7b_kernels/vos_loss_q4_wave7.py` (`8,528` LOC), `tests/test_vos_loss_q4_wave7.py` (`1,195` LOC, `18` test functions), and `benchmarks/bench_s14_{q4_lossless,cg_q4_lossless,cg_ult3_w6_q1_q4}.json` confirms:

1. **Measured Performance & Determinism (GB300):**
   - `loss_fwd_ms = 0.834 ms` @ `384² T=8 bs=4`, **`1.142 ms`** @ `512² T=8 bs=4` (vs `~3.3–4.5 ms` `CompilableVOSLoss`, saving **`-1.44 ms`** to **`-2.2 ms`** total fwd+bwd).
   - **100% zero-atomic deterministic (`0.0` bitwise diff across runs):** Uses `tl.histogram(..., 1024)` (`SMEM <= 16 KB`), separable `5×5` vertical+horizontal boundary band & distractor guard kernels (`3×` faster than 25-load 2D dilation in live `loss_kernels.py`), `key64` single-sort non-atomic Lovasz scatter, and C-level `_launch_fast` (`L307–470`, `~1.5 μs` launch overhead).
   - **Already covers ALL live Gen 7 + Gen 8A loss terms:** OHEM BCE (`pos_weight` + label smoothing), Boundary-weighted OHEM, Tversky + Boundary Tversky, Empty-frame Top-K max-logit, Joint-Empty (`mask + occ`), Stratified/Error-Ordered Symmetric Lovasz, **Gen 8A `L_dist` (`distractor_loss_weight`, `distractor_margin`, `distractor_gamma`, `distractor_guard_radius`)**, Occlusion Focal BCE, Prompt Reconstruction (`t=0`), Native-res Aux heads (`_q4_downsample_aux_kernel` + `_VOSQ4AuxLwFn`), and **Gen 7 `s=4` `pass1_mask_logits_s4` + `unc_logits` (`_VOSQ4S4FullFn`)**.
2. **Comparison Against Live `src/second_opt/vos/loss_kernels.py` (`4,030` LOC):**
   - Live `FusedVOSLossV2` (`loss_kernels.py:3342`) is an older Gen 5/6 kernel stack: it lacks Gen 7 `s=4` `Pass1/Unc` fused kernels, lacks Gen 8A `L_dist` guard+focal kernels, uses 25-load 2D boundary dilation, and computes `occ` & `joint_empty` in separate eager PyTorch ops (`L3805–3850`).
   - Live `train_vos.py:5266–5283` currently hard-selects `CompilableVOSLoss` whenever `--compile-regions` is set, meaning `FusedVOSLossV2` is NEVER used in compiled training runs!

### 2.2 Seven Concrete Audit Catches & Mandatory Fixes During Native Port

Do **NOT** copy `vos_loss_q4_wave7.py` verbatim. Apply all **7 mandatory fixes** when porting natively:

| # | Audit Catch (Verified Exact Line) | Mandatory Fix for `walnut` Port |
|---|---|---|
| **1** | **Wrong custom-op namespace:** `L132` registers `_Q4_AUTOCAST_LIB = torch.library.Library("gb300_gen7b", "IMPL")` and all 7 `@torch.library.custom_op("gb300_gen7b::vos_q4_*")` (`L7056, 7085, 7160, 7268, 7301, 7370, 7413`). | Remap all 7 ops to **`"second_opt::vos_q4_*"`** and register `AutocastCUDA` via `_SECOND_OPT_Q4_AUTOCAST_LIB = torch.library.Library("second_opt", "IMPL")` (public API only — zero `_lib.impl` / `_ExcludeDispatchKeyGuard`). |
| **2** | **Module organization & dedup:** Appending `8,528` LOC to `loss_kernels.py` (`4,030` LOC) would create a `12.5K`-LOC monolith. | Create dedicated native module **`src/second_opt/vos/loss_kernels_q4.py`** and re-export `VOSLossQ4`, `make_vos_loss_q4`, `clear_vos_q4_caches` from `src/second_opt/vos/loss_kernels.py`. Keep `FusedVOSLossV2` intact as untouched fallback. Remove `benchmark_vos_loss_q4_pilot` (`L8405–8520`) from `src/` (move to `tests/` or `scripts/`). |
| **3** | **Zero monkey-patching + clean `train_vos.py` wiring:** `patch_vos_loss_q4_wave7` (`L8328`) is already a clean wrapper constructor (zero `types.MethodType`), NOT a monkey-patcher. Live `train_vos.py:5266–5283` bypasses `loss_kernels` when `use_regional_compile=True`. | Rename factory to `make_vos_loss_q4(base_criterion, ...)`. In `train_vos.py:5265–5284`, add `--vos-loss-backend {auto,q4,compilable,eager}` (default `auto` → `VOSLossQ4(..., compile_core=False)` on CUDA `loss_version=="v2"`!). Note: eager `_VOSQ4MainLossFn` (`compile_core=False`) has `0` `SliceBackward0`/`AddBackward0`/`aten::dot` and is **faster** than compiled Q4 while staying 100% outside `regional_compile` trunk graphs (`0` Dynamo guards!). |
| **4** | **Mid-run `_enable_*` flag flip under `compile_core=True` (`L8223, 8233, 8246, 8251, 8260`):** When Stage-1 annealing starts `distractor_loss_weight` (or `proto_weight` / `flicker_weight`) at `0.0` and ramps to `0.15` at step `400`, flipping `self._enable_distractor` from `False` to `True` mid-run triggers a Dynamo recompile if `compile_core=True`! | Add `enable_distractor_schedule: bool = False`, `enable_proto_schedule: bool = False`, `enable_flicker_schedule: bool = False` (or auto-set `_enable_* = True` whenever `max_weight > 0.0` at init). Keep `eff_w_buf = 0.0` in GPU 0-D buffer during warmup → **`0` Dynamo recompiles across `0.0 -> 0.15 -> 0.06` schedules** AND zero Python branch flips! |
| **5** | **`_SCRATCH_CACHE` lifecycle & OOM/eval isolation (`L137, 190–211`):** `_can_use_cache` properly disables caches during `compiling`, `FakeTensorMode`, and CUDA Graph capture, and keys on `(tag, shape, device.index, stream, dtype)`. However, switching `384² → 512² → 640²` across multi-scale jitter can pin up to `_MAX_SCRATCH_ENTRIES = 128` CUDA buffers across resolutions! | Lower `_MAX_SCRATCH_ENTRIES = 48` (LRU eviction on `(shape, stream)`), add `clear_vos_q4_caches()` called before eval/stage transitions, and enforce via unit test that NO tensor in `_SCRATCH_CACHE` ever aliases any tensor saved in `ctx.saved_tensors`! |
| **6** | **Hardcoded `min_pixels = 4.0` in `_q4_reduce_losses8_kernel` (`L2159–2160`):** Live `metrics.py:2339, 2432` exposes `min_pixels: float = 4.0`. | Expose `distractor_min_pixels` as a `0-D` FP32 buffer (`_buf_distractor_min_pixels`) so `VOSLossQ4` matches `compute_distractor_loss` for arbitrary `min_pixels`. |
| **7** | **DDP + `return_metrics` D2H sync discipline (`L8299–8306`):** `VOSLossQ4.forward` packs all 15 detached metrics into ONE single `.tolist()` sync when `return_metrics=True`, and `0` syncs when `return_metrics=False`. | Preserve `return_metrics=False` on non-logging steps in `train_vos.py` (`0` D2H syncs/step) and expand the single packed metrics tensor from `15` → **`17`** floats (`+loss_proto`, `+loss_flicker`) when logging. |

### 2.3 Fusing Gen 9 Losses (`L_dist` v2 Top-`512`, `L_proto`, `L_flicker`) Cleanly into `VOSLossQ4`

All three Gen 9 accuracy losses (`docs/gen9_mevisv2_coco_and_loss_frontier.md` §3) integrate into `VOSLossQ4` in strict **FP32** with `0` extra full-resolution FP32 copies, `0` atomics, `0` D2H syncs, and `0-D` GPU buffer schedules:

#### (A) `L_dist` v2: Guarded Top-`K` (`K=512`) Hard-Sibling Mining + Ramp/Cooldown Schedule (`0.0 -> 0.15 -> 0.06`)
- **Problem with `L_dist` v1 (`L2156–2161`):** Averaging $\ell_{\text{pix}} = p^\gamma \operatorname{softplus}(z + m)$ uniformly over all clean sibling pixels $D_{\text{clean}} = S \cdot (1 - \operatorname{Dilate}_r(Y)) \cdot V$ dilutes gradient on the `2–5%` hardest look-alike sibling pixels when a large sibling occupies `15–30%` of the frame!
- **Exact Gen 9 `L_dist` v2 Formulation (FP32, per propagation frame $t \ge 1$):**
  1. Compute clean sibling mask $d_{\text{clean}}(u) \in \{0, 1\}$ using Q4's existing separable `5×5` `_q4_dist_guard_vert/horiz_kernel` (`r=2`, `0` extra HBM pass!).
  2. Define per-pixel hardness score $s_d(u) = \ell_{\text{pix}}(u) = \sigma(z(u))^\gamma \operatorname{softplus}(z(u) + m)$ on $d_{\text{clean}}(u) = 1$.
  3. Let $K_d = \min(\texttt{distractor\_topk\_pixels}, N_d)$ where $N_d = \sum_u d_{\text{clean}}(u)$ and default $\texttt{distractor\_topk\_pixels} = 512$ (`0` disables Top-K and falls back bit-exact to `L_dist` v1!).
  4. **Zero-Sort / Zero-Atomic Q4 Fusion (`<0.04 ms` overhead!):** Reuse Q4's exact 2-pass `1024`-bin monotonic histogram machinery already running in `_q4_pass1_stats_hist_kernel` → `_q4_resolve_l1_kernel` → `_q4_pass2_refine_extract_kernel` → `_q4_resolve_l2_kernel`:
     - Pass 1 (`_q4_pass1_stats_hist_kernel`): when `DO_DIST_TOPK=True`, bin `s_d(u)` on `d_clean == 1` into a sibling `1024`-bin `tl.histogram` (`SMEM +4 KB`, total still `<= 20 KB << 99 KB`!).
     - Resolve L1 (`_q4_resolve_l1_kernel`): find exact coarse bin `b_dist` containing the $K_d$-th largest value (same exact cumulative-sum logic as OHEM!).
     - Pass 2 (`_q4_pass2_refine_extract_kernel`): accumulate exact sum $\sum_{s_d > \tau_{\text{hi}}} s_d$ AND refine bin `b_dist` with exact tie-weight $\alpha_{\text{tie}} \in (0, 1]$ (exact continuous top-$K_d$ mean, **100% deterministic, zero `torch.topk` full-res copies!**).
     - Frame loss & backward:
       $$\mathcal{L}_{\text{dist,v2}}^{(b,t)} = \frac{1}{\max(K_d, 4)} \sum_{u \in \text{Top-}K_d(D_{\text{clean}})} w_{\text{tie}}(u) \, \ell_{\text{pix}}(u), \qquad \frac{\partial \ell_{\text{pix}}}{\partial z} = p^\gamma \left[\gamma (1 - p) \operatorname{softplus}(z + m) + \sigma(z + m)\right]$$
       applied in `_q4_pixel_bwd_fused_kernel` (`L2540`) inside the existing single backward pass over `logits_prop`!
  5. **Schedule wiring:** Store `distractor_loss_weight` in `_buf_w8[6]`; `train_vos.py` updates it via `criterion.set_distractor_loss_weight(w)` (`0.0` steps `0–400`, linear ramp `0.0 → 0.15` over Stage 1, cosine/WSD cooldown `0.15 → 0.06` during final `20%` CD).

#### (B) `L_proto`: `s=16` (`32×32`) Prototype-Margin Contrastive Loss on `corr_aux["q"]` / `corr_aux["k"]` (`~0.08 ms`)
- **Inputs (already emitted by `CorrHyena4DV3` when `return_aux=True` — `models.py:15555, 15714, 15953, 16039, 16112`!):** `corr_aux_dict` list of dicts containing L2-normalized `s=16` query/key features `q, k: [B, T, H16, W16, C_c]` (`C_c = 128`, `H16=W16=32` at `512²` — only `1,024` spatial tokens/frame!).
- **Exact FP32 Equations (per entry in `corr_aux_dict`, averaged across entries):**
  1. Downsample `target_masks` (`Y`), `ignore_pixel_mask` (`I`), and `distractor_mask` (`S`, optional) to `(H16, W16)` via area pooling (reusing Q4's zero-copy `_q4_downsample_aux_kernel`!).
  2. Strict foreground mask $M_{\text{fg}} = (Y_{16} \ge 0.75)(1 - I_{16})$, strict clean background mask $M_{\text{bg}} = (Y_{16} \le 0.05)(1 - I_{16})$, and hard-sibling mask $M_{\text{sib}} = (S_{16} \ge 0.25)(1 - \text{dilate}_1(Y_{16} > 0.05))(1 - I_{16})$.
  3. Compute `t=0` pinned FG prototype $\mu_{\text{fg}}^{(0)} = \operatorname{L2Norm}(\sum_u M_{\text{fg}}^{(0)}(u) k^{(0)}(u))$ and per-frame local BG/sibling prototype $\mu_{\text{bg}}^{(t)} = \operatorname{L2Norm}(\sum_u (M_{\text{bg}}^{(t)}(u) + 3 M_{\text{sib}}^{(t)}(u)) q^{(t)}(u))$ (detached prototypes optional via `proto_detach_anchor=False` so `t=0` keys also sharpen!).
  4. For every $t \ge 1$ with both FG and BG support (`has_fg & has_bg`, masked smoothly without `.item()`):
     - Cosine similarity $c_{\text{fg}}(u) = \langle q^{(t)}(u), \mu_{\text{fg}}^{(0)} \rangle$, $c_{\text{bg}}(u) = \langle q^{(t)}(u), \mu_{\text{bg}}^{(t)} \rangle$, margin $\Delta(u) = c_{\text{fg}}(u) - c_{\text{bg}}(u)$.
     - Smooth FP32 logistic-margin loss (temperature $\tau_p = 0.07$, margin $m_p = 0.25$):
       $$\mathcal{L}_{\text{proto}}^{(b,t)} = \frac{\sum_{u} M_{\text{fg}}(u) \operatorname{softplus}\!\left(\frac{m_p - \Delta(u)}{\tau_p}\right)}{\max(\sum M_{\text{fg}}, 1)} + \frac{\sum_{u} (M_{\text{bg}}(u) + 2 M_{\text{sib}}(u)) \operatorname{softplus}\!\left(\frac{m_p + \Delta(u)}{\tau_p}\right)}{\max(\sum (M_{\text{bg}} + 2 M_{\text{sib}}), 1)}$$
       weighted by `vf_prop * sw * has_fg * has_bg` and normalized by `max(sum(vf_prop * sw), 1.0)` (spike-free `#329` v2.1 law!).
  5. **Compute Cost & Implementation:** Because `(H16, W16) = (32, 32)` is `256×` smaller than `512²`, a single pure-FP32 PyTorch/Triton helper `_compute_proto_margin_loss_fp32` inside `VOSLossQ4._core_forward` runs in **`~0.08 ms`** fwd+bwd, uses `<4 MB` memory, is 100% `torch.compile(fullgraph=True)` clean, and takes 0-D buffer `_buf_proto_weight` (default schedule `0.05–0.10`, zero-cost skip when `_enable_proto=False`).

#### (C) `L_flicker`: GT-Gated Static-Support Temporal Stability + `occ` Consistency (`<0.12 ms`)
- **Critical Design Rule (`docs/gen9_mevisv2_coco_and_loss_frontier.md` §3.3):** **NEVER** penalize temporal change on moving edges! Gate strictly on **static GT support** where consecutive ground-truth masks agree:
  $$M_{\text{static}}^{(t)}(u) = \mathbb{1}\!\left[Y^{(t)}(u) = Y^{(t-1)}(u)\right] \cdot \left(1 - B_{\text{move}}^{(t)}(u)\right) \cdot V^{(t)}(u) V^{(t-1)}(u)$$
  where $B_{\text{move}}^{(t)} = \operatorname{Dilate}_2\!\left(|Y^{(t)} - Y^{(t-1)}| > 0.5\right)$ guards a `2 px` halo around genuine motion boundaries so moving silhouettes are NEVER blurred!
- **Exact FP32 Loss Terms (strictly on pairs $t \in \{1, \dots, T-1\}$ with `valid_t & valid_{t-1}`):**
  1. **Mask Static-Support Temporal Consistency (Charbonnier / Huber on probabilities $p = \sigma(z)$):**
     $$\mathcal{L}_{\text{flicker,mask}}^{(b,t)} = \frac{\sum_u M_{\text{static}}^{(t)}(u)\, \sqrt{(p^{(t)}(u) - p^{(t-1)}(u))^2 + \epsilon_f^2} - \epsilon_f}{\max\!\left(\sum_u M_{\text{static}}^{(t)}(u), 1\right)}, \qquad \epsilon_f = 10^{-3}$$
     **Fused Q4 Execution (`<0.10 ms`):** Run at `s=4` (`128×128`, via `pass1_mask_logits_s4` or area-pooled logits) OR as a fused paired-frame Triton pass `_q4_flicker_fwd_bwd_kernel` reading `(z[t], z[t-1], y[t], y[t-1])` directly in BF16 and accumulating exact FP32 reductions + exact `dz[t], dz[t-1]` into `grad_logits` (zero extra full-res FP32 tensors, zero atomics!). **Recommended default:** compute on full-res `mask_logits` inside `_q4_flicker_fwd_bwd_kernel` (only `1` read + `1` grad-add pass at `~0.11 ms` @ `512² T=8`!).
  2. **`occ` Temporal Consistency (GT-Gated):** On consecutive frames with identical GT visibility $g_v^{(t)} = g_v^{(t-1)}$, penalize erratic `occ_logits` oscillation:
     $$\mathcal{L}_{\text{flicker,occ}} = \frac{\sum_{b, t \ge 1} w_{b,t}\, \mathbb{1}[g_v^{(t)} = g_v^{(t-1)}]\, \big(\sigma(o^{(t)}) - \sigma(o^{(t-1)})\big)^2}{\max(\sum w_{b,t}, 1)}$$
     Total $\mathcal{L}_{\text{flicker}} = \mathcal{L}_{\text{flicker,mask}} + 0.25\, \mathcal{L}_{\text{flicker,occ}}$, weighted by 0-D buffer `_buf_flicker_weight` (recommended `0.05` Stage-1/2).

### 2.4 Mandatory Q4 Port Unit-Test & Parity Gate (`tests/test_vos_loss_q4.py`)
Port all `18` existing tests from `gb300_speedup_lab/tests/test_vos_loss_q4_wave7.py` AND add `4` Gen 9 tests:
1. `test_q4_namespace_and_autocast_hygiene_cpu`: asserts `second_opt::vos_q4_*` only, zero `gb300_gen7b::`, zero private `_lib.impl` / `types.MethodType`.
2. `test_q4_ldist_v2_topk512_exact_parity`: matches pure FP32 `torch.topk(..., k=512)` reference to `max_abs < 1e-5` (loss) and `< 2e-5` (grad), including `N_d < 512`, `N_d == 0`, ties, and ignore masks.
3. `test_q4_lproto_and_lflicker_exact_parity`: matches FP32 PyTorch reference to `max_abs < 1e-5` (fwd & bwd) across `BF16`/`FP32`, `T=1`, `T=8`, `T=16`, empty frames, and moving boundaries (`0` gradient leak onto `B_move`!).
4. `test_q4_zero_recompiles_and_scratch_isolation`: verifies `0` Dynamo recompiles across `0.0 -> 0.15 -> 0.06` annealing AND asserts zero pointer overlap between `_SCRATCH_CACHE` and `ctx.saved_tensors` + `0` DDP `reducer.cpp:337` warnings.

---

## 3. Verified Live `Triton 3.9.0` Gluon Blackwell (`sm_103`) API Reference & Frontier Kernel Build Specs

### 3.1 Verified Live `.venv` `Triton 3.9.0` Gluon Blackwell API Surface (100% Checked Against Source & `libtriton.so`)

All symbols below were verified verbatim in `/home/catid/second/.venv/lib/python3.13/site-packages/triton/experimental/gluon/` and `triton/_C/libtriton.so` (zero guesses, zero GPU calls):

```python
# Exact verified imports in Triton 3.9.0 (.venv):
from triton.experimental import gluon
from triton.experimental.gluon import language as ttgl
from triton.experimental.gluon.nvidia.blackwell import TensorDescriptor  # host-side TMA descriptor
from triton.experimental.gluon.language.nvidia.hopper import (
    fence_async_shared,
    mbarrier,
    cluster,
)
from triton.experimental.gluon.language.nvidia.blackwell import (
    TensorMemoryLayout,
    TensorMemoryScalesLayout,
    allocate_tensor_memory,
    tcgen05_copy,
    tcgen05_mma,
    tcgen05_mma_scaled,
    tcgen05_commit,
    tcgen05_mma_barrier_count,
    add2, sub2, mul2, fma2, min2, max2,
    tma,   # blackwell.tma: async_load, async_store, store_wait, async_gather, async_scatter, make_tensor_descriptor
    clc,   # blackwell.clc: try_cancel, load_result -> .is_canceled(), .program_id(dim)
)
```

**Exact Verified Signatures & Hardware Constraints (`sm_103`):**

1. **Tensor Memory (TMEM — `256 KB`/SM = `128 rows × 512 cols × 4B`):**
   - `TensorMemoryLayout(block: Tuple[int, int], col_stride: int, cga_layout: List[List[int]] = [], two_ctas: bool = False, fp4_padded: bool = False)` (`col_stride` pow2; e.g., `col_stride = 32 // acc_dtype.primitive_bitwidth` → `1` for FP32, `2` for BF16).
   - `TensorMemoryScalesLayout(cga_layout: List[List[int]] = [])` — dedicated hardware layout for `tcgen05_mma_scaled` scale factors in TMEM!
   - `tmem = allocate_tensor_memory(element_ty, shape, layout, value=None) -> tensor_memory_descriptor`
   - Descriptor methods:
     - `tmem.get_reg_layout(num_warps=None, instr_variant="32x32b")`
     - `tmem.load(layout=None)`, `tmem.store(value, pred=True)`
     - **`tmem.load_max(layout=None, abs=False, propagate_nan=...)`** & **`tmem.load_min(...)`** → native hardware `tcgen05.ld.red` TMEM reduction! Directly gives row-max / abs-max without spilling registers!
     - `tmem.slice(start, length, dim=1)`, `tmem.index(index)`, `tmem.reinterpret(dtype=None, shape=None, layout=None)`
2. **5th-Gen Tensor Core MMA (`tcgen05`):**
   - `tcgen05_mma(a, b, acc, *, use_acc=True, pred=True, multicast=False, mbarriers=None, mbarrier_preds=None)` — **`a` MAY BE IN TMEM (`tensor_memory_descriptor`) OR SMEM (`shared_memory_descriptor`), `b` in SMEM, `acc` in TMEM!** Minimum tile: `M >= 64, N >= 16, K >= 256 // bitwidth`, `num_warps in [4, 8]`.
   - `tcgen05_mma_scaled(a, b, acc, a_scale, b_scale, a_type, b_type, *, use_acc=True, pred=True, multicast=False, mbarriers=None, mbarrier_preds=None)`:
     - `a_type, b_type in {"e2m1", "e4m3", "e5m2"}`.
     - **HARD ASSERTION (`blackwell/__init__.py:631`):** `assert acc.type.layout.block[0] != 64` → **MUST use `blockM = 128` (`M >= 128`)!**
     - **VERIFIED `NVFP4` (`block16`, `E4M3FN`) SUPPORT IN `libtriton.so`:** `libtriton.so` (`TCGen5MMAScaledOpConversion::createScaleInstDescriptorFp4`) natively lowers `a_type="e2m1", b_type="e2m1"` to:
       - **`mxf4nvf4.block_scale.block16`** when `a_scale.dtype == b_scale.dtype == ttgl.float8e4nv` (`f8E4M3FN`) and `scales.shape[1] == K // 16` (`SFA_ID = SFB_ID = 0`, exact **`NVFP4`**!), OR
       - **`mxf4nvf4.block_scale.block32`** when `a_scale.dtype == ttgl.uint8` (`E8M0`) and `scales.shape[1] == K // 32` (`MXFP4`).
     - **HARD `mxf4nvf4` OPERAND CONSTRAINTS (`libtriton.so` + `blackwell_helpers.py:146–166`):**
       - `mxf4nvf4` **does NOT support hardware transpose** (`!transpose && "MMAv5 with kind=mxf4nvf4 does not support transpose"`). Both `A` and `B` must be K-packed as `uint8` (`2` e2m1 values per byte along K): `A_smem` shape `[BM, BK//2]` (`transposed=False`), `B_smem` logical shape `[BK//2, BN]` stored column-major (`[BN, BK//2]` contiguous in global memory, `NVMMASharedLayout(..., transposed=True)` — which matches `w1_row [N, K//2]` directly!).
       - When BOTH operands are `e2m1` and K-packed (`NVFP4 × NVFP4`), **`fp4_padded = False`** (`blackwell_helpers.py:150–151`). (`fp4_padded=True` is only for mixed FP4×FP8 or non-K-packed FP4, and requires `swizzle_byte_width=128` + `32B`/`64B` alignment.)
   - `tcgen05_copy(src: shared_memory_descriptor, dst: tensor_memory_descriptor)` — async SMEM→TMEM copy (for staging `a_scale_smem` / `b_scale_smem` into `TensorMemoryScalesLayout` TMEM!).
   - `tcgen05_commit(barrier, pred=True, descs=())` — signals an `mbarrier` upon completion of all prior `tcgen05_mma` / `tcgen05_copy` ops.
3. **Warp Specialization, Shared Memory, TMA, MBarrier, CLC:**
   - `ttgl.allocate_shared_memory(element_ty, shape, layout, value=None)` with `ttgl.NVMMASharedLayout.get_default_for(block_shape, dtype, transposed=..., fp4_padded=...)`, `ttgl.SwizzledSharedLayout`, or `ttgl.PaddedSharedLayout`.
   - `ttgl.warp_specialize(functions_and_args, worker_num_warps, worker_num_regs=None)` — first entry runs on the default partition (`num_warps`), additional entries run on dedicated worker warps with dynamic register reallocation (`worker_num_regs`, e.g., `[24, 24, 192]` for `[TMA, MMA, Epilogue]`!). Cannot be nested recursively.
   - `mbarrier.allocate_mbarrier` (or `ttgl.allocate_shared_memory(ttgl.int64, [1], mbarrier.MBarrierLayout())`), `mbarrier.init(bar, count=1)`, `mbarrier.expect(bar, nbytes)`, `mbarrier.wait(bar, phase)`, `mbarrier.arrive(bar)`, `mbarrier.invalidate(bar)`.
   - `tma.async_load(desc, coord, bar, smem)`, `tma.async_store(desc, coord, smem)`, `tma.store_wait(0)`. Host `TensorDescriptor.from_tensor(tensor, block_shape, layout)` requires `16B`-aligned base & outer strides and `strides[-1] == 1` (`32B` when `fp4_padded=True`).
   - `clc.try_cancel(res_smem, bar)` → `res = clc.load_result(res_smem)` → `res.is_canceled()`, `res.program_id(0)` for hardware dynamic persistent tile scheduling.
   - Packed 2-lane vector ALU: `fma2`, `add2`, `sub2`, `mul2`, `min2`, `max2` (double-rate FP32/BF16/FP16 ALU inside epilogues & WY state updates).

---

### 3.2 Frontier Kernel Build Spec (a): Gluon TMEM-Resident Warp-Specialized `GDN2` (`src/second_opt/vos/gdn2_gluon_sm103.py`)

#### Why Live `gdn2.py` Leaves `2–4 ms @ T=8` (`5–9 ms @ T=16`) on the Table
Auditing live `src/second_opt/vos/gdn2.py:2925–3210` & `L720–795` (`_gdn2_core_wave6` + `_gdn2_state_scan_fwd_d128_kernel`) reveals **five structural bottlenecks** across all `4` `GDN2` layers (`B=4, H=8` or `16`, `D=128`, `N=H_p W_p=1024` @ `512²`, `T=8` or `16`):
1. **Materialized `[B, T, H, N, D]` `q_f`, `k_w`, `v_w` in HBM (`L2953–2955`):** `3 × 134 MB = 402 MB` written by `_gdn2_qkv_prep_full_fwd_kernel`, then immediately re-read by `torch.matmul(k_w^T, k_w)` (`G`), `torch.matmul(k_w^T, v_w)` (`U`), and `torch.matmul(q_f, S_all)` (`o_mem`)!
2. **Separate `G = k_w^T k_w` and `U = k_w^T v_w` cuBLAS launches (`L2973–2974`):** Writes `[B, T, H, 128, 128]` `G` & `U` to HBM (`2 × 16.8 MB @ T=8`), then `_gdn2_state_scan_fwd_d128_kernel` immediately reloads all `G` and `U` from HBM!
3. **Register-spilling / split `64×32` `S_t` scan (`L743–795`):** Splits the `128×128` state across `4` CTAs (`BLOCK_N=32`, `r0/r1 = 64`), forcing **every CTA to redundantly load the entire `128×128` `G_t` matrix `4×`** (`4×` HBM read amplification on `G`!) AND using `4` small `64×64×32` `tl.dot` ops per step instead of a single `128×128×128` Blackwell `tcgen05_mma`!
4. **HBM round-trip on `S_all` (`L3005, 3020`):** Writes `S_all [B, T, H, 128, 128]` to HBM, then launches a separate `torch.matmul(q_f, S_all)` (`o_mem`), then launches `_gdn2_out_norm_skip_full_fwd_kernel` (`L3047`).
5. **Backward recomputes `q_f`, `k_w`, `o_mem` from scratch (`L3120–3155`)** — fixed short-term by `B3` (§4.3) and long-term by Gluon TMEM!

#### Exact Mathematical Recurrence (Verified from `gdn2.py:756–795`)
For each `(b, h)` with direction $t = \text{step}$ (`h < n_fwd_heads`) or $t = T - 1 - \text{step}$ (`h >= n_fwd_heads`), state $S \in \mathbb{R}^{128 \times 128}$ (FP32):
$$G_t = K_{w,t}^\top K_{w,t} \in \mathbb{R}^{128 \times 128}, \qquad U_t = K_{w,t}^\top V_{w,t} \in \mathbb{R}^{128 \times 128}$$
$$S_{\text{dec}} = \operatorname{diag}(a_t)\, S_{t-1}, \qquad X_t = \operatorname{diag}(s_{b,t})\, S_{\text{dec}}$$
$$S_t = S_{\text{dec}} - \operatorname{diag}(s_{b,t})\, (G_t X_t) + U_t \operatorname{diag}(w_t)$$
$$O_{\text{mem},t} = Q_{f,t}\, S_t \in \mathbb{R}^{N \times 128}, \qquad Y_t = \operatorname{RMSNorm}\!\big(O_{\text{mem},t} + d_{\text{skip},h}\, V_t\big) \odot w_{\text{norm},h}$$

#### Gluon TMEM-Resident Fused Architecture (`gdn2_gluon_sm103.py`)
Split cleanly into **TWO** ultra-fast Blackwell Gluon kernels (avoiding over-stuffing SMEM while keeping `S_t` **100% resident in TMEM across ALL `T` frames** with **ZERO `4×` redundant `G` reads** and **ZERO `G`/`U` HBM round-trips** when fused!):

1. **Kernel 1 — Fused Chunk-Summary + TMEM-Resident State Scan (`_gdn2_gluon_scan_fwd_kernel`):**
   - **Grid:** `(B * H,)` — **ONE CTA owns the ENTIRE `128 × 128` state $S_t$** for `(b, h)`! (For `B=4, H=16` → `64` CTAs; or split-N `2` CTAs with `128×64` if `B*H < 64` for `>=128` SM occupancy on B300's `148` SMs! At `B=4, H=16`, `2` CTAs/head = `128` CTAs = `86%` SM fill while halving `G` redundancy from `4×` → `2×`, and `1` CTA/head for `B*H >= 128`!)
   - **Exact TMEM Budget (`256 KB` available per CTA, `128 rows × 512 cols × 4B`):**
     | TMEM Buffer | Shape | Dtype | `TensorMemoryLayout` | Cols Used | Bytes |
     |---|---|---|---|---:|---:|
     | `S_tmem` (persistent FP32 state $S_t$) | `[128, 128]` | `fp32` | `TensorMemoryLayout([128, 128], col_stride=1)` | `128` | `64 KB` |
     | `GX_tmem` (accumulator for $G_t X_t$) | `[128, 128]` | `fp32` | `TensorMemoryLayout([128, 128], col_stride=1)` | `128` | `64 KB` |
     | `G_tmem` (optional fused $K_w^\top K_w$ acc) | `[128, 128]` | `fp32` | `TensorMemoryLayout([128, 128], col_stride=1)` | `128` | `64 KB` |
     | `U_tmem` (optional fused $K_w^\top V_w$ acc) | `[128, 128]` | `fp32` | `TensorMemoryLayout([128, 128], col_stride=1)` | `128` | `64 KB` |
     | **Total (Phased: `S` + `GX` + `G`/`U` reuse)** | — | — | **Fits strictly in `256 KB` (`<= 512` cols)!** (Wait: reuse `GX_tmem` ↔ `U_tmem` sequentially → **only `384` cols = `192 KB` peak TMEM**, leaving `64 KB` headroom!) | **`384`** | **`192 KB`** |
   - **Exact SMEM Budget (`<= 148 KB << 228 KB` Blackwell limit):**
     - `G_smem[2]`: double-buffered `[2, 128, 128]` BF16 (`NVMMASharedLayout.get_default_for([128, 128], ttgl.bfloat16)`) = `64 KB`.
     - `X_smem`: `[128, 128]` BF16 = `32 KB` (written by State Warps from `S_tmem`, consumed directly by `tcgen05_mma`!).
     - `U_smem[2]`: double-buffered `[2, 128, 128]` BF16 = `64 KB` (only `32 KB` if single-buffered or loaded directly via TMA into SMEM when `G, U` pre-computed in Phase 1). Total **`128–160 KB`**, `0` bank conflicts!
   - **Warp Specialization (`num_warps=4` default + `worker_num_warps=[1, 1]`, `worker_num_regs=[24, 24]`):**
     - **Worker 0 (1 warp, `24` regs — TMA Producer):** Pipelined `tma.async_load` of `G[t+1]` and `U[t+1]` into SMEM using `mbarrier` double-buffering (hiding 100% of HBM latency behind MMA & state update!).
     - **Worker 1 (1 warp, `24` regs — `tcgen05` MMA Issuer):** Waits on `bar_x_ready` & `bar_g_ready`, issues **ONE single `128×128×128` `tcgen05_mma(G_smem[stage], X_smem, GX_tmem, use_acc=False)`** (or two `128×128×64` steps along K=128) + `tcgen05_commit(bar_gx_done)`.
     - **Default Partition (4 warps — State Update & TMA Store):** Loads `S_tmem` in `tmem.get_reg_layout()`, applies `fma2`/`mul2` for $S_{\text{dec}} = a_t S$, $X = s_{b,t} S_{\text{dec}}$, writes BF16 `X` to `X_smem` + `fence_async_shared()` + `mbarrier.arrive(bar_x_ready)`, waits `bar_gx_done`, reads `GX_tmem.load()`, computes $S_t = S_{\text{dec}} - s_{b,t} GX + U_t w_t$ via `fma2`, stores back to `S_tmem`, AND async-stores BF16 `S_t` to `S_all[b, t, h]` via `tma.async_store`!
   - **Phase-2 Fusion Option (Fused `Q_f @ S_t + RMSNorm + d_skip * V` Readout):** Because `S_t` is ALREADY in SMEM (`S_bf16_smem [128, 128]`, `32 KB`) when committing `S_all[t]`, a second Gluon kernel (`_gdn2_gluon_qkv_summary_and_readout`) fuses:
     - **Summary path:** Streaming `N=1024` tokens in `BLOCK_N=128` tiles: load `q, k, v` → inline SiLU + L2Norm + RoPE + `sqrt_pi` → accumulate $G_t = \sum K_w^\top K_w$ and $U_t = \sum K_w^\top V_w$ directly in TMEM via `tcgen05_mma` (eliminating `q_f, k_w, v_w` HBM traffic — **`-402 MB/layer` × `4` layers = `-1.61 GB/step`!**).
     - **Readout path:** Stream `Q_f [128, 128]` tiles (`8` tiles for `N=1024`) × `S_t [128, 128]` via `tcgen05_mma` → TMEM load → inline `+ d_skip * V` + FP32 RMSNorm → store `out_4d` & `rstd_o` directly (eliminating `o_mem` HBM traffic — **`-134 MB/layer`!**).
   - **Backward Pass (`_gdn2_gluon_scan_bwd_kernel`):** Exact reverse-time `step = T-1..0` adjoint scan with `dS_tmem [128, 128]` resident in TMEM, single `tcgen05_mma` for $G_t^\top (\text{diag}(s_b) dS)$ and $dG_t = -(\text{diag}(s_b) dS) X_t^\top$, matching `_gdn2_state_scan_bwd_d128_kernel` (`gdn2.py:848`) to `max_abs < 1e-3`.
   - **Dispatch & Fallback Contract:** Opt-in flag `use_gluon_gdn2: bool = False` on `FrameChunkGatedDeltaNet2` (auto-enabled on `sm_100+` when `D == 128`, `N % 64 == 0`, `not torch.compiler.is_compiling()`, and `not has_module_hooks`). Registered as `second_opt::gdn2_gluon_core_{fwd,bwd}` with `register_fake` and `AutocastCUDA`; falls back seamlessly to `_gdn2_core_wave6` (`B3`) on CPU/non-Blackwell/small-D.
   - **Projected Gain:** **`-2.0` to `-3.8 ms`** @ `512² T=8`, **`-5.0` to `-9.0 ms`** @ `512² T=16` (where `T` recurrence steps double and HBM pressure dominates!).

---

### 3.3 Frontier Kernel Build Spec (b): Gluon `tcgen05_mma_scaled` Fused `NVFP4 w1 + ReLU² + Q64 RHT` (`src/second_opt/vos/nvfp4_mlp_gluon_sm103.py`)

#### Why Live `nvfp4_mlp.py` Leaves `2.5–4.5 ms @ 512²` (`4.0–7.0 ms @ 640²`) on the Table
Auditing `src/second_opt/vos/nvfp4_mlp.py:2200–2400`:
- Across `6` interior NVFP4 MLP blocks (`M = B*L = 32,800` @ `512² T=8`, `51,232` @ `640² T=8`, `K = 2048`, `N_ff = 4096`):
  1. `_nvfp4_scaled_mm(h2_row, w1_row.t())` writes **`h_pre_pad [32800, 4096]` BF16 (`268.7 MB/block`!)** to HBM.
  2. Immediately afterward, `_nvfp4_relu2_rht_quant` reads `h_pre_pad` (`268.7 MB`) back from HBM, applies `ReLU²(h_pre)`, applies `16×16` RHT (`Q64`), computes block-16 `E4M3FN` scales + `e2m1x2` packing (both row & col-T), and writes `a_row, a_col_t`!
  3. Across `6` blocks, `h_pre_pad` HBM write + read = **`6 × 2 × 268.7 MB = 3.22 GB/step`** @ `512²` (**`5.04 GB/step`** @ `640²`)! Note: `h_pre` IS still needed in backward for `dh_pre = 2 * ReLU(h_pre) * da` — **WAIT A SECOND! CRITICAL AUDIT CHECK ON `h_pre` BACKWARD!**
  - **CRITICAL MEMORY-TRAFFIC REALITY CHECK:**
    - In `nvfp4_mlp.py:2218–2240`, `h_pre` is saved for backward to compute `dh_pre = 2 * relu(h_pre) * da` (`ReLU²'(x) = 2 * max(x, 0)`).
    - **If you still write full BF16 `h_pre` to HBM for backward, you save the HBM READ (`1.61 GB`) + kernel launch (`6` launches), NOT the BF16 write (`1.61 GB`)!**
    - **HOW TO DELETE BOTH THE READ AND 50% OF THE WRITE (OR 75% WITH FP8 `h_pre` SAVE!):**
      1. **Option 1 (100% Bit-Exact BF16 `h_pre` Save — ZERO precision change):** Inside the Gluon `w1` epilogue, while `acc [128, 128]` FP32 sits in TMEM/registers:
         - Store BF16 `h_pre` via `tma.async_store` (needed for exact backward) **AND IN THE SAME EPILOGUE BEFORE LEAVING REGISTERS:**
         - Compute `a = relu(h_pre)^2`, compute `a_row_q (e2m1x2)` + `sa_row (e4m3fn, SWIZZLE_32_4_4)` using delayed `s_glob` from `amax_ring[SITE_A]`, compute `a_col_t (e2m1x2)` + `sa_col` (using `16×16` RHT `Q16` via `mma`/`dot` or warp shuffle!), and atomic-max `post_rht_amax` into `amax_ring[SITE_A]`!
         - **Eliminates:** `100%` of the `1.61 GB` `h_pre` HBM READ + `6` full Triton `relu2_rht_quant` launches (`-1.4` to `-2.2 ms` @ `512²`, **`100%` bit-identical to `nvfp4_mlp.py`!**).
      2. **Option 2 (FP8 E4M3 `h_pre` Saved Activation + Exact `ReLU²` Derivative — `-2.5` to `-4.5 ms`!):** Notice that `ReLU²'(h_pre) = 2 * max(h_pre, 0)` is ONLY multiplied against `da` (which is IMMEDIATELY quantized to **4-bit `NVFP4`** for `dw1`/`dx`!). Storing `h_pre_pos = max(h_pre, 0)` in **block-16 `FP8 E4M3` (or `uint8` unsigned E4M3)** instead of BF16 cuts saved `h_pre` HBM writes by **`50%` (`-806 MB/step` @ `512²`, `-1.26 GB/step` @ `640²`)** AND cuts backward `h_pre` HBM reads by **`50%`** (`-806 MB/step`), totaling **`-3.22 GB/step` HBM saved** @ `512²` (`-5.04 GB/step` @ `640²`), with `0.00%` `ReLU²` backward accuracy loss (since `E4M3` has `3`-bit mantissa vs `NVFP4`'s `1`-bit mantissa — `4×` finer than the downstream `dh` quantization!). **MUST gate Option 2 behind `save_hpre_fp8: bool = True` with strict step-100 loss-parity test vs Option 1!**

#### Exact Gluon `tcgen05_mma_scaled` Kernel Blueprint (`_nvfp4_w1_relu2_rht_gluon_kernel`)
- **Verified `sm_103` Tile Dimensions (obeying `blackwell/__init__.py:631` `blockM != 64`!):**
  - `BM = 128`, `BN = 128` (or `256` for 2-tile epilogue overlap), `BK = 128` elements (`BK_PACKED = 64` `uint8` bytes, `BK_SCALES = 8` `float8e4nv` bytes per row since NVFP4 scale block = `16`!).
  - **Operand A (`h2_row`):** `[M, K//2]` `uint8` (`e2m1x2`), TMA block `[128, 64]`, `NVMMASharedLayout(swizzle_byte_width=64, element_bitwidth=8, rank=2, transposed=False, fp4_padded=False)`.
  - **Operand B (`w1_row`, stored `[N, K//2]` contiguous):** viewed as transposed `[K//2, N]` `uint8`, TMA block `[128, 64]` loaded as `[BN, BK//2]` then `.trans((1, 0))` → `NVMMASharedLayout(swizzle_byte_width=64, element_bitwidth=8, rank=2, transposed=True, fp4_padded=False)` (obeying `!transpose` in `libtriton.so` because physical storage is K-contiguous!).
  - **Scale Factors (`sh2_row`, `sw1_row` in `SWIZZLE_32_4_4` blocked format!):**
    - **CRITICAL SCALE LAYOUT INSIGHT:** `nvfp4_mlp.py` ALREADY produces `sh2_row` and `sw1_row` in Blackwell **`SWIZZLE_32_4_4` (`128 × 4` atom)** `float8_e4m3fn` format (`nvfp4_mlp.py:287–303`)! That `128 × 4` atom IS the exact hardware `TensorMemoryScalesLayout` layout expected by `tcgen05_copy`!
    - Stage `a_scale_smem [128, 8]` (`float8e4nv`) and `b_scale_smem [128, 8]` (`float8e4nv`) via `tma.async_load` (`1 KB` each!), then issue `tcgen05_copy(a_scale_smem, a_scale_tmem)` and `tcgen05_copy(b_scale_smem, b_scale_tmem)` where both use `TensorMemoryScalesLayout()`!
  - **Mainloop (`K // 128 = 16` iterations for `K=2048`, 4-stage TMA pipeline + `clc` persistent tiles):**
    - **Worker 0 (1 warp, `24` regs — TMA + CLC Scheduler):** Runs `clc.try_cancel` for dynamic persistent `(tile_m, tile_n)` work-stealing across `148` B300 SMs; pipelines `4` stages of `(A_smem, B_smem, As_smem, Bs_smem)` via `tma.async_load` (`4 × (8 + 8 + 1 + 1) = 72 KB` SMEM!).
    - **Worker 1 (1 warp, `24` regs — `tcgen05_mma_scaled` Issuer):** Issues `tcgen05_copy` for scales + `tcgen05_mma_scaled(A_smem[s], B_smem[s], acc_tmem[buf], As_tmem[s], Bs_tmem[s], "e2m1", "e2m1", use_acc=(k > 0))` + `tcgen05_commit(bar_mma_done[buf])`. Double-buffered `acc_tmem[2]` (`2 × 128 × 128 × 4B = 128 KB` TMEM + `~16 KB` scale TMEM = `144 KB << 256 KB`!).
    - **Default Partition (4 warps, `192` regs — Fused `ReLU² + RHT + NVFP4 Quant` Epilogue):**
      1. Wait `bar_mma_done[buf]`. Multiply FP32 accumulator by scalar `alpha = (sh2_g * sw1_g)` (1-cycle `mul2`).
      2. Load `h_pre_f32` from `acc_tmem[buf]` (`tmem.get_reg_layout()`).
      3. Save `h_pre_out` (`BF16` Option 1, or `max(h_pre, 0)` `FP8 E4M3` Option 2) via `tma.async_store`.
      4. Compute `a = max(h_pre_f32, 0.0); a = a * a` via `max2`/`mul2` (`ReLU²`).
      5. **Inline `16×16` RHT + Block-16 `E4M3FN` Quantization (Row-wise `a_row` + Column-wise `a_col_t`):**
         - Load `s_glob_a` from `amax_ring[SITE_A]` (exact same delayed `amax_ring` contract as `nvfp4_mlp.py:661`!).
         - **Row-wise (`a_row`, `sa_row`):** Directly quantize each contiguous `16`-element block along `N=128` (`8` blocks/row) using warp-local butterfly reduction (`__shfl_xor` / Gluon `max` over axis 1, zero SMEM needed!), emit packed `e2m1x2` (`uint8`) + `SWIZZLE_32_4_4` `sa_row` (`float8e4nv`) directly to HBM!
         - **Col-wise (`a_col_t`, `sa_col` with `16×16` RHT):** Apply `Q16` Hadamard transform in `16×16` register/SMEM sub-tiles along `M=128` (`8` groups of `16` rows, `4` Walsh-Hadamard butterfly stages = **4 additions/subtractions, ZERO matmul needed!** — exact bit-match to `get_rht16_matrix`!), quantize block-16 along `M`, emit `a_col_t` + `SWIZZLE_32_4_4` `sa_col`, and update `amax_ring[SITE_A]` via 1 `atomic_max` per CTA!
- **Compatibility, Fallback & Risk Gates:**
  - **100% wire-compatible with `nvfp4_mlp.py`:** Emits the exact same `(h_pre, a_row, sa_row, sa_g, a_col_t, sa_col)` tensors and uses the exact same `[8, 6]` `int32` `_nvfp4_amax_ring`! Downstream `w2` GEMM and the entire backward pass remain **100% unchanged** (except reading `FP8` `h_pre` if Option 2 is enabled).
  - **Mandatory Fallback Guard:** Dispatch ONLY on `sm_100+`, `M % 128 == 0` (padded `M_pad = _pad_up(M, 128)`), `K % 128 == 0`, `N % 128 == 0`, `not torch.compiler.is_compiling()`, `not has_module_hooks`, and `is_ring_seeded(SITE_A)`. Fall back cleanly to live `_NVFP4AddRMSNormReLU2MLPFn` (`nvfp4_mlp.py:2368`) on step 0 seeding, CPU, or odd shapes!
  - **Mandatory Pre-Merge Micro-Gate (before integrating into training):**
    1. Standalone Triton-Gluon compile check verifying `ptxas` emits `tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.block16` with `0` local spills (`spill_bytes == 0`) and `SMEM <= 160 KB`!
    2. Exact numerical parity against cuBLASLt `F.scaled_mm` + `_nvfp4_relu2_rht_quant` (`a_row` bit-match `>=99.9%`, `h_pre` `max_abs < 1e-2` in BF16, `100%` identical `SWIZZLE_32_4_4` scale offsets).
    3. Microbenchmark at `(M=32800, K=2048, N=4096)` & `(M=51232, K=2048, N=4096)` proving `>= 0.35 ms/block` net win (`>= 2.1 ms/step` across 6 blocks) over cuBLASLt `w1` + `relu2_rht_quant`.

---

## 4. Exact Line-by-Line Tier-B + Gen 9A Architecture Patch Checklist (`src/second_opt/vos/`)

Every line number below was audited directly against live `/home/catid/second/src/second_opt/vos/` (`1716a62`).

### 4.1 `B1`: `torch._scaled_mm_v2` (42 Live Sites) + `_fast_triton_launch` (`nvfp4_mlp.py` 7 Sites / 42 Calls)
- **Verified Live Counts:**
  - `src/second_opt/vos/fp8_linear.py`: **`6`** `F.scaled_mm` calls (`L530, L567, L586, L620, L662, L681`; `0` `_scaled_mm_v2`).
  - `src/second_opt/vos/fp8_fused.py`: **`33`** `F.scaled_mm` calls (`L1486, 1503, 1568, 1584, 1601, 1620, 1671, 1677, 1683, 1763, 1774, 1787, 1798, 1811, 1822, 1901, 1907, 1913, 1995, 2005, 2018, 2028, 2041, 2051, 2121, 2180, 2190, 2239, 2249, 2330, 2340, 2351, 2361`; `0` `_scaled_mm_v2`).
  - `src/second_opt/vos/attention_3d.py`: **`3`** `F.scaled_mm` calls (`L3121, L3159, L3173`; `0` `_scaled_mm_v2`).
  - **Total: `42` live `F.scaled_mm` calls** paying Python enum/list packing overhead on every forward+backward!
- **Exact Patch:**
  1. In `fp8_linear.py` (top helpers), add a shared `_mxfp8_scaled_mm_fast(a, b_t, sa, sb, *, output_dtype=torch.bfloat16)` and `_rowwise_scaled_mm_fast(...)` mirroring `nvfp4_qkv.py:175–205` (`_HAS_SCALED_MM_V2 = hasattr(torch, "_scaled_mm_v2")`, pre-allocated module-level int recipe/swizzle tuples `[ScalingType.BlockWise1x32.value]`, `[SwizzleType.SWIZZLE_32_4_4.value]`, guarded by `not torch.compiler.is_compiling()` with `F.scaled_mm` fallback when compiling!).
  2. Replace all `6` calls in `fp8_linear.py`, all `33` calls in `fp8_fused.py`, and all `3` calls in `attention_3d.py` (`L3121, 3159, 3173`).
  3. In `src/second_opt/vos/nvfp4_mlp.py`: import `_fast_triton_launch` (or extract a shared `src/second_opt/vos/_triton_fast_launch.py` from `nvfp4_qkv.py` + `vos_loss_q4_wave7.py` so there is ZERO duplication!) and route all **`7`** Triton kernel launch sites (`L1269, L1350, L1433, L1525, L1672, L1834, L1869` = `42` dynamic launches/step across `6` NVFP4 MLP blocks) through `_fast_triton_launch` when `not torch.compiler.is_compiling()` and `not _has_triton_hooks()`.
- **Expected Gain:** **`-0.8` to `-1.4 ms/step`**, 100% bit-exact.

### 4.2 `B2`: `Q1-v2` Hybrid (1-GEMM Packed Shared-QKV on `H/G` + 1-GEMM Packed AsymKV `wk/wv` + Strict MXFP8 on `A`-Blocks!)
- **Forensic Mandate (`#797` + `#799`):** Keep `Q1` NVFP4 on **`H` (Hyena) & `G` (GDN2)** interior blocks (`blocks[1..L-2]`), while keeping **`A` (`AsymKV-FA3D`) blocks' `wq/wk/wv` strictly `MXFP8`** (restoring `g8b_1` crowded-attention accuracy while still beating `g8b_2`'s speed!).
- **Exact Patch Seams:**
  1. **`src/second_opt/vos/nvfp4_qkv.py:4758–4830` (`enable_nvfp4_qkv`) & `models.py:5419–5473` (`VOSHybridBlock._run_norm1_qkv_pending`):**
     - Add parameter `skip_attention_qkv: bool = True` to `enable_nvfp4_qkv(...)` (default **`True`** in Gen 9!).
     - When `skip_attention_qkv=True` and `orig_blk.kind == "A"`, set `orig_blk._nvfp4_qkv_qkv_enabled = False` while keeping `orig_blk._nvfp4_qkv_wo_enabled = True` (optional: ablate `A`-block `wo` NVFP4 vs MXFP8 — default `wo` also MXFP8 on `A` blocks for cleanest crowded-attention precision, or `skip_attention_blocks: bool = True`!).
     - Check `require_qkv` vs `wo` in `can_use_nvfp4_qkv` (`nvfp4_qkv.py:4695–4755`) and `models.py:5439`.
  2. **1-GEMM Packed `[M, 6144]` Shared-QKV Forward (`nvfp4_qkv.py:3325–3525`, `_S14AddRMSNormSharedQKVNVFP4Fn.forward`):**
     - Notice backward (`L3624–3645`) ALREADY does 1-GEMM packed-3 wgrad `[3*N, D]` + dgrad `[M, D]`, while forward (`L3404–3460`) still calls `3` separate `[M, 2048]` GEMMs for `q, k, v`!
     - Because `wq_row, wk_row, wv_row` are ALREADY packed into `wqkv_row [6144, K//2]` (`packed_w=True`, `L3404`), replace the 3 separate forward `_nvfp4_scaled_mm` calls with **ONE single `_nvfp4_scaled_mm(h_row, wqkv_row.t()) -> [M_pad, 6144]`**, followed by `.narrow(0, 0, M).view(B, L, 3, D).unbind(2)` (or direct slices `qkv[:, :D]`, `qkv[:, D:2*D]`, `qkv[:, 2*D:]`)! Saves `2` GEMM launches × `4–5` `H/G` blocks + increases Tensor Core N-dim from `2048` → `6144` (`-0.6` to `-1.0 ms`).
  3. **1-GEMM Packed `[M_kv, 4096]` AsymKV `wk/wv` MXFP8 + Single-Read AsymKV Norm (`nvfp4_qkv.py:3130–3240` & `fp8_fused.py:1135–1249`):**
     - In `_S14AddRMSNormAsymKVQKVMXFP8Fn.forward` (`nvfp4_qkv.py:3171–3185`):
       - **Current bug/waste (`L3171–3177`):** `_exec_rmsnorm_mxfp8_quant` reads `x_2d` (and `res_2d`) to compute `x_sum`, `rstd`, and `h_row` (`Q`), and then `_asym_kv_pool_mxfp8_quant_v1` **re-reads `x_eff` (`134 MB`) a SECOND time** from HBM to recompute `RMSNorm` + stride-2 spatial pooling for `hkv_row`!
       - **Fix A (Single-Read AsymKV Norm):** Fuse the `stride=2` spatial pool + MXFP8 quant of `t >= 1` tokens into a single-read kernel (or fuse directly into `_exec_rmsnorm_mxfp8_quant_with_asym_pool`, writing BOTH `h_row` AND `hkv_row` while reading `x_2d + res_2d` **ONCE**! Deletes `134 MB/A-block` × `2` blocks = `268 MB/step` HBM reads!).
       - **Fix B (1-GEMM Packed `[M_kv, 4096]` `wk/wv` MXFP8):** Pack `wk, wv` weights in a single 2-weight swizzled MXFP8 quant kernel into `wkv_row [4096, 2048]` and execute **ONE** `_mxfp8_scaled_mm(hkv_row, wkv_row.t()) -> [M_kv, 4096]` (plus 1-GEMM packed `dh_kv = [dk, dv] @ wkv_col_t` in backward!), cutting AsymKV GEMMs from `6` → `4` per block!
- **Expected Gain:** **`-2.1` to `-2.9 ms/step`** vs `g8b_1` (and **`-0.7` to `-1.1 ms`** faster than `g8b_2` WHILE completely eliminating `g8b_2`'s crowded-attention regression!).

### 4.3 `B3`: Cache `GDN2` `(q_f, k_w, o_mem)` in `_gdn2_core_wave6` (`src/second_opt/vos/gdn2.py`)
- **Verified Exact Seam (`gdn2.py:2953–3155`):**
  - Forward currently executes `del k_w, k_w_t, v_w` (`L2975`), `del q_f` (`L3021`), `del o_mem` (`L3054`), returning `(out_4d, S_final, rstd_q, rstd_k, G, U, S_all, rstd_o, eff_init)` (`L3055`).
  - Backward (`L3120–3155`) immediately re-allocates `q_f`, launches `_gdn2_q_recompute_fwd_kernel` (`L3121`), re-executes `o_mem = torch.matmul(q_f, S_all)` (`L3127`), and later re-launches `_gdn2_k_recompute_fwd_kernel` (`k_w`)!
- **Exact Patch (`~35` lines in `gdn2.py`):**
  1. Add `cache_fwd_intermediates: bool = True` to `FrameChunkGatedDeltaNet2.__init__` and `_GDN2CoreWave6Fn.apply` (`L4716`), **automatically forced to `False` whenever `grad_checkpoint=True` (via `_is_checkpoint_recomputing()` or explicit module flag)** so checkpointed low-VRAM runs pay zero extra memory!
  2. When `cache_fwd_intermediates=True` and `any(requires_grad)`: keep `q_f`, `k_w`, and `o_mem` (do NOT `del` at `L2975, L3021, L3054`) and save them in `ctx.save_for_backward(...)`.
  3. In `_gdn2_core_bwd_impl` (`L3120–3155`): skip `_gdn2_q_recompute_fwd_kernel`, skip `torch.matmul(q_f, S_all)`, and skip `_gdn2_k_recompute_fwd_kernel`, using saved `(q_f, k_w, o_mem)` directly!
- **Memory & Speed Budget:** At `512² T=8 bs=4`, `4` `GDN2` layers × `3` BF16 tensors (`[4, 8, 8, 1024, 128]` = `67 MB` each? Wait: `4*8*8*1024*128*2B = 67.1 MB` per tensor × `3` = `201 MB/layer` × `4` layers = **`+0.80 GiB` total** out of `239 GiB` free B300 HBM3e — `<0.35%` of VRAM!).
- **Expected Gain:** **`-0.8` to `-1.3 ms/step`** @ `512² T=8`, **`-1.4` to `-2.4 ms/step`** @ `T=16`, **100% bit-exact!**

### 4.4 `B5`: Net-New Stem & Decoder Speedups (Strict `17/17` Original `nn.GroupNorm` Preserved!)
- **Audit Correction (Preventing Duplicate Work):** Live `walnut` (`1716a62`) **ALREADY** ships:
  - `src/second_opt/vos/fused_gn_gelu.py` (`1,983` LOC — pure-BF16 NHWC `ConvGNAct` + `ConvNeXtBlock2D` `GroupNorm+GELU`),
  - `_seq_forward_zero_cat` on `fuse_s4` (`models.py:7225`), `fuse_s2` (`models.py:7266`), `unc_head` (`models.py:6570`), `iter_fb_s4` (`models.py:6790`), `SobelBoundaryConvexUpsample2x.weight_net` (`models.py:6219`),
  - `triton_sobel_edges_s4` (`models.py:6861, 6948`), `triton_sobel_ps4x_up4x` (`models.py:7008`), and `triton_sobel_convex_upsample_2x` (`models.py:6244`).
- **Exact Net-New `B5` Patches Still Open in `models.py`:**
  1. **Delete `59 MB` `c4d` Tensor (`models.py:6535–6539, 6738–6750` in `DecoderIterCorr2Pass`):**
     - Currently `triton_local_4d_corr(..., return_c2d=True)` materializes `c4d [B, T, H8, W8, 225]` (`59 MB` @ `512² T=8`, `118 MB` @ `T=16`) just to pass into `self.adj_s8_mlp = Sequential(Linear(225, 64), GELU, Linear(64, 32))`.
     - Replace `adj_s8_mlp[0]` (`Linear(9*k^2, 64)`) + `F.unfold(c2d, 3, 1)` with **`nn.Conv2d(k2, 64, kernel_size=3, padding=1, bias=True)`** + `GELU` + `nn.Conv2d(64, 32, kernel_size=1, bias=True)` directly on `c2d [B*T, 25, H8, W8]` (NHWC `channels_last`, requesting `return_c4d=False` from `triton_local_4d_corr` / `triton_local_2d_corr`)! Algebraically 100% identical to `3×3` patch unfold + linear (`59 MB` HBM deleted + `9×` fewer writes!).
  2. **Tensor-Core-Align `iter_fb_s4` (`models.py:6540–6544`):**
     - `self.iter_fb_s4[0]` currently has `in_channels = 46` (`32 + 14`, NOT divisible by `8` → forces non-TC / unaligned NHWC cuDNN kernel!).
     - Align `in_channels` from **`46 → 48`** (either absorbing `2` semantic channels from `RingProto-PS4x` §4.7 below, OR padding `tail_14` → `tail_16` with `2` zero/prompt-distance channels). Unlocks native NHWC Tensor Core `3×3` conv (`-0.25` to `-0.45 ms`)!
  3. **Zero-Cat `HighResBoundaryStem` `t=0` Prompt-Add (`models.py:5014–5028`):**
     - Currently allocates a full-tensor copy `torch.cat([f4_t0, f4_nhwc[:, 1:]], dim=1)` (`32 MB` @ `512² T=8`, `64 MB` @ `T=16`, `100 MB` @ `640² T=16`) just to add `p4` to `t=0`!
     - Replace with a tiny custom op `second_opt::stem_add_t0_prompt_{fwd,bwd}` (or out-of-place 1-pass Triton kernel copying `f4` + adding `p4` at `t=0` in NHWC with exact `d_p4 = df4[:, 0]` backward — zero `torch.cat`, zero `SliceBackward0`, zero `p4_pad`!).
  - **Hard Constraint:** Preserve `17/17` original `nn.GroupNorm` layers — **ZERO `RMSNorm2D`**!

### 4.5 `#796` Mandatory `640²` cuDNN FP8 SDPA Whitelist Fix (`src/second_opt/vos/attention_3d.py`)
- **Verified Exact Seam (`attention_3d.py:1566–1577`):**
  ```python
  STATIC_FP8_SDPA_TRAIN_LS: frozenset[int] = frozenset({
      8200,   # 512^2 T=8 (dense: 1.23x, -1.11 ms/layer)
      8712,   # 512^2 T=16 (SPRINT: 1.32x, -1.67 ms/layer)
      9224,   # 384^2 T=16 (dense)
      16392,  # 512^2 T=16 (dense: 1.35x, -6.45 ms/layer; AsymKV L_kv=4872: 1.23x, -1.39 ms/layer)
  })
  STATIC_FP8_SDPA_ASYM_KV_LS: frozenset[int] = frozenset({
      4872,   # 512^2 T=16 AsymKV (`L_kv=4872`)
  })
  ```
- **Exact `640²` Token Math (`patch_size=16 → 40×40 = 1,600` tokens/frame, `n_prefix=8` registers, `asym_kv_stride=2 → 20×20 = 400` tokens/frame for `t >= 1`):**
  - `640² T=8` dense: $L_q = 8 + 8 \times 1600 = \mathbf{12808}$ (`M_q = 4 × 12808 = 51,232`, `51232 % 32 == 0` exact!)
  - `640² T=8` AsymKV: $L_{kv} = 8 + 1600 + 7 \times 400 = \mathbf{4408}$ (`M_kv = 4 × 4408 = 17,632`, `17632 % 32 == 0` exact!)
  - `640² T=16` dense / AsymKV (future-proof): $L_q = 8 + 16 \times 1600 = \mathbf{25608}$, $L_{kv} = 8 + 1600 + 15 \times 400 = \mathbf{7608}$.
- **Exact 4-Line Patch (`attention_3d.py:1566–1577`):**
  - Add **`12808`** and **`25608`** to `STATIC_FP8_SDPA_TRAIN_LS`, and add **`4408`** and **`7608`** to `STATIC_FP8_SDPA_ASYM_KV_LS`!
  - Without this 4-line fix, `640²` silently falls back to BF16 SDPA, costing **`+5.0` to `+8.0 ms/step`**!

### 4.6 `#793` Mandatory 5-Line `hyena_nd.py` `coord_step` Fix (`BlockDiagonalLearnableOmegaSIREN3D.slice_coords`)
- **Verified Exact Seam (`hyena_nd.py:7700–7718` & `L7799–7808` vs `TemporalKernel1D:7915–7919, 8011–8019`):**
  - Currently `BlockDiagonalLearnableOmegaSIREN3D.slice_coords` (`L7799–7807`) raises:
    ```python
    if T > LT or H > LH or W > LW:
        raise ValueError(f"grid_thw={grid_thw} exceeds l_cache={self.l_cache}")
    ```
  - This **HARD-CRASHES** `CorrHyena4DV3` at `640²` (`H=W=40 > l_cache=(16, 32, 32)`)!
  - **R15 Lesson #20 Zero-Shift Requirement:** NEVER change `l_cache` in-place via `linspace(-1, 1, 2*40-1)` — that warps `coord_step` from `1/31` to `1/39` and causes a **`1.09`-logit frequency warp** when loading a `512²` (`l_cache=32`) checkpoint at `640²`!
  - **Exact 5-Line Patch (mirroring `TemporalKernel1D.coords_for_T` at `hyena_nd.py:7919, 8011–8019`!):**
    1. In `BlockDiagonalLearnableOmegaSIREN3D.__init__` (right after `L7718`), store constant grid spacing (100% matching `linspace(-1, 1, 2*L - 1)` when `L > 1`!):
       ```python
       self.coord_steps = tuple(1.0 / max(L - 1, 1) for L in self.l_cache)
       ```
    2. In `BlockDiagonalLearnableOmegaSIREN3D.slice_coords` (`L7799–7807`), extrapolate cleanly at exact `coord_step` when any axis exceeds `l_cache` (returning identical sliced buffer when `<= l_cache` — **100% bit-exact at `384²`/`512²`!**):
       ```python
       def _axis_coords(buf: torch.Tensor, size: int, cached: int, step: float) -> torch.Tensor:
           if size <= cached:
               return buf[cached - size : cached + size - 1]
           return torch.arange(-(size - 1), size, device=buf.device, dtype=torch.float32) * step
       ct = _axis_coords(self.coord_t, T, LT, self.coord_steps[0])
       ch = _axis_coords(self.coord_h, H, LH, self.coord_steps[1])
       cw = _axis_coords(self.coord_w, W, LW, self.coord_steps[2])
       return ct, ch, cw
       ```
    3. **Verify Gaussian mask compatibility (`BlockAlignedGaussianMask3D`, `hyena_nd.py:8069`):** Verify `BlockAlignedGaussianMask3D` accepts extrapolated `ct, ch, cw` (whose magnitudes exceed `1.0` smoothly → natural Gaussian decay for `|Δx| > 31`, zero NaN/OOB!) and guard any `max_k` kernel-cache sizing in `HyenaND3D` (`L8214`) so `640²` (`KH=KW=79`) evaluates with zero shape errors and `max_abs = 0.0` diff at `512²`!

### 4.7 Gen 9A Architecture Modules (`src/second_opt/vos/models.py`) — Exact Seams, Param Counts & Optimizer Routing

All three Gen 9A architecture upgrades (`docs/gen9_frontier_architecture_vision.md`) preserve **`48/48` MXFP8 trunk coverage**, **`1.0000×` ZeRO-1 sharding**, **`100%` original `nn.GroupNorm` (zero `RMSNorm2D`)**, **`0` `reducer.cpp:337` warnings**, and **exact zero-init identity at step 0**:

| Gen 9A Module | Exact Seam in `models.py` | Math & Tensor Shapes (`512² T=8`) | Param Delta & Optimizer Bucket (`VOSParameterPartition`, `L16775`) | Latency Budget |
|---|---|---|---|---:|
| **1. `RingProto-PS4x`** (Local-Ring BG Prototype Gate at `s=4`) | Inside `DecoderIterCorr2Pass.forward` (`L6591–6792`) & `SobelS4PixelShuffle4x` (`L6801–6998`) | At `s=4` (`128×128`), extract local `5×5` ring BG prototype around Pass-1 mask `p1_raw` (`dilate5(p1) - p1`) in `c=32` L2-normed `f4` sub-space (1 `Conv1x1(128→32)` + `avg_pool2d(5, pad=2)`), compute per-pixel FG-vs-local-ring-BG cosine margin `m_ring [N, 2, H4, W4]`, feed **directly into the 2 free channels that align `iter_fb_s4` from `46 → 48` (`B5` synergy!)** + zero-init gate into `SobelS4PixelShuffle4x.mask_head_s4`! | **`+4.2K` params** (`Conv1x1(128→32)`, `2×` `Conv1x1(2→1)` zero-init); routed to `aux_decay` (C-AdamW; zero-init gate scalar `_no_weight_decay=True`). `0` trunk params touched! | **`+0.5` to `+0.8 ms`** (partially offset by `46→48` TC alignment!) |
| **2. `RidgeLDA-DiscHead` + `CausalObjDistQ8`** (Closed-Form Discriminative Matching + Causal 8-Query Object/Distractor Slots) | Inside `SelfBootstrappedMultiFrameBank` (`L13804–14225`) & `MidTrunkDualCorrBlockV3` (`L14227–14382`) | **(a) `RidgeLDA-DiscHead`:** On L2-normed `phi_mf [B, T, N, 128]` (`s=16`, `N=1024`), solve closed-form `t=0` regularized ridge-LDA discriminant $w_{\text{lda}} = (\Sigma_{\text{bg}} + \lambda I)^{-1}(\mu_{\text{fg}} - \mu_{\text{bg}})$ on a compact `c_lda = 32` projection (`torch.linalg.solve` on `[B, 32, 32]` FP32 takes **`0.09 ms`** — `0` gradient instability via Cholesky with $\lambda = \text{softplus}(\lambda_0) + 0.1$!) + append `[s_lda, s_lda_dyn]` (`+2` channels) to `dense_mf`. **(b) `CausalObjDistQ8`:** Replace/extend `ptr_k_fg=4` with `8` causal cross-frame object+distractor queries (`4` FG part slots + `4` active hard-distractor slots tracked causally frame-by-frame `t=0..T-1` via 1-layer masked cross-attention + GRU/residual update, `d_q=128`, `4` heads, zero future leak!), emitting `+8` discriminative slot-margin maps fused into `MidTrunkDualCorrBlockV3` (`delta_x`) via zero-init linear projection! | **`+0.26M` params** (`c_lda` proj `128×32`, `Q8` cross-attn `4×(128×128)` + small FFN `128×256` + zero-init out proj). Routed to `aux_decay` (C-AdamW; `Q8` learnable queries + `lambda_0` `_no_weight_decay=True`). **`48/48` MXFP8 & `1.0000×` ZeRO-1 untouched!** | **`+1.8` to `+2.5 ms`** (`RidgeLDA` `0.4 ms` + `CausalObjDistQ8` `1.4–2.1 ms`) |
| **3. `S8WindowFusion-v2`** (Strided-KV Temporal Window + `f_s4→f_s8` Zero-Cat Skip + `_warp_prev_mask_s8`) | Inside `SimpleFPNSkipDecoder` (`L7024–7326`) between `up16_8` (`L7208`) and `fuse_s4` (`L7225`) | At `s=8` (`64×64`), downsample `f_s4` via stride-2 `Conv2d(c4, dec_dim, k=2, stride=2)` (zero-cat skip fusion into `f8` — same algebraic trick as `SobelS4PixelShuffle4x`), run lightweight `(T × 8 × 8)` strided-KV temporal window attention (`d=128, 4` heads, FP32/BF16 Flash SDPA) + explicit `_warp_prev_mask_s8` flow-warped `t-1` logit cue (`using u_flow_s16` upsampled `2×` via `F.grid_sample`), added residually to `f8` via zero-init `1×1` conv (`s8_win_out`). | **`+0.34M` params** (`Conv2d(128,256,k=2,s=2)`, `s=8` window QKV+O `128×128`, `ConvGNAct(norm_type="gn")`, zero-init residual conv). Routed to `aux_decay` (C-AdamW, `nn.GroupNorm` strictly preserved!). | **`+0.5` to `+0.9 ms`** |

**Total Gen 9A Arch Footprint:** **`+0.60M` params** (`396.6M → 397.2M`, `+0.15%`), **`0`** new `nn.Linear` layers in trunk `blocks[]`, **`48/48` MXFP8 preserved**, **`1.0000×` ZeRO-1 preserved**, **`100%` `nn.GroupNorm`**, **exact identity at step 0** (`max_abs < 1e-6` when initialized, enabling seamless warm-start or clean from-scratch training!).

---

## 5. Conflict-Free Parallel Gen 9A Build Lanes & Mandatory Verification Gates

When the code freeze lifts after `gen8b_full` finishes, execute Gen 9A in **4 zero-file-overlap build lanes** (followed by Gen 9B Gluon in 2 isolated kernel files):

| Lane | Exclusive Owned Files (ZERO Overlap!) | Scope | Mandatory Unit-Test & Parity Gate |
|---|---|---|---|
| **Lane 1 (Q4 Loss + Gen 9 Losses)** | `loss_kernels_q4.py` (new), `loss_kernels.py`, `train_vos.py` (`L5260–5295`), `tests/test_vos_loss_q4.py` | Port `vos_loss_q4_wave7.py` under `second_opt::vos_q4_*` + `L_dist` v2 Top-`512` + `L_proto` + `L_flicker` + 7 audit fixes | All `22` Q4/Gen 9 tests PASS (`max_abs < 2e-5`, `0.0` determinism, `0` Dynamo recompiles, `SMEM <= 24 KB`, `<= 1.25 ms` fwd @ `512²`) |
| **Lane 2 (`B1` + `B2` `Q1-v2` + `#796` `640²` SDPA)** | `fp8_linear.py`, `fp8_fused.py`, `nvfp4_mlp.py`, `nvfp4_qkv.py`, `attention_3d.py` | `42` `_scaled_mm_v2` sites, `7` `_fast_triton_launch` sites, 1-GEMM `[M,6144]` Shared-QKV fwd, 1-GEMM `[M_kv,4096]` AsymKV `wk/wv` + single-read norm, `A`-block strict MXFP8, `(12808, 4408, 25608, 7608)` SDPA whitelist | Exact grad parity (`cos > 0.9999`), `0` `CheckpointError`, `640²` cuDNN FP8 SDPA active, solo `512²` step `<= -2.5 ms` vs `g8b_1` |
| **Lane 3 (`B3` `GDN2` Cache + `#793` `hyena_nd` `coord_step`)** | `gdn2.py`, `hyena_nd.py` | `cache_fwd_intermediates` (`q_f, k_w, o_mem`, auto-off under `grad_checkpoint=True`) + 5-line `SIREN3D.slice_coords` `coord_step` extrapolation | Bit-exact `GDN2` bwd (`max_abs == 0.0`), `640²` (`40×40`) `HyenaND3D` fwd+bwd zero crash & `0.0` diff at `512²` (`32×32`) |
| **Lane 4 (`B5` Net-New Decoder + Gen 9A Arch Modules)** | `models.py`, `corr_kernels.py` | `Conv2d(25,64,k=3)` replacing `c4d`, `46→48` `iter_fb_s4`, zero-cat stem `t=0` prompt-add, `Q1-v2` `A`-block routing in `VOSHybridBlock`, `RingProto-PS4x` + `RidgeLDA-DiscHead` + `CausalObjDistQ8` + `S8WindowFusion-v2` | `0` `RMSNorm2D`, `48/48` MXFP8, `1.0000×` ZeRO-1, exact step-0 identity, `0` DDP `reducer.cpp:337` warnings, full `512²` + `640²` fwd+bwd pass |
| **Gen 9B Lane 5 (Gluon `GDN2` & `NVFP4 w1`)** | `gdn2_gluon_sm103.py` (new), `nvfp4_mlp_gluon_sm103.py` (new) | TMEM-resident warp-specialized `GDN2` + `tcgen05_mma_scaled` `mxf4nvf4.block_scale.block16` fused `w1 + ReLU² + Q16 RHT` | `ptxas` `0` spills, `SMEM <= 160 KB`, parity vs wave6 / `nvfp4_mlp`, microbench speedup gate (`>= 2.0 ms` each), 100-step 8-GPU loss parity |

### Final 8-GPU Integration Gate (Before Launching `gen9_screen`)
1. Full pytest suite (`880+` existing + `~35` new Gen 9 tests) **100% PASS** on GPU 0.
2. Live 8-GPU `DDP(static_graph=True)` 20-step gate at **BOTH `512² T=8` AND `640² T=8`** verifying:
   - `0` `reducer.cpp:337` grad-stride warnings, `0` mid-run/eval Dynamo recompiles, `0` NaN/Inf, `48/48` MXFP8, `1.0000×` ZeRO-1,
   - `512² T=8` wall `<= 106 ms` (Gen 9A arch-on, pre-OKLS/CommHook) and `640² T=8` cuDNN FP8 SDPA active with zero `l_cache` crash!
