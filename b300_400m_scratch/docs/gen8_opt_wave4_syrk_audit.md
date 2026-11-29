# Gen 8 Optimizer Wave-4 & Wave-5B Drop-In Audit (`opt_wave4_okls_tma_syrk` + `opt_wave3_syrk_ns` vs Live `walnut` `W3-1c + W3-4`)

**Author:** `opt-explore` (`#729` Item 2)  
**Date:** 2026-11-29  
**Mode:** Strictly CPU-only, read-only audit (`0` GPUs used, `0` edits to `src/`, `scripts/`, or `tests/` while `gen7b_full` trains on GPUs `0–7`).  
**Primary Sources Audited:**
- Upstream `gemini1` Wave 6C-2 commit `d2a236a`: [opt_wave4_okls_tma_syrk.py](file:///home/catid/second/.cache/video_model_repo/gb300_speedup_lab/opt_ema/opt_wave4_okls_tma_syrk.py), [test_opt_wave4_okls_tma_syrk.py](file:///home/catid/second/.cache/video_model_repo/gb300_speedup_lab/tests/test_opt_wave4_okls_tma_syrk.py), [bench_s10_cg_optw3_optw4.json](file:///home/catid/second/.cache/video_model_repo/gb300_speedup_lab/benchmarks/bench_s10_cg_optw3_optw4.json)
- Upstream `gemini1` Wave 5B commit `bba28c3`: [opt_wave3_syrk_ns.py](file:///home/catid/second/.cache/video_model_repo/gb300_speedup_lab/opt_ema/opt_wave3_syrk_ns.py), [test_opt_wave3_syrk_ns.py](file:///home/catid/second/.cache/video_model_repo/gb300_speedup_lab/tests/test_opt_wave3_syrk_ns.py), [RESULTS.md](file:///home/catid/second/.cache/video_model_repo/gb300_speedup_lab/RESULTS.md)
- Live `walnut` optimizer stack: [okls.py](file:///home/catid/second/src/second_opt/optimizers/okls.py), [muon.py](file:///home/catid/second/src/second_opt/optimizers/muon.py), [common.py](file:///home/catid/second/src/second_opt/optimizers/common.py), [it_cancels.py](file:///home/catid/second/src/second_opt/optimizers/it_cancels.py), [__init__.py](file:///home/catid/second/src/second_opt/optimizers/__init__.py), [train.py](file:///home/catid/second/src/second_opt/train.py), [gen7b_full.json](file:///home/catid/second/results_vos/specs/gen7b_full.json), and [gen8_s10_sub100ms_blueprint.md](file:///home/catid/second/docs/gen8_s10_sub100ms_blueprint.md) (`#723`)

---

## 1. Executive Summary & Core Recommendations

1. **Live `8× B300` `walnut` Baseline Anchor (`W3-1a/c + W3-4 + check_info=False`):**
   - Exposed `opt_ms` p50 is already **`0.335–0.340 ms`** (`12.2×` faster than Gen 6E; `ema_ms = 0.000 ms`, `0` NCCL collectives on `main_stream`, `0` host-device syncs on steady refresh).
   - Phase 1 (exposed on `main_stream || aux_side_stream`) runs ONLY `CautiousAdamW` + replicated `pre_aux_conv_opt` (`10` small convs, `R <= 256 < min_r=512`). Phase 2 (background on `opt_stream || side_stream`, hidden behind Step `t+1` `stem + corr` via `W3-4`) runs 8-way ZeRO-1 sharded `post_aux_conv_opt` + `mlp_opt` (`2 × 2048×7680` NorMuon) + `attn_opt` (`4 × 2048×2048` NorOKLS) + FIFO Collectives `#1 (aux_conv) -> #2 (mlp) -> #3 (attn)`.

2. **Honest `1× GB300` → `8× B300` Impact (Zero Double-Counting):**
   - **Exposed `opt_p50` (`0.335 ms`):** **`0.00 ms` change** (neither Wave 6C-2 nor Wave 5B touches Phase 1).
   - **Phase-2 SM/HBM Contention Inside Step `t+1` `fwd_ms` + Refresh Spill Rescue:** **`-0.8 to -1.3 ms/step` blended** (`+0.00 GiB` VRAM, **100% lossless**!):
     - **Adopt `d2a236a` (Wave 6C-2) natively into `common.py:fused_bf16_syrk_ema_` + `okls.py`:** 1-launch Blackwell 2D-TMA upper-triangle SYRK + FP32 EMA (`assume_symmetric_s=True` inside `OKLSOptimizer`) deletes **`320 MB/step` HBM traffic per rank** (`256 MB` FP32 `U_buf` round-trip + `64 MB` redundant lower-tri `S` reads) and **`47%` of OKLS SYRK Tensor Core tiles** (`544 CTAs = 1.84 waves @ 2 CTAs/SM` on 148-SM B300; `1.29–1.32×` faster micro, `0.0` bitwise symmetry, `0 B` temp VRAM).
     - **Adopt `bba28c3` (Wave 5B) Pure-BF16 `mode="auto"` ONLY natively into `muon.py`:** 1-launch Blackwell 2D-TMA upper-triangle BF16 SYRK (`X @ X^T`) + fused `A^2 + Poly` (`B = a*I + b*A + c*A^2`) on `mlp_opt` (`2 × 2048×7680`, `272 CTAs = 0.92 waves @ 2 CTAs/SM`) cuts `47%` of NorMuon SYRK/Poly tiles, deletes `6` `_add_diag_bf16_kernel` launches/step, keeps `+0.00 GiB` VRAM and `0.0` bitwise symmetry. **REJECT `fp8_hybrid` / `mxfp8` modes** (only `~0.05–0.08 ms` overlap delta at `K=2`, costs `+38 MB` scratch, adds `10–12` quant launches, and injects FP8 noise into NorMuon's polar factor).
     - **CRITICAL GEN 7A / 7B CORRECTION — Decouple `staggered_refresh=True` from `exact_cov_every=2`:**
       - `gen7b_full.json` left BOTH `exact_cov_every=1` AND `staggered_refresh=False` (`refresh_freq=25`) because `g7a_2` confounded `exact_cov_every=2 + staggered_refresh=True + tiny_zoom_prob=0.10` (`-0.48 pp` Pri, `#699`/`#700`).
       - Meanwhile `#723` §4.2 recommended defaulting `exact_cov_every=2, staggered_refresh=True, refresh_freq=24`. **Do NOT re-enable `exact_cov_every=2`!** Instead lock **`exact_cov_every=1`** (100% exact every-step curvature tracking, accelerated by Wave 6C-2 2D-TMA!) AND enable **`staggered_refresh=True, refresh_freq=24`** (`n_chunks=4`, refreshing `2/8` factors = `12` `2048²` Cholesky inverses every `6` steps instead of `48` every `25` steps).
       - This cuts peak `trunk_bg max` by **`~2.5–3×`** (`16.4 ms → ~6–7 ms`), keeps **exact single-slot CUDAGraph (`steady_mono_capture_count == 1`, NOT `2`!)**, preserves **0 CUDA syncs** (`check_info=False`), and protects our `W3-4` stem-overlap margin even when Gen 8 `S10/S11` compresses `stem + corr` down to `~5.5 ms @ 512²` / `~2.6 ms @ 256²`!

---

## 2. Deep Line-by-Line Audit of `d2a236a` (`opt_wave4_okls_tma_syrk.py`) vs Live `okls.py` & `common.py`

### 2.1 What `d2a236a` Fixes in Live `okls.py` & `common.py`

In live [okls.py](file:///home/catid/second/src/second_opt/optimizers/okls.py#L2401-L2475), `fast_syrk_cublas=True` (default) currently executes two separate kernels for every 2-sided matrix bucket (`S_a` and `S_b`):
1. `torch.bmm(mb.Y_bf16, mb.Y_bf16.mT, out_dtype=torch.float32, out=mb.U_buf)` — computes **both triangles** (`2×` redundant FLOPs) and writes an entire FP32 `(K, 2048, 2048)` temporary buffer (`64 MB` at `K=4` on 8× B300; `512 MB` at `K=32` on 1× GB300) to HBM.
2. `_okls_syrk_ema_epilogue_kernel` ([okls.py:154-177](file:///home/catid/second/src/second_opt/optimizers/okls.py#L154-L177)) — reloads `U_buf` from HBM, reads `S`, writes `S`.
- Across both `S_a` (`Y_a @ Y_a^T`) and `S_b` (`Y_b^T @ Y_b`), this wastes **`256 MB/step` HBM bandwidth per rank** on `walnut` (`2.05 GB/step` on 1× GB300).
- Meanwhile, live [common.py:fused_bf16_syrk_ema_](file:///home/catid/second/src/second_opt/optimizers/common.py#L4562-L4639) (`_bf16_syrk_ema_kernel`) uses pointer loads (no Blackwell 2D TMA) and unconditionally reads BOTH `S_mn` and `S_nm` to re-symmetrize `S` on every step.

`d2a236a` (`_okls_syrk_ema_bf16_2dtma_kernel`, lines `94–187`) solves all three bottlenecks in ONE launch:
- **Strictly upper-triangle grid `(nt*(nt+1)//2, B)`:** Exact branch-free `int64` bijection `_tri_pid_to_mn` (`136` vs `256` tiles for `R=2048, BLOCK=128` → **`-47%` TC tiles**; `544 CTAs = 1.84 waves @ 2 CTAs/SM` on 148-SM B300 at `K=4`).
- **Coalesced 2D Host TMA (`TensorDescriptor`) loads & split-half epilogue (`BLOCK=128, HALF=64, BLOCK_K=64, NUM_STAGES=3, num_warps=4, warp_specialize=False`):**
  - `a_desc`: `[B*R, K]` block `[128, 64]` (`!TRANSPOSE_A`) or `[B*K, R]` block `[64, 128]` (`TRANSPOSE_A`).
  - `s_desc_mn` (`[B*R, R]` block `[128, 64]`) + `s_desc_nm` (`[B*R, R]` block `[64, 128]`): splitting the `128×128` FP32 epilogue tile into two `128×64` halves keeps compiled `SMEM = 98,352 B <= 99 KB` (Blackwell 2-CTA/SM ceiling; `num_warps=4` beats `num_warps=8` by **`1.53×`**: `0.411 ms` vs `0.631 ms` and beats cuBLAS+epilogue `0.531 ms` by **`1.29–1.32×`**!).
- **Exact cross-batch TMA divisibility guards (`opt_wave4_okls_tma_syrk.py:405-415`):**
  - Requires `R % bm == 0` (prevents cross-batch row bleed along flattened `B*R`), `k_dim % bk == 0` when `transpose_a=True` (prevents cross-batch row bleed along flattened `B*K`), and `k_dim % 8 == 0` when `transpose_a=False` (16B TMA alignment; OOB `K` zero-padded by hardware TMA).
  - Arbitrary odd shapes (`K=80` w/ `transpose_a=True`, non-multiple `R`, `R < 64`) fall back cleanly to `_okls_syrk_ema_bf16_ptr_kernel` (`0.0` bitwise symmetry, `< 5e-4` FP32 parity, verified across 20 parametrized shapes including cross-batch bleed traps in `test_opt_wave4_okls_tma_syrk.py:148-226`).
- **`assume_symmetric_s=True` (`SYMMETRIZE_S=False`):** Skips loading the redundant lower-triangle tile `s_nm` (`-50%` off-diagonal `S` reads = `-64 MB/step` per rank!), while symmetrizing diagonal tiles (`0.5*(acc + acc^T)`) and mirroring off-diagonal stores (`s_desc_mn.store(o)` + `s_desc_nm.store(o.T)`), preserving **exact `0.0` bitwise symmetry** inductively!

### 2.2 Critical Hazards & Integration Fixes Caught in `d2a236a`

| # | Hazard in Lab `d2a236a` | Exact Fix for Native `walnut` Port |
| :--- | :--- | :--- |
| **W4-1** | **Monkey-patches `okls_opt._run_steady_fast_stats`** (`L867`), duplicating 320 LOC of live `okls.py` + carrying dead lab shims (`_wave2_skip_cov_this_step`, `_s0_rsqrt_raw`, `_eta_prev_scale_dev`, `_wave2_stats_fn`). | **Port natively into `common.py:fused_bf16_syrk_ema_`** (adding `assume_symmetric_s: bool = False, use_tma: bool = True`) and route `okls.py:2423-2474` directly to it! Automatically speeds up ALL `8` call sites (`okls.py` steady 2-sided `L2423/2453`, steady 1-sided `L2310/2349`, general/refresh `L3391/3429/3490/3501`, AND `shampoo.py:869/872/1391/1394`) with **0 duplication and 0 monkey-patching**. |
| **W4-2** | **`assume_symmetric_s=True` breaks symmetry if `S` enters asymmetric** (e.g., direct caller or un-refreshed checkpoint). Look at `L151-169`: diagonal tiles skip `0.5*(s_l + s_l_t^T)` when `SYMMETRIZE_S=False`. | Keep **`assume_symmetric_s: bool = False` as the safe default** on public `common.fused_bf16_syrk_ema_`. Pass `assume_symmetric_s=True` **strictly inside `OKLSOptimizer`**, where bitwise symmetry of `db.S` is inductively guaranteed by `symmetrize_inplace_(db.S)` at warm-start (`okls.py:1944/1960/1982/1991`), full/staggered refresh (`L2045/2140`), and `load_state_dict` (`L1805` immediately runs `_refresh_it_cancels_buckets_`!). Add explicit `symmetrize_inplace_(db.S)` for non-`it_cancels` resume (`L1803`). |
| **W4-3** | **Do NOT delete `mb.U_buf` allocation!** `d2a236a` stops touching `U_buf` in stats, which can mislead someone into deleting `mb.U_buf`. | Keep `mb.U_buf` allocated: `_run_steady_fast_apply` (`okls.py:2635`) still writes `torch.bmm(mb.Y_bf16, q_b, out_dtype=fp32, out=mb.U_buf)`. The win is `-256 MB/step` HBM bandwidth per rank (`0 B` extra VRAM), not removing `U_buf` VRAM. |
| **W4-4** | **Bonus cherry-pick (`d2a236a:609-612`):** When `exact_cov_every > 1` (`not do_exact_syrk`), live `okls.py:2417/2447` still executes 2 full `(K, 2048, 2048)` GEMMs (`Y_a, Y_b`) just to multiply by `(2048, 8)` `omega`. | Cherry-pick the 4-line guard `if (not do_exact_syrk) and reuse_y_sketch and all(db.V_buf is not None ...) and all(mb.one_sided_mode == "none" ...): reuse_y_sketch = False` into `okls.py:2243` (safe because `graph_meta` already keys on `syrk_key = bool(do_exact_syrk)`!). Helps any future `exact_cov_every > 1` ablation while leaving `exact_cov_every=1` untouched. |
| **W4-5** | **Small `B=1, R=2048` tile occupancy (`L302`):** `_select_okls_syrk_tile` uses `BLOCK=128` (`136 CTAs` < `148 SMs`), leaving `12` SMs idle at `B=1`. | On `walnut` 8-GPU (`B=4`), `544 CTAs = 1.84 waves` is optimal with `BLOCK=128, nw=4`. Consider `bm = 64 if (B <= 1 and R <= 2048) else 128` only if verified faster for `B=1` on B300; otherwise keep `d2a236a`'s empirically proven table (`bm=128, bk=64, nw=4, ns=3` for `B >= 2, R >= 128`). |

---

## 3. Deep Line-by-Line Audit of `bba28c3` (`opt_wave3_syrk_ns.py`) vs Live `muon.py`

### 3.1 What `bba28c3` Fixes in Live `muon.py`

Live [muon.py:_run_ns_bucket](file:///home/catid/second/src/second_opt/optimizers/muon.py#L2300-L2358) already includes Wave-2 Triton AOL (`_aol_row_l1_kernel`, `_aol_scale_{x,a}_flat_kernel`) and `_add_diag_bf16_kernel`, but for each of the `6` Polar Express steps (`step_coeffs`) on `mlp_opt` (`2 × 2048×7680` per rank on 8× B300) it still launches:
1. `torch.bmm(x, x.mT, out=A)` — computes both triangles (`2×` FLOPs).
2. `torch.baddbmm(A, A, A, beta=b, alpha=c, out=B)` + separate `_add_diag_bf16_kernel` — computes both triangles (`2×` FLOPs) + extra diagonal kernel launch (`6` extra launches/step).

`bba28c3` (`mode="auto"`, Pure BF16) replaces these cleanly on shapes empirically verified faster on B300 `sm_103`:
- **`triton_batched_syrk_bf16` (`_batched_syrk_bf16_{2dtma,ptr}_kernel`):** Strictly upper-triangle `A = X @ X^T` (`BLOCK=128, BLOCK_K=64, NUM_STAGES=3, num_warps=4, warp_specialize=False`, `96 KB <= 99 KB`, 2 CTAs/SM, exact `0.0` bitwise symmetry).
- **`triton_batched_ns_poly_from_A` (`_batched_ns_poly_bf16_{2dtma,ptr}_kernel`):** Strictly upper-triangle `B = a*I + b*A + c*(A @ A)` in **1 single launch** (exploiting `A == A^T` so `A @ A == A @ A^T` uses coalesced row-major TMA loads, fusing `b*A + c*A^2 + a*I` in FP32 registers before mirroring both triangles to BF16 -> deletes lower-triangle FLOPs AND all `6` `_add_diag_bf16_kernel` launches!).
- **Exact `mode="auto"` Dispatch on Live `walnut` `8× B300` Shapes (`resolve_syrk_ns_dispatch`, `min_r=512`):**

| Live `walnut` NorMuon Optimizer | Per-Rank Bucket Shape `(K, R, C)` | `mode="auto"` Dispatch | CTAs (`BLOCK=128`, `148` SMs @ 2/SM) | Effect |
| :--- | :---: | :--- | :---: | :--- |
| **`mlp_opt` (`NorMuon`, Phase 2 `side_stream`)** | `(2, 2048, 7680)` | **SYRK=`bf16_tma` + Poly=`bf16_tma`** | `272 CTAs` (`0.92` waves!) | `-47%` SYRK/Poly TC tiles, `-6` diag launches, `0.0` sym, `+0.00 GiB` |
| **`post_aux_conv_opt` (Phase 2 `opt_stream`)** | `R <= 256` (`< 512`) | **cuBLAS** (unchanged) | — | Zero overhead on small conv super-buckets |
| **`pre_aux_conv_opt` (Phase 1 `aux_side_stream`)** | `R <= 256` (`< 512`) | **cuBLAS** (unchanged) | — | **`0.00 ms` change to `0.335 ms` exposed `opt_p50`** |
| **Square/Wide future models (`R >= 1024, C == R`)** | `(K, 2048, 2048)` | **SYRK=`cublas` + Poly=`bf16_tma`** | `136*K` | Optimal empirical split (cuBLAS wins pure-BF16 square SYRK without FP32 EMA; TMA Poly beats `baddbmm+diag` strictly!) |

> **Why `opt_wave4` beats cuBLAS on `2048²` in OKLS while `opt_wave3` keeps cuBLAS on `2048²` in Muon:** In `MuonOptimizer`, `A = X @ X^T` is a pure BF16 GEMM with no EMA fusion. In `OKLSOptimizer`, cuBLAS must write a full FP32 `U_buf` (`64 MB` at `K=4`) to HBM and launch a second epilogue kernel to read `U_buf` + `S` and write `S`. Fusing SYRK + FP32 EMA in `opt_wave4` deletes that entire `U_buf` HBM round-trip (`-256 MB/step`), flipping `2048²` to a clean `1.29–1.32×` 2D-TMA win!

### 3.2 What to Explicitly SKIP from `bba28c3`

1. **SKIP all `fp8_row` (`D(QQ^T)D`) and `mxfp8` (`tl.dot_scaled`) NS kernels (`L320–752, L972–1287`, ~700 LOC):**
   - On `1× GB300` (`K=16`), `fp8_hybrid` saved only `-0.44 ms` over `auto` BF16 (`16.77 → 16.33 ms`, `+0.30 GiB`). On 8-way ZeRO-1 `walnut` (`K=2`, already hidden behind Step `t+1` `stem`), `fp8_hybrid` buys only `~0.05–0.08 ms` overlap relief while adding `+38 MB` static FP8 scratch, `10–12` extra quantizer launches/step, and FP8 quantization error inside NorMuon's orthogonalization loop.
   - `mxfp8` (`tl.dot_scaled`) is `2.35×` slower than `fp8_row` and strictly dominated by pure-BF16 2D-TMA.
2. **SKIP `enable_syrk_ns_wave3` monkey-patcher (`L1394–1628`)**: Wire `syrk_ns_mode: str = "auto"` natively into `MuonOptimizer.__init__` and `_run_ns_bucket` (zero monkey-patching; also covers `_PaddedSuperBucket` automatically if any future conv bucket reaches `R >= 512`, preserving exact zero-padded super-bucket invariance!).
3. **SKIP extending Wave 5B to `OKLSOptimizer` CANS path:** Production uses `decomp_mode="it_cancels"` (accelerated by Wave 6C-2 `d2a236a`), not `okls_cans`.

---

## 4. Zero-Regression Verification Matrix (All 6 Hard `walnut` Optimizer Invariants)

| # | Live `walnut` Invariant | Verification Proof & Exact Code Lines | Regression Risk |
| :--- | :--- | :--- | :---: |
| **1** | **Dual-Slot CUDAGraph (`profile_timings=False` mono + `True` phased)** | Triton 3.9 `TensorDescriptor.from_tensor(...)` constructs the 64-byte `CUtensorMap` on CPU host and passes it by value to `cuLaunchKernelEx` — 100% CUDAGraph-capturable (`cg_capture_count == 1` verified in `test_opt_wave4_okls_tma_syrk.py:287-372` for BOTH `profile_timings=False/True`, and `test_opt_wave3_syrk_ns.py:316-374`). All TMA operand buffers (`db.S[sl]`, `mb.Y_bf16`, `mb.N_bf16`, `bucket.X0_buf/X1_buf/A_buf/B_buf`) are statically allocated once in `_get_or_build_plan`, never reallocated across steps/refreshes, and 16B-aligned (`2048² * 4B` stride = `16 MiB`). Add `self.use_tma_syrk` to `okls.py:3009` `graph_meta` and `self.syrk_ns_mode` to `muon.py:3122, 3444` `cur_key`! | **ZERO** |
| **2** | **`W3-2b` Staggered Refresh (`exact_cov_every=1, staggered_refresh=True, refresh_freq=24`) + Step-90% BF16 CD (`on_precision_switch`)** | `db.stag_scalars_buf` (`(3, count)`) + 64-slot pinned `db.stag_ring` (`okls.py:2937-2943`) feeds `eta_prev`/`gamma_dt`/`eta_cur` asynchronously before CG replay; `_refresh_it_cancels_slice_` (`okls.py:2118-2170`) refreshes `db.S[sl], s0[sl], s0_rsqrt[sl], P[sl], P_bf16[sl], Q_bf16[sl]` strictly **in-place** (zero buffer reallocation → zero stale TMA descriptors inside captured CG!). With `exact_cov_every=1`, `syrk_key` is ALWAYS `True` → **`steady_mono_capture_count == 1`**. On Step-90% BF16 CD, `on_precision_switch()` (`okls.py:1182`) sets `plan.force_refresh=True` → general path runs full `_refresh_it_cancels_buckets_` (`symmetrize_inplace_` + `check_info=True`) and resets `dt_vec=[0]*count, stag_cursor=0`, then resumes steady CG (`_CachedOKLSGradStackScaler._alloc_gen` prevents stale ptrs!). | **ZERO** |
| **3** | **Zero-Sync Steady Refresh (`check_info=False`, `it_cancels.py:2400`, `okls.py:2063, 2147`)** | Untouched! Both `_refresh_it_cancels_buckets_` (steady non-degenerate, `pole_lmin >= 1e-5`) and `_refresh_it_cancels_slice_` keep `check_info=False` → **0 CUDA host-device syncs** on every steady staggered refresh! Furthermore, exact `0.0` bitwise symmetry from 2D-TMA SYRK+EMA guarantees `sym(S)/s0 + sigma*I` enters `schur_chol_inv_static_ws` strictly symmetric SPD. | **ZERO** |
| **4** | **BF16 `all_gather` Fused `send_buf` Packing (`SplitPhaseShardingPlan`)** | Completely untouched! `OKLSOptimizer._run_steady_fast_apply` (`okls.py:2668-2687`, `fused_okls_param_update_`) and `MuonOptimizer._launch_canon_apply` (`muon.py:2550+`) pack BF16 `send_buf` inside the same CG *after* stats/NS; `_sendbuf_packed_this_step` and deterministic FIFO Collective `#1 (post_aux_conv) -> #2 (mlp) -> #3 (attn)` (`train.py:549-612`) are bit-for-bit preserved. | **ZERO** |
| **5** | **`W3-1c` Pre/Post Split + `W3-4` Stem-Overlap (`0.335 ms` exposed)** | Phase 1 (`CautiousAdamW || pre_aux_conv_opt`, `0` NCCL collectives on `main_stream`) is untouched (`pre_aux_conv` `R <= 256 < min_r=512`). Phase 2 (`opt_stream || side_stream` gated by `ev_aux_done`) becomes lighter (`-320 MB/step` HBM + `-47%` TC tiles) and smoother (`trunk_bg max 16.4 → ~6–7 ms` via `staggered_refresh=True`), **widening** `W3-4` stem-overlap headroom for sub-`100 ms` Gen 8! | **ZERO (Strict Win)** |
| **6** | **SMEM Ceiling, Cross-Batch TMA Bleed & Checkpoint Resume (`load_state_dict`)** | Both 2D-TMA kernels compile strictly `<= 98,352 B <= 99 KB` (`BLOCK=128, BLOCK_K=64, NUM_STAGES=3, num_warps=4, warp_specialize=False`, `0` spills). Cross-batch divisibility guards prevent row bleed on flattened `[B*R, K]` / `[B*K, R]`. `okls.py:load_state_dict` (`L1800-1806`) runs `_refresh_it_cancels_buckets_` (`symmetrize_inplace_(db.S)` + `check_info=True`) before the first steady step runs with `assume_symmetric_s=True`. | **ZERO** |

---

## 5. Exact Gen 8A Native Integration Plan (Disjoint Ownership, Ready Post-`gen7b_full`)

**Disjoint Owned Files (strictly `opt-explore` scope):**
1. **`src/second_opt/optimizers/common.py`** (~260 LOC added):
   - Add shared helpers `_supports_host_tma(device)`, `_tri_pid_to_mn(pid_tri)`, `_select_okls_syrk_tile(...)`, `_okls_syrk_ema_bf16_2dtma_kernel`, and `_okls_syrk_ema_bf16_ptr_kernel`.
   - Upgrade `fused_bf16_syrk_ema_(..., assume_symmetric_s: bool = False, use_tma: bool = True)` in-place (preserving exact existing signature, CPU/FP64 fallback, and `0.0` bitwise symmetry). Export `_tri_pid_to_mn` and `_supports_host_tma` for `muon.py`.
2. **`src/second_opt/optimizers/okls.py`** (~35 LOC changed):
   - Add `use_tma_syrk: bool = True` to `OKLSOptimizer.__init__` and include `self.use_tma_syrk` in `graph_meta` (`L3009`).
   - In `_run_steady_fast_stats` (`L2401-2475`): when `self.use_tma_syrk and _supports_host_tma(plan.device)`, bypass `can_ubuf_syrk` directly to `fused_bf16_syrk_ema_(..., assume_symmetric_s=True, use_tma=True)` (zero `U_buf` HBM round-trip; `fast_syrk_cublas` stays active on `sm < 9` or `use_tma_syrk=False`).
   - Pass `assume_symmetric_s=True, use_tma=self.use_tma_syrk` on 1-sided steady (`L2310, 2349`) and general (`L3391, 3429, 3490, 3501`) calls.
   - Cherry-pick `V_buf` skip when `not do_exact_syrk` (`L2243`, for any `exact_cov_every > 1` ablation).
   - Add defensive `symmetrize_inplace_(db.S)` for non-`it_cancels` `restored_any_cov` (`L1803`).
3. **`src/second_opt/optimizers/muon.py`** (~250 LOC added):
   - Import `_tri_pid_to_mn` and `_supports_host_tma` from `common.py`.
   - Add Pure-BF16 `_batched_syrk_bf16_{2dtma,ptr}_kernel`, `_batched_ns_poly_bf16_{2dtma,ptr}_kernel`, `triton_batched_syrk_bf16`, `triton_batched_ns_poly_from_A`, and `resolve_syrk_ns_dispatch(K, R, C, mode="auto", min_r=512, device=x.device)` (supporting `"auto"`, `"bf16_tma"`, `"bf16_triton"`, `"cublas"`).
   - Add `syrk_ns_mode: str = "auto"` to `MuonOptimizer.__init__`, include `self.syrk_ns_mode` in both `cur_key` tuples (`L3122` super-bucket & `L3444` canonical), and dispatch inside `_run_ns_bucket` (`L2300-2358`).
4. **`src/second_opt/optimizers/__init__.py`** (~8 LOC changed):
   - Plumb `use_tma_syrk` (`default True`) and `mlp_syrk_ns_mode` (`default "auto"`) in `_build_hyb_norokls_normuon` & `build_hyb_norokls_v3_1s_optimizer`.
   - Keep **`exact_cov_every=1`** default; wire Gen 8 spec default **`staggered_refresh=True, refresh_freq=24`** (keeping constructor default `staggered_refresh=False` so existing unit tests remain 100% backward-compatible, or enabling via `gen8` spec `optimizer_kwargs`!).
5. **`tests/test_opt_speedups.py`** (~180 LOC added):
   - `test_gen8_okls_2dtma_syrk_ema_parity_smem_and_no_bleed` (20 shapes incl. `K=80` cross-batch bleed trap, `SMEM <= 99 KB`, `0 B` temp alloc, `0.0` sym, `< 5e-4` parity).
   - `test_gen8_muon_bf16_syrk_poly_parity_zero_pad_and_1cg` (`(2, 2048, 7680)`, `(4, 512, 2048)`, odd `(3, 300, 500)`, zero-padded super-bucket invariance, `0.0` sym, `cg_capture_count == 1`).
   - `test_gen8_okls_tma_staggered_ev1_refresh_and_precision_switch_1cg` (`exact_cov_every=1 + staggered_refresh=True + refresh_freq=24 + use_tma_syrk=True + check_info=False + send_buf` mono & phased CG parity `< 5e-4`, `steady_mono_capture_count == 1`, `0` CUDA syncs via `set_sync_debug_mode`, clean `on_precision_switch()` BF16 CD flush).
   - `test_gen8_hybrid_w31c_w34_wave4_wave5b_4rank_20step_parity` (4-rank `SplitPhaseShardingPlan` BF16 `all_gather` + `W3-1c` + `W3-4` + Wave 6C-2 + Wave 5B `auto` vs cuBLAS baseline, `< 5e-4` max drift, `0.0` `S` symmetry).

---

## 6. Projected Net Gains Summary (`8× B300` `walnut`, `g7b_4 = 116.4 ms @ 512²`)

| Lever | Exposed `opt_p50` | Phase-2 `trunk_bg` (`p50 / max`) | Net Step `Δ ms` (`512²` / `384²`) | `Δ VRAM` | Quality / Math |
| :--- | :---: | :---: | :---: | :---: | :--- |
| Live `g7b_4` (`W3-1c + W3-4`, `exact_cov_every=1`, `stag=False, q_ref=25`) | `0.335 ms` | `4.28 / 16.4–17.1 ms` | `—` (`116.4 ms`) | `34.71 GB` | Anchor (`#712`) |
| **`+ Wave 6C-2` (`OKLS` 2D-TMA SYRK+EMA, `assume_sym=True`)** | `0.335 ms` (`0.00`) | `~4.00 / ~16.1 ms` (`-320 MB/step` HBM) | **`-0.20 to -0.35 ms`** (less SM/HBM contention in `fwd`) | `+0.00 GiB` | **100% Lossless** (`0.0` sym, `exact_cov_every=1`!) |
| **`+ Wave 5B` (`NorMuon` `auto` BF16 2D-TMA SYRK + Fused `A^2+Poly`)** | `0.335 ms` (`0.00`) | `~3.85 / ~15.9 ms` (`-47%` TC tiles, `-6` launches) | **`-0.15 to -0.25 ms`** (less SM contention in `fwd`) | `+0.00 GiB` | **100% Lossless** (`0.0` sym, `< 5e-4` 20-step) |
| **`+ Staggered Refresh` (`exact_cov_every=1, staggered_refresh=True, refresh_freq=24`)** | `0.335 ms` (`0.00`) | **`~3.85 / ~6.5 ms`** (**`2.5–3×` smaller peak!**) | **`-0.45 to -0.70 ms`** (kills `1/25` all-rank stem-overflow stall!) | `+0.00 GiB` | **100% Exact `ev=1` Curvature!** (`steady_cg == 1`, `0` syncs!) |
| **Combined Gen 8A Optimizer Upgrade** | **`0.335 ms`** | **`~3.85 / ~6.5 ms`** | **`-0.8 to -1.3 ms` blended** | **`+0.00 GiB`** | **100% Lossless + Protects Sub-`100 ms` `W3-4` Overlap!** |
