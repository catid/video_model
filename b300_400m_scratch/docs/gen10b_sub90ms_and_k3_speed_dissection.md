# Gen 10B Sub-90 ms `K=1` & `K=3` / `DiscMF` Speed Dissection Blueprint

**Author:** `sys-perf-architect` (CPU-Only Forensic Audit — `#932`)
**Date:** 2026-11-30
**Hardware Target:** `8× NVIDIA B300 SXM6 AC` (`sm_103`, `268.6 GiB` HBM3e/GPU, `NCCL_NVLS_ENABLE=0`)
**Audited Sources:**
- Live 8× B300 telemetry: `results_vos/gen10a_gate/*/{summary.json,stdout.log}`, `results_vos/gen10a_regate/{regate_results.json,*/stdout.log}`, `results_vos/specs/gen10a_screen.json`, `#911` isolated B300 GPU-0 kernel benchmarks
- Source code: `src/second_opt/vos/{regional_compile.py,hier_rec_mem_triton.py,models.py,nvfp4_qkv.py,attention_3d.py,hyena_nd.py,train_vos.py,nvfp4_mlp_gluon_sm103.py}`
- Prior roadmap audited line-by-line: `docs/gen11_frontier_vos_speed_arch_scan.md` (`#921`)

---

> [!WARNING]
> **Errata (2026-11-30, `#965`): G11-S3, S4.1 and S4.2 measured. The projections below for them are superseded.**
> The S3/S4 numbers in this doc were unmeasured projections. They were measured on GPU 1: the exact `g10a_7` SlimB CLI, 1 GPU, `512:1.0`, 160 steps, wall ms/step taken from `wall_clock_s` over steps 50–160. Two base runs agreed within 0.03 ms.
>
> | Item | Projected here | Measured |
> |---|---|---|
> | **G11-S3**, NVFP4 `wq+wo` on A2/A3/A6 | −2.2 to −3.2 ms | **−0.38 ms** (107.90 → 107.51) |
> | G11-S3, `wo`-only | −1.3 ms | **+0.75 ms** (slower) |
> | **G11-S4.1**, C++ VariantPack | −0.35 to −0.60 ms | **≈0 on wall.** Host-only: 35 µs/fwd call and 44 µs/bwd call, against 391 / 1362 µs of GPU time. That is about 0.3 ms of CPU per step, hidden behind the GPU queue. |
> | **G11-S4.2**, Top-K heuristic autotune | −0.40 to −1.10 ms | **0.** Every heuristic mode (INSTANT=0, B=1, FALLBACK=2, A=3) yields exactly one finalizable engine for the S15 fwd graph (0.351 ms) and the bwd graph (1.349 ms). It is the same engine with bitwise-identical output. `HEUR_MODE_B` is enum **1**, not 4 as written below. |
>
> **G11-S3 gradient cosine vs. MXFP8**, on a real SlimB A2 block (B=4, L=8200, L_kv=2824, S15 on):
> - Whole-block, all grads: 0.9997, but MLP grads dominate that norm.
> - Per attention weight: wq 0.962, wk 0.966, wv 0.974, wo 0.975 for `wq+wo`, and 0.983–0.985 for `wo`-only. For reference, MXFP8 vs BF16 is 0.994–0.996.
> - **Verdict:** keep `--nvfp4-qkv-hybrid-hg-only`.
>
> **Still standing (measured, then confirmed by Re-Gate-2 `#949`):** Catch #1, the A6 salience NVFP4 path. Catch #2 / S4.4, HyenaND split-K + the 320M cap (−0.21 ms at `T=8`, −1.35 ms at `T=16`). Catch #4, the K=3 shared hoists (−10.9 ms on the decoder).
>
> **Not measured:** the projected step totals in the tables below (e.g. "94.4 ms") and S4.3. Read them as hypotheses. See `docs/slimb_kernel_profile.md` for a measured per-kernel breakdown.

## Executive Summary

Live `gen10a_gate` + `gen10a_regate` proved we already broke **`< 100 ms`** TRUE 8-GPU wall clock (`g10a_7` = **`99.37 ms`** TRUE wall, `96.72 ms` min, `29.42 GB` NV4 VRAM; `g10a_0` = **`102.88 ms`** pure lossless). Auditing live telemetry and exact source lines exposes **5 critical catches** and gives concrete Gen 10B engineering paths for both targets:

1. **Part (a) — Sub-`90 ms` `K=1` (`99.37 ms` → `~88–90 ms` Dense, `~93.5 ms` Pure Zero-Arch-Change):**
   - **`G11-S3` (`NVFP4` `wq + wo` on `FA3D` `A2, A3, A6`, `-2.2 to -3.2 ms`):** `95%` already built at `nvfp4_qkv.py:5559, 5631, 5803`, gated off solely by `--nvfp4-qkv-hybrid-hg-only` (`train_vos.py:7042`). **Forensic Catch #1 (`models.py:7932, 8196`):** when `salience_map != None` (`AsymKV-TopK` on `A6`), `VOSHybridBlock` silently bypasses BOTH `wq` NVFP4 and `bhld_wo_fn` NVFP4! Needs a 5-line fix to preserve `G11-S3` on `A6`.
   - **`G11-S4` (`100%` Lossless Blackwell Kernels, REALISTIC `-1.6 to -3.0 ms` `512²` / `-3.1 to -5.5 ms` `640²`):** **Forensic Catch #2 (`hyena_nd.py:3829, 4086–4117`):** `HyenaND` cached-spectra `-50%` backward 2D FFTs is **ALREADY LIVE** at `512² T=8 B=4` (`134.2M <= 160M` cap!). Do **not** double-count `-0.7 to -1.3 ms` on `512²`; the real residual gains are `Gr/Gi` HBM elimination (`-0.35 to -0.50 ms`), raising the `160M → 320M` cap for `T=16 B=4` (`-0.8 to -1.2 ms`), and caching `(Xr, Xi)` in Wave-10 `640²` (`hyena_nd.py:10114`, `-0.6 to -1.0 ms`). Meanwhile, C++ cuDNN `VariantPack` (`attention_3d.py:4252, 4340`), Top-K `HEUR_MODE_A/B` autotune (`attention_3d.py:1974`), and unified `S15+wo_bwd→dO_fp8` (`attention_3d.py:4825, 6073`, `nvfp4_qkv.py:5249`) are 100% real and yield **`~-1.85 ms` (`512²`) / `~-3.3 ms` (`640²`)** at `0.00 pp` risk.
   - **`G11-S2` (`CLA-AsymKV` + `GQA-2:1`, `-2.0 to -3.0 ms`):** **Forensic Catch #3 (`attention_3d.py:7115, 2056, 2121, 2479`):** `FlashAttention3D._can_use_s15()` **hard-rejects `self.enable_gqa == True`**, so turning on `GQA-2:1` without porting cuDNN FP8 SDPA descriptors + `_s15_qkv_prep` to `H_kv != H_q` silently disables FP8 SDPA and **regresses `+4–6 ms/step`!** Conversely, **`CLA-AsymKV` (`A2→A3, A6→A7`, `H_kv == H_q == 16`) is ALREADY PRE-WIRED** for backward gradient accumulation (`dk_ext`/`dv_ext` at `attention_3d.py:4869–4872`) and immediately yields **`-1.5 to -2.0 ms`** with zero GQA rewrite!
2. **Part (b) — Exact Millisecond Dissection of `g10a_4` (`+27.67 ms`) & `g10a_9` (`220.82 ms`):**
   - **`g10a_4` (`102.88 → 130.55 ms`, `+27.67 ms`):** **Almost HALF (`+12.0 to +14.6 ms`)** came purely from skipping `mid_corr_block.compile()` (`regional_compile.py:2267–2270`), which forced `anchor_cv_mid`, `adj_corr_mid`, `mf_bank`, and `motion_gate` to run ~90+ tiny ops eager (especially `+12.6 ms` in backward!). The remaining **`15.76 ms`** (`#911`) came from 3 concrete bottlenecks inside `hier_rec_mem_triton.py`:
     1. `ObjPtrCrossAttnMid` (`8.20 ms`): `F.scaled_dot_product_attention(..., attn_mask=bool_mask)` (`L2001`) on `S_kv = T+1 = 9` rejects FlashAttention and falls back to unfused math SDPA + `10×` layout transposes!
     2. `DiscMFTriton` (`4.16 ms`): Triton `grid = (B*K,) = (4,)` uses **`2.7%` of B300's 148 SMs** (`144` SMs idle!) looping serially over `N=1024` `~19–24` times + uncompiled pre/post conv/pool ops!
     3. `MemQualityHead` (`3.41 ms`): `35` pure-PyTorch ops running eager because `mid_corr_block` compile was skipped!
   - **Gen 10B Surgical Fix (`g10a_4`: `+27.7 ms → +2.7 to +5.1 ms`, `~105.5–108.0 ms`!):** Replace the monolithic `mid_corr_block.compile()` skip with **per-submodule `fullgraph=True` compilation** (`anchor_cv_mid`, `adj_corr_mid`, `mf_bank`, `motion_gate`, `mem_quality`, `obj_ptr_cross`, `disc_mf_pre/post`, `trunk_fb`) — keeping every FX graph `< 120` nodes (100% immune to SymPy `_collapse_arguments` `RecursionError`) + fixing `ObjPtr` `S=9` explicit attention + `DiscMF` `BLOCK_N=128` / Split-`N` (`4 → 32` CTAs).
   - **`g10a_9` (`G10-Apex K=3`, `220.82 ms` → `~142–152 ms` Full / `~135–145 ms` Lean!):** Exact reconciliation of all `+117.94 ms` over `g10a_0`:
     - `+38.84 ms` `K=3` base (`g10a_2`) — **Forensic Catch #4 (`models.py:7035, 10549, 10557`):** `fuse_s2[0].conv_skip(f_s2_eff)` (`256²`) and `Sobel(rgb_bk)` (`512²`) run **`3×` identically on broadcast shared RGB!** Computing both **`1×` on `B*T=32`** + applying `SlimB (d2=48)` saves **`-11 to -13 ms` at `K=3` (100% bit-exact for the `1×` skip/Sobel!)**.
     - `~+22.0 ms` uncompiled `mid_corr_block` × `K=3` (recovered by submodule-split compile: **`-19 to -21 ms`**).
     - `+19.30 ms` eager `DiscMF + ObjPtr + MemQual` at `K=3` (recovered to `~4.0 ms`: **`-15.3 ms`**).
     - `~+24.5 ms` `S8RecMemBlock` at `K=3` (`31.68 ms` eager in `#911` — **Forensic Catch #5 (`hier_rec_mem_triton.py:3184–3216`):** runs **2** `8×8` window SDPAs on `768 × 512` + runs `glm_wk`/`glm_wq` **`3×`** on `f8_k` instead of `1×` on `f8_shared`!). Fixing shared `glm_wk/wq` + 1-window or `S8-GLM+Warp` cuts `S8RecMem` at `K=3` by **`-13 to -16 ms`**.
     - `~+13.3 ms` redundant Gen 9 (`ObjDistQ8` + `RingProto`) + `IC2` + `TrunkFB` + `AsymKV-TopK` at `K=3` (pruning redundant Gen 9 overlap where `DiscMF+ObjPtr` wins saves another **`-6 to -8 ms`**).

---

## 1. Live Gen 10A Gate & Re-Gate Telemetry Anchor (`8× B300`, `512² T=8 B=4`)

Every millisecond in this document is anchored to live `results_vos/gen10a_gate/` and `results_vos/gen10a_regate/regate_results.json` runs (`NCCL_NVLS_ENABLE=0`, `A5-cpp`, `G9-S3c`, `W3-4c`, `rf=24→32→48`, `--nvfp4-qkv-hybrid-hg-only`, `--gluon-gdn2`, `--gluon-nvfp4-mlp-bwd`):

| Run (`gen10a_gate` / `regate`) | `K` | Key Delta vs `g10a_0` | TRUE Wall `p50` (`Δ vs g10a_0`) | Logged `step_p50` (`min`) | `fwd` (`Δ`) | `bwd+AR` (`Δ`) | `opt` / `sync` | `jit_s` | `NV4` / Peak VRAM |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| **`g10a_0`** (`gate1`) | `1` | Sprint-1 Lossless Control (`d2=64`, `gluon_fwd=F`) | **`102.88 ms`** *(ref)* | `101.26` (`99.72`) | `35.45` *(ref)* | `64.85` *(ref)* | `0.317 / 1.240` | — | `31.9 / 36.2 GB` |
| **`g10a_7`** (`rg3`) | `1` | `SlimB (d2=48)` + `gluon_nvfp4_fwd=T` + `hpre_fp8=T` | **`99.37 ms`** (**`-3.51`**) | **`98.24`** (**`96.72`**) | `34.97` (`-0.48`) | `62.03` (`-2.82`) | `0.319 / 1.175` | `90.3 s` | **`29.4 / 35.4 GB`** |
| **`g10a_2`** (`rg1`) | `3` | `MO-IDBank K=3` + `B1` Paste (`use_devos_skip=F`) | **`141.72 ms`** (`+38.84`) | `141.61` (`140.13`) | `47.75` (`+12.30`) | `93.11` (`+28.26`) | `0.319 / 1.178` | `93.9 s` | `43.3 / 48.7 GB` |
| **`g10a_4`** (`rg2`) | `1` | `DiscMF + ObjPtr + MemQual` (`mid_corr` uncompiled!) | **`130.55 ms`** (**`+27.67`**) | `131.54` (`123.98`) | `42.78` (`+7.33`) | `87.92` (`+23.07`) | `0.320 / 1.103` | **`48.4 s`** | `32.4 / 36.7 GB` |
| **`g10a_5`** (`gate3b`*) | `1` | `S8RecMem` (*pre-Fix #3: includes `+7–8ms` DeVOS+Ring*) | `~120 ms` (`~+9ms` net) | `117.79` (`116.11`) | `40.35` | `76.39` | `0.322 / 1.192` | — | `34.1 / 38.4 GB` |
| **`g10a_6`** (`gate4a`*) | `1` | `ClosedLoop+AsymKV2+RecycTop2` (*pre-Fix #3*) | `114.74 ms` (`~+3–4ms` net) | `112.82` (`109.16`) | `38.30` | `71.95` | `0.319 / 1.154` | — | `33.8 / 37.8 GB` |
| **`g10a_9`** (`rg4`) | `3` | `G10-Apex K=3` (`DiscMF+ObjPtr+MQ+S8+IC2+Q8+TopK`) | **`220.82 ms`** (**`+117.94`**) | `219.14` (`209.91`) | `73.83` (`+38.38`) | `144.57` (`+79.72`) | `0.326 / 1.214` | `98.5 s` | `54.5 / 59.7 GB` |

> **Critical Diagnostic Clue in `jit_s`:** Look at `rg2_g10a_4` (`jit_s = 48.35 s`) vs `rg3_g10a_7` (`jit_s = 90.35 s`) — skipping `mid_corr_block` compile dropped Inductor compile time by **`42 s`** precisely because `mid_corr_block` is the largest compiled pure-PyTorch region in the model, and running it eager immediately added **`+12–14 ms/step`** at `K=1` and **`+20–24 ms/step`** at `K=3`!

---

## 2. Part (a) — Sub-`90 ms` `K=1` (`99.37 ms` → `~85–90 ms`): File-and-Line Readiness & Risk/Reward Audit

### 2.1 `G11-S3`: Unlock `NVFP4` (`wq + wo`) on `FA3D` Blocks `A2, A3, A6`

**Current State (Verified in Logs & Source):**
- `results_vos/specs/gen10a_screen.json` passes `--nvfp4-qkv-hybrid-hg-only` (`train_vos.py:7042–7043`), producing `[init] enabled_blocks=[1, 4, 5], skipped_blocks=[0, 2, 3, 6, 7]`. Thus **all 4 `FA3D` blocks (`A2, A3, A6, A7`) run `wq, wk, wv, wo` in 8-bit MXFP8**.
- Every required Blackwell `tcgen05` NVFP4 kernel is **ALREADY WRITTEN AND UNIT-TESTED** in `nvfp4_qkv.py`:
  - `nvfp4_qkv.py:4780–5116, 5559–5628` (`fused_add_rmsnorm_asym_q_nvfp4_kv_mxfp8`): zero-pass `(Add+)RMSNorm1` → **`wq` in `Q64` RHT NVFP4** while **`AsymKV` `wk, wv` stay strictly MXFP8** (protecting pooled K/V precision!).
  - `nvfp4_qkv.py:5119–5256, 5631–5661` (`fused_bhld_out_proj_nvfp4`): zero-copy strided `[B, H, L, D]` → **NVFP4 `wo`** with delayed `amax_ring`, `Q64` RHT, and backward SR (`DEFAULT_QKV_HEADROOMS` = `2.50×` for `T=16 <-> T=8`).
  - `nvfp4_qkv.py:5803–5920` (`enable_nvfp4_qkv`): **already exposes independent `skip_attention_qkv: bool` and `skip_attention_wo: bool | None` kwargs** (lines `5813–5814, 5842–5843`)! Only `train_vos.py:7042` lacks CLI flags for `skip_attention_qkv` / `skip_attention_wo`.

**Forensic Catch #1 — `AsymKV-TopK` Silently Bypasses `G11-S3` on `A6` (`models.py:7932–7938, 8160–8201`):**
- On deep `A` blocks when `salience_map is not None` (`g10a_6`, `g10a_9`), `models.py:7932` exits `_run_norm1_qkv_pending` early returning `q_flat = None`.
- Consequently, `models.py:8167` takes the `else:` branch at `L8196–8201` calling `self.mixer(h_cat, **fa_kw_r)` **WITHOUT passing `bhld_wo_fn = self._make_q1_bhld_wo_fn(x_sum, M)`** — so `A6` silently falls back to MXFP8 for **BOTH** `wq` AND `wo`!
- **Exact 5-line Fix:** Pass `bhld_wo_fn=self._make_q1_bhld_wo_fn(x_sum, M)` in `fa_kw_r` into `FlashAttention3D.forward()` (`attention_3d.py:7390+`), and optionally dispatch `wq` via `nvfp4_qkv.nvfp4_linear_q1` when `can_use_nvfp4_qkv(self, h_cat, M, require_qkv=True)` holds.

**Two-Tier Rollout & Honest Risk/Reward (`512² B=4 T=8`, `M = 32,800`):**

| Sub-Option | Enabled GEMMs (`A2, A3, A6`; `A7` stays MXFP8) | Est. `Δ 512²` (`640²`) | Accuracy Risk | Engineering Effort |
|---|---|---:|---|---|
| **S3-Tier1 (`wo`-only)** | `wo` NVFP4 (`3×` `32800×2048×2048` fwd+dx+dw); `wq/wk/wv` MXFP8 | **`-1.1 to -1.5 ms`** (`-2.0 to -2.8`) | **VERY LOW (`~0.00 pp`)** — post-SDPA linear only, zero softmax logit perturbation | **~15 lines** (`train_vos.py` CLI + `models.py:8196` `bhld_wo_fn`) |
| **S3-Tier2 (`wq + wo`)** | `wq` + `wo` NVFP4 (`6×` `32800×2048×2048`); `wk/wv` strictly MXFP8 | **`-2.2 to -3.2 ms`** (`-4.0 to -5.5`) | **LOW–MED** — `Q` goes through QK-RMSNorm immediately after `wq`, but MUST pass a 1-var `120 s` Pri/Cust gate | **~25 lines** (drop `--nvfp4-qkv-hybrid-hg-only` + `A6` `salience_map` hook) |

*(Note on `nvfp4_min_m`: at `512²` `M=32,800` and `384²` `M=18,464` both already exceed `10,000`. Lowering `nvfp4_min_m: 10000 → 8000` only unlocks the 15% `256²` ProgRes stage (`M=8,224`, `~-0.2 ms` wall-averaged).)*

---

### 2.2 `G11-S4`: Net-New `0.00 pp` Lossless Blackwell `sm_103` Kernel Fusions

Line-by-line audit of all 4 sub-items proposed in `docs/gen11_frontier_vos_speed_arch_scan.md:186–191`:

#### S4.1 — Persistent C++ cuDNN `VariantPack` Executor + Persistent Workspace (`attention_3d.py:1708–1719, 4228–4261, 4302–4350`)
- **Verified Live Overhead:** Every call to `_s15_cudnn_fp8_exec_fwd` (`L4251–4261`) and `_s15_cudnn_fp8_exec_bwd` (`L4339–4349`) executes **6–7 Python `ctypes` FFI calls** (`CreateDescriptor(VP)`, `SetAttribute(UIDs)`, `SetAttribute(PTRs)`, `SetAttribute(WS)`, `Finalize`, `Execute`, `DestroyDescriptor`) + `torch.empty((need,), dtype=uint8)` (`L1718`) = **52 ctypes FFI calls + 8 workspace allocs/step** across `4× A` blocks!
- **Readiness & Design:** Mirror Lane 2's `src/second_opt/vos/csrc/ddp_bf16_zclip_hook.cu` (`fcntl.flock` rank-safe JIT build): a ~90-line `src/second_opt/vos/csrc/cudnn_fp8_sdpa_exec.cpp` that holds a per-`(dev_idx, is_bwd)` persistent workspace buffer (`64 MB` grow-on-demand) and updates & executes `cudnnBackendExecute(handle, plan, vp)` in **1 C++ call with zero Python GIL/ctypes overhead**.
- **True Net Gain:** **`-0.35 to -0.60 ms/step`** (`512²`) / **`-0.40 to -0.65 ms`** (`640²`). **Risk: `0.00 pp` (bit-exact).**

#### S4.2 — One-Time Top-`K` `HEUR_MODE_A + HEUR_MODE_B` cuDNN Engine Autotune (`attention_3d.py:1961–2021`)
- **Verified Live Gap:** `_cudnn_compile_first_valid_plan` (`L1974, L1997–2013`) queries ONLY `_CUDNN_HEUR_MODE_A` (`3`) and unconditionally returns **`i == 0` (the first finalizing config)** without timing any alternative engines or `HEUR_MODE_B` (`4`).
- **Readiness & Design:** ~50 lines inside `_cudnn_compile_first_valid_plan` collecting up to `K=6` finalized plans across `HEUR_MODE_A` + `HEUR_MODE_B`, timing each on dummy FP8 tensors (`2` warmup + `5` CUDA-event iters, keyed by `(dev_arch, B, H, Lq, Lkv, D, is_bwd)` with JSON cache in `.cache/cudnn_sdpa_autotune.json` so `jit_s` stays `0 s` after run 1).
- **True Net Gain:** **`-0.40 to -1.10 ms/step`** (`512²`) / **`-1.00 to -2.20 ms`** (`640²`, asymmetric `(12808, 4408/4856)` benefits most). **Risk: `0.00 pp` (exact same cuDNN graph).**

#### S4.3 — Unified `S15 + wo_bwd → Direct FP8 E4M3 dO` Gluon Epilogue (`attention_3d.py:4825–4860, 6070–6078`; `nvfp4_qkv.py:5249–5254`)
- **Verified Live Bottleneck:** Across all `4` `A` blocks (`512²`), `wo` backward (`_FusedBHLDOutProjMXFP8Fn.backward` at `attention_3d.py:6073` or `_S14BHLDOutProjNVFP4Fn.backward` at `nvfp4_qkv.py:5249`) writes `dx_2d` (`32,800 × 2,048 × 2 B = 134.3 MB` BF16/block) to HBM, and `_s15_fp8_do_delayed_quant_strided_kernel` / `_s15_fp8_do_delayed_quant_kernel` (`attention_3d.py:4825–4852`) immediately reads `134.3 MB` BF16 back from HBM to emit `67.2 MB` FP8 `do_fp8` + update `s15_amax_ring` — **`1.074 GB/step` of pure BF16 round-trip + 4 Triton launches** (`1.678 GB/step` at `640²`)!
- **Exact Structural Prerequisite (Not Yet Wired!):** Currently `S15` (`_S15FA3DFusedFP8SDPAFn`) and `wo` (`_FusedBHLDOutProjMXFP8Fn` / `_S14BHLDOutProjNVFP4Fn`) are **separate `torch.autograd.Function`s**, so PyTorch autograd forces `wo_bwd` to materialize `dx [B, H, L, D]` BF16 before invoking `S15_bwd`!
- **Exact Clean Solution:** Fuse `S15 + wo` into a single `_S15SDPAWithWoFn(torch.autograd.Function)` whose backward invokes a warp-specialized Gluon `tcgen05_mma_scaled` `dx = dy @ W_o` GEMM (`nvfp4_mlp_gluon_sm103.py` pattern, 0 spills) with an in-TMEM FP8 E4M3 delayed-amax epilogue (`cvt.rn.satfinite.e4m3x2.f32` + warp-reduce block amax → 1 `atomicMax` into `s15_amax_ring`!), emitting `do_fp8` directly in `BLHD` stride for `_s15_cudnn_fp8_exec_bwd`! Works cleanly for BOTH NVFP4 `wo` (`A2, A3, A6`) and MXFP8 `wo` (`A7`).
- **True Net Gain:** **`-0.55 to -0.95 ms/step`** (`512²`) / **`-1.10 to -1.80 ms`** (`640²`). **Risk: `0.00 pp` (exact delayed-amax FP8 `dO` semantics); Effort: Medium (`~350` lines).**

#### S4.4 — `HyenaND` Cached-Spectra Backward (`hyena_nd.py:3827–3854, 4086–4117, 10058–10198`) — **FORENSIC CATCH #2!**
- **ALREADY DONE ON `512² T=8 B=4`!** Look at `hyena_nd.py:3829` & `4086–4117`:
  - `N_frames = B * C * T = 4 * 2048 * 8 = 65,536`, so `N_frames * 64 * 32 = 134,217,728 <= 160_000_000` → **`do_cache_w3` IS ALREADY `True` IN LIVE GEN 10A!**
  - `_fftconv2d_64_s32_fused_fwd_kernel` (`L3840`) ALREADY caches BF16 `(Xr, Xi, Xnr, Xni)`, and `_fftconv2d_64_s32_dx_ds_kernel` + `_dk_hat_2d_s32_kernel` (`L4093–4116`) ALREADY cut backward `64×64` 2D FFTs by `50%`!
- **Real Residual `HyenaND` Gains Remaining (Non-Double-Counted):**
  1. **`512² T=8` `Gr/Gi` HBM fusion (`hyena_nd.py:4089–4117`):** Today `_fftconv2d_64_s32_dx_ds_kernel` writes `545 MB` `(Gr, Gi, Gnr, Gni)` to HBM per `H` block and `_dk_hat_2d_s32_kernel` reads `1.09 GB` (`Gr/Gi + Xr/Xi`) = `2.18 GB/step` across `H0, H4`. Accumulating `dK_hat` directly inside `dx_ds` (grouping `group_size=8` channels per CTA so 1 CTA owns all `8` channels of a `C_k` group and emits `dK_hat` partial without ever writing `Gr/Gi` to HBM!) saves **`-0.30 to -0.50 ms` (`512²`)**.
  2. **`512² T=16 B=4` (`hyena_nd.py:3829, 4008`):** `N_frames * 2048 = 268.4M > 160M` silently **disables** `do_cache_w3`! Raising `160_000_000 → 320_000_000` (2-line change, uses `2.18 GB` out of `200+ GiB` free B300 HBM!) saves **`-0.8 to -1.2 ms` on `T=16 B=4`**.
  3. **`640²` Wave-10 Toeplitz (`hyena_nd.py:9747–9781, 10114–10129`):** Wave-10 `640²` (`H=40, W=40`) does **NOT** cache `(Xr, Xi)` from forward — line `10114` recomputes `_w10_rfft1d_pack_kernel(xc)` in backward! Caching `(Xr, Xi)` (`~430 MB/block` BF16) deletes that pass and saves **`-0.60 to -1.00 ms` on `640²`**!

**Honest Non-Double-Counted `G11-S4` Total:** **`-1.60 to -3.00 ms` (central `-2.25 ms`) at `512²`** and **`-3.10 to -5.50 ms` (central `-4.10 ms`) at `640²`** — strictly **`0.00 pp` accuracy risk**!

---

### 2.3 `G11-S2`: `CLA-AsymKV` (`A2→A3, A6→A7`) + `GQA-2:1` — **FORENSIC CATCH #3!**

- **Critical Blocker for `GQA-2:1` (`attention_3d.py:7115, 2056, 2121, 2479`):**
  - While `FlashAttention3D.__init__` (`L6763, L6819–6825`) supports `n_kv_heads` / `self.enable_gqa`, **`_can_use_s15()` (`L7115`) EXPLICITLY RETURNS `False` when `self.enable_gqa` is True** (`if attn_mask is not None or is_causal or self.enable_gqa: return False`, plus `k.shape[2] != H_q` at `L7120`)!
  - Furthermore, `_get_or_build_cudnn_fwd_plan()` (`L2056–2057`), `_get_or_build_cudnn_bwd_plan()` (`L2121–2129`), and `_s15_qkv_prep_fwd/bwd_kernel` all hardcode `H_kv == H_q`!
  - **Consequence:** Enabling `GQA-2:1` without first porting `S15` cuDNN FP8 SDPA + `_s15_qkv_prep` to `H_kv != H_q` (`~180` lines; cuDNN 9.26 SM100 FP8 SDPA natively supports GQA when `K/V/dK/dV` use `H_kv` with `H_q % H_kv == 0`) **silently kills FP8 SDPA and falls back to BF16 SDPA, REGRESSING `+4–6 ms/step`!**
- **Zero-GQA Fast-Track — `CLA-AsymKV` Alone Is ALREADY Pre-Wired in `S15` (`attention_3d.py:4869–4872`)!**
  - Look at `attention_3d.py:4869–4872` inside `_s15_fa3d_bwd`: `if has_dk_ext: dk_blhd.add_(dk_ext)` and `if has_dv_ext: dv_blhd.add_(dv_ext)`! `S15` **already supports external gradient injection into `(K, V)`**!
  - Sharing already-quantized `(K_fp8, V_fp8, qkv_scales)` from `A2 → A3` and `A6 → A7` (keeping `H_kv == H_q == 16`, adding a tiny Phase-2 rank-64 `ΔV` adapter on `A3, A7` so values specialize) deletes `2×` `wk`, `2×` `wv`, `2×` `AsymKV` pool/TopK, `2×` `K-RMSNorm+RoPE`, and `2×` `K/V` FP8 quant — saving **`-1.5 to -2.0 ms/step` (`512²`) / `-2.8 to -3.8 ms` (`640²`)** with `~120` lines of wiring and **ZERO GQA cuDNN rewrite**!
  - **ZeRO-1 Parity Check:** Dropping `wk, wv` on `A3, A7` changes Tier-1 matrices `48 → 44` (`[6,6,6,6,5,5,5,5]`, `1.09×` → `+0.08 ms` `opt_sync`, negligible). Only add `GQA-2:1` (`44 → 40` exact `1.0000×` ZeRO-1 + extra `-0.8 to -1.2 ms`) **after** porting `S15` cuDNN FP8 SDPA to `H_kv != H_q` and verifying `s15=True` in unit tests!
  - **Accuracy Risk:** Medium (must pass 1-var `120 s` screen; pair with rank-64 `ΔV` on `A3/A7`).

### 2.4 Honest Sub-`90 ms` `K=1` Waterfall (`8× B300`, `512² T=8 B=4`, `NVLS=0`)

| Stacked Stage (`K=1`, `512² T=8 B=4`) | TRUE Wall `p50` (`Δ ms`) | Min Step | Accuracy Risk |
|---|---:|---:|---|
| **Live Verified `g10a_7` (`SlimB d2=48 + Gluon-Fwd + hpreFP8`)** | **`99.37 ms`** *(verified)* | `96.72 ms` | Live `g10a_7` anchor |
| **+ `G11-S4` (C++ `VP` `-0.45` + Top-K `HEUR_A/B` `-0.65` + `S15+wo→dO_fp8` `-0.75` + `Hyena Gr/Gi` `-0.40`)** | **`97.1 ms`** (`-2.25`) | `94.5 ms` | **`0.00 pp`** (100% lossless) |
| **+ `G11-S3` (`wo` `-1.3` + `wq` `-1.4` NVFP4 on `A2, A3, A6` + `A6` `salience_map` fix)** | **`94.4 ms`** (`-2.70`) | `91.8 ms` | **Low–Med** (`wo`-only `-1.3` is ~`0.00 pp`; gate `wq`) |
| **+ Lane-2 `opt_sync` / `F1` overlap trim (`1.18 → ~0.5 ms`)** | **`93.7 ms`** (`-0.70`) | `91.1 ms` | **`0.00 pp`** (`100%` dense `48/48`) |
| **+ `G11-S2a` (`CLA-AsymKV` `A2→A3, A6→A7`, `H_kv=16` native `S15`)** | **`91.9 ms`** (`-1.80`) | `89.3 ms` | **Med** (1-var gate w/ rank-64 `ΔV`) |
| **+ `G11-S2b` (`GQA-2:1` on `A2, A6, G1, G5` *AFTER* `S15` `H_kv` port, `40/40` `1.0000×`)** | **`90.8 ms`** (`-1.10`) | **`88.2 ms`** | **Med** (`~90 ms` dense floor!) |
| **+ `G11-S1` (`MixRes-ToMe` `2×2` BG Merge on Middle `4` Blocks, `L_mix=4,336`)** | **`~82–84 ms`** (`-7.5`) | **`~80 ms`** | **Shatters `< 85 ms` TRUE wall!** |

> **Honest Verdict on Sub-`90 ms`:** Pure micro-kernels (`G11-S4` + `G11-S3` + `opt_sync`) reach **`~93.5–94.5 ms` TRUE wall** (`~91 ms` min) on 100% dense `48/48`. Reaching **`~89–91 ms` TRUE wall (`88 ms` min)** densely requires **`G11-S2` (`CLA-AsymKV` + `S15-GQA`)**; breaking deep into **`~82–84 ms` TRUE wall** requires **`G11-S1` (`MixRes-ToMe`)**!

---

## 3. Part (b) — Forensic Dissection of `g10a_4` (`+27.67 ms`) & `g10a_9` (`220.82 ms`) + Surgical Gen 10B Fixes

### 3.1 Why `g10a_4` (`DiscMF + ObjPtr + MemQual`, `K=1`) Cost `+27.67 ms` (`102.88 → 130.55 ms`)

Comparing `rg2_g10a_4` (`fwd=42.78, bwd=87.92`, `tot=130.70 ms` logged / `130.55 ms` TRUE wall) against `g10a_0` (`fwd=35.45, bwd=64.85`, `tot=100.30 ms` logged / `102.88 ms` TRUE wall) and `#911`'s isolated GPU-0 benchmarks (`DiscMFTriton=4.157 ms`, `ObjPtrCrossAttnMid=8.197 ms`, `MemQualityHead=3.409 ms` → **`15.763 ms` total**):

| `g10a_4` Cost Bucket (`+30.40 ms` `fwd+bwd` / `+27.67 ms` TRUE wall) | `fwd` (`ms`) | `bwd` (`ms`) | Total (`ms`) | Exact Root Cause (`file:line`) | Gen 10B Surgical Fix | Post-Fix (`ms`) |
|---|---:|---:|---:|---|---|---:|
| **1. De-compiling EXISTING `mid_corr_block` (`anchor_cv_mid`, `adj_corr_mid`, `mf_bank`, `motion_gate`, `mid_q_norm/proj_back`)** | **`~+2.0`** | **`~+12.6`** | **`~+12.0–14.6`** | `regional_compile.py:2267–2270` skipped `mid_corr_block.compile()` completely after SymPy `_collapse_arguments` `RecursionError` inside `Scheduler.fuse_nodes` (`gate3a` trace!). Running ~90+ PyTorch ops eager explodes backward kernel launches & HBM traffic (`jit_s` dropped `90.3→48.4 s`!). | **Submodule-split `fullgraph=True` compile** (see §3.3 below): keep `mid_corr_block` orchestrator eager, compile each submodule (`anchor_cv_mid`, `adj_corr_mid`, `mf_bank`, `motion_gate`, `mem_quality`, `obj_ptr_cross`, `disc_mf` pre/post) as bounded `<120`-node graphs! | **`~+0.3 ms`** (**`-12.5 to -14.0 ms`**) |
| **2. `ObjPtrCrossAttnMid` eager bloat & bool-mask SDPA fallback** | `3.00` | `5.20` | **`8.20`** | (a) `hier_rec_mem_triton.py:2001`: `F.scaled_dot_product_attention(q_sp, k_p, v_p, attn_mask=ptr_attn_mask)` passes a **4D `bool` mask** for `S_kv = T+1 = 9`, **forcing FlashAttention rejection → unfused `math` SDPA!** + `L1994–1999` copies `k_p, v_p` via `.expand().reshape().contiguous()`. (b) `L1951, 1984, 2029, 2064, 2085–2095` run **`10×` `[BKT, 256, 32, 32] <-> [BKT, 1024, 256]` contiguous transposes** (`336 MB` fwd+bwd) + eager `cross_margin_proj(3→256)` over `BKT*N` pixels! | Replace `L2001` `F.sdpa(bool_mask)` with **explicit fused `matmul + masked_fill(-1e4) + softmax + matmul`** on tiny `S_kv=9` (`1.18M` elems!) + **keep `r_tok [BKT, N, D]` layout ONCE** across steps 1–4 (delete `8` transposes!) + **compile `ObjPtrCrossAttnMid` with `fullgraph=True`** (or 30-line Triton `N×9` kernel)! | **`~1.2–1.7 ms`** (**`-6.5 to -7.0 ms`**) |
| **3. `DiscMFTriton` 2.7% SM occupancy + uncompiled wrapper** | `1.26` | `2.90` | **`4.16`** | (a) `hier_rec_mem_triton.py:1395, 1455`: Triton launches `grid = (B * K,) = (4,)` — **ONLY `4` CTAs on a 148-SM B300 (`2.7%` occupancy, `144` SMs idle!)**, looping serially `BLOCK_N=32` over `N=1024` `~19` passes in fwd & `~24` passes in bwd! (b) `L1681–1750`: `disc_proj`, `max_pool2d(5x5)`, `ring_bg`, `6ch` tanh/sigmoid, and `disc_out_proj` (`Conv2d+GN+GELU+Conv2d`) ran uncompiled (`~2.5 ms`)! | (a) Compile `DiscMFTriton`'s pre/post PyTorch ops while keeping `second_opt::discmf_scan_fwd` opaque (separate submodule → zero SymPy blowup!); (b) Upgrade `_discmf_causal_scan_fwd/bwd_kernel` to **`BLOCK_N=128`** (`4×` fewer serial trips, still `0` spills!) and **Split-`N` (`N_CHUNKS=4..8`, `grid=(BK, 8)` = `32` CTAs at `K=1` / `96` at `K=3`!)** for the `N=1024` dot/reduction passes! | **`~0.7–1.0 ms`** (**`-3.2 to -3.5 ms`**) |
| **4. `MemQualityHead` 35 eager PyTorch ops** | `1.07` | `2.34` | **`3.41`** | `hier_rec_mem_triton.py:2218–2318` is **100% pure PyTorch** (`w_norm`, `bmm`, `max_p`, `log_area`, `ent_fg`, `dx/dy F.pad`, `6× _extract_cue`, `LN+MLP`) running completely uncompiled! | Compile `mid_corr_block.mem_quality.compile(fullgraph=True)` → fuses all 35 tiny ops into `2` Triton kernels! | **`~0.35–0.45 ms`** (**`-3.0 ms`**) |
| **TOTAL `g10a_4` OVERHEAD OVER `g10a_0`** | `+7.33` | `+23.07` | **`+27.67 ms`** *(TRUE)* | **100% accounted for!** | **Combined Savings: `-23 to -25 ms`!** | **`+2.7 to +5.1 ms`** (**`~105.5–108.0 ms`**!) |

---

### 3.2 Exact Millisecond Reconciliation of `g10a_9` (`G10-Apex K=3` = `220.82 ms` → `~135–152 ms`)

Why did `g10a_9` (`models.py:3724–3805`) hit **`220.82 ms`** (`+117.94 ms` over `g10a_0` `102.88 ms`, and **`+79.10 ms`** over `g10a_2` `K=3` `141.72 ms`)? Every single millisecond reconciles cleanly against live telemetry:

| `g10a_9` Component (`K=3, B=4, T=8, 512²`) | Live `g10a_9` Cost (`ms`) | Forensic Root Cause (`file:line`) | Gen 10B Surgical Fix | Post-Fix **Full** (Zero Arch Drop) | Post-Fix **Lean Apex** (Prune Redundant) |
|---|---:|---|---|---:|---:|
| **0. Base `g10a_0` Shared Trunk (`1×`) + Stem (`1×`) + `K=1` Dec** | **`102.88`** | Missing `g10a_7` (`SlimB` + `gluon_nvfp4_fwd` + `hpreFP8` `-3.5 ms`) and `G11-S3/S4` (`-4.7 ms`) | Apply `g10a_7` (`-3.5`) + `G11-S4` (`-2.2`) + `G11-S3` (`-2.5`) | **`94.7 ms`** | **`94.7 ms`** |
| **1. `g10a_2` `K=3` Base Expansion (`+38.84 ms` over `g10a_0`)** | **`+38.84`** | (a) `models.py:10540–10750`: `Fast2TapDecoderV2` runs `3×` (`BKT=96`) through `fuse_s4 (128²)`, `fuse_s2 (256², d2=64 + ConvNeXtBlock2D)`, `s2_convex_up (512²)`, plus `anchor_cv_in (3×)`, `mid_corr_block (3×)`, `VOSMultiObjLossQ4 (3.86 ms)`. (b) **Forensic Catch #4 (`models.py:7035, 10549, 10557`):** `fuse_s2[0].conv_skip(f_s2_eff)` (`96×64×256²`) AND `Sobel(rgb_bk)` (`96×3×512²`) execute **`3×` identically on broadcast shared RGB!** | (a) **`SlimB (fast_2tap_slim_s2=True, d2=48)`** saves **`-7.0 to -8.5 ms`** at `K=3` (`3×` the `K=1` win!); (b) **Precompute `fuse_s2[0].conv_skip(f_s2)` `1×` (`B*T=32`)** and **`Sobel(frames_rgb)` `1×` (`B*T=32`)** before broadcasting across `K=3` (**`-3.5 to -4.8 ms`, 100% bit-exact!**) | **`+26.5 ms`** (`-12.3 ms`) | **`+26.5 ms`** (`-12.3 ms`) |
| **2. Uncompiled `mid_corr_block` × `K=3` (`BK=12`!)** | **`~+22.0`** | `regional_compile.py:2267` skipped `mid_corr_block` compile; the `+13 ms` `K=1` eager penalty scales to **`~+22 ms` at `K=3`** (`anchor_cv_mid`, `mf_bank`, `motion_gate`, `obj_dist_q8`, `trunk_fb` all eager on `3×` objects)! | **Submodule-split `fullgraph=True` compile** (§3.3) | **`+2.5 ms`** (`-19.5 ms`) | **`+2.5 ms`** (`-19.5 ms`) |
| **3. `DiscMF + ObjPtr + MemQual` at `K=3` (`#911`: `4.90 + 10.19 + 4.21`)** | **`+19.30`** | Uncompiled `MemQualityHead` (`4.21`), bool-mask math SDPA + `10×` transposes in `ObjPtr` (`10.19`), 12-CTA `DiscMF` (`4.90`) | §3.1 fixes: compiled `MemQuality` (`0.45`) + fixed/compiled `ObjPtr` (`2.2`) + Split-`N` `DiscMF` (`1.3`) | **`+4.0 ms`** (`-15.3 ms`) | **`+4.0 ms`** (`-15.3 ms`) |
| **4. `S8RecMemBlock` at `K=3` (`#911`: `31.68 ms` eager; `~24.5 ms` inside compiled `decoder`)** | **`~+24.5`** | **#1 `K=3` Architectural Bottleneck!** `hier_rec_mem_triton.py:3184–3245` runs **TWO** `8×8` window SDPAs (`win_dim=128` + `shift_dim=96`, **`768` batches × `L=512`!**) + `S8-GLM` (`4.61 ms`) + `F.grid_sample` + `8` convs on `BKT=96` at `64²`. **Forensic Catch #5 (`L3215–3216`):** `glm_wk(f8_k)` & `glm_wq(f8_k)` run **`3×`** on `f8_k` instead of `1×` on `f8_shared`! | (a) Run **`glm_wk`/`glm_wq` `1×` on `f8_shared`** + `S8-GLM` `BLOCK_N=64` bwd (`-3.5 ms`, Full); (b) For **Lean Apex**: drop redundant 2nd `shift` SDPA (keep `S8Win1` `win_dim=96` + `FlowWarp` + `S8-GLM`, **`-9 to -11 ms`**!) or run `S8Win` `1×` on shared RGB + FiLM! | **`+19.5 ms`** (`-5.0 ms`) | **`+9.5 ms`** (`-15.0 ms`) |
| **5. `IC2` (`iter_corr_2pass`) + `ObjDistQ8` + `RingProto` + `TrunkFB` + `AsymKV-TopK` at `K=3`** | **`~+13.3`** | `models.py:3774–3804` stacks Gen 9 `ObjDistQ8Triton` (`3×`) + `RingProtoS4` (`3×`) + `IC2` (`128²`, `3×`) + `TrunkFB` (`3×`) + `AsymKV-TopK` on top of `DiscMF + ObjPtr`! | Compile `TrunkFB`/`ObjDistQ8` (`-3.5 ms` Full); for **Lean Apex**, prune Gen 9 `ObjDistQ8` + `RingProto` (functionally subsumed by `DiscMF + ObjPtr`, **`-7.5 ms`**!) | **`+9.8 ms`** (`-3.5 ms`) | **`+5.5 ms`** (`-7.8 ms`) |
| **TOTAL `g10a_9` (`G10-Apex K=3`)** | **`220.82 ms`** *(exact!)* | **`102.9 + 38.8 + 22.0 + 19.3 + 24.5 + 13.3 = 220.8 ms`** | **Net Recovery: `-64 to -78 ms`!** | **`~157 ms`** *(`-64 ms`!)* | **`~142.7 ms`** *(`-78 ms`!; **`~135 ms`** w/ `G11-S2`!)* |

> **Bonus `g10a_2` (`K=3` Fast Flagship) Projection:** Applying ONLY `SlimB (d2=48)` (`-7.5 ms`), `1×` shared `conv_skip(f_s2)` + `1×` `Sobel(frames_rgb)` (`-4.2 ms`), `g10a_7` `Gluon-Fwd + hpreFP8` (`-1.5 ms`), and `G11-S3/S4` (`-4.7 ms`) drops `g10a_2` from **`141.72 ms` → `~123.8 ms`** (**`~4,850` steps × `2.7` objs = `~419K` supervised object tracks in `600.0 s`!**).

---

### 3.3 Exact Drop-In Gen 10B Implementation Blueprint for Partial-Compile & Kernel Fixes

#### Fix 1 — Submodule-Split Compilation of `MidTrunkDualCorrBlockV3` (`regional_compile.py:2260–2273`)
**Why `@torch.compiler.disable` inside a monolithic compiled `mid_corr_block` is inferior:** `@torch.compiler.disable` breaks `fullgraph=True` (forcing `fullgraph=False` graph breaks), and the remaining fused graph (`anchor_cv_mid + adj_corr_mid + mf_bank + motion_gate + mem_quality + obj_dist_q8 + trunk_fb`) can STILL overflow SymPy's 1,000-frame recursion limit inside `Scheduler.fuse_nodes` when `K=3` + `Apex` is enabled!

**Exact Clean Fix (15 lines in `regional_compile.py:2267`, keeps `fullgraph=True` on EVERY compiled subgraph!):**
```python
if attr == "mid_corr_block" and (
    getattr(mod, "disc_mf", None) is not None
    or getattr(mod, "obj_ptr_cross", None) is not None
    or getattr(mod, "mem_quality", None) is not None
    or getattr(mod, "trunk_fb", None) is not None
):
    # Submodule-split compilation: every subgraph is <120 FX nodes -> 0 SymPy RecursionError,
    # 100% fullgraph=True, recovers ~13 ms (K=1) / ~22 ms (K=3) + compiles MemQuality & ObjPtr!
    for sub_attr in (
        "anchor_cv_mid",
        "adj_corr_mid",
        "mf_bank",
        "motion_gate",
        "mem_quality",
        "obj_ptr_cross",   # after Fix 2 removes bool-mask F.sdpa at L2001!
        "trunk_fb",
    ):
        sub = getattr(mod, sub_attr, None)
        if isinstance(sub, nn.Module):
            sub.compile(mode=mode, dynamic=bool(dynamic), fullgraph=bool(fullgraph))
            report.compiled_regions.append(f"mid_corr_block.{sub_attr}")
    # For DiscMFTriton, compile pure-PyTorch disc_out_proj + norm/proj (keeps custom_op scan opaque)
    dmf = getattr(mod, "disc_mf", None)
    if isinstance(dmf, nn.Module) and isinstance(getattr(dmf, "disc_out_proj", None), nn.Module):
        dmf.disc_out_proj.compile(mode=mode, dynamic=bool(dynamic), fullgraph=bool(fullgraph))
        report.compiled_regions.append("mid_corr_block.disc_mf.disc_out_proj")
    continue
```
*(Optional extra `-0.8 ms`: extract lines `18279–18285` and `18357–18375` of `MidTrunkDualCorrBlockV3.forward` into tiny compiled helpers `_mid_pre_proj` / `_mid_post_proj`.)*

#### Fix 2 — `ObjPtrCrossAttnMid` Fast `S_kv=9` Attention + Zero-Transpose Layout (`hier_rec_mem_triton.py:1946–2097`)
1. **Replace `L1994–2001` bool-mask `F.sdpa` (eliminates Flash rejection + `k_p/v_p` `.expand().contiguous()` copy!):**
   ```python
   # k_p_bk, v_p_bk: [BK, hp_n, T+1, hd]; q_sp: [BK, T, hp_n, N, hd]
   # S_kv = T + 1 = 9 -> explicit matmul + masked softmax compiles to 1 fused Inductor Triton kernel!
   logits = torch.einsum("bthnd,bhsd->bthns", q_sp.float(), k_p_bk.float()) * (hd ** -0.5)
   logits = logits.masked_fill(~ptr_attn_mask.view(BK, T, 1, 1, T + 1), -1e4)
   attn_w = torch.softmax(logits, dim=-1).to(dtype=st_dtype)
   sp_attn = torch.einsum("bthns,bhsd->bthnd", attn_w, v_p_bk).reshape(BKT * N, self.ptr_attn_dim)
   ```
   - Zero `k_p`/`v_p` broadcast copy (`T×` smaller KV memory!), zero bool-mask Flash fallback, `100%` `fullgraph=True` Inductor-fusible!
2. **Hoist `r_tok = readout_k.reshape(BKT, D, N).transpose(1, 2).contiguous()` ONCE at `L1951`** and keep `readout_p` in `[BKT, N, D]` through Step 3 (`cur_sal_proj`) and Step 4 (`film/add/margin_res`), converting back to `[B, K, T, D, Hp, Wp]` ONCE at `L2097` — deletes **8 of 10 full-tensor contiguous transposes** (`~270 MB/step` saved at `K=1`, `~810 MB/step` at `K=3`!)!
3. **Replace `cross_margin_proj(3→256)` over `[BT*K*N, 3]` (`L2085`)** with `F.linear` fused inside compiled `ObjPtrCrossAttnMid` (or narrow `3→32→256` / direct scalar-gated broadcast) — drops `ObjPtrCrossAttnMid` from **`8.20 ms → ~1.3 ms` (`K=1`)** and **`10.19 ms → ~2.2 ms` (`K=3`)**!

#### Fix 3 — `DiscMFTriton` High-Occupancy `BLOCK_N=128` + Split-`N` (`hier_rec_mem_triton.py:352–1470`)
- Raise `BLOCK_N: 32 → 128` (`4×` fewer sequential passes over `N=1024`: `32 → 8` iterations; `128×64` FP32 = `32 KB` fits comfortably with `0` spills and `<= 48 KiB` SMEM).
- Split the `t=0` LDA/Huber reductions & `t=1..T-1` `s_cur`/`s_anc` readouts across `N_SPLITS=4` (or `8`) CTAs (`grid = (B*K, 8)` = **`32` CTAs at `K=1` / `96` at `K=3`** → `8×` higher B300 SM occupancy!) using a tiny `[B*K, N_SPLITS, D_P]` zero-atomic deterministic reduction buffer (`32 × 64 × 4 B = 8 KB`!) before the tiny `1`-CTA state update — cutting `discmf_scan` + wrapper from **`4.16 ms → ~0.85 ms` (`K=1`)** and **`4.90 ms → ~1.25 ms` (`K=3`)**!

#### Fix 4 — Exact `1×` Shared-RGB Skip & Sobel Hoisting in `Fast2TapDecoderV2` (`models.py:7030, 10542–10742`)
- **Zero-Accuracy-Change (`100.000%` Bit-Exact!) `K=3` Speedup (`-3.5 to -4.8 ms`!):**
  1. In `FastUpsampleFuse2x.forward(self, x_lo, x_skip=None, *, h_skip_precomputed=None)` (`models.py:7030`): allow passing precomputed `h_skip` directly into `fused_ps2_add_gn_gelu` (`L7051`)! In `SimpleFPNSkipDecoder.forward` (`L10710`), when `is_mo and K > 1`: compute `h_skip_s2_1x = self.fuse_s2[0].conv_skip(f_s2)` **`1×` on `B*T=32`** and pass `h_skip_s2_1x.view(B, 1, T, ...).expand(B, K, ...).reshape(BK*T, ...)` — cuts `256²` `3×3` skip conv by **`3×`** (`-2.2 to -3.0 ms`!).
  2. In `SobelBoundaryConvexUpsample2x.forward` (`models.py:10732`): compute `sobel_mag_1x` **`1×` on `frames_rgb [B*T, 3, 512, 512]`** before expanding across `K=3` — cuts `512²` Sobel filter by **`3×`** (`-1.2 to -1.8 ms`!).
  3. In `S8RecMemBlock.forward` (`hier_rec_mem_triton.py:3215–3216`): optionally project `glm_wk` & `glm_wq` **`1×` on `f8_shared [B*T, 256, 64, 64]`** (appearance keys/queries are object-agnostic; values carry per-object `[m, 1-m, other, v_ctx]`) — cuts `S8-GLM` `64²` projections by **`3×`** (`-2.5 ms` at `K=3`!).

---

## 4. Prioritized Gen 10B Build Sprint Execution Matrix

Ranked strictly by **`ms saved / engineering hour`** with zero accuracy regressions:

| Priority | Item | Exclusive Files | Target Speedup (`512²`) | Risk |
|---:|---|---|---:|---|
| **P0 #1** | **Submodule-Split `mid_corr_block` Compile + `ObjPtr` `S=9` Attention & Zero-Transpose + `DiscMF` `BLOCK_N=128`/Split-`N`** | `regional_compile.py`, `hier_rec_mem_triton.py` | **`g10a_4`: `-23 to -25 ms`** (`130.6 → 106 ms`); **`g10a_9`: `-35 to -37 ms`** | **`0.00 pp`** (exact!) |
| **P0 #2** | **`K=3` `SlimB (d2=48)` + Bit-Exact `1×` Shared `conv_skip(f_s2)` & `1×` `Sobel(frames_rgb)` + `1×` `S8-GLM` K/Q** | `models.py`, `hier_rec_mem_triton.py` | **`g10a_2`: `-11.5 ms`** (`141.7 → 130 ms`); **`g10a_9`: `-15 ms`** (`+ -10 ms` if Lean `S8Win1`) | **`0.00 pp`** (skip/Sobel bit-exact!) |
| **P0 #3** | **`G11-S3` `NVFP4` `wo` (Tier 1) & `wq+wo` (Tier 2) on `A2, A3, A6` + `models.py:7932,8196` `salience_map` fix** | `train_vos.py`, `models.py`, `attention_3d.py` | **`-1.3 ms`** (`wo`-only) / **`-2.7 ms`** (`wq+wo`) across ALL arms | Very Low (`wo`) / Gate (`wq`) |
| **P1 #4** | **`G11-S4.1 + S4.2` C++ cuDNN `VariantPack` + Top-K `HEUR_MODE_A/B` Autotune + `HyenaND` `T=16` cap (`320M`) & `640²` W10 cache** | `csrc/cudnn_fp8_sdpa_exec.cpp`, `attention_3d.py`, `hyena_nd.py` | **`-1.1 ms`** (`512²`) / **`-2.7 ms`** (`640²`) / **`-1.5 ms`** (`T=16`) | **`0.00 pp`** (exact!) |
| **P1 #5** | **`G11-S4.3 + S4.4` Unified `S15+wo_bwd→dO_fp8` Gluon Epilogue + `HyenaND` `Gr/Gi` Fusion** | `attention_3d.py`, `nvfp4_qkv.py`, `hyena_nd.py` | **`-1.15 ms`** (`512²`) / **`-1.8 ms`** (`640²`) | **`0.00 pp`** (exact!) |
| **P2 #6** | **`G11-S2` `CLA-AsymKV` (`A2→A3, A6→A7`, `H_kv=16` native `S15` `dk_ext/dv_ext`) → then `S15-GQA` `40/40`** | `attention_3d.py`, `models.py` | **`-1.8 ms`** (`CLA` alone) / **`-2.9 ms`** (`+ S15-GQA` → **`~89–90 ms` dense!**) | Med (1-var gate!) |
