# Gen 6E Lossless `S4+S5+S6+S7` Integration Plan & Check-2 `256²` Diagnosis (8× NVIDIA B300)

> **Scope:** Strictly lossless, zero-architecture-change systems upgrade (`S4 + S5 + S6 + S7`) on top of the live Gen 6D `S1+S2+S3` stack in `/home/catid/second/src/second_opt/`, plus root-cause diagnosis of Check 2 (`#618`), full audit of `gemini1` commits `997ee74..2435222`, and a disjoint 3-builder implementation & verification contract ready immediately post-Gen-6D (before the next `600.0 s` Mega-Showdown).
> **Hardware / Stack:** 8× NVIDIA B300 (`sm_103`, `268.6 GiB` HBM3e, NV18 NVLink), `PyTorch 2.15.0+cu132`, `CUDA 13.2`, `cuDNN 92600`, `Triton 3.9.0`.

---

## 1. Executive Summary & Live 8× B300 Projections

### What Gen 6D Already Landed (`#603–#618` — DO NOT DUPLICATE!)
Live 8-GPU DDP pre-flight measurements (`#618`) establish our exact baseline in `/home/catid/second/src/second_opt/`:
- Already natively integrated: `fp8_fused.py` (`P0-K2/K3`), `AsymKV-FA3D`, `HyenaND3D` eval static SIREN+FFT filter cache, `FusedVOSLossV2`, `regional_compile.py` (`CompilableVOSLoss`, `eval_eager_guard`, `patch_channels_last_1x1`), `ema_clip.py` (`ShardedPowerModelEMA k=4` + progress-triggered `swa_85/90/95` + `FusedGPUZClip`), `SplitPhaseShardingPlan` BF16 `all_gather`, unified dual-stream `HybridOptimizer.step_async(ema=...)`, Pass-1 `clip_scale` fusion, canonical `NorMuon` CG, Dynamic-Grad-Ptr `aux_conv` super-bucket CG (`_EventGuardedPinnedRing`), `schur_chol_inv_static_ws(min_block=512)`, `data.py` (`n_slots=8`, `_gpu_ready_q`, `prime(2)`), and `SelfCalibratingStepBudget` + per-rank Inductor caches.

### What Gen 6E Adds (100% Lossless, Zero Architecture Change)
1. **`S4` (`gdn2_fast` → `vos/gdn2.py`):** Full-sequence zero-copy prefix fwd+bwd (kills `5× slice_backward` per GDN2 block), `dv_w → v_w` buffer reuse + `q_f/k_w` recompute (`-0.99 GiB` on `2×G`, **`~-1.8 GiB` on `4×G`!**), symmetric `dG_sym` + `baddbmm_`, and 3 fused Triton prologue kernels (`x_pool`, `gate_vis`, `salience_sqrt_pi`).
2. **`S5a` (`fa3d_fused_prep` → `vos/attention_3d.py`):** 1-launch `vos_fa3d_qkv_prep_v1` (Q/K-RMSNorm + 1× shared `cos/sin` RoPE + `v0_resid`, zero-atomic strided bwd) + zero-copy strided `[B,H,L,D] → BLC` Dual-Axis `SWIZZLE_32_4_4` MXFP8 `wo` out-proj (`-2.15 GB/step` copies, `-1.12 GiB` VRAM) shared natively by **both** dense `FA3D` and `AsymKV-FA3D`!
3. **`S5b` (`gaa_flat_concat` → `vos/models.py`):** Keep `[registers, x]` flat `[B, R+L, C]` across consecutive non-`'H'` (`G`/`A`) blocks, cutting `4/6` (`2H:2G:4A`) or **`5/6` (`2H:4G:2A` `3:1`)** `134.3 MB` `torch.cat` + `slice_backward` round-trips (`~2.15–2.68 GB/step` HBM).
4. **`S6` (Remaining `opt_wave2` deltas → `optimizers/{common,muon,okls,it_cancels}.py`):**
   - Unified flat-block-table 1-CUDAGraph `CautiousAdamW` (`1.58 → 0.18 ms = -1.4 ms/step`, 100% replicated across all 8 ranks!).
   - Fused 3-kernel Triton AOL + `_add_diag_bf16_kernel` + `torch.bmm(B, x)` in `MuonOptimizer` (`-0.5 ms` replicated `aux_conv` + `-0.2 ms` sharded `mlp_opt`, `cos=0.99995`, `0 B` extra matrix scratch).
   - Blackwell `OKLS` Wave-2: TF32 rank-k WY (`BR=32 TC=128`), zero-VRAM cuBLAS `SYRK+EMA` reusing dead `mb.U_buf`, and `schur_min_block=256` (strictly under `no_tf32()`, `-0.5..0.8 ms/step` steady + `-1.0 ms/refresh` on 8-way sharded `attn_opt`).
5. **`S7` (`corr_hyena_fast` → `vos/corr_kernels.py` + `vos/hyena_nd.py`):** `T`-split `AnchorCV2`/`AnchorBwdWarp` `bwd_dk` (`128 → 1,024` CTAs @ `512²`, `8×` occupancy, zero atomics) + SFU `tl.math.exp2` + fused pre-reduction; `HyenaND3D` fused 3-tap `dwconv1d_t + _hyena_inner_gate` (`-0.50 GiB` VRAM, 1× `qs/ks` read); `Local4DCorr` C-tiled (`BLOCK_C=64`) Blackwell Tensor-Core banded halo + coalesced `3×3` gather.

### Live 8× B300 Latency, Throughput & VRAM Projection Table

| Model / Stack (8× B300 DDP, `B=4, T=8`, `mbs=4`, `48/48` MXFP8) | `256²` ms | `384²` ms | `512²` ms | Blended (`40/60` `384/512`) | `opt_ms` (`sync`) | `ema_ms` | Peak VRAM (`512²`) | `600 s` Active Steps |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Gen 6C Baseline** (`corrgdn2_v2_2048_l8`, `#585`) | — | `135.2` | `198.7` | `173.3 ms` | `~9.5 ms` | `1.1` | `~55.0 GB` | `~3,460` |
| **Gen 6D Live (`#618`)** — `corrgdn2_v2_2048_l8` (`2H:2G:4A`, `S1+S2+S3`) | — | `106.4` | `177.6` | `149.1 ms` | `4.57 (0.40)` | `0.00` | `42.44 GB` (`39.6` FP8) | `~4,020` |
| **Gen 6D Live (`#618`)** — `corrgdn2_3to1_asym_v2_2048_l8` (`2H:4G:2A`) | `116.5` | `121.6` | `158.3` | `143.6 ms` | `4.50 (0.40)` | `0.00` | `40.08 GB` (`37.2` FP8) | `~4,180` |
| **Gen 6D Live (`#618`)** — `corrgdn2_3to1_mfbank_2048_l8` (`v6_natocc`) | — | — | `159.4` | — | `4.48 (0.37)` | `0.00` | `40.07 GB` | `~4,150` |
| **Gen 6E Target (`S4+S5+S6+S7`)** — `corrgdn2_v2_2048_l8` (`2H:2G:4A`) | — | **`88–93`** | **`153–158`** | **`127–132 ms`** | **`2.4–2.7`** | `0.00` | **`~39.5 GB`** | **`~4,550–4,720`** |
| **Gen 6E Target (`S4+S5+S6+S7`)** — `corrgdn2_3to1_asym_v2_2048_l8` | **`82–90`** | **`94–99`** | **`135–140`** | **`119–124 ms`** | **`2.4–2.7`** | `0.00` | **`~37.5–38.0 GB`** | **`~4,850–5,040`** |

> **Scaling Note (1× GB300 vs 8× B300):** On 1× GB300 (`RESULTS.md`), `S3 → S7` saves `-28.86 ms` blended (`172.00 → 143.14 ms`: `S4 -3.95`, `S5 -6.06`, `S6 -16.04`, `S7 -2.81`). On 8× B300, `S6`'s `opt_wave2` savings scale down from `-16.04 ms` to **`-2.0..2.2 ms`** because `aux_conv` dynamic CG is already in Gen 6D and `attn_opt`/`mlp_opt` are 8-way ZeRO-1 sharded (`CautiousAdamW` stays 100% replicated, capturing the full `-1.4 ms`!). Meanwhile `S4` (`gdn2_fast`) + `S5b` (`gaa_flat_concat`) yield **`~1.7×` larger savings on `2H:4G:2A` (`4×G`)** than on `2H:2G:4A` (`2×G`), giving **`-20..24 ms` live at `512²`** and **`-25..34 ms` live at `256²/384²`**!
> **Loss Parity Proof (`walnut_dropin/convergence_parity_report.md`):** Real 100-step `train_v4` (`512²`, `seed=42`, `400` clips + `96` val videos) verifies `s6_lossless` vs `baseline` achieves **`Δ = +0.000021` (`0.0009%`)** mean last-10 loss (`2.244419` vs `2.244398`), val loss **`-0.0080`** (`2.3397` vs `2.3477`), `0 / 0` steady/cooldown recompiles, and `-10.38 GiB` peak VRAM; `S7` (`corr_hyena_fast`) matches real `train_v4` loss within `Δ = 0.00486` (`2.43987` vs `2.44473`).

---

## 2. Root-Cause Diagnosis: Why Check 2 (`#618`) Measured `256² = 116.5 ms` vs `384² = 121.6 ms`

In `#618`, `corrgdn2_3to1_asym_v2_2048_l8` (`2H:4G:2A`, `3:1` Linear:FA) showed a startlingly flat `256² → 384²` step curve (`116.5 ms → 121.6 ms`, only `+5.1 ms` for `2.25×` pixels!) and was **`+15.2 ms` SLOWER at `384²` than `2H:2G:4A` (`106.4 ms`)** despite being **`-19.3 ms` FASTER at `512²` (`158.3` vs `177.6 ms`)**!

Source audit of `src/second_opt/vos/{gdn2,models,attention_3d,train_vos}.py` isolates **4 exact compounding causes**:

### Cause 1 (Primary, `~14–18 ms` floor): Un-fused Eager `4× GDN2` is `N`-Invariant & Launch-Bound!
- `corrgdn2_3to1_asym_v2_2048_l8` doubles GDN2 depth (`4× G` vs `2× G`).
- In current `src/second_opt/vos/gdn2.py:1387-1535`, every `GDN2` block executes **100% EAGER** (`regional_compile.py:1377` skips GDN2 prologue compile because of `_forward_from_qkv`). Each block issues:
  - `~60+` tiny PyTorch/Triton launches in fwd + `~75` in bwd (`~540` eager launches/step across `4× G`!), exposing massive CPU dispatch bubbles once `stem`/`decoder`/`FA3D` shrink at `256²`/`384²` (corroborated by `RESULTS.md` Diag B: `elementwise_kernel` is #1 in GDN2 bwd and un-fused `trunk_fwd` is flat at `39.59 ms @ 384²` vs `39.74 ms @ 512²`).
  - **5× eager `slice_backward` zero-pad copies per block** (`q_all[:, R:], k_all[:, R:], v_all[:, R:], x_flat[:, R:], sal_all[:, R:]` × `4` blocks = **20× eager slice-bwd copies/step**!).
  - Resolution-independent **`O(B·T·H·D²)` state-scan + prefix (`o_pre_mem`, `s_pre`)** work: `B=4, T=8, H=16, D=128` has **zero dependence on `N = H_p·W_p`** (`N=256` vs `576` vs `1024`), setting a hard floor on `4× GDN2`!
- **Fix (Gen 6E `S4`):** Port `gdn2_fast.py` natively into `vos/gdn2.py` (3 fused Triton prologue kernels + full-seq zero-copy prefix fwd/bwd killing all `20×` `slice_backward` + symmetric `dG_sym`/`baddbmm_`). Cuts **`~12–16 ms` at `256²/384²`** and **`~8–10 ms` at `512²`** on `4× G`!

### Cause 2 (`~4–6 ms`): `5/6` Redundant `torch.cat([registers, x])` + `slice_backward` Per Step
- In `src/second_opt/vos/models.py:3026`, `VOSHybridBlock.forward()` runs `x_cat = torch.cat([registers, x.reshape(B, L, C)], dim=1)` and splits it back on **every single `G` and `A` block** (`6×` per step!).
- On `3:1` (`H-G-G-A-H-G-G-A`), consecutive runs `[G, G, A]` and `[G, G, A]` mean **5 of the 6** full-tensor concat+split+`slice_backward` pairs are completely unnecessary.
- **Fix (Gen 6E `S5b`):** Port `gaa_flat_concat` natively into `VOSHybridBlock.forward_flat_registers()` + `CorrHyena4DV2`/`CorrHyena4DV3` forward loops.

### Cause 3 (`~1.0–1.5 ms` @ `256²`): `AsymKV-FA3D` `wk`/`wv` Silently Falls Off MXFP8 at `256²` + Missing Fused `wo` MXFP8
- At `256²` (`H_p=W_p=16, N=256, H_kv=W_kv=8, N_kv=64, T=8, R=8`): `L_kv = 8 + 256 + 7×64 = 712` → **`M_kv = B × L_kv = 4 × 712 = 2,848 < fp8_min_m = 4,096`** (`train_vos.py:2880`)! Thus `wk` and `wv` in both `AsymKV-FA3D` blocks silently fall back from MXFP8 to BF16 at `256²` (whereas at `384²`, `M_kv = 6,368 >= 4,096`).
- Additionally, `AsymKV-FA3D` currently cannot use `fused_rmsnorm_shared_qkv` (separate `wq` vs `wk/wv` sequence lengths) and does not yet have `mxfp8_quant_bhld_to_blc_v1` zero-copy `wo` MXFP8 out-proj!
- **Fix (Gen 6E `S5a` + `train_vos.py`):**
  1. Attach `fused_bhld_out_proj_mxfp8` natively to `FlashAttention3D._run_out_proj(...)` so **both** dense `FA3D` and `AsymKV-FA3D` get zero-copy `wo` MXFP8 (and Q/K-Norm + RoPE + `v0_resid` fusion on `wq`/`wk`/`wv`!).
  2. Lower `AsymKV` `fp8_min_m` default (or `--fp8-min-m 2048` when `256²` ProgRes + `AsymKV` is active, since `M_kv=2,848` is a multiple of `32` and already TC-bound on B300; verify in Check 2!).

### Cause 4 (Measurement & Calibration Artifact): 7-Step Check-2 Window + Optimistic `_res_prior_ratio`
- In `#615` Check 2 (`steps=30`, `256:0.25, 384:0.35, 512:0.40`), Stage 1 (`256²`) runs for only **7 steps** (`steps 1..7`, leaving just 4 steady steps `4..7` after `entry_steps_per_stage=3` — still absorbing allocator/DDP bucket/Triton autotune tail jitter!).
- In `src/second_opt/vos/train_vos.py:1084`, `SelfCalibratingStepBudget._res_prior_ratio` hardcodes `{(256, 384): 1.56, (384, 512): 1.38, (256, 512): 2.15}` — calibrated for `2H:2G:4A`, **not** `3:1` (`4×G` + `AsymKV`)! Empirically on `3:1`, `(256, 384)` was `1.04` pre-`S4` and will be **`~1.14–1.20` post-`S4+S5+S7`**, while `(384, 512)` is `1.30–1.43` and `(256, 512)` is **`~1.60–1.68`**.
- **Fix (`train_vos.py:1084`):** Update default priors to conservative `{(256, 384): 1.25, (384, 512): 1.42, (256, 512): 1.78}` so Check 1 at `256²` does not over-allocate steps before Check 2 corrects at `384²/512²`!

---

## 3. Audit of `gemini1` New Commits (`997ee74..2435222`) & Wave-2 Separation

### A. Port Natively in Gen 6E (100% Lossless `S4+S5+S6+S7`)
| Source (`gb300_speedup_lab/`) | Target in `/home/catid/second/src/second_opt/` | 1× GB300 Gain | Key Engineering Notes / Safety Fixes for Native Port |
| :--- | :--- | :---: | :--- |
| `loss_corr/gdn2_fast.py` (`0ebe73e`) | `vos/gdn2.py` | `-10.38 ms` standalone (`-3.95` S4), `-0.99 GiB` | Port natively inside `GatedDeltaNet3D._forward_from_qkv` (no monkey-patching); double impact on `4×G`! Keep `second_opt::` custom_op namespace, non-aliasing `register_fake`, SMEM `<= 64 KB`. |
| `fp8_trunk/fa3d_fused_prep.py` (`2ed699a`) | `vos/attention_3d.py` | `-11.12 ms` standalone (`-6.06` S5 w/ GAA), `-1.12 GiB` | Put `vos_fa3d_qkv_prep_v1` + `mxfp8_quant_bhld_to_blc_v1` natively inside `FlashAttention3D`. **Upgrade over `gemini1`:** route `_run_out_proj` on **both** standard `FA3D` and `AsymKV-FA3D` through fused `wo` MXFP8! Honor `fp8_linear.enabled` so BF16 cooldown switches cleanly with 0 recompiles. |
| `compile_stem/gaa_flat_concat` (`2ed699a`) | `vos/models.py` | `-6.75 ms` standalone | Native `VOSHybridBlock.forward_flat_registers(...)` + flat consecutive `G/A` loop in `CorrHyena4DV2`/`CorrHyena4DV3`. Preserve `mid_corr_block`, `mhc2`, `grad_checkpoint`, `MFBank`, and `PointRend` hooks identically! |
| `opt_ema/opt_wave2.py` (`f488fab`) | `optimizers/{common,muon,okls,it_cancels}.py` | `-24.11 ms` standalone (`-16.04` S6 on 1×; **`-2.1 ms` on 8× B300**) | Skip `enable_dynamic_cg_aux_conv` & `LateTailSWA` (already natively in Gen 6D `muon.py` & `ema_clip.py`!). Port natively: **(1)** `CautiousAdamW` flat-block-table 1-CG + `_EventGuardedPinnedRing` reading existing `self._fused_clip_scale`, **(2)** `MuonOptimizer` 3-kernel Triton AOL + `_add_diag_bf16_kernel` + `bmm(B,x)`, **(3)** `OKLS` TF32 rank-k WY (`BR=32 TC=128`), `mb.U_buf` cuBLAS `SYRK+EMA`, `schur_min_block=256` (strictly under `no_tf32()`). Keep `exact_cov_every=1`, `staggered_refresh=False`, `on_precision_switch()`, `MARS-α`, `mup_okls_anchored` intact! |
| `loss_corr/corr_hyena_fast.py` (`f735029`) | `vos/corr_kernels.py`, `vos/hyena_nd.py` | `-7.26 ms` standalone (`-2.81` S7), `-0.50 GiB` | Port all 3 kernels natively: **(a)** `AnchorCV2`/`AnchorBwdWarp` `T`-split `bwd_dk` + SFU `tl.math.exp2` + 1-launch pre-reduce + dual eager/compile dispatch (`torch.compiler.is_compiling()`), **(b)** `HyenaND3D` fused `dwconv1d_t + _hyena_inner_gate` inside `_forward_from_qkv` preserving eval static filter cache, **(c)** `Local4DCorr` TC banded halo (`BLOCK_C=64`) + coalesced `3×3` gather. Reuse existing `_COORD_CACHE` so `eval_eager_guard` needs zero changes! |
| `walnut_dropin/lifecycle_e2e.py` (`92`) | **DO NOT IMPORT!** | Proof artifact only | `walnut` already cleanly refactored `S1+S2+S3` natively without `__class__` mutation or monkey-patching. Use `convergence_parity_report.md` (`Δ=+0.000021`) and `test_walnut_dropin.py` as regression checklist only. |

### B. Post-Gen-6E / Gen 7 Gated A/B Queue (DO NOT Mix Into Lossless Gen 6E!)
These modules change model architecture or numerical precision and MUST be validated via 600s `J&F` A/Bs (coordinated with `@arch-critic`'s `docs/gen7_next_wave_plan.md`):
1. **`pixelshuffle4x` (`-20.64 ms` standalone, `-11.65 GiB` VRAM; `A4/A5` `-15.8 ms / -5.1 GiB` stacked):** Highest ROI architecture lever! **Two fixes before A/B:** (a) wire `PointRend` / fine-feature `_f2` compatibility (PS4x replaces `s=2` fine features), and (b) audit why `A4/A5` lost `+3.8 ms` at `384²` (`zclip`/CPU dispatch interaction) vs `S6`.
2. **`cudnn_fp8_sdpa` (`2435222`, `A2b` 100% dense `134.42 ms / 1.521×`, `-12.88 ms & -2.99 GiB` vs `S7`!):** **Standout Wave-2 kernel surprise!** Drives `libcudnn_graph.so.9` (`cuDNN 9.26`) native `sm_103` `tcgen05` FP8 SDPA fwd + 20-node bwd (`~2,800 TF`, **`1.45–1.53×` faster than BF16 SDPA**, `-0.80 GiB` activation VRAM, `0 B` persistent VRAM, strict `STATIC_TRAIN_LS` guard falling back to BF16 on eval/cooldown/variable-aspect!).
   - *Best target:* Dense `2H:2G:4A` (`4× FA3D` at `L=8,200`) or `T=16` (`L=16,392`). Skip on `AsymKV` `T=8` (`L_kv<=2,824` stays faster in BF16).
   - *Gate requirements:* Check `libcudnn_graph.so.9` `ctypes` ABI/SONAME across all 8 GPUs on `walnut` (identical `cuDNN 92600`), validate per-tensor FP8 Q/K/V quant via 600s `J&F` A/B with BF16 cooldown!
3. **`two_tap_decoder` + `T=16` Scaling (`2b40bae`, `-8.57 ms` standalone, `-0.83 GiB`; `T=16 B=2 512²`: Dense `194.9 ms`, AsymKV `168.1 ms`, SPRINT `156.5 ms`, `14.2–16.9 GiB`):** Note that stacked on `A7` (`SPRINT + PS4x`), `A8` only trims `-0.61 ms` bwd (`-0.32 GiB`), whereas on our standard 4-tap `s=2` decoder it saves **`~4–6 ms`**. Gate behind Gen 7 `J&F` A/B (`4 → 2` taps `[3, 7]`, pure-BF16 `ConvRMSAct`, trimmed `aux_heads` for DDP safety).
4. **`sprint_vos` (`997ee74`, `A7 118.03 ms @ 512²`, `A9 114.34 ms @ 512²`, `35.80 GiB`, ZERO NVFP4!):** 50% middle-block (`blocks[1..6]`) token patchout with `100%` dense `blk0/blk7` (`H-...-H`), protected prefix + `t=0`, dense highway residual fusion, and zero-recompile dense WSD cooldown (`sprint_active=False`). Beats `2H:4G:2A + NVFP4` by `-13.43 ms` while keeping all 4× `FA3D`! Major recipe change — test in Gen 7 `J&F` A/B.
5. **`nvfp4_mlp + nvfp4_fused_rmsnorm` (`2435222`):** `nvfp4_fused_rmsnorm.py` cleanly solves our `#604` `_skip_fused_norm2_mxfp8` gap via the exact Zero-Pass RMSNorm Global Scale Theorem (`s_global = sqrt(D)·max|w|/2688`, 0 `amax` launch, `-0.94 GiB` saved `h2` activations!). Still lowest priority vs `cudnn_fp8_sdpa` & `pixelshuffle4x`; before any 600s `J&F` A/B, change `dw1/dw2` `output_dtype` to `torch.float32` and XOR `_SR_STEP_COUNTER` by DDP rank so ranks don't share identical stochastic-rounding noise!

---

## 4. Disjoint 3-Builder Gen 6E Implementation Spec (Zero File Collisions)

Ready to execute in parallel immediately after Gen 6D completes. **Every file is owned by exactly one builder:**

| Builder | Assigned GPU (Unit Tests) | Exclusive Owned Files (ZERO Overlap!) | Core Deliverables |
| :--- | :---: | :--- | :--- |
| **`mixer-researcher`** | GPU 0 | `src/second_opt/vos/gdn2.py`<br>`src/second_opt/vos/attention_3d.py`<br>`src/second_opt/vos/hyena_nd.py`<br>`src/second_opt/vos/corr_kernels.py`<br>`tests/test_{gdn2,attention_3d,hyena_nd,corr_kernels}.py` | **`S4` `gdn2_fast`** + **`S5a` `fa3d_fused_prep` (incl. `AsymKV` `wo` MXFP8!)** + **`S7` `corr_hyena_fast`** |
| **`opt-explore`** | GPU 2 | `src/second_opt/optimizers/common.py`<br>`src/second_opt/optimizers/muon.py`<br>`src/second_opt/optimizers/okls.py`<br>`src/second_opt/optimizers/it_cancels.py`<br>`tests/test_opt_speedups.py` | **`S6` Remaining `opt_wave2`:** `CautiousAdamW` 1-CG + `Muon` Triton AOL/`bmm` + `OKLS` TF32 WY / `U_buf` SYRK / `min_block=256` |
| **`vos-arch-researcher`** | GPU 1 | `src/second_opt/vos/models.py`<br>`src/second_opt/vos/train_vos.py`<br>`tests/test_vos_models.py` | **`S5b` `gaa_flat_concat`** + **`train_vos.py` `256²` prior & `fp8_min_m` fix** |

> **Zero edits needed in:** `vos/regional_compile.py`, `vos/ema_clip.py`, `vos/fp8_fused.py`, `vos/loss_kernels.py`, `vos/data.py`, `distributed.py`, `train.py`.

---

### Builder 1 — `mixer-researcher` (`S4 + S5a + S7`)
**Owned files:** `vos/gdn2.py`, `vos/attention_3d.py`, `vos/hyena_nd.py`, `vos/corr_kernels.py`, and their unit tests.

1. **`S4` (`vos/gdn2.py` — port from `gb300_speedup_lab/loss_corr/gdn2_fast.py`):**
   - Port the 3 fused Triton prologue kernels (`_gdn2_x_pool_fwd/bwd`, `_gdn2_gate_vis_fwd/bwd`, `_gdn2_salience_sqrt_pi_fwd/bwd`) and the full-sequence zero-copy prefix fwd+bwd path natively inside `GatedDeltaNet3D._forward_from_qkv(...)` (preserving `_forward_from_qkv` signature used by `VOSHybridBlock`!).
   - Eliminate all `5×` eager `slice_backward` ops (`q_all[:, R:]`, `k_all[:, R:]`, `v_all[:, R:]`, `x_flat[:, R:]`, `sal_all[:, R:]`), reuse `buf` (`dv_w → v_w`) + recompute `q_f/k_w` in bwd (`-0.99 GiB` on `2×G`, `~-1.8 GiB` on `4×G`), and use symmetric `dG_sym` + `baddbmm_`.
   - Register custom ops under `second_opt::` with explicit `AutocastCUDA` + non-aliasing `register_fake`; verify all kernels stay `<= 64 KB` SMEM.
2. **`S5a` (`vos/attention_3d.py` — port from `gb300_speedup_lab/fp8_trunk/fa3d_fused_prep.py`):**
   - Port 1-launch `vos_fa3d_qkv_prep_v1` (fused Q/K-RMSNorm + 1× shared `cos/sin` 2D-RoPE + `v0_resid`, zero-atomic strided bwd) and `mxfp8_quant_bhld_to_blc_v1` (zero-copy strided `[B, H, L, D] → BLC` Dual-Axis `SWIZZLE_32_4_4` MXFP8 `wo` out-proj).
   - **Native improvement over `gemini1`:** Implement `FlashAttention3D._run_out_proj(attn_bhld)` using `mxfp8_quant_bhld_to_blc_v1` whenever `isinstance(self.wo, FP8Linear) and self.wo.cfg.enabled and self.wo.cfg.recipe == "mxfp8" and self.training and (B*L) >= self.wo.cfg.min_m`, falling back seamlessly to `attn_bhld.transpose(1,2).reshape(B,L,C)` + `self.wo(...)` during BF16 cooldown & eval (`0` recompiles!). Call `_run_out_proj` from **both** standard `FA3D` and `AsymKV-FA3D`!
   - Also keep `v0_resid` optional (`v0 is None` for block 0 / `AsymKV` cleanly handled).
3. **`S7` (`vos/corr_kernels.py` + `vos/hyena_nd.py` — port from `gb300_speedup_lab/loss_corr/corr_hyena_fast.py`):**
   - **`AnchorCV2` & `AnchorBwdWarp` (`vos/corr_kernels.py`):** Port `T`-split `bwd_dk` grid `(cdiv(N, BLOCK_K), B*T)` (`128 → 1,024` CTAs @ `512²`, zero atomics), SFU `tl.math.exp2` with pre-scaled `scale2 = scale * log2(e)`, 1-launch fused `D_row/D_fg/dz_dust` pre-reduction, and dual eager (`autograd.Function`) / compile (`torch.library.custom_op` under `second_opt::`) dispatch selected via `torch.compiler.is_compiling()`. Keep coordinates in existing `_COORD_CACHE` (no new module dict caches!).
   - **`Local4DCorr` (`vos/corr_kernels.py`):** Port C-tiled (`BLOCK_C=64`) Blackwell Tensor-Core banded halo `tl.dot` (`[32,64]@[64,64]`, zero spills) + unit-stride coalesced `3×3` gather.
   - **`HyenaND3D` (`vos/hyena_nd.py`):** Fuse 3-tap `dwconv1d_t(Q, K)` directly into `_hyena_inner_gate` inside `HyenaND3D._forward_from_qkv` (`hyena_nd.py:5287-5296`) with L2-hot in-place `z_bhl` & `q,k → dq,dk` staging (`-0.50 GiB` VRAM), keeping `eval_static_filter_cache` (`_eval_filter_cache` + `invalidate_eval_filter_cache()`) 100% intact!
4. **Unit Test Gate (GPU 0):** Full fwd+bwd FP32/BF16 parity (`max_abs < 1e-2` BF16 / `1e-4` FP32), `torch.compile(fullgraph=True)` + `eval_eager_guard` variable-aspect (`320×480`, `480×864`, `T=8/16`), BF16 cooldown toggle (`0` recompiles), and standalone speed checks on `256²/384²/512²`.

---

### Builder 2 — `opt-explore` (`S6` Remaining `opt_wave2`)
**Owned files:** `optimizers/{common,muon,okls,it_cancels}.py`, `tests/test_opt_speedups.py`.

1. **Unified Flat-Block-Table 1-CUDAGraph `CautiousAdamW` (`optimizers/common.py`):**
   - Port `_cadamw_flat_block_kernel` + `_build_flat_block_schedule` + single-CUDAGraph replay across all param groups using existing `_EventGuardedPinnedRing(64)` for volatile `g_ptrs_dev` and per-group scalars (`lr, beta1, beta2, bc1, bc2, wd_factor, eps`).
   - Read existing `self._fused_clip_scale` natively inside the kernel with zero-NaN-poison guard `tl.where(cs == 0.0, 0.0, g * cs)` (note: `ema_clip.py:1453` `attach_clip_scale_to_optimizer` ALREADY calls `leaf.set_fused_clip_scale(clip_scale)` on `CautiousAdamW` — **zero edits to `ema_clip.py`!**).
   - Guard capture with `not torch.cuda.is_current_stream_capturing()`, 1 per-stream warmup step, and automatic eager fallback on CPU / non-FP32 / non-contiguous / changing grad-set!
   - Expected live 8-GPU gain: **`-1.4 ms/step`** (100% replicated across all 8 ranks!).
2. **Fused 3-Kernel Triton AOL + Fast `bmm` Newton-Schulz (`optimizers/muon.py`):**
   - Port `_aol_row_l1_kernel`, `_aol_scale_x_flat_kernel`, `_aol_scale_a_flat_kernel`, and `_add_diag_bf16_kernel` directly into `MuonOptimizer._run_ns_bucket(...)` (for `bucket.ns_dtype == torch.bfloat16 and bucket.device.type == "cuda"`).
   - Replace `torch.baddbmm(x, B, x, beta=a, alpha=1.0)` with exact algebraic identity `_add_diag_bf16_kernel(B, R, float(a))` + `torch.bmm(B, x, out=x_next)` (`0 B` extra matrix scratch; strictly preserves zero-padded super-bucket rows!).
   - Keep `enable_dynamic_cg_aux_conv` (already in Gen 6D `muon.py`), canonical CG, BF16 `send_buf` writeback, and FP32 fallback 100% intact.
   - Expected live 8-GPU gain: **`-0.5 ms` (`aux_conv` replicated) + `-0.2 ms` (`mlp_opt` sharded)**.
3. **Fast Blackwell `OKLS` Wave-2 (`optimizers/okls.py` + `optimizers/it_cancels.py`):**
   - **TF32 Rank-k WY (`it_cancels.py`):** Port `_wave2_pz_gemm_tf32` + `_wave2_wy_sweep_tf32` (`BR=32, TC=128, num_warps=4, input_precision="tf32"`, `<5e-4` rel err — `10×` tighter than BF16 `P_bf16`!) with strict FP32 IEEE fallback for FP64/CPU/tests (`use_tf32_wy: bool = True` on CUDA FP32).
   - **Zero-VRAM cuBLAS `SYRK+EMA` (`okls.py:2090-2118` + `common.py`):** For square `m == n` two-sided OKLS buckets during `_run_steady_fast_stats` (`reuse_y_sketch=True`), reuse dead `mb.U_buf` (`(M, r, r)` FP32, untouched until `_run_steady_fast_apply`!) for `torch.bmm(mb.Y_bf16, mb.Y_bf16.mT, out_dtype=torch.float32, out=mb.U_buf)` + 1-launch `_wave2_syrk_ema_epilogue_kernel(S, mb.U_buf, alpha_vec, beta2, eps)`. (`0 B` extra VRAM!)
   - **`schur_min_block = 256` (`okls.py` default, currently `512`):** Keep `batched_cholesky_inv_refresh` / `schur_chol_inv_static_ws` **strictly under `no_tf32()`** (`persist_workspace=False`).
   - **Non-negotiable invariants:** Keep `exact_cov_every=1`, `staggered_refresh=False`, `on_precision_switch()`, `MARS-α`, `mup_okls_anchored`, and `set_fused_sendbuf()` 100% intact!
   - Expected live 8-GPU gain: **`-0.5..0.8 ms/step` steady + `-1.0 ms/refresh`**.
4. **Unit Test Gate (GPU 2):** Parity tests vs Gen 6D reference (`CautiousAdamW` `max_abs < 1e-6` + nonfinite `clip_scale=0.0` zero-NaN-poison test, `Muon` AOL+NS `cos >= 0.9999`, `OKLS` WY `< 5e-4` & `U_buf` SYRK `< 1e-4`), CUDAGraph capture & replay under `zero_grad(set_to_none=True)` + dynamic cosine LR, and dual-stream `HybridOptimizer.step_async(ema=...)` stress test!

---

### Builder 3 — `vos-arch-researcher` (`S5b` + `256²` Calibration Fixes)
**Owned files:** `vos/models.py`, `vos/train_vos.py`, `tests/test_vos_models.py`.

1. **`S5b` Native `gaa_flat_concat` (`vos/models.py`):**
   - Add `VOSHybridBlock.forward_flat_registers(self, x_cat, *, T, Hp, Wp, num_registers, v0=None, ...)` operating directly on flat `[B, R+L, C]` (`x_cat`) for non-`'H'` (`'G'` and `'A'`) blocks, passing `x_cat` directly into `fused_rmsnorm_shared_qkv` (or `self.norm1(x_cat)` for `AsymKV`) → `self.mixer._forward_from_qkv(...)` → `fused_add_rmsnorm_mlp_mxfp8` (zero `torch.cat`, zero `slice` split!).
   - In `CorrHyena4DV2.forward` and `CorrHyena4DV3.forward` (and any `mhc2=False` trunk loop):
     - Detect runs of consecutive non-`'H'` (`mixer_type in ("G", "A")` without mid-run hooks or `mhc2`).
     - Concatenate `x_cat = torch.cat([registers, x.reshape(B, L, C)], dim=1)` **ONCE** at the start of each consecutive `G/A` run, execute all blocks in the run via `blk.forward_flat_registers(x_cat, ...)` (supporting `grad_checkpoint` cleanly!), and split `registers, x = x_cat[:, :R], x_cat[:, R:].reshape(B, T, Hp, Wp, C)` **ONCE** at the end of the run (before `'H'` block, `mid_corr_block`, or tap extraction!).
     - *Tap extraction note:* When a decoder tap falls inside a `G/A` run (e.g. `tap_layers=(1, 3, 5, 7)` where layer `1` is `'G'` and layer `3` is `'A'`!), extract the tap cleanly via `x_cat[:, R:].reshape(B, T, Hp, Wp, C)` **without breaking the flat `x_cat` stream** passed to block `i+1`! (Note: because the tap view is read by the decoder/aux head, `x_cat` stays flat across `G→G→A`, still eliminating `5/6` full `torch.cat` copies and `x_cat` reconstructions!).
     - Preserve `mid_corr_block`, `mhc2`, `MFBank`, `PointRend`, `anchor_tok`, and `state_dict()` keys 100% identically (`0` parameter renames!).
2. **`256²` Calibration & `AsymKV` MXFP8 Fix (`vos/train_vos.py`):**
   - Update `SelfCalibratingStepBudget._res_prior_ratio` (`train_vos.py:1084`) from `{(256, 384): 1.56, (384, 512): 1.38, (256, 512): 2.15}` to `{(256, 384): 1.25, (384, 512): 1.42, (256, 512): 1.78}` so `256² → 384² → 512²` step budgets do not overshoot on `3:1` models.
   - When `asymkv` is enabled alongside `256²` ProgRes (and user did not explicitly set `--fp8-min-m`), auto-clamp effective `fp8_min_m = min(fp8_min_m, 2048)` (or log a clear warning) so `AsymKV` `wk`/`wv` (`M_kv = 2,848 @ 256²`) stay on MXFP8 instead of silently falling back to BF16!
3. **Unit Test Gate (GPU 1):** Bit-exact fwd+bwd parity (`max_abs == 0.0` in FP32, `< 1e-4` in BF16) between `gaa_flat_concat` and legacy per-block concat on BOTH `corrgdn2_v2_2048_l8` (`2H:2G:4A`), `corrgdn2_3to1_asym_v2_2048_l8` (`2H:4G:2A`), and `corrgdn2_3to1_mfbank_2048_l8`, with `grad_checkpoint=True/False`, `mhc2=True/False`, `regional_compile=True`, and `eval_eager_guard`!

---

## 5. Pre-Showdown 8-GPU DDP Verification Gate (`vos-verifier` / `vos-scout`)

Once all 3 builders land and pass single-GPU unit tests, run a **3-check 8× B300 DDP Gate** (~3 min total wall time) before launching the `600.0 s` Mega-Showdown:

1. **Check 1 (`corrgdn2_v2_2048_l8`, `2H:2G:4A`, `384:0.40, 512:0.60`, `40` steps + `10%` BF16 cooldown + Dual-Val):**
   - Pass criteria: `0` NaNs, `0` `reducer.cpp:337` warnings, `0` post-warmup / BF16-cooldown / post-val recompiles, `384² <= 94 ms`, `512² <= 160 ms`, `opt <= 2.8 ms`, `ema == 0.00 ms`, Peak VRAM `<= 40.5 GB`.
2. **Check 2 (`corrgdn2_3to1_asym_v2_2048_l8`, `2H:4G:2A + AsymKV + RMSNorm2D`, `256:0.30, 384:0.35, 512:0.35`, `50` steps so `256²` gets `>= 12` steady steps! + Dual-Val):**
   - Pass criteria: `256² <= 92 ms` (down from `116.5 ms`!), `384² <= 100 ms` (down from `121.6 ms`!), `512² <= 140 ms` (down from `158.3 ms`!), `opt <= 2.8 ms`, `ema == 0.00 ms`, Peak VRAM `<= 38.5 GB`, and verify `AsymKV` `wk`/`wv` execute MXFP8 at `256²`!
3. **Check 3 (`corrgdn2_3to1_mfbank_2048_l8`, `v6_natocc`, `512²`, `20` steps + 10-step loss parity vs Gen 6D seed=42):**
   - Pass criteria: `512² <= 142 ms`, `opt <= 2.8 ms`, Peak VRAM `<= 38.5 GB`, 10-step real-data loss parity `|Δ_loss| < 0.005`, exact `ShardedPowerModelEMA` (`swa_85/90/95` + `0.025/0.060/0.105`) `swap_in` + `invalidate_eval_filter_cache()` verified!
