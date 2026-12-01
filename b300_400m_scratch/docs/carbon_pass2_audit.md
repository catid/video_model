# Carbon Independent Pass-2 Audit — Post-Reboot Phase-1 Changes & Gen 11 Gate/Full Readiness

**Auditor:** `@carbon-bug-check` (`gemini-4-carbon-high`, independent blind cross-family pass — CPU-only `CUDA_VISIBLE_DEVICES=""`, zero GPU touch, zero reads of `docs/astra_*`)  
**Date:** 2026-11-30  
**Scope:** Full line-by-line & CPU-repro audit of all Phase-1 post-reboot implementations (`#1124`, `#1129`, `#1130`, `#1135`, `#1137`):
1. `src/second_opt/vos/attnres_triton.py`, `src/second_opt/vos/nvfp4_mlp.py`, `src/second_opt/vos/nvfp4_qkv.py`
2. `src/second_opt/vos/models.py`, `src/second_opt/vos/hier_rec_mem_triton.py`
3. `src/second_opt/vos/vos_aug_triton.py`, `src/second_opt/vos/data.py`, `src/second_opt/vos/train_vos.py`, `src/second_opt/vos/synthetic_t16.py`, `src/second_opt/vos/loss_kernels_q4.py`, `scripts/run_vos_study.py`, `results_vos/specs/gen11_attnres_power_aug_{gate,full}.json`

---

## 1. Executive Verdict: **GO FOR GEN 11 GATE (120s × 8) & GEN 11 FULL (600s × 8)**

| Severity | Count | Live Gen 11 Impact | Summary |
| :--- | :---: | :--- | :--- |
| **P0 (Critical / Crash / Silent Corruption on Live Path)** | **0** | None | Zero P0 issues across all 12 audited files & 16 Gen 11 specs. |
| **P1 (High / ML Quality or Calibration Regression on Live Path)** | **0** | None | All prior Gate-B (`[GB-P0-1]`, `[GB-P1-1..8]`, `[CARBON-GB-P1-1..5]`) & AMP (`[AMP-P1-1..6]`, `[AMP-P2-1..4]`) fixes verified end-to-end. |
| **P2 (Medium / Dormant Non-Live Feature Path)** | **1** | **None** (`grad_checkpoint=False` on all 16 Gen 11 arms) | `[PASS2-P2-1]`: Multi-block `grad_checkpoint=True` advances GPU `_GPU_SR_SEED_BUFS` in `nvfp4_mlp` / `attnres_triton` without snapshotting/restoring it in `_grad_ckpt_nvfp4_safe`, causing minor `col`-SR nibble drift during recomputation when `>= 2` blocks are checkpointed. |
| **P3 (Low / Standalone Test Helper Hygiene)** | **1** | **None** | `[PASS2-P3-1]`: Standalone test helper `vos_aug_triton_run_stage1_from_meta` relies on default `MAYBE_AA=True` and assumes `out_dtype in {bf16, fp32}`. |

** Clear Gate Decision:** **UNCONDITIONAL GO** to launch Phase-3 `gen11_attnres_power_aug_gate.json` (and `gen11_attnres_power_aug_full.json`) once GPUs `0..7` finish the read-only Gen 10B streaming eval. No code changes are needed before launch; `[PASS2-P2-1]` can be patched cleanly post-gate (~8 LOC).

---

## 2. Findings (Non-Blocking for Gen 11 Gate / Full)

### `[PASS2-P2-1]` (P2, Dormant — `grad_checkpoint=True` Only): Un-Snapshotted `_GPU_SR_SEED_BUFS` Causes Multi-Block Recompute Col-SR Seed Drift
- **Exact Locations:**
  - `src/second_opt/vos/models.py:7896-7956` (`_grad_ckpt_nvfp4_safe`) & `models.py:21213..21363, 22577` (non-AttnRes `CorrHyena4DV3` raw `grad_ckpt` sites)
  - `src/second_opt/vos/nvfp4_mlp.py:1728-1736` (`_nvfp4_rotate_amax_ring_v1`), `1838` (`_nvfp4_quant_dual_delayed_v1`), `2273` (`_fused_rmsnorm_nvfp4_dual_delayed_v1`)
  - `src/second_opt/vos/attnres_triton.py:4630` (`_TapeMergeNVFP4MLPFn.forward` Stage-2 NVFP4 quant)
- **Mechanism:**
  1. Phase-1 replaced host-to-device SR seed staging with a process-global per-device 1-element `int32` tensor `_GPU_SR_SEED_BUFS[dev_idx]`, incremented in-place (`cur + 1`) inside `_rotate_amax_ring_kernel(..., ADVANCE_SR_SEED=True)` on every `nvfp4_mlp` block (`0..6`).
  2. Unlike `nvfp4_qkv.py:1958, 2273` — which sets `use_gpu_seed = bool(sr_col_on and torch.cuda.is_current_stream_capturing())` and uses deterministic `sr_seed` in eager mode — `nvfp4_mlp.py:1838, 2273` and `attnres_triton.py:4630` pass `USE_GPU_SEED=True` **unconditionally** whenever `sr_col_on` is active.
  3. `_grad_ckpt_nvfp4_safe` (`models.py:7919-7940`) snapshots/restores `amax_ring`, `_RING_SEEDED_MASK`, and CPU `_SR_STEP_COUNTER`, **but omits `_GPU_SR_SEED_BUFS[dev_idx]`**.
- **Trigger & Impact:**
  - Single-block `grad_checkpoint` unit tests pass because no subsequent block advances `_GPU_SR_SEED_BUFS` between Block 0 forward (`G_1`) and Block 0 recompute (`G_1`).
  - When `>= 2` NVFP4 blocks run under `grad_checkpoint=True` (`blocks[0..6]`), Blocks `1..6` advance `_GPU_SR_SEED_BUFS` to `G_7` during forward. During backward recomputation of Block `b in 0..5`, `_nvfp4_rotate_amax_ring_v1` hits `_RING_CKPT_REPLAY` and returns early without restoring `_GPU_SR_SEED_BUFS` to `G_{b+1}`, so recomputed `col` stochastic-rounding nibbles (`h2_col_t`, `w1_col_t`, `a_col_t`, `w2_col_t`) use `G_7` instead of `G_{b+1}`.
  - Tensor shapes, strides, and `amax` scales (`s_global_row/col`) are 100% preserved (no `CheckpointError` or scale jump), and **all 16 Gen 11 Gate/Full arms run with `grad_checkpoint=False`**, so live impact is **zero**.
- **Minimal Post-Gate Fix (~8 LOC):**
  - Either gate `use_gpu_seed = bool(sr_col_on and _is_stream_capturing())` in `nvfp4_mlp.py:1838, 2273` and `attnres_triton.py:4630` (matching `nvfp4_qkv.py`), OR snapshot `saved_gpu_sr = _GPU_SR_SEED_BUFS[dev_idx].clone()` before forward and `copy_(saved_gpu_sr)` on `_is_recompute` inside `_grad_ckpt_nvfp4_safe` (and route non-AttnRes `CorrHyena4DV3` checkpoint calls through `_grad_ckpt_nvfp4_safe`).

### `[PASS2-P3-1]` (P3, Test Helper Hygiene): `vos_aug_triton_run_stage1_from_meta` Implicit `MAYBE_AA=True` & `out_dtype` Guard
- **Exact Location:** `src/second_opt/vos/vos_aug_triton.py:3170, 3211-3255`.
- **Detail:** Both `_vos_aug_base_warp_kernel` (`L2128`) and `_vos_aug_overlay_warp_kernel` (`L2344`) define default `MAYBE_AA: tl.constexpr = True`, so `vos_aug_triton_run_stage1_from_meta` works cleanly, and `vos_aug_triton_forward` (`L3635`) passes `MAYBE_AA=maybe_aa` explicitly. Adding `assert out_dtype in (torch.bfloat16, torch.float32)` in `vos_aug_triton_forward` post-gate prevents silent `float32 -> float16` implicit cast if a caller ever passes `torch.float16`.

---

## 3. Scope-by-Scope Verification Matrix

### Scope 1: `attnres_triton.py`, `nvfp4_mlp.py`, `nvfp4_qkv.py`

| Item | File & Lines | Verification Result |
| :--- | :--- | :--- |
| **`[GB-P0-1]` C-Launcher Dtype Keys & `K4` Forward-Rounded `p_fwd`/`regs_fwd`** | `attnres_triton.py:1758-2958, 3629-3631, 4553-4555` | **CLEAN.** Every `_fast_triton_launch` cache key across `K1`, `K1b`, `K2a`, `K2b`, `K2c`, `K3`, `K4`, `K4b`, `K5a-1w`, `K5b-i`, `K5b-pair`, `K5b-ii`, `K5c`, `K6`, and `s2_key` includes every tensor pointer's `dtype`, `_ptr_align_mask(...)`, and `_int_spec_tag(...)` (`1` vs `% 16 == 0` vs other). `K4` receives forward-quantized `p_fwd`/`regs_fwd` and casts `dp`/`d_regs` back to original dtypes & shapes. |
| **`[GB-P1-2]` Tap-0 Readout Pre-Norm `xhat0` (`K2c` + `K6` + Fallback)** | `attnres_triton.py:690-740, 1625-1706, 2039-2085, 4331-4462` | **CLEAN.** `K2c` computes `rstd0` directly from pre-norm `h0_raw`; `K6` and PyTorch fallback reconstruct `xhat0 = h0 * r0` from saved pre-norm `h0` for `NORM0_MODE == 1` (`RMSNorm`) and `NORM0_MODE == 2` (`LayerNorm`). Confirmed via exact FP64 `torch.autograd.gradcheck`. |
| **1-Warp Barrier-Free `K5a` (`_attnres_p1_bwd_scores_1w_kernel`)** | `attnres_triton.py:1065-1174, 2410-2445` | **CLEAN.** `num_warps=1`, `k_lanes = tl.arange(0, 32)` (`K <= 18 <= 32`), `BLOCK_D <= 128` loop over `D`, `a` masked to `0.0` for `k >= K` prior to `D1 = tl.sum(a * g_vec, axis=0)`, writing `a * (g_vec - D1 + dL)` masked by `k_lanes < K`. Zero `BAR.SYNC`, zero SMEM, exact FP32 softmax centering. |
| **`#1123`/`#1128` §3.3 `K5b-pair` & Exact Future-Query Guard** | `attnres_triton.py:1400-1490, 2670-2726, 4006-4063` | **CLEAN.** `_TapeCommitFn.backward` pairs `(slot_k - 1, slot_k)` only when `tape.future_qs_by_source[slot_k - 1] == tape.future_qs_by_source[slot_k]`, `len(prev_dict) == len(ordered_keys)`, `sorted(prev_dict.keys()) == ordered_keys`, and every `(q_idx, dh is dh, is_reg, r_prefix)` matches; `(ordered_keys_tup, db_prev)` is asserted again on pop (`L4007`). |
| **`K4 RECONSTRUCT_H` (`-1.07 GiB` Saved Activation Reduction)** | `attnres_triton.py:861-876, 992-994, 4663, 4891` | **CLEAN.** `K3` (`OUT_MODE=1, 2`) quantizes `hv_cast = (one_m_a * h1 + alpha_p * pv).to(out_dtype)` before computing `rstd_h`; `K4` (`RECONSTRUCT_H=True`) recomputes `(oma * h1 + ap * pv).to(h_p1_ptr.dtype.element_ty).to(tl.float32)` from identical `h_p1`, `p_fwd`, `alpha_p`, `one_m_a` -> bit-exact `hv`. |
| **Zero-Copy Strided `[B, L_tok, D]` Views + `allow_alias=True`** | `attnres_triton.py:222-259, 1732-1733, 1834-1866`; `models.py:22023, 22134` | **CLEAN.** `_extract_spatial_layout` detects `stride = ((R + L_tok)*D, D, 1)` (`gap_rows = R`), all kernels map row `m -> m + (m // L) * R` in `int64`, and `b_out = ac.detach()` on `c is None` prevents autograd cycles. Verified with FP64 `gradcheck` on `.split([R, L], dim=1)` views. |
| **GPU `int32` SR Seed Advance & Packed-2 MXFP8 Quant** | `nvfp4_mlp.py:268-295, 1728-1736`; `nvfp4_qkv.py:3027-3120, 3561-3571` | **CLEAN.** Zero D2H/H2D copies in CUDA-Graph / steady-state rotation; `_s14_mxfp8_quant_packed2_kernel` C-launcher guards `R >= 16`, `R % 16 == 0`, `C % 16 == 0`, `num_r_tiles > 1`, `num_c_tiles > 1`, and 16B alignment. |

### Scope 2: `models.py`, `hier_rec_mem_triton.py`

| Item | File & Lines | Verification Result |
| :--- | :--- | :--- |
| **`[CARBON-GB-P1-1]` 5 Gen 11 `AttnRes` Presets & `_no_weight_decay`** | `models.py:8450-8525, 22990-23060` | **CLEAN.** All 5 `GEN11_ATTNRES_PRESETS` (`n4`, `blk`, `full_dualtap`, `s8win2_full_dualtap`, `ic2_full_dualtap`) zero-initialize all depth-query parameters (exact uniform `1/K` step-0 depth routing), mark `_no_weight_decay = True`, and pass CPU BF16-autocast forward/backward with finite non-zero router gradients. |
| **`[AMP-P1-1..6]` & `[AMP-P2-1..3]` `autocast(enabled=False)` Guards** | `models.py:7725, 7854, 8060, 8099, 10055, 10474, 10912, 14361, 19118, 20066, 20317`; `hier_rec_mem_triton.py:2092` | **CLEAN.** Every dense spatial/memory matching `bmm`/`matmul`, `PromptAnchorTokenizer`, `HighResBoundaryStem`, `PromptPatchEmbed`, `DualPathS4PromptSkip`, `FlowGuidedS8AnchorCorr`, `DecoderIterCorr2Pass`, `CutieDRMSlotModule`, `_PyTorchAttnResSession`, and `ObjPtrCrossAttnMid` runs strictly in FP32/FP64 outside outer BF16 autocast. |
| **`MemQualityHead` Pure Monotone Attenuation (`.clamp_min(0.2)`)** | `hier_rec_mem_triton.py:2419-2427` | **CLEAN.** `gate_pos = gate_s.clamp_max(1.0); write_scale = (1.0 - gate_pos * (1.0 - q_score)).clamp_min(0.2)` satisfies `write_scale == 1.0` at Step 0 and `write_scale in [0.2, 1.0]` everywhere (`gate_pos in [0, 1]`, `q_score in [0, 1]`), while preserving exact non-zero gradient through `mem_qual_gate` at `0.0` (`g0 = -10.0575`) and `< 0` (`g_neg = -1.9774`, exact `0.2x` leaky STE), which `.clamp(0.2, 1.0)` would have zeroed at the `1.0` boundary. |

### Scope 3: `vos_aug_triton.py`, `data.py`, `train_vos.py`, `synthetic_t16.py`, `loss_kernels_q4.py`, `run_vos_study.py`, & Gen 11 Specs

| Item | File & Lines | Verification Result |
| :--- | :--- | :--- |
| **Moving Occluder Sweep (`probs[24]`, `FLAG_OCC_SWEEP`)** | `vos_aug_triton.py:1200-1495, 1551-1620, 2596-2650` | **CLEAN.** (a) `t == 0` never touched (`chosen_ts >= 1`); (b) `255` void pixels strictly preserved (`in_strip = in_strip & (ign_bit == 0)`, `ign_out` untouched); (c) `>= 1` visible post-sweep reappearance frame guaranteed (`L1290-1370`); (d) `1.5 px` analytical rim feather (`0.35 + 0.65 * min(en, et)`) with hard `in_strip` mask/distractor clearing and exact `pix_cnt` atomic updates for `K=1..3`; (e) mutually exclusive with `occ_aug_v2` & `b1` (`do_sweep == 0` guard in `_finalize_overlays_and_photo_kernel`); (f) `0.0` prob is bit-exact no-op (`ever_has_occ_sweep=False` skips `_plan_occ_sweep_kernel` completely). |
| **Smooth Camera Affine (`probs[25]`) & Downscale 2×2 AA (`probs[26]`)** | `vos_aug_triton.py:665-755, 1085-1102, 2187-2231, 2389-2433` | **CLEAN.** Camera pan/zoom/roll interpolates smoothly from `0` at `t=0` (`m_cand[0]` unchanged) with `t=0` warp verification fallback; `FLAG_AA_DOWNSCALE` activates 4-tap supersampling only when `probs[26] > 0.5` and effective scale downsamples by `> 1.22x` (`max(det, hypot)` guard). |
| **`[GB-P3-4]` Non-Blocking Multi-Slot Stack Pull (`stack_k > 1`)** | `data.py:3586, 4425-4476, 5013` | **CLEAN.** `_try_pull_nonblocking_stack` restores partial pops onto `_ready_overflow` via `reversed(pulled)` + `appendleft` (exact FIFO order, zero lost batches, zero main-thread stalls when `mbs=16` stacks `4 × 4` slots). |
| **`[GB-P1-1]` / `[CARBON-GB-P1-5]` / `[GB-P1-8]` Synthetic-T16 & Fork RNG** | `synthetic_t16.py:1145-1156, 2069-2077, 2270-2320`; `train_vos.py:757-775, 1831-1922, 8974-9070, 10180-10250` | **CLEAN.** Fail-fast `ValueError` on `K > 1` + `T > 8`; `distractor_mask` preserved across all 4 `Synthetic-T16` modes; Stage-0 `_apply_stage_aug_guards` re-applied after `mono_t16_to_t8_prefetcher` & `real_t16_prefetcher` creation; `SyntheticVOSPrefetcher`, `SyntheticT16BatchAdapter`, and NVFP4 rings/SR seed round-trip cleanly under `torch.load(..., weights_only=True)` (CPU-verified). |
| **`[GB-P2-9]`, `[GB-P2-10]`, `[AMP-P2-4]`, & Cooldown Scaling** | `train_vos.py:589-636, 1004, 2227-2243, 10568-10576, 10644-10647`; `loss_kernels_q4.py:12818` | **CLEAN.** `_reset_s15_amax_rings_safe` resets S15 FP8 SDPA rings on `(hw, T, mbs)` switches; `resize_vos_batch_gpu` uses rectangular `(H // th, W // th)` pool kernel/stride to target `(th, th)`; `VOSMultiObjLossQ4.forward` & `_compute_corr_aux_loss_dispatch` enforce `autocast(enabled=False)`; `occluder_sweep_prob` & `camera_affine_prob` anneal cleanly during `aug_cooldown`. |
| **`[GB-P1-6]` Calibration & 16-Arm Gen 11 Gate/Full Specs** | `scripts/run_vos_study.py:1510-1524, 1608-1662, 1862-2095, 3030-3195`; `results_vos/specs/gen11_attnres_power_aug_{gate,full}.json` | **CLEAN.** CPU-verified all 16 arms (`8` Gate × `120s`, `8` Full × `600s`) end-to-end through `load_custom_spec_file` -> `build_torchrun_command` -> `train_vos.build_vos_arg_parser().parse_args`: 100% 1:1 parameter match, `temporal_stride_prob == 0.0` on all 16 arms, `SelfCalibratingStepBudget` C1/C2 verified on `[4,4,4]`, `[16,8,4]`, and `[16,8,8]` (`C2` fires at step `385..573 < tot1` on 120s and `1706..2658 < tot1` on 600s), and `g11_3` (`16,8,8`) LR/WD/EMA/OKLS-RF scaling (`lr=0.039`, `aux_lr=1.3x`, `mlp_lr=1.3x`, `aux_conv_lr=1.3x`, `wd * 1/sqrt(2)`, `ema_update_every=2`, `warmup_frac=0.05`, `rf=20->28->40`) is internally consistent across both Gate and Full. |
