# Stage-0 Dual Fixed-Point Certification & Stage-1/Gen-23 Launch Audit (2026-12-04)

## 1. Stage-0 Dual Fixed-Point Certification (`0 P0 / 0 P1` Across All 3 Lanes)

All Stage-0 hardening, CroissAttn 7-invariant fixes, trainer/data hygiene fixes, default promotions, and safe `G8-B1/B2` ports passed mandatory iterative fixed-point independent review by **BOTH Astra-6.2 AND Carbon High (`0 P0 / 0 P1`)**:

- **Lane A (CroissAttn 7 Invariants, Loss/DDP, GMoE, Seam-2, NVFP4, Gluon, AttnRes, MFBank, `CautiousAdamW`):**
  - Astra-6.2 Pass-8: `VERDICT: PASS (0 P0 / 0 P1)` (all 7 CroissAttn invariants PASS).
  - Carbon High Pass-8 (`#1426`): `VERDICT: PASS (0 P0 / 0 P1)`.
  - Key fixes: explicit zeroing of empty-expert `F.grouped_mm` slices & FP32 `out_dtype` across `expert_ops`/`G4`/`G8-A`/`G5-B`; uniform 58-elem DDP overflow lockstep (`second_opt::check_ddp_aux_overflow_v1`, capture-safe); source-grid `ignore_pixel_mask` & `ign_eff` target masking (`NaN × 0` isolation across main, aux, S4 pass-1, S4 unc, corr dustbin, PointRend, flicker); Seam-2 `Q16` Hadamard RHT + pre-RHT `NaN` sanitization + short fused / `T>32` causal prefix guards; nested reentrant/non-reentrant checkpoint scopes; Dynamo-safe ordered GPU SR seed (`second_opt::nvfp4_advance_gpu_sr_seed_v1`); per-expert `[32]` `CautiousAdamW` + decoupled WD on inactive experts; `MFBank` Q2 FP32 replay rowsum fix + opt-in `mfbank_causal_best` & log-space inward `logit_scale`.
  - Verification: `tests/test_stage0_croissattn_fixes.py` `123/123` GPU PASS (`692+` total Lane-A GPU tests PASS), `0/0/0 B` `sm_103a` spills across all 64 modified Triton kernel families (`404/404` Gen 20D + `89/89` `_combine_kernel` + `15/15` `_q4_s4_unc_pass1_bwd_kernel`), `0` divergent barriers.
- **Lane B (`train_vos.py`, `ema_clip.py`, `eval_vos_streaming.py`, `scripts/run_vos_study.py`):**
  - Astra-6.2 Pass-12: `VERDICT: PASS (0 P0 / 0 P1)`.
  - Carbon High Pass-12 (`#1389`): `VERDICT: PASS (0 P0 / 0 P1)`.
  - Key upgrades: promoted locked defaults (`--rgb-norm minus1_1` with `ck["rgb_norm"]` auto-read, `VOSLossQ4Gen20D`, `--tta-fusion conf_clamped --ms640-weight 0.65`), 7-date EDM2 tail archive + closed-form `(sigma_dense, sigma_expert)` synthesis + pure-BF16 SWA (`0.04/0.07/0.095`) + fixed-threshold `occ_gated_jf` export ranking + live `route_bias` preservation, post-calibration exact `5.0%` warmup, Stage-4 interleaved `T=8` `mbs=8`, exact fork stage remapping & `_current_aug_recipe_sig()`.
- **Lane C (`data.py`, `vos_aug_triton.py`, `g8_rmsnorm_sm103.py`, `g8_gn_sm103.py`, `g8_trunk_bw_fusions.py`, `g5_elem_memcpy_fusions.py`):**
  - Astra-6.2: `VERDICT: PASS (0 P0 / 0 P1)`; Carbon High: `VERDICT: PASS (0 P0 / 0 P1)` (`152/152` GPU tests PASS, `0/0/0 B` spills).
  - Key additions: Gen-23 long-recording `T=8` window sampler (`contiguous`, `spread`, `reapp_matched` over `13,298` `>=32f` tracks & `5,355` age/gap-matched reapp events on `v10_t16_noleak` with zero-leak exclusion), without-replacement per-domain queues, deployment chronology cooldown, safe `G8-B1/B2` (`router_cast_fork=False`, `gmoe_dual_linear=False`).

## 2. Stage-0 Live 8× B300 DDP Smoke & Interleaved `G8-B1/B2` A/B (`smoke_a/a2_base` vs `smoke_b/b2_g8b`)

- 4 interleaved 16-step `512² T=8` `mbs=8/GPU` live 8× B300 DDP runs (`H4-K4`, `v9_r3_noleak`, `VOSLossQ4Gen20D`, `NCCL_NVLS_ENABLE=0`):
  - **100% clean:** `0` spikes, bit-identical step-1 `loss=3.9263`, clean `[fp8-cd]` at step 16/16.
  - **Speed & VRAM vs `g22_2`:** `fwd=82.4 ms` (vs `g22_2` `87.4–92.8 ms`), `bwd+ar=179.3 ms` (`G8-B1/B2` `-1.0 ms` faster than `base` `180.6 ms`; parity with `g22_2` `178–180 ms`), peak VRAM `76.4 GB` steady / `83.6 GB` cooldown (`4.7 GB` lower than `g22_2`'s `88.3 GB`!).

## 3. Stage-1 CPU Platt HMM Calibration Finding (Zero-Leak 5-Fold Rec-Disjoint CV)

- Unweighted BCE Platt (`a=1.14, b=+1.59`) improves calibration (`NLL 0.3865 -> 0.2588`, `Brier 0.1225 -> 0.0786`) on `g22_2` (`88.2%` visible frames), but hurts J&F (`-1.09 pp`) at fixed `0.50` threshold because Bayes-optimal J&F gating requires `P(vis) < 1 / (1 + E[JF_raw | vis]) ≈ 0.61`.
- Decision-theoretic 1-scalar logit shift tuned on `g22_3` (`b = -0.15`) gives only `+0.05 pp` frozen on `g22_2` (`+0.47 pp` SA-V vs `-0.17 pp` LVOS & `-0.9 pp` S_R@5) and **`+0.01 pp`** under strict 5-fold recording-disjoint CV (`g21_2` optimum is `b = 0.00`). Stock `HMM-v3b` is already near the static scalar Pareto frontier; context-dependent gating belongs to Phase 6/8.

## 4. Gen 23 Overnight Queue (`results_vos/specs/gen23_600s_hardened_ablations.json`)

10 matched `600 s` `H4-K4` arms (`v9_r3_noleak`, seed 42, `G8-A/B1/B2`, `VOSLossQ4Gen20D`, `VFL 0.80 + tau=4.5 + emp=0.30 + L4`, 7-date EDM2 archive) + full 325-video strict causal streaming (`W=8 spread`, `HMM-v3b`, native router):
`g23_0` (ctrl), `g23_1` (causal MFBank + inward `logit_scale`), `g23_2` (long-window contiguous ctrl), `g23_3` (`spread`), `g23_4` (`spread` + endpoint-only), `g23_5` (`reapp_matched`), `g23_6a` (GMoE unfreeze `0.98` + `clip=0.80`), `g23_6b` (`expert_wd=0.0225`), `g23_7` (without-replacement domain queues + chronology CD `70–90%`), `g23_8` (isolated `frame_photo_drift=0.20`).
