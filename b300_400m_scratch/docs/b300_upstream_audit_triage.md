# Upstream `ASTRA_UPSTREAM_SUBFOLDERS_AUDIT.md` (`94e38f8`) Triage vs. Live Gen 10B Tree

- **Auditor:** `@carbon-bug-check` (`gemini-4-carbon-high`, CPU-only `CUDA_VISIBLE_DEVICES=""`, read-only on `src/`, `scripts/`, `tests/`, `data/`, `results_vos/specs/`)
- **Upstream Source Audited:** `gb300_speedup_lab/audits/ASTRA_UPSTREAM_SUBFOLDERS_AUDIT.md` (`video_model` commit `94e38f8`, which audited an older snapshot of `b300_400m_scratch/` @ `fcb2eff` prior to our Gen 10B sprint)
- **Target Baseline Verified:** Live `/home/catid/second/` workspace (post-Lanes 1–7 fixes + `#1051` v2 `*_noleak` manifests) and live spec `/home/catid/second/results_vos/specs/gen10b_full.json` (`8` runs across `6` `slimb_hprefp8_*_2048_l8` presets).

---

## 1. Executive Summary & Gate Verdict

**GATE VERDICT: CLEAR TO LAUNCH GEN 10B GATE (`0` Category A Live Blockers).**

All **53** `[P0]`/`[P1]` findings (`1 P0 + 52 P1`) in Part A (`b300_400m_scratch/`) of `94e38f8` were independently verified against our live `/home/catid/second/src/` tree and `results_vos/specs/gen10b_full.json`:

| Category | Meaning | `[P0]` | `[P1]` | Total |
|---|---|---:|---:|---:|
| **(A) LIVE BLOCKER on Gen 10B** | Reproducible bug on live Gen 10B path requiring pre-Gate code fix | **0** | **0** | **0** |
| **(B) Already Fixed in Local Tree / Sprint** | Fixed in Lanes 1–7 (`#1037`–`#1051`) or local `#990`/`#994` commits | 0 | 14 | **14** |
| **(C) Dead / Non-Gen10B / Non-Triggering** | Inactive flag/preset/LLM-only path, clip-VOS design contract, or zero prevalence | 1 | 38 | **39** |
| **Total Triaged** | **100% of `B300-P0-*` and `B300-P1-*` items** | **1** | **52** | **53** |

---

## 2. Deep-Dive Verification of the 5 Highlighted Priority Candidates

1. **`B300-P0-1` (`HybridOptimizer.step_async` 8-rank phase deadlock on `debug_iso`) → Category (C)**
   - **Live Code:** `src/second_opt/train.py:479-489` (`has_composite` checks local `mlp_opt`/`attn_opt` while `SplitPhaseShardingPlan.has_split` at `src/second_opt/distributed.py:660` is global).
   - **CPU Verification on Gen 10B:** Instantiated all `6` Gen 10B presets (`corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_slimb_hprefp8_{...,closedloop_fgkv,discmf_ptr_mq,ic2,mo_idbank_k3,s8win2}_2048_l8`) + `debug_corr4d_v3` across all `8` ranks (`world_size=8`) via `partition_vos_model` + `create_vos_optimizer("hyb_norokls_normuon_v3")` + `enable_optimizer_speedups`:
     - Every Gen 10B preset gives **`mlp_by_rank = [2, 2, 2, 2, 2, 2, 2, 2]`**, **`attn_by_rank = [4, 4, 4, 4, 4, 4, 4, 4]`**, **`aux_conv_by_rank >= 1`** on every rank (`has_split=True`, `has_composite=True`, `has_post=True` on all 8 ranks; **`MISMATCHES = []`**). Only affects tiny LLM `debug_iso`.

2. **`B300-P1-02` (FP32 `channels_last` 4D weight gather corruption) → Category (B)**
   - **Live Code:** Gen 10B uses `SplitPhaseShardingPlan` (`PipelinedAsyncSyncHandle.wait` at `src/second_opt/distributed.py:598-602`), which **already unpacks per-parameter** via `if _is_flat_contig(p.data): _flat_storage_view(p.data).copy_(rv)`. (Only legacy `ShardingPlan.AsyncSyncHandle.wait` at `distributed.py:272-277` has the all-or-nothing bucket check, and even there, only when a bucket mixes flat-contiguous and non-flat-contiguous tensors.)
   - **CPU Verification on Gen 10B:** Applied `patch_channels_last_1x1` across all `6` Gen 10B presets and verified `non_flat = []` (`100%` of parameters satisfy `_is_flat_contig(p.data) == True`). Also verified `MuonOptimizer` (`aux_conv_opt`) on `channels_last` vs contiguous 4D `Conv2d`: max weight diff `7.45e-9`, `channels_last` layout preserved.

3. **`B300-P1-06` (Compiled checkpoints silently dropping `64/249` `_orig_mod.` weights) → Category (B)**
   - **Live Code:** `gen10b_full.json` sets `"compile": false, "compile_conv_heads": true`, which calls `apply_regional_compile` (`src/second_opt/vos/regional_compile.py:440-520`) using in-place `mod.compile()` rather than `compile_blocks()`. Furthermore, Lane 1 (`#1043`, `src/second_opt/vos/train_vos.py:9587-9589`) hardened `--eval-only-checkpoint` to `weights_only=True` and `strict=True`, and Lanes 1–3 (`#1039, #1042, #1043`) implemented full stateful `--save-fork-frac` / `--resume-from-fork`.
   - **CPU Verification on Gen 10B:** Verified `set(keys_before) ^ set(unwrap_vos_model(m).state_dict().keys()) == set()` and `_orig_mod` keys `== []` after `patch_channels_last_1x1` + `apply_regional_compile`.

4. **`B300-P1-42` (Triton launch cache `i32/i64` scalar ABI collision) → Category (C)**
   - **Live Code:** `_int_spec_tag` in `src/second_opt/vos/nvfp4_mlp.py:296`, `nvfp4_qkv.py:244`, and `attention_3d.py:3134` encodes `==1` and `%16==0` without `i32` vs `i64` (`> 2^31 - 1 = 2,147,483,647`).
   - **CPU Verification on Gen 10B:** Both `NVFP4` (`nvfp4_mlp.py:3045`) and `S15` (`attention_3d.py:2893, 7341`) are gated on `mod.training == True` (never called during `eval()` / `MS-640` `B=32`). Across all Gen 10B training stages (`micro_batch_size=4`, `T in {8, 16}`, `H in {256, 384, 512}`, max `C = d_ff = 7680`), the maximum flat element count is at `B=4, T=16, 512^2`: `L = 8 + 16*32*32 = 16,392`, `R = 65,568`, **`N_max = 65,568 * 7,680 = 503,562,240` (`0.234 × INT32_MAX`)**, and `_next_sr_seed()` is masked with `& 0x7FFFFFFF` (`nvfp4_mlp.py:211, 1426`). Every runtime integer argument across 100% of Gen 10B training and eval kernels fits strictly inside signed `i32`.

5. **`B300-P1-46` (Gluon `BK`/`NUM_STAGES` override CTA deadlock) → Category (C)**
   - **Live Code:** `src/second_opt/vos/nvfp4_mlp_gluon_sm103.py:787-795` (`_select_bk_and_stages(K)`) enforces `K_ITERS % NUM_STAGES == 0` (`(256, 2)` for `K % 512 == 0`, `(128, 2)` for `K % 256 == 0`, `(128, 1)` for `K % 128 == 0`). Deadlock/truncation only occurs when a test caller manually passes incompatible `bk_override` / `num_stages_override` on `K=384`. Gen 10B never sets overrides (`None` at lines `1147, 1241`) and uses `K in {2048, 7680}` (both divisible by `512`).

---

## 3. Complete 53-Item Triage Table (`B300-P0-1` & `B300-P1-01` .. `B300-P1-52`)

| ID | Cat. | Live Local Location & Verification Evidence on Gen 10B (`gen10b_full.json`) |
|---|:---:|---|
| **`B300-P0-1`** | **(C)** | `train.py:479-489`: LLM `debug_iso` only. Verified across all 6 Gen 10B presets (`world_size=8`): `mlp=[2]*8, attn=[4]*8, aux_conv>=1` on all 8 ranks (`MISMATCHES=[]`). |
| **`B300-P1-01`** | **(C)** | `train_vos.py:10471`: `no_sync()` only entered when `grad_accum > 1` or `profile_allreduce_every > 0`. Gen 10B has `grad_accum=1` and `profile_allreduce_every=0` on all 8 runs (`suppress_sync=False`). |
| **`B300-P1-02`** | **(B)** | `distributed.py:598-602`: Active `SplitPhaseShardingPlan` already unpacks per-param into `_flat_storage_view(p.data)`; verified `non_flat=[]` across all 6 Gen 10B presets after `patch_channels_last_1x1`. |
| **`B300-P1-03`** | **(C)** | `train_vos.py`, `distributed.py`: `--dtype fp32` only. Gen 10B runs `--dtype bf16`, and Lane 6 (`#1048`, `fp8_linear.py`) added in-register BF16 weight rounding so FP32 owner and BF16 peer MXFP8 quantizations are bit-identical. |
| **`B300-P1-04`** | **(B)** | `train_vos.py:10532-10535`, `ema_clip.py:1688-1738`: Fixed in Lane 1 (`#1043` / `ASTRA-P1-2`) via dedicated per-slot `_grad_norm_ring[ev_slot].copy_(...)`; `FusedGPUZClip` (`guard_nonfinite=True`) preserves `_mu`/`_var` and zeroes grads on non-finite norms (unfused `GPUZClip` unused). |
| **`B300-P1-05`** | **(C)** | `train.py:2194`: Standalone LLM trainer (`src/second_opt/train.py`) only; unused by VOS. |
| **`B300-P1-06`** | **(B)** | `train_vos.py:9587-9589, 9670-9760`, `regional_compile.py:440-520`: Fixed in Lanes 1–3 (`weights_only=True, strict=True` + full fork-resume state); Gen 10B uses `apply_regional_compile` (`compile: false, compile_conv_heads: true`), verified to produce `0` `_orig_mod.` keys. |
| **`B300-P1-07`** | **(C)** | `scripts/run_vos_study.py`: `--resume` summary reuse on mutated spec under same run name. Verified `results_vos/*gen10b* == []` (fresh study output directory). |
| **`B300-P1-08`** | **(C)** | `optimizers/okls.py`: Inactive shape bucket with all-`None` grads on step 0. Verified 100% of `OKLS` params on Gen 10B are active trunk 2D matrices receiving dense gradients every step. |
| **`B300-P1-09`** | **(B)** | `optimizers/it_cancels.py:1162-1166`: Active `OKLS` WY kernel (`_wy_prep_kernel`) already caps `\|\|u_t\|\|_2 <= 2048.0` (`1 + \|\|u\|\|^2 <= 4.19e6 < 2^24`), preventing FP32 mantissa cancellation (normal whitened steps have `E[\|\|u\|\|^2] ~ 10`; only unscaled CPU test ref `ref_pinv_rank1_update` lacks the cap). |
| **`B300-P1-10`** | **(C)** | `optimizers/muon.py`, `okls.py`: Requires unclipped `1e20 * I` finite FP32 grads or `eps=0`. Gen 10B clips global grad norm via `FusedGPUZClip` (`max_norm <= 5..10`) prior to `optimizer.step()` and uses `eps=1e-8`. |
| **`B300-P1-11`** | **(C)** | `optimizers/okls.py`, `shampoo.py`: Verified `OKLS` owns `0` 4D/strided params (`okls_non2d_contig=[]`), `Shampoo` is unused, and `NorMuon` (`aux_conv_opt`) was CPU-verified (`7.45e-9` max diff) on `channels_last` 4D `Conv2d`. |
| **`B300-P1-12`** | **(C)** | `optimizers/common.py`: Verified `0` `.module` child attributes and `0` non-depthwise grouped `Conv2d`s across all 6 Gen 10B presets; VOS uses `partition_vos_model`. |
| **`B300-P1-13`** | **(B)** | `optimizers/okls.py:1215-1285`: Fixed in Lane 2 (`#1039` / `CARBON-P1-2` / `ASTRA-P1-4`) — persists/restores `okls_meta` (`plan_step`, `_last_refresh_step`, `_stag_cursor`, `_refresh_count`) and live bucket buffers (`Shampoo`/`KFAC` unused). |
| **`B300-P1-14`** | **(C)** | `optimizers/*.py`: Requires `param.dtype == torch.bfloat16`. Verified `non_fp32_params == []` across Gen 10B (100% FP32 master weights under BF16 `autocast`). |
| **`B300-P1-15`** | **(B)** | `train.py:190-245`, `optimizers/common.py:2719-2735, 2944`: Fixed in Lane 2 (`#1039` / `CARBON-P0-1`) via dynamic `@property def param_groups` and `_load_state_dict_preserving_groups`. |
| **`B300-P1-16`** | **(C)** | `distributed.py`, `muon.py`: Cross-world-size (`8 -> 7`) checkpoint resharding. Gen 10B Gate and `--resume-from-fork` run at fixed `world_size=8` (with explicit `world_size` check on fork load). |
| **`B300-P1-17`** | **(B)** | `train_vos.py:3329-3560`, `run_vos_study.py:1410-1495`: Lane 1 (`#1043` / `ASTRA-P1-5`) made `_eval_roi_zoom_v3_batch` strictly prefix-causal (`<= t_split`), and Lane 5 (`#1038`) wired `extract_run_metrics` to causal `Eval-v3` (`hmm_filter_occ_posterior_v3`) / `MS-640` keys (note: clip trunk is intentionally bidirectional `2d_plus_1d_bidir`). |
| **`B300-P1-18`** | **(C)** | `models.py`: Requires `causal_temporal=True`; verified `causal_temporal=False` (`spatial_temporal_mode='2d_plus_1d_bidir'`) on all 6 Gen 10B presets. |
| **`B300-P1-19`** | **(C)** | `attention_3d.py`: Requires `is_causal=True` with `AsymKV`; verified `causal_temporal=False` (`is_causal=False`) on all 6 Gen 10B presets. |
| **`B300-P1-20`** | **(C)** | `gdn2.py`, `gdn2_gluon_sm103.py`: Requires `bidirectional=False`; Gen 10B presets run bidirectional GDN2 (`spatial_temporal_mode='2d_plus_1d_bidir'`). |
| **`B300-P1-21`** | **(C)** | `models.py` (`SelfBootstrappedMultiFrameBank` `t_best_idx`): Intentional clip-level reference selection in bidirectional 8/16-frame clip sVOS (`causal_temporal=False`), consistent across all Gen 1–10B clip benchmarks. |
| **`B300-P1-22`** | **(C)** | `models.py` (`S8WindowFusionV2`, `DecoderIterCorr2Pass`): Intentional clip-level window/prototype pooling in bidirectional clip sVOS (`causal_temporal=False` on `g10b_2, g10b_3, g10b_4`). |
| **`B300-P1-23`** | **(B)** | `train_vos.py:2973-3007`: Fixed in Lane 1 (`#1043` / `ASTRA-P1-6`) — `_compute_causal_adj_frame_corr` subtracts per-frame mean in FP64 and handles constant-frame zero-variance branches cleanly. |
| **`B300-P1-24`** | **(C)** | `train_vos.py`: Verified across 100% of `val_videos.json` (`598` clips) and `custom_val_videos.json` (`1,285` clips) via `VOSMemmapDataset`: **`0 / 598` and `0 / 1,285` clips (`0.0000` pixels)** contain `ignore_pixel_mask`. |
| **`B300-P1-25`** | **(C)** | `train_vos.py:5781`: Diagnostic `val_loss` only; all `J&F` / `Eval-v3` / `MS-640` `VOSMetricAccumulator`s explicitly mask `is_pad=batch.is_pad` (verified clean in upstream `A.8`). |
| **`B300-P1-26`** | **(B)** | `regional_compile.py:84-94, 360-401`, `train_vos.py:4208`: `evaluate_vos_validation` wraps all forwards in `eval_eager_guard(eval_model)`, snapshotting & restoring `_coord_cache`, `_grid_cache`, and `_scan_mask_cache` on exit. CPU-verified (`eval_first_with_guard=OK`, `train_eval_train=OK`) across all 6 Gen 10B architectures. |
| **`B300-P1-27`** | **(B)** | `attention_3d.py:7246-7315, 7755-7764`, `models.py:8118-8135`: Already fixed in local tree via `build_v0_asym_topk(..., mode='parent_gather')`. CPU-verified forward+backward at `384x384` (`Hp=24 >= asym_kv_min_hw=24`) on `g10b_6` (`asym_kv_topk_k=64`). |
| **`B300-P1-28`** | **(C)** | `gdn2.py`: Multi-chunk streaming continuation (`init_state != None`); Gen 10B runs single-clip forwards (`init_state=None`). |
| **`B300-P1-29`** | **(C)** | `gdn2.py`: `M3` streaming chunk boundaries; verified `use_m3=False` on all 6 Gen 10B presets and no chunk continuation. |
| **`B300-P1-30`** | **(C)** | `gdn2.py`, `gdn2_gluon_sm103.py`: Adversarial `[1+2^-9, 1]` vs `[1024, -1024]` BF16 state-snapshot cancellation; intentional SM103 BF16 snapshot memory/register design (`0` spills). |
| **`B300-P1-31`** | **(C)** | `gdn2.py`: Requires `compile=True`, `R=0`, and `has_init=True`; Gen 10B has `compile=False` on blocks, `R=8` (`4` anchors + `4` registers), and `has_init=False`. |
| **`B300-P1-32`** | **(C)** | `gdn2.py`: Requires `T=1` training under DDP; Gen 10B trains exclusively at `T in {8, 16}`. |
| **`B300-P1-33`** | **(C)** | `gdn2_gluon_sm103.py:1038`: External call passing FP32 `V` under BF16 autocast; in `VOSHybridBlock`, `Q/K/V` are projected under BF16 autocast (`FP8Linear`/`NVFP4`) and are always `torch.bfloat16`. |
| **`B300-P1-34`** | **(C)** | `hyena_nd.py`: Direct call to causal 3D short-conv with strided `transpose(1,2)` input; Gen 10B uses `separable` `2d_plus_1d_bidir` (`causal=False`) on contiguous tensors. |
| **`B300-P1-35`** | **(C)** | `hyena_nd.py`: Joint-FFT `register_fake` under `torch.compile`; Gen 10B uses factorized `2d_plus_1d_bidir` and `compile=False` on `HyenaND3D` blocks. |
| **`B300-P1-36`** | **(C)** | `corr_kernels.py`: Local 4D corr `grid.y = Hp * Wp > 65,535` requires `>= 256x256` feature maps; Gen 10B corr runs at `s16`/`s8` (`<= 40x40 = 1,600` or `80x80 = 6,400 << 65,535`). |
| **`B300-P1-37`** | **(C)** | `metrics.py`, `regional_compile.py`, `loss_kernels_q4.py`: Scanned all `368` shards (`92,132` clips = `737,056` frames) of `train_manifest_v9_noleak.json`: only **`6 / 737,056` (`0.00081%` = `8.1 ppm`)** frames are 100%-ignored (`0` in GPU augs). |
| **`B300-P1-38`** | **(C)** | `loss_kernels*.py`: Requires model emitting `NaN` exclusively on ignored pixels while valid pixels remain finite; non-triggering on finite forwards (and `FusedGPUZClip` zeroes non-finite steps). |
| **`B300-P1-39`** | **(C)** | `loss_kernels.py`: Legacy `FusedVOSLoss` with `float16` logits; Gen 10B uses `CompilableVOSLoss` / `multi_obj_q4` with `bfloat16`/`float32` logits. |
| **`B300-P1-40`** | **(C)** | `loss_kernels.py` (`patch_vos_loss_v2`): Only used with `--fused-vos-loss`; Gen 10B uses `--vos-loss-backend compilable` (`CompilableVOSLoss`, verified on CPU to retain `unc_weight=0.15, pass1_aux_weight=0.25, distractor_loss_weight=0.15` and all forward args) + `multi_obj_q4` on `g10b_8`. |
| **`B300-P1-41`** | **(B)** | `attention_3d.py:3736-3740, 4884-4900, 4982`: Already fixed in local tree (`#994` Gap A) on the active `S15` path (`use_s15_fp8_sdpa=True` across all 4 `A` blocks on all 6 Gen 10B presets, including `g10b_6` via `build_v0_asym_topk`): cuDNN `uid 40` populates `ds_ring` with exact `amax(dS)` and `S15` enforces `est_ds >= 2.0 * max_last_4(amax(dS))`. |
| **`B300-P1-42`** | **(C)** | `nvfp4_mlp.py:296`, `attention_3d.py:3134`: Verified `N_max = 503,562,240 < 2^31 - 1` across 100% of Gen 10B training shapes (`B=4, T<=16, H<=512, C<=7680`), `_next_sr_seed() & 0x7FFFFFFF`, and NVFP4/S15 disabled in `eval()`. |
| **`B300-P1-43`** | **(C)** | `attention_3d.py`, `nvfp4_mlp.py`: Requires activation checkpointing (`grad_checkpoint=True`); verified `grad_checkpoint=False` on all 6 Gen 10B presets. |
| **`B300-P1-44`** | **(C)** | `attention_3d.py`: Requires `NaN`/`Inf` forward activations or exact all-zero post-RMSNorm `Q` tensor (`q_norm_w * RMSNorm(q)` has unit RMS). |
| **`B300-P1-45`** | **(B)** | `nvfp4_mlp_gluon_sm103.py:539-563, 611`: Local tree (`#990` Gap #1 + Lane 3 `#1042`) added `USE_SR_COL` stochastic rounding on `a_col_t`, `_e4m3_ceil_scale`, and zero-spill (`0 B` spills) warp-specialized SM103 epilogue. |
| **`B300-P1-46`** | **(C)** | `nvfp4_mlp_gluon_sm103.py:787-795`: `_select_bk_and_stages(K)` enforces `K_ITERS % NUM_STAGES == 0`; manual `bk_override`/`num_stages_override` are never passed on Gen 10B (`K in {2048, 7680}`). |
| **`B300-P1-47`** | **(C)** | `attention_3d.py`: Direct external call with mismatched `K.shape[-1] != Q.shape[-1]`; `FlashAttention3D` enforces `head_dim == 128` on `Q, K, V`. |
| **`B300-P1-48`** | **(B)** | `synthetic_t16.py:800-811`, `data.py:2860-2920`: Fixed in Lane 7 (`#1044` / `ASTRA-P1-12`) — warps `M_A`, `ignore`, and `distractor` identically with RGB (`padding_mode="zeros"`) on pan-out/zoom/crossing and guards cutaway donors. |
| **`B300-P1-49`** | **(C)** | `data.py` (`DistributedVOSLoader`): Toy `N=7` / `N=31` wrap artifact; Gen 10B manifests have `70,804`, `91,314`, and `21,564` clips (`2,695`–`11,414` clips/rank; `600s` run is `< 1` epoch on `v8`/`v9`). |
| **`B300-P1-50`** | **(C)** | `data.py`, `train_vos.py`: Rectangular `H != W` input to CPU `_pre_resize_vos_tensors`; verified `non_512_shards == 0` across all `787` shards of `v8_noleak`, `v9_noleak`, and `v10_t16_noleak` (100% square `512x512`) + `--gpu-aug-backend triton`. |
| **`B300-P1-51`** | **(B)** | `results_vos/audit_data_overlap.py`, `data/manifests/*_noleak.json`: Fixed in Lanes 5 & 7 + `#1049/#1051` (`canonical_recording_key` + SigLIP 2-giant + transitive closure; `0` leaks across all 3 v2 `*_noleak` manifests). |
| **`B300-P1-52`** | **(C)** | `scripts/build_v6b_lvos_manifest.py`, `build_v7_t16_real_manifest.py`: Offline legacy manifest-builder scripts; never invoked during Gen 10B training or evaluation. |
