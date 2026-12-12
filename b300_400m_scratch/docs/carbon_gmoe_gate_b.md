# Independent Blind Gate-B Code & Spec Audit: Gen 12 `GMoE-G4` (`G12-A` / `G12-B`) + `451868c` Surgical MXFP8 Port

- **Auditor:** `@carbon-bug-check` (`gemini-4-carbon-high`, strictly CPU-only `CUDA_VISIBLE_DEVICES=""`, read-only on `src/`, `scripts/`, `tests/`, `results_vos/`, 100% blind to `docs/astra_gmoe_gate_b.md`)
- **Gate-B Verdict:** **GO** (**`0 P0 · 0 P1 · 3 P2`** — zero blocking correctness, numerical, distributed, or spec defects across Gen 12 `GMoE-G4` Lanes A/B/C and the `451868c` MXFP8 surgical speedup port)

---

## 1. Executive Summary & Verification Matrix

All landed Gen 12 `GMoE-G4` (`1.531B / 398.8M` `G12-A` and `2.741B / 400.9M` `G12-B`) modules, Whole-Tensor FP32 Expert ZeRO-1 sharding, training-loop/EMA/SWA/Soup/Fork wiring, all 16 Gate/Full study arms, and the `451868c` surgical MXFP8 port were audited line-by-line against `b6a1e0c` (`catid/video_model`), [gmoe_b300_integration_plan.md](file:///home/catid/second/docs/gmoe_b300_integration_plan.md) (Rev 2), and [gen12_gmoe_experiment_matrix.md](file:///home/catid/second/docs/gen12_gmoe_experiment_matrix.md), and verified via independent CPU execution (`CUDA_VISIBLE_DEVICES=""`).

| Audit Scope | Primary Files Inspected | Verification Result | Severity Count |
|---|---|---|---:|
| **Lane A — `gmoe/*` & Gluon `tcgen05`** | `src/second_opt/vos/gmoe/{layers,routing,expert_ops,fused_router_sort,triton_grouped,triton_fullf,topk_select,reference,gluon_tcgen05_moe}.py` | **PASS** — `reference`, `topk_select`, `triton_fullf`, `triton_grouped` (`dau_full` `f <= 128` at `L258`) byte-identical to `b6a1e0c`; `expert_ops.py:270-271` uses `e + 1` sentinel-safe counting sort; Gluon `fc1`/`wgrad` gated at `<= 256` (`d_g=512` uses `0`-spill `triton_grouped`, opt-in Gluon `dau` + `combine` on `g12*_7`). | `0 P0 · 0 P1 · 0 P2` |
| **Lane B — Partitioner, 1-CG `CautiousAdamW` & Whole-Tensor FP32 Expert ZeRO-1** | `src/second_opt/vos/models.py`, `src/second_opt/optimizers/{__init__,common}.py`, `src/second_opt/distributed.py`, `src/second_opt/train.py`, `src/second_opt/vos/ema_clip.py` | **PASS** — Exact meta counts (`1,531,222,064` / `2,741,278,768` trainable + `16,384` frozen); `32` dense 2D MoE mats -> `NorMuon` `mlp_opt`; `aux_router` (`lr=2e-3, eps=1e-16, wd=0, cautious=False`) in `plain_items` preserving 1-CG; `100.00%` uniform 8-rank FP32 expert ZeRO-1; remote-only BF16 unpack (`r != self.rank`); stream-safe `HybridOptimizer.step_async` + exact FP32 `swap_in()` / fork / ckpt sync; `_DIST_TRITON_CK_CACHE` retains `ck`. | `0 P0 · 0 P1 · 0 P2` |
| **Lane C — `train_vos.py`, EMA/SWA/Soup/Fork, `[GMOE-P1-6]` & 16 Specs** | `src/second_opt/vos/train_vos.py`, `scripts/run_vos_study.py`, `results_vos/specs/gen12_gmoe_{gate,full}.json`, `tests/test_gen12_gmoe_train_wiring.py` | **PASS** — `gmoe_aux_z_loss_scope()` exits pre-backward (`0` checkpoint double-count, `1/L` mean matches `#1178` §1.2); zero-sync `update_route_biases` + `progress >= 0.90` freeze; `[GMOE-P1-6]` `no_sync()` wraps fwd+bwd; `aux_router` immune to DynMBS `cur_stage_lr_mult`; `_GMoEBufferShadow` covers EMA/SWA/Soup/Fork/Ckpt; `16/16` arms parse with `0` duplicate flags. | `0 P0 · 0 P1 · 2 P2` |
| **`451868c` — Surgical MXFP8 Port** | `src/second_opt/vos/{fp8_linear,attention_3d,nvfp4_qkv,nvfp4_mlp}.py` | **PASS** — `ROUND_FP32=True` preserved (`fp8_linear.py:170`, bit-exact `bf16` vs `fp32` ref verified); `use_packed_kv_fwd=False` default intact; `nvfp4_mlp.py:2267` `s2_nw = 8 if not use_rht else 4` spill fix clean; zero touch on `_GPU_SR_SEED_BUFS`, `_e4m3_ceil`, `_RING_CKPT_REPLAY`, `IS_WEIGHT`, or S15 NaN-amax guard. | `0 P0 · 0 P1 · 1 P2` |

---

## 2. Detailed Mandate Verification

1. **`VideoGroupedMoE` Numerics, Init & `grad_checkpoint` Safety:**
   - [models.py:12712](file:///home/catid/second/src/second_opt/vos/models.py#L12712) guards `_init_vos_block_weights` with `isinstance(mlp, VOSMLP)`, preserving `VideoGroupedMoE` step-0 calibration (`proj`/`merge` $\mathcal{N}(0, 1/\sqrt{2048})$, `shared.fc2` $0.005$, `experts.w2` $0.005 \cdot m_{w2}$), and both `convert_vos_trunk_to_fp8` and `enable_nvfp4_mlp` skip `VideoGroupedMoE` (`cuBLASLt` BF16).
   - `VideoGroupedMoE._apply()` ([layers.py:567-571](file:///home/catid/second/src/second_opt/vos/gmoe/layers.py#L567-L571)) re-applies `_tag_gmoe_params()` across `.to_empty()` materialization.
   - CPU `FP64` `torch.autograd.gradcheck` (`functional_call` over `x`, `proj`, `router_w`, `experts.{w1,w2}`, `merge`, `shared.{fc1,fc2}` inside `gmoe_aux_z_loss_scope()`) **PASSED**, and `torch.utils.checkpoint.checkpoint(..., use_reentrant=False)` matched eager forward `z_loss` and all parameter gradients to `< 1e-12`.
2. **Partitioning, `CautiousAdamW` 1-CG, & `aux_router` DynMBS Immunity:**
   - [models.py:24233-24275](file:///home/catid/second/src/second_opt/vos/models.py#L24233-L24275) places frozen `inner_norm.weight` (`8 × 2048 = 16,384` params) into `frozen_ids` (`(seen_ids | frozen_ids) == all_ids` disjoint), routes all `32` dense 2D MoE matrices into `matrix_params` (`mlp_opt`), and isolates `aux_router` and `aux_experts`.
   - [common.py:1842-1845](file:///home/catid/second/src/second_opt/optimizers/common.py#L1842-L1845) sets `use_caut_p = False, use_cwd_p = False` on `3D` `router_w`, keeping `aux_router` inside `plain_items` of the unified 1-CUDAGraph `_FastCAdamWPlan`.
   - [train_vos.py:10715-10719](file:///home/catid/second/src/second_opt/vos/train_vos.py#L10715-L10719) overrides `grp["lr"] = float(grp["base_lr"]) * float(scale)` on `aux_router` immediately after `set_lr_scale(optimizer, scale * cur_stage_lr_mult)`. Verified in-place dict preservation after `_load_optimizer_fork_state` ([train_vos.py:1827-1837](file:///home/catid/second/src/second_opt/vos/train_vos.py#L1827-L1837)).
3. **Whole-Tensor FP32 Expert ZeRO-1 & Multi-Stream Ordering:**
   - `build_gmoe_expert_sharding_plan` ([distributed.py:1295-1327](file:///home/catid/second/src/second_opt/distributed.py#L1295-L1327)) assigns rank `r` ownership of layer `r`'s `(w1, w2)` (`100.00%` uniform `151,257,088` params/rank on `G12-A`, `302,514,176` params/rank on `G12-B`).
   - `_build_typed_phase_plan` ([distributed.py:553-595](file:///home/catid/second/src/second_opt/distributed.py#L553-L595)) constructs `remote_params` strictly for `r != self.rank`; owner FP32 weights are never overwritten by BF16 `all_gather`.
   - In `HybridOptimizer.step_async` ([train.py:564-757](file:///home/catid/second/src/second_opt/train.py#L564-L757)), `adam_opt.step()` (updating the 2 owned FP32 expert tensors on `aux_side_stream`) joins `main_stream` before `_ev_aux_done`, which gates `ShardedPowerModelEMA.update()` on `opt_stream`, while `post_aux_handle.wait()` (`"aux_conv"` + `"gmoe_experts"` BF16 AG unpack) completes before `_ev_trunk_ready`.
   - Verified 4-rank `MockCollectiveAllGather` CPU parity across `SplitPhaseShardingPlan`, `ShardedPowerModelEMA.swap_in("swa_50")`, `_swap_in_ema_linear_combination`, and fork save/load.
4. **Zero-Sync Bias Controller, `[GMOE-P1-6]` `no_sync()`, & All 16 Spec Arms:**
   - `update_lossfree_bias_prop` ([routing.py:132-151](file:///home/catid/second/src/second_opt/vos/gmoe/routing.py#L132-L151)) and GPU `ok_mask` zero-fill ([train_vos.py:11412-11415](file:///home/catid/second/src/second_opt/vos/train_vos.py#L11412-L11415)) perform zero host syncs; `gmoe_freeze_bias` ([train_vos.py:11535](file:///home/catid/second/src/second_opt/vos/train_vos.py#L11535)) hard-freezes `route_bias` at `progress >= 0.90` or BF16 cooldown.
   - `[GMOE-P1-6]` ([train_vos.py:11178-11385](file:///home/catid/second/src/second_opt/vos/train_vos.py#L11178-L11385)) wraps both `model(...)` forward and `scaled_loss.backward()` inside `model.no_sync()`.
   - All 16 arms in [gen12_gmoe_gate.json](file:///home/catid/second/results_vos/specs/gen12_gmoe_gate.json) (`120s`, `g12g_0..7`) and [gen12_gmoe_full.json](file:///home/catid/second/results_vos/specs/gen12_gmoe_full.json) (`600s`, `g12f_0..7`) build valid `torchrun` commands with `0` duplicate flags, `train_manifest_v9_noleak.json`, `--no-nccl-nvls-enable`, exact Horizon-Law `gmoe_expert_wd` (`0.0414 / 0.036` Gate; `0.0255 / 0.0291 / 0.0218` Full), `router_lr=2e-3`, `z_loss=1e-3`, and `--save-fork-frac 0.55` on `g12f_2..g12f_6`.

---

## 3. Non-Blocking `P2` Findings (Post-Freeze Hygiene)

### `[GMOE-GB-P2-1]` CPU-Only Spy Double-Count in `test_train_vos_gmoe_e2e_zloss_bias_freeze_telemetry_and_fork`
- **Location:** [tests/test_gen12_gmoe_train_wiring.py:505-516, 616](file:///home/catid/second/tests/test_gen12_gmoe_train_wiring.py#L505-L516)
- **Trigger:** Running `pytest tests/test_gen12_gmoe_train_wiring.py` under `CUDA_VISIBLE_DEVICES=""` (`use_cuda == False`).
- **Mechanism:** `_spy_set_lr_scale` wraps **both** `opt.step` and `opt.step_async`. On GPU, `train_vos.py:11507` calls `optimizer.step_async()` (`10` records). On CPU, `train_vos.py:11516` calls `optimizer.step()`, and `HybridOptimizer.step()` delegates to `self.step_async()()`, firing `_record_lrs()` twice per step (`len(stage1_router_vs_main) == 20 != 10`, though all 20 pairs confirm exact Stage-1 router LR immunity `(0.002, 0.00115)`).
- **Minimal Fix (post-freeze):** Wrap only `opt.step_async` when `callable(orig_step_async)` (else `opt.step`).

### `[GMOE-GB-P2-2]` `_FP8_TRITON_CK_CACHE` & `_S15_TRITON_CK_CACHE` Omit `ck` Keepalive & Stream-Capture Check
- **Location:** [src/second_opt/vos/fp8_linear.py:95-120](file:///home/catid/second/src/second_opt/vos/fp8_linear.py#L95-L120), [src/second_opt/vos/attention_3d.py:3208-3235](file:///home/catid/second/src/second_opt/vos/attention_3d.py#L3208-L3235)
- **Mechanism:** Unlike `_fast_launch_dist_triton` ([distributed.py:117-143](file:///home/catid/second/src/second_opt/distributed.py#L117-L143)), which guards `not torch.cuda.is_current_stream_capturing()` and stores `(ck.run, ck.function, ck.packed_metadata, ck)` to keep the `CompiledKernel` handle alive, the newly ported fast-launch caches in `fp8_linear.py` and `attention_3d.py` store the 3-tuple without `ck` or the stream-capture guard. Safe in live runs because `jit_fn.cache` retains `ck` strongly and trunk forward/backward is not CUDAGraph-captured, but matching the 4-tuple + capture guard prevents latent `CUDA_ERROR_INVALID_HANDLE` if Triton's JIT cache is ever cleared.

### `[GMOE-GB-P2-3]` Flush-Step `compute_gmoe_telemetry` Runs Before `step_evs[1].record()`
- **Location:** [src/second_opt/vos/train_vos.py:11582-11601](file:///home/catid/second/src/second_opt/vos/train_vos.py#L11582-L11601)
- **Mechanism:** On `is_gmoe_tel_step` (`step == 1 or step % 50 == 0 or step == total_steps`, which forces `should_flush=True`), `compute_gmoe_telemetry` executes `.item()` D2H syncs before `step_evs[1].record()` (`L11598`) and `cpu_step_ms` (`L11601`). GPU `step_evs` elapsed time and wall-clock `seg_elapsed` are unaffected (as `torch.cuda.synchronize()` runs immediately at `L11645`), though `cpu_step_ms` absorbs the flush sync on CPU-fallback runs. Recording `step_evs[1]` before `compute_gmoe_telemetry` keeps `cpu_step_ms` strictly host-enqueue-only.
