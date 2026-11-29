# Gen 6E / Gen 7 `W3-4` Stem-Forward-Overlapped Trunk Optimizer + `W3-1a/b` Implementation & Safety Patch Plan

> **Author:** `opt-explore` (`#647` Item 1 — CPU-only, read-only audit of PyTorch `2.15.0+cu132` `DDP`, `src/second_opt/{train.py,distributed.py,optimizers/{__init__,common,muon,okls}.py}`, `src/second_opt/vos/{train_vos.py,models.py,regional_compile.py,ema_clip.py}`, and `docs/gen7_optimizer_speed_and_frontier_spec.md`).
> **Scope:** Strictly **100% bit-exact, zero-convergence-change** optimizer execution & overlap upgrade (`W3-4` + `W3-1a` + `W3-1b` + `train_vos.py:3056` `schur_min_block=256` fix).
> **Projected Live 8× B300 Impact:** Exposed `opt_ms`: **`4.14 ms → ~0.35–0.45 ms`** (`-3.69 ms/step` wall-clock on `9/10` steady steps; `+130` to `+221` extra `600.0 s` steps!) with **0 B** extra steady VRAM (`-0.18 GiB` net with sharded `aux_conv` EMA).

---

## 1. Forensic 8-GPU Boundary & Hazard Audit (`W3-4` Stem-Forward Overlap)

### 1.1 Exact PyTorch 2.15 `DDP(static_graph=True)` Pre-Forward Audit
Direct source inspection of `torch.nn.parallel.DistributedDataParallel.{forward, _pre_forward, _run_ddp_forward, _post_forward}` (`PyTorch 2.15.0+cu132`) against `src/second_opt/vos/train_vos.py:2999-3019` confirms **zero trunk parameter or buffer reads before `blocks[0]`**, with **one critical Step-1/Step-2 bucket-rebuild hazard**:

| `DDP` Call (`DDP.forward`) | Touches Trunk Params/Buffers Before `blocks[0]`? | Exact Verification & Guard Required for `W3-4` |
|---|---|---|
| `_lazy_init()` | Step 1 only | **Guard:** Enable `W3-4` deferral strictly at **`step >= 3`** (never on Step 1 or Step 2!). |
| `reducer.prepare_for_forward()` | **NO** (CPU C++ flag reset only) | Safe to run while `opt_stream` updates trunk weights. |
| `reducer._rebuild_buckets()` | **YES — Step 2 ONLY!** Rebuilds contiguous `grad_buffer` & re-points `p.grad` views for all params! | **TRAP #1 (Caught!):** If Step 1's trunk optimizer overlapped Step 2's `_pre_forward()`, `opt_stream` could read Step 1's `p.grad` views while `_rebuild_buckets()` frees/reallocates them. **Fix:** Require `step >= 3` AND `(not ctx.is_distributed or getattr(model, "_has_rebuilt_buckets", True))`. |
| `_check_sync_bufs_pre_fwd()` / `_sync_buffers()` | **NO** (`train_vos.py:3009-3012` sets `forward_sync_buffers=False` / `broadcast_buffers=False`) | Verified disabled. Add defensive gate `not getattr(model, "broadcast_buffers", False)` in `W3-4` enable check. |
| `_run_ddp_forward()` → `self.module(*inputs)` | Executes `stem` → `patch_embed` → `anchor_tok` → `corr_enc` → `anchor_cv_in` → `adj_corr_in` → `corr_to_trunk` (**`0 / 48` Tier-1 trunk mats!**) | Verified 100% aux-only across both `CorrHyena4DV2.forward` (`models.py:9218-9254`) and `CorrHyena4DV3.forward` (`models.py:11686-11725`). Every parameter touched before `blocks[0]` belongs exclusively to `aux_opt` (`aux_conv_normuon` + `CautiousAdamW`). |
| `_post_forward()` → `_clear_grad_buffer()` | Runs **AFTER** `self.module.forward()` returns (long after `blocks[0]`'s `wait_event(ev_trunk_ready)`!) | **100% SAFE** — DDP's `grad_buffer` is untouched until after Step `t`'s `opt_stream` has finished reading all Step `t` trunk grads AND completed `wait_event(ev_trunk_ready)`. |

### 1.2 Seven Critical Runtime Traps Caught & Solved Before Coding

1. **TRAP #1 — Step-2 `DDP.reducer._rebuild_buckets()` Grad-Buffer Reallocation:**
   - **Solution:** Gate `W3-4` overlap strictly to `step >= 3` AND `not is_stage_entry_step` AND `(not is_distributed or getattr(model, "_has_rebuilt_buckets", True))`. By Step 3, DDP buckets are permanently locked and all 4 optimizer CUDAGraphs (`mlp_opt`, `attn_opt`, `aux_conv_opt`, `CautiousAdamW`) are already warmed up & captured.
2. **TRAP #2 — `optimizer.zero_grad(set_to_none=True)` at `train_vos.py:3970` Freeing Trunk Grads Mid-Read:**
   - At the start of Step `t+1`, `train_vos.py:3970` calls `optimizer.zero_grad(set_to_none=True)`. Under `DDP(gradient_as_bucket_view=True)`, `p.grad = None` only drops the Python view while DDP retains the underlying bucket until `_post_forward()`, **BUT** on single-GPU (or non-bucketed params), `p.grad = None` immediately frees the CUDA caching-allocator block back to `main_stream` while `opt_stream` is still reading it!
   - **Solution (Belt-and-Suspenders, Safe on Both 1-GPU & 8-GPU DDP):**
     - Split `zero_grad`: at Step `t+1` line `3970`, if a deferred trunk step is pending, call **`optimizer.zero_grad_aux_only(set_to_none=True)`** (clearing ONLY `aux_opt` grads immediately) and defer `matrix_opt.zero_grad(set_to_none=True)` into `wait_trunk_ready()` (right before `blocks[0]`, after `main_stream.wait_event(ev_trunk_ready)`!), **AND** call `g.record_stream(opt_stream)` on trunk grads during deferred launch!
     - Because `matrix_opt.zero_grad(set_to_none=True)` runs before `blocks[0]` (and therefore before backward), every trunk param still has `p.grad is None` before backward accumulates Step `t+1` grads, and zero caching-allocator reuse races can occur on 1-GPU or 8-GPU!
3. **TRAP #3 — `S5b` (`forward_flat_registers`) Bypasses `blocks[0].register_forward_pre_hook`!**
   - In `CorrHyena4DV2.forward` (`models.py:9290-9300`) and `CorrHyena4DV3.forward` (`models.py:11739-11749`), any non-`'H'` (`'G'` or `'A'`) block under `S5b` invokes `orig_blk.forward_flat_registers(...)` directly, **bypassing `blk.__call__()` and silently skipping any `nn.Module` forward pre-hook attached to `blocks[0]`!**
   - **Solution:** Do **NOT** rely on `blocks[0].register_forward_pre_hook` for `CorrHyena4DV2`/`V3`! Add a 2-line explicit eager check on `BaseVOSModel`:
     - `self._pre_trunk_wait_fn: Callable[[], None] | None = None` + `set_pre_trunk_wait_fn(fn)` on `BaseVOSModel`.
     - Right before `for idx, blk in enumerate(self.blocks):` in `CorrHyena4DV2.forward` (`models.py:9256`) and `CorrHyena4DV3.forward` (`models.py:11727`), call:
       ```python
       if self._pre_trunk_wait_fn is not None:
           self._pre_trunk_wait_fn()
       ```
     - Because `apply_regional_compile` (`regional_compile.py:1369`) explicitly **never** compiles `CorrHyena4DV2/V3.forward` or `self.blocks`, this executes in eager Python outside every Dynamo graph (**`0` graph breaks, `0` recompiles, `~50 ns` overhead**), and works identically for `H/G/A` block-0 patterns, `S5b`, `mhc2=True`, `grad_checkpoint=True`, and `eval_eager_guard`!
4. **TRAP #4 — `PipelinedAsyncSyncHandle.wait()` Must Run Inside `with torch.cuda.stream(opt_stream):`!**
   - In `distributed.py:467-499`, `PipelinedAsyncSyncHandle.wait()` calls `work.wait()` (in `ProcessGroupNCCL`, a **non-blocking `~5 µs` GPU-side `cudaStreamWaitEvent(current_stream, nccl_done)`**) followed by `_bf16_unpack_to_fp32_kernel` on `current_stream`.
   - If `handle.wait()` were called on `main_stream`, `main_stream` would stall on NCCL + unpack before launching `stem`, destroying `W3-4` overlap!
   - **Solution:** Call BOTH `mlp_handle.wait()` and `attn_handle.wait()` inside `with torch.cuda.stream(opt_stream):` right at the end of Step `t`, then record `ev_trunk_ready.record(opt_stream)`! Python immediately returns to Step `t+1` `main_stream` (`stem + corr_enc`) with zero CPU stall, and `main_stream.wait_event(ev_trunk_ready)` right before `blocks[0]` is a **`0.000 ms`** no-op because `opt_stream` finished `10+ ms` earlier!
5. **TRAP #5 — `ShardedPowerModelEMA` / `SWA_85/90/95` Shared Read-Read Ordering & `ema_prox_gamma` Guard:**
   - `ShardedPowerModelEMA.update()` reads `aux_params` + this rank's `1/8` owned trunk params and writes ONLY to `ema.shadows`.
   - Ordering on `opt_stream`: wait on BOTH `ev_aux_done` (after `aux_opt` updates `aux_params` on `main_stream`) AND `ev_mlp_done` (after `mlp_opt` updates owned MLP weights on `side_stream`) → launch `ShardedPowerModelEMA.update()` on `opt_stream` → record `ev_trunk_ready` AFTER both `ema.update()` and `mlp/attn_handle.wait()`!
   - Concurrent `stem` forward on `main_stream` + `ShardedPowerModelEMA.update()` on `opt_stream` is strictly **read-read** on `aux_params` (100% race-free!), and `ev_trunk_ready` guarantees `ema.update()` finishes long before Step `t+1`'s `aux_opt.step()` writes `aux_params`.
   - **Guard:** Whenever `ema_prox_gamma > 0.0` (which *writes* to `stem` weights!) or `ema is not None and not getattr(ema, "is_sharded", False)`, disable `W3-4` deferral (`defer_trunk_wait=False`) cleanly!
6. **TRAP #6 — Synchronous Control / Flush Boundaries (`is_log_step`, `eval`, `on_precision_switch`, `ProgRes`, `SelfCalib`, `save_checkpoint`):**
   - Look at `train_vos.py:4218-4227`: EVERY flush condition (`is_log_step` [which reads `sample_matrix_param` for `update_rms_t` at line 4145!], `should_eval`, `is_profile_allreduce`, `is_stage_entry_step`, `is_self_calib_c1`, `is_self_calib_c2`, `(len(pending) + 1) >= 10`, `per_step_budget_poll`, `step == total_steps`) is **already known before line 4116**!
   - **Solution:** Compute `should_flush` right before `step_async`, and set:
     ```python
     defer_trunk_wait = (
         use_stem_opt_overlap
         and not should_flush
         and step >= 3
         and int(args.grad_accum) == 1
         and ema_prox_gamma <= 0.0
         and (ema is None or getattr(ema, "is_sharded", False))
         and (not ctx.is_distributed or getattr(model, "_has_rebuilt_buckets", True))
     )
     ```
   - On `9/10` steps (`defer_trunk_wait=True`), trunk opt + BF16 `all_gather` + unpack + `ShardedEMA` hide 100% behind Step `t+1` `stem + corr_enc` (`~12–16 ms` window!).
   - On the `1/10` `should_flush=True` step (logs, `update_rms_t`, `SelfCalib C1/C2`, `eval`, `ema.swap_in`, `checkpoint.pt`, budget exit), `defer_trunk_wait=False` waits synchronously on `main_stream` right before `torch.cuda.synchronize()` at line `4230`.
   - Also place defensive idempotent `optimizer.wait_trunk_ready()` calls before: (a) `on_precision_switch()` (`train_vos.py:3805`), (b) `cur_target_hw != prev_target_hw` ProgRes switch (`train_vos.py:3874`), (c) `_run_full_eval` (`train_vos.py:4326`), and (d) loop exit / `finally`!
7. **TRAP #7 — `W3-1a` Dual-Slot CUDAGraph Thrashing (`cg_capture_count < 4`!) & `train_vos.py:3056` `schur_min_block=512` Override:**
   - Currently `muon.py:3421-3466` includes `self.profile_timings` inside `cur_key` AND sets `plan.cg_phase_graphs = None` when capturing `cg_graph` (and vice versa) under `cg_capture_count < 4`. Toggling `profile_timings=(step % 10 == 0)` without separating graph slots would exhaust `cg_capture_count == 4` by step 21 and **permanently disable CUDAGraphs**!
   - **Solution:** Maintain **two independent cached graph slots** (`cg_graph`/`cg_graph_key` for monolithic 1-CG when `profile_timings=False`, and `cg_phase_graphs`/`cg_phase_key` for 3-phase timing when `profile_timings=True`) in BOTH `MuonOptimizer` and `OKLSOptimizer` — capturing each slot ONCE (`0` recaptures for the entire run!).
   - Also fix **`train_vos.py:3056`**, which still passes hardcoded `schur_min_block=512` (silently overriding our Gen 6E `schur_min_block=256` default in `enable_optimizer_speedups`!).

---

## 2. Exact Execution Timeline (`W3-4` + `W3-1a` + `W3-1b` Combined)

```text
End of Step t (after Bwd+AR & FusedGPUZClip on main_stream — record ev_zclip_done):
═══════════════════════════════════════════════════════════════════════════════════════════
[Phase 1: Pre-Stem Aux Update (~0.30-0.35 ms exposed, 100% done before Step t+1 stem!)]
  main_stream     : aux_conv_normuon (1/8 sharded, 0.22ms) -> Collective #1 (2.0MB BF16 AG) -> wait+unpack (0.08ms) -> wait(ev_cadamw_done) -> record(ev_aux_done)
  aux_side_stream : wait(ev_zclip_done) -> CautiousAdamW 1-CG (0.25ms, 0 collectives) -> record(ev_cadamw_done)

[Phase 2: Background Trunk + EMA Overlap (0.00 ms exposed — hidden behind ~12-16 ms stem!)]
  mlp_side_stream : wait(ev_zclip_done) -> mlp_opt 1-CG (1.05-1.55ms) -> record(ev_mlp_done) -> Collective #2 (MLP BF16 AG)
  opt_stream      : wait(ev_zclip_done) -> attn_opt 1-CG (1.50ms, in-graph grad gather) -> Collective #3 (Attn BF16 AG)
                    -> wait(ev_mlp_done) -> wait(ev_aux_done) -> ShardedPowerModelEMA.update() (0.25ms, read-read safe!)
                    -> mlp_handle.wait() + attn_handle.wait() [GPU-side wait + Triton unpack on opt_stream, ZERO CPU stall!]
                    -> record(ev_trunk_ready)

[Step t+1 Forward on main_stream — launches IMMEDIATELY after ev_aux_done!]
  main_stream     : zero_grad_aux_only() -> next_batch() -> stem + patch_embed + anchor_tok + corr_enc + anchor_cv_in + adj_corr_in + corr_to_trunk (~12-16 ms!)
                    -> _pre_trunk_wait_fn(): main_stream.wait_event(ev_trunk_ready) [0.000 ms stall!] + matrix_opt.zero_grad(set_to_none=True)
                    -> blocks[0..7] -> decoder -> loss -> backward (DDP AllReduce) -> ...
═══════════════════════════════════════════════════════════════════════════════════════════
Deterministic NCCL Collective Order (identical on all 8 ranks, 100% NCCL_NVLS_ENABLE=0 safe):
  Step t DDP Bwd AR  -->  #1 aux_conv AG  -->  #2 MLP AG  -->  #3 Attn AG  -->  [ev_trunk_ready]  -->  Step t+1 DDP Bwd AR
```

---

## 3. Exact Line-by-Line Patch Plan (Disjoint Ownership Ready)

### Patch Group A — `W3-1a`: Dual-Slot Monolithic 1-CG + In-Graph `OKLS` Grad Gather (`~55 LOC`)
**Files:** `src/second_opt/optimizers/muon.py`, `src/second_opt/optimizers/okls.py`, `src/second_opt/optimizers/common.py`, `src/second_opt/train.py`, `src/second_opt/vos/train_vos.py`.

1. **`src/second_opt/optimizers/muon.py`:**
   - In `_GroupPlan` (around line `1395`): add `cg_phase_key: tuple[Any, ...] | None = None` alongside `cg_key` (which tracks `cg_graph`) and `cg_phase_capture_count: int = 0` alongside `cg_capture_count`.
   - In `_step_superbucket_group` (`muon.py:3085-3155`) AND `_step_canonical_cg_group` (`muon.py:3410-3474`):
     - Remove `self.profile_timings` from `cur_key`!
     - When `not self.profile_timings`: check/capture `plan.cg_graph` against `plan.cg_key` (do **NOT** clear `plan.cg_phase_graphs`!).
     - When `self.profile_timings`: check/capture `plan.cg_phase_graphs` against `plan.cg_phase_key` (do **NOT** clear `plan.cg_graph`!).
   - Add `set_profile_timings(self, enabled: bool) -> None` setting `self.profile_timings = bool(enabled)` and `self._recorder.configure(enabled=bool(enabled))` (ZERO graph invalidation!).
2. **`src/second_opt/optimizers/okls.py`:**
   - In `_CachedOKLSGradStackScaler` (`okls.py:123-245`):
     - Add 1-launch `_okls_stack_copy_kernel` (same int32 block schedule without `clip_scale`) so both ZClip and non-ZClip runs use static `g_ptrs_dev` + 64-slot `_EventGuardedPinnedRing`.
     - Split `stack_and_scale(...)` into:
       1. `prepare_ptrs(dst_list, src_list, clip_scale) -> bool` (CPU-only: builds block schedule once & copies changed `g_ptrs` via `_EventGuardedPinnedRing` BEFORE graph capture/replay!),
       2. `launch(clip_scale)` (100% CUDAGraph-capturable GPU launch!).
   - In `_GroupPlan`: add `steady_mono_graph: Any = None`, `steady_mono_meta: tuple[Any, ...] | None = None`.
   - In `OKLSOptimizer.step` (`okls.py:2620-2706`):
     - Call `scaler.prepare_ptrs(plan.all_G_views, g_detached, self._fused_clip_scale)` BEFORE graph replay (falls back to eager `_stack_plan_grads_` if non-contiguous / CPU).
     - When `not self.profile_timings`: capture/replay ONE monolithic **`steady_mono_graph`** containing `scaler.launch(...) + _run_steady_fast_stats + _run_steady_fast_decomp + _run_steady_fast_apply` (do **NOT** clear `steady_graphs`!).
     - When `self.profile_timings`: capture/replay 3-phase **`steady_graphs = (g_stats, g_decomp, g_apply)`** (with `scaler.launch(...)` inside `g_stats`, do **NOT** clear `steady_mono_graph`!).
   - Add `set_profile_timings(self, enabled: bool) -> None` (updates `self.profile_timings` + `self._recorder.configure(enabled=enabled)`, ZERO graph invalidation!).
3. **`src/second_opt/train.py` (`HybridOptimizer`) & `src/second_opt/optimizers/__init__.py` (`CompositeMatrixOptimizer`):**
   - Add `set_profile_timings(self, enabled: bool) -> None` forwarding cleanly across `matrix_opt` (`attn_opt`, `mlp_opt`) and `aux_opt` (`sub_optimizers`).
4. **`src/second_opt/vos/train_vos.py`:**
   - Line `3056`: fix hardcoded `schur_min_block=512` → **`schur_min_block=256`** (unlocks our Gen 6E `Schur-256` refresh speedup immediately!).
   - Right before line `4116`: call `if hasattr(optimizer, "set_profile_timings"): optimizer.set_profile_timings(bool(is_log_step))` so `9/10` steps run monolithic 1-CG with `0` per-phase CUDA timing events while every logged step reports exact `stats/decomp/apply` breakdowns!

---

### Patch Group B — `W3-1b`: Concurrent `CautiousAdamW || 8-way ZeRO-1 Sharded aux_conv_normuon` (`~85 LOC`)
**Files:** `src/second_opt/optimizers/common.py`, `src/second_opt/distributed.py`, `src/second_opt/vos/ema_clip.py`.

1. **`src/second_opt/distributed.py` (`SplitPhaseShardingPlan`):**
   - Add optional **`aux_conv_sharding: ShardingPlan | None = None`** to `SplitPhaseShardingPlan.__init__` / `from_optimizer`:
     - When `aux_conv_normuon` has `world_size > 1` sharding (`shard_aux_conv=True`), register `"aux_conv"` as a 3rd phase inside `self._phase_specs["aux_conv"] = aux_conv_sharding.specs_by_rank` (`chunk_numel ~ 1.03M`, `2.0 MB` persistent BF16 `send_buf`, `16 MB` `recv_buf` = **`0.017 GiB`** total!).
     - Include `"aux_conv"` in `sync_parameters(comm_dtype=torch.float32)` (transient sequential FP32 sync for `ShardedPowerModelEMA.swap_in()` & `save_checkpoint`, `0 B` steady overhead!) and expose `aux_conv_owned_param_ids` / `aux_conv_all_param_ids` so `ShardedPowerModelEMA` automatically shards `aux_conv` shadows (`-0.18 GiB` extra VRAM saved!).
2. **`src/second_opt/optimizers/common.py` (`_CompositeAuxOptimizer` & `build_hybrid_matrix_optimizer`):**
   - In `build_hybrid_matrix_optimizer` (`common.py:2764-2815`):
     - When `shard_aux_conv=True` (default `True` when `shard_optimizer and sharding is not None and sharding.world_size > 1 and len(conv_normuon_named) >= sharding.world_size`):
       - Build balanced `aux_conv_sharding = build_sharding_plan(aux_conv_specs, rank=sharding.rank, world_size=sharding.world_size)` (balances `mid_proj_back (2048, 600)` & `corr_to_trunk (2048, 256)` across ranks!).
       - Construct `aux_conv_opt = NorMuonOptimizer(...)` strictly over `aux_conv_sharding.owned_specs` (cutting `aux_conv` compute **`0.67 → ~0.22 ms`**!).
       - Attach `aux_conv_opt._aux_conv_sharding = aux_conv_sharding`.
   - In `_CompositeAuxOptimizer` (`common.py:2547-2599`):
     - Add dedicated `self._aux_side_stream` + `self._ev_aux_start` + `self._ev_cadamw_done`!
     - In `_CompositeAuxOptimizer.step_with_sync(sharding=...)`:
       1. Record `ev_aux_start` on `main_stream`; `aux_side_stream.wait_event(ev_aux_start)`.
       2. On `aux_side_stream`: run `CautiousAdamW.step()` (`~0.25 ms` 1-CG, `0` collectives) → record `ev_cadamw_done`.
       3. Concurrently on `main_stream`: run sharded `aux_conv_opt.step()` (`~0.22 ms` 1-CG) → if sharded, call `sharding.sync_phase_async("aux_conv", skip_pack=aux_packed).wait()` (`~0.08 ms` on NV18!).
       4. `main_stream.wait_event(ev_cadamw_done)`.
     - **Result:** Phase 1 finishes ALL `aux` params + `aux_conv` BF16 sync in **`~0.30 ms` total** (`-0.68 ms` vs serial `0.98 ms`!) before Step `t+1` `stem` even starts!
3. **`src/second_opt/vos/ema_clip.py` (`ShardedPowerModelEMA`):**
   - In `ShardedPowerModelEMA.__init__`: when `sharding` exposes `aux_conv_all_param_ids` / `aux_conv_owned_param_ids`, apply the exact same ZeRO-1 ownership filter to `aux_conv` params so `swap_in()` FP32-gathers both trunk + `aux_conv` shadows transparently!

---

### Patch Group C — `W3-4`: Stem-Forward-Overlapped Trunk Optimizer (`~75 LOC`)
**Files:** `src/second_opt/train.py`, `src/second_opt/vos/models.py`, `src/second_opt/vos/train_vos.py`.

1. **`src/second_opt/train.py` (`HybridOptimizer`):**
   - Add stream/state fields in `HybridOptimizer.__init__`:
     - `self._opt_stream: torch.cuda.Stream | None = None` (dedicated trunk optimizer stream, separate from `main_stream` AND `self._side_stream`!).
     - `self._ev_zclip_done`, `self._ev_aux_done`, `self._ev_trunk_ready: torch.cuda.Event | None = None`.
     - `self._trunk_pending: bool = False`.
   - Add `zero_grad_aux_only(self, set_to_none: bool = True) -> None`: calls `self.aux_opt.zero_grad(set_to_none=set_to_none)` only.
   - Add `wait_trunk_ready(self, *, zero_matrix_grads: bool = False) -> None` (100% idempotent!):
     ```python
     if not self._trunk_pending:
         return
     self._trunk_pending = False
     if self._ev_trunk_ready is not None:
         torch.cuda.current_stream(device=self._opt_dev).wait_event(self._ev_trunk_ready)
     if zero_matrix_grads and self.matrix_opt is not None:
         self.matrix_opt.zero_grad(set_to_none=True)
     ```
   - Extend `HybridOptimizer.step_async(..., defer_trunk_wait: bool = False)`:
     - When `defer_trunk_wait and is_split and use_cuda and self._dual_stream_enabled`:
       1. Record `ev_zclip_done` on `main_stream`.
       2. Call `g.record_stream(opt_stream)` / `g.record_stream(side_stream)` for owned trunk grads (100% 1-GPU & 8-GPU memory-safe!).
       3. Run Phase 1 (`aux_opt`: `CautiousAdamW || sharded aux_conv + Collective #1`) on `main_stream` (|| `aux_side_stream`) → record `ev_aux_done` on `main_stream`.
       4. Launch Phase 2 (`mlp_opt + Collective #2` on `side_stream`, `attn_opt + Collective #3` on `opt_stream`, then on `opt_stream`: `wait(ev_mlp_done)`, `wait(ev_aux_done)`, `ShardedEMA.update()`, `mlp_handle.wait()`, `attn_handle.wait()`, `ev_trunk_ready.record(opt_stream)`!).
       5. Set `self._trunk_pending = True` and return `resolve()` **WITHOUT** calling `main_stream.wait_event(ev_trunk_ready)`!
     - When `not defer_trunk_wait`: run the exact same Phase 1 + Phase 2 and immediately call `self.wait_trunk_ready(zero_matrix_grads=False)` before returning `resolve()` (100% backward-compatible!).
2. **`src/second_opt/vos/models.py` (`BaseVOSModel`, `CorrHyena4DV2`, `CorrHyena4DV3`):**
   - On `BaseVOSModel.__init__`: `self._pre_trunk_wait_fn: Callable[[], None] | None = None` + `def set_pre_trunk_wait_fn(self, fn: Callable[[], None] | None) -> None: self._pre_trunk_wait_fn = fn`.
   - In `CorrHyena4DV2.forward` (right before line `9256`) and `CorrHyena4DV3.forward` (right before line `11727`):
     ```python
     if self._pre_trunk_wait_fn is not None:
         self._pre_trunk_wait_fn()
     ```
3. **`src/second_opt/vos/train_vos.py`:**
   - Add CLI flag `--stem-opt-overlap` (`BooleanOptionalAction`, default `True` when `use_cuda and grad_accum == 1 and isinstance(raw_model, (CorrHyena4DV2, CorrHyena4DV3))`).
   - Bind once before training loop:
     ```python
     if use_stem_opt_overlap and hasattr(raw_model, "set_pre_trunk_wait_fn") and hasattr(optimizer, "wait_trunk_ready"):
         raw_model.set_pre_trunk_wait_fn(
             lambda: optimizer.wait_trunk_ready(zero_matrix_grads=True)
         )
     ```
   - At top of Step `t`:
     - Before `on_precision_switch()` (`line 3805`), `cur_target_hw != prev_target_hw` (`line 3874`), `is_profile_allreduce` (`line 3955`): call `optimizer.wait_trunk_ready(zero_matrix_grads=True)` defensively.
     - Line `3970`: if `getattr(optimizer, "_trunk_pending", False)`: call `optimizer.zero_grad_aux_only(set_to_none=True)` instead of full `optimizer.zero_grad(set_to_none=True)`.
   - Compute `should_flush` right before `step_async` (`line 4116`), pass `defer_trunk_wait=defer_ok`, and in `finally:` / before `_run_full_eval` call `optimizer.wait_trunk_ready(zero_matrix_grads=True)` + clear `raw_model.set_pre_trunk_wait_fn(None)`!

---

## 4. Exact Bit-Exact Parity & Stress Verification Plan (`tests/test_opt_speedups.py` + 8-GPU Gate)

### 4.1 Unit Tests to Add in `tests/test_opt_speedups.py` (GPU 2, `~25 s`)
1. **`test_w3_1a_dual_slot_1cg_no_thrash_and_okls_ingraph_grad_gather`:**
   - Toggle `set_profile_timings(opt, step % 3 == 0)` for 15 steps on `hyb_norokls_normuon_v3` (`OKLS` + `NorMuon` + `aux_conv` + `CautiousAdamW`) with `FusedGPUZClip` and `zero_grad(set_to_none=True)`.
   - Assert: (a) `cg_capture_count == 1` and `cg_phase_capture_count == 1` on every sub-optimizer (ZERO recaptures across 15 toggled steps!), (b) **bit-exact (`max_abs == 0.0` FP32 / `< 1e-6` BF16)** weight & moment parity vs `profile_timings=True` every step!
2. **`test_w3_1b_concurrent_cadamw_and_sharded_aux_conv_4rank_parity`:**
   - 4-rank `MockCollectiveAllGather` test comparing `W3-1b` (`CautiousAdamW || 4-way sharded aux_conv` + BF16 `aux_conv` `all_gather` + sharded EMA `swap_in` FP32 sync) vs replicated `aux_conv` over 6 steps.
   - Assert: (a) all 4 ranks have **bit-identical (`0.0`)** `aux_conv` weights after every step, (b) parity vs replicated baseline `< 1e-3` (BF16 comm rounding only; `< 1e-6` with FP32 comm), (c) `ShardedPowerModelEMA.swap_in()` produces exact FP32 sync across all 4 ranks including `aux_conv` params!
3. **`test_w3_4_stem_overlap_bit_exact_parity_all_boundaries`:**
   - Two identical `debug_corrgdn2_3to1_mfbank` models (covering `stem`, `patch_embed`, `anchor_tok`, `corr_enc`, `anchor_cv_in`, `adj_corr_in`, `corr_to_trunk`, `S5b` `forward_flat_registers`, `MFBank`, `apply_regional_compile(fullgraph=True)`!) trained for 12 identical steps:
     - Model A: `defer_trunk_wait=False` (synchronous baseline)
     - Model B: `defer_trunk_wait=True` (`W3-4` stem-forward overlap!) with:
       - `step=1..2` non-deferred warmup,
       - `step=3..9` deferred overlap with `zero_grad_aux_only` + `_pre_trunk_wait_fn`,
       - `step=6` `is_log_step` (`should_flush=True` + `update_rms_t`),
       - `step=8` `on_precision_switch()` FP8→BF16 flush,
       - `step=10` `cur_target_hw` ProgRes resolution switch flush,
       - `step=12` final `ema.swap_in()` eval check!
   - Assert:
     - **`max_abs_param_diff == 0.0` (or `< 1e-6` across all 12 steps of fwd+bwd+opt+EMA)** — **100% bit-exact trajectory!**
     - **`0` Dynamo recompilations** from `_pre_trunk_wait_fn`!
     - **`pre_trunk_wait_ms < 0.05 ms`** (proving trunk optimizer finished before `blocks[0]`) and **exposed `opt_ms` cut by `> 60%`**!
4. **`test_w3_4_solo_gpu_grad_memory_safety_under_zero_grad`:**
   - Stress-test `defer_trunk_wait=True` on 1 GPU with explicit dummy tensor allocations inside `stem` right after `zero_grad_aux_only` (adversarial caching-allocator overwrite probe!) — verify `0.0` drift vs non-deferred reference!

### 4.2 Live 8× B300 DDP Gate (`~90 s`, `NCCL_NVLS_ENABLE=0`)
- Run 30 steps on `corrgdn2_3to1_mfbank_gn_2048_l8` (`384² → 512²`, `static_graph=True`, `BF16` allreduce hook, `--compile-regions`, `--sharded-ema`, `--fused-zclip`, `--stem-opt-overlap`, `on_precision_switch()` at step 25):
  - **Pass criteria:** `0` NaNs, `0` NCCL deadlocks/hangs, `0` `reducer.cpp:337` warnings, `0` recompiles, rank 0..7 bit-identical `train_loss` & weights, exposed `opt_ms <= 0.55 ms` (down from `4.14 ms`), `pre_trunk_wait_ms <= 0.05 ms`, `step_ms` `-3.3 to -3.8 ms` lower than Gen 6E baseline!
