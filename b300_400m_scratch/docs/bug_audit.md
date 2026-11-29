# Adversarial Bug Audit Report — `/home/catid/second`

**Auditor:** `bug-hunter`  
**Date:** 2026-11-24  
**Scope:** End-to-end adversarial audit of `scripts/{download_data,download_evals,run_benchmarks,plot_results}.py`, `src/second_opt/{model,data,distributed,train}.py`, and `src/second_opt/optimizers/{__init__,common,it_cancels,shampoo,okls,kfac}.py`.  
**Verification:** Every P0/P1 bug below was **confirmed empirically** via standalone repro scripts on CPU and NVIDIA B300 (`CUDA_VISIBLE_DEVICES=2`), and filed directly on the swarm board (`#46`–`#51`) to the owning engineer.

---

## 1. Executive Summary

| Severity | Count | Summary |
|---|---:|---|
| **P0 (Critical)** | **5** | FP32 `+Inf` overflow in `estimate_max_eigenvalue`; FP32 RoPE upcast wasting ~30 ms/step (~12.5% of 530M step time); K-FAC hook timing double-counting corrupting `train.py` + `plot_results.py` stacked bars & speedups; NCCL deadlock in `cleanup_distributed()` on single-rank exception; K-FAC stale hook leak in `zero_grad()` & `grad=None` state corruption |
| **P1 (High)** | **15** | Kernel 2 `vz` overflow (`a*b > FP32_MAX`); `exact_eigh_power(eps=0.0)` `8.5e37 -> +Inf` explosion *(already patched in `common.py` after `#48`)*; OKLS multi-group `base_lr` clobbered by `defaults`; Shampoo/OKLS infinite Cholesky refresh when 1 param has `grad=None`; BF16 weight-decay underflow (`delta=0.0`) in Shampoo & K-FAC; K-FAC global CUDA RNG mutation & aux-AdamW parity mismatch; stale `summary.json` not unlinked; `--seed` not forwarded; `is_profile_allreduce` polluting steady-state timing stats; partial `--phase sweep --only` clobbering `sweep_summary.json` & returning exit 0 on total failure; zombie 8-GPU `torchrun` subprocesses; incomplete `is_run_complete()` checks; `--no-compile-for <family>` ignored; `plot_results.py` `NaN`/corrupt-JSON/zero-decomp/`kfac_std`/`muon`/GiB bugs; `download_{data,evals}.py` missing `force_download=True` |
| **P2 (Medium/Low)** | **9** | Non-contiguous 4D `P.view` crash; `data.py` `ntok <= 0` & missing memmap `close()` (`ulimit -n=1024`); `evaluate_validation` `model.train()` outside `finally`; cosine LR off-by-one; GiB vs GB key naming; `okls.py` missing `no_tf32()` on `S.baddbmm_` & empty `self.state`; `kfac.py` multi-group `beta2` & ref replacement on refresh; `shampoo.py` group-level `t` for newly-unfrozen params; advisory against BF16 master-weight `sync_parameters()` |
| **Total** | **29** | *(Excludes `#29`'s `-m second_opt.train` double-import bug & `args.grad_accum` forwarding already caught by `@verifier-2` and assigned in `#35`.)* |

### Assignment Matrix by Owner

| Owner | Board Msg | P0 | P1 | P2 | Files Owned |
|---|---|---:|---:|---:|---|
| `@kernel-opt` | `#46` | 1 (`P0-1`) | 1 (`P1-1`) | 1 (`P2-1`) | `src/second_opt/optimizers/it_cancels.py` |
| `@ddp-graph-opt` | `#47`, `#51` | 3 (`P0-2`, `P0-3`*, `P0-4`) | 3 (`P1-7`, `P1-8`, `P1-9`) | 5 (`P2-2`, `P2-3`, `P2-4`, `P2-5`, `P2-9`) | `src/second_opt/{model,data,distributed,train}.py` |
| `@opt-fuse` | `#48` | 2 (`P0-3`*, `P0-5`) | 5 (`P1-2`–`P1-6`) | 3 (`P2-6`, `P2-7`, `P2-8`) | `src/second_opt/optimizers/{common,shampoo,okls,kfac}.py` |
| `@env-scout` | `#49`, `#50` | 1 (`P0-3`*) | 6 (`P1-10`–`P1-15`) | — | `scripts/{run_benchmarks,plot_results,download_data,download_evals}.py` |

*\* `P0-3` (K-FAC hook timing double-counting) spans `kfac.py` (`@opt-fuse`), `train.py` (`@ddp-graph-opt`), and `plot_results.py` (`@env-scout`) and is counted once in the grand total of 5 P0 bugs.*

---

## 2. P0 Critical Bugs (Fix Immediately Before Any Benchmark Run)

### P0-1: `estimate_max_eigenvalue()` Overflows FP32 to `+Inf` on Rank-1 / Constant SPD Matrices
- **Location:** [it_cancels.py](file:///home/catid/second/src/second_opt/optimizers/it_cancels.py#L180-L198)
- **Owner:** `@kernel-opt` (filed in `#46`)
- **Root Cause:** Line 180 defines `frob_scale = n / math.sqrt(torch.finfo(work_dtype).max)` and sets `c = (diag.abs().max(dim=-1).values * frob_scale).clamp(min=1e-30)`, then multiplies `A` by `1/c`. This scales `A` **UP** by `sqrt(FP32_MAX) / n` so that for any dense/rank-1 SPD matrix whose off-diagonal entries match its diagonal (e.g. `v v^T` with uniform `v`), `||abs_A_s||_F^2 = n^2 * (sqrt(MAX)/n)^2 = FP32_MAX (3.4028e38)` and Minc–Sainte-Marie's `y_s = abs_A_s @ d_s` **BOTH overflow FP32 to `+Inf`**. Downstream, `shampoo_fast`, `okls_fast`, and `okls_cans` divide `S` by `s0 = inf`, collapsing `S_norm -> 0` and `eta = inf^(-alpha) -> 0` (silently zeroing preconditioner updates or producing `NaN`).
- **Confirmed Repro (B300 GPU 2):**
  ```python
  for r in (64, 1536, 4096):
      A = torch.ones(r, r, dtype=torch.float32, device="cuda")
      print(r, estimate_max_eigenvalue(A).item())
  # Output:
  # 64   inf   (true lambda_max = 64.0)
  # 1536 inf   (true lambda_max = 1536.0)
  # 4096 inf   (true lambda_max = 4096.0)
  ```
- **Fix Spec:** Replace lines 180–182 with scale-by-max-entry:
  ```python
  c = A.abs().amax(dim=(-2, -1)).clamp_min(1e-30)
  c_inv = 1.0 / c
  ```
  Then `max(abs_A_s) <= 1.0`, so `||abs_A_s||_F^2 <= n^2` and `y_s <= n^2` (`1.68e7` at `n=4096`, `2e31×` below `FP32_MAX`), completely immune to both overflow and underflow across `[1e-30, 1e+35]`.

---

### P0-2: `LlamaLM.forward()` Silently Upcasts `q, k` to FP32 Under BF16 Autocast (~30 ms/step Wasted!)
- **Location:** [model.py](file:///home/catid/second/src/second_opt/model.py#L238-L243), [model.py](file:///home/catid/second/src/second_opt/model.py#L121-L130), [model.py](file:///home/catid/second/src/second_opt/model.py#L159-L166)
- **Owner:** `@ddp-graph-opt` (filed in `#47`)
- **Root Cause:** Under `torch.amp.autocast("cuda", dtype=torch.bfloat16)`, `nn.Embedding` (`tok_emb`) does **not** downcast FP32 weights, so `x = self.tok_emb(input_ids)` is **FP32**. Lines 239–240 then cast `rope_cos, rope_sin` to `x.dtype` (**FP32**). Inside every `TransformerBlock`, `self.wq(h)` / `self.wk(h)` / `self.wv(h)` produce **BF16** tensors, but `apply_rope(q, cos_fp32, sin_fp32)` promotes `q` and `k` back to **FP32**, passing mixed `(q=fp32, k=fp32, v=bf16)` into `F.scaled_dot_product_attention` across all 16 layers! This wastes memory bandwidth, doubles `q, k` activation storage, and forces extra dtype casts on every layer.
- **Confirmed Repro & Benchmark (B300 GPU 2):**
  - Spying `F.scaled_dot_product_attention` under `autocast("cuda", dtype=torch.bfloat16)`:
    `dtypes: {'tok_emb': torch.float32, 'sdpa': (torch.float32, torch.float32, torch.bfloat16)}`
  - Timed 1-layer RoPE + SDPA fwd+bwd at exact 530M shape (`bs=64, H=12, T=1024, D=128`):
    - Current (`fp32 cos/sin -> fp32 q,k`): **`5.72 ms/layer`** (`91.5 ms/step` across 16 layers)
    - Fixed (`bf16 cos/sin -> bf16 q,k`): **`3.86 ms/layer`** (`61.8 ms/step` across 16 layers) — **saves ~29.7 ms/step (~12.5% of total 8-GPU step time!)**
- **Fix Spec:** Inside `apply_rope(x, cos, sin)` (or in `TransformerBlock.forward`), cast `cos = cos.to(dtype=x.dtype); sin = sin.to(dtype=x.dtype)` (or in `LlamaLM.forward`, cast `cos, sin` to `torch.get_autocast_dtype("cuda")` when `torch.is_autocast_enabled("cuda")` else `x.dtype`).

---

### P0-3: K-FAC Hook Time Double-Counted Across `fwd_ms`, `bwd_allreduce_ms`, `opt_stats_ms`, and `plot_results.py`
- **Location:** [kfac.py](file:///home/catid/second/src/second_opt/optimizers/kfac.py#L722-L818), [kfac.py](file:///home/catid/second/src/second_opt/optimizers/kfac.py#L1104-L1109), [train.py](file:///home/catid/second/src/second_opt/train.py#L784-L797), [plot_results.py](file:///home/catid/second/scripts/plot_results.py#L380-L427)
- **Owners:** `@opt-fuse` (`#48`), `@ddp-graph-opt` (`#47`), `@env-scout` (`#49`)
- **Root Cause:**
  1. K-FAC forward hooks execute **inside** `model(x, y)` (timed by `train.py` as `fwd_ms`), and backward hooks execute **inside** `scaled_loss.backward()` (timed by `train.py` as `bwd_allreduce_ms`).
  2. `kfac.py:1108` then adds `hook_ms` into `timings["stats_ms"]`, which `train.py:789` records as `opt_stats_ms` **without** subtracting forward/backward hook durations from `fwd_ms` / `bwd_allreduce_ms` or adding `hook_ms` to `opt_total_ms`.
  3. Consequently: `sum(opt_parts) > opt_total_ms` by `hook_ms`, AND `data_ms + fwd_ms + bwd_allreduce_ms + opt_stats_ms + ... > step_total_ms` by `hook_ms`!
  4. `plot_results.py:408` sets `tot = max(e.mean_timing("step_total_ms"), float(left))` and uses that **inflated** `tot` both as the bar text label AND as the denominator in lines 420 & 423 (`sp_t1 = combined[t1_key].mean_timing("step_total_ms") / tot`), systematically **under-reporting `kfac_fast`'s real speedup** (and printing a fake total larger than actual `step_total_ms`). Note: once `@ddp-graph-opt` overlaps `opt_sync_ms` with `opt_aux_ms`, naive stacking in `plot_results.py` would suffer the exact same inflation!
- **Confirmed Repro (B300 GPU 2, live `train.py` 125M run):**
  ```
  kfac_eigh : step_total=63.31ms  stacked=72.16ms  (EXCESS=+8.85ms)  | opt_total=15.94ms  opt_parts=26.44ms  (OPT_EXCESS=+10.50ms)
  kfac_fast : step_total=233.91ms stacked=253.90ms (EXCESS=+19.99ms) | opt_total=170.66ms opt_parts=192.39ms (OPT_EXCESS=+21.74ms)
  ```
  *(On 530M with `N_tok=65,536`, `kfac_eigh` full-token Gram hooks run ~30–50 ms/step, creating a +30–50 ms double-count.)*
- **Fix Spec:**
  1. `kfac.py` (`@opt-fuse`): Track forward and backward hook events separately and include `"hook_fwd_ms"` and `"hook_bwd_ms"` in the returned timing dict (with `stats_ms` continuing to include `hook_fwd_ms + hook_bwd_ms`, and still omitting `"aux_ms"`).
  2. `train.py` (`@ddp-graph-opt`): Subtract `hook_fwd_ms` from `fwd_ms` (clamped `>= 0.0`), subtract `hook_bwd_ms` from `bwd_allreduce_ms` (clamped `>= 0.0`), and add `hook_fwd_ms + hook_bwd_ms` to `opt_total_ms` so every component is mutually exclusive and `sum(components) <= step_total_ms`.
  3. `plot_results.py` (`@env-scout`): Always print true `mean_timing("step_total_ms")` on bars and compute speedup annotations strictly as `step_total_ms_baseline / step_total_ms_fast` (never dividing by stacked `left`).

---

### P0-4: Unconditional `dist.barrier()` in `cleanup_distributed()` Deadlocks 8-GPU NCCL on Single-Rank Exception
- **Location:** [distributed.py](file:///home/catid/second/src/second_opt/distributed.py#L77-L80), [train.py](file:///home/catid/second/src/second_opt/train.py#L944-L947)
- **Owner:** `@ddp-graph-opt` (filed in `#47`)
- **Root Cause:** `train.py`'s `finally:` block unconditionally calls `cleanup_distributed(ctx)`, which calls `dist.barrier()` before `dist.destroy_process_group()`. If any single rank raises an exception (e.g., OOM, bad file I/O on rank 0, or a sharded-layer error on rank `r`) while the other 7 ranks are blocked inside a collective (`all_gather_into_tensor`, `all_reduce`, DDP backward), the failing rank enters `dist.barrier()` and **deadlocks all 8 GPUs** until the 30-minute NCCL watchdog timeout kills the job (instead of propagating the error immediately to `torchrun`).
- **Fix Spec:** Track `clean_exit = False` -> set `clean_exit = True` before `return TrainResult(...)`, and pass `cleanup_distributed(ctx, barrier=clean_exit)` (or omit `dist.barrier()` from `cleanup_distributed` altogether, since `destroy_process_group()` handles teardown cleanly).

---

### P0-5: K-FAC Stale Hook Leak Across `zero_grad()` and State Corruption When `step()` Called With `grad=None`
- **Location:** [kfac.py](file:///home/catid/second/src/second_opt/optimizers/kfac.py#L722-L818), [kfac.py](file:///home/catid/second/src/second_opt/optimizers/kfac.py#L862-L957)
- **Owner:** `@opt-fuse` (filed in `#48`)
- **Root Cause:**
  1. `KFACOptimizer` does not override `zero_grad()`. If a forward pass executes under `model.train()` with gradients enabled and is abandoned (e.g., an exception or skipped step before `backward()`), calling `optimizer.zero_grad()` leaves `entry.fwd_stack` non-empty, `entry.pending_A` holding the stale activation sketch tensor, `entry.micro_A == 1`, and queued CUDA hook events in `_hook_cuda_events`. The next step merges the stale forward sketch into `pending_A` (wrong `1/sqrt(2)` scaling), leaks the extra `(idx, omega)` tuple in `fwd_stack` permanently, and double-charges hook time!
  2. Unlike `ShampooOptimizer` and `OKLSOptimizer`, `KFACOptimizer.step()` does **not** early-return when all `param.grad is None`. It unconditionally increments `self._step_count`, advances `self._dt`, writes zeros into `Z_buf`/`batch_cov`, and decays `bucket.S` by `beta2`!
- **Confirmed Repro (B300 GPU 2):**
  - Abandoned forward + `zero_grad()`: `fwd_stack lens = [1, 1]`, `pending_A is not None = [True, True]`, `micro_A = [1, 1]`, `queued hook events = 2`.
  - `step()` with all `param.grad = None`: `step 1->2, dt 0->1, ||S_after - S_before|| = 2.7225e-01`.
- **Fix Spec:**
  1. Override `zero_grad(self, set_to_none: bool = True)` in `KFACOptimizer` to call `super().zero_grad(set_to_none=set_to_none)`, call `entry.clear_pending()` on all layers, and recycle/clear `_hook_cuda_events` / `_hook_cpu_ms`.
  2. At the top of `KFACOptimizer.step()`, check `if not any(e.param.grad is not None for e in self._layers):` -> clear any stray pending hook state/events and return zero timings without incrementing `_step_count`/`_dt` or modifying `S`/`P`/`Aw`.

---

## 3. P1 High-Severity Bugs

### P1-1: Kernel 2 `vz = u * rsqrt(a * b)` Overflows FP32 at `||u||_2 >= 1.4e9`, Corrupting `Aw`
- **Location:** [it_cancels.py](file:///home/catid/second/src/second_opt/optimizers/it_cancels.py#L390), [it_cancels.py](file:///home/catid/second/src/second_opt/optimizers/it_cancels.py#L465)
- **Owner:** `@kernel-opt` (filed in `#46`)
- **Root Cause:** Although `a = 1 + cum - u^2` and `b = 1 + cum` remain finite up to `||u||_2 ~ 1.84e19`, their product `a * b` overflows `FP32_MAX (3.4e38)` at `||u||_2 ~ 1.4e9` (`a, b ~ 1.84e19`), making `rsqrt(a * b) = 0` and silently zeroing the `vz vz^T` rank-1 term and right-sweep `h = vz` factor!
- **Confirmed Repro (B300 GPU 2):** `r=16, z=full((1, 16), 1e10)` gives FP64 exact `Aw[0, 0] = 1.0`, while FP32 Triton produces **`Aw[0, 0] = 2.004e-08`**.
- **Fix Spec:** Replace `u * tl.rsqrt(a * b)` with `u * tl.rsqrt(a) * tl.rsqrt(b)` (and `u * torch.rsqrt(a) * torch.rsqrt(b)` in `ref_doublesided_sym_rank1_update`).

### P1-2: `exact_eigh_power(eps=0.0)` Drops Eigenvalue Floor to `1.17e-38`, Exploding Rounding Eigenvalues to `+Inf`
- **Location:** [common.py](file:///home/catid/second/src/second_opt/optimizers/common.py#L193-L194) (originally), [kfac.py](file:///home/catid/second/src/second_opt/optimizers/kfac.py#L1031)
- **Owner:** `@opt-fuse` (filed in `#48` — **already fixed** in updated `common.py:324-354` with `min_eval: float = 1e-12`!)
- **Root Cause:** `kfac.py:1031` pre-damps `G` and calls `exact_eigh_power(G, power=-1.0, eps=0.0)`. Because `eps` controlled both diagonal shift and eigenvalue clamp floor, `eps=0.0` fell back to `torch.finfo(torch.float32).tiny = 1.175e-38`. Any slightly negative/zero rounding eigenvalue clamped to `1.175e-38`, inverting to `8.507e+37` and overflowing `B_inv @ G @ A_inv` to **`+Inf`**.
- **Confirmed Repro:** `A = diag([1.0, -1e-7, 0.0, 0.0])` -> `exact_eigh_power(A, -1.0, eps=0.0).max() == 8.507e+37` -> `U = out @ G @ out` has `finite=False, max=inf`.

### P1-3: `OKLSOptimizer.__init__()` Overwrites Per-Group `base_lr` With Top-Level Default `lr`
- **Location:** [okls.py](file:///home/catid/second/src/second_opt/optimizers/okls.py#L474-L485)
- **Owner:** `@opt-fuse` (filed in `#48`)
- **Root Cause:** Placing `"base_lr": float(lr)` in `defaults` causes PyTorch's `super().__init__(params, defaults)` to inject top-level `lr` as `"base_lr"` into every param group before line 485's `group.setdefault("base_lr", float(group["lr"]))` executes, making line 485 dead code and corrupting AdamC weight decay `wd * lr * (lr / base_lr)` whenever any param group specifies a custom `lr`.
- **Confirmed Repro:** `OKLSOptimizer([{"params": [p1], "lr": 0.05}, {"params": [p2], "lr": 0.2}], lr=0.09434)` sets `base_lr = 0.09434` on BOTH groups (4× error between groups).
- **Fix Spec:** Omit `"base_lr"` from `defaults` so line 485 properly initializes each group's `base_lr` to its own `group["lr"]`.

### P1-4: Infinite Exact Cholesky Refresh Every Step in `shampoo_fast` & `okls_fast` When Any Single Parameter Has `grad=None`
- **Location:** [shampoo.py](file:///home/catid/second/src/second_opt/optimizers/shampoo.py#L626-L637), [okls.py](file:///home/catid/second/src/second_opt/optimizers/okls.py#L646-L648), [okls.py](file:///home/catid/second/src/second_opt/optimizers/okls.py#L809-L823)
- **Owner:** `@opt-fuse` (filed in `#48`)
- **Root Cause:** `db.has_degenerate_anchor` is a bucket-level scalar boolean set whenever `any()` slice in a dimension bucket had zero grad/covariance. If a single parameter in the bucket remains `grad=None` (e.g., a frozen layer), `has_degenerate_anchor` remains `True` and triggers an expensive full exact Cholesky refresh on **every single step forever** (destroying the $O(r^2)$ speedup!).
- **Confirmed Repro (B300 GPU 2):** Two `16×16` params (`p_a` active, `p_b.grad = None`) across 5 steps: BOTH `shampoo_fast` and `okls_fast` stayed pinned at `db.dt = 0, has_degenerate = True` on steps 1–5.
- **Fix Spec:** Track degenerate status per-slice as a `(count,)` boolean tensor `db.degenerate_mask` and only trigger re-anchor when `(db.degenerate_mask & (db.Z.abs().amax(dim=(-2, -1)) > 0)).any()`.

### P1-5: BF16 Parameter Weight Decay Silently Vanishes (`delta = 0.0`) in `ShampooOptimizer` & `KFACOptimizer`
- **Location:** [shampoo.py](file:///home/catid/second/src/second_opt/optimizers/shampoo.py#L711-L714), [kfac.py](file:///home/catid/second/src/second_opt/optimizers/kfac.py#L1095-L1102)
- **Owner:** `@opt-fuse` (filed in `#48` — *updated fallback paths in `common.py` already fixed!*)
- **Root Cause:** `p.mul_(1.0 - lr * wd)` executed directly on BF16 tensors rounds `1.0 - 3e-4 * 0.1 = 0.99997` to `1.0` in BF16 (machine epsilon `2^-7 = 0.0078125`), turning decoupled weight decay into a silent no-op and doubly quantizing updates.
- **Confirmed Repro (B300 GPU 2):** Both `ShampooOptimizer` and `KFACOptimizer` on `torch.ones(8, 8, dtype=torch.bfloat16)` with zero grad, `lr=3e-4, wd=0.1` gave `delta = 0.0` (expected `~3e-5`).
- **Fix Spec:** Match `okls.py:899-904`: compute weight decay and update in FP32 and `.copy_()` back into non-FP32 parameters.

### P1-6: K-FAC Default Sharded Mode Mutates Global CUDA RNG & Aux-AdamW Inherits Matrix `betas`/`eps`
- **Location:** [kfac.py](file:///home/catid/second/src/second_opt/optimizers/kfac.py#L662-L674), [kfac.py](file:///home/catid/second/src/second_opt/optimizers/kfac.py#L1150), [kfac.py](file:///home/catid/second/src/second_opt/optimizers/kfac.py#L1195-L1196)
- **Owner:** `@opt-fuse` (filed in `#48`)
- **Root Cause:**
  1. `_build_kfac_hybrid` defaults `seed=None`; in sharded mode (`replicated_distributed=False`), `_get_generator()` returns `None`, causing K-FAC hooks to draw `(idx, omega)` from the global CUDA RNG (seeded identically to `args.seed=42` on all 8 ranks!), mutating global RNG state differently from AdamW/Shampoo/OKLS.
  2. `_build_kfac_hybrid` passes matrix `betas` and `eps` directly to `aux_opt` (`aux_betas=(betas[0], betas[1]), aux_eps=eps`), whereas `shampoo.py:808-810` and `okls.py:1012-1014` keep auxiliary AdamW locked at `(0.9, 0.95), 1e-8` (overridable via `aux_betas`/`aux_eps` kwargs) for fair cross-optimizer comparison.
- **Fix Spec:** Default `seed=42` (or `kwargs.get("seed", 42)`) and always create an isolated per-device `torch.Generator` seeded with `(base_seed + rank * 1_000_003)` in sharded/replicated modes; lock `aux_betas`/`aux_eps` to `(0.9, 0.95)` and `1e-8` unless explicitly overridden in `kwargs`.

### P1-7: Stale `summary.json` Not Removed at Training Run Start
- **Location:** [train.py](file:///home/catid/second/src/second_opt/train.py#L570-L572)
- **Owner:** `@ddp-graph-opt` (filed in `#47`)
- **Root Cause:** Rank 0 unlinks `metrics.jsonl` at run start, but leaves any preexisting `summary.json` intact. If a re-run crashes midway, the stale `summary.json` remains on disk and tricks `run_benchmarks.py --resume` and `plot_results.py` into treating the crashed run as complete!
- **Fix Spec:** Also `if summary_path.exists(): summary_path.unlink()` inside `if ctx.is_main:`.

### P1-8: CLI `--seed` (and `--grad-accum`) Not Forwarded to Custom Optimizer Sketch RNGs
- **Location:** [train.py](file:///home/catid/second/src/second_opt/train.py#L549-L563)
- **Owner:** `@ddp-graph-opt` (filed in `#47`; `grad_accum` also tracked via `#29`/`#35`)
- **Root Cause:** `opt_kwargs` does not receive `args.seed` (or `args.grad_accum`), so Shampoo (`seed=42`), OKLS (`sketch_seed=12345`), and K-FAC (`seed=None`) ignore `--seed` on multi-seed runs.
- **Fix Spec:** Set `opt_kwargs.setdefault("seed", args.seed)`, `opt_kwargs.setdefault("sketch_seed", args.seed)` (or accept `seed` alias in OKLS), and `opt_kwargs.setdefault("grad_accum", args.grad_accum)` before calling `create_optimizer(...)`.

### P1-9: `is_profile_allreduce` Steps Pollute Steady-State Timing Stats & Non-Contiguous / BF16 Parity Risk
- **Location:** [train.py](file:///home/catid/second/src/second_opt/train.py#L375-L381), [train.py](file:///home/catid/second/src/second_opt/train.py#L727-L730), [train.py](file:///home/catid/second/src/second_opt/train.py#L801-L802)
- **Owner:** `@ddp-graph-opt` (filed in `#47`)
- **Root Cause:**
  1. On `profile_steps` (e.g. step 15, 100, 200...), `train.py` runs unoverlapped `no_sync() + manual_allreduce_grads()` and adds `standalone_ar_ms` into `bwd_ms_acc`, then logs that unoverlapped step into `timing_stats` — inflating `bwd_allreduce_ms`, `step_total_ms`, and `p95` (especially on 20–60 step profile runs!).
  2. `manual_allreduce_grads()` calls `g.view(-1)`, which raises `RuntimeError` if any grad is non-contiguous; and if `--bf16-allreduce` (`bf16_compress_hook`) is enabled on DDP, `manual_allreduce_grads` must also compress to BF16 to measure apples-to-apples communication time.
- **Fix Spec:** On `is_profile_allreduce` steps, record `{"allreduce_standalone_ms": standalone_ar_ms}` into `timing_stats` without polluting steady-state `bwd_allreduce_ms`/`step_total_ms`/`tokens_per_sec` (or separate steady-state stats); handle non-contiguous grads safely and match BF16 all-reduce when `--bf16-allreduce` is active.

### P1-10: Partial `--phase sweep --only <subset>` Clobbers `sweep_summary.json` & Sweep Exits `0` on Total Failure
- **Location:** [run_benchmarks.py](file:///home/catid/second/scripts/run_benchmarks.py#L765-L809)
- **Owner:** `@env-scout` (filed in `#49`)
- **Root Cause:**
  1. Running `--phase sweep --only okls` overwrites `sweep_summary.json` with ONLY `okls` records, permanently wiping previously swept `adamw`/`shampoo`/`kfac` winners. Likewise, `--phase sweep --fast-sanity --only shampoo_fast` never reads prior `sweep_summary.json` and falls back to `DEFAULT_FAMILY_LRS`.
  2. Line 809 unconditionally returns `0` even if every single sweep run failed (`continue_on_error` defaults to `True` for `sweep`).
- **Fix Spec:** Load preexisting `sweep_summary.json` records (if present), merge new run records by `run_name` (newest wins) before computing `winners` & writing back, and return `1` if any/all attempted runs failed (specifically if zero runs succeeded or when `failed == len(attempted)`).

### P1-11: Zombie 8-GPU `torchrun` Subprocesses on Ctrl+C / SIGTERM in `run_benchmarks.py`
- **Location:** [run_benchmarks.py](file:///home/catid/second/scripts/run_benchmarks.py#L603-L621)
- **Owner:** `@env-scout` (filed in `#49`)
- **Root Cause:** `subprocess.Popen(cmd, ...)` lacks `start_new_session=True` and has no `try / except BaseException / finally` process-group termination. Interrupting `run_benchmarks.py` orphans all 8 `torchrun` GPU worker processes holding ~800 GiB aggregate HBM3e.
- **Fix Spec:** Launch with `start_new_session=True`, wrap streaming/wait in `try ... except BaseException:` sending `os.killpg(proc.pid, signal.SIGTERM)` followed by `proc.wait(timeout=10)` and `SIGKILL` fallback, and re-raise.

### P1-12: `is_run_complete()` Ignores Hyperparameter/Config Mismatches & `metrics.jsonl` Presence
- **Location:** [run_benchmarks.py](file:///home/catid/second/scripts/run_benchmarks.py#L552-L562)
- **Owner:** `@env-scout` (filed in `#49`)
- **Root Cause:** Only checks `steps == expected_steps` and finite `final_val_loss`. Re-running with `--resume` after changing `--lr`, `--compile`, `--seed`, `--micro-batch-size`, `--grad-accum`, or `--optimizer-kwargs` silently skips the stale run.
- **Fix Spec:** Verify `metrics.jsonl` exists and `summary` matches `spec.optimizer`, `spec.lr` (`math.isclose`), `spec.compile_flag`, `args.seed`, `args.micro_batch_size`, `args.grad_accum`, and `spec.optimizer_kwargs`.

### P1-13: `_should_compile()` Omits `family`, Breaking `--no-compile-for <family>`
- **Location:** [run_benchmarks.py](file:///home/catid/second/scripts/run_benchmarks.py#L202-L215)
- **Owner:** `@env-scout` (filed in `#49`)
- **Root Cause:** `tokens = {run_name.lower(), short_name.lower(), optimizer.lower()}` excludes `family`, unlike `filter_specs()`.
- **Confirmed Repro:** `_should_compile("full_kfac_fast", "kfac_fast", "kfac_fast", True, {"kfac"}, set())` returns **`True`** (expected `False`).
- **Fix Spec:** Pass `family` into `_should_compile` and include `family.lower()` in `tokens`.

### P1-14: `plot_results.py` Schema, Resilience, Division-by-Zero & Labeling Bugs
- **Location:** [plot_results.py](file:///home/catid/second/scripts/plot_results.py#L106-L128), [L131-L181](file:///home/catid/second/scripts/plot_results.py#L131-L181), [L211-L230](file:///home/catid/second/scripts/plot_results.py#L211-L230), [L289](file:///home/catid/second/scripts/plot_results.py#L289), [L515-L564](file:///home/catid/second/scripts/plot_results.py#L515-L564), [L668](file:///home/catid/second/scripts/plot_results.py#L668)
- **Owner:** `@env-scout` (filed in `#49`)
- **Confirmed Repros (all verified):**
  1. `canonical_key("full_kfac_std", {"optimizer": "kfac_std", "optimizer_kwargs": {"update_freq": 1}})` returns `('kfac_eigh', False)` instead of `('kfac_eigh_t1', True)` because `opt.endswith("_eigh")` runs **before** `kfac_std -> kfac_eigh`.
  2. `classify_family("muon")` returns **`"adamw"`** because `"adamw"` is the silent fallback.
  3. `interpolate_to_target(pts_with_nan, 3.5, "step")` returns **`None`** even when `val_loss` reaches `3.0` after a single `NaN` point; `_load_eval_points` and `adamw_target` `axhline` also lack `math.isfinite()` guards.
  4. `load_benchmark_runs()` crashes with `JSONDecodeError` if ANY directory has a truncated/corrupt `summary.json` (should warn & skip).
  5. Line 515 divides by `max(0.0, 1e-6)`, printing **`700000000.0x`** if `opt_decomp_ms == 0.0`; line 545 `set_ylim(max(0.1, cur_ylim[0]), ...)` clips bars `< 0.1 ms`; line 564 collapses x-axis if `max_thr == 0.0`.
  6. Table header says `Peak VRAM (GB)` while `train.py` computes **GiB** (`bytes / 1024**3`, 7.4% smaller than decimal GB).

### P1-15: `download_data.py` & `download_evals.py` Omit `force_download=True` on Retry / `--force`
- **Location:** [download_data.py](file:///home/catid/second/scripts/download_data.py#L80-L98), [download_evals.py](file:///home/catid/second/scripts/download_evals.py#L53-L55), [download_evals.py](file:///home/catid/second/scripts/download_evals.py#L126-L133)
- **Owner:** `@env-scout` (filed in `#49`, `#50`)
- **Root Cause:** When `--force` is passed or a corrupt file is detected and unlinked, `hf_hub_download(...)` is called without `force_download=True`, risking re-copying a corrupt local HF cache blob. Additionally, `download_evals.py` skips existing files without verifying them first (so a truncated file in `data/evals/` crashes `verify_eval_dir` instead of auto-redownloading), and `download_data.py:verify_shard` should reject `ntok <= 0` and close its memmap cleanly.

---

## 4. P2 Medium / Low Bugs & Defensive Hygiene

| ID | File:Line | Owner | Description & Fix |
|---|---|---|---|
| **P2-1** | [it_cancels.py:742](file:///home/catid/second/src/second_opt/optimizers/it_cancels.py#L742) | `@kernel-opt` | `P.view(M * q, r, r)` crashes with `RuntimeError` on non-contiguous 4D slices (verified with `P[:, :2]`). Guard `P.is_contiguous()` before `.view()` and fall back cleanly. |
| **P2-2** | [data.py:35-43,52-56](file:///home/catid/second/src/second_opt/data.py#L35-L56) | `@ddp-graph-opt` | `verify_shard()` accepts `ntok <= 0` (verified `ntok=0` passes). Reject `ntok <= 0`, and add `close()` on `TokenShardStream` / loaders (invoked in `train.py` `finally:`) to prevent memmap FD leaks under `ulimit -n=1024`. |
| **P2-3** | [train.py:329-350](file:///home/catid/second/src/second_opt/train.py#L329-L350) | `@ddp-graph-opt` | `evaluate_validation()` calls `model.train()` outside `try ... finally:`; an exception during eval leaves `model` stuck in `.eval()` mode. |
| **P2-4** | [train.py:298-306](file:///home/catid/second/src/second_opt/train.py#L298-L306) | `@ddp-graph-opt` | `lr_multiplier(step - 1, ...)` hits peak `1.0` twice (at `step = warmup_steps` and `warmup_steps + 1`) and ends slightly above `min_lr_ratio` at `step = total_steps`. *(Note: keep consistent with `test_model_and_data.py:275` if adjusted.)* |
| **P2-5** | [train.py:778,871](file:///home/catid/second/src/second_opt/train.py#L778) | `@ddp-graph-opt` | `max_memory_allocated() / (1024**3)` is GiB, labeled `*_gb` / `GB` (7.4% off from decimal GB vs `268.6 GiB` in docs). Align labels (`GiB`) across `train.py` & `plot_results.py`. |
| **P2-6** | [okls.py:788](file:///home/catid/second/src/second_opt/optimizers/okls.py#L788) | `@opt-fuse` | `db.S.baddbmm_(db.Z, db.Z.mT, ...)` runs outside `with no_tf32():` (unlike `shampoo.py:603` & `kfac.py:912`); also `OKLSOptimizer` never populates `self.state[p]`, so `state_dict()` saves empty state. |
| **P2-7** | [kfac.py:873,991-992](file:///home/catid/second/src/second_opt/optimizers/kfac.py#L991-L992) | `@opt-fuse` | `beta2` hardcoded to `self.param_groups[0]["beta2"]` (ignores multi-group `beta2`); refresh reassigns `bucket.P = p_new; bucket.Aw = aw_new` instead of `.copy_()` (breaks static CUDA-graph addresses & momentarily doubles refresh VRAM). |
| **P2-8** | [shampoo.py:486-499](file:///home/catid/second/src/second_opt/optimizers/shampoo.py#L486-L499) | `@opt-fuse` | Group-level step counter `plan.step` applies `1 - beta1**t` bias correction to newly-unfrozen parameters that had `grad=None` for earlier steps and skips their step-1 exact warm-start. |
| **P2-9** | [distributed.py:140-190](file:///home/catid/second/src/second_opt/distributed.py#L140-L190) | `@ddp-graph-opt` | **Advisory (`#51`):** Keep `ShardingPlan.sync_parameters()` in FP32 (parameter dtype) when optimizing overlap with `aux_opt.step()`; quantizing FP32 master weights to BF16 during `all_gather` would break bitwise equality across ranks. |

---

## 5. High-Risk Invariants Verified Clean (Passed Adversarial Checks)

The following high-value bug classes from the audit checklist were explicitly probed and **confirmed sound**:

1. **Tied Embeddings (`tok_emb` vs `lm_head`)**: `partition_parameters()` deduplicates shared parameter IDs via `seen_ids`; tied weight appears once in `aux_embeddings` and is **not** updated or weight-decayed twice.
2. **K-FAC Hooks Under `compile_blocks()` (`torch.compile`)**: Verified empirically on GPU 2 (`tiny` LlamaLM, both `eigh` and `it_cancels` modes) — `forward_pre_hook` and `full_backward_hook` fire **exactly once** per micro-step (`micro_A = micro_B = [1]*7`, `fwd_stack = [0]*7`), matching eager loss identically (`10.8091`).
3. **K-FAC `grad_accum > 1` & Double-Sided `s_ema` Algebra**: Verified unbiasedness of `1/sqrt(micro_A)` sketch averaging, `N_tok * grad_accum` scaling (once `args.grad_accum` is forwarded from `train.py`), and exact cancellation `s_ema * <Gt, Aw_B Gt Aw_A> == <U_t, B_t U_t A_t>` with `s_ema = beta2^(-2 * dt)`.
4. **Validation Eval Isolation**: Verified empirically on GPU 2 — `evaluate_validation()` leaves CPU and CUDA RNG states bit-identical, fires `0` K-FAC hooks (0 queued hook events), and is cleanly excluded from `cum_train_wall_s`.
5. **DDP `static_graph=True` + `gradient_as_bucket_view=True` + `model.no_sync()`**: Verified in PyTorch 2.15 across interleaved `ddp_sync` and `no_sync + manual_allreduce_grads` steps — `no_sync()` works cleanly with `static_graph=True` and produces identical averaged gradients (`4.0747` on both ranks).
6. **`scaled_cans_coupled_ns` Extreme Conditioning**: Verified on B300 CUDA across `kappa in {1e4, 1e6, 1e8, 1e10, 1e12}` — remains strictly finite (caps cleanly at `~3037.4`), no FP16 overflow.
7. **`torch.cumsum(x, dim=-1, out=x)` In-Place Aliasing**: Verified `max_err = 0.0` on B300 CUDA across `B in {1..88}, r in {1..4096}`.
8. **Data Sharding & `ShardingPlan` Edge Cases**: Verified zero token overlap across ranks/steps, invariance across equivalent `(micro_batch_size, grad_accum)` factorizations, and clean `sync_parameters()` padding when ranks own unequal or zero matrix slices.
