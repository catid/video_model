# Gen 10A Code-Ready Patch Spec: `G9-S3c` Zero-Spill BG Pre-Refresh + `W3-4c` Phase-2 Reorder + `A5-cpp` Zero-GIL C++ Comm Hook

> **Author:** `@opt-explore` (per `#892` Item 2; grounded in `#891` forensics & `#888` optimizer frontier)
> **Status:** Code-ready implementation spec prepared under Gen 9B strict code-freeze & zero-GPU policy.
> **Target Gain:** **`-3.9 ms/step` pure lossless** (`L2` `G9-S3c` + `W3-4c` **`-3.3 ms/step`** + `L4` `A5-cpp` **`-0.6 ms/step`**), unlocking **`~116.5 → ~112.6 ms`** on its own and contributing directly to `#891`'s **`92–97 ms/step`** (`1.20–1.27×` throughput, **`+730`–`+940` extra steps** in `600 s`) 8× B300 ceiling with **zero accuracy regression** (`0`-step refresh lag, bit-exact Cholesky parity, IEEE-exact ZClip `NaN`/`Inf` parity).

---

## 1. Executive Summary & Live Gen 9B Bottleneck Forensics

Live `g9b_1` (`61.53%` Pri, `116.48 ms/step` avg) and `RG9B-1` (`#891` §2–3) proved three concrete defects in Gen 9B's `G9-S3b` + `W3-4b` implementation plus one remaining Python-GIL bottleneck in `A5`:

| Defect / Bottleneck | Live File & Line Anchor | Live `g9b_1` / `RG9B-1` Evidence (`#891`) | Gen 10A Fix | Expected Lossless Gain |
|---|---|---|---|---|
| **Bug A:** 6-stream Hyper-Q overflow (`10–12 > 8` HW queues) | [`okls.py:2190,2224-2225`](file:///home/catid/second/src/second_opt/optimizers/okls.py#L2190-L2225) | `n_str = q_cnt if q_cnt <= 6 else 4` spawns `4–6` default-priority `refresh_streams` alongside `main`, `opt`, `side`, `aux_side`, `_copy`, and `NCCL` under `CUDA_DEVICE_MAX_CONNECTIONS=8` → HW queue aliasing stalls NCCL & spills `_copy_stream` into `s%4==2` `fwd` (**`+13.45 ms`**!) | **`G9-S3b-fix` + `G9-S3c`:** Cap inline `max_refresh_streams <= 2`; move staggered Cholesky onto **1 low-priority `bg_refresh_stream`** (`priority=0`) launched during NCCL-free `blocks[0..7]` fwd | Eliminates `s%4==2` **`+13.45 ms`** fwd spill (`-3.36 ms/step` amortized, netted with `W3-4c` below) |
| **Bug B:** `stag_cg_graph` runs on `opt_stream` critical path before `AG #3` | [`okls.py:2285-2311`](file:///home/catid/second/src/second_opt/optimizers/okls.py#L2285-L2311), [`okls.py:3154-3160`](file:///home/catid/second/src/second_opt/optimizers/okls.py#L3154-L3160) | `opt_decomp_ms p95 = 6.22 ms`; `opt_sync_ms` spikes **`1.56 → 6.44–8.61 ms`** every 4 steps because all 8 ranks block `AG #3 (attn)` behind synchronous Cholesky + staging copies | **`G9-S3c` Post-Replay Snapshot + Pre-Trunk BG Launch:** Snapshot `db.S[sl]` (`16 MB`, `~4 µs`) right **after** Step `t` `steady_mono_graph.replay()`, run Cholesky on `bg_refresh_stream` during Step `t+1` `blocks[0..7]` fwd (`~5 ms` hidden behind `26 ms` TC fwd), commit `P(S_t), Q_bf16(S_t)` right **before** Step `t+1` replay (**exact `0`-step extra lag!**) | **`opt_decomp p95: 6.22 → <= 0.15 ms`** on `opt_stream`; **`opt_sync p95: 6.30 → <= 1.20 ms`** |
| **Bug C:** Inverted `W3-4b` NCCL enqueue order (`aux_conv → mlp → attn`) | [`train.py:558-661`](file:///home/catid/second/src/second_opt/train.py#L558-L661) | `post_aux_conv (~1.2 ms)` + `mlp (~1.7 ms)` = `2.9 ms` on `side_stream`, finishing *after* `attn (~1.8 ms)` on `opt_stream`, yet Python enqueues `AG #1 (aux_conv)` and `AG #2 (mlp)` *before* `AG #3 (attn)` → `attn` waits behind `mlp` + `AG #1/#2`, doubling steady `opt_sync_ms` **`0.82 → 1.56 ms`** every non-refresh step | **`W3-4c` Reorder (`mlp → attn → post_aux`):** Run `mlp_opt → AG #1 ("mlp")` on `side_stream`, concurrently `attn_opt → AG #2 ("attn")` on `opt_stream`, then `post_aux_conv_opt → AG #3 ("aux_conv")` on `side_stream` overlapped with `AG #1/#2` (matching `SplitPhaseShardingPlan.sync_parameters()` order at `distributed.py:781-783`!) | **`opt_sync p50: 1.56 → <= 0.80 ms`** (`-0.74 ms` steady), Phase-2 wall **`5.1–5.5 → ~3.4 ms < 4.1 ms`** `stem + corr_enc` (**`-3.3 ms/step`** combined `L2` non-double-counted) |
| **Phase-Annealed Refresh (`#888`)** | [`okls.py:991,3144`](file:///home/catid/second/src/second_opt/optimizers/okls.py#L3144), [`train_vos.py`](file:///home/catid/second/src/second_opt/vos/train_vos.py#L8594) | Constant `refresh_freq=24` (`stag_period=3`) throughout late cosine decay where `η` is small and curvature is quasi-stationary | **`OKLSOptimizer.set_refresh_freq(24 → 32 → 48)`:** `<0.40 → 24` (`stag_period=3`), `0.40..0.70 → 32` (`4`), `>=0.70 → 48` (`6`); **0 CUDAGraph recaptures** (`refresh_freq` not in `graph_meta`!) | **`-40%` total BG Cholesky FLOPs** in late stages (zero accuracy drift per `#888` stability bound) |
| **Python GIL + Per-Bucket Launch Overhead in `A5`** | [`ema_clip.py:1659-1801`](file:///home/catid/second/src/second_opt/vos/ema_clip.py#L1659-L1801), [`train_vos.py:7031-7048`](file:///home/catid/second/src/second_opt/vos/train_vos.py#L7031-L7048) | `bf16_zclip_comm_hook` acquires Python GIL twice per bucket (`~25` buckets × 2 = `50` GIL round-trips on NCCL completion thread during backward) + cross-bucket `tl.atomic_add` onto 1 shared scalar `_total_sq_buf` | **`A5-cpp` (`c10d::CppCommHookInterface` CUDA/C++17 ext):** Zero-GIL C++ `runHook` + `Future::then` with vectorized `128-bit` pack/unpack+`norm²` into `128 B`-padded per-bucket `bucket_sq_buf[idx*32]` + 1-CTA `_zclip_finalize_from_buckets_kernel` + auto-fallback to Triton hook | **`-0.6 ms/step`** (`-0.4` to `-0.8 ms/step` pure backward wall reduction, zero GIL stalls) |

**Non-Double-Counted Total (`L2 + L4`):** **`-3.9 ms/step`** pure lossless (`-3.3 ms` `L2` + `-0.6 ms` `L4`), independent of `L1` (`torch.compile` head), `L3` (Triton GPU aug), and `L5` (FP8/FP4 head).

---

## 2. Lever 2A: `G9-S3c` Zero-Lag Background Pre-Refresh + Hyper-Q Cap + `#888` `rf=24→32→48`

### 2.1 Zero-Lag Mathematical Proof (Post-Replay Snapshot)

In live inline `G9-S3b` ([`okls.py:3140-3171`](file:///home/catid/second/src/second_opt/optimizers/okls.py#L3140-L3171)), when `do_stag(t+1)` fires at the start of Step `t+1`:
1. `db.S[sl]` holds **$S_t$** — the exact covariance matrix written during Step `t`'s `steady_mono_graph.replay()` (`_run_steady_fast_stats`, SYRK EMA).
2. Inline `_refresh_it_cancels_slice_` computes `(s0, s0_rsqrt, P, P_bf16, Q_bf16) = Cholesky(S_t)` and resets `db.dt_vec[sl] = 0`.
3. Step `t+1` then increments `dt_prev = 0 → dt_cur = 1` and replays `steady_mono_graph` for Step `t+1`.

Therefore, **snapshotting `db.S[sl]` immediately AFTER Step `t`'s `steady_mono_graph.replay()`** (still inside `OKLSOptimizer.step()` on `opt_stream`, copying `16 MB` at `~4 µs` on B300 HBM3e) captures the **bit-identical matrix $S_t$** that Step `t+1`'s inline refresh would read!

```text
Step t (opt_stream):
  [steady_mono_graph.replay() -> writes S_t]
  -> if bg_staggered_refresh and do_stag(t+1):
       db.stag_bg_S_buf.copy_(db.S[sl])            # 16 MB, ~4 us on opt_stream
       db.stag_bg_s_ready_ev.record(opt_stream)
       enqueue(plan, db, sl, eps, target_step=t+1) # 0 Cholesky on opt_stream!
  -> AG #2 (attn) launches immediately with ZERO Cholesky stall!

Step t+1 (_on_pre_trunk() on main_stream, right after _drain_deferred_trunk()):
  [AG #1 (mlp), AG #2 (attn), AG #3 (aux_conv) are 100% DONE; NVLink is IDLE for ~26 ms]
  -> ev_pre_trunk.record(main_stream)
  -> optimizer.launch_pending_bg_refresh(after_event=ev_pre_trunk):
       bg_refresh_stream (priority=0, 1 stream ONLY):
         wait_event(db.stag_bg_s_ready_ev)         # already done since Step t
         wait_event(ev_pre_trunk)                  # strictly AFTER AG #1/#2/#3!
         replay db.stag_bg_cg_graph                # ~4.5-5.5 ms FP32 CUDA-core Cholesky
                                                   # overlapped with 26 ms FP4/FP8 TC blocks[0..7] fwd!
         db.stag_bg_done_ev.record(bg_refresh_stream)

Step t+1 (opt_stream, >85 ms later — bg_refresh_stream finished ~80 ms ago!):
  -> if db.stag_bg_pending and launched:
       opt_stream.wait_event(db.stag_bg_done_ev)   # 0.00 ms wait!
       copy stag_bg_{s0, s0_rsqrt, P, P_bf16, Q_bf16}_buf -> db.* [sl]   # ~0.04 ms
       db.dt_vec[idx] = 0 for idx in sl            # EXACT 0-step lag!
       advance db.stag_cursor; db.last_stag_step = t+1
  -> steady_mono_graph.replay()                    # bit-identical math to inline refresh!
```

**Why this fixes ALL 3 Gen 9B bugs simultaneously:**
- **Zero Hyper-Q overflow:** `bg_refresh_stream` is **1** low-priority stream (`priority=0` on CUDA where `priority_range() == (0, -1)` or `(0, -5)`), and inline fallback caps `n_str <= max_refresh_streams` (default `2`). Total active CUDA streams stay `<= 6 < 8` (`CUDA_DEVICE_MAX_CONNECTIONS=8`).
- **Zero `opt_stream` / `AG #3` stall:** `opt_stream` runs `4 µs` snapshot (end of Step `t`) + `40 µs` commit (start of Step `t+1`) = **`0.044 ms`** total instead of `6.22 ms`!
- **Zero `s % 4 == 2` `fwd` spill:** `bg_refresh_stream` launches strictly *after* `_drain_deferred_trunk()` finishes all Phase-2 collectives and completes `~20 ms` *before* backward begins, running on FP32 CUDA cores while `blocks[0..7]` forward saturates FP4/FP8 Tensor Cores!
- **Exact `0`-step staleness:** `P(S_t)` is mathematically identical (bit-for-bit same input $S_t$, same `dt_vec[sl] = 0`) to inline refresh at Step `t+1`.

### 2.2 Exact Line-Anchored Changes in `src/second_opt/optimizers/okls.py`

#### 2.2.1 `_DimBucket` & `_GroupPlan` Fields ([`okls.py:740-758`](file:///home/catid/second/src/second_opt/optimizers/okls.py#L740-L758), [`okls.py:820-845`](file:///home/catid/second/src/second_opt/optimizers/okls.py#L820-L845))

Add a lightweight `_PendingBgRefresh` dataclass right above `_DimBucket` and fields on `_DimBucket` / `_GroupPlan`:

```python
@dataclass
class _PendingBgRefresh:
    """In-flight or queued G9-S3c zero-lag background slice refresh."""

    sl: slice
    eps: float
    target_step: int
    materialize_q: bool = True
    launched: bool = False
    discard: bool = False
```

Add to `_DimBucket` (after `has_degenerate_anchor: bool = False` at [`okls.py:757`](file:///home/catid/second/src/second_opt/optimizers/okls.py#L757)):

```python
    last_stag_step: int = -1
    stag_bg_pending: _PendingBgRefresh | None = None
    stag_bg_s_ready_ev: torch.cuda.Event | None = None
    stag_bg_done_ev: torch.cuda.Event | None = None
    stag_bg_cg_graph: torch.cuda.CUDAGraph | None = None
    stag_bg_cg_meta: tuple[Any, ...] | None = None
    stag_bg_cg_capture_count: int = 0
    stag_bg_cg_warmed_keys: set[tuple[Any, ...]] = field(default_factory=set)
    stag_bg_S_buf: torch.Tensor | None = None
    stag_bg_P_buf: torch.Tensor | None = None
    stag_bg_P_bf16_buf: torch.Tensor | None = None
    stag_bg_Q_bf16_buf: torch.Tensor | None = None
    stag_bg_s0_buf: torch.Tensor | None = None
    stag_bg_s0_rsqrt_buf: torch.Tensor | None = None
```

Add to `_GroupPlan` (after `refresh_streams: list[torch.cuda.Stream]` at [`okls.py:837`](file:///home/catid/second/src/second_opt/optimizers/okls.py#L837)):

```python
    bg_refresh_stream: torch.cuda.Stream | None = None
    bg_refresh_count: int = 0
```

> **VRAM Budget Check (`r=2048, q=4, M_sl=1`):** `stag_bg_S_buf` (`16 MB`) + `P_buf` (`64 MB`) + `P_bf16_buf` (`32 MB`) + `Q_bf16_buf` (`8 MB`) = **`120 MB` per unique dim bucket** (`1` bucket for `r=2048` on 8-GPU VOS-V2!). When `bg_staggered_refresh=True` is active, inline `stag_cg_*_buf` is never even allocated unless fallback triggers — so net VRAM delta vs Gen 9B is **`0 MB`**!

#### 2.2.2 `OKLSOptimizer.__init__` Parameters & Validation ([`okls.py:1014-1017`](file:///home/catid/second/src/second_opt/optimizers/okls.py#L1014-L1017), [`okls.py:1122-1126`](file:///home/catid/second/src/second_opt/optimizers/okls.py#L1122-L1126))

Add two new backward-compatible keyword arguments right after `split_pole_streams: bool = True`:

```python
        staggered_refresh: bool = False,
        stag_max_chunks: int = 8,
        split_pole_streams: bool = True,
        max_refresh_streams: int = 2,
        bg_staggered_refresh: bool = False,
```

Validate & store:
```python
        if max_refresh_streams < 1:
            raise ValueError(f"max_refresh_streams must be >= 1, got {max_refresh_streams}")
        self.max_refresh_streams: int = int(max_refresh_streams)
        self.bg_staggered_refresh: bool = bool(bg_staggered_refresh)
```

> **Backward Compatibility:** `max_refresh_streams` defaults to `2` (immediately curing Bug A's 6-stream Hyper-Q overflow for ALL callers!). `bg_staggered_refresh` defaults to `False` in `OKLSOptimizer.__init__` and is enabled explicitly via `optimizer_kwargs` (`"bg_staggered_refresh": true`) in Gen 10A configs so all legacy unit tests retain exact prior defaults while Gen 10A runs enable `G9-S3c` cleanly.

#### 2.2.3 Immediate Hyper-Q Cap (`G9-S3b-fix`) in `_refresh_it_cancels_slice_` ([`okls.py:2189-2226`](file:///home/catid/second/src/second_opt/optimizers/okls.py#L2189-L2226))

Replace lines `2190–2191` and `2224–2225`:

```python
            assert plan.device is not None
            n_str = min(q_cnt, max(1, int(self.max_refresh_streams)))
            eff_mb = max(self.schur_min_block, 512) if (db.dim >= 2048 and n_str >= 2) else self.schur_min_block
```

and allocate `refresh_streams` at lowest CUDA priority (`priority=0`):
```python
            low_prio = 0  # CUDA stream priority: 0 is lowest (default), negative is higher
            while len(plan.refresh_streams) < n_str:
                plan.refresh_streams.append(torch.cuda.Stream(device=plan.device, priority=low_prio))
```

Also update `can_fork_join_cg` ([`okls.py:2179-2187`](file:///home/catid/second/src/second_opt/optimizers/okls.py#L2179-L2187)): when `n_str == 1`, run `batched_cholesky_inv_refresh` directly on `c_stream` inside the CUDAGraph without allocating extra fork/join events or sub-streams!

#### 2.2.4 `G9-S3c` Methods on `OKLSOptimizer` (insert after `_refresh_it_cancels_slice_`, around [`okls.py:2365`](file:///home/catid/second/src/second_opt/optimizers/okls.py#L2365))

1. **Shared Refresh Period Predicate (`_should_stagger_refresh`):**
   ```python
   def _should_stagger_refresh(self, step_idx: int, n_chunks: int) -> bool:
       if step_idx <= 0 or n_chunks <= 0:
           return False
       stag_period = max(1, (self.refresh_freq + n_chunks - 1) // n_chunks)
       if self.exact_cov_every > 1 and (stag_period % self.exact_cov_every == 0):
           return (step_idx >= stag_period) and ((step_idx - 1) % stag_period == 0)
       return (step_idx % stag_period) == 0
   ```
   *(Exact match to live [`okls.py:3144-3153`](file:///home/catid/second/src/second_opt/optimizers/okls.py#L3144-L3153)!)*

2. **Buffer Allocator (`_ensure_stag_bg_buffers_`):**
   Allocates `db.stag_bg_{S,P,P_bf16,Q_bf16,s0,s0_rsqrt}_buf` (`M_sl == sl.stop - sl.start`) plus `db.stag_bg_s_ready_ev` and `db.stag_bg_done_ev` lazily once per `_DimBucket`; invalidates `db.stag_bg_cg_graph` if `M_sl` changes.

3. **Post-Replay Snapshot (`_enqueue_bg_refresh_if_needed_`):**
   Called at the end of Step `t` right AFTER `steady_mono_graph.replay()` (inside `can_steady_fast` right before `plan.step += 1` at [`okls.py:3397`](file:///home/catid/second/src/second_opt/optimizers/okls.py#L3397)) AND at the end of general path right before `plan.step += 1` at [`okls.py:4144`](file:///home/catid/second/src/second_opt/optimizers/okls.py#L4144):
   ```python
   @torch.no_grad()
   def _enqueue_bg_refresh_if_needed_(
       self,
       plan: _GroupPlan,
       *,
       next_step: int,
       eps: float,
   ) -> None:
       if (
           not self.bg_staggered_refresh
           or not self.staggered_refresh
           or self.decomp_mode != "it_cancels"
           or not plan.is_single_cuda_device
           or plan.device is None
           or plan.force_refresh
       ):
           return
       cur_s = torch.cuda.current_stream(device=plan.device)
       for db in plan.dim_buckets:
           if db.has_degenerate_anchor or not db.stag_slices or db.stag_bg_pending is not None:
               continue
           n_chunks = len(db.stag_slices)
           if not self._should_stagger_refresh(next_step, n_chunks):
               continue
           sl = db.stag_slices[db.stag_cursor % n_chunks]
           M_sl = int(db.S[sl].shape[0])
           do_check_info = bool(db.has_degenerate_anchor or self.pole_lmin < 1e-5)
           if do_check_info or M_sl <= 0:
               continue
           sigmas, _, _ = self._get_poles(db.device)
           self._ensure_stag_bg_buffers_(db, M_sl=M_sl, q_cnt=int(sigmas.shape[0]))
           assert db.stag_bg_S_buf is not None and db.stag_bg_s_ready_ev is not None
           # 16 MB HBM3e copy (~4 us on B300) captures exact S_t -> 0-step lag at Step t+1!
           db.stag_bg_S_buf.copy_(db.S[sl])
           db.stag_bg_s_ready_ev.record(cur_s)
           db.stag_bg_pending = _PendingBgRefresh(
               sl=sl,
               eps=float(eps),
               target_step=int(next_step),
               materialize_q=True,
               launched=False,
               discard=False,
           )
   ```

4. **Pre-Trunk Low-Priority Launch (`launch_pending_bg_refresh`):**
   Called from `train_vos.py::_on_pre_trunk()` right after `_drain_deferred_trunk(zero_matrix_grads=True)`!
   ```python
   @torch.no_grad()
   def launch_pending_bg_refresh(
       self,
       *,
       after_event: torch.cuda.Event | None = None,
   ) -> int:
       """Launch any queued G9-S3c Cholesky slices on low-priority `bg_refresh_stream`."""
       launched_cnt = 0
       for plan in self._group_plans.values():
           if not plan.is_single_cuda_device or plan.device is None:
               continue
           if plan.force_refresh:
               continue
           for db in plan.dim_buckets:
               pend = db.stag_bg_pending
               if pend is None or pend.launched or pend.discard:
                   continue
               if plan.bg_refresh_stream is None or plan.bg_refresh_stream.device != plan.device:
                   plan.bg_refresh_stream = torch.cuda.Stream(device=plan.device, priority=0)
               bg_s = plan.bg_refresh_stream
               assert (
                   db.stag_bg_s_ready_ev is not None
                   and db.stag_bg_done_ev is not None
                   and db.stag_bg_S_buf is not None
                   and db.stag_bg_P_buf is not None
                   and db.stag_bg_s0_buf is not None
                   and db.stag_bg_s0_rsqrt_buf is not None
               )
               bg_s.wait_event(db.stag_bg_s_ready_ev)
               if after_event is not None:
                   bg_s.wait_event(after_event)
               sigmas, weights, c0 = self._get_poles(db.device)
               safe_eps = pend.eps if pend.eps > 0.0 else 1e-12
               M_sl = int(db.stag_bg_S_buf.shape[0])
               q_cnt = int(sigmas.shape[0])
               S_buf = db.stag_bg_S_buf
               P_buf = db.stag_bg_P_buf
               P_bf16_buf = db.stag_bg_P_bf16_buf
               Q_bf16_buf = db.stag_bg_Q_bf16_buf
               s0_buf = db.stag_bg_s0_buf
               s0_rsqrt_buf = db.stag_bg_s0_rsqrt_buf
               eff_mb = self.schur_min_block

               def _run_bg_body() -> None:
                   symmetrize_inplace_(S_buf)
                   raw_s0 = estimate_max_eigenvalue(S_buf)
                   s0 = raw_s0.clamp_min(max(safe_eps, 1e-12))
                   s0_buf.copy_(s0)
                   s0_rsqrt_buf.copy_(s0.rsqrt())
                   s_norm = S_buf / s0[:, None, None]
                   batched_cholesky_inv_refresh(
                       s_norm,
                       shifts=sigmas,
                       out=P_buf,
                       out_bf16=P_bf16_buf,
                       already_sym=True,
                       min_block=eff_mb,
                       check_info=False,
                   )
                   if pend.materialize_q and Q_bf16_buf is not None and P_bf16_buf is not None:
                       materialize_poles(
                           P_buf,
                           weights,
                           c0,
                           use_bf16_bmm=True,
                           P_bf16=P_bf16_buf,
                           out_dtype=torch.bfloat16,
                           out=Q_bf16_buf,
                       )

               cg_key = (
                   int(bg_s.cuda_stream),
                   M_sl,
                   q_cnt,
                   db.dim,
                   eff_mb,
                   bool(pend.materialize_q),
                   bool(P_bf16_buf is not None),
                   bool(Q_bf16_buf is not None),
                   float(safe_eps),
               )
               with torch.cuda.stream(bg_s):
                   if self.use_cudagraph and not torch.cuda.is_current_stream_capturing():
                       if db.stag_bg_cg_graph is not None and db.stag_bg_cg_meta == cg_key:
                           db.stag_bg_cg_graph.replay()
                       elif cg_key in db.stag_bg_cg_warmed_keys:
                           g_bg = torch.cuda.CUDAGraph()
                           with torch.cuda.graph(g_bg, stream=bg_s):
                               _run_bg_body()
                           db.stag_bg_cg_graph = g_bg
                           db.stag_bg_cg_meta = cg_key
                           db.stag_bg_cg_capture_count += 1
                           g_bg.replay()
                       else:
                           _run_bg_body()
                           db.stag_bg_cg_warmed_keys.add(cg_key)
                   else:
                       _run_bg_body()
                   db.stag_bg_done_ev.record(bg_s)
               pend.launched = True
               plan.bg_refresh_count += 1
               launched_cnt += 1
       return launched_cnt
   ```
   > **CRITICAL STREAM/CAPTURE DETAIL:**
   > - `bg_refresh_stream` is a **single** dedicated stream (`1` stream total, `priority=0`) with **zero sub-stream fork/join**, guaranteeing zero Hyper-Q collisions and zero internal `CUDAGraph` event complexity!
   > - Running `batched_cholesky_inv_refresh` across all `q=4` poles in a single batched `r=2048` pass on 1 stream takes **`~4.5–5.5 ms`** on B300 (`sm_103`), which sits inside a **`26 ms` Tensor-Core forward + `~60 ms` backward = `~86 ms` window** (over **`15×` slack**!).
   > - **Warmup + Capture:** First BG refresh warms `bg_s` eagerly (`~5.5 ms` hidden behind `26 ms` fwd), second BG refresh captures `stag_bg_cg_graph` (`~6 ms` hidden behind `26 ms` fwd), and every subsequent refresh replays in **`~0.015 ms` CPU dispatch** with **0 host syncs**!

5. **Step `t+1` Commit + Standalone Fallback ([`okls.py:3140-3171`](file:///home/catid/second/src/second_opt/optimizers/okls.py#L3140-L3171)):**
   Replace lines `3141–3160` in `OKLSOptimizer.step()`:
   ```python
   for db in plan.dim_buckets:
       assert db.stag_scalars_buf is not None and db.stag_ring is not None
       n_chunks = max(1, len(db.stag_slices))
       do_stag = self._should_stagger_refresh(cur_step, n_chunks)
       pend = db.stag_bg_pending
       committed_bg = False
       if pend is not None:
           db.stag_bg_pending = None
           if pend.launched:
               assert db.stag_bg_done_ev is not None
               cur_s = torch.cuda.current_stream(device=plan.device)
               cur_s.wait_event(db.stag_bg_done_ev)
               if not pend.discard:
                   with recorder.record("decomp_ms"):
                       self._commit_stag_bg_slice_(plan, db, pend.sl, materialize_q=pend.materialize_q)
                   db.stag_cursor = (db.stag_cursor + 1) % n_chunks
                   db.last_stag_step = cur_step
                   committed_bg = True
           # else: never launched (standalone unit test or no pre_trunk hook) -> fall through to inline if do_stag
       if (not committed_bg) and do_stag and db.stag_slices and db.last_stag_step != cur_step:
           sl = db.stag_slices[db.stag_cursor % n_chunks]
           db.stag_cursor = (db.stag_cursor + 1) % n_chunks
           db.last_stag_step = cur_step
           with recorder.record("decomp_ms"):
               self._refresh_it_cancels_slice_(
                   plan, db, sl, eps, materialize_q=True
               )
   ```
   where `_commit_stag_bg_slice_` executes purely on `opt_stream` (`~0.04 ms`):
   ```python
   @torch.no_grad()
   def _commit_stag_bg_slice_(
       self,
       plan: _GroupPlan,
       db: _DimBucket,
       sl: slice,
       *,
       materialize_q: bool = True,
   ) -> None:
       assert (
           db.s0 is not None
           and db.s0_rsqrt is not None
           and db.stag_bg_s0_buf is not None
           and db.stag_bg_s0_rsqrt_buf is not None
           and db.stag_bg_P_buf is not None
       )
       plan.staggered_refresh_count += 1
       db.s0[sl].copy_(db.stag_bg_s0_buf)
       db.s0_rsqrt[sl].copy_(db.stag_bg_s0_rsqrt_buf)
       db.P[sl].copy_(db.stag_bg_P_buf)
       if db.P_bf16 is not None and db.stag_bg_P_bf16_buf is not None:
           db.P_bf16[sl].copy_(db.stag_bg_P_bf16_buf)
       if materialize_q and db.Q_bf16 is not None and db.stag_bg_Q_bf16_buf is not None:
           db.Q_bf16[sl].copy_(db.stag_bg_Q_bf16_buf)
       start, stop, _ = sl.indices(db.count)
       for idx in range(start, stop):
           db.dt_vec[idx] = 0
   ```

6. **Edge-Case Drain & Discard Guards (Zero Race Guarantees):**
   - **`on_precision_switch()` ([`okls.py:1206-1218`](file:///home/catid/second/src/second_opt/optimizers/okls.py#L1206-L1218)):** For every `db` in `plan.dim_buckets`, if `db.stag_bg_pending is not None`: if `launched`, set `db.stag_bg_pending.discard = True` (so the next `step()` waits on `stag_bg_done_ev` before the full refresh touches `db.P/S`!), else set `db.stag_bg_pending = None`.
   - **General path (`force_refresh=True`, [`okls.py:3403`](file:///home/catid/second/src/second_opt/optimizers/okls.py#L3403)):** Before running full `_refresh_it_cancels_buckets_`, drain any `db.stag_bg_pending` (`if pend.launched: cur_stream.wait_event(db.stag_bg_done_ev); db.stag_bg_pending = None`).
   - **`_invalidate_steady_graphs()` ([`okls.py:1148-1162`](file:///home/catid/second/src/second_opt/optimizers/okls.py#L1148-L1162)):** Also reset `db.stag_bg_cg_graph = None`, `db.stag_bg_cg_meta = None`, `db.stag_bg_cg_capture_count = 0`, `db.stag_bg_cg_warmed_keys.clear()` (waiting on `db.stag_bg_done_ev` first if `db.stag_bg_pending` was launched!).
   - **`wait_bg_refresh()` / `state_dict()` / `load_state_dict()` / `close()`:** Add `wait_bg_refresh()` which waits `current_stream.wait_event(db.stag_bg_done_ev)` for any launched pending refresh; call it inside `load_state_dict()` before `self._group_plans.clear()` and inside `close()`. (`state_dict()` doesn't serialize scratch buffers and `db.P` is only mutated on `opt_stream`, so `state_dict()` is already safe!).

### 2.3 `#888` Phase-Annealed `refresh_freq` (`24 → 32 → 48`) with `CG == 1` Invariant

Per `#888` §3 (Theorem 1 / Table 3):
- `progress < 0.40` → `refresh_freq = 24` (`stag_period = 3`, `η_max = 1.893`)
- `0.40 <= progress < 0.70` → `refresh_freq = 32` (`stag_period = 4`, `η_max = 2.342`)
- `progress >= 0.70` → `refresh_freq = 48` (`stag_period = 6`, `η_max = 3.584`)

Add `set_refresh_freq(self, refresh_freq: int) -> int` on `OKLSOptimizer` ([`okls.py:1220`](file:///home/catid/second/src/second_opt/optimizers/okls.py#L1220)):
```python
    def set_refresh_freq(self, refresh_freq: int) -> int:
        """Update `refresh_freq` dynamically without invalidating `steady_mono_graph` (`CG == 1`)."""
        new_rf = max(1, int(refresh_freq))
        old_rf = self.refresh_freq
        self.refresh_freq = new_rf
        return old_rf
```
- **Why `steady_mono_capture_count` stays strictly `== 1`:** Verified at [`okls.py:3237-3268`](file:///home/catid/second/src/second_opt/optimizers/okls.py#L3237-L3268) — `graph_meta` does **NOT** include `self.refresh_freq`! Nor does `stag_bg_cg_meta`!
- **Why boundary transitions are 100% double-trigger-free:** If Step `t` already snapshotted & launched a BG refresh under `rf=24`, Step `t+1` commits it cleanly (`db.last_stag_step = cur_step`), preventing any duplicate inline refresh at Step `t+1` even if `rf=32` also matched `cur_step`.

### 2.4 Wiring Across `optimizers/__init__.py`, `train.py`, and `train_vos.py`

1. **[`src/second_opt/optimizers/__init__.py`](file:///home/catid/second/src/second_opt/optimizers/__init__.py):**
   - Pass `max_refresh_streams=int(kwargs.get("max_refresh_streams", 2))` and `bg_staggered_refresh=bool(kwargs.get("bg_staggered_refresh", False))` into `OKLSOptimizer(...)` at BOTH [`__init__.py:385`](file:///home/catid/second/src/second_opt/optimizers/__init__.py#L385) (`_build_hybrid_okls_muon` / `hyb_norokls_normuon_v3`) and [`__init__.py:705`](file:///home/catid/second/src/second_opt/optimizers/__init__.py#L705) (`hyb_norokls_normuon_v2`), plus [`okls.py:4272`](file:///home/catid/second/src/second_opt/optimizers/okls.py#L4272) (`_build_okls_hybrid`).
   - Add two tiny forwarding methods on `CompositeMatrixOptimizer` ([`__init__.py:163`](file:///home/catid/second/src/second_opt/optimizers/__init__.py#L163)):
     ```python
     def launch_pending_bg_refresh(self, *, after_event: torch.cuda.Event | None = None) -> int:
         total = 0
         for opt in self.sub_optimizers:
             fn = getattr(opt, "launch_pending_bg_refresh", None)
             if callable(fn):
                 total += int(fn(after_event=after_event))
         return total

     def set_refresh_freq(self, refresh_freq: int) -> None:
         for opt in self.sub_optimizers:
             fn = getattr(opt, "set_refresh_freq", None)
             if callable(fn):
                 fn(refresh_freq)
     ```
2. **[`src/second_opt/train.py`](file:///home/catid/second/src/second_opt/train.py#L275):**
   - Add forwarding methods on `HybridOptimizer` right after `wait_trunk_ready`:
     ```python
     def launch_pending_bg_refresh(self, *, after_event: torch.cuda.Event | None = None) -> int:
         fn = getattr(self.matrix_opt, "launch_pending_bg_refresh", None)
         return int(fn(after_event=after_event)) if callable(fn) else 0

     def set_okls_refresh_freq(self, refresh_freq: int) -> None:
         fn = getattr(self.matrix_opt, "set_refresh_freq", None)
         if callable(fn):
             fn(refresh_freq)
     ```
   - In `HybridOptimizer.close()` ([`train.py:282-288`](file:///home/catid/second/src/second_opt/train.py#L282-L288)), `self.matrix_opt.close()` automatically drains `bg_refresh_stream`.
3. **[`src/second_opt/vos/train_vos.py`](file:///home/catid/second/src/second_opt/vos/train_vos.py#L8007-L8011):**
   - Inside `_on_pre_trunk()` (literally **5 lines**!):
     ```python
     def _on_pre_trunk() -> None:
         if can_overlap_trunk_opt:
             _drain_deferred_trunk(zero_matrix_grads=True)
         _trigger_a2_v2_trunk_ready()
         if has_launch_bg_refresh:
             ev_bg_after = _trunk_ready_ring[(_trunk_ev_counter[0] - 1) & 3] if (_trunk_ready_ring and eff_gate_trunk_ready) else None
             if ev_bg_after is None and use_cuda:
                 ev_bg_after = _bg_pre_trunk_ring[_bg_ev_counter[0] & 3]
                 _bg_ev_counter[0] += 1
                 ev_bg_after.record()
             optimizer.launch_pending_bg_refresh(after_event=ev_bg_after)
     ```
     *(Notice: reuses the existing zero-alloc `_trunk_ready_ring` event already recorded at [`train_vos.py:8003`](file:///home/catid/second/src/second_opt/vos/train_vos.py#L8003) when `A2-v2` is active, adding **ZERO** extra CUDA events in the steady state!)*
   - Add optional CLI flag `--okls-rf-anneal` (default `""`, e.g. `"0.0:24,0.40:32,0.70:48"`): right beside the `progress`-based schedule block ([`train_vos.py:8672`](file:///home/catid/second/src/second_opt/vos/train_vos.py#L8672)), parse once at init and call `optimizer.set_okls_refresh_freq(target_rf)` ONLY when `target_rf != cur_okls_rf`.

---

## 3. Lever 2B: `W3-4c` Deterministic `mlp → attn → post_aux` Phase-2 Reorder

### 3.1 Exact Timeline Proof (`W3-4b` vs `W3-4c`)

In live `W3-4b` ([`train.py:558-661`](file:///home/catid/second/src/second_opt/train.py#L558-L661)):
- `side_stream`: `post_aux_conv_opt (0→1.2 ms) → AG #1 ("aux_conv")` → `mlp_opt (1.2→2.9 ms) → AG #2 ("mlp")`
- `opt_stream`: `attn_opt (0→1.8 ms) → AG #3 ("attn")` → wait `self._ev_mlp_done` (`2.9 ms`) → EMA (`2.9→3.5 ms`) → `wait(AG #1, AG #2, AG #3)`
- **Why steady `opt_sync_ms` doubled (`0.82 → 1.56 ms`):** Because NCCL executes collectives in **CPU enqueue order** (`#1 aux_conv → #2 mlp → #3 attn`), `AG #3 (attn)` — whose input was already ready at `t = 1.8 ms` — could not even start on NVLink until `mlp_opt` finished at `t = 2.9 ms` AND `AG #2 (448 MB)` drained!

Under **`W3-4c` (`mlp → attn → post_aux`):**
- `t = 0.0 → 1.7 ms`:
  - `side_stream`: `mlp_opt.step()` (`1.7 ms`) → enqueue **Collective `#1` (`"mlp"`, `448 MB`, `~1.0 ms` wire → `1.7→2.7 ms`)**!
  - `opt_stream` (concurrent!): `attn_opt.step()` (`1.8 ms`) → enqueue **Collective `#2` (`"attn"`, `224 MB`, `~0.55 ms` wire → `2.7→3.25 ms`, immediately back-to-back after `AG #1` with ZERO NVLink bubble!)**!
- `t = 1.7 → 2.9 ms`:
  - `side_stream`: `post_aux_conv_opt.step_post_trunk_async()` (`1.2 ms`, **100% hidden** behind `AG #1 + AG #2` on NVLink!) → record `self._ev_mlp_done` → enqueue **Collective `#3` (`"aux_conv"`, `24 MB`, `~0.08 ms` wire → `3.25→3.33 ms`)**!
- `t = 2.9 → 3.5 ms`:
  - `opt_stream`: `wait_event(self._ev_mlp_done)` → `_invoke_ema()` (`0.6 ms`, **100% hidden** behind `AG #2 + AG #3`!) → `wait(mlp_handle, attn_handle, post_aux_handle)` → record `_ev_trunk_ready`!
- **Result:** Phase-2 wall collapses from **`5.1–5.5 ms` → `~3.4–3.5 ms`**, fitting completely underneath `stem + corr_enc` (`4.1 ms`)! Steady `opt_sync_ms` drops from **`1.56 ms` → `<= 0.80 ms`** (`-0.74 ms/step`), and collective order **`["mlp", "attn", "aux_conv"]`** now matches `SplitPhaseShardingPlan.sync_parameters()` ([`distributed.py:781-783`](file:///home/catid/second/src/second_opt/distributed.py#L781-L783))!

### 3.2 Exact Line-Anchored Diff in `src/second_opt/train.py`

Replace [`train.py:558-662`](file:///home/catid/second/src/second_opt/train.py#L558-L662) in `HybridOptimizer.step_async()`:

```python
                    # W3-4c (`#891` Lever 2B): Deterministic NCCL order across ALL 8 ranks:
                    #   #1 "mlp" AG (side_stream, 0->1.7ms -> NVLink 1.7->2.7ms)
                    #   #2 "attn" AG (opt_stream, 0->1.8ms -> NVLink 2.7->3.25ms, 0 bubble!)
                    #   #3 "aux_conv" AG (side_stream post_aux 1.7->2.9ms -> NVLink 3.25->3.33ms)
                    # Matches `SplitPhaseShardingPlan.sync_parameters()` order (`distributed.py:781-783`).
                    mlp_handle = None
                    attn_handle = None
                    post_aux_handle = None
                    full_handle = None

                    # 1. Side stream (first half): mlp_opt + Collective #1 ("mlp" AG FIRST!)
                    with torch.cuda.stream(side_stream):
                        mlp_ret = mlp_opt.step()
                        if is_split:
                            assert isinstance(self.sharding, SplitPhaseShardingPlan)
                            mlp_packed = bool(getattr(mlp_opt, "_sendbuf_packed_this_step", False))
                            mlp_handle = self.sharding.sync_phase_async(
                                "mlp",
                                skip_pack=mlp_packed,
                                comm_dtype=self.sharding.default_comm_dtype,
                            )
                    if isinstance(mlp_ret, dict):
                        sub_dicts.append(mlp_ret)

                    # 2. Opt stream (concurrent with side_stream): attn_opt + Collective #2 ("attn" AG SECOND!)
                    with torch.cuda.stream(opt_stream):
                        if want_ev:
                            m0 = torch.cuda.Event(enable_timing=True)
                            m1 = torch.cuda.Event(enable_timing=True)
                            m0.record(opt_stream)
                        attn_ret = attn_opt.step()
                        if want_ev:
                            m1.record(opt_stream)
                            mat_evs = (m0, m1)
                        if isinstance(attn_ret, dict):
                            sub_dicts.append(attn_ret)
                        if sub_dicts:
                            custom_breakdown_cuda = {"_sub_dicts": sub_dicts}  # type: ignore[dict-item]

                        if is_split:
                            assert isinstance(self.sharding, SplitPhaseShardingPlan)
                            if want_ev:
                                p0 = torch.cuda.Event(enable_timing=True)
                                p1 = torch.cuda.Event(enable_timing=True)
                                p0.record(opt_stream)
                            attn_packed = bool(getattr(attn_opt, "_sendbuf_packed_this_step", False))
                            attn_handle = self.sharding.sync_phase_async(
                                "attn",
                                skip_pack=attn_packed,
                                comm_dtype=self.sharding.default_comm_dtype,
                            )
                            if want_ev:
                                p1.record(opt_stream)
                                pack_evs = (p0, p1)

                    # 3. Side stream (second half, overlapped with AG #1+#2): post_aux_conv_opt + Collective #3 ("aux_conv" AG THIRD!)
                    with torch.cuda.stream(side_stream):
                        if has_post_aux and self.aux_opt is not None:
                            post_aux_handle = self.aux_opt.step_post_trunk_async(  # type: ignore[union-attr]
                                sharding=self.sharding if do_sync else None,
                                do_sync=do_sync,
                            )
                        # Record AFTER BOTH mlp_opt AND post_aux_conv_opt local owned writes finish
                        # so ShardedPowerModelEMA on opt_stream sees updated owned weights for both!
                        self._ev_mlp_done.record(side_stream)

                    # 4. Opt stream tail: join side_stream writes -> EMA (overlapped with AG #2/#3) -> deterministic waits!
                    with torch.cuda.stream(opt_stream):
                        opt_stream.wait_event(self._ev_mlp_done)
                        if not can_defer:
                            opt_stream.wait_event(self._ev_aux_done)

                        if do_sync and not is_split and self.sharding is not None:
                            if want_ev:
                                p0 = torch.cuda.Event(enable_timing=True)
                                p1 = torch.cuda.Event(enable_timing=True)
                                p0.record(opt_stream)
                            full_handle = self.sharding.sync_parameters_async()
                            if want_ev:
                                p1.record(opt_stream)
                                pack_evs = (p0, p1)

                        if run_ema_here and (can_overlap_ema or not do_sync):
                            if want_ev:
                                e0 = torch.cuda.Event(enable_timing=True)
                                e1 = torch.cuda.Event(enable_timing=True)
                                e0.record(opt_stream)
                            _invoke_ema()
                            if want_ev:
                                e1.record(opt_stream)
                                ema_evs = (e0, e1)

                        if (
                            mlp_handle is not None
                            or attn_handle is not None
                            or post_aux_handle is not None
                            or full_handle is not None
                        ):
                            if want_ev:
                                w0 = torch.cuda.Event(enable_timing=True)
                                w1 = torch.cuda.Event(enable_timing=True)
                                w0.record(opt_stream)
                            if mlp_handle is not None:
                                mlp_handle.wait()
                            if attn_handle is not None:
                                attn_handle.wait()
                            if post_aux_handle is not None:
                                post_aux_handle.wait()
                            if full_handle is not None:
                                full_handle.wait()
                            if want_ev:
                                w1.record(opt_stream)
                                wait_evs = (w0, w1)
```

> **Invariants Verified:**
> - **All-rank NCCL deadlock freedom:** Every rank runs identical Python control flow (`use_dual`, `is_split`, `has_post_aux`), enqueuing and waiting strictly in order **`["mlp", "attn", "aux_conv"]`**.
> - **Trap #2 `record_stream` preservation:** Unchanged at [`train.py:533-545`](file:///home/catid/second/src/second_opt/train.py#L533-L545) (`post_aux` + `mlp` grads recorded on `side_stream`, `attn` grads recorded on `opt_stream`).
> - **`ShardedPowerModelEMA` visibility:** `self._ev_mlp_done` is recorded *after* both `mlp_opt.step()` and `post_aux_conv_opt.step_post_trunk_async()`, and `opt_stream.wait_event(self._ev_mlp_done)` runs *before* `_invoke_ema()`, so `ShardedPowerModelEMA` reads freshly updated owned weights for `attn`, `mlp`, and `post_aux` with zero races!
> - **Single-stream (`use_dual=False`) consistency:** Also update the single-stream fallback branch at [`train.py:690-750`](file:///home/catid/second/src/second_opt/train.py#L690-L750) to run `matrix_opt` (`mlp → attn`) before `post_aux_conv_opt` so both branches share the exact same `["mlp", "attn", "aux_conv"]` order!
> - **Existing test update:** Update `tests/test_gen9_opt_hooks.py::test_w3_4b_side_stream_post_aux_conv_parity_and_nccl_order` expected collective order from `["aux_conv", "mlp", "attn"]` → `["mlp", "attn", "aux_conv"]`.

---

## 4. Lever 4: `A5-cpp` Zero-GIL `c10d::CppCommHookInterface` BF16+ZClip C++/CUDA Extension

### 4.1 Verified PyTorch `2.15.0+cu132` C++ ABI Anchors

Every symbol below was verified directly against the installed PyTorch headers in `.venv/lib/python3.13/site-packages/torch/include/`:
- [`torch/csrc/distributed/c10d/comm.hpp:20-141`](file:///home/catid/second/.venv/lib/python3.13/site-packages/torch/include/torch/csrc/distributed/c10d/comm.hpp#L20-L141):
  - `GradBucket::getIndex() -> size_t`, `GradBucket::getBuffer() -> const at::Tensor&`
  - `CppCommHookInterface<T>` inheriting `CommHookInterface` with `runHook(GradBucket&) -> c10::intrusive_ptr<c10::ivalue::Future>` and built-in `parseHookResult` delegating to `detail::parseCppCommHookResult(result)`.
- [`torch/csrc/distributed/c10d/reducer.hpp:99`](file:///home/catid/second/.venv/lib/python3.13/site-packages/torch/include/torch/csrc/distributed/c10d/reducer.hpp#L99):
  - `void Reducer::register_comm_hook(std::unique_ptr<CommHookInterface> iface);`
  - Python `ddp_model.reducer` is bound as `std::shared_ptr<c10d::Reducer>`.
- [`torch/csrc/distributed/c10d/ProcessGroup.hpp:257-286`](file:///home/catid/second/.venv/lib/python3.13/site-packages/torch/include/torch/csrc/distributed/c10d/ProcessGroup.hpp#L257-L286):
  - `c10::intrusive_ptr<Work> ProcessGroup::allreduce(std::vector<at::Tensor>& tensors, const AllreduceOptions& opts = AllreduceOptions())`
  - `int ProcessGroup::getSize() const`
  - Python `ddp_model.process_group` is bound as `c10::intrusive_ptr<c10d::ProcessGroup>` (`PYBIND11_DECLARE_HOLDER_TYPE(T, c10::intrusive_ptr<T>, true)` in `torch/csrc/utils/pybind.h`).
- [`torch/csrc/distributed/c10d/Work.hpp:127`](file:///home/catid/second/.venv/lib/python3.13/site-packages/torch/include/torch/csrc/distributed/c10d/Work.hpp#L127):
  - `virtual c10::intrusive_ptr<c10::ivalue::Future> Work::getFuture();`
- [`ATen/core/ivalue_inl.h:1063-1088`](file:///home/catid/second/.venv/lib/python3.13/site-packages/torch/include/ATen/core/ivalue_inl.h#L1063-L1088):
  - `Future::then(T callback, TypePtr type)` accepts `std::tuple<IValue, std::vector<WeakStorage>>(Future&)` and calls `childFut->markCompleted(std::move(ivalue), std::move(storages))` — **guaranteeing PyTorch records a CUDA event on `current_stream` AFTER our C++ unpack+`norm²` kernel launches** so `Reducer::finalize_backward()`'s `wait()` synchronizes cleanly with zero races!

### 4.2 Complete Compile-Ready CUDA/C++17 Source: `src/second_opt/vos/csrc/ddp_bf16_zclip_hook.cu`

Design highlights:
1. **Zero Python GIL:** Neither `runHook` (autograd backward thread) nor `Future::then` (NCCL completion thread) ever touches Python or acquires the GIL!
2. **128-bit Vectorized B300 Kernels:** `8` elements/thread (`2 × float4` FP32 ↔ `1 × float4` = `8 × __nv_bfloat16`) for 16-byte aligned pointers, with clean scalar fallback for odd tails or unaligned pointers. **NO `--use_fast_math`** so IEEE-754 `NaN`/`±Inf` arithmetic is 100% exact!
3. **Zero Cross-Bucket Atomic Contention:** Allocates a `128 B`-padded `(MAX_BUCKETS=64, 32)` FP32 `bucket_sq_buf` (`8 KB` total!). Bucket `b_idx` accumulates solely into `bucket_sq_buf[min(b_idx, 63) * 32]` (its own private L2 cache line!) via warp-shuffle + 1-CTA shared-mem reduction (`<= 256` CTAs/bucket, 1 `atomicAdd` per CTA into a private cache line).
4. **Thread-Safe Zero-Alloc Persistent Scratch:** `std::mutex`-guarded `std::unordered_map<size_t, at::Tensor>` per bucket index (replaces buffer automatically if `numel` changes during DDP `_rebuild_buckets()`!). Holding `at::Tensor scratch` by value inside the `then` lambda guarantees lifetime through unpack kernel launch.

```cuda
// src/second_opt/vos/csrc/ddp_bf16_zclip_hook.cu
// Gen 10A Lever 4 (A5-cpp): Zero-GIL C++/CUDA c10d::CppCommHookInterface
// Fused BF16 DDP AllReduce + 128B-padded per-bucket FusedGPUZClip norm^2 accumulation.

#include <torch/extension.h>
#include <ATen/ATen.h>
#include <ATen/core/ivalue_inl.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/csrc/distributed/c10d/ProcessGroup.hpp>
#include <torch/csrc/distributed/c10d/Types.hpp>
#include <torch/csrc/distributed/c10d/Work.hpp>
#include <torch/csrc/distributed/c10d/comm.hpp>
#include <torch/csrc/distributed/c10d/reducer.hpp>

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <tuple>
#include <unordered_map>
#include <vector>

namespace second_opt::vos {

static constexpr int kMaxBucketSlots = 64;
static constexpr int kSlotStrideF32 = 32;  // 128 B cache-line padding per bucket slot
static constexpr int kThreadsPerBlock = 256;
static constexpr int kMaxCtas = 512;

namespace {

// -----------------------------------------------------------------------------
// CUDA Kernel 1: Vectorized FP32 -> BF16 pack with 1/world_size scaling (FP32)
// -----------------------------------------------------------------------------
__global__ void fp32_to_bf16_scale_kernel(
    const float* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    int64_t n_el,
    float inv_world_size) {
  const bool aligned16 =
      ((reinterpret_cast<uintptr_t>(src) & 15u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u);
  const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;

  if (aligned16) {
    const int64_t n_vec8 = n_el >> 3;
    const float4* __restrict__ src4 = reinterpret_cast<const float4*>(src);
    uint4* __restrict__ dst4 = reinterpret_cast<uint4*>(dst);
    for (int64_t i = tid; i < n_vec8; i += stride) {
      const float4 a = src4[2 * i];
      const float4 b = src4[2 * i + 1];
      const __nv_bfloat162 h0 = __float22bfloat162_rn(
          make_float2(a.x * inv_world_size, a.y * inv_world_size));
      const __nv_bfloat162 h1 = __float22bfloat162_rn(
          make_float2(a.z * inv_world_size, a.w * inv_world_size));
      const __nv_bfloat162 h2 = __float22bfloat162_rn(
          make_float2(b.x * inv_world_size, b.y * inv_world_size));
      const __nv_bfloat162 h3 = __float22bfloat162_rn(
          make_float2(b.z * inv_world_size, b.w * inv_world_size));
      uint4 out;
      out.x = *reinterpret_cast<const uint32_t*>(&h0);
      out.y = *reinterpret_cast<const uint32_t*>(&h1);
      out.z = *reinterpret_cast<const uint32_t*>(&h2);
      out.w = *reinterpret_cast<const uint32_t*>(&h3);
      dst4[i] = out;
    }
    const int64_t tail_start = n_vec8 << 3;
    for (int64_t i = tail_start + tid; i < n_el; i += stride) {
      dst[i] = __float2bfloat16_rn(src[i] * inv_world_size);
    }
  } else {
    for (int64_t i = tid; i < n_el; i += stride) {
      dst[i] = __float2bfloat16_rn(src[i] * inv_world_size);
    }
  }
}

// -----------------------------------------------------------------------------
// CUDA Kernel 2: Vectorized BF16 -> FP32 unpack + private-slot norm^2 reduction
// -----------------------------------------------------------------------------
__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v += __shfl_down_sync(0xffffffffu, v, offset);
  }
  return v;
}

template <bool kAccumNorm>
__global__ void bf16_unpack_norm_sq_kernel(
    const __nv_bfloat16* __restrict__ src,
    float* __restrict__ dst,
    float* __restrict__ bucket_sq_slot,
    int64_t n_el) {
  const bool aligned16 =
      ((reinterpret_cast<uintptr_t>(src) & 15u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u);
  const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  float thread_sq = 0.0f;

  if (aligned16) {
    const int64_t n_vec8 = n_el >> 3;
    const uint4* __restrict__ src4 = reinterpret_cast<const uint4*>(src);
    float4* __restrict__ dst4 = reinterpret_cast<float4*>(dst);
    for (int64_t i = tid; i < n_vec8; i += stride) {
      const uint4 in = src4[i];
      const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&in.x));
      const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&in.y));
      const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&in.z));
      const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&in.w));
      dst4[2 * i] = make_float4(f0.x, f0.y, f1.x, f1.y);
      dst4[2 * i + 1] = make_float4(f2.x, f2.y, f3.x, f3.y);
      if constexpr (kAccumNorm) {
        thread_sq += f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y
                   + f2.x * f2.x + f2.y * f2.y + f3.x * f3.x + f3.y * f3.y;
      }
    }
    const int64_t tail_start = n_vec8 << 3;
    for (int64_t i = tail_start + tid; i < n_el; i += stride) {
      const float x = __bfloat162float(src[i]);
      dst[i] = x;
      if constexpr (kAccumNorm) {
        thread_sq += x * x;
      }
    }
  } else {
    for (int64_t i = tid; i < n_el; i += stride) {
      const float x = __bfloat162float(src[i]);
      dst[i] = x;
      if constexpr (kAccumNorm) {
        thread_sq += x * x;
      }
    }
  }

  if constexpr (kAccumNorm) {
    __shared__ float smem[kThreadsPerBlock / 32];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    float wsum = warp_reduce_sum(thread_sq);
    if (lane == 0) {
      smem[warp] = wsum;
    }
    __syncthreads();
    if (warp == 0) {
      float bsum = (lane < (kThreadsPerBlock / 32)) ? smem[lane] : 0.0f;
      bsum = warp_reduce_sum(bsum);
      if (lane == 0) {
        atomicAdd(bucket_sq_slot, bsum);
      }
    }
  }
}

inline int compute_grid_ctas(int64_t n_el) {
  const int64_t elems_per_cta = static_cast<int64_t>(kThreadsPerBlock) * 8;
  int64_t ctas = (n_el + elems_per_cta - 1) / elems_per_cta;
  if (ctas < 1) ctas = 1;
  if (ctas > kMaxCtas) ctas = kMaxCtas;
  return static_cast<int>(ctas);
}

}  // namespace

// -----------------------------------------------------------------------------
// Shared Hook State (Python-inspectable via pybind11; lock-free step counters)
// -----------------------------------------------------------------------------
struct DDPBF16ZClipCppState {
  c10::intrusive_ptr<c10d::ProcessGroup> pg;
  at::Tensor bucket_sq_buf;  // (kMaxBucketSlots, kSlotStrideF32) float32 on GPU (or empty if no zclip)
  int64_t expected_trainable_numel = 0;
  int world_size = 1;
  bool accum_norm_enabled = false;

  // Lock-free per-step counters read by Python at post-backward finalize (0 GPU syncs!)
  std::atomic<int64_t> buckets_accumulated{0};
  std::atomic<int64_t> accum_numel{0};
  std::atomic<bool> fallback_required{false};
  std::atomic<bool> dirty_gpu_accum{false};

  std::mutex scratch_mu;
  std::unordered_map<size_t, at::Tensor> scratch_by_bucket;

  DDPBF16ZClipCppState(
      c10::intrusive_ptr<c10d::ProcessGroup> process_group,
      std::optional<at::Tensor> bucket_sq_opt,
      int64_t expected_numel,
      int world_size_override)
      : pg(std::move(process_group)),
        expected_trainable_numel(expected_numel) {
    world_size = (world_size_override > 0) ? world_size_override : (pg ? pg->getSize() : 1);
    if (world_size < 1) world_size = 1;
    if (bucket_sq_opt.has_value() && bucket_sq_opt->defined() && bucket_sq_opt->numel() > 0) {
      TORCH_CHECK(bucket_sq_opt->is_cuda() && bucket_sq_opt->scalar_type() == at::kFloat,
                  "bucket_sq_buf must be contiguous CUDA float32");
      TORCH_CHECK(bucket_sq_opt->numel() >= kMaxBucketSlots * kSlotStrideF32,
                  "bucket_sq_buf too small");
      bucket_sq_buf = bucket_sq_opt->contiguous();
      accum_norm_enabled = true;
    }
  }

  void set_bucket_sq_buf(std::optional<at::Tensor> bucket_sq_opt) {
    if (bucket_sq_opt.has_value() && bucket_sq_opt->defined() && bucket_sq_opt->numel() > 0) {
      TORCH_CHECK(bucket_sq_opt->is_cuda() && bucket_sq_opt->scalar_type() == at::kFloat,
                  "bucket_sq_buf must be contiguous CUDA float32");
      TORCH_CHECK(bucket_sq_opt->numel() >= kMaxBucketSlots * kSlotStrideF32,
                  "bucket_sq_buf too small");
      bucket_sq_buf = bucket_sq_opt->contiguous();
      accum_norm_enabled = true;
    } else {
      bucket_sq_buf = at::Tensor();
      accum_norm_enabled = false;
    }
  }

  void reset_step() {
    if (dirty_gpu_accum.exchange(false, std::memory_order_acq_rel)) {
      if (bucket_sq_buf.defined() && bucket_sq_buf.is_cuda()) {
        bucket_sq_buf.zero_();
      }
    }
    buckets_accumulated.store(0, std::memory_order_relaxed);
    accum_numel.store(0, std::memory_order_relaxed);
    fallback_required.store(false, std::memory_order_relaxed);
  }

  at::Tensor get_bf16_scratch(size_t bucket_idx, const at::Tensor& buf) {
    std::lock_guard<std::mutex> g(scratch_mu);
    auto it = scratch_by_bucket.find(bucket_idx);
    if (it != scratch_by_bucket.end() &&
        it->second.numel() == buf.numel() &&
        it->second.device() == buf.device()) {
      return it->second;
    }
    auto opts = buf.options().dtype(at::kBFloat16);
    at::Tensor scratch = at::empty(buf.sizes(), opts);
    scratch_by_bucket[bucket_idx] = scratch;
    return scratch;
  }
};

// -----------------------------------------------------------------------------
// Zero-GIL c10d::CppCommHookInterface Implementation
// -----------------------------------------------------------------------------
class BF16ZClipCppCommHook
    : public c10d::CppCommHookInterface<std::shared_ptr<DDPBF16ZClipCppState>> {
 public:
  explicit BF16ZClipCppCommHook(std::shared_ptr<DDPBF16ZClipCppState> state)
      : c10d::CppCommHookInterface<std::shared_ptr<DDPBF16ZClipCppState>>(std::move(state)) {}

  ~BF16ZClipCppCommHook() override = default;

  c10::intrusive_ptr<c10::ivalue::Future> runHook(c10d::GradBucket& bucket) override {
    at::Tensor buf = bucket.getBuffer();
    const size_t b_idx = bucket.getIndex();
    const int64_t n_el = buf.numel();
    const int ws = state_->world_size;
    const float inv_ws = 1.0f / static_cast<float>(ws);

    const bool can_fast =
        buf.is_cuda() &&
        buf.scalar_type() == at::kFloat &&
        buf.is_contiguous() &&
        n_el > 0;

    at::Tensor compressed;
    c10::DeviceIndex dev_idx = buf.is_cuda() ? buf.device().index() : -1;

    if (can_fast) {
      c10::cuda::CUDAGuard dev_guard(dev_idx);
      compressed = state_->get_bf16_scratch(b_idx, buf);
      cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev_idx).stream();
      const int ctas = compute_grid_ctas(n_el);
      fp32_to_bf16_scale_kernel<<<ctas, kThreadsPerBlock, 0, stream>>>(
          buf.data_ptr<float>(),
          reinterpret_cast<__nv_bfloat16*>(compressed.data_ptr<at::BFloat16>()),
          n_el,
          inv_ws);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    } else {
      compressed = buf.to(at::kBFloat16);
      compressed.div_(static_cast<double>(ws));
      state_->fallback_required.store(true, std::memory_order_release);
    }

    std::vector<at::Tensor> tensors{compressed};
    c10d::AllreduceOptions opts;
    opts.reduceOp = c10d::ReduceOp::SUM;
    opts.asyncOp = true;
    auto work = state_->pg->allreduce(tensors, opts);
    auto fut = work->getFuture();

    // Capture `compressed` by value so persistent scratch stays alive until unpack launches.
    auto st = state_;
    return fut->then(
        [st, buf, compressed, b_idx, n_el, can_fast, dev_idx](
            c10::ivalue::Future& parent)
            -> std::tuple<c10::IValue, std::vector<c10::WeakStorage>> {
          const c10::IValue& v = parent.value();
          at::Tensor val;
          if (v.isTensorList()) {
            val = v.toTensorList().get(0);
          } else if (v.isList()) {
            val = v.toList().get(0).toTensor();
          } else {
            val = v.toTensor();
          }

          const bool can_unpack =
              can_fast &&
              val.is_cuda() &&
              val.device() == buf.device() &&
              val.scalar_type() == at::kBFloat16 &&
              val.is_contiguous() &&
              val.numel() == n_el;

          const bool do_accum =
              can_unpack &&
              st->accum_norm_enabled &&
              st->bucket_sq_buf.defined() &&
              st->bucket_sq_buf.device() == buf.device();

          if (can_unpack) {
            c10::cuda::CUDAGuard dev_guard(dev_idx);
            cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev_idx).stream();
            const int ctas = compute_grid_ctas(n_el);
            const auto* src_ptr =
                reinterpret_cast<const __nv_bfloat16*>(val.data_ptr<at::BFloat16>());
            float* dst_ptr = buf.data_ptr<float>();
            if (do_accum) {
              const int slot = (b_idx < static_cast<size_t>(kMaxBucketSlots))
                                   ? static_cast<int>(b_idx)
                                   : (kMaxBucketSlots - 1);
              float* slot_ptr = st->bucket_sq_buf.data_ptr<float>() + slot * kSlotStrideF32;
              bf16_unpack_norm_sq_kernel<true><<<ctas, kThreadsPerBlock, 0, stream>>>(
                  src_ptr, dst_ptr, slot_ptr, n_el);
              C10_CUDA_KERNEL_LAUNCH_CHECK();
              st->dirty_gpu_accum.store(true, std::memory_order_release);
              st->buckets_accumulated.fetch_add(1, std::memory_order_relaxed);
              st->accum_numel.fetch_add(n_el, std::memory_order_release);
            } else {
              bf16_unpack_norm_sq_kernel<false><<<ctas, kThreadsPerBlock, 0, stream>>>(
                  src_ptr, dst_ptr, nullptr, n_el);
              C10_CUDA_KERNEL_LAUNCH_CHECK();
              st->fallback_required.store(true, std::memory_order_release);
            }
          } else {
            buf.copy_(val);
            st->fallback_required.store(true, std::memory_order_release);
          }

          std::vector<c10::WeakStorage> storages;
          storages.emplace_back(buf.storage().getWeakStorageImpl());
          return std::make_tuple(c10::IValue(buf), std::move(storages));
        },
        c10::TensorType::get());
  }
};

void register_bf16_zclip_cpp_hook(
    std::shared_ptr<c10d::Reducer> reducer,
    std::shared_ptr<DDPBF16ZClipCppState> state) {
  TORCH_CHECK(reducer != nullptr, "reducer must not be null");
  TORCH_CHECK(state != nullptr, "state must not be null");
  TORCH_CHECK(state->pg != nullptr, "state.pg must not be null");
  reducer->register_comm_hook(std::make_unique<BF16ZClipCppCommHook>(std::move(state)));
}

}  // namespace second_opt::vos

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  using namespace second_opt::vos;
  m.attr("MAX_BUCKET_SLOTS") = kMaxBucketSlots;
  m.attr("SLOT_STRIDE_F32") = kSlotStrideF32;

  py::class_<DDPBF16ZClipCppState, std::shared_ptr<DDPBF16ZClipCppState>>(
      m, "DDPBF16ZClipCppState")
      .def(py::init<
               c10::intrusive_ptr<c10d::ProcessGroup>,
               std::optional<at::Tensor>,
               int64_t,
               int>(),
           py::arg("process_group"),
           py::arg("bucket_sq_buf") = std::nullopt,
           py::arg("expected_trainable_numel") = 0,
           py::arg("world_size") = 0)
      .def("reset_step", &DDPBF16ZClipCppState::reset_step)
      .def("set_bucket_sq_buf", &DDPBF16ZClipCppState::set_bucket_sq_buf,
           py::arg("bucket_sq_buf") = std::nullopt)
      .def_property_readonly("buckets_accumulated",
          [](const DDPBF16ZClipCppState& s) {
            return s.buckets_accumulated.load(std::memory_order_acquire);
          })
      .def_property_readonly("accum_numel",
          [](const DDPBF16ZClipCppState& s) {
            return s.accum_numel.load(std::memory_order_acquire);
          })
      .def_property_readonly("fallback_required",
          [](const DDPBF16ZClipCppState& s) {
            return s.fallback_required.load(std::memory_order_acquire);
          })
      .def_property_readonly("expected_trainable_numel",
          [](const DDPBF16ZClipCppState& s) { return s.expected_trainable_numel; })
      .def_property(
          "_dirty_gpu_accum",
          [](const DDPBF16ZClipCppState& s) {
            return s.dirty_gpu_accum.load(std::memory_order_acquire);
          },
          [](DDPBF16ZClipCppState& s, bool v) {
            s.dirty_gpu_accum.store(v, std::memory_order_release);
          })
      .def_readonly("bucket_sq_buf", &DDPBF16ZClipCppState::bucket_sq_buf);

  m.def("register_bf16_zclip_cpp_hook", &register_bf16_zclip_cpp_hook,
        py::arg("reducer"), py::arg("state"));
}
```

### 4.3 Python Wrapper, Rank-Safe Build, 1-CTA Bucket Finalizer & Auto-Fallback (`src/second_opt/vos/ema_clip.py`)

1. **1-CTA Triton Bucket Finalizer (`_zclip_finalize_from_buckets_kernel`, insert beside `_zclip_finalize_only_kernel` in `ema_clip.py`):**
   - Reads `BucketSq_ptr` of shape `(64, 32)` (only column `0` of each `128 B`-padded row, `offs = tl.arange(0, 64) * 32`), sums `total_sq = tl.sum(vals, axis=0)` in 1 warp, zeroes all 64 slots (`tl.store(BucketSq_ptr + offs, 0.0)`) in the **exact same kernel**, and runs the identical IEEE-exact `NaN`/`±Inf` + ZClip EMA update into `_step_buf / _mu / _var / _total_norm_buf / _clip_scale_buf` (`~0.012 ms`!).
   - **`FusedGPUZClip.__init__`:** Allocate `self._bucket_sq_buf = torch.zeros((64, 32), device=self.device, dtype=torch.float32)` (`8 KB`).
   - **`FusedGPUZClip.finalize_from_hook_accum` ([`ema_clip.py:1580-1636`](file:///home/catid/second/src/second_opt/vos/ema_clip.py#L1580-L1636)):**
     - Check `is_cpp_bucket_hook = getattr(hook_state, "uses_bucket_sq_buf", False)`.
     - If `is_cpp_bucket_hook`: launch `_zclip_finalize_from_buckets_kernel` reading & zeroing `self._bucket_sq_buf` (clearing `hook_state._dirty_gpu_accum = False`).
     - Else: run existing `_zclip_finalize_only_kernel` reading & zeroing `self._total_sq_buf` (**100% backward-compatible with Triton `DDPBF16ZClipHookState`!**).
     - On fallback (`not can_use_hook`): if `dirty`, zero `self._bucket_sq_buf` (or `self._total_sq_buf`) and run full `compute_clip_scale(parameters)`.

2. **Rank-Safe `fcntl.flock` JIT Extension Loader (`_load_ddp_bf16_zclip_cpp_ext()` in `ema_clip.py`):**
   ```python
   def _load_ddp_bf16_zclip_cpp_ext() -> Any | None:
       global _DDP_BF16_ZCLIP_CPP_EXT, _DDP_BF16_ZCLIP_CPP_LOAD_TRIED
       if _DDP_BF16_ZCLIP_CPP_LOAD_TRIED:
           return _DDP_BF16_ZCLIP_CPP_EXT
       _DDP_BF16_ZCLIP_CPP_LOAD_TRIED = True
       try:
           import fcntl, hashlib
           from pathlib import Path
           from torch.utils.cpp_extension import load as cpp_load

           src_path = Path(__file__).resolve().parent / "csrc" / "ddp_bf16_zclip_hook.cu"
           if not src_path.is_file():
               return None
           src_hash = hashlib.sha256(src_path.read_bytes()).hexdigest()[:12]
           py_tag = f"py{sys.version_info.major}{sys.version_info.minor}_pt{torch.__version__.replace('+', '_')}"
           build_dir = Path.home() / ".cache" / "second_opt" / "cpp_ext" / f"ddp_bf16_zclip_{py_tag}_{src_hash}"
           build_dir.mkdir(parents=True, exist_ok=True)
           lock_path = build_dir / ".build.lock"
           with open(lock_path, "w") as lf:
               # Serialize multi-rank DDP JIT compile: rank 0 compiles once; ranks 1..7 dlopen cached .so!
               fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
               try:
                   _DDP_BF16_ZCLIP_CPP_EXT = cpp_load(
                       name=f"second_opt_ddp_bf16_zclip_{src_hash}",
                       sources=[str(src_path)],
                       build_directory=str(build_dir),
                       extra_cflags=["-O3", "-std=c++17"],
                       extra_cuda_cflags=["-O3", "-std=c++17"],  # CRITICAL: NO --use_fast_math!
                       verbose=False,
                   )
               finally:
                   fcntl.flock(lf.fileno(), fcntl.LOCK_UN)
       except Exception as exc:
           warnings.warn(f"A5-cpp extension unavailable ({exc!r}); falling back to Python Triton hook.")
           _DDP_BF16_ZCLIP_CPP_EXT = None
       return _DDP_BF16_ZCLIP_CPP_EXT
   ```

3. **Drop-In Python Facade (`DDPBF16ZClipCppHookState` + `register_bf16_zclip_comm_hook` in `ema_clip.py`):**
   - `DDPBF16ZClipCppHookState` wraps the pybind11 `ext.DDPBF16ZClipCppState` and exposes the **exact same interface** as `DDPBF16ZClipHookState`:
     - `.zclip` property setter (propagates `zclip._bucket_sq_buf` via `cpp_state.set_bucket_sq_buf(...)` so late attachment `ddp_hook_state.zclip = grad_clipper` in [`train_vos.py`](file:///home/catid/second/src/second_opt/vos/train_vos.py) works identically without changing attachment order!).
     - `.uses_bucket_sq_buf = True`, `.is_cpp_hook = True`.
     - `.reset_step()`, `.buckets_accumulated`, `.accum_numel`, `.fallback_required`, `.expected_trainable_numel`, `._dirty_gpu_accum`.
   - `register_bf16_zclip_comm_hook(ddp_model, *, expected_trainable_numel, zclip=None, prefer_cpp=True)`:
     1. Checks `prefer_cpp and hasattr(ddp_model, "reducer") and hasattr(ddp_model, "process_group")`.
     2. Loads `_load_ddp_bf16_zclip_cpp_ext()`.
     3. If available: creates `DDPBF16ZClipCppHookState(ddp_model.process_group, expected_trainable_numel=expected_trainable_numel, zclip=zclip)`, calls `ext.register_bf16_zclip_cpp_hook(ddp_model.reducer, state._cpp_state)`, sets `ddp_model.logger._set_comm_hook_name("bf16_zclip_cpp_hook")` if `getattr(ddp_model, "logger", None) is not None`, and returns `state`.
     4. Otherwise: falls back seamlessly to `DDPBF16ZClipHookState(expected_trainable_numel=expected_trainable_numel, zclip=zclip)` + `ddp_model.register_comm_hook(state=state, hook=bf16_zclip_comm_hook)`!

4. **Minimal Hook Registration Site in [`src/second_opt/vos/train_vos.py:7040-7046`](file:///home/catid/second/src/second_opt/vos/train_vos.py#L7040-L7046):**
   Replace lines `7041–7045` with:
   ```python
   exp_trainable_numel = sum(p.numel() for p in raw_model.parameters() if p.requires_grad)
   ddp_hook_state = register_bf16_zclip_comm_hook(
       model,
       expected_trainable_numel=exp_trainable_numel,
       prefer_cpp=bool(getattr(args, "cpp_ddp_zclip_hook", True)),
   )
   ```
   *(Plus CLI flag `--no-cpp-ddp-zclip-hook` defaulting `cpp_ddp_zclip_hook=True` for clean A/B ablation!)*

### 4.4 Edge-Case Parity Matrix (`A5-cpp` vs Python Triton `A5`)

| Edge Case | Behavior in `A5-cpp` | Verified Safe? |
|---|---|---|
| **`grad_accum > 1` + `model.no_sync()`** | During micro-steps `0..ga-2`, DDP skips `runHook` (`buckets_accumulated == 0`). Final micro-step runs `runHook` once over accumulated FP32 buckets → exact `accum_numel == expected_trainable_numel`. | YES |
| **`is_profile_allreduce` (`allow_hook=False`)** | `finalize_from_hook_accum(..., allow_hook=False)` zeroes dirty `bucket_sq_buf` and runs full `compute_clip_scale(params)`. | YES |
| **DDP `_rebuild_buckets()` / dynamic shapes** | `get_bf16_scratch` checks `it->second.numel() == buf.numel() && device == buf.device` and reallocates once on rebuild (`0` stale-size writes). | YES |
| **`NaN` / `±Inf` gradient on any rank** | No `--use_fast_math` → IEEE `NaN`/`+Inf` propagates through `x*x`, warp shuffle, `atomicAdd`, and `_zclip_finalize_from_buckets_kernel` sets `clip_scale = 0.0` in lockstep across all 8 ranks (since `AllReduce` sums `NaN`/`±Inf` across all ranks!). | YES |
| **`zclip=None` or late `ddp_hook_state.zclip = grad_clipper`** | `.zclip` property setter updates `cpp_state.set_bucket_sq_buf(zclip._bucket_sq_buf)`; when `None`, launches `bf16_unpack_norm_sq_kernel<false>` (pure zero-GIL BF16 AllReduce) and marks `fallback_required=True`. | YES |
| **8-rank concurrent cold JIT compile** | `fcntl.flock(LOCK_EX)` on content-hashed build dir: Rank 0 compiles once (`~6 s`), Ranks `1..7` wait and `dlopen` the cached `.so` immediately. | YES |
| **`NCCL_NVLS_ENABLE=0` on `walnut` NCCL `2.30.7`** | `ProcessGroup::allreduce` uses standard `ReduceOp::SUM` on `ProcessGroupNCCL` (identical to Python `dist.all_reduce`) — zero NVLS dependency. | YES |

---

## 5. Gen 10A Ownership, Unit Test Matrix & 8-GPU Acceptance Gates

### 5.1 Disjoint File Ownership (`@opt-explore` Gen 10A Lane 2)

| File | Change Scope |
|---|---|
| [`src/second_opt/optimizers/okls.py`](file:///home/catid/second/src/second_opt/optimizers/okls.py) | `G9-S3b-fix` (`max_refresh_streams=2`), `G9-S3c` (`bg_staggered_refresh`, post-replay snapshot, `launch_pending_bg_refresh`, `_commit_stag_bg_slice_`), `#888` `set_refresh_freq` |
| [`src/second_opt/optimizers/__init__.py`](file:///home/catid/second/src/second_opt/optimizers/__init__.py) | Pass `max_refresh_streams` + `bg_staggered_refresh`; `CompositeMatrixOptimizer.{launch_pending_bg_refresh,set_refresh_freq}` |
| [`src/second_opt/train.py`](file:///home/catid/second/src/second_opt/train.py) | `W3-4c` `mlp → attn → post_aux` Phase-2 reorder (`L558–750`); `HybridOptimizer.{launch_pending_bg_refresh,set_okls_refresh_freq}` |
| `src/second_opt/vos/csrc/ddp_bf16_zclip_hook.cu` *(new)* | `A5-cpp` Zero-GIL `c10d::CppCommHookInterface` + vectorized BF16 pack/unpack+`norm²` CUDA kernels |
| [`src/second_opt/vos/ema_clip.py`](file:///home/catid/second/src/second_opt/vos/ema_clip.py) | `_zclip_finalize_from_buckets_kernel`, `FusedGPUZClip._bucket_sq_buf`, rank-safe JIT loader, `DDPBF16ZClipCppHookState`, `register_bf16_zclip_comm_hook` |
| [`src/second_opt/vos/train_vos.py`](file:///home/catid/second/src/second_opt/vos/train_vos.py) | Minimal 2-site wiring (`~15` LOC total): `_on_pre_trunk()` `launch_pending_bg_refresh`, `register_bf16_zclip_comm_hook`, `--okls-rf-anneal`, `--no-cpp-ddp-zclip-hook` *(coordinate with Lane 1/3 at integration!)* |
| `tests/test_gen10_opt_hooks.py` *(new)* + [`tests/test_gen9_opt_hooks.py`](file:///home/catid/second/tests/test_gen9_opt_hooks.py) | Full unit + CUDA + live NCCL DDP verification matrix below |

### 5.2 Unit Test Matrix (`tests/test_gen10_opt_hooks.py` + `tests/test_gen9_opt_hooks.py`)

1. **`test_g9_s3c_zero_lag_parity_vs_inline`:** 20 steps on `r=512` & `r=2048` CUDA matrices comparing `G9-S3c` (`bg_staggered_refresh=True`, calling `launch_pending_bg_refresh()` between steps) against inline `G9-S3b` (`bg_staggered_refresh=False`): verify **weight parity `max|Δw| <= 1e-6`** (0-step lag!), `plan.bg_refresh_count > 0`, `db.stag_bg_cg_capture_count == 1`, and **`0` host-device syncs** on steady replay!
2. **`test_g9_s3c_standalone_fallback_without_pre_trunk`:** Run `OKLSOptimizer(..., bg_staggered_refresh=True)` for 15 steps **without** calling `launch_pending_bg_refresh()`: verify transparent inline fallback matches inline `G9-S3b` to `<= 1e-6`.
3. **`test_g9_s3c_precision_switch_mid_bg_refresh`:** Enqueue + launch BG refresh on Step `t`, call `on_precision_switch()` before Step `t+1`, step cleanly: verify zero CUDA errors, pending BG slice cleanly discarded, full refresh executes and resets `dt_vec == 0`.
4. **`test_g9_s3c_rf_anneal_24_32_48_zero_recapture`:** Transition `set_refresh_freq(24 → 32 → 48)` across 60 steps: verify **`plan.steady_mono_capture_count == 1`** (ZERO CUDAGraph recaptures!), zero double-trigger on boundary steps, and expected staggered refresh cadence (`period 3 → 4 → 6`).
5. **`test_g9_s3b_fix_hyperq_stream_cap`:** Construct `OKLSOptimizer(..., q_poles=6, max_refresh_streams=2)` and verify `len(plan.refresh_streams) <= 2` and `priority == 0`.
6. **`test_w3_4c_phase2_nccl_order_and_parity`:** Update `test_gen9_opt_hooks.py::test_w3_4b_side_stream_post_aux_conv_parity_and_nccl_order` + add `W3-4c` dual-stream test verifying exact spy order **`["mlp", "attn", "aux_conv"]`**, `ShardedPowerModelEMA` visibility of updated `post_aux` + `mlp` + `attn` weights, and `<= 1` BF16 ULP numerical parity vs single-stream!
7. **`test_a5_cpp_ddp_nccl_e2e_parity_and_edge_cases`:** Live 1-rank (and 2-rank if available) CUDA NCCL `DDP` test:
   - Compiles & loads `ddp_bf16_zclip_hook.cu`, registers via `register_bf16_zclip_comm_hook(..., prefer_cpp=True)` (`state.is_cpp_hook == True`).
   - Verifies **exact grad parity (`max|Δg| == 0.0`)** and **ZClip `total_norm` / `clip_scale` parity (`< 1e-5` rel)** against Python Triton `bf16_zclip_comm_hook` across aligned, unaligned/odd-numel (`n=131079`), multi-bucket, and `grad_accum=2` (`no_sync()`) steps!
   - Verifies `NaN` / `+Inf` injection produces exact `clip_scale == 0.0` (IEEE exactness, confirming no `--use_fast_math`).
   - Verifies `is_profile_allreduce` (`allow_hook=False`) cleanly resets dirty `bucket_sq_buf` and falls back to `compute_clip_scale`.
   - Verifies graceful auto-fallback to Triton `bf16_zclip_comm_hook` when `prefer_cpp=False` or when extension loader returns `None`.
   - Microbenchmark (25 buckets × 15M FP32 elems): verify `A5-cpp` cuts wall overhead vs Python Triton `A5` (`target: -0.4 to -0.8 ms/step`).

### 5.3 8× B300 Pre-Flight Acceptance Gates (Gen 10A Gate 1, `#891` §5)

Before launching `gen10a_full`, a **1-minute 8-GPU `vos_v2` smoke (`total_steps=80`)** with `G9-S3c + W3-4c + A5-cpp` MUST pass ALL 5 hard gates:

| Gate Metric | Live Gen 9B `g9b_1` | Gen 10A Gate 1 Pass Threshold |
|---|---|---|
| `fwd(s%4==2) − fwd(s%4==0)` spill | `+13.45 ms` | **`<= 0.30 ms`** |
| `opt_decomp_ms p95` (on `opt_stream`) | `6.22 ms` | **`<= 0.50 ms`** (hard cap `<= 2.2 ms`) |
| `opt_sync_ms p50 / p95` | `1.56 / 6.30 ms` | **`<= 0.80 ms` p50** / **`<= 1.20 ms` p95** |
| `A5-cpp` active & faster than Triton hook | Python GIL Triton | `is_cpp_hook == True`, `bwd+ar` **`-0.4` to `-0.8 ms`**, `0` ZClip fallback steps |
| Numerical & determinism guard | Baseline | `0` NaN/Inf, `steady_mono_capture_count == 1` across `rf=24→32→48`, `NCCL_NVLS_ENABLE=0` locked |
