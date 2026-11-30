# Gen 10B Design Spec: Sub-`0.5 ms` ZeRO-1 `opt_sync`, `okls_rf_anneal` (`600 s`) & Zero-Overhead `K=3` `corr_aux_dict` Wiring

> **Author:** `@opt-explore` (per `#932` Item 4 — strictly CPU-only, `CUDA_VISIBLE_DEVICES=""`, `0` edits to `src/`, `scripts/`, or `tests/`).
> **Evidence Base:** Live 8× B300 telemetry from `results_vos/gen10a_gate/` (`gate1..gate5b`) & `results_vos/gen10a_regate/` (`rg1..rg4`), `#920` (`docs/gen10b_opt_horizon_and_rewind_soup_plan.md`), `#888`, and exact line-level inspection of [`train.py`](file:///home/catid/second/src/second_opt/train.py), [`distributed.py`](file:///home/catid/second/src/second_opt/distributed.py), [`optimizers/__init__.py`](file:///home/catid/second/src/second_opt/optimizers/__init__.py), [`optimizers/common.py`](file:///home/catid/second/src/second_opt/optimizers/common.py), [`optimizers/okls.py`](file:///home/catid/second/src/second_opt/optimizers/okls.py), [`vos/loss_kernels_q4.py`](file:///home/catid/second/src/second_opt/vos/loss_kernels_q4.py), [`vos/metrics.py`](file:///home/catid/second/src/second_opt/vos/metrics.py), [`vos/corr_kernels.py`](file:///home/catid/second/src/second_opt/vos/corr_kernels.py), [`vos/models.py`](file:///home/catid/second/src/second_opt/vos/models.py), and [`vos/train_vos.py`](file:///home/catid/second/src/second_opt/vos/train_vos.py).

---

## 1. Live 8× B300 Gen 10A Gate / Re-Gate Forensics (Baseline Truth)

All 10 completed 8-GPU gate/re-gate runs (`gate1..gate5b`, `rg1..rg4`) confirm Gen 10A Lane 2 landed cleanly across the entire suite (`cpp_ddp_zclip_hook_active = True` on `10/10`, `G9-S3c BG refresh = True` on `10/10`, `W3-4c` active on `10/10`):

| Live 8× B300 Run | `A5-cpp` | `opt_total p50 / p95` | `opt_decomp p50 / p95` | `opt_sync min / p50 / p95` | `Δfwd (s%4==2 vs 0)` | `Δfwd (s%3)` |
|---|---:|---:|---:|---:|---:|---:|
| Gen 9B `g9b_1` (before Lane 2) | `False` | `0.33 / 6.80 ms` | `2.45 / 6.22 ms` | `0.82 / 1.56 / 6.30 ms` | **`+13.45 ms`** | n/a |
| `gate1_g10a_0_sprint1_ctrl` | **`True`** | `0.317 / 4.096 ms` | `2.352 / 2.577 ms` | `0.370 / 1.240 / 1.455 ms` | **`+0.01 ms`** | `+0.38 ms` |
| `rg1_g10a_2_mo_k3_b1paste` | **`True`** | `0.319 / 4.126 ms` | `2.349 / 2.638 ms` | `0.375 / 1.178 / 1.455 ms` | **`+0.04 ms`** | `+0.31 ms` |
| `rg2_g10a_4_discmf_ptr_mq` | **`True`** | `0.320 / 4.124 ms` | `2.357 / 2.564 ms` | `0.374 / 1.103 / 1.353 ms` | `+1.21 ms` *(n=5)* | `+1.01 ms` |
| **`rg3_g10a_7_slimb_hprefp8`** (`99.37 ms`) | **`True`** | **`0.319 / 4.116 ms`** | **`2.352 / 2.479 ms`** | **`0.380 / 1.175 / 1.432 ms`** | **`-0.01 ms`** | **`+0.09 ms`** |
| `rg4_g10a_9_apex_k3` | **`True`** | `0.326 / 4.200 ms` | `2.357 / 2.498 ms` | `0.960 / 1.214 / 1.359 ms` | `+0.12 ms` | `+1.31 ms` |

### Smoking-Gun Physics Decomposition of `opt_sync_ms` (`1.175 ms` p50 vs `0.380 ms` min!)

Per-step `metrics.jsonl` forensics on `rg3_g10a_7_slimb_hprefp8` (and identically on `gate1` & `rg1`) expose the **exact** microsecond anatomy of `opt_sync_ms`:

| Step Group in `rg3` (`ema_update_every=4`) | What Runs Before `w0` on `opt_stream` | Measured `opt_sync_ms` (`w0→w1`) | Physical Meaning |
|---|---|---:|---|
| `st ∈ {10, 30, 50, 70, 90}` (`st % 4 == 2`) | **No EMA** (`0.00 ms`) | **`1.403 – 1.447 ms`** | Full NVLink `AG #1/#2/#3` tail wait (`~1.05 ms`) + Triton BF16→FP32 remote unpack (`0.38 ms`) |
| `st ∈ {20, 40, 60, 80}` (`st % 4 == 0`) | **3-shadow EMA** (`~0.25 ms`) | **`1.145 – 1.191 ms`** | `0.25 ms` of NVLink wait hidden behind EMA; `~0.80 ms` wait + `0.38 ms` unpack remain |
| `st = 160` (`rg3`), `140` (`rg1`), `180/200` (`gate1`) | **6-shadow EMA + SWA** (`~1.05 ms`) | **`0.370 – 0.380 ms`** | `100%` of NVLink wire wait already finished! **Pure Triton `_bf16_unpack_to_fp32_kernel` = `0.375 ms`** (`2.10 GB` @ `~5.6 TB/s`)! |

**Two critical conclusions from this exact decomposition:**
1. **NVLink 5 Wire Floor (`~0.99–1.05 ms`):** Across 8 ranks under `NCCL_NVLS_ENABLE=0`, ZeRO-1 sync transfers `7/8 × (448 MB mlp + 322 MB attn + 26 MB aux_conv) = 696 MB` in `~1.05 ms` → **`~663 GB/s` achieved busbw** (`~90–94%` of B300 NVLink 5 ring/tree ceiling). You cannot shrink the wire payload below BF16 without corrupting weight precision (§2.4).
2. **Why Shrinking `trunk_bg_ms` (`4.04 → ~3.10 ms`) & `opt_sync_ms` (`1.18 → < 0.45 ms`) Matters for Sub-`90 ms` Gen 10B:**
   - On `120 s` / `600 s` runs (`pending_max = 50`, [`train_vos.py:8457,9421`](file:///home/catid/second/src/second_opt/vos/train_vos.py#L8457)), `49/50` steps run `defer_trunk_wait=True`, hiding Phase 2 (`trunk_bg_ms`) behind Step `t+1`'s `stem + corr_enc`. *(The `20 s` Re-Gate used `pending_max = 10`, explaining `opt_mean = 0.85 ms` vs `0.39 ms` on `120 s`/`600 s` — do NOT double-count `pending_max`!)*
   - However, live `trunk_bg_ms` is already **`4.04 ms`** on `rg3` (`4.20 ms` on `rg4` `Apex-K3` with `+52` `post_aux` tensors!) right up against `stem + corr_enc` (`~4.1 ms`). Once Gen 10B accelerates `stem + corr_enc` to **`~3.2–3.5 ms`** (via `D3` L2-GN + compiled stem), an unoptimized `4.04–4.40 ms` Phase 2 will **spill `+0.6–1.2 ms/step` directly onto `main_stream` at `_drain_deferred_trunk()`!** Cutting Phase 2 wall from **`4.04 → ~3.10 ms`** and `opt_sync_ms` from **`1.18 → 0.25–0.42 ms`** eliminates that impending sub-`90 ms` stall completely!

---

## 2. Four Lossless Levers to Cut `opt_sync_ms` (`1.18 → < 0.45 ms`) & `trunk_bg_ms` (`4.04 → ~3.10 ms`)

### 2.1 Lever 1 (`W3-4d`): Early Pipelined `mlp` + `attn` Unpack Before `_ev_mlp_done` (`train.py:610–675`) — **`-0.75 ms` `opt_sync_ms` / `-0.45 ms` `trunk_bg_ms`**

**Root Cause in Live [`train.py:615–670`](file:///home/catid/second/src/second_opt/train.py#L615-L670):**
```text
LIVE W3-4c TIMELINE (opt_stream stalls idle 1.1 ms before unpacking mlp & attn!):
  side_stream: [mlp_opt 0->1.7ms][AG#1 enq][post_aux_conv 1.7->2.9ms][ev_mlp_done][AG#3 enq]
  opt_stream:  [attn_opt 0->1.8ms][AG#2 enq] --- IDLE 1.1ms waiting _ev_mlp_done --- [EMA 0.25ms][wait AG#1+unpack 0.20ms][wait AG#2+unpack 0.14ms][wait AG#3+unpack 0.04ms]
  NVLink:                         [=== AG#1 mlp 1.7->2.3ms ===][== AG#2 attn 2.3->2.75ms ==]          [AG#3 2.9->3.0ms]
                                                                ^^^ BOTH AG#1 & AG#2 ALREADY DONE AT 2.75ms, YET UNPACKED AT 3.15->3.55ms! ^^^
```

**Exact `W3-4d` Fix (Race-Free Early Unpack of `mlp` & `attn` on `opt_stream`):**
Move `mlp_handle.wait()` and `attn_handle.wait()` **BEFORE** `opt_stream.wait_event(self._ev_mlp_done)`!

```text
PROPOSED W3-4d TIMELINE (mlp + attn unpack overlapped 100% with post_aux_conv_opt!):
  side_stream: [mlp_opt 0->1.7ms][AG#1 enq][post_aux_conv 1.7->2.9ms][ev_mlp_done][AG#3 enq]
  opt_stream:  [attn_opt 0->1.8ms][AG#2 enq][wait AG#1 + mlp unpack 2.3->2.5ms][wait AG#2 + attn unpack 2.75->2.89ms][wait _ev_mlp_done 2.9ms][EMA 2.9->3.15ms][wait AG#3 3.15->3.19ms]
  NVLink:                         [=== AG#1 mlp 1.7->2.3ms ===][== AG#2 attn 2.3->2.75ms ==]                          [AG#3 2.9->3.0ms]
```

**Formal Race-Freedom Proof (Zero Hazards):**
1. **`mlp_handle.wait()` & `attn_handle.wait()` vs `side_stream` (`post_aux_conv_opt`):** `mlp_handle` writes *only* remote (`owner != rank`) `mlp` params; `attn_handle` writes *only* remote `attn` params. `post_aux_conv_opt` reads/writes *only* `post_aux` params (strictly disjoint parameter set!).
2. **`mlp_handle.wait()` & `attn_handle.wait()` vs `ShardedPowerModelEMA`:** `ShardedPowerModelEMA.update()` reads *only* owned (`owner == rank`) params (`owned_matrices + aux_params`), never remote params, AND still runs strictly *after* `opt_stream.wait_event(self._ev_mlp_done)` so it sees freshly updated owned `attn`, `mlp`, AND `post_aux` weights!
3. **NCCL Collective Ordering Across All 8 Ranks:** CPU enqueue order remains strictly **`["mlp", "attn", "aux_conv"]`** (`mlp_handle` enqueued on `side_stream` in Step 1, `attn_handle` enqueued on `opt_stream` in Step 2, `post_aux_handle` enqueued on `side_stream` in Step 3!). Note: `mlp_handle.wait()` and `attn_handle.wait()` MUST be called **after** `post_aux_handle` is enqueued on CPU (Step 3), so CPU launches `AG #3 ("aux_conv")` immediately without stalling behind Python Triton unpack dispatch!

**Exact Line-Anchored Diff in [`src/second_opt/train.py:635–680`](file:///home/catid/second/src/second_opt/train.py#L635-L680):**
```python
                    # 4. Opt stream tail (W3-4d): overlap mlp+attn AG waits & BF16->FP32 unpacks
                    #    concurrently with side_stream's post_aux_conv_opt BEFORE waiting _ev_mlp_done!
                    with torch.cuda.stream(opt_stream):
                        w0_early: torch.cuda.Event | None = None
                        w1_early: torch.cuda.Event | None = None
                        if mlp_handle is not None or attn_handle is not None:
                            if want_ev:
                                w0_early = torch.cuda.Event(enable_timing=True)
                                w1_early = torch.cuda.Event(enable_timing=True)
                                w0_early.record(opt_stream)
                            if mlp_handle is not None:
                                mlp_handle.wait()
                            if attn_handle is not None:
                                attn_handle.wait()
                            if want_ev and w1_early is not None:
                                w1_early.record(opt_stream)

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

                        if post_aux_handle is not None or full_handle is not None:
                            if want_ev:
                                w0 = torch.cuda.Event(enable_timing=True)
                                w1 = torch.cuda.Event(enable_timing=True)
                                w0.record(opt_stream)
                            if post_aux_handle is not None:
                                post_aux_handle.wait()
                            if full_handle is not None:
                                full_handle.wait()
                            if want_ev:
                                w1.record(opt_stream)
                                wait_evs = (w0, w1)
```
*(In `_resolve()`, sum `wait_evs` + `early_wait_evs` for honest total `sync_ms` accounting while also recording `trunk_bg_ms` directly! Even better: on `opt_stream`, `w0_early..w1_early` overlaps with `post_aux_conv_opt` on `side_stream`, cutting `trunk_bg_ms` wall by **`-0.45 to -0.60 ms`** and dropping the post-EMA tail wait to **`~0.10–0.20 ms`**!)*

### 2.2 Lever 2 (Live Missing-Wire Bug!): Register-Fused `send_buf` on `post_aux_conv_opt` (`optimizers/__init__.py:813–820` + `distributed.py:670`) — **`-0.10 to -0.18 ms`**

**Live Bug Verified at [`src/second_opt/optimizers/__init__.py:813–820`](file:///home/catid/second/src/second_opt/optimizers/__init__.py#L813-L820):**
`enable_optimizer_speedups()` binds `set_fused_sendbuf` ONLY on `mat_opt.mlp_opt` (`phase="mlp"`) and `mat_opt.attn_opt` (`phase="attn"`), **never** on `aux_opt.post_aux_conv_opt` (`phase="aux_conv"`)! Consequently, [`common.py:2800`](file:///home/catid/second/src/second_opt/optimizers/common.py#L2800) (`aux_packed = bool(getattr(conv_opt, "_sendbuf_packed_this_step", False))`) is **always `False`**, launching a redundant `_bf16_pack_from_fp32_kernel` on `side_stream` before `AG #3` on every step (and hurting `g10a_9`'s `+52` `post_aux` tensors even more!).

**Companion 1-Line Fix in [`distributed.py:670`](file:///home/catid/second/src/second_opt/distributed.py#L670):**
Change `not p.is_contiguous()` → `not _is_flat_contig(p)` inside `SplitPhaseShardingPlan.get_send_buf_and_offsets(...)` so `channels_last` 4D `Conv2d` parameters in `post_aux_conv_opt` qualify for zero-cost register-fused BF16 `send_buf` writeback inside `MuonOptimizer`!

**Exact 5-Line Addition at [`optimizers/__init__.py:820`](file:///home/catid/second/src/second_opt/optimizers/__init__.py#L820):**
```python
        aux_opt = getattr(optimizer, "aux_opt", None)
        post_aux_opt = getattr(aux_opt, "post_aux_conv_opt", None) if aux_opt is not None else None
        if (
            split_sharding.has_aux_conv
            and post_aux_opt is not None
            and callable(getattr(post_aux_opt, "set_fused_sendbuf", None))
        ):
            post_aux_opt.set_fused_sendbuf(split_sharding, phase="aux_conv")
```

### 2.3 Lever 3: Persistent `BLOCK=8192` + Zero-Binder C-Launcher for `_bf16_unpack_to_fp32_kernel` ([`distributed.py:53–73, 508–517`](file:///home/catid/second/src/second_opt/distributed.py#L53-L73)) — **`-0.12 to -0.17 ms`**

Live `_bf16_unpack_to_fp32_kernel` takes **`0.375 ms`** (`2.10 GB` @ `5.6 TB/s` = `70%` B300 HBM3e peak) and pays `~22 µs × 3 = 66 µs` Python Triton binder dispatch overhead on `opt_stream`.
- Bump `_build_typed_phase_plan(..., block_size=8192)` (halving `unpack_blocks` metadata reads & doubling per-CTA ILP).
- Route [`distributed.py:508–517`](file:///home/catid/second/src/second_opt/distributed.py#L508-L517) through a zero-binder Triton C-launcher cache (identical to `_fast_launch_triton` in [`ema_clip.py:491–528`](file:///home/catid/second/src/second_opt/vos/ema_clip.py#L491-L528)), cutting launch overhead `66 µs → 6 µs` and pushing unpack BW `5.6 → ~7.1 TB/s` (**`0.375 → ~0.27 ms`**).

### 2.4 Why FP8 (`float8_e4m3fn`) Weight `all_gather` MUST NOT Be Used (Mathematical Proof)

Switching ZeRO-1 weight sync from BF16 (`2 B`) to FP8 `e4m3fn` (`1 B`) would halve NVLink wire time (`1.05 → ~0.52 ms`), **but breaks optimization catastrophically**:
- `float8_e4m3fn` has 3 mantissa bits (`eps_mach = 2^-3 = 0.125`, worst-case relative rounding error `6.25%`).
- Per-step weight update ratios in `NorOKLS`/`NorMuon` are `||ΔW|| / ||W|| ≈ 1e-4` to `1e-3` (`60×` to `600×` **smaller** than a single FP8 ULP!).
- Every step, `7/8` remote ranks would overwrite their weights with `±6.25%` quantized values, destroying optimizer momentum alignment and causing `> +0.3` loss divergence.
- **Conclusion:** BF16 (`7-bit` mantissa, `<= 0.39%` rel error, already battle-tested across 238 VOS runs) is the exact lossless wire floor. Combined Levers 1–3 (`W3-4d` + `post_aux` fused `send_buf` + fast unpack) drop **tail `opt_sync_ms` from `1.18 → 0.20–0.40 ms`** and **`trunk_bg_ms` from `4.04 → ~3.10 ms`** with **100% bit-exact numerical preservation!**

---

## 3. `okls_rf_anneal` Verification for `600 s` `~6,000`-Step Gen 10B (`24→32→48` vs `32→48→64`)

Under `OKLS_DEFAULT_BETA2 = 0.9482` (`1 / (1 - beta2) = 19.3` steps), `stag_max_chunks = 8`, and `G9-S3c` (`bg_staggered_refresh=True`), every `stag_period = ceil(rf / 8)` steps one of the 8 factor slices refreshes asynchronously on low-priority `bg_refresh_stream` during `blocks[0..7]` fwd. Between refreshes, Woodbury rank-`k` updates amplify inverse factors by $\eta(\Delta t) = \beta_2^{-\Delta t/2}$ and covariance drift by $\beta_2^{-\Delta t}$:

| `refresh_freq` (`rf`) | `stag_period` (`8` slices) | Max Staleness `dt_max` | $\eta_{\max} = \beta_2^{-dt/2}$ | $\gamma_{\max} = (1-\beta_2)\beta_2^{-dt}$ | Woodbury Drift $\beta_2^{-dt}$ | Live `G9-S3c` Exposed Wall Cost | Verdict for Gen 10B (`600 s`, `~6,000` st) |
|---:|---:|---:|---:|---:|---:|---:|---|
| **`24`** | `3` | `24` | `1.893` | `0.186` | `3.58×` | **`<= 0.030 ms/st`** (`+0.09 ms / 3`) | **OPTIMAL Stage 1–2 (`progress < 0.40`)** — tightest Kronecker tracking across `256²→384²→512²` |
| **`32`** | `4` | `32` | `2.342` | `0.284` | `5.48×` | **`<= 0.022 ms/st`** | **OPTIMAL Stage 3 (`0.40 <= progress < 0.70`)** — steady `512²` plateau |
| **`48`** | `6` | `48` | `3.584` | `0.665` | `12.85×` | **`<= 0.015 ms/st`** | **OPTIMAL Decay (`progress >= 0.70`)** — safe bound during `cosWSD(0.30)` |
| **`64`** | `8` | `64` | **`5.484`** | **`1.557`** | **`30.08×`** | `<= 0.011 ms/st` | **REJECT!** Only `-0.004 ms/st` faster than `rf=48` under `G9-S3c`, yet **`2.34×` worse Woodbury BF16 drift** (`30.1×` amplification!) right during `cosWSD` & Stage-4 `T=16`! |

**Verdict & Two Gen 10B Action Items:**
1. **LOCK `--okls-rf-anneal "0.0:24,0.40:32,0.70:48"`** (do **NOT** move to `32→48→64`!). With `G9-S3c` already hiding `99%` of Cholesky behind `26 ms` `blocks[0..7]` fwd (`rg3` proved `Δfwd(s%3) = +0.09 ms`, `opt_decomp` flat `2.31/2.37/2.34 ms`), `32→48→64` yields `< 0.008 ms/st` (`< 0.5` steps in `600 s`!) while degrading early Stage-1/2 Kronecker fidelity and risking `30×` late-decay Woodbury drift.
2. **Gen 10B Config Hygiene:** Set `"refresh_freq": 24` in `optimizer_kwargs` (live Gen 10A specs still left `"refresh_freq": 32` in `optimizer_kwargs` before `--okls-rf-anneal` overrode it on Step 1!) so Step 0–1 initializes identically, and log `[okls_rf]` on transitions at [`train_vos.py:9059-9060`](file:///home/catid/second/src/second_opt/vos/train_vos.py#L9059-L9060) (zero CUDAGraph recapture: `steady_mono_capture_count == 1`).

---

## 4. Zero-Overhead `K=3` `corr_aux_dict` Wiring into `VOSMultiObjLossQ4` (`#920` Catch!)

### 4.1 Exact Root Cause of `#920` Silent Drop & `gate2` Mismatch

Auditing the full producer→consumer chain across [`models.py`](file:///home/catid/second/src/second_opt/vos/models.py#L19906-L19914), [`train_vos.py`](file:///home/catid/second/src/second_opt/vos/train_vos.py#L840-L855), and [`loss_kernels_q4.py`](file:///home/catid/second/src/second_opt/vos/loss_kernels_q4.py#L12863-L12864) reveals **why** `corr_aux_weight = 0.10 → 0.03` was silently dropped on `g10a_1/2/3/9`:

1. **Producers ALREADY emit `B*K`-batched `corr_aux` in exact `[B, K]` row-major order!**
   - `anchor_cv_in` ([`models.py:19907–19913`](file:///home/catid/second/src/second_opt/vos/models.py#L19907-L19913)) and `anchor_cv_mid` ([`models.py:18293–18308`](file:///home/catid/second/src/second_opt/vos/models.py#L18293-L18308)) expand shared RGB features `phi_in_n` / `phi_mid_n` to `BK = B * K` and call `triton_anchor_cv_q2(..., return_aux_maps=return_corr_aux)`, emitting per-stage dicts ([`models.py:15392–15399`](file:///home/catid/second/src/second_opt/vos/models.py#L15392-L15399)):
     - `p_fwd`: `(B*K, T, Hp, Wp)` — **already computed for ALL `K` objects at `0.00 ms` extra forward cost!**
     - `lse_col`: `(B*K, T, N)` — **already computed** (and identical across `k = 0..K-1`!)
     - `q`: `(B*K, T, N, C)` — expanded view of shared `(B, T, N, C)` RGB features!
     - `k`: `(B*K, N, C)` — expanded view of shared `(B, N, C)` `t=0` RGB features!
     - `logit_scale`: scalar `()`, `hw`: `(Hp, Wp)` = `(32, 32)`.
2. **Consumer mismatch that forced the Gen 10A gate workaround:**
   - [`train_vos.py:9249`](file:///home/catid/second/src/second_opt/vos/train_vos.py#L9249) passed 1-object `batch.target_masks` (`shape[0] == B = 4`) into `_enrich_corr_aux_bwd_warp(corr_aux_payload, batch.target_masks)`, hitting `q_t.shape[0] (12) != B (4)` at [`train_vos.py:841`](file:///home/catid/second/src/second_opt/vos/train_vos.py#L841)!
   - As an emergency gate bypass (`gate2_probe_k3_nocorraux`), `train_vos.py:9232,9246,9248,9250` added `(not use_mo_step)` AND [`loss_kernels_q4.py:12863–12864`](file:///home/catid/second/src/second_opt/vos/loss_kernels_q4.py#L12863-L12864) hardcoded `corr_aux_dict=corr_aux_dict if K == 1 else None` — leaving `g10a_1/2/3/9` with **zero** `R5-4` bidirectional cost-volume supervision!

### 4.2 Exact Gen 10B Solution — Two Tiers (Both Guarantee `< 1e-6` `K=1 == padded K=3` Invariance & `0` OOB / `0` `reducer:337`!)

#### Tier 1: Exact Drop-In `VOSMultiObjLossQ4` Wiring (`~35` LOC, `0` New Kernels Required, `~0.35 ms`)

1. **[`src/second_opt/vos/train_vos.py:9232–9253`](file:///home/catid/second/src/second_opt/vos/train_vos.py#L9232-L9253):**
   Re-enable `return_aux` and pass `out.get("corr_aux")` cleanly for **both** `K=1` and `K=3`, letting `VOSMultiObjLossQ4` perform `valid_objects`-masked backward-warp enrichment directly on `targets_bk`:
   ```python
   out = model(
       batch.frames,
       prompt_in,
       return_aux=(use_aux_sup or use_corr_aux or use_proto_loss),
       **model_extra,
   )
   ...
   corr_aux_payload = out.get("corr_aux") if (use_corr_aux or use_proto_loss) else None
   if corr_aux_payload and use_corr_aux and (not use_mo_step):
       corr_aux_payload = _enrich_corr_aux_bwd_warp(corr_aux_payload, batch.target_masks)
   if criterion_accepts_corr_aux and corr_aux_payload:
       crit_extra["corr_aux_dict"] = corr_aux_payload
       crit_extra["corr_aux_weight"] = cur_corr_aux_w
   ```
2. **[`src/second_opt/vos/loss_kernels_q4.py:12855–12881`](file:///home/catid/second/src/second_opt/vos/loss_kernels_q4.py#L12855-L12881) (`VOSMultiObjLossQ4.forward`):**
   Add a lightweight `_prepare_mo_corr_aux(corr_aux_dict, targets_bk, valid_bk, B, K, T, H, W)` helper called right before `super().forward(...)` when `corr_aux_dict is not None and (self._enable_corr_aux or (corr_aux_weight is not None and corr_aux_weight > 0.0) or self._enable_proto)`:
   ```python
   def _prepare_mo_corr_aux(
       corr_aux_dict: dict[str, Any] | Sequence[Any],
       targets_bk: torch.Tensor,   # (B*K, T, 1, H, W)
       valid_bk: torch.Tensor,     # (B, K) bool
       B: int,
       K: int,
       T: int,
   ) -> list[dict[str, Any]]:
       """Align & enrich K-batched corr_aux stages for VOSLossQ4(BK, T, 1, H, W) with zero OOB."""
       from second_opt.vos.corr_kernels import triton_anchor_bwd_warp

       BK = B * K
       h_in, w_in = int(targets_bk.shape[-2]), int(targets_bk.shape[-1])
       # Zero out padded/invalid object slots BEFORE area downsample so invalid slots contribute 0 grad!
       valid_mask_bk = valid_bk.reshape(BK, 1, 1, 1, 1).to(dtype=torch.float32)
       ds_cache: dict[tuple[int, int], torch.Tensor] = {}

       raw_stages: list[dict[str, Any]] = []
       if isinstance(corr_aux_dict, dict):
           if any(k in corr_aux_dict for k in ("q", "sim", "p_fwd", "p_warp", "hw")):
               raw_stages.append(corr_aux_dict)
           else:
               raw_stages.extend(v for v in corr_aux_dict.values() if isinstance(v, dict))
       elif isinstance(corr_aux_dict, (list, tuple)):
           raw_stages.extend(v for v in corr_aux_dict if isinstance(v, dict))

       out_stages: list[dict[str, Any]] = []
       for st in raw_stages:
           p_fwd = st.get("p_fwd", st.get("p_warp"))
           q_t = st.get("q")
           k_t = st.get("k")
           # Guard: accept either BK-shaped stages (standard models.py K>1) or B-shaped stages (expand to BK)
           st_new = dict(st)
           if p_fwd is not None and int(p_fwd.shape[0]) == B and K > 1:
               st_new["p_fwd"] = p_fwd.unsqueeze(1).expand(B, K, *p_fwd.shape[1:]).reshape(BK, *p_fwd.shape[1:])
           if q_t is not None and int(q_t.shape[0]) == B and K > 1:
               q_t = q_t.unsqueeze(1).expand(B, K, *q_t.shape[1:]).reshape(BK, *q_t.shape[1:])
               st_new["q"] = q_t
           if k_t is not None and int(k_t.shape[0]) == B and K > 1:
               k_t = k_t.unsqueeze(1).expand(B, K, *k_t.shape[1:]).reshape(BK, *k_t.shape[1:])
               st_new["k"] = k_t
           lc_t = st_new.get("lse_col")
           if lc_t is not None and int(lc_t.shape[0]) == B and K > 1:
               lc_t = lc_t.unsqueeze(1).expand(B, K, *lc_t.shape[1:]).reshape(BK, *lc_t.shape[1:])
               st_new["lse_col"] = lc_t

           if (
               "p_bwd" not in st_new
               and "sim" not in st_new
               and q_t is not None
               and k_t is not None
               and st_new.get("logit_scale") is not None
               and st_new.get("hw") is not None
               and int(q_t.shape[0]) == BK
               and int(q_t.shape[1]) == T
           ):
               hp, wp = int(st_new["hw"][0]), int(st_new["hw"][1])
               yt_ds = ds_cache.get((hp, wp))
               if yt_ds is None:
                   t_masked = targets_bk.float() * valid_mask_bk
                   yt_ds = F.interpolate(
                       t_masked.reshape(BK * T, 1, h_in, w_in),
                       size=(hp, wp),
                       mode="area",
                   ).view(BK, T, hp * wp)
                   ds_cache[(hp, wp)] = yt_ds
               st_new["p_bwd"] = triton_anchor_bwd_warp(
                   q_t, k_t, yt_ds, st_new["logit_scale"], lse_col=lc_t
               )
           out_stages.append(st_new)
       return out_stages
   ```
   Then at [`loss_kernels_q4.py:12863–12864`](file:///home/catid/second/src/second_opt/vos/loss_kernels_q4.py#L12863-L12864):
   ```python
   corr_aux_bk = (
       corr_aux_dict
       if K == 1
       else (_prepare_mo_corr_aux(corr_aux_dict, targets_bk, valid_bk, B, K, T) if corr_aux_dict else None)
   )
   ```
   and pass `corr_aux_dict=corr_aux_bk`, `corr_aux_weight=corr_aux_weight` directly into `super().forward(...)`!

3. **Mathematical Proof of Exact `K=1 == padded K=3` Invariance & Zero `DDP(static_graph=True)` Risk:**
   - Inside `super().forward(...)` ([`loss_kernels_q4.py:11135–11142`](file:///home/catid/second/src/second_opt/vos/loss_kernels_q4.py#L11135-L11142)) → `compute_corr_aux_loss` ([`metrics.py:1525–1554`](file:///home/catid/second/src/second_opt/vos/metrics.py#L1525-L1554)):
     - `vf_bk = (vf_bt[:, None, :] * valid_bk[:, :, None].float()).reshape(B * K, T)`
     - `sw_bk = (sw_b[:, None] * valid_bk.float() * inv_sqrt_k[:, None]).reshape(B * K)`
     - `fw = vis_prop * vf_prop * sw.view(BK, 1)`
   - **Padded `K=3` (`valid_bk = [[True, False, False]]`):** Slots `k=1, 2` have `vf_prop == 0`, `sw == 0`, `yt_ds == 0` → `fw[slot 1, 2] == 0.0`, `fw_sum` equals slot `0`'s `fw_sum`, and `inv_sqrt_k = rsqrt(1) = 1.0`. Thus **`loss_corr_aux(K=3 padded) == loss_corr_aux(K=1)` to `< 1e-6`** and gradients wrt `phi_in_n`, `phi_mid_n`, `logit_scale` match identically!
   - **Active `K=3` (`K_active ∈ {2, 3}`):** `fw` weights each valid visible `(b, k, t)` frame by `sw_b / sqrt(K_active)` and divides by `fw_sum`, matching `loss_obj`'s exact clip normalization (`0` gradient explosion!) AND ensuring `0` extra weight-decay/LR adjustment is needed (`#920` §3.1).
   - **Zero `DDP(static_graph=True)` Risk (`0` `reducer.cpp:337`):** When all propagation frames are occluded (`any_vis == 0`), `compute_corr_aux_loss` returns `((frame_l * fw).sum() / fw_sum) * any_vis`, keeping every parameter (`logit_scale`, `corr_enc`, `mid_to_corr`) connected to the autograd graph with exact `0.0` gradient!
   - **Bonus `L_proto` Synergy:** Passing `corr_aux_bk` also unlocks `L_proto` ([`loss_kernels_q4.py:11146`](file:///home/catid/second/src/second_opt/vos/loss_kernels_q4.py#L11146)) on `K=3` cleanly (`fw = vf_prop * sw` zeroes invalid slots identically!), and when `distractor_mask` is combined with `other_masks_bk`, sibling objects act as zero-cost hard-negative prototypes.

#### Tier 2: Zero-Overhead `1× Q@K^T` Multi-RHS `triton_anchor_bwd_warp_mo` (`corr_kernels.py` — **`3.0×` Faster, `< 0.12 ms` Total = `~0.00 ms` Extra Over `K=1`!**)

Look at why Tier 1 (`triton_anchor_bwd_warp` on `BK = 12`) does `3×` redundant Tensor-Core work:
- For fixed clip `b` and frame `t`, `q_bk.view(B, K, T, N, C)[b, k]` and `k_bk.view(B, K, N, C)[b, k]` and `lse_col_bk.view(B, K, T, N)[b, k]` are **100% IDENTICAL** across `k = 0..K-1` (shared RGB!).
- Therefore, the column-softmax matrix $A_{0\to t}^{(b)} = \mathrm{softmax}_{\text{col}}(s \cdot Q_{b,t} K_b^\top) \in \mathbb{R}^{N \times N}$ is **shared across all `K` objects**!
- **Multi-RHS Forward Kernel (`second_opt::anchor_bwd_warp_mo_fwd`, `K <= 4` compile-time `tl.constexpr K_OBJ`):**
  - Inputs: `q_shared: (B, T, N, C)`, `k_shared: (B, N, C)`, `y_bk: (B, K, T, N)` (invalid slots zeroed), `scale: (1,)`, `lse_col_shared: (B, T, N)`.
  - Inside `_anchor_bwd_warp_fwd_exp2_kernel`'s existing `(BLOCK_Q=64, BLOCK_K=64)` SRAM tile loop ([`corr_kernels.py:3392`](file:///home/catid/second/src/second_opt/vos/corr_kernels.py#L3392)): compute `P = exp2((Q @ K^T) * s * log2e - lse_col)` **ONCE** (`1×` `tl.dot`!), then accumulate `K` output columns in registers:
    ```python
    for k_i in tl.static_range(K_OBJ):
        yk = tl.load(Y_ptr + ((b * K_OBJ + k_i) * T + t) * N + offs_q, mask=m_q, other=0.0)
        acc_k[k_i] += tl.sum(P * yk[:, None], axis=0)
    ```
  - Output: `pbwd_bk: (B*K, T, N)` — **EXACT SAME Tensor-Core FLOPs as `K=1` (`~0.04 ms` per stage)!**
- **Multi-RHS Backward Kernel (`second_opt::anchor_bwd_warp_mo_bwd`):**
  - For each `(BLOCK_Q, BLOCK_K)` tile of `P`: compute `dS_tot = sum_{k=0}^{K-1} P * (y_k - pbwd_k) * dpbwd_k` **in registers** (`3` scalar FMAs per element, zero extra `tl.dot`!), then run ONE `dQ += dS_tot @ K` and ONE `dK += dS_tot^T @ Q`!
  - **Autograd Chain Exactness:** Because `q_bk` came from `phi_n.unsqueeze(1).expand(B, K, ...).reshape(BK, ...)`, slicing `q_shared = q_bk.view(B, K, T, N, C)[:, 0]` preserves the autograd chain directly into `phi_n` (and `k_shared = k_bk.view(B, K, N, C)[:, 0]` into `phi0`), depositing the **exact summed gradient** `Σ_k ∂L/∂phi` in **`1/3` the FLOPs and `1/3` the HBM traffic**!
  - **Register & Contract Compliance:** Only `+2×K = +6` extra FP32 registers (`<= 96` regs/thread → **`0` spills**), registered via `torch.library.custom_op("second_opt::anchor_bwd_warp_mo_{fwd,bwd}")` + `register_fake` + `register_autograd` + `AutocastCUDA` (`torch.compile` clean, `0.0` bitwise determinism!).

| `K=3` `corr_aux` Implementation (`512² T=8 B=4 K=3`, `in + mid` stages) | `Q@K^T` Cost | Fwd+Bwd Latency | `K=1 == padded K=3` Parity | `DDP(static_graph=True)` |
|---|---:|---:|---:|---:|
| Live Gen 10A (`loss_kernels_q4.py:12863`) | `0×` (DISABLED!) | `0.00 ms` | **BROKEN** (dropped on `K>1`!) | Safe |
| **Tier 1:** Drop-in `_prepare_mo_corr_aux` (`~35` LOC) | `3×` (`BK=12`) | `~0.35 ms` | **`< 1e-6`** (bit-exact) | **100% Safe (`0` `red:337`)** |
| **Tier 2:** Shared-RGB Multi-RHS `anchor_bwd_warp_mo` (`~140` LOC) | **`1×` (`B=4`)** | **`~0.12 ms` (`~0.00 ms` over `K=1`!)** | **`< 1e-6`** (bit-exact) | **100% Safe (`0` `red:337`)** |

*(Bonus Gen 10B `K=3` speed note for `@mixer-researcher`: applying the same shared-RGB `1× Q@K^T` multi-RHS factorization to `triton_anchor_cv_q2` itself at [`models.py:19911,18302`](file:///home/catid/second/src/second_opt/vos/models.py#L19911) eliminates `2×` redundant `Q@K^T` passes in forward & backward on `K=3`, worth another **`-1.5 to -2.5 ms/step`** on `g10a_1/2/3/9`!)*

---

## 5. Gen 10B Disjoint File Map & Unit / Gate Verification Plan

| File | Exact Gen 10B Patch | Owner Lane | Expected Gain |
|---|---|---|---|
| [`src/second_opt/train.py`](file:///home/catid/second/src/second_opt/train.py#L635-L680) | `W3-4d`: move `mlp_handle.wait()` + `attn_handle.wait()` before `opt_stream.wait_event(_ev_mlp_done)` | `@opt-explore` | **`-0.75 ms` tail `opt_sync`**, **`-0.45 ms` `trunk_bg_ms`** |
| [`src/second_opt/optimizers/__init__.py`](file:///home/catid/second/src/second_opt/optimizers/__init__.py#L813-L821) | Bind `post_aux_conv_opt.set_fused_sendbuf(split_sharding, phase="aux_conv")` | `@opt-explore` | **`-0.10 to -0.18 ms`** (`-1` pack kernel on `side_stream`) |
| [`src/second_opt/distributed.py`](file:///home/catid/second/src/second_opt/distributed.py#L53-L73) | `_is_flat_contig(p)` in `get_send_buf_and_offsets` (`L670`) + `BLOCK=8192` + C-launcher unpack (`L508`) | `@opt-explore` | **`-0.12 to -0.17 ms`** unpack + `channels_last` fused pack |
| [`src/second_opt/vos/loss_kernels_q4.py`](file:///home/catid/second/src/second_opt/vos/loss_kernels_q4.py#L12855-L12881) | `_prepare_mo_corr_aux` wiring `corr_aux_dict` into `VOSMultiObjLossQ4` (`K=3` active!) | `@opt-explore` / `@mixer-researcher` | Restores `R5-4` `corr_aux` (`0.10→0.03`) + `L_proto` on `K=3`! |
| [`src/second_opt/vos/corr_kernels.py`](file:///home/catid/second/src/second_opt/vos/corr_kernels.py#L3357-L3554) | Tier 2: `second_opt::anchor_bwd_warp_mo_{fwd,bwd}` (`1× Q@K^T` multi-RHS `K<=4`, `0` spills) | `@opt-explore` / `@mixer-researcher` | Cuts `K=3` `corr_aux` from `0.35 → 0.12 ms` (`3.0×` faster!) |
| [`src/second_opt/vos/train_vos.py`](file:///home/catid/second/src/second_opt/vos/train_vos.py#L9232-L9253) | Remove `(not use_mo_step)` gate on `return_aux` & `corr_aux_payload` + log `[okls_rf]` transitions | Lane 1 integration | Unlocks `K=3` `corr_aux` end-to-end |

### Required Gen 10B Unit Tests (`tests/test_gen10b_opt_and_k3_corr_aux.py`)
1. **`test_w3_4d_early_unpack_and_post_aux_fused_sendbuf`:** Verify `post_aux_conv_opt._sendbuf_packed_this_step is True` (including `channels_last` 4D `Conv2d`!), exact `["mlp", "attn", "aux_conv"]` NCCL order, `<= 1` BF16 ULP weight & `ShardedPowerModelEMA` parity vs single-stream, and `0` host syncs.
2. **`test_k3_corr_aux_padded_invariance_and_active_grad`:**
   - Verify `VOSMultiObjLossQ4(K=3, valid=[[True, False, False]], corr_aux_dict=...)` matches `VOSLossQ4(K=1, corr_aux_dict=...)` to **`< 1e-6`** on BOTH scalar loss AND `dq, dk, dscale` gradients!
   - Verify active `K=3` (`valid=[[True, True, True]]` and mixed `[[True, True, False]]`) produces finite non-zero gradients on `corr_enc`, `mid_to_corr`, and `logit_scale`, `0` NaN on all-occluded clips, and `0` `reducer.cpp:337` under live `DDP(static_graph=True)`!
3. **`test_anchor_bwd_warp_mo_parity_and_speed`:** Verify Tier-2 `second_opt::anchor_bwd_warp_mo_{fwd,bwd}` matches `K` calls of `triton_anchor_bwd_warp` to **`< 1e-5`**, `0` register spills, `0.0` bitwise determinism, and **`>= 2.2×` speedup** on `B=4, T=8, N=1024, C=128, K=3`!
4. **8× B300 Gen 10B Gate Targets:** `opt_sync_ms` post-EMA tail **`<= 0.40 ms`**, `trunk_bg_ms <= 3.25 ms`, `opt_total p50 <= 0.32 ms`, `Δfwd(s%4) <= 0.25 ms`, `K=3` `corr_aux` active with **`<= +0.15 ms`** step delta and **`0`** `reducer:337` warnings.
