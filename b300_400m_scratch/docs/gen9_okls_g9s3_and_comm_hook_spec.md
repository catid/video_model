# Gen 9A Code-Ready Implementation Spec: `G9-S3` 8-Way Staggered OKLS, Zero-Read DDP-Hook `FusedGPUZClip`, `C2` FP8 Comm Analysis & Gen 9 Phase-2 Routing Contract

**Author:** `opt-explore`  
**Status:** Code-Ready Spec (Prepared under `#802` code freeze while `gen8b_full` runs; `0` GPU use, `0` source edits)  
**Target Branch:** Gen 9A post-`gen8b_full` build sprint  
**Cross-References:** `docs/gen9_optimizer_schedule_and_swa_frontier.md` (`#798`), `docs/gen9_sub95ms_8gpu_roadmap.md` (`#794`), `docs/gen9_frontier_architecture_vision.md` (`#793`), `docs/gen9_q1_regression_and_sub85ms.md` (`#797`)  
**Policy:** 100% from-scratch (zero pretrained backbones, zero `RMSNorm2D`, zero `TrunkCUDAGraph`)

---

## 1. Executive Summary & Non-Overlapping Impact Table

This specification provides exact, line-numbered diffs, Triton kernel designs, synchronization/edge-case proofs, and acceptance tests for the three optimizer/communication items in Gen 9A:

| Item | Files Touched (Gen 9A) | Current Bottleneck (Verified in Live Code) | Expected 8× B300 Impact | Risk & Gate |
| :--- | :--- | :--- | :--- | :--- |
| **`G9-S3`** 8-Way Staggered OKLS (`n_chunks=8, q_ref=32`) | `src/second_opt/optimizers/okls.py`, `src/second_opt/optimizers/__init__.py` | `okls.py:1400` hard-caps `n_chunks = min(4, total_count // 2)` → refreshes `2` of `8` `2048²` factors every `6` steps (`~13.5 ms` burst → `+8.14 ms` `fwd` spill, `+1.36 ms/st` amortized) | **`-1.10 to -1.35 ms/st`** (`0.00 ms` `fwd` spill at `512²`, `-25%` Cholesky FLOPs, `0` syncs, `steady_mono_capture_count == 1`) | **LOW** (`#798` proved `β₂^(-32)=5.49`, `γ_max=0.2843`; `(24, 8)` zero-staleness toggle included) |
| **`A5`** Zero-Read DDP-Hook `FusedGPUZClip` + Fused BF16 Pack/Unpack | `src/second_opt/vos/ema_clip.py`, `src/second_opt/vos/train_vos.py` | PyTorch 2.15 has **no C++ `BF16_COMPRESS` hook** (`_distributed_c10d.pyi:22-25`); Python `bf16_compress_hook` runs 2 pack kernels + 1 unpack kernel + `FusedGPUZClip` re-reads `1.58 GB` FP32 grads (`~0.60 ms`) | **`-0.55 to -0.65 ms/st`** (ZClip `0.60 → 0.015 ms`) + **`-0.25 to -0.45 ms/st`** (1-launch BF16 pack + `bucket_cap_mb=64` halving GIL callbacks `50 → 26`) | **LOW** (bit-exact `NaN/Inf` skip, `grad_accum` `no_sync` & `is_profile_allreduce` auto-fallback) |
| **`A5-NVLS`** `NCCL_NVLS_ENABLE=1` Gate | Launch env / `scripts/` | Currently forced `NCCL_NVLS_ENABLE=0` (`train_vos.py:6`), forfeiting NVSwitch-4 in-switch SHARP `BF16 SUM` | **`-0.80 to -1.50 ms/st`** (`792 MB` vs `1,385 MB` ring TX/GPU) | **MED** (mandatory 200-step 8× B300 hang/parity stress gate) |
| **`C2`** Per-Bucket FP8-E4M3 Comm Hook | Conditional (`train_vos.py` / `ema_clip.py` only if `NVLS=0` forced) | **Critical catch:** NCCL 2.30 lacks FP8 `all_reduce`, and FP8 `all_gather` sends **`2.0×` MORE bytes** (`2,770 MB`) than `BF16 all_reduce` (`1,385 MB`). Only 2-phase `A2A+AG` cuts wire (`714 MB`) | **DO NOT ENABLE IF `NVLS=1` PASSES** (`BF16 NVLS` dominates in wire, latency, and precision); fallback spec + mixed-bucket side-car guardrail provided | **HIGH** (double quantization + mixed-bucket `RMSNorm` trap solved via per-slice side-car) |
| **Gen 9 Phase-2 Routing** (`mid_corr_block.obj_dist_q8` & `decoder.s8_win_fusion`) | Model tags (`_no_weight_decay=True`) + optional 1-line `common.py` token | Verified `partition_vos_model` (`models.py:16789`) preserves `48/48` trunk ZeRO-1 `[6]*8` balance, but `gate_fg`/`gate_bg`/`base_queries` lack `_no_weight_decay=True` protection! | **`0.00 ms` exposed `opt_p50`** (100% routed to Phase-2 8-way sharded `post_aux_conv_opt` + auto-sharded EDM2/SWA) | **P0 CATCH RESOLVED** (mandatory `_no_weight_decay=True` tags documented below) |

---

## 2. `G9-S3`: 8-Way Staggered OKLS Refresh (`n_chunks=8, refresh_freq=32`) + Optional 2-Stream Pole Split

### 2.1 Root Cause in Live `okls.py`

On `hyena_eomt_b300_gdn2` (8 ranks, `48` trunk matrices = `6` per rank = `4` OKLS `2048×2048` mixer matrices + `2` NorMuon MLP matrices per rank), the single `dim=2048` OKLS `_DimBucket` contains `total_count = 8` Kronecker factors (`4` left + `4` right).

In live `src/second_opt/optimizers/okls.py:1399-1404`:
```python
if self.staggered_refresh:
    n_chunks = min(4, max(1, total_count // 2)) if total_count >= 2 else 1
    stag_slices = [
        slice((i * total_count) // n_chunks, ((i + 1) * total_count) // n_chunks)
        for i in range(n_chunks)
    ]
```
The hard `min(4, max(1, total_count // 2))` cap forces `n_chunks = 4` (`2` factors = `12` `2048×2048` Cholesky inverses + `materialize_poles` per staggered event ≈ `13.5 ms` on `opt_stream`). Because the pre-trunk `stem + corr_enc` shadow window at `512²` is only `~5.5–6.0 ms`, every 6th step stalls `blocks[0]` by **`+8.14 ms`** (`+1.36 ms/step` amortized; `+10.1 ms` at `256²/384²`).

### 2.2 Exact Line-by-Line Code Changes

#### File 1: `src/second_opt/optimizers/okls.py`

1. **`OKLSOptimizer.__init__` (`okls.py:1002-1005`, `1056-1058`, `1106-1109`):** Add `stag_max_chunks: int = 8` and `split_pole_streams: bool = False` (opt-in microbench toggle):
```python
        use_tma_syrk: bool = True,
        exact_cov_every: int = 1,
        staggered_refresh: bool = False,
        stag_max_chunks: int = 8,
        split_pole_streams: bool = False,
    ) -> None:
```
Validation right after `okls.py:1057`:
```python
        if int(stag_max_chunks) < 1:
            raise ValueError(f"stag_max_chunks must be >= 1, got {stag_max_chunks}")
```
Attribute assignment right after `okls.py:1108`:
```python
        self.staggered_refresh: bool = bool(staggered_refresh)
        self.stag_max_chunks: int = int(stag_max_chunks)
        self.split_pole_streams: bool = bool(split_pole_streams)
```

2. **Chunk slicing in `_get_or_build_plan` (`okls.py:1399-1404`):** Replace `min(4, max(1, total_count // 2))` with:
```python
                if self.staggered_refresh:
                    n_chunks = min(self.stag_max_chunks, total_count) if total_count >= 1 else 1
                    stag_slices = [
                        slice((i * total_count) // n_chunks, ((i + 1) * total_count) // n_chunks)
                        for i in range(n_chunks)
                    ]
```
Behavior across shapes:
- `total_count = 8, stag_max_chunks = 8` → `n_chunks = 8`, `stag_slices = [slice(0,1), ..., slice(7,8)]` (**`1` factor = `6` poles per refresh**).
- `total_count = 8, stag_max_chunks = 4` → `n_chunks = 4`, exact Gen 8B backward-compatible ablation toggle (`2` factors/refresh).
- `total_count = 4, stag_max_chunks = 8` → `n_chunks = 4` (`1` factor/refresh).
- `total_count = 16, stag_max_chunks = 8` → `n_chunks = 8` (`2` factors/refresh).

3. **Schedule math in `step()` (`okls.py:2944-2954`):** **NO CHANGE REQUIRED.** Live code already computes:
```python
n_chunks = max(1, len(db.stag_slices))
stag_period = max(1, (self.refresh_freq + n_chunks - 1) // n_chunks)
```
- At `(refresh_freq=32, stag_max_chunks=8)` → `stag_period = (32 + 7) // 8 = 4` (`1` factor every `4` steps).
- At `(refresh_freq=24, stag_max_chunks=8)` → `stag_period = (24 + 7) // 8 = 3` (`1` factor every `3` steps — **zero-staleness toggle**!).
- Note: When `exact_cov_every == 1` (mandatory Gen 9 default), `do_stag = (cur_step % stag_period == 0)`.

4. **Optional 2-Stream Pole Split inside `_refresh_it_cancels_slice_` (`okls.py:2152-2174`):**

   **Stream-Safety Audit (Verified in `it_cancels.py:2300-2392`):**  
   `schur_chol_inv_static_ws` does **NOT** mutate a global shared workspace dict — lines `2329-2330` allocate fresh per-call transient `buf_a, buf_b` (`persist_workspace=False`), and `_get_eye` is a read-only identity cache. Concurrent execution of `batched_cholesky_inv_refresh` on two CUDA streams on the same device is therefore **100% race-free**.

   **Why `split_pole_streams` MUST default to `False` until 1-GPU + 8-GPU B300 verification:**
   - For `M = 1, q = 6, r = 2048` (`schur_min_block = 256` from `train_vos.py:5145`; also benchmark `schur_min_block = 512` which is 2-level recursion vs 3-level!):
     - The leaf cuSOLVER `cholesky_ex` + `solve_triangular` on `(6, 256, 256)` under-utilizes B300's 148 SMs (`< 30%` occupancy); splitting into `2 × (3, 2048, 2048)` across `plan.refresh_streams[:2]` overlaps the serial cuSOLVER leaf calls (`~6.7 ms → ~4.8–5.3 ms` isolated).
     - **Contiguity & SM-contention caveat:** `P_sl[:, :3]` and `P_sl[:, 3:]` are contiguous **ONLY when `M == 1`** (`P_sl.shape == (1, q, r, r)`). Furthermore, during `fwd` overlap, `opt_stream` shares B300's 148 SMs with `main_stream` (`stem + corr_enc`), so 2 concurrent streams could steal SMs from `stem + corr_enc`.
   - Exact guarded implementation in `_refresh_it_cancels_slice_` (`okls.py:2155-2173`):
```python
        M_sl = int(s_norm.shape[0])
        q_cnt = int(sigmas.shape[0])
        can_split_poles = (
            self.split_pole_streams
            and M_sl == 1
            and q_cnt >= 4
            and plan.is_single_cuda_device
            and not torch.cuda.is_current_stream_capturing()
        )
        if can_split_poles:
            while len(plan.refresh_streams) < 2:
                plan.refresh_streams.append(torch.cuda.Stream(device=plan.device))
            mid = q_cnt // 2
            main_stream = torch.cuda.current_stream(device=plan.device)
            ev_start = torch.cuda.Event()
            ev_start.record(main_stream)
            done_events: list[torch.cuda.Event] = []
            for st, p_slice in zip(plan.refresh_streams[:2], (slice(0, mid), slice(mid, q_cnt))):
                st.wait_event(ev_start)
                with torch.cuda.stream(st):
                    batched_cholesky_inv_refresh(
                        s_norm,
                        shifts=sigmas[p_slice],
                        out=P_sl[:, p_slice],
                        out_bf16=P_bf16_sl[:, p_slice] if P_bf16_sl is not None else None,
                        already_sym=True,
                        min_block=self.schur_min_block,
                        check_info=do_check_info,
                    )
                    ev = torch.cuda.Event()
                    ev.record(st)
                    done_events.append(ev)
            for ev in done_events:
                main_stream.wait_event(ev)
        else:
            batched_cholesky_inv_refresh(
                s_norm,
                shifts=sigmas,
                out=P_sl,
                out_bf16=P_bf16_sl,
                already_sym=True,
                min_block=self.schur_min_block,
                check_info=do_check_info,
            )
        if materialize_q and Q_bf16_sl is not None and P_bf16_sl is not None:
            materialize_poles(
                P_sl,
                weights,
                c0,
                use_bf16_bmm=True,
                P_bf16=P_bf16_sl,
                out_dtype=torch.bfloat16,
                out=Q_bf16_sl,
            )
```
   - **Note on `symmetrize_inplace_(S_sl)` (`okls.py:2146`):** With `use_tma_syrk=True`, `fused_bf16_syrk_ema_(..., assume_symmetric_s=True, use_tma=True)` already keeps `db.S` bitwise symmetric (`0.0` asymmetry). Keeping `symmetrize_inplace_(S_sl)` costs `< 0.03 ms` for `1 × 2048²` and guarantees safety on non-TMA / Step-0 / CPU paths — keep it unconditionally.
   - **Note on `schur_min_block` (`train_vos.py:5145`):** Currently `train_vos.py:5145` passes `schur_min_block=256` (3 recursion levels for `r=2048`), whereas `it_cancels.py:2302` (`schur_chol_inv_static_ws`) notes `min_block=512` is optimal 2-level recursion for `r=2048` on B300. Benchmark `schur_min_block ∈ {256, 512}` × `split_pole_streams ∈ {False, True}` on `M=1, q=6, r=2048` in a 10-second 1-GPU microbench before locking Gen 9A defaults!

5. **Kwargs Forwarding (`okls.py:4071`, `optimizers/__init__.py:383, 701`):**
   Forward in `_build_okls_hybrid` (`okls.py:4071`), `_build_hyb_norokls_normuon` (`__init__.py:383`), and `build_hyb_norokls_v3_1s_optimizer` (`__init__.py:701`):
```python
            staggered_refresh=bool(kwargs.get("staggered_refresh", False)),
            stag_max_chunks=int(kwargs.get("stag_max_chunks", 8)),
            split_pole_streams=bool(kwargs.get("split_pole_streams", False)),
```

### 2.3 Verification of All 5 Mandatory `G9-S3` Invariants

1. **`exact_cov_every = 1`:** `do_exact_syrk` (`okls.py:2931-2935`) is unconditionally `True`, so `syrk_key == True` on every steady step and exact covariance tracking runs every step with zero sketch staleness.
2. **Step-90% `curv_flush = True` (`on_precision_switch()` at `train_vos.py:6250-6251` & `okls.py:1185-1196`):**
   - Verified end-to-end in live `okls.py`:
     - `on_precision_switch()` sets `plan.force_refresh = True` without mutating `db.dt_vec`.
     - Next `step()` exits `is_fast_steady` (`okls.py:2891`), enters general path (`L3204`).
     - Phase 1 (`L3349-3355`) ALREADY uses exact per-factor `db.dt_vec` (`eta_prev = db.s0_rsqrt * beta2**(-0.5 * db.dt_vec)`) before calling `fused_bf16_syrk_ema_(..., use_tma=self.use_tma_syrk)` (`L3524, 3537`).
     - Phase 2 (`L3601-3629`) runs full `_refresh_it_cancels_buckets_` with `do_check_info=True` (`L2071`), resetting `db.dt = 0`, `db.dt_vec = [0] * db.count`, `db.stag_cursor = 0` (`L2063-2065`), and clearing `plan.force_refresh = False` (`L3629`).
     - Phase 3 (`L3664-3673`) re-materializes `db.Q_bf16` for all `8` factors.
     - Step `t+1` immediately re-enters `is_fast_steady` and replays the SAME pre-captured `steady_mono_graph` (`steady_mono_capture_count` stays `== 1`). The last slice (`idx=7`) waits at most `4 + 7×4 = 32` steps before its first staggered refresh — strictly within `refresh_freq = 32`.
3. **`use_tma_syrk = True` (2D-TMA SYRK+EMA):** Active in both steady-state (`okls.py:2336, 2377, 2470, 2502`) and `force_refresh` (`okls.py:3429, 3469, 3532, 3545`), maintaining `0.0` bitwise symmetry and `SMEM = 98,352 B <= 99 KB`.
4. **`steady_mono_capture_count == 1`:** `graph_meta` (`okls.py:3038-3069`) is invariant to `db.stag_cursor`, `db.dt_vec`, and `stag_max_chunks`. `_refresh_it_cancels_slice_` executes BEFORE `mono_entry[0].replay()` (`okls.py:2959` vs `3106`), mutating `db.P`, `db.P_bf16`, `db.Q_bf16`, `db.s0`, `db.s0_rsqrt` strictly in-place at fixed static addresses, while `db.stag_ring.copy_to_device(...)` streams per-factor scalars into static `db.stag_scalars_buf`.
5. **`check_info = False` (Zero Host-Device Syncs):** `_refresh_it_cancels_slice_` (`okls.py:2153`) sets `do_check_info = bool(db.has_degenerate_anchor or self.pole_lmin < 1e-5)` → strictly `False` in steady state (`pole_lmin=1e-4`), guaranteeing `0` CUDA syncs per staggered refresh.

### 2.4 `#798` Stability Bounds Summary (`OKLS_DEFAULT_BETA2 = 0.9482`, `okls.py:419`)

| Config `(refresh_freq, stag_max_chunks)` | `stag_period` | Factors / Refresh | Poles (`q=6`) | Burst (`opt_stream`) | `512²` `fwd` Spill | `max_dt` (`mean_dt`) | `β₂^(-max_dt)` | `γ_max` | `η_max` | Anchor Mass `β₂^(max_dt)` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `(24, 4)` (Gen 8B live) | 6 | 2 | 12 | `~13.5 ms` | **`+8.14 ms`** | 24 (12.5) | 3.58 | 0.1856 | 1.893 | 27.9% |
| `(24, 8)` (Gen 9A zero-staleness toggle) | 3 | 1 | 6 | `~6.7 ms` (`~4.9 ms` 2-str) | `~0.0–0.7 ms` | 24 (12.5) | 3.58 | 0.1856 | 1.893 | 27.9% |
| **`(32, 8)` (Gen 9A recommended)** | **4** | **1** | **6** | **`~6.7 ms` (`~4.9 ms` 2-str)** | **`0.00 ms`** | **32 (16.5)** | **5.49** | **0.2843** | **2.342** | **18.2%** |
| `(48, 8)` (NOT recommended) | 6 | 1 | 6 | `~6.7 ms` | `0.00 ms` | 48 (24.5) | 12.86 | 0.6660 | 3.586 | 7.8% |

---

## 3. `A5`: Zero-Read DDP-Hook `FusedGPUZClip` & C++ vs Triton BF16 Comm Hook

### 3.1 Live PyTorch 2.15 & Repo Audit (Critical Finding)

Inspecting `.venv/lib/python3.13/site-packages/torch/_C/_distributed_c10d.pyi:22-25` and `default_hooks.py:57-94` reveals two critical facts:

1. **PyTorch 2.15 has NO C++ `BuiltinCommHookType.BF16_COMPRESS`:**
   ```python
   class BuiltinCommHookType(Enum):
       ALLREDUCE = ...
       FP16_COMPRESS = ...
   ```
   `FP16_COMPRESS` cannot be used safely under BF16 training without dynamic loss scaling (overflow > `65504`, underflow < `6e-5`). Thus a true 0-GIL C++ BF16 hook would require compiling a custom `torch::distributed::c10d::CommHookInterface` C++ extension.
2. **Stock `ddp_default_hooks.bf16_compress_hook` (`train_vos.py:5107`, `default_hooks.py:71-79`) wastes 3 full-model HBM passes per step:**
   - **Pack (`default_hooks.py:71`):** `compressed_tensor = buffer.to(torch.bfloat16).div_(world_size)` launches **TWO kernels** (`FP32→BF16` copy + in-place `BF16` `.div_(8)` = extra `792 MB` read + `792 MB` write) plus a caching-allocator allocation on every bucket.
   - **Unpack (`default_hooks.py:78`):** `buffer.copy_(value)` reads `792 MB` BF16 and writes `1,583 MB` FP32.
   - **Post-backward `FusedGPUZClip.compute_clip_scale()` (`train_vos.py:6657`, `ema_clip.py:1307`):** Re-reads the ENTIRE **`1,583 MB`** FP32 gradient footprint across `~267` tensors (`~0.55–0.65 ms`) solely to compute `sum(g^2)`.

### 3.2 Architecture: 1-Launch Fused Pack + 1-Launch Fused Unpack+`norm²` Triton DDP Hook

Instead of writing a C++ extension first, we eliminate **all 3 redundant HBM passes** directly in a lightweight Python+Triton DDP comm hook while cutting Python GIL callbacks in half via `bucket_cap_mb=64` (`50 → 26` callbacks/step, `~0.25 ms` total CPU callback time mostly hidden off the critical path):

| Stage | Current (`bf16_compress_hook` + `FusedGPUZClip`) | Proposed `A5` Fused Triton BF16+ZClip Hook | HBM Savings (395.7M params) |
| :--- | :--- | :--- | :--- |
| **Pack (pre-AR)** | `buffer.to(bf16)` + `.div_(W)` (2 kernels + alloc) | `_ddp_fp32_to_bf16_scale_kernel` into persistent per-bucket scratch (1 kernel, 0 alloc) | **`-1,583 MB`** (`-792 MB` R + `-792 MB` W) |
| **Collective** | `dist.all_reduce(bf16_buf, SUM, async_op=True)` | Identical `dist.all_reduce(bf16_buf, SUM, async_op=True)` (NVLS-compatible!) | `0` (extra `-593 MB` TX with `NVLS=1`) |
| **Unpack (post-AR)** | `buffer.copy_(bf16_buf)` (1 kernel) | `_ddp_bf16_unpack_and_norm_sq_kernel` (1 kernel: BF16→FP32 store + register `sum(x²)` + `atomic_add`) | `0` (zero extra reads; overlapped inside `bwd`) |
| **Post-`bwd` ZClip** | `_fused_zclip_grid_norm_sq_kernel` (`1,583 MB` read) + `_zclip_finalize_only_kernel` (`~0.60 ms`) | **`_zclip_finalize_only_kernel[(1,)]` ONLY (`~0.015 ms`)** | **`-1,583 MB`** (`-0.55 to -0.65 ms` critical path!) |

*(Precision note: For `W = 8` — or any power of 2 — multiplying by `inv_world_size = 1.0 / W` in FP32 before BF16 round-to-nearest-even is an exact exponent shift with zero mantissa loss and preserves `default_hooks.bf16_compress_hook` overflow immunity.)*

### 3.3 Exact Triton Kernels (`src/second_opt/vos/ema_clip.py`)

Add immediately after `_batched_conditional_grad_scale_kernel` (`ema_clip.py:471`):

```python
    @triton.jit
    def _ddp_fp32_to_bf16_scale_kernel(
        Src_ptr,      # (N,) float32 DDP bucket.buffer()
        Dst_ptr,      # (N,) bfloat16 persistent scratch buffer
        n_el,
        inv_world_size,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_el
        x = tl.load(Src_ptr + offs, mask=mask, other=0.0)
        y = (x * inv_world_size).to(tl.bfloat16)
        tl.store(Dst_ptr + offs, y, mask=mask)

    @triton.jit
    def _ddp_bf16_unpack_and_norm_sq_kernel(
        Src_ptr,      # (N,) bfloat16 all-reduced bucket tensor
        Dst_ptr,      # (N,) float32 DDP bucket.buffer()
        TotalSq_ptr,  # (1,) float32 ZClip _total_sq_buf
        n_el,
        ACCUM_NORM: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_el
        x_f32 = tl.load(Src_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        tl.store(Dst_ptr + offs, x_f32, mask=mask)
        if ACCUM_NORM:
            local_sq = tl.sum(x_f32 * x_f32, axis=0)
            tl.atomic_add(TotalSq_ptr, local_sq)
```
- **Grid & tuning:** `BLOCK = 4096`, `num_warps = 8`, `grid = (triton.cdiv(n_el, 4096),)`. For a `64 MB` FP32 bucket (`16M` elements), `4,096` CTAs saturate B300 HBM3e (`~5.7–6.5 TB/s`) while issuing only `4,096` L2-cached `red.global.add.f32` atomics (`< 2 µs` overhead!).
- **Non-FP32 bucket guard:** If `buffer.dtype != torch.float32` (unexpected mixed-dtype bucket), fall back cleanly to `compressed = buffer.to(torch.bfloat16).div_(world_size)` and `buffer.copy_(val)` + `state.has_non_fp32_bucket = True` (triggering full-scan ZClip fallback for that step).

### 3.4 Exact Hook State & `FusedGPUZClip` Methods (`ema_clip.py` + `train_vos.py`)

#### A. `DDPBF16ZClipHookState` & `bf16_zclip_comm_hook` (`ema_clip.py`)

```python
class DDPBF16ZClipHookState:
    """Persistent state for zero-alloc BF16 DDP AllReduce + zero-read FusedGPUZClip norm^2."""

    def __init__(
        self,
        process_group: dist.ProcessGroup | None,
        zclip: FusedGPUZClip | None,
        *,
        expected_trainable_numel: int,
    ) -> None:
        self.process_group = process_group
        self.zclip = zclip
        self.expected_trainable_numel = int(expected_trainable_numel)
        # Persistent per-(bucket_idx, numel) BF16 scratch buffers -> 0 allocator churn after step 0
        self._bf16_scratch: dict[tuple[int, int], torch.Tensor] = {}
        self.buckets_accumulated: int = 0
        self.accum_numel: int = 0
        self.fallback_required: bool = False

    def reset_step(self) -> None:
        """Reset per-step CPU tracking counters (0 GPU ops in steady state!)."""
        self.buckets_accumulated = 0
        self.accum_numel = 0
        self.fallback_required = False

    def get_bf16_scratch(self, bucket_idx: int, buf: torch.Tensor) -> torch.Tensor:
        key = (int(bucket_idx), int(buf.numel()))
        scratch = self._bf16_scratch.get(key)
        if scratch is None or scratch.device != buf.device:
            # Drop stale entry for this bucket_idx if DDP rebuilt buckets with new size
            stale = [k for k in self._bf16_scratch if k[0] == int(bucket_idx)]
            for k in stale:
                del self._bf16_scratch[k]
            scratch = torch.empty(buf.shape, device=buf.device, dtype=torch.bfloat16)
            self._bf16_scratch[key] = scratch
        return scratch


def bf16_zclip_comm_hook(
    state: DDPBF16ZClipHookState,
    bucket: dist.GradBucket,
) -> torch.futures.Future[torch.Tensor]:
    group = state.process_group if state.process_group is not None else dist.group.WORLD
    world_size = int(group.size())
    buf = bucket.buffer()
    n_el = int(buf.numel())
    can_triton = (
        _HAS_TRITON
        and buf.is_cuda
        and buf.dtype == torch.float32
        and buf.is_contiguous()
        and n_el > 0
    )

    if can_triton:
        compressed = state.get_bf16_scratch(bucket.index(), buf)
        grid = (triton.cdiv(n_el, 4096),)
        _ddp_fp32_to_bf16_scale_kernel[grid](
            buf, compressed, n_el, 1.0 / float(world_size), BLOCK=4096, num_warps=8
        )
    else:
        compressed = buf.to(torch.bfloat16).div_(world_size)
        state.fallback_required = True

    fut = dist.all_reduce(compressed, group=group, async_op=True).get_future()

    def decompress(f: torch.futures.Future[list[torch.Tensor]]) -> torch.Tensor:
        val = f.value()[0]
        accum = bool(
            can_triton
            and state.zclip is not None
            and state.zclip.use_triton
            and val.is_cuda
            and val.dtype == torch.bfloat16
            and val.is_contiguous()
        )
        if can_triton and val.is_cuda and val.dtype == torch.bfloat16 and val.is_contiguous():
            grid_u = (triton.cdiv(n_el, 4096),)
            sq_ptr = state.zclip._total_sq_buf if accum else buf  # unused when ACCUM_NORM=False
            _ddp_bf16_unpack_and_norm_sq_kernel[grid_u](
                val, buf, sq_ptr, n_el, ACCUM_NORM=accum, BLOCK=4096, num_warps=8
            )
            if accum:
                state.buckets_accumulated += 1
                state.accum_numel += n_el
            else:
                state.fallback_required = True
        else:
            buf.copy_(val)
            state.fallback_required = True
        return buf

    return fut.then(decompress)
```

#### B. `FusedGPUZClip.finalize_from_hook_accum()` (`ema_clip.py`, right after `compute_clip_scale` at `L1412`)

```python
    @torch.no_grad()
    def finalize_from_hook_accum(
        self,
        parameters: Iterable[torch.nn.Parameter],
        hook_state: DDPBF16ZClipHookState | None,
        *,
        allow_hook: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Finalize ZClip directly from DDP-hook `_total_sq_buf` (1-CTA, 0 HBM grad reads).

        Automatically falls back to full-grid `compute_clip_scale(parameters)` whenever:
          - non-DDP / `hook_state is None` / `not allow_hook` (e.g. `is_profile_allreduce`)
          - `hook_state.fallback_required` or `buckets_accumulated == 0`
          - `hook_state.accum_numel != hook_state.expected_trainable_numel` (e.g. unused params or
            incomplete bucket coverage)
        """
        can_use_hook = bool(
            allow_hook
            and hook_state is not None
            and not hook_state.fallback_required
            and hook_state.buckets_accumulated > 0
            and hook_state.accum_numel == hook_state.expected_trainable_numel
            and self.use_triton
            and _HAS_TRITON
            and self.device.type == "cuda"
        )
        if can_use_hook:
            self._step += 1
            _zclip_finalize_only_kernel[(1,)](
                self._total_sq_buf,
                self._extra_sq_buf,
                self._step_buf,
                self._mu,
                self._var,
                self._total_norm_buf,
                self._clip_scale_buf,
                self.zmax,
                self.alpha,
                self.max_norm,
                self.min_norm,
                self.warmup_steps,
                HAS_EXTRA=False,
                RESET_TOTAL_SQ=True,   # leaves _total_sq_buf == 0.0 ready for NEXT step!
                GUARD_NONFINITE=self.guard_nonfinite,
            )
            return self._total_norm_buf, self._clip_scale_buf

        # Safety: clear any partial hook accumulation before running the full scan!
        if hook_state is not None and hook_state.buckets_accumulated > 0:
            self._total_sq_buf.zero_()
        return self.compute_clip_scale(parameters)
```

Also add a convenience hook parameter to `FusedGPUZClip.clip(...)` (`ema_clip.py:1463`):
```python
    @torch.no_grad()
    def clip(
        self,
        parameters: Iterable[torch.nn.Parameter],
        *,
        hook_state: DDPBF16ZClipHookState | None = None,
        allow_hook: bool = True,
    ) -> torch.Tensor:
        params_list = list(parameters)
        if hook_state is not None:
            total_norm, _ = self.finalize_from_hook_accum(
                params_list, hook_state, allow_hook=allow_hook
            )
        else:
            total_norm, _ = self.compute_clip_scale(params_list)
        if self.apply_scale:
            self.apply_scale_inplace(params_list)
        return total_norm
```

#### C. Wiring in `src/second_opt/vos/train_vos.py`

1. **Initialization order (`train_vos.py:5105-5108` vs `5457-5478`):**
   - Notice `zclip` is currently constructed at `L5461`, AFTER `model = DDP(...)` at `L5105`!
   - Either construct `DDPBF16ZClipHookState(process_group=None, zclip=None, expected_trainable_numel=sum(p.numel() for p in raw_model.parameters() if p.requires_grad))` at `L5106` and register `model.register_comm_hook(state=ddp_hook_state, hook=bf16_zclip_comm_hook)` when `use_bf16_allreduce and bool(getattr(args, "fused_ddp_zclip_hook", True))`, and then bind `ddp_hook_state.zclip = zclip` at `L5469` right after `zclip = FusedGPUZClip(...)`! (Cleanest: zero reordering of `optimizer` or `ema` init!)
   - **Pre-zero safety:** `FusedGPUZClip.__init__` (`ema_clip.py:1153`) already initializes `self._total_sq_buf = torch.zeros(())`.
2. **Per-step reset (`train_vos.py:6485`, right after `optimizer.zero_grad` and BEFORE `for micro_step in range(ga_int):`):**
   ```python
   if ddp_hook_state is not None:
       ddp_hook_state.reset_step()
   ```
3. **Post-backward finalize (`train_vos.py:6656-6657`):**
   ```python
   if zclip is not None:
       if isinstance(zclip, FusedGPUZClip) and ddp_hook_state is not None:
           grad_norm_t = zclip.clip(
               raw_model.parameters(),
               hook_state=ddp_hook_state,
               allow_hook=(not is_profile_allreduce),
           )
       else:
           grad_norm_t = zclip.clip(raw_model.parameters())
   ```

### 3.5 Complete Edge-Case & Synchronization Proof Matrix

| Edge Case | Verified Mechanism & Exact Proof |
| :--- | :--- |
| **`grad_accum > 1` + `model.no_sync()` (`train_vos.py:6630-6641`)** | Micro-steps `0 .. ga_int-2` run under `model.no_sync()` → DDP comm hook does NOT fire (`buckets_accumulated == 0`). Final micro-step `ga_int - 1` fires the hook ONCE per bucket on the fully accumulated `1/ga_int`-scaled gradients → exact accumulated L2 norm! |
| **`is_profile_allreduce` (`train_vos.py:6650-6653`)** | Passes `allow_hook=False` → bypasses hook accumulator, cleanly runs full-grid `compute_clip_scale()` on the manually all-reduced gradients. |
| **Non-DDP (1-GPU) or `bf16_allreduce=False`** | `ddp_hook_state is None` → existing `compute_clip_scale()` runs unchanged. |
| **DDP `static_graph=True` & Step 0–1 bucket rebuild** | `get_bf16_scratch(bucket.index(), buf)` keys by `(bucket_idx, numel)` and drops stale slabs automatically on bucket rebuild; `accum_numel == expected_trainable_numel` validates 100% parameter coverage on every step (`0` GPU syncs — pure Python integer equality!). |
| **Cross-stream memory ordering (`pack` → NCCL → `decompress` → `_zclip_finalize_only_kernel`)** | 1. `_zclip_finalize_only_kernel` resets `_total_sq_buf = 0.0` at the end of Step `t-1` on `default_stream`, strictly before Step `t` backward.<br>2. `tl.atomic_add(TotalSq_ptr, local_sq)` is a device-wide global atomic; concurrent `decompress` callbacks across buckets/streams are 100% atomic with each other.<br>3. `decompress` returns `buf` as the `Future`'s resolved tensor, so PyTorch C++ `Reducer::finalize_backward()` synchronizes the backward (`default`) stream with EVERY bucket's `decompress` completion event before `scaled_loss.backward()` returns! Thus `_zclip_finalize_only_kernel` on `default_stream` sees 100% of bucket atomics with **0 host syncs**. |
| **`NaN` / `±Inf` gradients (`GUARD_NONFINITE=True`)** | Any `NaN` or `±Inf` in any bucket produces `NaN`/`+Inf` in `x_f32 * x_f32` (`>= 0` always, so `+Inf + (-Inf)` is impossible) → propagates through `tl.sum` and `tl.atomic_add` into `_total_sq_buf` → `_zclip_finalize_only_kernel` evaluates `is_nonfinite = (total_norm - total_norm) != 0.0` (`True` for BOTH `NaN` and `+Inf`), freezes `_mu`/`_var`, writes `clip_scale = 0.0`, and resets `_total_sq_buf = 0.0` for the next step! All 8 ranks receive identical BF16-reduced `NaN`/`Inf` from NCCL `all_reduce`, skipping the step in lockstep via Pass-1 `tl.where(cs == 0.0, 0.0, g * cs)`. |
| **Step-0 / `warmup_steps` / `set_fused_clip_scale`** | Reuses `_zclip_finalize_only_kernel` and static `_clip_scale_buf` address verbatim. Zero changes to `attach_clip_scale_to_optimizer`, `OKLSOptimizer`, `NorMuonOptimizer`, or `CautiousAdamW`. |
| **VRAM footprint of `_bf16_scratch`** | `395.73M × 2 B = 791.5 MB` persistent per GPU (`0.27%` of 288 GB B300 HBM), replacing dynamic caching-allocator churn of identical peak size (`~400–792 MB`) with `0` allocator mutex contention on `pt_autograd_r`. |

### 3.6 `bucket_cap_mb` & `NCCL_NVLS_ENABLE=1` Tuning Protocol (Post-`F1c`)

1. **Sweep `bucket_cap_mb ∈ {32, 64, 128}`** on 8× B300 (`395.73M` params = `1,583 MB` FP32):
   - `32 MB` → `~25` buckets (`50` GIL callbacks/step, finest overlap).
   - **`64 MB` (Gen 9A primary candidate)** → `~13` buckets (`26` GIL callbacks/step, `-48%` GIL overhead; `32 MB` BF16 AR takes only `~0.08–0.14 ms` on B300 NVLink so overlap loss is negligible!).
   - `128 MB` → `~7` buckets (`14` GIL callbacks/step; verify last-bucket `stem` AR tail does not expose `> +0.15 ms`).
   - *When to build a C++ `CommHookInterface` extension (Gen 9B only):* ONLY if Nsight Systems after `bucket_cap_mb=64` still shows `pt_autograd_r` GIL wait `> 0.20 ms/step`.
2. **`NCCL_NVLS_ENABLE=1` Stress Gate (Mandatory before turning on in 600s runs):**
   - Run 200 steady steps on 8× B300 (`hyena_eomt_b300_gdn2`, `512²` + `T=16` transition + `SplitPhaseShardingPlan` BF16 `all_gather`).
   - Pass criteria: `0` NCCL hangs/timeouts, `0` NaN/Inf steps, `|loss_nvls1 - loss_nvls0| < 0.002` at step 200 (same seed), and wall-clock `step_p50` improvement `>= 0.5 ms`.

---

## 4. `C2`: Per-Bucket FP8-E4M3 DDP Comm Compression — Wire Math, NCCL Reality & Mixed-Bucket Guardrails

### 4.1 Critical Wire-Traffic & NCCL 2.30 Reality Check

Before writing a single line of FP8 comm code, we must confront two hard hardware/software realities verified on PyTorch `2.15.0+cu132` + NCCL `2.30.7`:

1. **NCCL `all_reduce` does NOT natively reduce `torch.float8_e4m3fn`**, AND two ranks' independently scaled FP8 tensors `q_r = E4M3(g_r / s_r)` **cannot be summed directly** without a common scale `s_global` (which costs an extra per-bucket `all_reduce(MAX)` sync).
2. **Exact NVLink TX Bytes per GPU (`W = 8` ranks, `N = 395.73M` params):**

| Protocol | Collectives / Bucket | Triton Kernels / Bucket | TX Bytes / GPU / Step | Quantization Noise | Verdict on 8× B300 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `BF16 all_reduce` (`NVLS=0` Ring) | 1 | 2 (fused pack + unpack/norm) | `1.75 × 791.5 = 1,385 MB` | 1× BF16 (7-bit mantissa) | Baseline (live) |
| **`BF16 all_reduce` (`NVLS=1` SHARP)** | **1** | **2 (fused pack + unpack/norm)** | **`1.00 × 791.5 = 792 MB`** | **1× BF16** | **DOMINANT WINNER** |
| Naive `FP8 all_gather` + local sum | 1 | 2 | **`(W-1) × 396 = 2,770 MB` (`2.0×` WORSE!)** | 1× E4M3 (3-bit mantissa) | **REJECT (mathematically worse for `W=8`)** |
| **`C2-B` 2-Phase `FP8 A2A + AG`** (`1×128` block FP32/E8M0 scales) | **2 sequential** (`all_to_all` → `all_gather`) | **3** (quant → sum+requant → unpack+norm) | `2 × 0.875 × 408 = 714 MB` | **2× E4M3** (double quant!) | **Fallback ONLY if `NVLS=1` fails gate AND exposed AR > `1.0 ms`** |

**Engineering Verdict:** If `NCCL_NVLS_ENABLE=1` passes its 200-step gate, **`BF16 all_reduce` (`NVLS=1`) + `A5` Zero-Read ZClip strictly dominates `C2-B` FP8** (`792 MB` vs `714 MB` wire, half the collective launches, zero double-quantization accuracy loss, zero extra kernel latency). Implement `C2-B` **ONLY** as a gated fallback if `NVLS=1` is blocked on the B300 NVSwitch firmware.

### 4.2 If `C2-B` Is Triggered: Exact Protocol & The DDP Mixed-Bucket Guardrail Trap

#### The DDP Mixed-Bucket Trap (Critical Architectural Catch)
PyTorch DDP packs parameters into `32/64 MB` buckets in reverse autograd order. In `hyena_eomt_b300_gdn2`, each trunk block interleaves `2048²` Linear weights (`16 MB` each) with `RMSNorm` (`8 KB`), biases, and GDN2 gates (`gate_up`, `salience_proj`, `tau_proj`). Consequently, **nearly every trunk bucket contains a mix of bulk matrix weights AND sensitive small tensors!**
- A naive whole-bucket FP8 toggle (`if any sensitive param in bucket: use BF16`) would silently fall back **> 85% of buckets to BF16** (wasting all effort).
- Conversely, blindly quantizing the whole bucket to FP8-E4M3 would **corrupt `RMSNorm`, `bias`, `siren`, `offset_conv`, and `head` gradients** with 3-bit mantissa double-quantization!

#### Exact Solution: Per-Slice Side-Car Guardrail Using `bucket.parameters()` & `bucket.gradients()`

At the first sighting of `(bucket.index(), bucket.buffer().numel())` (cached once per rebuild, `0` steady-state overhead):
1. Precompute `protected_param_ids: set[int]` from `raw_model.named_parameters()` matching ANY of:
   - `p.ndim <= 1` (all biases, 1D norms, `A_log`, `dt_bias`, `alpha_q`, `gamma_q`)
   - `p.numel() < 1_048_576` (`< 1M` elements — automatically protects ALL `stem`, `corr_enc`, `aux_conv`, `offset_conv`, `obj_dist_q8`, `s8_win_fusion`, `siren`, `film`, `heads`, `gate_*`, norms, and biases!)
   - Any path segment containing: `("norm", "bias", "head", "pos", "siren", "kernel_gen", "film", "aux_conv", "offset_conv", "deform_offset", "unc_head", "occ_head", "mask_head", "weight_net", "convex_up", "gate_", "salience", "saliency", "nsa_gate", "patch_embed", "rgb_proj", "prompt_proj", "stem")`.
2. For each `GradBucket`, zip `bucket.parameters()` and `bucket.gradients()`:
   - Compute exact FP32 element offset `off = (g.data_ptr() - buf.data_ptr()) // 4` and length `n = g.numel()` for each gradient slice.
   - Partition slices into `fp8_slices` (bulk `>= 1M`-param trunk/MLP linear weights) and `bf16_slices` (protected slices).
   - **Rule 1 (Pure or Majority Protected Bucket):** If `sum(fp8_slices) < 0.75 * buf.numel()` (covers all decoder, mid_corr, head, and stem buckets!), route the ENTIRE bucket through `A5` `BF16 all_reduce` (exact BF16 precision, 0 overhead!).
   - **Rule 2 (Mixed Trunk Bucket — Side-Car Protection):**
     - `bf16_slices` total only `~8–128 KB` per `64 MB` trunk bucket (`< 0.2%` of bucket bytes!).
     - Pack `bf16_slices` into a tiny contiguous `bf16_sidecar` (`<= 128 KB`) and launch `dist.all_reduce(bf16_sidecar, async_op=True)` concurrently with the `fp8_slices` 2-phase `A2A + AG`:
       - **Phase 1 (Triton `_fp8_block_quant_kernel`, block `B = 128`):** Pad `fp8_total` to a multiple of `W * 128`; compute per-128-element `amax` → `scale = amax / 448.0` (FP32 or E8M0 power-of-2 scale, clamped `>= 1e-12`), quantize `q = clamp(x / scale, -448, 448).to(float8_e4m3fn)` into `fp8_send` (`1 B/el`) + `scales_send` (`1 B/128 el` E8M0 or `4 B/128 el` FP32). Launch `dist.all_to_all_single` on `fp8_send` (and coalesced `scales_send` packed at the tail of the byte buffer — **1 single `uint8` `all_to_all_single`**!).
       - **Phase 2 (Triton `_fp8_a2a_reduce_requant_kernel`):** Rank `r` dequantizes all `W = 8` received FP8 copies of chunk `r` to FP32, averages `sum / 8.0` in FP32, and re-quantizes chunk `r` into `fp8_chunk_avg` + `scales_chunk_avg` (packed into 1 `uint8` buffer) → launch `dist.all_gather_into_tensor`.
       - **Phase 3 (Triton `_fp8_unpack_scatter_norm_sq_kernel`):** Scatter-unpack the all-gathered FP8 chunks back into `fp8_slices` of `bucket.buffer()` AND wait/unpack `bf16_sidecar` back into `bf16_slices`, accumulating `local_sq` into `zclip._total_sq_buf` for BOTH in registers!
3. **NaN/Inf Guard under FP8:** Inside `_fp8_block_quant_kernel`, if any element in a `128`-element block is non-finite (`~isfinite(x)`), set that block's FP32 scale to `NaN` so Phase 2/3 propagate `NaN` cleanly across all 8 ranks into `zclip._total_sq_buf` → `clip_scale = 0.0`!
4. **Accuracy Acceptance Gate (if ever tested):** `|val_jf_c2 - val_jf_bf16| <= 0.0015` on 600s 8× B300 AND net `step_p50` gain `>= 0.50 ms` over `A5` BF16+ZClip!

---

## 5. Gen 9 Phase-2 `aux_conv_normuon` Routing Contract (`mid_corr_block.obj_dist_q8` & `decoder.s8_win_fusion`)

### 5.1 Live Partitioning & Split-Phase Verification

Verified directly against live `src/second_opt/vos/train_vos.py:5025`, `src/second_opt/vos/models.py:16789-17018`, and `src/second_opt/optimizers/common.py:999-1128, 3022-3245`:

1. **`48/48` Trunk ZeRO-1 Balance (`1.0000×`) Is 100% Preserved:**
   - `train_vos.py:5025` calls `partition_vos_model(raw_model)` (NOT `partition_generic_model`).
   - `partition_vos_model` extracts `matrix_params` **strictly** from `vos.iter_matrix_blocks()` (`models.py:16821`). Neither `mid_corr_block.obj_dist_q8` nor `decoder.s8_win_fusion` is in `iter_matrix_blocks()`.
   - Therefore, ALL parameters in both new modules enter Step 3 (`models.py:16976-16993`):
     - `is_bias or p.ndim <= 1 or isinstance(owner, norm_types) or is_dw or getattr(p, "_no_weight_decay", False)` → `aux_no_wd` (`norm_params` → `C-AdamW`, `wd=0.0`, `cautious=False`).
     - All other multi-dim `2D nn.Linear` and `4D nn.Conv2d` weights → `aux_decay` (`embedding_params`), which `build_hybrid_matrix_optimizer` (`common.py:3024-3029`) filters through `_is_aux_conv_normuon_eligible(name, p)` and splits via `_is_post_trunk_aux_conv(name)`.
   - *(Unit-test caveat: `partition_generic_model` at `common.py:852-883` WOULD put 2D `nn.Linear` weights inside `mid_corr_block`/`decoder` into `matrix_params`; always test Gen 9 VOS routing through `partition_vos_model` + `create_vos_optimizer`!)*

2. **Exact Prefix Match → 100% Phase-2 `post_aux_conv_opt` (`0.00 ms` Exposed `opt_p50`):**
   - `_POST_TRUNK_AUX_CONV_PREFIXES` (`common.py:1108-1115`) is `("mid_corr", "decoder.", "fpn.", "mask_head.", "refine.", "upsample")`.
   - **`mid_corr_block.obj_dist_q8.*`** starts with `"mid_corr"` → `_is_post_trunk_aux_conv == True`!
   - **`decoder.s8_win_fusion.*`** starts with `"decoder."` → `_is_post_trunk_aux_conv == True`!
   - **Zero Phase-1 spill:** `pre_conv_named` (`common.py:3163`) receives **0** parameters from either module (`opt_p50` delta = **`0.00 ms`**!).
   - All promoted weights join `post_aux_conv_opt` (`common.py:3219-3233`), which is **8-way ZeRO-1 sharded** across ranks (`~4–5` tiny `128–512` matrices/rank, `< 0.12 ms` extra on `opt_stream`, completely hidden behind `512²` `stem + corr_enc` `fwd`), packed into the existing `max_padded_buckets = 3` super-bucket CUDAGraph (`steady_capture_count == 1`), and automatically 8-way sharded + FP32-synced inside `ShardedPowerModelEMA.swap_in()` (`ema_clip.py:1082-1089`)!

### 5.2 Exact Parameter-by-Parameter Routing Table & Mandatory P0 Tagging Rules

| Module & Parameter | Shape / Type | Mandatory Tag in Module `__init__` | `partition_vos_model` Bucket | `_is_aux_conv_normuon_eligible` | Final Optimizer & Phase | `WD` / LR Scale |
| :--- | :--- | :--- | :--- | :---: | :--- | :--- |
| **`mid_corr_block.obj_dist_q8`** (`+1.82M` params) | | | | | | |
| `f_in_proj.weight` | `(256, 512, 1, 1)` or `(256, 512)` | *(none)* | `aux_decay` | **True** (`min=256>=64`) | **Phase-2 `post_aux_conv_opt`** (NorMuon) | `wd=0.04` / `1.0×` (or `1.5×`*) |
| `mid_out_proj.weight` | `(512, 256, 1, 1)` or `(512, 256)` | *(none)* | `aux_decay` | **True** (`min=256>=64`) | **Phase-2 `post_aux_conv_opt`** (NorMuon) | `wd=0.04` / `1.0×` (or `1.5×`*) |
| `f4_qproj.weight` | `(256, 256, 1, 1)` or `(256, 256)` | *(none)* | `aux_decay` | **True** (`min=256>=64`) | **Phase-2 `post_aux_conv_opt`** (NorMuon) | `wd=0.04` / `1.0×` (or `1.5×`*) |
| `layers.{0,1}.{wq,wk,wv,wo,w1,w2}.weight` | `(256, 256)`, `(512/1024, 256)` | *(none)* | `aux_decay` | **True** (`min=256>=64`) | **Phase-2 `post_aux_conv_opt`** (NorMuon) | `wd=0.04` / `1.0×` (or `1.5×`*) |
| **`gate_fg.weight`, `gate_bg.weight`** | `(256, 256)` / `(256, 512)` | **`_no_weight_decay = True` (MANDATORY!)** | `aux_no_wd` | **False** (`L1066`) | **Phase-1 `C-AdamW`** (`aux_norms`) | **`wd=0.0`**, `cautious=False` |
| **`base_queries`** | `(8, 256)` `nn.Parameter` | **`_no_weight_decay = True` (MANDATORY!)** | `aux_no_wd` | **False** (`min=8<64` + tag) | **Phase-1 `C-AdamW`** (`aux_norms`) | **`wd=0.0`**, `cautious=False` |
| `alpha_q`, `gamma_q`, `RMSNorm.weight`, all `.bias` | `0D / 1D` | *(auto `ndim <= 1`)* | `aux_no_wd` | **False** | **Phase-1 `C-AdamW`** (`aux_norms`) | **`wd=0.0`**, `cautious=False` |
| **`decoder.s8_win_fusion`** (`+0.68M` params) | | | | | | |
| `{in_proj,out_proj,wq,wk,wv,wo,w1,w2}.weight` | `(128, 128)`, `(384, 128)`, `(256/512, 128)` | *(none)* | `aux_decay` | **True** (`min>=128>=64`) | **Phase-2 `post_aux_conv_opt`** (NorMuon) | `wd=0.04` / `1.0×` |
| `gamma_win` / residual scalar, `RMSNorm.weight`, `.bias` | `0D / 1D` | *(auto `ndim <= 1`)* | `aux_no_wd` | **False** | **Phase-1 `C-AdamW`** (`aux_norms`) | **`wd=0.0`**, `cautious=False` |
| `rel_pos_bias` (if 2D) / any 2D gate / DWConv | `(H, B)` / `(C,1,k,k)` | **`_no_weight_decay = True`** (DWConv auto) | `aux_no_wd` | **False** | **Phase-1 `C-AdamW`** (`aux_norms`) | **`wd=0.0`**, `cautious=False` |

#### Three Critical Routing Catches Caught by This Audit
1. **P0 Catch — `gate_fg` / `gate_bg` Promotion Hazard:** Neither `"gate_fg"` nor `"gate_bg"` is in `_AUX_CONV_NORMUON_EXCLUDE_SEGMENTS` (`common.py:999-1050`) or `_DEFAULT_NO_WD_SEGMENTS` (`common.py:530-569`). Without `p._no_weight_decay = True`, any `>= 64×64` gate projection would be promoted to NorMuon (`wd=0.04`), breaking zero-init residual gate behavior. **Fix:** Tag `gate_fg.weight._no_weight_decay = True` and `gate_bg.weight._no_weight_decay = True` in `CausalObjDistQ8.__init__`, **AND** add `"gate_fg", "gate_bg", "base_queries"` to `_AUX_CONV_NORMUON_EXCLUDE_SEGMENTS` (`common.py:1049`) and `_DEFAULT_NO_WD_SEGMENTS` (`common.py:568`) as belt-and-suspenders defense!
2. **P1 Catch — `base_queries` Accidental `embed_weight_decay`:** Without `base_queries._no_weight_decay = True`, `partition_vos_model` (`models.py:16993`) places `(8, 256)` into `aux_decay` (`wd = embed_weight_decay`) instead of `aux_no_wd` (`wd = 0.0`, unlike `query_embed`/`mask_tokens`). Tagging `base_queries._no_weight_decay = True` ensures `wd = 0.0` and `cautious = False`.
3. **(*) Decision Knob — `aux_corr_lr_scale = 1.5×` on `mid_corr_block.obj_dist_q8`:**
   - Currently `_AUX_CORR_LR_SCALE_TOKENS` (`common.py:1087-1099`) contains `"cutie_drm"` and `"mid_to_corr"`, **NOT** `"mid_corr"` or `"obj_dist_q8"`.
   - With zero edits to `_AUX_CORR_LR_SCALE_TOKENS`, `mid_corr_block.obj_dist_q8` gets **`1.0× aux_conv_lr`**.
   - Adding `"obj_dist_q8"` to `_AUX_CORR_LR_SCALE_TOKENS` (`common.py:1099`) gives `CausalObjDistQ8` the exact `1.5×` convergence boost proven for `cutie_drm` in Gen 6/7 (recommended for 600s runs; trivially toggled by omitting/including that 1 token!).
4. **Norm Class Rule:** Use `nn.RMSNorm` or `models.py:RMSNorm` (1D weight, auto-routed to `aux_no_wd` by `p.ndim <= 1`). **NEVER** use `RMSNorm2D`.

---

## 6. Gen 9A Disjoint Ownership, Unit Tests & 8-GPU Acceptance Gates

### 6.1 Disjoint File Ownership for Gen 9A Implementation Sprint

| Owner | Files | Scope |
| :--- | :--- | :--- |
| **`opt-explore`** | `src/second_opt/optimizers/okls.py`, `src/second_opt/optimizers/__init__.py`, `src/second_opt/optimizers/common.py`, `tests/test_okls.py`, `tests/test_opt_speedups.py` | `G9-S3` (`stag_max_chunks=8`, optional `split_pole_streams`), `_AUX_CONV_NORMUON_EXCLUDE_SEGMENTS` (`gate_fg`, `gate_bg`, `base_queries`) + optional `"obj_dist_q8"` in `_AUX_CORR_LR_SCALE_TOKENS` |
| **`opt-explore` or `sys-explore` (assign 1 owner!)** | `src/second_opt/vos/ema_clip.py`, `src/second_opt/vos/train_vos.py`, `tests/test_ema_clip.py` | `A5` Triton fused BF16+ZClip comm hook (`DDPBF16ZClipHookState`, `bf16_zclip_comm_hook`, `finalize_from_hook_accum`), `train_vos.py` hook wiring + CLI flags (`--fused-ddp-zclip-hook`, `--bucket-cap-mb`) |
| **`mixer-researcher` / `model-arch`** | `src/second_opt/vos/models.py` (new `CausalObjDistQ8`, `S8WindowFusion`) | Mount strictly at `mid_corr_block.obj_dist_q8` and `decoder.s8_win_fusion`; apply mandatory `_no_weight_decay = True` tags on `gate_fg`, `gate_bg`, `base_queries`, `rel_pos_bias`; use `nn.RMSNorm` only |

### 6.2 Mandatory Unit Tests (1-GPU / CPU Fast Suite, `< 30 s`)

1. **`tests/test_okls.py` (`G9-S3`):**
   - `test_g9s3_eight_way_staggered_refresh_schedule`: `total_count=8, refresh_freq=32, stag_max_chunks=8, exact_cov_every=1, use_tma_syrk=True` → verify `len(db.stag_slices) == 8`, every slice width `== 1`, `stag_period == 4`, `max(db.dt_vec) <= 32` across `80` steps, `steady_mono_capture_count == 1`, `0` host-device syncs (`torch.cuda.set_sync_debug_mode("error")` during steady steps `5..40`!).
   - `test_g9s3_curv_flush_on_precision_switch`: trigger `opt.on_precision_switch()` at step `27` (mid-stagger!) → verify exact per-factor `eta_prev` used in Phase 1, all `8` factors refreshed (`db.dt_vec == [0]*8`, `db.stag_cursor == 0`), step `28` replays the existing monolithic CUDA Graph (`steady_mono_capture_count == 1`), and finite losses/weights match reference.
   - `test_g9s3_zero_staleness_toggle_and_2stream_parity`: verify `(refresh_freq=24, stag_max_chunks=8)` gives `max(db.dt_vec) <= 24`, and `split_pole_streams=True` matches `split_pole_streams=False` to `< 1e-5` max abs diff on `P` and `Q_bf16` for `(1, 6, 2048, 2048)`!
2. **`tests/test_ema_clip.py` (`A5`):**
   - `test_ddp_bf16_zclip_hook_numeric_parity`: simulate multi-bucket `GradBucket` sequence on CUDA (both `1` micro-step and `grad_accum=2` with `no_sync` simulated) → assert `finalize_from_hook_accum` `total_norm`, `_mu`, `_var`, and `_clip_scale_buf` match `compute_clip_scale()` to `< 1e-5` relative error across 25 steps (covering `step == 1`, `warmup_steps`, and post-warmup clipping!).
   - `test_ddp_bf16_zclip_hook_nan_inf_lockstep`: inject `NaN` in bucket 3 and `+Inf` in bucket 7 → assert `clip_scale == 0.0`, `_mu`/`_var` frozen, `_total_sq_buf == 0.0` after finalize, and step `t+1` with clean finite grads recovers `clip_scale > 0.0` cleanly!
   - `test_ddp_bf16_zclip_hook_fallback_guards`: verify `allow_hook=False` (`is_profile_allreduce`), `accum_numel != expected_trainable_numel`, and bucket size rebuild all safely zero `_total_sq_buf` and fall back to exact `compute_clip_scale()` with zero norm drift.
3. **`tests/test_opt_speedups.py` (Gen 9 Phase-2 Routing Contract):**
   - `test_gen9_obj_dist_q8_and_s8_win_fusion_phase2_routing`: attach mock `mid_corr_block.obj_dist_q8` (`f_in_proj`, `mid_out_proj`, `f4_qproj`, `2×` QKV/O/FFN, `_no_weight_decay` `gate_fg`/`gate_bg`/`base_queries`, `alpha_q`, `gamma_q`, `RMSNorm`) and `decoder.s8_win_fusion` (`qkv`, `wo`, `w1`, `w2`, `gamma_win`, `RMSNorm`) onto a minimal VOS model, run `partition_vos_model` + `create_vos_optimizer("hyb_norokls_normuon_v3", shard_optimizer=True, ...)`:
     - Assert `len(partition.matrix_params)` unchanged (`1.0000×` trunk ZeRO-1 balance).
     - Assert `0` params from either module in `pre_aux_conv_opt` (`0.00 ms` exposed `opt_p50`).
     - Assert `100%` of eligible `>= 64` projections land in `post_aux_conv_opt` (8-way sharded).
     - Assert `gate_fg`, `gate_bg`, `base_queries`, `alpha_q`, `gamma_q`, `gamma_win`, `RMSNorm` land in `aux_adam_opt` with `weight_decay == 0.0` and `cautious == False`.

### 6.3 8× B300 Benchmark & Acceptance Gates (Gen 9A)

1. **1-GPU Microbench (`10 s`, before 8-GPU):** Benchmark `M=1, q=6, r=2048` refresh across `schur_min_block ∈ {256, 512}` × `split_pole_streams ∈ {False, True}` and record exact `opt_stream` ms.
2. **8-GPU `G9-S3` Gate (`200` steady `512²` steps):**
   - `fwd` refresh spill drops from `+8.14 ms → <= 0.5 ms` (`0.00 ms` target), `step_p50` improves by `>= 1.0 ms/step`, `steady_mono_capture_count == 1`, `0` syncs, `|Δloss| < 0.002` vs `(24, 4)`.
3. **8-GPU `A5` + `bucket_cap_mb` + `NVLS` Gate (`200` steady `512²` steps):**
   - `A5` hook cuts ZClip from `~0.60 ms → <= 0.03 ms` (`>= 0.55 ms` step win), `|Δgrad_norm| < 1e-4` vs stock `FusedGPUZClip`, `0` NaN/hangs.
   - Sweep `bucket_cap_mb ∈ {32, 64, 128}` and lock fastest clean winner.
   - Run 200-step `NCCL_NVLS_ENABLE=1` stress test (incl. `T=8→16` transition); enable `NVLS=1` and skip `C2` if it passes cleanly.
