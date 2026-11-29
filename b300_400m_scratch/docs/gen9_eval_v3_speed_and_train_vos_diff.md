# Gen 9A Lane 1 Master Spec: Tier-A Systems, Gen 8B Bug Fixes, Gen 9 Loss/Schedule/`640²` Polish, & `Eval-v3` Speed+Accuracy Diff (`train_vos.py` + `data.py`)

**Author:** `sys-perf-architect` (`#806` Item 1 — strictly CPU-only, read-only `docs/` synthesis; zero GPU execution, zero edits to `src/`, `scripts/`, `tests/`, or data manifests)  
**Target Branch / Baseline:** `/home/catid/second` (`walnut` `1716a62`, `8× NVIDIA B300 SXM6 AC sm_103`, `268.6 GiB` HBM3e, `PyTorch 2.15.0+cu132`, `Triton 3.9.0`, `NCCL 2.30.7`)  
**Direct Consumer:** `@vos-arch-researcher` (**Gen 9A Lane 1** — owns strictly `src/second_opt/vos/train_vos.py` + `src/second_opt/vos/data.py` + `tests/test_gen9_lane1.py`, zero overlap with Lanes 2/3/4!)

---

## §1. Executive Summary, 4-Lane Ownership Contract, & Complete Flag Manifest

### 1.1 Quantified Impact Summary (Non-Double-Counted vs Live `g8b_1` `116.43 ms` / `g8b_2` `118.52 ms` & `~75 s` Dual-Val)

| Pillar | Scope (`train_vos.py` / `data.py`) | Expected Speed / Wall Delta | Expected Quality / Stability Delta |
|---|---|---:|---|
| **Pillar 1 — Tier-A Systems (`A1/A2/A4/A5`)** | `F1c` post-Step-1 split-core (`cpu0/1/2`), 2-phase `ev_bwd_done` aug gate + static `uint8→BF16` ring + launch cap=1, `pending_max=50` + decouple `is_log_step` + `gpu_queue_depth=4` + `POSIX_FADV_WILLNEED`, `DDPBF16ZClipHookState` + `bucket_cap_mb=64` + opt-in `NCCL_NVLS_ENABLE=1` | **`-9.5` to `-13.5 ms/step`** (`116.4 → ~103–107 ms` before Lanes 2/3; `~84.5 ms` full stack!) | `0.0` drift (100% lossless); kills `+8.4 ms` `bwd` starvation & `data_p99` spikes |
| **Pillar 2 — Gen 8B 3 Bug Fixes** | `--aug-cooldown-end-frac 0.90`, `L_dist` Stage-1 ramp (`0.0@256² → 0.15@384/512² → 0.05` floor), strictly-monotonic zero-teleport Multi-Stride `{1..4}` + `15%` long-span | `~0.0 ms/step` (`0` Dynamo recompiles) | Cures `raw >= ema >= swa_95` (`+0.3–0.5 pp` EMA/SWA), cures `DAVIS17`/`Cust` `L_dist` recall dip, cures backward-teleport motion breakage |
| **Pillar 3 — Gen 9 Loss, Schedule & `640²` Polish** | `--vos-loss-backend {auto,q4,compilable,eager}`, `L_proto`/`L_flicker`/`L_dist v2` sticky pre-enable + `clear_vos_q4_caches()`, `Power-EMA (0.015,0.030,0.060)` + `ema_update_every=2` (+ `5%` CD coupled sigmas), `cosWSD(0.30/0.35)`, 4-Stage `640²` Polish (`10/25/50/15`) + `SelfCalib` `bf16_cooldown_slowdown=1.24` & `C2/C3` | **`-1.4` to `-2.2 ms`** (Q4 loss); fixes **`+9–16.5 s` `600 s` budget overshoot** (`±1.5 s` exact lock!) | **`+0.9–1.9 J&F`** (`L_proto`+`L_flicker`+`L_dist v2`), **`+0.4–1.0 J&F`** (`640²` Polish + coupled Power-EMA) |
| **Pillar 4 — `Eval-v3` Speed & Accuracy** | Zero-recompute `orig_c1_cache=rz_c1_cache` (`-50%` C1 TTA), `2×B` batched H-Flip TTA (`0` compiles via `eval_eager_guard`), Conf-Weighted Clamped-Logit TTA (`C=5.0, β=2.0`), `ROI-Guard 4` H-Flip crop IoU damping (`<0.20 → 0.5α`), BestEMA-only causal `512²+640²` MS-TTA (`0.35/0.65`), optional `--eval-slim-best` | **`-25` to `-40 s` saved per run** (Dual-Val `~75 s → ~35–48 s`, `~32–42 s` w/ `--eval-slim-best`) | **`+0.4–0.9 pp`** Composed+TTA (`Eval-v3` fusion + Guard-4) + **`+0.5–1.2 pp`** (`512²+640²` MS-TTA post-`hyena_nd` fix!) |

### 1.2 Zero-Conflict 4-Lane Partition Contract (`#805`)

| Lane | Owner | Exclusive Files | Inter-Lane Contracts (Defensive Fallbacks in Lane 1!) |
|---|---|---|---|
| **Lane 1 (THIS SPEC)** | `@vos-arch-researcher` | `src/second_opt/vos/train_vos.py`, `src/second_opt/vos/data.py`, `tests/test_gen9_lane1.py` | Every cross-lane symbol uses `try/except ImportError` + `inspect.signature` guards so Lane 1 passes tests & runs **independently** even before Lanes 2/3/4 merge! |
| **Lane 2** | `@opt-explore` | `ema_clip.py`, `okls.py`, `common.py` | Exports `DDPBF16ZClipHookState`, `bf16_zclip_comm_hook`, `FusedGPUZClip.clip(..., hook_state=..., allow_hook=...)`; `okls.py` `n_chunks=min(8, total_count)`, `refresh_freq=32`. |
| **Lane 3** | `@mixer-researcher` | `loss_kernels_q4.py`, `loss_kernels.py`, `fp8_fused.py`, `fp8_linear.py`, `nvfp4_mlp.py`, `nvfp4_qkv.py`, `gdn2.py`, `attention_3d.py`, `hyena_nd.py`, `corr_kernels.py` | Re-exports `VOSLossQ4`, `make_vos_loss_q4`, `clear_vos_q4_caches` from `loss_kernels.py`; `hyena_nd.py` `coord_step=1/(H_ref-1)` fix; `attention_3d.py` `640²` FP8 SDPA whitelist. |
| **Lane 4** | `@vos-arch-researcher` | `models.py` | `RingProto-PS4x`, `RidgeLDA-DiscHead`, `CausalObjDistQ8` (mounted at `mid_corr_block.obj_dist_q8`), `S8WindowFusion-v2` (at `decoder.s8_win_fusion`), `B5` stem/decoder delta. |

### 1.3 Complete New & Updated CLI Flag Manifest (`train_vos.py`)

All new flags keep **100% backward-compatible defaults** for legacy Gen 7B / Gen 8B invocations unless explicitly noted:

| CLI Flag | Type / Choices | Default (Compat) | Gen 9A/9B Recommended Value | Pillar |
|---|---|---:|---:|---|
| `--fused-ddp-zclip-hook` / `--no-fused-ddp-zclip-hook` | `BooleanOptionalAction` | `True` | `True` (falls back cleanly if Lane 2 absent) | P1 (`A5`) |
| `--ddp-bucket-cap-mb` | `int` | `64` *(was `25`)* | `64` | P1 (`A5`) |
| `--nccl-nvls-enable` / `--no-nccl-nvls-enable` | `BooleanOptionalAction` | `False` | `False` (opt-in A/B bench only!) | P1 (`A5`) |
| `--launch-depth-cap` | `int` | `1` (`0`=off) | `1` (2-slot `ev_step_done` ring) | P1 (`A2`) |
| `--gate-aug-on-bwd` / `--no-gate-aug-on-bwd` | `BooleanOptionalAction` | `True` | `True` (2-phase H2D + post-bwd aug) | P1 (`A2`) |
| `--gpu-queue-depth` | `int` | `4` *(was `3`)* | `4` (pair w/ `--prefetch-slots 6`) | P1 (`A4`) |
| `--fadvise-lookahead` | `int` | `8` *(was `4`)* | `8` batches (`32` clips ahead) | P1 (`A4`) |
| `--aug-cooldown-end-frac` | `float` | `1.0` | **`0.90`** (`10%` BF16 CD) / **`0.95`** (`5%` CD) | P2 |
| `--distractor-stage1-weight` | `float` | `-1.0` *(legacy flat)* | **`0.0`** (Stage 1 `256²` = pure recall!) | P2 |
| `--distractor-ramp-start-stage` | `int` | `1` | `1` (activates at Stage 2 `384²`) | P2 |
| `--distractor-ramp-steps` | `int` | `200` | `200` (linear ramp `0.0 → 0.15`) | P2 |
| `--distractor-cooldown-floor` *(existing `L4180`)* | `float` | `-1.0` | **`0.05`** (or `0.06` during WSD cooldown) | P2 |
| `--temporal-stride-mode` | `{monotonic,legacy_v2,off}` | `"monotonic"` | `"monotonic"` (zero backward teleports!) | P2 |
| `--long-span-stride-prob` / `--mono-multistride-t16-prob` | `float` / `float` | `0.0` / `0.0` | **`0.15`** (`long-span`) / **`0.25`** (`g9a_1` `v7_t16_real` monotonic `{1,2}` slicing per `#807`) | P2 |
| `--vos-loss-backend` | `{auto,q4,compilable,eager}` | `"auto"` | `"auto"` (`VOSLossQ4` eager on CUDA v2) | P3 |
| `--distractor-topk-pixels` | `int` | `0` | **`512`** (`L_dist v2` hard-sibling mining) | P3 |
| `--distractor-topk-blend` | `float` | `0.5` | `0.5` (`0.5 Mean + 0.5 Top-512`) | P3 |
| `--proto-loss-weight` | `float` | `0.0` | **`0.05`** (`L_proto` on free `corr_aux`) | P3 |
| `--proto-margin-same` / `--proto-margin-anc` | `float` / `float` | `0.25` / `0.20` | `0.25` / `0.20` | P3 |
| `--flicker-loss-weight` / `--flicker-occ-weight` | `float` / `float` | `0.0` / `0.0` | **`0.10`** / **`0.05`** (GT-gated static) | P3 |
| `--eval-tta-fusion` | `{conf_clamped,avg}` | `"conf_clamped"` | `"conf_clamped"` (`Eval-v3` default!) | P4 |
| `--eval-tta-clamp` / `--eval-tta-conf-beta` | `float` / `float` | `5.0` / `2.0` | `5.0` / `2.0` | P4 |
| `--eval-tta-batch-2x` / `--eval-tta-max-batch` | `bool` / `int` | `True` / `8` | `True` / `8` (`2×8 = 16` in `<36 GiB`!) | P4 |
| `--eval-roi-guard4-iou-thresh` | `float` | `0.20` | `0.20` (`<0.20 → 0.5×alpha` damping) | P4 |
| `--eval-multiscale-640` / `--eval-ms640-weight` | `bool` / `float` | `False` / `0.65` | `True` / `0.65` (BestEMA-only, post-`hyena_nd` fix!) | P4 |
| `--eval-ms640-max-batch` | `int` | `4` | `4` (`2×4 = 8` @ `640²` in `<32 GiB`!) | P4 |
| `--eval-slim-best` / `--no-eval-slim-best` | `BooleanOptionalAction` | `False` | `True` on `120 s` screens (`-10..15 s` extra!) | P4 |

---

## §2. Pillar 1 — Exact Line-by-Line Tier-A Systems Diff (`A1 / A2 / A4 / A5`)

### 2.1 `A1`: `F1c` Post-Step-1 Split-Core Pinning (`train_vos.py` + `data.py`)

**Root Cause Fixed (`#794`):** Live `F1b` (`train_vos.py:6144`) pins the Python main thread to `{cpus[0]}` *before* Step 1 `.backward()`, so `pt_autograd_r` (spawned lazily on the first `.backward()` call!) inherits `{cpus[0]}` and contends 100% with the Python main thread on a single core — causing the `+8.40 ms` unlogged `bwd` starvation surge.

#### Hunk 1A — `src/second_opt/vos/train_vos.py:1145–1165` (Replace `_pin_main_thread_single_core` with `_pin_rank_threads_f1c`)

```python
def _pin_rank_threads_f1c(
    pinned_cpus: list[int],
    prefetcher: Any | None = None,
) -> dict[str, int]:
    """Gen 9 A1 (F1c): Split hot per-rank threads onto 3 dedicated physical cores AFTER Step 1 `.backward()`.

    Core layout per rank (each rank already owns `>= 16` physical Xeon 6767P cores in `pinned_cpus`):
      - `cpus[0]`: Python main dispatch thread (`threading.get_native_id()`)
      - `cpus[1]`: PyTorch `pt_autograd_*` backward engine thread(s) (eliminates F1b single-core collision!)
      - `cpus[2]`: `AsyncVOSBatchPrefetcher` host reader thread (if alive)
      - `cpus[3:]`: Remaining loader / NCCL / CUDA driver threads (preserved on rank slice!)
    """
    info = {"main_cpu": -1, "autograd_cpu": -1, "autograd_threads": 0, "prefetch_cpu": -1}
    if not pinned_cpus or not hasattr(os, "sched_setaffinity"):
        return info
    if len(pinned_cpus) < 3:
        # Degenerate small-core host: keep full rank affinity intact (never trap autograd on 1 core).
        return info

    c_main, c_ag, c_pf = int(pinned_cpus[0]), int(pinned_cpus[1]), int(pinned_cpus[2])
    main_tid = int(threading.get_native_id())
    pf_tid: int | None = None
    if prefetcher is not None:
        th = getattr(prefetcher, "_thread", None)
        if th is not None and getattr(th, "native_id", None) is not None:
            pf_tid = int(th.native_id)

    try:
        os.sched_setaffinity(main_tid, {c_main})
        info["main_cpu"] = c_main
    except Exception:
        pass

    if pf_tid is not None:
        try:
            os.sched_setaffinity(pf_tid, {c_pf})
            info["prefetch_cpu"] = c_pf
        except Exception:
            pass

    task_dir = Path("/proc/self/task")
    if task_dir.is_dir():
        ag_count = 0
        for entry in task_dir.iterdir():
            try:
                tid = int(entry.name)
                if tid == main_tid or tid == pf_tid:
                    continue
                comm = (entry / "comm").read_text(errors="ignore").strip().lower()
                if comm.startswith("pt_autograd") or "autograd" in comm:
                    os.sched_setaffinity(tid, {c_ag})
                    ag_count += 1
            except Exception:
                continue
        if ag_count > 0:
            info["autograd_cpu"] = c_ag
            info["autograd_threads"] = ag_count
    return info
```

#### Hunk 1B — `src/second_opt/vos/train_vos.py:6142–6145` & `L6648` (Move pinning to immediately after Step-1 `.backward()`)

1. **DELETE** `main_core_pinned = _pin_main_thread_single_core(pinned_cpus)` at `L6143–6144` and initialize:
   ```python
   f1c_pin_done = False
   f1c_pin_info: dict[str, int] = {}
   ```
2. **INSERT** right after `assert loss_accum is not None` at `L6648` (so `pt_autograd_*` threads are guaranteed spawned and discoverable in `/proc/self/task/*/comm`!):
   ```python
   if (not f1c_pin_done) and pinned_cpus and step == 1:
       f1c_pin_info = _pin_rank_threads_f1c(pinned_cpus, prefetcher=prefetcher)
       f1c_pin_done = True
       main_core_pinned = f1c_pin_info.get("main_cpu", -1) >= 0
       if ctx.is_main:
           print(
               f"[f1c] split-core pinned: main->cpu{f1c_pin_info['main_cpu']} "
               f"autograd({f1c_pin_info['autograd_threads']})->cpu{f1c_pin_info['autograd_cpu']} "
               f"prefetch->cpu{f1c_pin_info['prefetch_cpu']}",
               flush=True,
           )
   ```
3. **Note on `data.py:2515` (`_worker_loop`):** Keep `os.sched_setaffinity(0, set(self._worker_cpus))` at thread start (full rank slice during `prime()`), and let `_pin_rank_threads_f1c` narrow `prefetcher._thread.native_id` to `{cpus[2]}` after Step-1 `.backward()` — zero race condition!

---

### 2.2 `A2`: Two-Phase `ev_bwd_done` Aug Gate + Static `uint8→BF16` Aug Ring + Launch Depth Cap = 1

**Why Two-Phase (`start_h2d` + `trigger_post_bwd_aug`) Beats Naive `wait_event` Inside `next_batch()`:**
- If `_copy_stream.wait_event(ev_bwd_done)` were called inside `next_batch()` at the *start* of step `s`, `ev_bwd_done` from step `s-1` has *already* completed — so `_compiled_aug_core` would immediately fire during step `s`'s `fwd`, recreating SM contention!
- Instead, splitting `_build_gpu_batch_async` into **Stage A (un-gated PCIe H2D DMA)** and **Stage B (post-`bwd` SM aug gated on `ev_bwd_done`)** overlaps PCIe transfers 100% with `fwd+bwd`, while launching `_compiled_aug_core` strictly after `bwd(s)` finishes (during the under-utilized `zclip / opt_phase1 / NCCL` SM window!).

#### Hunk 2A — `src/second_opt/vos/data.py:2445–2520, 2648–2680, 2810–3050` (`AsyncVOSBatchPrefetcher`)

1. **`__init__` (`data.py:2455–2490`):** Add parameters `gpu_queue_depth: int = 4`, `fadvise_lookahead: int = 8`, `gate_aug_on_bwd: bool = True`:
   ```python
   self.gpu_queue_depth: int = max(2, int(gpu_queue_depth))
   self.fadvise_lookahead: int = max(1, int(fadvise_lookahead))
   self._gate_aug_on_bwd: bool = bool(gate_aug_on_bwd) and (self.device.type == "cuda")
   self._bwd_done_event: torch.cuda.Event | None = None
   # Pending H2D-completed slots awaiting `trigger_post_bwd_aug()` on `_copy_stream`:
   self._h2d_staged: collections.deque[tuple[int, int, dict[str, Any]]] = collections.deque()
   # Static GPU staging ring (Q = gpu_queue_depth + 1) to eliminate 100.7 MB FP32 allocator churn:
   self._gpu_stage_ring: list[dict[str, torch.Tensor]] = []
   self._gpu_stage_idx: int = 0
   ```
   Expose method:
   ```python
   def set_bwd_done_event(self, ev: torch.cuda.Event | None) -> None:
       """Register `ev_bwd_done` recorded right after `scaled_loss.backward()` (`A2`)."""
       self._bwd_done_event = ev
   ```
2. **Static `uint8→BF16` Ring Allocation & Zero-FP32-Copy `_compiled_aug_core` (`data.py:2648–2678, 2855–2910`):**
   - In `_ensure_gpu_stage_ring(B, T, H, W, pw, need_ign, need_dist)`: lazily pre-allocate `gpu_queue_depth + 1` static GPU staging dicts holding `rgb_u8: (B, T, H, W, 3) uint8` (`25.2 MB` — **4× smaller than `100.7 MB` FP32!**), `masks_p: (B, T, H, pw) uint8`, `valid: (B, T) uint8`, `present: (B, T) uint8`, `ign_p`, `dist_p`, `weights`, `ds_ids` (re-allocating ONLY if `(B, T, H, W)` changes on a stage boundary!).
   - In `_compiled_aug_core` (`data.py:2648`), change first argument from `frames_f32` to **`rgb_u8_g` (`uint8`, `(B, T, H, W, 3)`)** and cast inside the compiled Inductor graph:
     ```python
     def _compiled_aug_core(
         rgb_u8_g: torch.Tensor,         # (B, T, H, W, 3) uint8 — fused uint8->out_dtype/255 inside Inductor!
         masks_f32: torch.Tensor,
         valid_g: torch.Tensor,
         ign_f32: torch.Tensor | None,
         dist_f32: torch.Tensor | None,
         probs_meta_g: torch.Tensor,
     ):
         frames_in = rgb_u8_g.permute(0, 1, 4, 2, 3).contiguous().to(dtype=out_dtype) * (1.0 / 255.0)
         fr, mk, vo, io, do = gpu_vos_augment(
             frames_in, masks_f32, valid_g, ign_f32,
             training=True, dtype=out_dtype,
             distractor_bool=dist_f32, return_distractor=True,
             probs_tensor=probs_meta_g, min_prompt_pixels_tensor=probs_meta_g[18],
             pre_converted=True, **static_kw,
         )
         ...
     ```
     *(Note: check `gpu_vos_augment` when `frames_in` is `BF16` vs `FP32`: `affine` / `color_jitter` already run cleanly in `out_dtype=BF16` on `pre_converted=True` or cast to FP32 internally inside Inductor registers without materializing a `100.7 MB` HBM tensor! If `gpu_vos_augment` checks `frames.dtype == torch.float32`, let Inductor fuse `.float().mul(1.0/255.0)` inside `_compiled_aug_core` directly before the first affine/resize kernel — Inductor fuses `u8 -> fp32 -> grid_sample/normalize -> bf16` into registers with **ZERO** `100.7 MB` intermediate HBM write!)*
3. **Two-Phase Async Launch (`_stage_h2d_slot` + `trigger_post_bwd_aug`):**
   - `_stage_h2d_slot(block: bool)`: pops `slot_idx` from `self._ready_q`, copies `slot.rgb` → `ring_buf["rgb_u8"].copy_(slot.rgb, non_blocking=True)` (and masks/valid/present/ign/dist/weights/ds_ids) on `self._copy_stream`, records `slot.copy_done_event` and returns `slot_idx` to `self._free_q` immediately! Appends `(ring_idx, meta)` to `self._h2d_staged`. **Zero SM kernels launched here!**
   - `_run_aug_on_staged(wait_bwd: bool)`: pops `(ring_idx, meta)` from `self._h2d_staged`; if `wait_bwd and self._bwd_done_event is not None`: `self._copy_stream.wait_event(self._bwd_done_event)`; runs unpack + optional pre-aug resize (`cur_target_hw`, including `640²`!) + `_compiled_aug_core` on `self._copy_stream`; records `ready_ev` and pushes `(batch, ready_ev)` onto `self._gpu_q`.
   - `trigger_post_bwd_aug()`: called by `train_vos.py` immediately after `ev_bwd_done.record()` (`L6645`). While `len(self._gpu_q) < self.gpu_queue_depth` and `self._h2d_staged`: calls `_run_aug_on_staged(wait_bwd=True)` (up to `1` batch per call, keeping `_gpu_q` steadily topped up strictly in the post-bwd quiet window!).
   - `prime()`: runs `_stage_h2d_slot(block=True)` + `_run_aug_on_staged(wait_bwd=False)` `gpu_queue_depth` times so `_gpu_q` is 100% full before `dist.barrier()`.
   - `next_batch()`:
     - Safety auto-drain: if `not self._gpu_q`: ensure `self._h2d_staged` has 1 item (`_stage_h2d_slot(block=True)`) and call `_run_aug_on_staged(wait_bwd=False)` (guarantees **0% deadlock** on `ga_int > 1`, synthetic, or post-resize flush!).
     - Pop `(batch, ready_ev)` from `self._gpu_q`, `torch.cuda.current_stream(self.device).wait_event(ready_ev)`, call `_record_batch_stream(batch, cur_stream)`.
     - Immediately call `_stage_h2d_slot(block=False)` (non-blocking H2D enqueue for the next batch; if `not self._gate_aug_on_bwd`, also immediately call `_run_aug_on_staged(wait_bwd=False)` to preserve legacy behavior!).
4. **Hunk 2B — `train_vos.py:5935, 6474, 6644, 6765` (2-Slot `ev_step_done` Launch Depth Cap + `ev_bwd_done` Hook):**
   - At `L5936` (right after `_ev_ring_idx = 0`):
     ```python
     launch_depth_cap = max(0, int(getattr(args, "launch_depth_cap", 1)))
     _step_done_ring: list[torch.cuda.Event] = (
         [torch.cuda.Event(enable_timing=False) for _ in range(launch_depth_cap + 1)]
         if (use_cuda and launch_depth_cap > 0)
         else []
     )
     _bwd_done_ev: torch.cuda.Event | None = (
         torch.cuda.Event(enable_timing=False) if use_cuda else None
     )
     if _bwd_done_ev is not None and prefetcher is not None and hasattr(prefetcher, "set_bwd_done_event"):
         prefetcher.set_bwd_done_event(_bwd_done_ev)
     ```
   - At `L6473` (start of `while step <= total_steps`, BEFORE `se0.record()` and `zero_grad`):
     ```python
     # Gen 9 A2: Cap CPU->GPU launch depth strictly to `launch_depth_cap` (=1) steps in flight!
     # Step `step - (cap + 1)` completed ~100 ms ago -> `<2 us` return, 0 GPU idle, 0 runaway queue!
     if _step_done_ring and step > (launch_depth_cap + 1):
         _step_done_ring[(step - launch_depth_cap - 1) % len(_step_done_ring)].synchronize()
     ```
   - At `L6645` (immediately after `b1.record()` on the final micro-step `micro_step == ga_int - 1`):
     ```python
     if use_cuda and _bwd_done_ev is not None and micro_step == (ga_int - 1):
         _bwd_done_ev.record()
         if prefetcher is not None and hasattr(prefetcher, "trigger_post_bwd_aug"):
             prefetcher.trigger_post_bwd_aug()
     ```
   - At `L6766` (right after `step_evs[1].record()`):
     ```python
     if _step_done_ring:
         _step_done_ring[step % len(_step_done_ring)].record()
     ```

---

### 2.3 `A4`: `pending_max = 50`, Decouple `is_log_step`, `gpu_queue_depth = 4`, & `POSIX_FADV_WILLNEED`

#### Hunk 4A — `src/second_opt/vos/train_vos.py:5891` & `L6669–6679`

```python
# L5891: Increase flush interval on 600s runs (20 -> 50); `_ev_ring_size = pending_max + 4` (L5894) auto-scales to 54!
pending_max = (
    50
    if (time_budget_s >= 300.0 or self_calib_budget_s >= 300.0)
    else (20 if (time_budget_s >= 100.0 or self_calib_budget_s >= 100.0) else 10)
)
```

```python
# L6669–6679: REMOVE `is_log_step` from `should_flush`!
# `_flush_pending` already emits every `p.is_log_step` record when the 50-step batch flushes,
# preserving exact `log_every=10` JSONL logs while slashing `cudaSync` + `dist.all_reduce(fin_flag)`
# + W3-4 trunk-drain stalls by 5x (10% -> 2% of steps, saving -1.1 to -1.6 ms/step)!
should_flush = (
    (step == 1)
    or (step == total_steps)
    or should_eval
    or is_profile_allreduce
    or is_stage_entry_step
    or is_self_calib_c1
    or is_self_calib_c2
    or is_self_calib_c3
    or (len(pending) + 1) >= pending_max
    or per_step_budget_poll
)
```

> [!IMPORTANT]
> Check `L6664` (`w_before`) and `L6690` (`optimizer.set_profile_timings`):
> - Keep `is_log_step` for `w_before` (`L6664`) and `criterion(..., return_metrics=False)` (never pass `return_metrics=True` in the hot loop!).
> - Change `L6690` from `optimizer.set_profile_timings(bool(is_log_step or step == 4))` to `optimizer.set_profile_timings(bool(should_flush or step == 4))` so W3-1a timed CG capture only triggers on actual flush steps (5× fewer non-deferred timed steps!).

#### Hunk 4B — `src/second_opt/vos/data.py:175–337, 2538` (`POSIX_FADV_WILLNEED` + 8-Batch Lookahead)

1. In `VOSShardHandle.__init__` (`data.py:173`), add `self._rgb_fd: int = -1` and `self._masks_fd: int = -1`.
2. In `VOSShardHandle._ensure_open` (`data.py:184–188`), open lightweight read-only FDs (`os.open(..., os.O_RDONLY)`) for `rgb.bin` and `masks.bin` (recall `_raise_nofile_limit(65536)` already runs at `L352`; `~150` shards = `~300` FDs `<< 65,536`!), and close them cleanly in `VOSShardHandle.close()` / `__del__`.
3. In `VOSShardHandle.advise_willneed` (`data.py:314–337`) and `advise_masks_willneed` (`data.py:264–285`): prefer `os.posix_fadvise(fd, aligned_off, length, os.POSIX_FADV_WILLNEED)` (async kernel NVMe readahead with zero PTE fault/lock contention!) when `hasattr(os, "posix_fadvise") and fd >= 0`, keeping `madvise(MADV_WILLNEED)` only as fallback when `fd < 0`!
4. In `AsyncVOSBatchPrefetcher._worker_loop` (`data.py:2538`): replace `peek_upcoming_indices(4)` with **`peek_upcoming_indices(self.fadvise_lookahead)`** (default **`8` batches = `32` clips ahead** = `~720 ms` NVMe lead time at `90 ms/step`!).

---

### 2.4 `A5`: Wire `DDPBF16ZClipHookState` (`bf16_zclip_comm_hook`) + `bucket_cap_mb = 64` + Opt-In `NCCL_NVLS_ENABLE=1`

Matches Lane 2 contract (`docs/gen9_okls_g9s3_and_comm_hook_spec.md` §3.4C) **verbatim**:

1. **Opt-in `NCCL_NVLS_ENABLE=1` (BEFORE `dist.init_process_group`, inside `init_distributed` / `main` preamble):**
   ```python
   if bool(getattr(args, "nccl_nvls_enable", False)):
       os.environ.setdefault("NCCL_NVLS_ENABLE", "1")
   ```
   *(Default `False`: opt-in only until 8-GPU microbench verifies NVLS SHARP beats Ring on B300 NV18!)*
2. **DDP wrap & comm hook (`train_vos.py:5092–5112`):**
   ```python
   ddp_hook_state: Any | None = None
   if ctx.is_distributed:
       ddp_bucket_mb = max(1, int(getattr(args, "ddp_bucket_cap_mb", 64)))
       model = DDP(
           raw_model,
           device_ids=[ctx.local_rank] if ctx.device.type == "cuda" else None,
           output_device=ctx.local_rank if ctx.device.type == "cuda" else None,
           broadcast_buffers=False,
           gradient_as_bucket_view=True,
           static_graph=False,
           bucket_cap_mb=ddp_bucket_mb,
       )
       if use_bf16_allreduce:
           use_fused_hook = bool(getattr(args, "fused_ddp_zclip_hook", True))
           hook_registered = False
           if use_fused_hook:
               try:
                   from second_opt.vos.ema_clip import (
                       DDPBF16ZClipHookState,
                       bf16_zclip_comm_hook,
                   )
                   exp_numel = sum(p.numel() for p in raw_model.parameters() if p.requires_grad)
                   ddp_hook_state = DDPBF16ZClipHookState(
                       process_group=None,
                       zclip=None,  # bound right after FusedGPUZClip init at L5469!
                       expected_trainable_numel=exp_numel,
                   )
                   model.register_comm_hook(state=ddp_hook_state, hook=bf16_zclip_comm_hook)
                   hook_registered = True
               except Exception:
                   ddp_hook_state = None
           if not hook_registered:
               model.register_comm_hook(state=None, hook=ddp_default_hooks.bf16_compress_hook)
   ```
3. **Bind `zclip` onto `ddp_hook_state` (`train_vos.py:5469`, right after `zclip = FusedGPUZClip(...)`):**
   ```python
   if ddp_hook_state is not None and isinstance(zclip, FusedGPUZClip):
       ddp_hook_state.zclip = zclip
   ```
4. **Reset per step (`train_vos.py:6485`, right after `optimizer.zero_grad*` and BEFORE `for micro_step in range(ga_int):`):**
   ```python
   if ddp_hook_state is not None:
       ddp_hook_state.reset_step()
   ```
5. **Finalize ZClip from hook accum (`train_vos.py:6656–6661`):**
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
   *(Edge-case guarantee: `finalize_from_hook_accum` automatically falls back to full-grid `compute_clip_scale` on `no_sync()`, `is_profile_allreduce`, unused params, or `ga_int > 1` where `accum_numel != expected_trainable_numel`, resetting `_total_sq_buf` cleanly!)*

---

## §3. Pillar 2 — Exact Line-by-Line Gen 8B 3 Bug Fixes (`train_vos.py` + `data.py`)

### 3.1 Fix 1 — `--aug-cooldown-end-frac 0.90` (Cures `raw >= ema >= swa_95` Late-Tail Shift!)

**Live Anchor (`train_vos.py:6368–6412`):** Currently `aug_cd_start = max(0.0, 1.0 - aug_cd_frac)` cools `scale_jitter (0.25 → 0.00)` all the way to `progress = 1.00`, causing a `2.6–3.5×` late-tail loss shift during `[90% → 100%]` BF16 cooldown (`docs/gen9_optimizer_schedule_and_swa_frontier.md` §1.2).

```python
# Replace train_vos.py:6368–6382:
aug_cd_end = min(1.0, max(0.05, float(getattr(args, "aug_cooldown_end_frac", 1.0))))
aug_cd_start = max(0.0, aug_cd_end - aug_cd_frac)
if aug_cd_frac > 0.0 and progress >= aug_cd_start and has_pref_set_aug and do_scalar_sched_update:
    # Linearly ramps 0.0 -> 1.0 across [aug_cd_start, aug_cd_end], then stays clamped at 1.0
    # across [aug_cd_end, 1.00] so the entire BF16 cooldown window is 100% distribution-stationary!
    cd_u = min(1.0, max(0.0, (progress - aug_cd_start) / max(1e-6, aug_cd_end - aug_cd_start)))
    cd_scale = 1.0 - cd_u * (1.0 - aug_cd_min_scale)
    ...
```

> [!TIP]
> **Coupling Rule:** Always set `--aug-cooldown-end-frac (1.0 - fp8_bf16_cooldown_frac)`:
> - `10%` BF16 CD (`fp8_bf16_cooldown_frac = 0.10`) → **`--aug-cooldown-end-frac 0.90`** (with `aug_cooldown_frac = 0.25`, cools smoothly over `[0.65 → 0.90]`, 100% stationary over `[0.90 → 1.00]`).
> - `5%` BF16 CD (`fp8_bf16_cooldown_frac = 0.05`) → **`--aug-cooldown-end-frac 0.95`** (cools `[0.70 → 0.95]`, 100% stationary over `[0.95 → 1.00]`).

---

### 3.2 Fix 2 — `L_dist` Stage-1 Ramp (`0.0 @ 256² → 0.15 @ 384/512² → 0.05` WSD Cooldown Floor)

**Live Anchor (`train_vos.py:4561–4566`, `L6405–6416`):** Flat `0.20` from Step 1 suppressed early foreground recall at `256²` (`DAVIS17 -0.63 pp`, `Custom -1.41 pp`), and `--distractor-cooldown-floor` defaulted to `-1.0` (never cooling down).

1. **Setup (`train_vos.py:4565`, right after `distractor_cooldown_floor`):**
   ```python
   distractor_stage1_weight = float(getattr(args, "distractor_stage1_weight", -1.0))
   distractor_ramp_start_stage = int(getattr(args, "distractor_ramp_start_stage", 1))
   distractor_ramp_steps = max(0, int(getattr(args, "distractor_ramp_steps", 200)))
   distractor_ramp_origin_step: int | None = None
   ```
2. **Step-Loop Schedule (`train_vos.py:6405–6416`, inside `do_scalar_sched_update`):**
   ```python
   if use_distractor_loss and do_scalar_sched_update:
       # Phase A: Stage-1 ramp (e.g., 0.0 during 256^2 stage 0, linear ramp 0.0 -> 0.15 over 200 steps in Stage 2!)
       if distractor_stage1_weight >= 0.0 and cur_stage_idx < distractor_ramp_start_stage:
           cur_dist_w = distractor_stage1_weight
       else:
           if distractor_stage1_weight >= 0.0 and distractor_ramp_origin_step is None:
               distractor_ramp_origin_step = step
           if distractor_stage1_weight >= 0.0 and distractor_ramp_steps > 0 and distractor_ramp_origin_step is not None:
               ramp_u = min(1.0, max(0.0, float(step - distractor_ramp_origin_step) / float(distractor_ramp_steps)))
               cur_dist_w = distractor_stage1_weight + ramp_u * (distractor_loss_weight - distractor_stage1_weight)
           else:
               cur_dist_w = distractor_loss_weight
       # Phase B: WSD/aug cooldown decay down to `distractor_cooldown_floor` (e.g. 0.15 -> 0.05 over [0.65 -> 0.90] or WSD decay)
       if distractor_cooldown_floor >= 0.0:
           dist_cd_start = (
               aug_cd_start
               if aug_cd_frac > 0.0
               else max(0.0, 1.0 - float(args.wsd_decay_frac))
           )
           dist_cd_end = aug_cd_end if aug_cd_frac > 0.0 else 1.0
           if progress >= dist_cd_start:
               du = min(1.0, max(0.0, (progress - dist_cd_start) / max(1e-6, dist_cd_end - dist_cd_start)))
               cos_d = 0.5 * (1.0 + math.cos(math.pi * du))
               cur_dist_w = distractor_cooldown_floor + (cur_dist_w - distractor_cooldown_floor) * cos_d
       if has_crit_set_dist:
           criterion.set_distractor_loss_weight(cur_dist_w)
       elif hasattr(criterion, "distractor_loss_weight"):
           criterion.distractor_loss_weight = cur_dist_w
   ```
   *(Zero Dynamo recompiles: `VOSLossQ4` / `CompilableVOSLoss` are initialized with sticky `enable_distractor_schedule=True`, so `0.0 → 0.15 → 0.05` writes strictly to the `0-D` GPU buffer `_buf_w8[6]`!)*

---

### 3.3 Fix 3 — Strictly-Monotonic Zero-Teleport Multi-Stride `{1..4}` + `15%` Long-Span (`data.py`)

**Live Bug Fixed (`data.py:1006–1053`):** Current `temporal_stride_v2` uses ping-pong `[0, 2, 4, 6, 7, 5, 3, 1]` and backward jumps `[0, 3, 4, 5, 6, 7, 1, 2]`, violating causality for `GDN2` delta-memory and `Local4DCorr` motion priors!

#### Hunk 3A — GPU-Side Strictly-Monotonic Sub-Sampling (`data.py:1006–1053`, `0` Disk Rebuild, `0` Recompiles!)

Replace the non-monotonic `idx_t` table in `gpu_vos_augment` when `temporal_stride_mode == "monotonic"` (default in Gen 9):

```python
# Strictly non-decreasing (`idx[t] >= idx[t-1]`, `idx[0] == 0`) monotonic jump patterns for T=8:
# Duplicate tail slots have `valid_mask_out = 0` so loss/occ NEVER supervise frozen repeated frames,
# while GDN2 / FA3D / Local4DCorr experience genuine causal 2x-3x forward motion jumps with ZERO backward teleports!
#   Mode 0 (stride-2 causal): [0, 2, 4, 6, 7, 7*, 7*, 7*]   valid_keep = [1, 1, 1, 1, 1, 0, 0, 0]
#   Mode 1 (stride-3 causal): [0, 3, 6, 7, 7*, 7*, 7*, 7*]   valid_keep = [1, 1, 1, 1, 0, 0, 0, 0]
#   Mode 2 (mixed 1-2-2-2):   [0, 1, 3, 5, 7, 7*, 7*, 7*]   valid_keep = [1, 1, 1, 1, 1, 0, 0, 0]
#   Mode 3 (mixed 2-1-2-2):   [0, 2, 3, 5, 7, 7*, 7*, 7*]   valid_keep = [1, 1, 1, 1, 1, 0, 0, 0]
if temporal_stride_mode == "monotonic" and T >= 6:
    if T == 8:
        perm_tbl = torch.tensor(
            [
                [0, 2, 4, 6, 7, 7, 7, 7],
                [0, 3, 6, 7, 7, 7, 7, 7],
                [0, 1, 3, 5, 7, 7, 7, 7],
                [0, 2, 3, 5, 7, 7, 7, 7],
            ],
            device=dev,
            dtype=torch.long,
        )
        valid_tbl = torch.tensor(
            [
                [1, 1, 1, 1, 1, 0, 0, 0],
                [1, 1, 1, 1, 0, 0, 0, 0],
                [1, 1, 1, 1, 1, 0, 0, 0],
                [1, 1, 1, 1, 1, 0, 0, 0],
            ],
            device=dev,
            dtype=torch.bool,
        )
    else:
        # Generic strictly monotonic builder for arbitrary T (e.g. T=16): stride 2, 3, 4 prefixes + masked tail
        p_rows, v_rows = [], []
        for s_step in (2, 3, 4):
            raw_idx = [min(T - 1, i * s_step) for i in range(T)]
            keep_v = [True] + [raw_idx[i] > raw_idx[i - 1] for i in range(1, T)]
            p_rows.append(raw_idx)
            v_rows.append(keep_v)
        perm_tbl = torch.tensor(p_rows, device=dev, dtype=torch.long)
        valid_tbl = torch.tensor(v_rows, device=dev, dtype=torch.bool)

    mode_i = torch.randint(0, perm_tbl.shape[0], (B,), device=dev, generator=generator)
    sel_idx = perm_tbl[mode_i]        # (B, T)
    sel_keep = valid_tbl[mode_i]      # (B, T) bool
    ident = torch.arange(T, device=dev, dtype=torch.long).unsqueeze(0).expand(B, T)
    do_stride = (torch.rand((B,), device=dev, generator=generator) < eff_ts_prob)  # (B,) bool
    gather_idx = torch.where(do_stride.unsqueeze(1), sel_idx, ident)
    # Apply branchless gather to frames, masks, valid, ign, dist; mask out repeated tail slots cleanly!
    ...
    valid_out = torch.where(do_stride.unsqueeze(1), valid_out & sel_keep, valid_out)
```

#### Hunk 3B — Host-Side True Multi-Stride `{1..4}` + `15%` Long-Span on `T_src > T_out` Shards (`data.py:286–313, 517–530`)

When a shard has native `T_src > T_out` (e.g., `v7_t16_real` or future variable-length `v9` long shards loaded into a `T=8` training window), sample **8 genuinely distinct strictly-increasing frames** directly on host in `VOSShardHandle.read_into_strided`:

```python
def sample_monotonic_frame_indices(
    t_src: int,
    t_out: int,
    rng: np.random.Generator,
    *,
    long_span_prob: float = 0.15,
    max_stride: int = 4,
) -> np.ndarray:
    """Return strictly increasing `t_out` indices in `[0, t_src - 1]` (0 backward teleports!)."""
    if t_src <= t_out:
        return np.arange(t_out, dtype=np.int64) % max(1, t_src)
    if rng.random() < long_span_prob:
        # 15% Long-Span: anchor t=0 near start, span up to full clip length monotonically!
        span_lo = min(t_src - 1, max(t_out - 1, int(0.65 * (t_src - 1))))
        end_i = int(rng.integers(span_lo, t_src))
        start_i = int(rng.integers(0, max(1, end_i - (t_out - 1) + 1)))
        pts = np.linspace(start_i, end_i, num=t_out)
        idx = np.rint(pts).astype(np.int64)
        # Enforce strict monotonicity `idx[k] > idx[k-1]`:
        for k in range(1, t_out):
            if idx[k] <= idx[k - 1]:
                idx[k] = min(t_src - 1, idx[k - 1] + 1)
        return idx
    # 85% Multi-Stride {1, 2, 3, 4} bounded by `(t_src - 1) // (t_out - 1)`:
    hi_s = max(1, min(int(max_stride), (t_src - 1) // max(1, t_out - 1)))
    stride = int(rng.integers(1, hi_s + 1))
    max_start = max(0, t_src - 1 - stride * (t_out - 1))
    start = int(rng.integers(0, max_start + 1))
    return start + stride * np.arange(t_out, dtype=np.int64)
```

*(Also wire `--mono-multistride-t16-prob` [aligned with `docs/gen9a_screen_plan.md` `#807` `g9a_1_mono_multistride`, e.g. `0.25`]: when `t16_manifest` is supplied alongside `T=8` training, mix rank-synchronized batches from `v7_t16_real` sliced strictly monotonically with `sample_monotonic_frame_indices(..., t_out=8, long_span_prob=long_span_stride_prob, max_stride=4)` into the `T=8` stream! Thread `temporal_stride_mode` into `AsyncVOSBatchPrefetcher._get_or_build_compiled_aug`'s cache signature `sig` at `data.py:2605` so switching modes cleanly compiles the monotonic graph once with zero guard failures!)*

---

## §4. Pillar 3 — Gen 9 Loss, Schedule, Power-EMA, & 4-Stage `640²` Polish Hooks (`train_vos.py`)

### 4.1 Criterion Wiring (`--vos-loss-backend {auto,q4,compilable,eager}` + `L_proto` / `L_flicker` / `L_dist v2`)

**Live Anchor (`train_vos.py:5250–5289`):** Currently `--compile-regions` hardwires `CompilableVOSLoss`, completely bypassing `VOSLossQ4`!

```python
# Replace train_vos.py:5250–5289:
distractor_topk_pixels = max(0, int(getattr(args, "distractor_topk_pixels", 0)))
distractor_topk_blend = float(getattr(args, "distractor_topk_blend", 0.5))
proto_loss_weight = float(getattr(args, "proto_loss_weight", 0.0) or 0.0)
proto_margin_same = float(getattr(args, "proto_margin_same", 0.25))
proto_margin_anc = float(getattr(args, "proto_margin_anc", 0.20))
flicker_loss_weight = float(getattr(args, "flicker_loss_weight", 0.0) or 0.0)
flicker_occ_weight = float(getattr(args, "flicker_occ_weight", 0.0) or 0.0)
use_proto_loss = proto_loss_weight > 0.0
use_flicker_loss = (flicker_loss_weight > 0.0) or (flicker_occ_weight > 0.0)

for k_opt, v_opt in (
    ("distractor_topk_pixels", distractor_topk_pixels),
    ("distractor_topk_blend", distractor_topk_blend),
    ("proto_loss_weight", proto_loss_weight),
    ("proto_margin_same", proto_margin_same),
    ("proto_margin_anc", proto_margin_anc),
    ("flicker_loss_weight", flicker_loss_weight),
    ("flicker_occ_weight", flicker_occ_weight),
):
    if k_opt in loss_sig:
        criterion_kwargs[k_opt] = v_opt

base_criterion = VOSLoss(**criterion_kwargs)
...
loss_backend = str(getattr(args, "vos_loss_backend", "auto") or "auto").strip().lower()
ohem_max_f = max(ohem_anneal_start, ohem_anneal_end) if use_ohem_anneal else None
criterion: Any = base_criterion
resolved_loss_backend = "eager"

if ctx.device.type == "cuda" and loss_version == "v2":
    if loss_backend in ("auto", "q4"):
        try:
            from second_opt.vos.loss_kernels import make_vos_loss_q4

            q4_sig = inspect.signature(make_vos_loss_q4).parameters
            q4_kw: dict[str, Any] = {"device": ctx.device, "compile_core": False}
            for k_q4, v_q4 in (
                ("ohem_max_frac", ohem_max_f),
                ("enable_distractor_schedule", use_distractor_loss),  # sticky -> 0 recompiles across 0.0->0.15->0.05!
                ("enable_proto_schedule", use_proto_loss),
                ("enable_flicker_schedule", use_flicker_loss),
                ("distractor_topk_pixels", distractor_topk_pixels),
                ("distractor_topk_blend", distractor_topk_blend),
                ("proto_loss_weight", proto_loss_weight),
                ("flicker_loss_weight", flicker_loss_weight),
                ("flicker_occ_weight", flicker_occ_weight),
            ):
                if k_q4 in q4_sig:
                    q4_kw[k_q4] = v_q4
            criterion = make_vos_loss_q4(base_criterion, **q4_kw)
            resolved_loss_backend = "q4"
        except Exception as exc:
            if loss_backend == "q4":
                raise RuntimeError(f"--vos-loss-backend=q4 requested but unavailable: {exc}") from exc
            resolved_loss_backend = "fallback_compilable"

    if resolved_loss_backend != "q4" and (loss_backend == "compilable" or (loss_backend == "auto" and use_regional_compile)):
        comp_sig = inspect.signature(make_compilable_vos_loss).parameters
        comp_kw: dict[str, Any] = dict(
            device=ctx.device,
            mode=str(args.compile_mode),
            dynamic=False,
            fullgraph=True,
            ohem_max_frac=ohem_max_f,
            compile_core=True,
        )
        for k_c, v_c in (
            ("enable_distractor_schedule", use_distractor_loss),
            ("enable_proto_schedule", use_proto_loss),
            ("enable_flicker_schedule", use_flicker_loss),
        ):
            if k_c in comp_sig:
                comp_kw[k_c] = v_c
        criterion = make_compilable_vos_loss(base_criterion, **comp_kw)
        resolved_loss_backend = "compilable"
    elif resolved_loss_backend != "q4" and bool(getattr(args, "fused_vos_loss", False)):
        from second_opt.vos.loss_kernels import patch_vos_loss_v2
        criterion = patch_vos_loss_v2(base_criterion, lovasz_mode="hist_exact", device=ctx.device)
        resolved_loss_backend = "fused_v2"
```

- **Q4 Scratch Cache Hygiene:** Define helper `_clear_vos_q4_caches_safe()` calling `clear_vos_q4_caches()` inside `try/except ImportError`, and invoke it on:
  1. Every progressive `(cur_target_hw, cur_target_t)` transition (`train_vos.py:6340`, e.g. `256²→384²→512²→640²`), AND
  2. Right before `_run_full_eval` (`train_vos.py:5565`) so Q4 scratch buffers never pin HBM during `Eval-v3`!
- **Forward Kwarg Guard (`L6565`):** Already checks `criterion_accepts_corr_aux` and `criterion_accepts_distractor`; ensure `return_aux=True` is passed to `model(...)` whenever `use_aux_sup or use_corr_aux or use_proto_loss` so `out["corr_aux"]` (`q, k`) is always present for `L_proto`!

---

### 4.2 Coupled Power-EMA / SWA / `cosWSD` Schedule Presets (`docs/gen9_optimizer_schedule_and_swa_frontier.md` §3)

No code rewrite needed for `PowerModelEMA` / `ShardedPowerModelEMA` (`train_vos.py:5151–5192` already parses `--ema-power-sigmas`, `--swa-tail-fracs`, `--ema-update-every`, `--wsd-decay-frac`!). Enforce these **exact coupled launch presets** in all Gen 9 specs and record `resolved_loss_backend`, `aug_cooldown_end_frac`, `f1c_pin_info`, and `eval_v3_cfg` in `summary.json`:

| Regime | `--fp8-bf16-cooldown-frac` | `--aug-cooldown-end-frac` | `--ema-power-sigmas` | `--swa-tail-fracs` | `--ema-update-every` | `--wsd-decay-frac` |
|---|---:|---:|---|---|---:|---:|
| **Gen 9 3-Stage `512²` (`10%` CD)** | `0.10` | **`0.90`** | **`0.015,0.030,0.060`** | **`0.05,0.10,0.15`** | **`2`** | **`0.35`** *(or `0.30`)* |
| **Gen 9 3-Stage `512²` (`5%` CD, `G9-K3`)** | `0.05` | **`0.95`** | **`0.015,0.025,0.045`** | **`0.03,0.05,0.08`** | **`2`** | **`0.35`** |
| **Gen 9 4-Stage `640²` Polish (`10/25/50/15`)** | `0.10` | **`0.90`** | **`0.015,0.030,0.060`** | **`0.05,0.10,0.15`** | **`2`** | **`0.30` (LOCKED!)** |

---

### 4.3 4-Stage `640²` Polish (`256:8:0.10,384:8:0.25,512:8:0.50,640:8:0.15`) + `SelfCalibratingStepBudget` Exact Fix

**Two Live Bugs Found & Fixed Here:**
1. **`bf16_cooldown_slowdown = 1.045` (`train_vos.py:1328`) is 5× too low under NVFP4:** Measured live `g8b_1` NVFP4→BF16 cooldown ratio is `146.1 / 116.4 = 1.255×`, causing `g8b_1` (`608.8 s` active / `644.9 s` total) and `g8b_2` (`616.5 s` active / `678.3 s` total) to overshoot `600.0 s`!
2. **Check 3 (`train_vos.py:6446, 6877`) ONLY fires for Stage-4 `T=16`, NOT Stage-4 `640²` (`T=8`)!** Without Check 3 firing inside `640²` + accurate `(512, 640)` prior ratio, `SelfCalib` would lock `final_total_steps` at `512²` using a wrong `640²` prior (`(640/512)^1.55 = 1.41` fallback) and never re-lock once `ms_640` is measured!

#### Hunk 4C — `src/second_opt/vos/train_vos.py:1328, 1366, 5880, 6180–6186, 6340, 6441–6454, 6877–6915`

1. **`SelfCalibratingStepBudget._res_prior_ratio` (`train_vos.py:1366–1378`):** Add measured B300 `640²` ratios:
   ```python
   (512, 640): 1.44,
   (640, 512): 1.0 / 1.44,
   (384, 640): 2.27,
   (640, 384): 1.0 / 2.27,
   (256, 640): 2.65,
   (640, 256): 1.0 / 2.65,
   ```
2. **`SelfCalibratingStepBudget` construction (`train_vos.py:5880`):** Pass dynamic `bf16_cooldown_slowdown`:
   ```python
   bf16_cd_slow = 1.24 if nvfp4_enabled else (1.12 if fp8_enabled else 1.0)
   self_calib = SelfCalibratingStepBudget(
       ...,
       bf16_cooldown_slowdown=bf16_cd_slow,
   )
   ```
3. **Generalize Check 3 to BOTH Stage-4 `640²` Polish AND Stage-4 `T=16` (`train_vos.py:6180–6186, 6441–6454, 6877–6915`):**
   - `c2_stage_idx` (`L6180`) already resolves to Stage 3 (`512²`, index 2 when `clip_h == 512`)!
   - Define:
     ```python
     has_640_polish_stage = (
         len(prog_stages_3d) >= 4
         and prog_stages_3d[-1][0] > prog_stages_3d[c2_stage_idx][0]
     )
     has_c3_polish_stage = bool(has_t16_stage or has_640_polish_stage)
     c3_stage_start_step: int | None = None
     ```
   - On stage transition (`L6340`):
     - When `cur_stage_idx == len(prog_stages_3d) - 1 and has_c3_polish_stage and c3_stage_start_step is None`: set `c3_stage_start_step = step` (replacing `t16_stage_start_step`).
     - Call `_clear_vos_q4_caches_safe()`.
     - **CRITICAL:** On `512 → 640` stage entry, reset NVFP4 amax rings (already done on `hw` change) and do **NOT** flush OKLS curvature (only flush at `90%` BF16 CD, since `fov_norm_rope` + `coord_step=1/31` SIREN give `0.0000` shift!).
   - At `L6446`: trigger `is_self_calib_c3` using `has_c3_polish_stage` and `c3_stage_start_step` (`eff_c3_offset = 10` for `640²`, `16` for interleaved `T=16`)!
   - In `update_check3` (`L1610–1642`) and `L6877–6915`: when `f_t3 == clip_t` (i.e. `640² T=8` polish, `p_inter == 0.0`), `update_check3` already measures `med_ms_final = steady_ms_for_key(f_hw3, f_t3)` and computes `cd_share = min(1.0, fp8_cooldown_frac / final_stage_frac)` (with `0.10 / 0.15 = 0.667` of `640²` steps running in BF16 CD at `1.24×`!) → locks `final_total_steps` to within **`±1.5 s`** of `600.0 s`!
   - Also verify `prefetcher.set_target_hw(640)` (`data.py`) upsamples `512² → 640²` cleanly on `_copy_stream` (`mode="bilinear"` for RGB, `mode="nearest"` for masks/ignore/distractor — `F.interpolate` already supports both up and down!).

---

## §5. Pillar 4 — `Eval-v3` Speed & Accuracy Spec (`train_vos.py:1877–3110` + `_run_full_eval`)

### 5.1 Live Eval Wall-Time Bottleneck Audit & Exact `Eval-v3` Savings Breakdown

Confirmed at `train_vos.py:2599`: `evaluate_vos_validation` runs inside `with eval_eager_guard(eval_model):` (**ZERO Dynamo compilation during eval!**). Yet live Dual-Val (`Pri 128` + `Cust 23`) takes **`~75 s`** because `BestEMA` currently runs **7 sequential unbatched forward passes** AND recomputes Chunk-1 orig from scratch inside TTA ROI-Zoom (`L3027: tta_rz_c1_cache = {}`)!

| Eval Pass (BestEMA, `Pri 128` + `Cust 23` across 8× B300) | Live Gen 8B (`s`) | `Eval-v3` (`s`) | Exact Mechanism |
|---|---:|---:|---|
| Raw + `6` EMA/SWA Base Scans (no TTA) | `~18 s` | `~18 s` | Unchanged (needed to select `#1` BestEMA) |
| BestEMA Base + Base H-Flip TTA | `~6.5 s` | **`~3.8 s`** | **`2×B` batched `[x, flip(x)]`** in 1 eager forward (`B<=8 → 2×B<=16`, `<36 GiB` HBM3e!) |
| BestEMA `SAM2Long` + `ROI-Zoom` + `Composed` (orig) | `~18.5 s` | **`~11.5 s`** *(or `~8.0 s` slim)* | Shares `rz_c1_cache`; `--eval-slim-best` skips unused standalone `SAM2Long` pass |
| BestEMA `TTA SAM2Long` + `TTA Composed` (Chunk-1 + Chunk-2) | `~32.0 s` | **`~11.5 s`** *(or `~7.5 s` slim)* | **`orig_c1_cache=rz_c1_cache` (`-50%` C1!)** + **`2×K` batched H-Flip** on C2 & S2L! |
| **Total Dual-Val (`512²` Eval-v3)** | **`~75.0 s`** | **`~44.8 s`** (`~37.3 s` slim) | **`-30.2 s` (`-37.7 s` slim!) saved per run!** |
| Optional BestEMA-only `512² + 640²` MS-TTA (`--eval-multiscale-640`) | n/a | **`+5.5 s`** (`~50.3 s` total) | `2×4` batched `640²` H-Flip on BestEMA only (`<32 GiB` HBM3e) — still **`-25 s` faster than Gen 8B!** |

---

### 5.2 Exact Line-by-Line `Eval-v3` Code Diffs (`train_vos.py`)

#### Hunk 5A — Confidence-Weighted Clamped-Logit TTA Fusion (`train_vos.py:1877–1900`)

```python
def _combine_binary_hflip_tta(
    z_orig: torch.Tensor,
    z_flip_unflipped: torch.Tensor,
    *,
    fusion_mode: str = "conf_clamped",
    clamp_val: float = 5.0,
    conf_beta: float = 2.0,
) -> torch.Tensor:
    """Gen 9 Eval-v3 (`#800`): FP32 Confidence-Weighted Clamped-Logit H-Flip TTA Fusion.

    Prevents a single over-confident hallucinated flip logit (e.g. +18 vs -2) from overpowering a
    calibrated prediction (`clamp_val=5.0`), while giving up to `(1 + conf_beta)=3x` weight to
    high-certainty predictions over ambiguous `p ≈ 0.5` boundary flips (`conf_beta=2.0`).
    """
    z1 = z_orig.float()
    z2 = z_flip_unflipped.float()
    if str(fusion_mode) != "conf_clamped":
        return 0.5 * (z1 + z2)
    c = max(1e-3, float(clamp_val))
    z1_c = z1.clamp(-c, c)
    z2_c = z2.clamp(-c, c)
    beta = max(0.0, float(conf_beta))
    if beta <= 0.0:
        return 0.5 * (z1_c + z2_c)
    # |2*sigmoid(z) - 1| == |tanh(z / 2)| in [0, 1] (zero NaN, pure FP32 elementwise!)
    w1 = 1.0 + beta * torch.tanh(0.5 * z1_c).abs()
    w2 = 1.0 + beta * torch.tanh(0.5 * z2_c).abs()
    return (w1 * z1_c + w2 * z2_c) / (w1 + w2)
```

#### Hunk 5B — `2×B` Batched H-Flip + `orig_out` Zero-Recompute Bypass (`train_vos.py:1901–1936`)

```python
def _eval_model_forward_tta(
    eval_model: nn.Module,
    frames: torch.Tensor,
    prompt_mask: torch.Tensor,
    amp_ctx_factory: Callable[[], Any],
    *,
    tta_hflip: bool = False,
    orig_out: tuple[torch.Tensor, torch.Tensor | None] | None = None,
    batch_hflip: bool = True,
    tta_max_batch: int = 8,
    fusion_mode: str = "conf_clamped",
    clamp_val: float = 5.0,
    conf_beta: float = 2.0,
    return_pair: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None] | tuple[torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor]:
    """Run eval forward with optional Eval-v3 2xB batched H-Flip TTA and zero-recompute `orig_out` bypass."""
    B = int(frames.shape[0])
    if not tta_hflip:
        if orig_out is not None:
            z1, o1 = orig_out
        else:
            with amp_ctx_factory():
                out1 = eval_model(frames, prompt_mask, return_aux=False)
                z1 = out1["mask_logits"]
                o1 = out1.get("occ_logits")
        return (z1, o1, z1, z1) if return_pair else (z1, o1)

    if orig_out is not None:
        # Zero-recompute fast path (e.g. Chunk-1 ROI cache hit: skip orig forward completely = -50% C1 compute!)
        z1, o1 = orig_out
        with amp_ctx_factory():
            out2 = eval_model(frames.flip(-1), prompt_mask.flip(-1), return_aux=False)
            z2_u = out2["mask_logits"].flip(-1)
            o2 = out2.get("occ_logits")
    elif batch_hflip and B > 0 and B <= int(tta_max_batch):
        # 2xB Batched H-Flip TTA (runs inside `eval_eager_guard` -> 0 Dynamo recompiles, 1 weight read!)
        frames_2x = torch.cat([frames, frames.flip(-1)], dim=0)
        prompt_2x = torch.cat([prompt_mask, prompt_mask.flip(-1)], dim=0)
        with amp_ctx_factory():
            out_2x = eval_model(frames_2x, prompt_2x, return_aux=False)
            z_all = out_2x["mask_logits"]
            o_all = out_2x.get("occ_logits")
        z1 = z_all[:B]
        z2_u = z_all[B:].flip(-1)
        o1 = o_all[:B] if o_all is not None else None
        o2 = o_all[B:] if o_all is not None else None
    else:
        with amp_ctx_factory():
            out1 = eval_model(frames, prompt_mask, return_aux=False)
            z1 = out1["mask_logits"]
            o1 = out1.get("occ_logits")
        with amp_ctx_factory():
            out2 = eval_model(frames.flip(-1), prompt_mask.flip(-1), return_aux=False)
            z2_u = out2["mask_logits"].flip(-1)
            o2 = out2.get("occ_logits")

    z_comb = _combine_binary_hflip_tta(
        z1, z2_u, fusion_mode=fusion_mode, clamp_val=clamp_val, conf_beta=conf_beta
    )
    o_comb: torch.Tensor | None = None
    if o1 is not None and o2 is not None:
        o_comb = _combine_binary_hflip_tta(
            o1, o2, fusion_mode=fusion_mode, clamp_val=clamp_val, conf_beta=min(1.0, conf_beta)
        )
    elif o1 is not None:
        o_comb = o1.float()
    if return_pair:
        return z_comb, o_comb, z1.float(), z2_u.float()
    return z_comb, o_comb
```

#### Hunk 5C — Zero-Recompute `orig_c1_cache` Sharing + `ROI-Guard 4` H-Flip Consistency Damping (`_eval_roi_zoom_batch`, `train_vos.py:2139–2482`)

1. **Add parameters to `_eval_roi_zoom_batch` (`L2139`):**
   - `orig_c1_cache: dict[tuple[int, int, int, int], tuple[torch.Tensor, torch.Tensor | None]] | None = None`
   - `tta_fusion_mode: str = "conf_clamped"`, `tta_clamp_val: float = 5.0`, `tta_conf_beta: float = 2.0`, `tta_batch_2x: bool = True`, `tta_max_batch: int = 8`
   - `roi_guard4_iou_thresh: float = 0.20`
2. **In Chunk-1 forward (`L2318–2346`):**
   ```python
   orig_c1_hit = orig_c1_cache.get(c1_key) if (tta_hflip and orig_c1_cache is not None) else None
   if c1_cache is not None and c1_key in c1_cache:
       z_c1, o_c1, z_c1_orig, z_c1_flip = c1_cache[c1_key]
   else:
       z_c1, o_c1, z_c1_orig, z_c1_flip = _eval_model_forward_tta(
           eval_model, crop_fr_c1, crop_pm_c1, amp_ctx_factory,
           tta_hflip=tta_hflip,
           orig_out=orig_c1_hit,   # <- ZERO-RECOMPUTE Chunk-1 orig bypass (-50% C1 TTA compute!)
           batch_hflip=tta_batch_2x,
           tta_max_batch=tta_max_batch,
           fusion_mode=tta_fusion_mode,
           clamp_val=tta_clamp_val,
           conf_beta=tta_conf_beta,
           return_pair=True,
       )
       if c1_cache is not None:
           c1_cache[c1_key] = (z_c1, o_c1, z_c1_orig, z_c1_flip)
   ```
   *(Store `(z_c1, o_c1)` into `rz_c1_cache` during the non-TTA pass as `rz_c1_cache[c1_key] = (z_c1, o_c1)`, and pass `orig_c1_cache=rz_c1_cache` into the TTA Composed call at `L3051`!)*
3. **In `_paste_roi_frame` (`L2224–2280`) — `ROI-Guard 4` (H-Flip Crop IoU Agreement Damping):**
   - Pass optional `crop_z_orig_kt: torch.Tensor | None = None`, `crop_z_flip_kt: torch.Tensor | None = None` for each frame `(k, t)` (both in Chunk-1 and Chunk-2 when `tta_hflip=True`!).
   - Immediately after existing Guards 1–3 compute `eff_alpha`, apply Guard 4 (strictly per-frame `t`, 100% causal!):
     ```python
     # ROI-Guard 4 (`#800` Eval-v3): If orig & H-Flip zoomed crops disagree severely (IoU < 0.20),
     # halve paste authority so hallucinated zoomed crops cannot corrupt the base 512^2 prediction!
     if (
         tta_hflip
         and roi_guard4_iou_thresh > 0.0
         and crop_z_orig_kt is not None
         and crop_z_flip_kt is not None
     ):
         m1 = crop_z_orig_kt > 0.0
         m2 = crop_z_flip_kt > 0.0
         union_g4 = float((m1 | m2).sum().item())
         if union_g4 > 0.0:
             crop_agree_iou = float((m1 & m2).sum().item()) / union_g4
             if crop_agree_iou < float(roi_guard4_iou_thresh):
                 eff_alpha *= 0.5
     ```

#### Hunk 5D — Batched Base H-Flip + Strictly-Causal `512² + 640²` Multi-Scale TTA (`evaluate_vos_validation`, `train_vos.py:2623–2668, 3025–3110` & `_run_full_eval:5656–5705`)

1. **Batched Base + Base-TTA Forward (`train_vos.py:2623–2664`):**
   - When `eval_tta_hflip and eval_tta_batch_2x and frames.shape[0] <= eval_tta_max_batch`:
     run ONE `2×B` batched forward on `[frames, frames.flip(-1)]` at `L2624`, slicing:
     - `mask_logits = z_all[:B]`, `occ_logits = o_all[:B]` (feeds `val_loss` + ALL legacy non-TTA accumulators **100% bit-identically!**)
     - `z2_u = z_all[B:].flip(-1)`, `o2 = o_all[B:]` → fuse via `_combine_binary_hflip_tta` directly into `(z_tta, o_tta)` with **0 extra forward**!
2. **BestEMA-Only Strictly-Causal `512² + 640²` Multi-Scale TTA (`L2665`, strictly gated by `eval_multiscale_640=True`):**
   - **Precondition:** Only enable `--eval-multiscale-640` AFTER Lane 3 lands the 5-line `hyena_nd.py` `coord_step = 1/(H_ref-1)` fix (`#793`)!
   - **Strictly Causal Formula (applied BEFORE `SAM2Long + ROI-Zoom-v2 + Knee-HMM`, keeping all legacy `512²` metrics untouched!):**
     ```python
     z_ms640_base: torch.Tensor | None = None
     o_ms640_base: torch.Tensor | None = None
     if eval_multiscale_640:
         B_ms, T_ms, _, H_ms, W_ms = frames.shape
         frames_640 = F.interpolate(
             frames.reshape(B_ms * T_ms, 3, H_ms, W_ms),
             size=(640, 640),
             mode="bilinear",
             align_corners=False,
         ).reshape(B_ms, T_ms, 3, 640, 640)
         prompt_640 = F.interpolate(prompt.float(), size=(640, 640), mode="nearest").to(dtype=prompt.dtype)
         # Chunk into sub-batches <= eval_ms640_max_batch (default 4 -> 2x4=8 @ 640^2 uses <32 GiB HBM3e!)
         z640_parts, o640_parts = [], []
         mb_640 = max(1, int(eval_ms640_max_batch))
         for s0 in range(0, B_ms, mb_640):
             s1 = min(B_ms, s0 + mb_640)
             z_p, o_p = _eval_model_forward_tta(
                 eval_model, frames_640[s0:s1], prompt_640[s0:s1], amp_ctx_factory,
                 tta_hflip=eval_tta_hflip,
                 batch_hflip=eval_tta_batch_2x,
                 tta_max_batch=mb_640,
                 fusion_mode=eval_tta_fusion,
                 clamp_val=eval_tta_clamp,
                 conf_beta=eval_tta_conf_beta,
             )
             z_p_512 = F.interpolate(
                 z_p.float().reshape((s1 - s0) * T_ms, 1, 640, 640),
                 size=(H_ms, W_ms),
                 mode="bilinear",
                 align_corners=False,
             ).reshape(s1 - s0, T_ms, 1, H_ms, W_ms)
             z640_parts.append(z_p_512)
             if o_p is not None:
                 o640_parts.append(o_p.float())
         z_640_at_512 = torch.cat(z640_parts, dim=0)
         o_640 = torch.cat(o640_parts, dim=0) if o640_parts else None
         z_512_ref = (z_tta if z_tta is not None else mask_logits).float()
         o_512_ref = (o_tta if o_tta is not None else occ_logits)
         w640 = min(1.0, max(0.0, float(eval_ms640_weight)))  # default 0.65 -> 0.35*z_512 + 0.65*z_640!
         c_ms = max(1e-3, float(eval_tta_clamp))
         z_ms640_base = (1.0 - w640) * z_512_ref.clamp(-c_ms, c_ms) + w640 * z_640_at_512.clamp(-c_ms, c_ms)
         if o_512_ref is not None and o_640 is not None:
             o_ms640_base = (1.0 - w640) * o_512_ref.float().clamp(-c_ms, c_ms) + w640 * o_640.clamp(-c_ms, c_ms)
         else:
             o_ms640_base = o_512_ref.float() if o_512_ref is not None else o_640
     ```
   - Feed `(z_ms640_base, o_ms640_base)` into `acc_ms640_base` + `Composed S2L+RZ+Knee-HMM` (`acc_ms640_comp`, `acc_ms640_comp_hmm`, reusing `tta_rz_c1_cache` & `rz_c1_cache` so ROI-Zoom does **0** extra Chunk-1 forwards!), and emit new summary keys:
     - `ms640_tta_jf`, `ms640_tta_composed_s2l_rz`, `ms640_tta_composed_s2l_rz_hmm_best` (plus per-dataset breakdown).
   - **In `_run_full_eval` (`train_vos.py:5656–5698`):** Add `or eval_multiscale_640` to `need_best_repass`, pass `eval_multiscale_640=False` on Raw and all EMA/SWA shadow scans, and pass `eval_multiscale_640=bool(eval_multiscale_640)` **strictly inside the BestEMA pass**!
3. **Optional `--eval-slim-best` (`L2785, L2889, L2985`):** When `eval_slim_best=True` and `eval_composed_s2l_rz=True`, skip the unused standalone `acc_sam2long` (`L2785`) and `acc_tta_sam2long` (`L2985`) passes (retaining `Base`, `Base-TTA`, `Composed`, `TTA-Composed`, and `MS640-Composed`), saving an extra **`-10..15 s`** on rapid `120 s` Gen 9A screens!

### 5.3 `< 60 s` Offline `Eval-v3` Checkpoint Validation Command (Zero Training Needed!)

Once Lane 1 (and Lane 3's `hyena_nd.py` `coord_step` fix for `--eval-multiscale-640`) lands, validate `Eval-v3` accuracy + wall speedup in `< 60 s` directly on a saved `gen8b_full` checkpoint using `--eval-only-checkpoint` (or `scripts/eval_vos_checkpoint.py`):

```bash
torchrun --standalone --nproc_per_node=8 -m second_opt.vos.train_vos \
  --eval-only-checkpoint results_vos/<g8b_winner>/checkpoint_best.pt \
  --val-manifest data/manifests/val_manifest_v7.json \
  --extra-val-manifest data/manifests/custom_val_manifest_v1.json \
  --eval-composed-s2l-rz --eval-tta-hflip --eval-tta-hflip-best-only \
  --eval-tta-fusion conf_clamped --eval-tta-clamp 5.0 --eval-tta-conf-beta 2.0 \
  --eval-tta-batch-2x --eval-tta-max-batch 8 --eval-roi-guard4-iou-thresh 0.20 \
  --eval-multiscale-640 --eval-ms640-weight 0.65
```

---

## §6. Mandatory Lane-1 Unit & 8-GPU Verification Gate Checklist

Before promoting Lane 1 into Gen 9A `120 s` / `600 s` sweeps, `@vos-arch-researcher` / `@vos-verifier` MUST pass ALL **7 gates**:

| Gate | Command / Test (`tests/test_gen9_lane1.py` + 8-GPU Smoke) | Exact Pass Criterion |
|---|---|---|
| **G1 — CPU Hygiene & Compat** | `pytest tests/test_gen9_lane1.py -k cpu` | All new CLI flags parse with 100% backward-compatible defaults; zero imports break when Lanes 2/3/4 are absent; `0` `RMSNorm2D` / `TrunkCUDAGraph`. |
| **G2 — Monotonic Multi-Stride** | `test_monotonic_stride_zero_teleports` (`T=8` GPU + `T=16→8` host) | Assert `idx[:, t] >= idx[:, t-1]` for `100%` of `1,000` random draws; duplicate tail slots have `valid == False`; `0` Dynamo recompiles across `100` calls. |
| **G3 — `aug_cooldown_end` + `L_dist` Ramp** | `test_aug_cd_end_090_and_ldist_ramp` | Verify `cd_u == 1.0` for all `progress ∈ [0.90, 1.00]`; `cur_dist_w == 0.0` in Stage 1 (`256²`), ramps `0.0 → 0.15` over `200` steps in Stage 2, decays to `0.05` in cooldown; `0` Dynamo recompiles! |
| **G4 — `SelfCalib` `640²` + `1.24×` CD** | `test_self_calib_4stage_640_budget` | Simulate `256:8:0.10,384:8:0.25,512:8:0.50,640:8:0.15` w/ `NVFP4 (1.24× CD)`: assert `C1`, `C2 (@512²)`, AND `C3 (@640²)` ALL fire and predicted active wall lands within **`600.0 ± 2.0 s`**! |
| **G5 — `Eval-v3` Causality & Math** | `test_eval_v3_causal_and_fusion_parity` | (a) Perturbing frames `t > k` produces **`0.0000`** change in `z_ms640` / `z_tta` / `ROI-Guard 4` at frame `k` (100% strictly causal!); (b) `2×B` batched H-Flip matches sequential H-Flip to `max_abs < 1e-3` (BF16); (c) `orig_c1_cache` hit reduces model call count on Chunk-1 by **exact `50%`**; (d) `ROI-Guard 4` halves `eff_alpha` when `crop_agree_iou < 0.20`; (e) all legacy metric keys (`val_loss`, `J_and_F`, `composed_s2l_rz`) stay bit-exact! |
| **G6 — `F1c` + `A2/A4/A5` 8-GPU 60-Step Smoke** | `8× B300` `60`-step `512²` smoke | (a) Log shows `[f1c] split-core pinned: main->cpu* autograd(>=1)->cpu* prefetch->cpu*` with `3` distinct CPUs; (b) `bwd_p50` drops **`>= 4 ms`** vs live `g8b_1`, `opt_p50` + `zclip` drops **`>= 1.5 ms`**, `data_p99 < 5 ms`; (c) `0` DDP `reducer.cpp:337` warnings, `0` non-finite steps, `0` mid-run Dynamo recompiles! |
| **G7 — Offline `Eval-v3` Wall & J&F Gate** | §5.3 checkpoint command on `g8b` ckpt | Dual-Val wall drops **`>= -25 s`** (`<= 48 s` @ `512²`, `<= 52 s` w/ MS-640), `0` OOMs (`peak VRAM < 60 GiB`), and `Eval-v3` Composed+TTA `>=` Gen 8B baseline! |
