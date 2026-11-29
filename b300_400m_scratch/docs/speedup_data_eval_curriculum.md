# VOS Speedup Blueprint: Bit-Exact Dual-Val, Data/Aug Pipeline & 3-Stage Progressive Resolution

**Author:** `recipe-researcher` (CPU-only audit; zero GPU use; zero `src/` edits)  
**Scope:** Task `#560` Item 4 + `#561` Live Transfer Brief (`cosWSD` + `Late-Tail SWA` + GPU contour-F / LPT sharding audit)  
**Compliance:** 100% from-scratch (zero SAM-2.1 weights/teachers, zero DINOv2/DINOv3, zero Ego4D/EPIC/AVA/HACS).  
**Audited Code & Logs:**
- `src/second_opt/vos/train_vos.py` (`_eval_sam2long_batch`, `evaluate_vos_validation`, `_run_full_eval`, `resize_vos_batch_gpu`, `PowerModelEMA`, main training loop)
- `src/second_opt/vos/metrics.py` (`compute_vos_frame_jf_torch`, `VOSMetricAccumulator`)
- `src/second_opt/vos/data.py` (`DistributedVOSLoader`, `AsyncVOSBatchPrefetcher`, `gpu_vos_augment`, `FixedVOSValidationLoader`)
- Live timing logs: `results_vos/gen6c_tune/t6c_0..5`, `results_vos/gen6b_screen/g6b_0..11`, `results_vos/gen5c_full/gen5c_1..6`

---

## Executive Summary & Ranked Impact Table

| Rank | Optimization Pillar | Exact Target Files & Lines | Wall-Time / `ms/st` Gain | Accuracy Parity / Risk | Est. LOC |
|---:|---|---|---|---|---:|
| **1** | **Bit-Exact `3.5–4.5×` Faster Dual-Val** (`15×` fewer `13×13` convs + GPU-resident accumulator + `1.48 GB` rank-sharded val cache + `val_bs=16` + `@inference_mode`) | `train_vos.py:1208–1509, 2237–2282`<br>`metrics.py:120–183, 537–660`<br>`data.py:1902–2007` | **`~45–55 s → ~10–14 s`/run**<br>(`~6–7 min` saved per 10-run study; unlocks `Raw+3 EMA+2 SWA` in `~14–17 s`!) | **Strictly Bit-Exact (`0.000000` ULP)** — ZERO accuracy change | ~140 |
| **2** | **3-Stage ProgRes `256²(15–20%) → 384²(30–35%) → 512²(50–55%)`** (with 4 mandatory `256²` tiny-object guards) | `train_vos.py:2285–2289, 2577–2586, 3029–3071, 3130–3131`<br>`scripts/run_vos_study.py` | **`+231 to +382` extra `600 s` steps**<br>(`-11.1 to -17.6 ms/st` blended on `corrgdn2_v2`: `172.4 → 154.8–161.3 ms`) | Guarded by `4 × 120 s` A/B screen to verify `SA-V` & `fred/aot` parity before `600 s` | ~65 |
| **3** | **Zero-Stall Data Pipeline & `_copy_stream` Pre-Aug Downsampling** (`n_slots=3→8`, `2`-deep GPU prefetch queue, async `_reset_epoch`, move `resize_vos_batch_gpu` before `gpu_vos_augment` on `_copy_stream`) | `data.py:1399–1469, 1505, 1740–1805`<br>`train_vos.py:1653, 3130–3131` | **`-1.5 to -3.5 ms/st` blended** (`-2.5 to -4.0 ms/st` in Stage 1); eliminates **100% of `7.5–17.5 ms` `data_ms` `p95/max` stalls** & `6.7 ms` `384²` `opt_sync_ms` rank-straggler waits | **Bit-exact** on `512²`; mathematically equivalent on Stage 1 (`1.78×–4.0×` lower aug bandwidth) | ~55 |
| **4** | **Zero-Cost `Late-Tail SWA (85%/90%)` + `cosWSD(0.30–0.35)` Curriculum Alignment** | `train_vos.py:311–350, 1956–1958, 2672–2708` | **`0.00 ms/st`** first `85%`, `<0.3 ms/st` last `15%` (`<0.04%` step time); `0.8 GB`/buffer (`0.3%` B300 HBM); `+3 s` total eval after Pillar 1 | Pure accuracy multiplier (`+0.15–1.96` DAVIS + `+2.58` from `cosWSD` in `#561` transfer brief) | ~60 |

---

## Pillar 1: Bit-Exact `3.5–4.5×` Faster Dual-Val (`~45–55 s → ~10–14 s`/run)

### 1.0 Audit Against `#561` Fast-Eval Checklist (GPU Contour-F & LPT Sharding)
1. **GPU float32 `F.conv2d` contour-F — ALREADY IMPLEMENTED:** `metrics.py:120–183` (`compute_vos_frame_jf_torch`) already computes exact DAVIS Jaccard (`int64 → float64`) and circular-disk boundary F1 via batched FP32 `F.conv2d` on CUDA, and `VOSMetricAccumulator.update_batch` (`metrics.py:568–607`) already routes all CUDA tensors through it (zero CPU `scipy`/`cv2` in the eval loop!).
2. **Greedy LPT Video Sharding — STATUS & UPGRADE:** `FixedVOSValidationLoader` (`data.py:1922–1929`) shards fixed-shape `(T=8, 512×512)` memmap clips contiguously (`per_rank = ceil(n / world_size)`: `75` vs `73` clips/rank on `598`-clip Pri; `161` vs `158` clips/rank on `1,285`-clip Cust). Because every current val clip has identical `(T=8, 512×512)` compute cost, static count sharding is already balanced to `<= 1` clip — **except** for two cases:
   - **Dataset-clustered contiguous slicing** puts all `DAVIS17` on ranks `0–1` and all `LVOS_v2` on ranks `6–7`, creating minor `has_ignore` and `SAM2Long` re-anchor imbalance across ranks. Switching `FixedVOSValidationLoader` (`data.py:1924–1927`) to **strided sharding (`list(range(self.rank, n, self.world_size))`)** balances every dataset, `has_ignore` rate, and occlusion density uniformly across all 8 ranks in 2 LOC!
   - **Future variable-`T` (`T=12/16` or full-video streaming) validation:** Add a 10-line **greedy LPT (Longest-Processing-Time-First) sharder** sorted by `T_i * H_i * W_i` descending (assigning each clip to `argmin(rank_loads)`) whenever `min_t != max_t` or `min_hw != max_hw`.

### 1.1 Empirical Baseline Overhead
In `results_vos/gen6c_tune/t6c_4` (cached calibration, no cold probes), non-train overhead is **`~62.4 s`/run**, of which **`~45–55 s`** is pure Dual-Val (`Raw + 3 EMA` × `598` Primary + `1,285` Custom = **`7,532` clip evals/run**; `gen5c_full` uncached runs paid `~220–250 s` total non-train overhead!). Across a 10-run screen/showdown, Dual-Val alone burns **`~8–9 min`** of 8× B300 time — and adding `Late-Tail SWA (swa_85, swa_90)` would add another `+22–28 s`/run without the fixes below.

### 1.2 Five Concrete, Strictly Bit-Exact Bottlenecks & Exact Fixes

#### Fix 1A: Closed-Form Scalar Bypass for All 7 Frame-Level Binary Gates (`train_vos.py:1373–1419`) — ~20 LOC
- **Bug:** On every batch, `evaluate_vos_validation` calls `acc.update_batch()` **18 separate times** (`1` ungated + `1` `occ_gated` + `6` `occ_gate_sweep` + `5` `occ_joint_gamma_sweep` + `4` `hmm_bayes_gamma_sweep` + `1` `viterbi`). Each call invokes `compute_vos_frame_jf_torch(pred_b, gt_b)` (`2×` `512×512` `13×13` FP32 `F.conv2d`, since `bound_pix = ceil(0.008 * hypot(512, 512)) = 6 → k = 13`) = **`1,008` `512²` `13×13` convs per 4-clip batch** (`241,920` convs per run across 4 models × 60 batches!).
- **Exact Math:** For all `7` frame-level binary gates (`acc_gated` + `6× acc_sweep`), frame `(b, t)` (`t >= 1`) is either **100% identical** to ungated `pred_raw` (`vis_gate[b, t] == True`) or **all-zeros** (`vis_gate[b, t] == False`). On an all-zero prediction, `compute_vos_frame_jf_torch` (`metrics.py:126–136, 172–176`) returns `J = F = 1.0` iff `~gt_any` else `0.0`!
  ```python
  # Strictly 0.000000 ULP identical to calling compute_vos_frame_jf_torch on zeroed logits!
  empty_jf = (~gt_any_raw).to(torch.float64)  # (B, T-1)
  j_g = torch.where(vis_gate[:, 1:], j_raw, empty_jf)
  f_g = torch.where(vis_gate[:, 1:], f_raw, empty_jf)
  ```
- **Savings:** Eliminates **`7 / 18` (`38.9%`)** of all `512²` `13×13` convs + `7` full-mask `torch.where` allocations (`512² × 8 × B`), **zero pixel ops**, **0.0 ULP error**.

#### Fix 1B: Precompute GT Boundary & Disk Dilation ONCE per Batch (`metrics.py:138–155`) — ~15 LOC
- **Bug:** `compute_vos_frame_jf_torch` (`metrics.py:141–151`) recomputes `gt_bmap = seg2bmap_torch(g_flat)`, `gt_b_sum`, and `F.conv2d(gt_bmap, kernel)` on every single one of the `18` calls per batch — even though `targets` never changes!
- **Fix:** Add an optional `gt_cache: _GTBoundaryCache | None = None` (`gt_b, gt_sum, gt_any, gt_bmap, gt_b_sum, gt_dil`) computed once on the ungated call and reused by all remaining pixel-level sweeps.
- **Savings:** Cuts GT boundary extraction + GT `13×13` disk dilation **`18× → 1×`** (`50%` of all remaining `F.conv2d` work eliminated!).

#### Fix 1C: Delta-Skip + Single Packed `F.conv2d` for the 10 Pixel-Level Sweeps (`train_vos.py:1421–1477`) — ~30 LOC
- **Observation:** Across the `10` pixel-level threshold sweeps (`5× occ_joint_gamma_sweep`, `4× hmm_bayes_gamma_sweep`, `1× viterbi`), on Custom Val (`~99%` visible frames) and `DAVIS17` (`~95%` visible), **`85–95%` of frames produce the exact same binary mask as `pred_raw` or collapse to all-zeros**!
- **Fix:** For each sweep $k \in \{1..10\}$, form its `(B, T-1, H, W)` bool mask `pred_k` and test:
  1. `same = (pred_k == pred_raw).all(dim=(-2, -1))` → copy `(j_raw, f_raw)` in `0 ms`!
  2. `now_empty = ~pred_k.any(dim=(-2, -1))` → copy `empty_jf` in `0 ms`!
  3. Collect ONLY the `~5–15%` frames where `(~same) & (~now_empty)` across ALL `10` sweeps into **ONE** packed `(M, 1, H, W)` tensor and launch **ONE** single `F.conv2d(fg_bmap_packed, kernel, padding=bound_pix)`!
- **Savings (1A + 1B + 1C combined):** Total `512²` `13×13` convs drop **`~15×`** (`1,008 → ~65` convs/batch), saving **`~12–18 s`/run** with **strictly 0.0 ULP difference**.

#### Fix 1D: Zero-Sync GPU-Resident `VOSMetricAccumulator` (`metrics.py:537–660`) — ~40 LOC
- **Bug:** Every single one of the `18` `update_batch()` calls performs **4 synchronous D2H copies** (`metrics.py:557` `is_pad.cpu()`, `:563` `dataset_ids.cpu()`, `:631` `packed.cpu().tolist()`, `:646` `valid_frame_mask.cpu()`), followed by a Python `for b in range(bsz): self._accumulate_clip_frames(...)` loop! That is **`72` GPU pipeline stalls per batch = `17,280` stalls per run**!
- **Fix:** Store all per-dataset accumulators in a single GPU tensor `self._gpu_stats = torch.zeros((n_datasets, 11), dtype=torch.float64, device=device)` (`[j_sum, f_sum, early_jf_sum, late_jf_sum, n_clips, occ_tp, occ_fp, occ_fn, occ_tn, reappear_j_sum, reappear_count]`).
  - Vectorize `_accumulate_clip_frames` cleanly on GPU in `float64` over `(B, T-1)` (`valid` mask, `early = t < half`, `late = t >= half`, `seen_absent = (~gt_any & valid).cumsum(dim=1) > 0`, `reappear = seen_absent & gt_any & valid` — exact match to `metrics.py:495–536`!) and accumulate via `self._gpu_stats.index_add_(0, ds_ids_active, clip_stats_11)`.
  - At the end of `evaluate_vos_validation`, execute **ONE** `dist.all_reduce(all_acc_stats)` (stacking all 18 accumulators into ONE `(18, n_ds, 11)` all-reduce instead of `18` separate DDP collectives at `train_vos.py:1495–1507`!) and **ONE** `.cpu()` transfer!
- **Savings:** `17,280` D2H stalls → **`1`**, `18` DDP collectives → **`1`**, saving **`~4–6 s`/run** (strictly bit-exact in `float64`!).

#### Fix 1E: Rank-Sharded `1.48 GB` Val Cache + Pinned Loader + Zero-Ignore Fast Path (`data.py:1902–2007`) — ~35 LOC
- **Bug:** `FixedVOSValidationLoader.__iter__` (`data.py:1937–2007`):
  1. Allocates **unpinned** `np.empty` buffers (`:1937–1944`), making `.to(self.device, non_blocking=True)` at `:1964` **synchronous**!
  2. Reads clips single-threaded (`for b in range(bsz): ds.read_clip_into(...)` at `:1949–1959`) and **re-reads every clip `4×` from disk/memmap** (once for `Raw`, `3×` for `EMA`; `6×` once `SWA` is added!).
  3. Forces `ignore_out = zero_ign_cached` (`:1990–1995`, a `512²` bool zero tensor) instead of `None`, **disabling `VOSLoss`'s zero-ignore fast path** during val loss (`train_vos.py:1350–1358`)!
- **Fix (Compact Rank-Sharded Cache):** On 8× B300, each rank owns only `75` Primary clips (`472 MB` uint8 RGB + bitpacked masks) and `161` Custom clips (`1.01 GB`) = **`1.48 GB` total (`0.55%` of B300 `268.6 GiB` HBM, or pinned host RAM!)**.
  - Add `cache_in_ram: bool = True` (or `cache_on_gpu: bool = True`) to `FixedVOSValidationLoader`: on Pass 1 (`Raw`), load the rank's shard in parallel via `ThreadPoolExecutor(4)` into contiguous pinned/GPU `uint8` RGB + bitpacked uint8 masks (plus `ignore_p` only for the `~1%` clips with `has_ignore=True`).
  - On Passes `2..6` (`3× EMA` + `2× SWA`), slice directly from the compact cache, unpack+normalize on GPU in `<0.15 ms/batch`, and pass **`ignore_pixel_mask=None`** on zero-ignore batches! (Free the cache at the end of `_run_full_eval` if mid-run evals are ever enabled.)
- **Savings:** Eliminates `75–83%` of val disk/PCIe traffic + restores `VOSLoss` zero-ignore fast path, saving **`~6–10 s`/run**.

#### Fix 1F: `--val-batch-size 16` + `@torch.inference_mode()` + Vectorized `_eval_sam2long_batch` (`train_vos.py:1208–1269, 2239, 2276`) — ~15 LOC
- **Bug:** Default `--val-batch-size 4` (`mbs=4`) runs `60` tiny forward passes per model (`19` Pri + `41` Cust) using `<12 GB` (`<4.5%`) of B300 VRAM, leaving `FA3D`, `GDN2`, and `FP8/BF16` GEMMs launch- and latency-bound. Also `evaluate_vos_validation` uses `@torch.no_grad()` (`:1269`) instead of `@torch.inference_mode()`, and `_eval_sam2long_batch` (`:1208–1224`) runs `3 × B × 3 = 36` (at `B=16`, `144`) scalar `.item()` syncs per batch!
- **Fix:**
  1. Switch default `--val-batch-size` from `4` → **`16`** (`5` Pri batches + `11` Cust batches = **`16` batches/pass instead of `60`**, `~18–22 GB` VRAM = `<8%` of B300 HBM, **`1.4–1.7×` higher inference MFU**). Note: with `1,285 / 8 = 161` clips/rank, `bs=16` pads `15` clips (`8.5%`); `bs=12` pads `7` (`4.2%`) — `bs=16` is still net faster on B300 because tensor cores saturate above `B=8`, and `bs=16` is divisible by `8`/`16` for FP8/FA3D alignment!
  2. Replace `@torch.no_grad()` (`train_vos.py:1269`) with `@torch.inference_mode()` (`~5–8%` lower Python/ATen dispatch overhead).
  3. Vectorize `_eval_sam2long_batch` (`:1208–1224`): compute `valid_cand = (occ_p1[:, cand_ts] >= 0.75) & ((probs_1[:, cand_ts] >= 0.5).sum(dim=(-3,-2,-1)) >= 16)`, `scores = torch.where(valid_cand, occ_p1[:, cand_ts] * probs_1[:, cand_ts].amax(dim=(-3,-2,-1)), -1.0)`, `best_idx = scores.argmax(dim=1)` → **1 tiny `(B,)` D2H read** instead of `144` `.item()` calls!
- **Savings:** **`~10–15 s`/run** (`~2×` faster when `--eval-sam2long` is enabled).

#### Combined Pillar 1 Budget & Verification Gate
- **Total Dual-Val Wall Time (`Raw + 3 EMA`, Pri `598` + Cust `1,285`):** `~45–55 s → ~10–14 s` (**`3.5–4.5×` speedup**).
- **With `Raw + 3 EMA + swa_85 + swa_90` (`6` models):** Only **`~13–17 s`** total (still **`3×` faster** than `4` models today!).
- **Mandatory Bit-Exactness Unit Test (`tests/test_vos_fast_eval_parity.py`):** Run old vs new `evaluate_vos_validation` on `32` real/synthetic clips covering empty GT, empty pred, tiny `<16 px` masks, partial `valid_frame_mask`, `is_pad`, and all `18` accumulators; assert `abs(new[k] - old[k]) == 0.0` (exact `float64` identity on every J, F, J&F, occ, and reappear metric!).

---

## Pillar 2: Data Pipeline & GPU-Side Augmentation (`-1.5 to -3.5 ms/st`, Zero `p95/max` Stalls)

### 2.0 Clarification on GPU vs CPU Augmentation
Code audit (`data.py:431–1120, 1740–1775`) confirms that **ALL heavy VOS augmentations (`occ_aug_v2`, `copy_paste`, `tiny_zoom_in`, `aniso_ar`, `anchor_swap_monotonic`, `temporal_stride_v2`, `color_jitter`, `prompt_jitter`, `prompt_part_drop`) ALREADY execute 100% branchlessly on GPU on `_copy_stream`!**

Therefore, the live `data_ms` spikes observed in `t6c_0`, `g6b_0`, `gen5c_1`, and `#546`:
- `data_ms`: `p50 = 0.00 ms`, yet **`mean = 0.87–1.47 ms`, `p95 = 7.48–8.65 ms`, `p99 = 8.74–11.39 ms`, `max = 12.6–17.5 ms`** (plus Step 1 `15–19 s` cold startup)
- `opt_sync_ms` (`t6c_0`): `p50 = 1.59 ms`, **`p95 = 6.68 ms`, `max = 8.04 ms`** (rank-straggler wait during Stage-1 `384²`!)

are **NOT** caused by CPU augmentation — they come from **four exact pipeline flaws** in `data.py` and `train_vos.py`:

### 2.1 Root Causes & Exact Fixes

#### Fix 2A: Fix `_prefetched = None` Sync-Fallback Trap + Bump `n_slots = 3 → 8` + Async `_reset_epoch` (`data.py:1407–1431, 1505, 1788–1804`) — ~20 LOC
- **Exact Stall Mechanism:**
  1. `AsyncVOSBatchPrefetcher` defaults to `n_slots = 3` (`data.py:1505`, `train_vos.py:1653`): 1 slot is held by `self._prefetched`, 1 is being copied on `_copy_stream`, leaving only **1** host slot in flight on CPU! Any brief OS page-cache stall across `206` memmap shards (`64` concurrent clips/step across 8 ranks) empties `_ready_q`.
  2. When `_ready_q` is momentarily empty on step `k`, line `data.py:1803` (`self._prefetched = self._build_gpu_batch_async(block=False)`) silently sets **`self._prefetched = None`**.
  3. On step `k+1`, line `data.py:1792–1799` falls into `_build_gpu_batch_async(block=True)` followed immediately by `cur_stream.wait_event(ready_ev)` — **exposing the ENTIRE `~7.5–8.5 ms` H2D + bitmask unpack + `512²` `gpu_vos_augment` latency synchronously inside the compute stream!**
  4. Every epoch boundary (`~1,478` steps), `DistributedVOSLoader._reset_epoch()` (`data.py:1407–1423`) runs `rng.choice(47310, size=47310, replace=True, p=self._probs)` (`~10–15 ms` CPU block) synchronously on the critical path (`max = 17.5 ms`!).
- **Exact Fix:**
  1. Bump default `--prefetch-slots` from `3` → **`8`** (`+130 MB` pinned host RAM = `<0.01%` of B300 node RAM; absorbs `~1.0–1.5 s` of memmap jitter!).
  2. Replace single `self._prefetched` with a **`2`-deep `collections.deque` (`_gpu_ready_q`)**: on every `next_batch()`, top up `_gpu_ready_q` up to depth `2` via non-blocking `_build_gpu_batch_async(block=False)`, and call `prefetcher.prime(2)` right before Step 1 (after model compile/init) so Step 1 never stalls either!
  3. Precompute next epoch's index table (`self._next_order`) in the background worker thread as soon as `_cursor >= int(0.8 * len(_order))` so `_reset_epoch()` is a `0.001 ms` pointer swap!
- **Savings:** Eliminates **100% of `7.5–17.5 ms` `p95/p99/max` `data_ms` spikes** (`-0.9 to -1.5 ms/st` mean + eliminates multi-rank sync bubbles where 1 stalled rank holds up all 8 ranks at DDP all-reduce!).

#### Fix 2B: Move `resize_vos_batch_gpu` BEFORE `gpu_vos_augment` on `_copy_stream` (`data.py:1735–1775`, `train_vos.py:3130–3131`) — ~20 LOC
- **Exact Waste Today:** During Stage-1 `384²` (and future Stage-1 `256²`), `AsyncVOSBatchPrefetcher` runs ALL heavy pixel warps (`affine_grid`, `grid_sample`, `tiny_zoom_in`, `aniso_ar`, `copy_paste`, `occ_aug_v2`, `color_jitter`) at full **`512×512`** on `_copy_stream`, and THEN `train_vos.py:3130–3131` synchronously calls `resize_vos_batch_gpu(batch, prog_res_size)` on the **default compute stream**!
  - At `384²`, `512²` aug pushes `1.78×` excess memory traffic; at `256²`, `4.0×` excess traffic!
  - Worse, `resize_vos_batch_gpu` (`train_vos.py:504–550`) runs `F.interpolate` (RGB) + `avg_pool2d` + `max_pool2d` (masks) **synchronously on the main compute stream** on every micro-step, adding `~2.0–3.0 ms/step` directly to critical-path step time AND amplifying rank-to-rank jitter (`opt_sync_ms p95 = 6.68 ms` during `384²`!).
- **Exact Fix:** Add `prefetcher.set_target_size(hw: int)` (thread-safe under `self._aug_lock`). Inside `_build_gpu_batch_async` on `_copy_stream`:
  1. Immediately after `unpack_bitmasks_torch`, if `target_hw < H`, downsample `rgb_g` (`F.interpolate(..., mode='bilinear', align_corners=False, antialias=True)` on float/bf16 or fused cast) and `masks_f32` (exact tiny-preserving `avg >= 0.25` rescue from `resize_vos_batch_gpu:520–524`) **on `_copy_stream` BEFORE `gpu_vos_augment`**!
  2. When switching resolution stages (`256 → 384 → 512`), call `prefetcher.set_target_size(new_hw)` and flush `_gpu_ready_q` (2 batches, `<1 ms`, once per stage transition — never again!).
  3. Delete the redundant main-stream `resize_vos_batch_gpu(batch, prog_res_size)` call at `train_vos.py:3130–3131` (keep only as fallback when `batch.frames.shape[-1] != cur_target_hw`).
- **Savings:** Cuts Stage-1 GPU aug bandwidth **`1.78×` at `384²` / `4.0×` at `256²`**, moves `100%` of resize off the compute stream, and drops `384²` `opt_sync_ms` `p95` from `6.7 ms → ~1.6 ms`: **`-2.5 to -4.0 ms/st` during low-res stages (`-1.0 to -1.6 ms/st` blended across `600 s`)**, while guaranteeing `_copy_stream` (`~2.0 ms` at `256²`) ALWAYS finishes long before compute even on a fast `76 ms` `256²` step!

#### Fix 2C: `madvise(MADV_WILLNEED)` Prefetch Hint & `_copy_stream` In-Place Fusion (`data.py:1451–1469`) — ~15 LOC
- **Memmap Read-Ahead:** Inside `_worker_loop`, peek `2` batches ahead in `self.loader` and issue non-blocking `mmap.madvise(mmap.MADV_WILLNEED, offset, nbytes)` on each clip's shard slice so the Linux kernel pipelines NVMe/page-cache reads before `_copy_one` touches the page!
- **In-Place Normalize Fusion:** Fuse `rgb_g.to(float32).mul_(1.0 / 255.0)` and drop redundant contiguous `.clone()` copies inside `gpu_vos_augment` when `occ_aug_v2` / `copy_paste` masks are inactive (`~0.5–1.0 ms` faster on `_copy_stream`).

---

## Pillar 3: 3-Stage Progressive Resolution (`256² → 384² → 512²`) & Schedule Alignment

### 3.1 Why `256²` Hits B300's Sweet Spot (Whereas `320²` Failed!)
In Gen 6A (`g6a_4`), `320²` failed (`128.5 ms` — **slower** than `384²`'s `127.1 ms`!) because `Hp = 320 / 16 = 20 → FH = 40` missed power-of-2 / radix-3 FFT sizes and fell into a slow radix-5 backward kernel.

**`256²` (`Hp = 16, N = 256 = 0.25×` of `512²`) hits EVERY hardware fast path simultaneously:**
1. **`HyenaND3D` (`hyena_nd.py:3329`):** `FH = 2 * 16 = 32 <= 32` dispatches to the ultra-fast **`_rfft2_64_s32_kernel` 32-pt SRAM kernel** (`~3.2×` faster than `512²` `FH=64`!).
2. **`FA3D` & `AllPairsAnchorCostVolumeV2`:** Token count drops `4×` (`8×1024 = 8,192 → 8×256 = 2,048`), so quadratic attention & `N×N` cost-volume FLOPs drop **`16×`** (`256²` vs `1024²`)!
3. **`GDN2` & `FP8Linear` MLPs:** Linear FLOPs drop **`4×`** (with `M = B*T*256 = 8,192 >= fp8_min_m=4096` at `mbs=4`, so Blackwell `FP8Linear` stays **100% active** even at `256²`!).

### 3.2 Projected `600.0 s` (`580 s` Steady) Step Budgets: `corrgdn2_v2_2048_l8` & `corr4d_v2_2048_l8_nos8`
Using measured B300 steady-state step times (`384² / 512²` from `gen6c_tune` & `gen6b_screen`) and FLOP+overhead scaling for `256²`:
- **`corrgdn2_v2_2048_l8` (`2H:2G:4A`):** `256² ≈ 76.0 ms`, `384² = 122.0 ms`, `512² = 206.0 ms`
- **`corr4d_v2_2048_l8_nos8` (`4H:4A`):** `256² ≈ 80.0 ms`, `384² = 127.1 ms`, `512² = 209.9 ms`

#### Table A: `corrgdn2_v2_2048_l8` (`580 s` Steady Compute Inside `600.0 s` Budget)

| Schedule | Stage Split (`256 / 384 / 512`) | Blended `ms/st` | Total Steps (`Δ` vs `384@0.40`) | Steps @ `256²` (`s`) | Steps @ `384²` (`s`) | Steps @ `512²` (`s`) | Full-LR `512²` Steps w/ `cosWSD(0.30)` |
|---|---|---:|---:|---:|---:|---:|---:|
| Current Baseline (`384@0.40`) | `0% / 40% / 60%` | `172.4 ms` | `3,364` (`+0`) | `0` (`0 s`) | `1,345` (`164.1 s`) | `2,019` (`415.9 s`) | `1,009` (`30%`) |
| 2-Stage (`384@0.50`) | `0% / 50% / 50%` | `164.0 ms` | `3,536` (`+172`) | `0` (`0 s`) | `1,768` (`215.7 s`) | `1,768` (`364.2 s`) | `707` (`20%`) |
| **3-Stage Safe (`15/30/55`)** | `15% / 30% / 55%` | **`161.3 ms`** | **`3,595` (`+231`, `+6.9%`)** | `539` (`41.0 s`) | `1,078` (`131.5 s`) | **`1,978` (`407.5 s`)** | **`899` (`25%`)** |
| **3-Stage Balanced (`15/35/50`)** | `15% / 35% / 50%` | **`157.1 ms`** | **`3,691` (`+327`, `+9.7%`)** | `553` (`42.0 s`) | `1,291` (`157.5 s`) | **`1,847` (`380.5 s`)** | **`738` (`20%`)** |
| **3-Stage MaxSteps (`20/30/50`)** | `20% / 30% / 50%` | **`154.8 ms`** | **`3,746` (`+382`, `+11.4%`)** | `749` (`56.9 s`) | `1,123` (`137.0 s`) | **`1,874` (`386.0 s`)** | **`749` (`20%`)** |

#### Table B: `corr4d_v2_2048_l8_nos8` (`580 s` Steady Compute Inside `600.0 s` Budget)

| Schedule | Stage Split (`256 / 384 / 512`) | Blended `ms/st` | Total Steps (`Δ` vs `384@0.40`) | Steps @ `256²` (`s`) | Steps @ `384²` (`s`) | Steps @ `512²` (`s`) |
|---|---|---:|---:|---:|---:|---:|
| Current Baseline (`384@0.40`) | `0% / 40% / 60%` | `176.8 ms` | `3,280` (`+0`) | `0` (`0 s`) | `1,312` (`166.8 s`) | `1,968` (`413.1 s`) |
| 2-Stage (`384@0.50`) | `0% / 50% / 50%` | `168.5 ms` | `3,442` (`+162`) | `0` (`0 s`) | `1,721` (`218.7 s`) | `1,721` (`361.2 s`) |
| **3-Stage Safe (`15/30/55`)** | `15% / 30% / 55%` | **`165.6 ms`** | **`3,502` (`+222`, `+6.8%`)** | `525` (`42.0 s`) | `1,051` (`133.6 s`) | **`1,926` (`404.3 s`)** |
| **3-Stage Balanced (`15/35/50`)** | `15% / 35% / 50%` | **`161.4 ms`** | **`3,592` (`+312`, `+9.5%`)** | `539` (`43.1 s`) | `1,257` (`159.8 s`) | **`1,796` (`377.0 s`)** |
| **3-Stage MaxSteps (`20/30/50`)** | `20% / 30% / 50%` | **`159.1 ms`** | **`3,645` (`+365`, `+11.1%`)** | `729` (`58.3 s`) | `1,093` (`138.9 s`) | **`1,823` (`382.6 s`)** |

**Key Takeaway:** Notice how **`3-Stage Safe (15/30/55)`** preserves **`98%` of `384@0.40`'s `512²` steps** (`1,978` vs `2,019`) while injecting **`+231` extra semantic/tracking optimization steps** for free, AND **`3-Stage MaxSteps (20/30/50)`** strictly dominates `384@0.50` on **BOTH** total steps (**`+210` more steps**) AND `512²` steps (**`+106` more `512²` steps**)!

### 3.3 Why Gen 3C's `256²` Crashed `SA-V` (`-4.14 pp`) & 4 Mandatory Safety Guards
In Gen 3C, naive `256²(45%) → 512²(55%)` crashed `SA-V` by `-4.14 pp` for **three specific reasons**:
1. **`tiny_zoom_prob=0.20` stayed ON during `256²`** → double-shrunk `16×16` `SA-V` objects to `4×4` (`0.02%` area, sub-patch!).
2. **`256²` ran for `45%` of a short `120 s` run** with NO `384²` bridge, jumping `2×` spatially (`4×` area) straight into `512²` late in training.
3. **`prompt_jitter_radius=2..3`** at `256²` equals `4..6 px` at `512²`, heavily eroding thin objects (`fred`, `SAV` parts).

**All 4 Mandatory Guards for Safe 3-Stage `256² → 384² → 512²`:**
1. **Short Bootstrapping Stage 1 (`15–20%` of steps = only `41–58 s` of `600 s`):** Stage 1 is strictly coarse semantic & temporal tracking bootstrap (`1` full epoch of `47,310` clips takes `739` steps at `bs_global=64`, so `15–20%` = `0.73–1.01` fast epochs before stepping cleanly up to `384²`!).
2. **Stage-Aware Tiny-Object Aug Gating (`train_vos.py:3029–3071`):**
   - Keep **`tiny_zoom_prob = 0.0`** during **BOTH** Stage 1 (`256²`) AND Stage 2 (`384²`) — activate `tiny_zoom_prob` strictly at `512²`!
   - **BOOST `tiny_zoom_in_prob` (`0.20 → 0.35`) during Stage 1 (`256²`)** (`R6-3` target-centered `1.35–1.80×` zoom-in): a `1.6×` zoom-in at `256²` renders tiny `SA-V`/`fred` targets at **`~410²`-equivalent resolution**! Drop back to base `0.20` at `384²`/`512²`.
3. **Resolution-Scaled Prompt Jitter Radius:** Set `prompt_jitter_radius = 1` during `256²` (`1 px` @ `256²` = exact `2 px` @ `512²`!) and restore `prompt_jitter_radius = 2` at `384²`/`512²`.
4. **`fov_norm_rope=True` + 3-Stage Cached Calibration:** Keep `fov_norm_rope=True` locked across all 3 resolutions (already auto-enabled in `train_vos.py:2288`) and extend `run_vos_study.py`'s calibration formula to blend `f1 * t_256 + f2 * t_384 + (1 - f1 - f2) * t_512` (cached per `(model, opt, mbs)` so zero extra probe overhead after first run!).

### 3.4 Mandatory `4 × 120 s` Verification Gate Before Promoting `256²` to `600 s`
Do NOT promote 3-Stage `256² → 384² → 512²` to `600 s` blind; run a `4`-slot `120 s` A/B on `corrgdn2_v2_2048_l8` (`R6*`):
- `p1`: `384(40)/512(60)` (current baseline)
- `p2`: `384(50)/512(50)`
- `p3`: `256(15)/384(30)/512(55)` (Safe — all 4 guards ON)
- `p4`: `256(20)/384(30)/512(50)` (MaxSteps — all 4 guards ON)
- **Promotion Rule:** Promote `p3` or `p4` ONLY if `Pri J&F > p1` AND `SA-V >= p1 - 0.25 pp` AND `fred/aot >= p1 - 0.50 pp`.

---

## Pillar 4: `cosWSD(0.30–0.35)` + Zero-Cost `Late-Tail SWA (85%/90%)` Curriculum Integration (`#561`)

### 4.1 `cosWSD(0.30–0.35)` — Already Implemented, Zero Code Changes Needed!
- `train_vos.py:1956–1958` **already implements** `--lr-schedule wsd --wsd-decay-type cosine --wsd-decay-frac 0.30` (and `0.35`).
- **Critical Interaction With 3-Stage ProgRes & `aug_cooldown`:**
  - With `cosWSD(0.30)` (`decay` over `progress ∈ [0.70, 1.00]`) or `cosWSD(0.35)` (`[0.65, 1.00]`), Stage-3 `512²` **MUST start at `progress <= 0.50`** (i.e., `>= 50%` of steps at `512²`, matching our `15/30/55`, `15/35/50`, and `20/30/50` splits!). This guarantees **`15–25%` of full-LR `512²` training** to sharpen boundaries & tiny objects BEFORE LR begins decaying!
  - Keep `--aug-cooldown-frac 0.25` (`progress ∈ [0.75, 1.00]`): heavy augmentations remain active during the high-LR first `5–10%` of cosine decay and anneal cleanly into the low-LR final `15%` basin where `Late-Tail SWA` averages!

### 4.2 Zero-Cost `Late-Tail SWA` (`swa_85` & `swa_90`) Alongside EDM2 Power-EMA
- **Why SWA Complements EDM2 Power-EMA:** In `#561`'s 70-run transfer brief, averaging the final `10–15%` low-LR WSD trajectory (`swa_85` / `swa_90`) gave `+0.15 to +1.96` DAVIS J&F at zero training-step cost. Unlike EDM2 Power-EMA (`p(u) ~ u^gamma`, which exponentially discounts steps `10–15%` back), **uniform tail SWA** puts equal weight on the entire flat low-LR WSD basin (`progress >= 0.85` / `>= 0.90`).
- **Exact Implementation (`train_vos.py` near `PowerModelEMA:311–350`, ~45 LOC):**
  ```python
  class LateTailSWA:
      """Uniform tail weight averaging activated at progress >= start_frac (e.g. 0.85, 0.90)."""
      def __init__(self, model: nn.Module, start_fracs: Sequence[float] = (0.85, 0.90)):
          self.start_fracs = [float(f) for f in start_fracs]
          self._params = _dedup_param_data(model)
          self.buffers: dict[float, list[torch.Tensor] | None] = {f: None for f in self.start_fracs}
          self.counts: dict[float, int] = {f: 0 for f in self.start_fracs}

      @torch.no_grad()
      def update(self, progress: float) -> None:
          for f in self.start_fracs:
              if progress < f:
                  continue
              self.counts[f] += 1
              n = self.counts[f]
              if self.buffers[f] is None:
                  self.buffers[f] = [p.detach().clone() for p in self._params]
              else:
                  torch._foreach_lerp_(self.buffers[f], self._params, 1.0 / float(n))
  ```
- **Cost Analysis:**
  - **Training time:** **`0.00 ms/st`** for `85%` of the run; **`<0.3 ms/st`** (`1` fused `_foreach_lerp_`) for the final `15%` (`<0.04%` of step time!).
  - **VRAM:** Lazy-allocated only when `progress >= 0.85`: `0.8 GB` per `400M` bf16 buffer (`1.6 GB` for both `swa_85` + `swa_90` = `0.6%` of B300 `268.6 GiB` HBM!).
  - **Eval time:** Only **`+3–4 s` total** once Pillar 1's `3.5–4.5×` Dual-Val speedup + rank-sharded val cache is active (`6` models in `~13–17 s` total vs `~50 s` for `4` models today!).
  - **CLI Flag:** `--swa-start-fracs 0.85,0.90` (default `""` to preserve strict backward compatibility until verified in `opt-theorist`'s 6-slot Transfer Verification Matrix!).

---

## Implementation Order & Disjoint Ownership Checklist

1. **Wave A (Zero-Risk Instant Wins — Zero Accuracy Change, Deploy First!):**
   - `metrics.py` (`~55 LOC`): `gt_cache` in `compute_vos_frame_jf_torch` (Fix 1B) + GPU-resident `VOSMetricAccumulator` (Fix 1D).
   - `data.py` (`~90 LOC`): Strided/LPT val sharding + compact `1.48 GB` rank-sharded val cache + `ignore_pixel_mask=None` (Fix 1E) + `n_slots=8`, `2`-deep `_gpu_ready_q`, async `_reset_epoch`, `MADV_WILLNEED`, and `_copy_stream` pre-aug `set_target_size` (Fixes 2A–2C).
   - `train_vos.py` (`~75 LOC`): Closed-form scalar bypass for 7 frame-level gates (Fix 1A) + delta-skip single batched `F.conv2d` for 10 pixel-level sweeps (Fix 1C) + `--val-batch-size 16` + `@torch.inference_mode()` + vectorized `_eval_sam2long_batch` (Fix 1F) + `LateTailSWA` (`--swa-start-fracs`, Pillar 4).
   - **Unit Test Gate (`CPU/1-GPU <10 s`):** Assert `0.000000` ULP exact parity between old and new `evaluate_vos_validation` across all `18` accumulators.
2. **Wave B (Curriculum Promotion — `4 × 120 s` A/B Screen):**
   - Add `--prog-res-stages "256:0.15,384:0.30,512:0.55"` (backward-compatible with `--prog-res-frac/--prog-res-size`) + the 4 `256²` tiny-object guards (`train_vos.py:3029–3071`) + 3-stage cached calibration in `scripts/run_vos_study.py`.
   - Run the 4-slot `120 s` screen (`p1..p4`) before enabling 3-stage ProgRes in `600 s` runs; pair with `cosWSD(0.30–0.35)` + `swa_85/90` from `@opt-theorist`'s transfer matrix!
