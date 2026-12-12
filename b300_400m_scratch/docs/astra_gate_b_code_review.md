# Astra 6.2 (`gpt-6.2-astra`, `xhigh`) Blind Gate B Code & Blackwell `sm_103` Kernel Review

**Reviewer:** `@astra-bug-hunter` (`codex exec -m gpt-6.2-astra -c model_reasoning_effort="xhigh" --sandbox read-only --ephemeral`, `432,209` tokens, CPU-only `CUDA_VISIBLE_DEVICES=""`, 100% blind — zero `docs/carbon_*` files opened, zero repository code edited).  
**Audited Files (All 7 Gate B Targets):**
1. [src/second_opt/vos/attnres_triton.py](file:///home/catid/second/src/second_opt/vos/attnres_triton.py)
2. [src/second_opt/vos/models.py](file:///home/catid/second/src/second_opt/vos/models.py) (`AttnResRouter`, `_PyTorchAttnResSession`, `VOSHybridBlock`, `CorrHyena4DV3`, 5 Gen 11 presets, `PromptPatchEmbed`)
3. [src/second_opt/vos/train_vos.py](file:///home/catid/second/src/second_opt/vos/train_vos.py) (Dynamic ProgRes `mbs`, LR mults, 4-tuple `SelfCalibratingStepBudget`, fork/resume)
4. [src/second_opt/vos/data.py](file:///home/catid/second/src/second_opt/vos/data.py) (On-GPU micro-batch stacking in `AsyncVOSBatchPrefetcher`)
5. [src/second_opt/vos/hyena_nd.py](file:///home/catid/second/src/second_opt/vos/hyena_nd.py) (`_hyena_w3_cache_max_elems` `320M → 1.2B`)
6. [src/second_opt/vos/nvfp4_mlp.py](file:///home/catid/second/src/second_opt/vos/nvfp4_mlp.py) (`[A01]` BF16 weight rounding + `nvfp4_qkv.py` callers)
7. [scripts/run_vos_study.py](file:///home/catid/second/scripts/run_vos_study.py) (`GEN11_ATTNRES_PRESETS` `111→116`, `prog_res_mbs`/`prog_res_lr_mults`)

---

## 1. Executive Verdict

**Gate B — Revise before the 8-GPU Gen 11 screen.** Independently verified **1 P0, 8 P1, 12 P2, and 4 P3** correctness findings across all 7 files (verified via 76 CPU tests, targeted CPU repros, live launcher-key intercepts, and offline `sm_103` CUBIN SASS disassembly):
- **Immediate `P0` memory-safety bug (`[GB-P0-1]`):** `_fast_triton_launch` cache keys in `attnres_triton.py:1870` (plus K2/K5a/K5b) omit `p.dtype`/`dp.dtype` (and non-first pointer dtypes), allowing an FP32-compiled kernel to write `4*M*D` bytes into a `2*M*D` BF16 allocation!
- **High-impact `P1` blockers:**
  - **`[GB-P1-2]`** Official Tap-0 normalization backward (`attnres_triton.py:679, 1354, 3703`) uses the BF16-rounded normalized output as `xhat`, **reversing gradient sign** (`-7.13e-4` vs true FP64 `+2.53e-7`)!
  - **`[GB-P1-5]`** Packed delayed shared QKV (`nvfp4_qkv.py:759, 4443`, `PACK_MODE==0`, `USE_RHT=False`) **bypasses `[A01]` BF16 owner-vs-peer rounding** (`1.125` owner vs `1.0` peer E4M3 scale even with SR off)!
  - **`[GB-P1-6]`** External study calibration (`run_vos_study.py:1869, 1606`) breaks on `--prog-res-mbs 16,8,4` (`expected 1`) and `512:16:0.25`!
  - **`[GB-P1-1]`** Synthetic T=16 drops `K=3` fields (`prompt_masks_k`, `target_masks_k`, `valid_objects`), desyncing `use_mo_step` across ranks (`synthetic_t16.py:2006, 2305`, `train_vos.py:10591`).
  - **`[GB-P1-3]`** Selective `autograd.grad(..., retain_graph=True)` leaves stale `tape.p1_grads` deposits that corrupt subsequent backward passes (`attnres_triton.py:3286, 3731`).
  - **`[GB-P1-4]`** `grad_checkpoint=True` recompute changes NVFP4 packed operands even with SR off (`nvfp4_mlp.py:1716, 1746`).
  - **`[GB-P1-7]`** `phase2_merge_mlp` omits the interleaved-`first_regs` guard (`attnres_triton.py:4498` vs `4452`), risking OOB `norm_weight` reads.
  - **`[GB-P1-8]`** Fork resume omits synthetic loader `_gen`/`_batch_idx`, T16 adapter generators, and NVFP4 ring/SR-counter state (`train_vos.py:725, 9949`).
- **`sm_103` Kernel Disassembly Diagnosis (`Pillar 2`):** Disassembling cached `sm_103` CUBINs revealed why `K5a` ran at `3.43 TB/s` while `K2` ran at `5.42 TB/s`: both issue 128-bit vector loads, **but `K5a` executes `71` block barriers (`BAR.SYNC`) + `36/36` shared-memory redistributions + `180` warp shuffles per CTA (vs `0` in `K2`)**! Meanwhile `K5b` (`10.94 ms` in `#1107`, `216` slab transfers in Full) and `K1`/`K3`/`K4` non-contiguous copies dominate total runtime; exact ranked optimizations are detailed in §3.

---

## 2. Pillar 1 — Verified Correctness Findings

### P0 — Memory Safety / Type-Confusion Blocker

#### `[GB-P0-1]` Fast Triton launcher cache key omits pointer element dtypes (`p`/`dp` in K4; non-first inputs in K2/K5a/K5b)
- **Locations:** [attnres_triton.py:131](file:///home/catid/second/src/second_opt/vos/attnres_triton.py#L131), [L942](file:///home/catid/second/src/second_opt/vos/attnres_triton.py#L942), [L1677](file:///home/catid/second/src/second_opt/vos/attnres_triton.py#L1677), [L1830](file:///home/catid/second/src/second_opt/vos/attnres_triton.py#L1830), [L1870](file:///home/catid/second/src/second_opt/vos/attnres_triton.py#L1870)
- **Trigger & Proof:** Forward casts `p` to history dtype (`L1677`), while backward (`L1830`) takes the original `p`, allocates `dp_out = torch.empty_like(p_c)` (`L1840`), and omits `p_c.dtype`, `dp_out.dtype`, and `hs_c.dtype` from `key` (`L1870-1876`). A CPU launcher intercept confirmed `same key: True` for `(p, dp) = (float32, float32)` and `(bfloat16, bfloat16)`. Warming FP32 first causes the cached kernel to write `4*M*D` bytes into a `2*M*D` BF16 allocation (heap buffer overflow!). Same cache-key collision verified on K2, K5a, and K5b when changing a non-first source or gradient pointer from FP32 to BF16.
- **Minimal Fix:** Include every pointer argument's dtype in the launcher cache key (or cast/normalize every input to the canonical dtype before cache lookup), save the actual forward-rounded `p` and `regs` for K4, and cast returned gradients back to their original input dtypes.

---

### P1 — High-Impact Correctness, Numerical & Parity Bugs (8 Verified)

| ID | Locations | Trigger, Root Cause & CPU Proof | Minimal Fix |
|---|---|---|---|
| **`GB-P1-1`** | [synthetic_t16.py:2006, 2305](file:///home/catid/second/src/second_opt/vos/synthetic_t16.py#L2305), [train_vos.py:10591](file:///home/catid/second/src/second_opt/vos/train_vos.py#L10591) | **Synthetic T=16 discards K=3 supervision.** Feeding a real K=3 CPU prefetcher to `SyntheticT16BatchAdapter` returned `frames.shape=(2,16,3,16,16)` with `prompt_masks_k=None`, `target_masks_k=None`, causing `train_vos.py:10591` to silently flip `use_mo_step=False` (and desyncing ranks on per-rank real/synth draws!). | Reject `multi_obj_k > 1` with T=16 stages until synthesis & temporal-crop preserve all K masks/validity and synchronize the real/synth draw across ranks. |
| **`GB-P1-2`** | [attnres_triton.py:679, 1354, 3703](file:///home/catid/second/src/second_opt/vos/attnres_triton.py#L1354) | **Official Tap-0 normalization backward reverses gradient sign.** On BF16 `x = dy = [1, 2]`, `K=1`, `eps=1e-6`, eager tape returned **`[-0.0007133484, -0.0014266968]`** vs true FP64 **`[+2.529821e-7, +5.059641e-7]`** because `NORM0_MODE==1` reads the already BF16-rounded normalized output as `xhat`. Weighted tap has an analogous FP32-rstd vs BF16-saved-mixture mismatch. | Reconstruct `xhat` from the exact same input & precision used to compute forward `rstd` (for `K=1` the raw source is already alive; for `K>1` save/recompute FP32 mixture or explicitly round before RMSNorm in both fwd & bwd). |
| **`GB-P1-3`** | [attnres_triton.py:3286, 3731](file:///home/catid/second/src/second_opt/vos/attnres_triton.py#L3286) | **Selective `autograd.grad(..., retain_graph=True)` contaminates later backward.** With committed `x=[1, 2]`, weighted readout `y`, raw readout `z`: `grad(y.sum(), norm_weight, retain_graph=True)` prunes commit 0 and leaves a stale deposit in `tape.p1_grads[0]`, so `grad(z.sum(), x)` returns **`[1.2530, 0.8735]`** instead of `[1, 1]`. | Register `Variable._execution_engine.queue_callback(tape.p1_grads.clear)` on first deposit (or scope deposits per autograd graph task). |
| **`GB-P1-4`** | [models.py:21952](file:///home/catid/second/src/second_opt/vos/models.py#L21952), [nvfp4_mlp.py:1716, 1746](file:///home/catid/second/src/second_opt/vos/nvfp4_mlp.py#L1716) | **`grad_checkpoint=True` recompute mutates NVFP4 operands even with SR off.** First pass marks a cold site seeded (`L1746`), so recompute takes the delayed path against the now-warm ring (CPU repro `RHT=False`, RTN: global scale `0.0022670201` → `0.0028337750`, **12 data + 256 scale bytes changed**!). With SR on, recompute also advances `_SR_STEP_COUNTER`. | Replay forward's site mode, scale, and SR seed during checkpoint recomputation; suppress ring/seed mutation during replay. |
| **`GB-P1-5`** | [nvfp4_qkv.py:759, 784, 4443](file:///home/catid/second/src/second_opt/vos/nvfp4_qkv.py#L759) | **Packed delayed shared QKV bypasses `[A01]` BF16 owner-vs-peer rounding.** In `nvfp4_qkv.py:759`, `v0_src = val0.to(tl.bfloat16) if USE_RHT else val0.to(tl.float32)` keeps raw FP32 weights on `PACK_MODE==0, USE_RHT=False`. At `s_glob=1, amax=6.001`, E4M3-ceil emits **`1.125`** on owner vs **`1.0`** on BF16 peers even with SR off! | Round FP32 weights to BF16 in-register (`val.to(tl.bfloat16).to(tl.float32)`) on `PACK_MODE==0` before row/col scale & next-amax tracking (preserving `PACK_MODE==1` grad semantics). |
| **`GB-P1-6`** | [run_vos_study.py:1509, 1606, 1869, 1962](file:///home/catid/second/scripts/run_vos_study.py#L1869) | **External study calibration fails on dynamic `prog_res_mbs` & `T=16` stages.** Calibration probes set `prog_res_stages=None` while still forwarding `--prog-res-mbs 16,8,4`, crashing parser with `has 3 entries, expected 1`; `run_vos_study.py:1606` also fails on `512:16:0.25` (`could not convert string to float: '16:0.25'`). *(In-loop `self_calibrate_budget` bypasses external probes.)* | Parse full schedule with trainer's grammar, pass scalar `(HW, T, mbs)` & LR mult per probe, and key probe cache by effective `(HW, T, mbs)`. |
| **`GB-P1-7`** | [attnres_triton.py:3793, 4452, 4498](file:///home/catid/second/src/second_opt/vos/attnres_triton.py#L4498) | **`phase2_merge_mlp` omits the interleaved-`first_regs` guard.** Unlike `phase2_merge` (`L4452`), `phase2_merge_mlp` (`L4498`) accepts an already-interleaved `[B, R+L, D]` handle, assigning `M_sp=B, D=R+L` (`3080`) and reading a `2048`-elem `norm_weight` with a `3080`-elem mask! | Add the `if idx == 0 and p1._first_regs_fused: raise ValueError(...)` guard before eligibility checks and validate `[B*L, D]` shapes. |
| **`GB-P1-8`** | [train_vos.py:725, 9949](file:///home/catid/second/src/second_opt/vos/train_vos.py#L9949), [synthetic_t16.py:2249](file:///home/catid/second/src/second_opt/vos/synthetic_t16.py#L2249), [nvfp4_mlp.py:3166](file:///home/catid/second/src/second_opt/vos/nvfp4_mlp.py#L3166) | **Fork resume omits loader/adapter RNG cursors and NVFP4 rings/SR seed.** Synthetic loader `_gen`/`_batch_idx`, T16 adapter generators, nonpersistent NVFP4 rings, seeded masks, and Python `_SR_STEP_COUNTER` are unsaved; resumed synthetic loader replayed batch 0 instead of batch `step+1`. | Persist rank-local loader cursors/generators, T16 adapter generators, and NVFP4 ring/seed state in per-rank fork shards. |

---

### P2 & P3 Findings (12 P2 + 4 P3 — Verified with CPU Repros)

- **`[GB-P2-1]`** [nvfp4_mlp.py:523, 722, 843, 2517](file:///home/catid/second/src/second_opt/vos/nvfp4_mlp.py#L722): `#1096`'s `FUSE_MODE == 0` BF16 rounding also rounds FP32 **activations** (`x_2d` in plain `nvfp4_relu2_mlp` with autocast off: `1.001 → 1.0`, shifting `s_glob`) and `dy`. Gate with an explicit `IS_WEIGHT` flag set only at weight sites.
- **`[GB-P2-2]`** [models.py:8365](file:///home/catid/second/src/second_opt/vos/models.py#L8365): `AttnResRouter._apply` calls `super()._apply(fn)` before casting back to FP32 — calling `.bfloat16()` irreversibly rounds `1.001 → 1.0` AND leaves `queries.grad` in BF16! Move device-only without dtype-casting `queries` or `queries.grad`.
- **`[GB-P2-3]`** [models.py:8090](file:///home/catid/second/src/second_opt/vos/models.py#L8090), [attnres_triton.py:810](file:///home/catid/second/src/second_opt/vos/attnres_triton.py#L810): `_PyTorchAttnResSession` normalizes the FP32 merge directly whereas K3 rounds the merge to BF16 before RMSNorm (`[1, 1]` vs `[1, 0.99609375]`). Align cast boundaries across both sessions.
- **`[GB-P2-4]`** [attnres_triton.py:4592, 4639](file:///home/catid/second/src/second_opt/vos/attnres_triton.py#L4592): Compiled readouts cast FP64 inputs to FP32 (`[1e25, 1e25]` overflows to `[0, 0]` under `torch.compile`). Use dtype-aware RMSNorm.
- **`[GB-P2-5]`** [attnres_triton.py:4502](file:///home/catid/second/src/second_opt/vos/attnres_triton.py#L4502), [models.py:7794, 21944](file:///home/catid/second/src/second_opt/vos/models.py#L7794): `phase2_merge_mlp` CPU fallback bypasses `norm2` forward hooks and crashes on `nn.RMSNorm(D)` with `eps=None` (`float(None)`); `PromptPatchEmbed` bypasses full backward hooks on `rgb_proj`/`prompt_proj`.
- **`[GB-P2-6]`** [models.py:8386](file:///home/catid/second/src/second_opt/vos/models.py#L8386), [attnres_triton.py:4364](file:///home/catid/second/src/second_opt/vos/attnres_triton.py#L4364): 12-block Full router (`s_max=26`) selects Triton backend on CUDA, which raises above `K=18`; fall back to PyTorch session when `s_max > 18`.
- **`[GB-P2-7]`** [attnres_triton.py:3810, 4516](file:///home/catid/second/src/second_opt/vos/attnres_triton.py#L4516): `phase2_merge_mlp` checks `mlp.training` without `torch.is_grad_enabled()`, rotating `amax_ring` under `torch.no_grad()` when `mlp.training=True`.
- **`[GB-P2-8]`** [attnres_triton.py:3857](file:///home/catid/second/src/second_opt/vos/attnres_triton.py#L3857), [nvfp4_mlp.py:202, 1098](file:///home/catid/second/src/second_opt/vos/nvfp4_mlp.py#L202): Wave-6 passes host `int` `_next_sr_seed()` by value, freezing `SR_COL` seed across CUDA-Graph replays (independently confirms `#1108` `CARBON-GB-P1-2`).
- **`[GB-P2-9]`** [train_vos.py:10331](file:///home/catid/second/src/second_opt/vos/train_vos.py#L10331), [attention_3d.py:5523](file:///home/catid/second/src/second_opt/vos/attention_3d.py#L5523): Stage geometry transitions reset NVFP4 rings (`reset_nvfp4_amax_rings`) but leave S15 delayed amax & `dS` rings warm!
- **`[GB-P2-10]`** [train_vos.py:590, 619](file:///home/catid/second/src/second_opt/vos/train_vos.py#L590): Rectangular integer downsampling (`8×16 → 4×4`) in `resize_vos_batch_gpu` uses scalar stride `H // th`, crashing `.view(..., 4, 4)`. Use tuple `(H // th, W // tw)`.
- **`[GB-P2-11]`** [attnres_triton.py:282, 492, 666](file:///home/catid/second/src/second_opt/vos/attnres_triton.py#L492): Extreme equal finite logits (`2**24`) erase `log(2)` in `exp(score - rounded_lse)`, giving `alpha = [1, 1]` (`sum = 2`). Compute `exp(score - max) / sum_exp`.
- **`[GB-P2-12]`** [attnres_triton.py:2843, 3087](file:///home/catid/second/src/second_opt/vos/attnres_triton.py#L2843): Public custom ops advertise differentiable auxiliary outputs (`alpha`, saved stats) whose backward returns zero; mark non-differentiable in `setup_context`.
- **`[GB-P3-1]`** [attnres_triton.py:3450, 4587](file:///home/catid/second/src/second_opt/vos/attnres_triton.py#L3450) vs [models.py:8091](file:///home/catid/second/src/second_opt/vos/models.py#L8091): `record_stats` schema differs across eager tape, PyTorch ref, and compiled mode (independently confirms `#1108` `CARBON-GB-P1-3`).
- **`[GB-P3-2]`** [train_vos.py:9775](file:///home/catid/second/src/second_opt/vos/train_vos.py#L9775): Dynamic TFLOP/s scales linearly from base FLOPs instead of caching `estimate_fwd_flops(T, H, W)` (quadratic attention/corr terms: `1.552` vs `1.696 T/clip` at `256²`; `14.613` vs `13.566` at `T=16`).
- **`[GB-P3-3]`** [train_vos.py:8897, 11227](file:///home/catid/second/src/second_opt/vos/train_vos.py#L11227): Calibration `projected_clips` uses launch base `mbs` & `T` instead of probe/stage counts (`3,200` vs `12,800` at `mbs=16`).
- **`[GB-P3-4]`** [data.py:4441, 4649, 4721](file:///home/catid/second/src/second_opt/vos/data.py#L4649): For `stack_k > 1`, non-blocking queue top-up uses `block=False` only on sub-batch `0` and blocking `get()` on `1..k-1`, stalling `next_batch` if slot 1 is delayed.

---

## 3. Pillar 2 — `attnres_triton.py` Blackwell `sm_103` Performance & Memory Roadmap

### 3.1 Exact Implemented Launch & Logical Slab Transfer Ledger (`512² T=8 B=4`, `128 MiB/slab`)
Verified by intercepting the live standalone driver (`test_attnres_triton.py:172`):

| Operation | Custom Launches (`N=4 / N=8 / Full`) | Spatial Slab Reads (`N=4 / N=8 / Full`) | Spatial Slab Writes (`N=4 / N=8 / Full`) | Live GPU-0 `ms` (`#1107`, Full) |
|---|---:|---:|---:|---:|
| Commit + separate logit proj (`K1a/K1b`) | `11 / 18 / 32` | `15 / 26 / 32` | `6 / 10 / 18` | `~2.9 ms` (`K1b=1.95 ms`) |
| `K2` softmax + gather (`K>1`) | `6 / 14 / 14` | `11 / 39 / 67` | `12 / 14 / 14` | `1.97 ms` (`5.42 TB/s`) |
| `K=1` history clones (PyTorch) | `3 / 1 / 1` clones | `3 / 1 / 1` | `3 / 1 / 1` | *(in elementwise)* |
| `K3` merge (+ pre-norm save) | `12 / 8 / 8` | `24 / 16 / 16` | `20 / 16 / 16` | `~1.0 ms` |
| Readout fwd (+ weighted-tap save) | `3 / 3 / 2` | `13 / 21 / 27` | `4 / 4 / 4` | `~0.8 ms` |
| `K4` merge bwd + partial reduce | `24 / 16 / 16` | `44 / 32 / 32` | `24 / 16 / 16` | `2.11 ms` (`2.52 TB/s`) |
| `K5a` dots + finalize | `12 / 20 / 18` | `39 / 77 / 111` | `0 / 0 / 0` | **`3.63 ms` (`3.43 TB/s`)** |
| **`K5b-i` source `db`** | `6 / 10 / 18` | **`66 / 110 / 198`** | `6 / 10 / 18` | **`10.94 ms` (`2.73 TB/s`)** |
| `K5b-ii` deterministic `dw` (2-stage) | `12 / 20 / 36` | `7 / 12 / 21` | `0 / 0 / 0` | `1.59 ms` (`0.81 TB/s`) |
| Readout norm bwd + reduce | `3 / 3 / 2` | `4 / 4 / 4` | `2 / 2 / 2` | `~0.5 ms` |
| **Totals** | **`89 / 112 / 146`** | **Total R+W: `303 / 411 / 598` slabs** (`37.88 / 51.38 / 74.75 GiB`) | | **`28.29 ms` standalone** |

### 3.2 Offline `sm_103` CUBIN SASS Disassembly — Why `K5a` Hit Only `3.43 TB/s` (vs `K2` `5.42 TB/s`)

| Cached `sm_103` CUBIN (`K=18, S=2`, `4×256` tile, `65,536` CTAs) | 128-bit LDG | 128-bit STG | Scalar STG | Warp Shuffles | SMEM STS/LDS | **Block Barriers (`BAR.SYNC`)** | Regs / Spills |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`K2` (`_attnres_phase1_batched_fwd_kernel`)** | `18` | `2` | `0` | `0` | `0 / 0` | **`0`** | `40 / 0` |
| **`K5a` (`_attnres_p1_bwd_dots_kernel`)** | `20` | `0` | `36` | `180` | `36 / 36` | **`71`** | `44 / 0` |

- `K5a` ALREADY issues coalesced 128-bit vector loads! Its bottleneck is that Triton lays out one row per warp, then bounces **36 independent scalar dot reductions through shared memory with `71` `BAR.SYNC` block barriers per CTA**!
- Meanwhile **backward is `70.5% / 71.8% / 72.8%`** of standalone runtime, dominated by **`K5b-i` (`198` reads + `18` writes = `27 GiB` logical slab traffic in Full, `10.94 ms @ 2.73 TB/s` in `#1107`)**, plus `K4` serializing `111` rows/CTA across only `296` CTAs (`2.52 TB/s`).

### 3.3 Ranked Concrete Optimizations (`N=4 / N=8 / Full`, Combined with `#1107` GPU-0 Hotspots)

1. **Fix `K5a` Warp-Owned Reduction (`71 → 0` `BAR.SYNC`!) + `BLOCK_D=512` (`-0.56 / -1.11 / -1.59 ms`):** Give each warp direct ownership of its row through predicated lane-0 scalar store (eliminating all 36 SMEM redistributions & 71 `BAR.SYNC`s); optionally test full-D in-register finalize (eliminating `114 / 198 / 358 MiB` partial traffic).
2. **Pair Same-Consumer Sources in Full `K5b` (`0 / 0 / -1.88 to -2.97 ms`):** Each block's `(f_mix, f_mlp)` pair has **identical** future-query sets! Tiling `K5b` across the pair shares **76** consumer `dh` reads (**`-9.50 GiB`** logical HBM!). *(Complements `#1107` folding `w_sum` into `db_acc` to double `K5b-i` occupancy `2.73 → ~5.0+ TB/s` = `-4.5 to -5.5 ms`!)*
3. **Eliminate Unnecessary `K3` Pre-Norm Save in Standalone `K4` (`-0.40 to -0.63 ms`, `-1.0 GiB` VRAM):** Reconstruct the BF16-rounded merge in `K4` from `(h1, p, alpha_p, one_m_a)` which `K4` already loads (`-2.0 GiB` traffic, `-1.0 GiB` saved tensors). *(Wave-6 `phase2_merge_mlp` still needs `x_sum` for Stage 2.)*
4. **Zero-Copy Raw Commits (`c is None`) & Non-Interleaved `K=1` Singleton Alias (`-0.20 / -0.10 / -0.50 to -0.78 ms`, up to `-0.63 / -0.38 / -2.38 GiB` VRAM):** Avoid allocating/copying `b_out` when `c is None` (`17/18` Full commits!) and avoid cloning `b0` on `K=1` (`3×` in `N=4`), keeping separate autograd edges. *(Pairs with `#1107`'s strided `[B, R+L_tok, D]` view to kill `12×` `[:, R:].contiguous()` E2E copies!)*
5. **Fuse `K5b` `db` + `dw` Source Loads (`-0.17 / -0.30 / -0.52 to -0.82 ms`) & `tf32` (1× MMA) in `K1b`/`K5b-ii` (`#1107` `-2.2 ms` Full):** Removes `7 / 12 / 21` source-slab rereads and drops `3×` emulated `tf32x3` on 7-bit BF16 inputs.
6. **Fuse `K1` Commit + Future-Logits for `Q_rem > 4` (`-0.12 / -0.20 / -0.35 to -0.55 ms`):** Eliminates `5 / 8 / 14` slab rereads and launches.
7. **Optional Consistent FP8 History Slab (`-0.89 / -1.98 / -3.21 to -5.07 ms`, `-0.37 / -0.62 / -1.12 GiB` VRAM — ML-gated):** Quantize `q = E4M3_RN(b / s)` per-row (explicit all-zero guard), compute inv_rms, logits, values, `db`, and `dw` from the *same* decoded `b̂ = s * float(q)` with identity STE & detached scale.
- *(Compiled-mode bonus: write `db` directly into `db_stack[k]` at `attnres_triton.py:2779` to delete `4.50 GiB` copy traffic at `K=18`!)*

---

## 4. Checked & Cleared

- **AttnRes core math & indexing:** `r^2 * s / D` (remaining `r^3` correctly differentiates direct `dr`), K3 saves both sigmoids, K4 uses saved `one_m_a`, emits `dL_1 = -ds_p` and applies outer `rstd_h`, K5a accumulates FP32 `D_q^(1)`, deterministic 2-stage `dw` has 0 global atomics, `int64` address widening safe through `512² T=16 B=16`, odd `M` (`1, 576`) & `D=1664` masked cleanly.
- **Router, trunk & checkpoint boundaries:** `116` official presets (`5` Gen 11 arms + `5` debug twins), static incidence matches `6 / 10 / 18 / 18 / 18`, `attnres_mode="none"` bitwise parity, `K=3` ID-bank & step-0 parameter participation, ordinary checkpoint/recycle eager-tape sessions end with `0` pending grad buckets.
- **`PromptPatchEmbed` layouts:** `C=1` & `C=3`, NCHW & channels-last, odd `9×13` input all produce exact `grad.stride() == weight.stride()` and identical `state_dict` keys.
- **Dynamic ProgRes `mbs` prefetch ownership & schedules (`data.py`, `train_vos.py`):** Host-slot recycle event ordering (`record_event` → free queue → worker sync) is race-free on both standard & A2 CUDA paths; mixed `K=3` CPU stacking correctly preserves `ignore`, `distractor`, `sample_weights`, `dataset_ids`, and `present_k`; stage selection precedes `set_lr_scale(scale * stage_lr_mult)`, `ema_prox` uses unscaled `scale`, `check2_offset_steps == 60`, and `cum_clips_seen`/`cum_frames_seen` use consumed batch shapes.
- **Hyena & NVFP4 (`hyena_nd.py`, `nvfp4_mlp.py`):** Wave-3 real & `register_fake` agree identically on `_hyena_w3_cache_max_elems` (`1.2B` default, `<=0` disables, malformed raises `ValueError`, `int64` frame indexing); shared `[A01]` weight quantizer passed bytewise owner/peer checks on CPU ref with RHT on/off.
