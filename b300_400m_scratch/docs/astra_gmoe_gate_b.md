# Gen 12 `GMoE-G4` + `451868c` Gate-B Pre-Launch Audit — Astra 6.2 (`gpt-6.2-astra`, `xhigh`)

- **Auditor:** `astra-bug-hunter` via `codex exec -m gpt-6.2-astra -c model_reasoning_effort="xhigh" --sandbox read-only --ephemeral` (`408,679` tokens; 100% CPU-only `CUDA_VISIBLE_DEVICES=""`; strictly read-only on repo code).
- **Independent Verification:** Every P1, P2, and P3 finding below was independently verified line-by-line against exact `file:line` in `/home/catid/second` (**0 false positives**).
- **Audit Integrity Disclosure:** During Astra 6.2's workspace search, a grep filter incidentally surfaced 3 matching lines from the prior Gate-A file `docs/carbon_gmoe_gate_a.md`. Neither Astra 6.2 nor `astra-bug-hunter` opened or read `docs/carbon_gmoe_gate_b.md` (or any board message after `#1192` prior to finalizing this report). All verification ran strictly CPU-only (Triton CPU interpreter + CPU references); B300 throughput, register spills, CUDA Graph replay, and NCCL stream timing remain hardware-only checks. The local checkout lacks the `451868c` Git object, so the MXFP8 port audit applies directly to the live workspace files.

---

## 1. Executive Verdict

> **VERDICT: `NO-GO (Fix P1 first)`**
> **Counts:** **`0` P0 · `2` P1 · `4` P2 · `5` P3**

### Launch-Readiness Summary
- **Core Gen 12 `GMoE-G4` Optimizer / Whole-Tensor FP32 Expert ZeRO-1 / `451868c` MXFP8 Stack — CLEARED (`0` P0s!):**
  - `partition_vos_model` covers `333` trainable + `8` frozen norm = `341/341` tensors cleanly; all 32 dense MoE matrices reach MLP `NorMuon`; `aux_router` keeps `lr=base_lr=0.002, eps=1e-16, wd=0, cautious=False, cautious_wd=False` (and stays immune to DynMBS stage LR mults); `aux_experts` keeps `cautious=True, cautious_wd=True` with whole-tensor FP32 Expert ZeRO-1 verified in an 8-rank, 8-layer CPU simulation (`owner` FP32 unrounded, `peer` BF16-rounded exact, remote grads cleared, FP32 EMA `swap_in()` + per-rank fork save/restore passed); `CautiousAdamW` 1-CG flat-plan guard stays eligible; `model.no_sync()` encloses forward + backward; `16/16` Gate + Full CLI commands parse with `0` unknown args and `0` duplicate flags; and `192/192` finite MXFP8 `32×128 u32` cases + `BHLD` (`L=17, 8200`) + S15 NaN ring guard + S2 `8/4` warp settings passed!
- **Why `NO-GO` (2 Surgical P1 Launch Blockers):**
  1. **`[G12-P1-1]` Arm 7 (`g12g_7`, `g12f_7`) CANNOT run `fc2+combine_tma`:** `_can_use_gluon_rows` ([gluon_tcgen05_moe.py:2536](file:///home/catid/second/src/second_opt/vos/gmoe/gluon_tcgen05_moe.py#L2536)) rejects `n_out > 256`, while `G12-A`'s `W2` is `[E, 512, 192]` (`n_out = 512`). Across all 8 combinations of `E ∈ {512, 1024}` × `M ∈ {1, 1024, 32800, 65600}`, production predicates return `FC1=False, FC2=False, dAu=True, dgrad1=False, dW1=False, dW2=False` — falling back to grouped Triton FC2 + separate combine while only changing backward `dAu`, invalidating Arm 7's `fc2+combine_tma` label and its `+16%` speed-adjusted Horizon-Law WDs!
  2. **`[G12-P1-2]` `checkpoint.pt` drops any winning shadow soup (all 16 arms):** Both specs enable `--in-eval-shadow-soup` and `--save-checkpoint`, yet checkpoint export ([train_vos.py:11931-11939](file:///home/catid/second/src/second_opt/vos/train_vos.py#L11931-L11939)) swaps in ONLY `last_eval_entry["best_ema_decay"]` — never exporting `best_soup_recipe` (dropping both the winning soup weights and its `_GMoEBufferShadow` `route_bias`!).

---

### Gate-A Fix Verification Matrix

| Gate-A / Scope ID | Gate-B Verification Status | Verified Details |
|---|---|---|
| `GMOE-P0-1` | **Closed** *(A/B)* | Both full presets have `341` param tensors: optimizer covers `333`, the other `8` are frozen `inner_norm.weight` (disjoint, strict coverage). All `32` dense MoE matrices reach MLP `NorMuon`. |
| `GMOE-P0-2` | **Closed** *(whole-tensor design)* | Each of 8 ranks owns `1×w1 + 1×w2` complete FP32 tensor. Owner updates matched single-rank FP32 ref; peer replicas matched BF16-rounded owners bit-exactly. |
| `GMOE-P0-3` | **Closed** *(primary A/B)* | CPU step-0 Merged/Shared RMS ratios: **`0.974`** (`A, γ=8`), **`1.022`** (`A, γ=16`), **`0.610`** (`B, γ=8`). Gate Arm 4's deliberate `γ=4` ablation measured `0.487`. `G12-D` is not in shipped specs. |
| `GMOE-P1-1` | **Closed** *(A/B)* | Router (`lr=0.002, eps=1e-16, wd=0, cautious=False, cautious_wd=False`) and expert hparams survived construction on all ranks; positive-WD guard preserves flat-plan eligibility for zero-WD router (actual 1-CG capture requires CUDA). |
| `GMOE-P1-2` | **Ownership verified** | Expert Adam moments and all 6 expert EMA/SWA shadows are owner-local; model and gradient storage remain replicated. Peak B300 HBM remains hardware-measured. |
| `GMOE-P1-3`, `GMOE-P1-4` | **N/A** *(world DDP)* | Shipped sweeps use world DDP + whole-tensor expert ownership (no `GP4` activation exchange or `GP4×DP2`). |
| `GMOE-P1-5` | **N/A** *(A/B real IDs)* | Shipped A/B emit only real IDs; optional legal `id == E` sentinel passed sort & inverse checks (malformed ID edge case tracked in `[G12-P3-1]`). |
| `GMOE-P1-6` | **Mostly closed (`[G12-P2-2]`)** | Forward+backward `model.no_sync()` and ordinary count collection closed. Rank-local non-finite loss mask before `SUM` still allows global bias update (`[G12-P2-2]`). |
| `GMOE-P1-7` | **Partial (`[G12-P1-2]`)** | EMA/SWA cadence (`101/101`), in-eval soup, exception restoration, and fork save/resume passed. Winning shadow-soup export in `checkpoint.pt` remains open (`[G12-P1-2]`). |
| `451868c` Port | **Cleared** *(3 edge cases)* | Finite MXFP8 layout/rounding (`192/192`), `BHLD` (`L=17, 8200`), S15 NaN ring guard, packed-KV default `False`, and Stage-2 `8/4` warp settings passed; edge cases in `[G12-P2-4]`, `[G12-P3-4]`, `[G12-P3-5]`. |

---

## 2. Verified Findings (Ordered P0 → P3)

### P0
None (`0`).

---

### P1 (Launch Blockers)

#### `[G12-P1-1]` Arm 7 (`g12g_7`, `g12f_7`) Cannot Execute `fc2+combine_tma` (`n_out = 512 > 256`)
- **Locations:**
  - [gluon_tcgen05_moe.py:2530-2537](file:///home/catid/second/src/second_opt/vos/gmoe/gluon_tcgen05_moe.py#L2530-L2537) (`_can_use_gluon_rows` `n_out > 256` rejection)
  - [gluon_tcgen05_moe.py:2588, 2619-2625](file:///home/catid/second/src/second_opt/vos/gmoe/gluon_tcgen05_moe.py#L2588-L2625) (fallback to grouped Triton `fc2_rows` + `gluon_combine`)
  - [gen12_gmoe_gate.json:318-336](file:///home/catid/second/results_vos/specs/gen12_gmoe_gate.json#L318-L336) & [gen12_gmoe_full.json:348-366](file:///home/catid/second/results_vos/specs/gen12_gmoe_full.json#L348-L366)
  - [gen12_gmoe_experiment_matrix.md:103](file:///home/catid/second/docs/gen12_gmoe_experiment_matrix.md#L103) (documented fallback arm)
- **Affected Gen 12 Arms / Trigger:** `g12g_7_gmoe1p5b_gluon_tma` (Gate Arm 7) and `g12f_7_gmoe1p5b_gluon_tma` (Full Arm 7).
- **Root Cause & Proof:**
  - `G12-A` has `W2` shape `[E, 512, 192]`. `gluon_fc2_combine_fwd` calls `_can_use_gluon_rows(a, w2, w_transpose=True)`, which computes `n_out = w.shape[1] = 512` and immediately returns `False` at `if n_out <= 0 or n_out > 256:` (`L2536`).
  - **CPU Predicate Proof:** With architecture and alignment eligibility satisfied across all 8 combinations of `E ∈ {512, 1024}` × `M ∈ {1, 1024, 32800, 65600}`, production dispatch returned **`FC1=False, FC2=False, dAu=True, dgrad1=False, dW1=False, dW2=False`**.
  - Execution silently falls back to grouped Triton `fc2_rows` + separate `gluon_combine` in forward and only activates Gluon `dAu` in backward (`~1.26%` delta on single-layer B300 benchmark `#1188`), making Arm 7's `fc2+combine_tma` label and `+16%` speed-adjusted Horizon-Law WDs (`0.0125/0.0444/0.0331/0.0401` vs Arm 2 `0.0129/0.0459/0.0342/0.0414`) mismatched and misleading.
- **Minimal Recommended Fix:** Either swap Arm 7 to the experiment matrix's documented fallback ([gen12_gmoe_experiment_matrix.md:103](file:///home/catid/second/docs/gen12_gmoe_experiment_matrix.md#L103): Arm 2 with `gmoe_router_lr=0.003` and Arm-2 matched WDs) OR relabel Arm 7 honestly as `gluon_dau_hybrid` with matched Arm-2 WDs (unless a 512-wide `fc2+combine_tma` kernel is implemented and verified first).

#### `[G12-P1-2]` `checkpoint.pt` Drops Any Winning Shadow Soup (Weights and `_GMoEBufferShadow` Biases)
- **Locations:**
  - [train_vos.py:9644](file:///home/catid/second/src/second_opt/vos/train_vos.py#L9644) (`best_ema_decay` records individual EMA/SWA only)
  - [train_vos.py:9722-9727](file:///home/catid/second/src/second_opt/vos/train_vos.py#L9722-L9727) (`best_soup_recipe` evaluated separately, never propagated to export)
  - [train_vos.py:11931-11939](file:///home/catid/second/src/second_opt/vos/train_vos.py#L11931-L11939) (`checkpoint.pt` exports only `ema.swap_in(last_eval_entry["best_ema_decay"])`)
- **Affected Gen 12 Arms / Trigger:** All `16/16` Gate and Full arms (every arm sets `--in-eval-shadow-soup` and `--save-checkpoint`) whenever a PowerEMA+SWA or EDM2 shadow soup beats the best individual EMA/SWA shadow.
- **Root Cause & Proof:**
  - `in_eval_shadow_soup` computes `best_soup_name`, `best_soup_jf`, and `best_soup_recipe` (e.g., `soup_power_swa_50_50`, `edm2_interp_55_45`, `edm2_sharpened_125_m25`), logs them under `shadow_soup_*`, and exits without persisting `best_soup_recipe` for checkpoint export.
  - At checkpoint serialization (`L11931-11939`), only `with ema.swap_in(last_eval_entry["best_ema_decay"]):` is entered.
  - **CPU Repro:** Executing the production export branch against real shadows with individual biases `2.0` and `4.0`, raw bias `9.0`, and a winning `55/45` soup (`2.90`) produced: **`winner = 2.900000095`, exported `checkpoint.pt` = `2.0`, raw = `9.0`** (identical omission for model parameters!).
- **Minimal Recommended Fix:** Record `best_soup_recipe` / `best_soup_jf` / `best_soup_name` on `last_eval_entry`; during export at `L11931`, if `best_soup_jf > best_individual_jf`, enter `_swap_in_ema_linear_combination(ema, best_soup_recipe, ...)` collectively across all ranks and serialize both its parameters and shadowed buffers (alongside metadata recording the exported recipe).

---

### P2

| ID & Trigger | Location | Root Cause & Verified CPU Proof | Minimal Recommended Fix |
|---|---|---|---|
| **`[G12-P2-1]`** Recycled-Top2 training (optional; disabled on shipped A/B presets) | [layers.py:65-69, 681-698](file:///home/catid/second/src/second_opt/vos/gmoe/layers.py#L681-L698) · [models.py:21950](file:///home/catid/second/src/second_opt/vos/models.py#L21950) | `target_acc.add(aux, z_loss=z_loss)` is not gated on `record_train_counts` (`training and torch.is_grad_enabled()`). Adding inside `torch.no_grad()` (Recycled-Top2 Pass-1 or `eval()` inside a live scope) detaches the preceding sum! On an 8-block recycled debug model, accumulator counted **10** forwards and z-loss router grad norms were **`[0, 0, 0, 0, 0, 0, 0.000128, 0.000117]`**. | Gate implicit accumulator appends and module stashing (`L683, L695`) on `record_train_counts` (`self.training and torch.is_grad_enabled()`), preserving explicit `return_aux`. |
| **`[G12-P2-2]`** Rank-local non-finite loss with finite grads (any GMoE arm before freeze) | [train_vos.py:11438-11446, 11538](file:///home/catid/second/src/second_opt/vos/train_vos.py#L11438-L11446) · [train_vos.py:10135](file:///home/catid/second/src/second_opt/vos/train_vos.py#L10135) | Each rank masks `gmoe_packed_counts` locally via `_gmoe_ok` **before** `dist.all_reduce(SUM)`. With 1 NaN-loss rank and 7 finite-loss/grad ranks, counts `[8,8,8,8,8,8,8,0]` summed to **`1792`** and moved `route_bias` by **`0.009921875`** before the later symmetric guard aborted at flush. | Append 1 `int64` bad-rank indicator (`1 - _gmoe_ok`) to the same packed `all_reduce(SUM)`; after `wait()`, zero the reduced counts on-device whenever `bad_rank_sum > 0`. |
| **`[G12-P2-3]`** Overflowed expert row (`2^80`) with all-zero upstream `dout` (default Triton Arms 2–6) | [triton_grouped.py:219, 370](file:///home/catid/second/src/second_opt/vos/gmoe/triton_grouped.py#L219) · [expert_ops.py:342](file:///home/catid/second/src/second_opt/vos/gmoe/expert_ops.py#L342) · [gluon_tcgen05_moe.py:3097](file:///home/catid/second/src/second_opt/vos/gmoe/gluon_tcgen05_moe.py#L3097) | With finite BF16 `2^80` input (`a = Inf`), unit gate, and loss on another row (`dout[row] = 0`, scalar loss = `0`), default Triton produced **`98,304` NaNs** in `dW2[0, 512, 192]` (`aw = Inf` at `L219` → `0 × Inf` in `wgrad` at `L370`). Gluon produced **0 NaNs** on the same input. | Port `gluon_tcgen05_moe.py:3097`'s all-zero-`dout` row guard to `triton_grouped.py` before forming `aw` / gathering `wgrad`, preserving `dgate` on live rows. |
| **`[G12-P2-4]`** Fast-launch cache aliases `i32` vs `i64` Triton integer ABIs (large strides/dims `> 2^31-1`) | [attention_3d.py:1530](file:///home/catid/second/src/second_opt/vos/attention_3d.py#L1530) · [fp8_linear.py:582](file:///home/catid/second/src/second_opt/vos/fp8_linear.py#L582) | Two BF16 `[2, 2, 17, 128]` BHLD views with batch strides `4352` (`i32`) and `4294967296` (`i64`) produced **identical S15 cache keys**. The cached `i32` C launcher narrows `2^32` to `0`, aliasing batch 1 onto batch 0. Contiguous Gen 12 sweep shapes stay well within `i32`. | Include `(v > 2147483647 or v < -2147483648)` (`i64` ABI bit) in `_s15_int_spec_tag` / `_fp8_int_spec_tag`, or bypass fast-launch for out-of-`i32` ints. |

---

### P3

| ID & Trigger | Location | Root Cause & Verified CPU Proof | Minimal Recommended Fix |
|---|---|---|---|
| **`[G12-P3-1]`** Malformed `int32` expert ID under capture or `CHECK_IDS=False` | [fused_router_sort.py:787](file:///home/catid/second/src/second_opt/vos/gmoe/fused_router_sort.py#L787) · [expert_ops.py:355-357](file:///home/catid/second/src/second_opt/vos/gmoe/expert_ops.py#L355-L357) | Counting sort leaves `inv = R` for invalid IDs, and backward gathers `dgate_r.index_select(0, inv.long())` before masking (`L357`), raising `IndexError` on `inv=[0,5,8,8,2,1,4,3]` at `R=8`. Legal `id == E` handled cleanly; A/B routing emits only valid IDs. | Clamp `inv` to `[0, R-1]` before `index_select`, then apply the valid-route mask. |
| **`[G12-P3-2]`** External calibration conflates `z_loss=0` vs `z_loss>0` | [run_vos_study.py:1858](file:///home/catid/second/scripts/run_vos_study.py#L1858) · [fused_router_sort.py:989](file:///home/catid/second/src/second_opt/vos/gmoe/fused_router_sort.py#L989) | Identical specs with `z_loss=0` vs `0.001` produced identical cache key `06d6cac84d4507cb`, though `z_loss>0` runs an extra dense softmax in backward. Shipped sweeps use in-loop self-calibration. | Include `bool(spec.gmoe_router_z_loss_coef and spec.gmoe_router_z_loss_coef > 0)` in `_calib_cache_key`. |
| **`[G12-P3-3]`** `--resume` accepts saved `NaN` or missing/`null` GMoE metadata | [run_vos_study.py:1290-1296](file:///home/catid/second/scripts/run_vos_study.py#L1290-L1296) | On completed arm-2 summary, `abs(NaN - exp) > 1e-7` is `False` (accepts `NaN` z-loss), and `bool(None) != bool(False)` is `False` (accepts missing/`null` `gmoe_use_gluon_fc2_combine_tma` when spec sets `False`). Ordinary mutations (`7/7`) were rejected cleanly. | Check `math.isfinite(float(_saved_gv))` and `isinstance(_saved_gl, bool)` when pinned. |
| **`[G12-P3-4]`** S14 1-row CPU split violates custom-op alias contract | [nvfp4_qkv.py:3304, 3313](file:///home/catid/second/src/second_opt/vos/nvfp4_qkv.py#L3304-L3313) | On CPU BF16 `[1, 256]`, `sc[:, :N].contiguous()` and `sc[:, N:].contiguous()` are already contiguous slices aliasing `src`, raising `RuntimeError: The output of this custom operator (1) must not also be an input` (`M=2, 17` passed; CUDA kernel allocates fresh buffers; `use_packed_kv_fwd` defaults `False`). | Use `.clone()` on both CPU fallback slices (`sc[:, :N].clone(), sc[:, N:].clone()`). |
| **`[G12-P3-5]`** Mixed-NaN MXFP8 block disagrees with PyTorch reference | [fp8_linear.py:323, 339, 387](file:///home/catid/second/src/second_opt/vos/fp8_linear.py#L323-L339) | On BF16 `[32, 128]` with ones + one NaN, Triton `tl.max` ignores NaN (scale byte `119`) while PyTorch `amax` propagates NaN (`254`), quantizing finite neighbors to `256` vs `0`. Separate from S15 ring guard. | Define and align one mixed-NaN policy across Triton reductions and PyTorch reference. |

---

## 3. Checked & Cleared

- **GMoE Layer, Routing & Sort (`src/second_opt/vos/gmoe/*`):** At `D=2048` under CPU BF16 autocast, fused frozen-gain `F.rms_norm` matched FP32 oracle rounded to BF16 in fwd & bwd with `0` version delta on `inner_norm.weight`; model init preserved calibrated expert weights; `.to()` / dtype / meta / `to_empty` preserved router/expert tags; FP64 gradcheck, nested scopes, exception restoration, empty input, non-reentrant `grad_checkpoint`, proportional bias update, and cooldown freeze all passed; legal routing matched stable sort & inverse permutation through **`2,099,200`** assignments for `E=512, 1024`, and all 4 sort kernels passed CPU interpreter tests with empty experts and partial tiles ([layers.py:518, 569](file:///home/catid/second/src/second_opt/vos/gmoe/layers.py#L518), [expert_ops.py:264](file:///home/catid/second/src/second_opt/vos/gmoe/expert_ops.py#L264)).
- **Optimizer, 1-CG `CautiousAdamW`, & Whole-Tensor FP32 Expert ZeRO-1:** Both full-size meta presets give `4` owned dense MoE matrices + `2` owned expert tensors per rank (`8` ranks); `aux_router` keeps `lr=base_lr=0.002, eps=1e-16, wd=0, cautious=False, cautious_wd=False`; `aux_experts` keeps `lr=base_lr=aux_lr, wd=expert_wd, cautious=True, cautious_wd=True`; expert `owner_of` is visible to EMA while matrix spec lists stay strictly 2D; 4-rank base/split & aux-conv variants + an **8-rank, 8-layer CPU simulation** passed 2 updates, peer BF16 rounding, remote-gradient clearing, FP32 EMA `swap_in()`, and per-rank moment/shadow fork save & restore; `_ev_cadamw_done` wait precedes expert packing and unpack excludes owners; `_DIST_TRITON_CK_CACHE` strongly retains `ck` and uses `int64` receive offsets ([models.py:24333](file:///home/catid/second/src/second_opt/vos/models.py#L24333), [common.py:1843, 2948](file:///home/catid/second/src/second_opt/optimizers/common.py#L2948), [distributed.py:140, 964](file:///home/catid/second/src/second_opt/distributed.py#L140)).
- **Trainer, `_GMoEBufferShadow`, & Fork:** Ordinary forward averages z-loss across contributing layers and scales once across microbatches; `model.no_sync()` encloses forward + backward (incl. manual profiling path); trainer waits on packed `int64` `all_reduce` before `update_route_biases` and freezes at `progress >= 0.90` / BF16-CD; a 10-step CPU run resumed from step 5 reproduced step-6 loss, z-loss, and bias telemetry exactly; `aux_router` stays immune to DynMBS `cur_stage_lr_mult`; across `101` cadence checks (`ema_update_every=2`), all 6 param/bias shadows agreed (`SWA` counts `16/11/6`), and individual + soup contexts restored raw bias after injected exceptions; fork save drains pending work and syncs FP32 owners before rank-0 serialization ([train_vos.py:10408, 10715, 11183, 11579](file:///home/catid/second/src/second_opt/vos/train_vos.py#L11183)).
- **`451868c` MXFP8 & NVFP4 Port:** Unmodified Triton CPU interpreter matched **`192/192`** finite representable MXFP8 cases across row/col modes, dtypes, FP8 formats, tails, and widths; `BHLD` passed at `L=17, 8200` in both layouts; empty outputs and E8M0 scale bounds passed; S15 ring rotation rejected NaN/Inf/negative pending amax; CPU ref GEMMs verified BHLD out-proj grad combos and S14 packed/separate fwd+bwd; S14 split passed 6 tail cases; source confirmed `PACK_MODE==0` owner rounding, `IS_WEIGHT`, `_GPU_SR_SEED_BUFS` & `_RING_CKPT_REPLAY`, and S2 `8/4` warps in both occupancy kwargs and cache key ([fp8_linear.py:318](file:///home/catid/second/src/second_opt/vos/fp8_linear.py#L318), [attention_3d.py:3254](file:///home/catid/second/src/second_opt/vos/attention_3d.py#L3254), [nvfp4_qkv.py:5711](file:///home/catid/second/src/second_opt/vos/nvfp4_qkv.py#L5711), [nvfp4_mlp.py:2267](file:///home/catid/second/src/second_opt/vos/nvfp4_mlp.py#L2267)).
- **Gen 12 Gate + Full CLI Dry-Run (`16/16` Commands Parsed):** `0` unknown args, `0` duplicate flags, disjoint `g12g_*` / `g12f_*` names, `train_manifest_v9_noleak.json`, `temporal_stride_prob=0.0`, `--save-checkpoint` on all 16, `z_loss=0.001, router_lr=0.002, bias_rate=0.01` on all 12 MoE arms, `save_fork_frac=0.55` on Full Arms `2–6` ([gen12_gmoe_gate.json](file:///home/catid/second/results_vos/specs/gen12_gmoe_gate.json), [gen12_gmoe_full.json](file:///home/catid/second/results_vos/specs/gen12_gmoe_full.json)).

| Arm | Effective Configuration | Gate WDs (`trunk/mlp/conv/exp`, `emb=0.018`) | Full WDs (`trunk/mlp/conv/exp`, `emb=0.025`) |
|---:|---|---|---|
| 0 | Dense base (`Opt B`) | `.0110 / .0389 / .0290 / —` | `.0066 / .0244 / .0170 / —` |
| 1 | Dense Pro6k (`Opt B`) | `.0110 / .0389 / .0290 / —` | `.0066 / .0244 / .0170 / —` |
| 2 | G12-A, `γ=8, w2_mult=4` | `.0129 / .0459 / .0342 / .0414` | `.0077 / .0282 / .0197 / .0255` |
| 3 | G12-A, `γ=16, w2_mult=2.1` | `.0129 / .0459 / .0342 / .0414` | `.0077 / .0282 / .0197 / .0255` |
| 4 | Gate: A `γ=4, w2=4` · Full: A `γ=8/4`, Pro6k, `lr=.035`, S1 mult `1.20` | `.0129 / .0459 / .0342 / .0414` | `.0088 / .0322 / .0226 / .0291` |
| 5 | G12-B (`2.74B`), `γ=8, w2_mult=4` | `.0139 / .0491 / .0366 / .0360` | `.0082 / .0302 / .0211 / .0218` |
| 6 | G12-A + Pro6k, `γ=8, w2_mult=4` | `.0129 / .0459 / .0342 / .0414` | `.0077 / .0282 / .0197 / .0255` |
| 7 | G12-A, `γ=8, w2_mult=4`, Gluon flag ON *(FC2 falls back — `[G12-P1-1]`)* | `.0125 / .0444 / .0331 / .0401` | `.0074 / .0272 / .0191 / .0246` |
