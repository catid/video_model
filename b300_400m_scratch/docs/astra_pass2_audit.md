# Pass-2 Blind Pre-Launch Verification Audit — Astra 6.2 (`gpt-6.2-astra`, `xhigh`)

- **Auditor:** `astra-bug-hunter` via `codex exec -m gpt-6.2-astra -c model_reasoning_effort="xhigh" --sandbox read-only --ephemeral` (422,892 tokens; 100% blind — zero `docs/carbon_*` reads; 100% CPU-only `CUDA_VISIBLE_DEVICES=""`; strictly read-only on `src/`, `scripts/`, `tests/`, `data/`, `results_vos/specs/`).
- **Independent Verification:** Every P1, P2, and P3 finding below was independently verified line-by-line against exact `file:line` in `/home/catid/second` (**0 false positives**).
- **Verification Scope & Caveats:** All runtime checks ran CPU-only (Triton kernel bodies executed in Triton's CPU interpreter; augmentation harness supplied CPU equivalents for CUDA libdevice intrinsics). Native `sm_103` code generation, register spills, hardware barriers, CUDA Graph replay, 8-rank NCCL execution, and realized wall-clock budgets remain GPU-only and are not measured here.

---

## 1. Executive Verdict

> **VERDICT: `NO-GO` (Fix P1 blockers first)**
> **Counts:** **`0` P0 · `4` P1 · `9` P2 · `3` P3**

### Launch-Readiness Summary
- **Core Blackwell AttnRes / NVFP4 / AMP / Prefetch Stack:** **CLEARED for launch** (with zero P0s!). All newly written Pass-2 `AttnRes` kernels (`K5a` 1-warp barrier-free, `K5b-pair` + `_TapeCommitFn` pairing guard, `K4 RECONSTRUCT_H` bit-identical to saved `h_save` & Wave-6 `x_sum`, `K1b`/`K2b`/`K2c`/`K4b`, strided `[B, L_tok, D]` spatial views), all 16 `_fast_triton_launch` cache keys (`[GB-P0-1]`), `NVFP4`/`MXFP8` `IS_WEIGHT` BF16 parity (`[GB-P1-5]`), `MemQualityHead` pure monotone attenuation, `T=16` `K>1` / stage-0 guards, and all `16/16` Gen 11 CLI commands (`0` unknown args, `0` duplicate flags, verified `train_manifest_v9_noleak.json`) passed CPU verification.
- **Why `NO-GO` (4 Verified P1s — 3 directly impact Gen 11 Gate/Full launch, 1 latent if `grad_checkpoint=True`):**
  1. **`[P2-P1-1]` (Direct Gen 11 Blocker):** Gate (`120s`) and Full (`600s`) specs share identical `run_name`s (`g11_1_...`..`g11_8_...`) under `run_vos_study.py`'s shared default `--output-dir`, and `--resume` does not check `generation`, `budget_seconds`, or recipe — Full with `--resume` will silently accept completed `120s` Gate runs as `600s` Full runs (and without `--resume` will overwrite Gate outputs)!
  2. **`[P2-P1-2]` (Gen 11 Attribution / Spec Blocker):** Arm 4 (`g11_4_slimb_ic2_occsweep_no_cp`) bundles **4 independent augmentation changes** (`copy_paste_prob: 0.35->0.0`, `occluder_sweep_prob: 0->0.25`, `camera_affine_prob: 0->0.35`, `aug_downscale_aa: false->true`), and Arms 2/3 bundle multiple recipe changes — preventing single-variable attribution unless split or explicitly re-scoped as multi-knob recipe arms.
  3. **`[P2-P1-3]` (Direct Gen 11 Arm 4 Bug):** `_plan_occ_sweep_kernel` checks pre-warp mask area + transformed **bounding-box** intersection rather than actual visible post-warp foreground pixels, accepting moving-occluder sweeps on clips with **zero** post-sweep target visibility (`0, 0, 0` on `T=8`; `0, 0, 0, 0, 0` on `T=16`).
  4. **`[P2-P1-4]` (Conditional P1 — `grad_checkpoint=True`):** Not triggered on the 16 supplied Gen 11 commands (`grad_checkpoint=False`), **but guaranteed silent gradient corruption if `grad_checkpoint=True` is enabled**: `_grad_ckpt_nvfp4_safe` restores the **pre-rotation** `amax_ring` while recomputation suppresses rotation (producing `4.0` vs `1.0` scale mismatch and `0.9801` vs `2.7868` wrong gradient), omits `_GPU_SR_SEED_BUFS` from its snapshot, and clobbers subsequent blocks' `_SR_STEP_COUNTER` on exit.
- **Fast Live P2 Polish (Optional 5-minute pre-launch fixes):** `[P2-P2-1]` (1-line `autocast(enabled=False)` in `AdjacentFrameCostVolume`, live on all 8 arms because `compile_conv_heads=True` compiles `adj_corr_in`/`mid_corr_block`) and `[P2-P2-2]` (recompute/copy `_C_FLAG_AA_DOWNSCALE` on Occ-v2 donor cutaway, live on Arm 4 with `B > 1`).

---

### Gate-B & Pass-1 Fix Verification Matrix

| Pass-1 Fix ID | Pass-2 Verification Status | Verified Details |
|---|---|---|
| `GB-P0-1` | **Cleared** *(audited Gen 11 signatures)* | Traced all 16 `_fast_triton_launch` sites in [attnres_triton.py](file:///home/catid/second/src/second_opt/vos/attnres_triton.py). Variable pointer dtypes and layout specializations are keyed; mixed BF16/FP32 and contiguous/prefix-strided probes produced zero cache-key collisions. Native cached C-launcher execution remains hardware-only. |
| `GB-P1-1`, `CARBON-GB-P1-5` | **Cleared** | `K>1` synthesis fails before dropping labels; native `T=16` adapter crop preserves `K`-object tensors and distractors; Stage-0 guards re-run after secondary prefetcher construction. |
| `GB-P1-2` | **Cleared** | Tap-0 backward uses exact saved pre-norm `h0` for `xhat0 = h0 * r0`. Both `K=1` and `K>1` gradient checks passed. |
| `GB-P1-3`, `CARBON-GB-P1-4` | **Cleared** *(tape cleanup)* | Selective and repeated backward cleared both deposit dicts (`p1_grads`, `precomputed_slot_bwd`). Separate aliased source-mutation hazard tracked in `[P2-P2-4]`. |
| `GB-P1-4`, `CARBON-GB-P1-2`, `GB-P2-8` | **Partial (`[P2-P1-4]`)** | Interpreted ring rotation advanced the GPU `int32` SR seed on consecutive calls, **but** non-reentrant `grad_checkpoint=True` replay fails with wrong delayed scale & un-snapshotted `_GPU_SR_SEED_BUFS` (`[P2-P1-4]`). |
| `GB-P1-5`, `GB-P2-1` | **Cleared** | Verified explicit `IS_WEIGHT` flag, packed-3 NVFP4 (`PACK_MODE==0`), packed-2 MXFP8, and CPU refs; weight-only BF16 conversion is properly gated. 4/4 CPU precision regression tests passed including RHT variants. |
| `GB-P1-6` | **Partial (`[P2-P2-7]`)** | Stage / `T` / MBS parsing and scalar overrides passed. Optional external calibration still probes `512` for `640` stages, ignores `spec.train_manifest`, and omits the 3 new aug knobs from cache keys (`[P2-P2-7]`; all Gen 11 arms use in-loop `self_calibrate_budget`). |
| `GB-P1-7`, `GB-P2-7` | **Cleared** | Interleaved `first_regs` slot rejected cleanly in `phase2_merge_mlp`; outer grad mode gates Wave-6 delayed-ring mutation. |
| `GB-P1-8`, `GB-P2-9` | **Partial (`[P2-P2-8]`)** | Synthetic loader/adapter state, MLP & QKV NVFP4 rings, GPU SR seed CPU save/restore, and S15 reset passed. Optional `_nvfp4_salience_wq_amax_ring` omitted from fork & reset (`[P2-P2-8]`). |
| `CARBON-GB-P1-1`, `CARBON-GB-P1-3` | **Cleared** | `'H'` block `_drop_path` receives `[B, L_tok, D]`; eager router `get_stats()` agrees on `mean_alpha`, `entropy`, and `n_sources` (including partial source). |
| `GB-P2-2` – `GB-P2-6` | **Partial (`[P2-P2-3,5]`, `[P2-P3-2]`)** | FP32 router params/grads preserved across `.bfloat16()` (meta transfer fails `[P2-P3-2]`); compiled FP64 readout, `s_max > 18` fallback, and prompt projection hook guard passed; PyTorch fallback BF16 boundary (`[P2-P2-3]`) and `nn.RMSNorm(eps=None)` / hooks / non-affine (`[P2-P2-5]`) remain. |
| `GB-P2-10`, `GB-P2-11`, `GB-P3-4` | **Partial (`[P2-P2-6,9]`)** | Trainer `resize_vos_batch_gpu` (`[train_vos.py](file:///home/catid/second/src/second_opt/vos/train_vos.py#L589-L592)`) passes rectangular input (`H // th, W // th`); separate augmentation resize helper still uses `h // th` for both axes (`[P2-P2-9]`). Equal-logit `2**24` gather/readout passes, but subsequent K3 merge loses `log(2)` (`[P2-P2-6]`). Partial host-stack rollback (`_ready_overflow`) preserves FIFO order. |
| `AMP-P1-1` – `AMP-P1-6` | **Cleared** | Softmax pooling, prototype/boundary math, prototype affinity, prefix refresh, memory pointer/write features, and PyTorch AttnRes cleared under CPU BF16 autocast. |
| `AMP-P2-1` – `AMP-P2-4` | **Cleared** *(named sites)* | Pointer/centroid math, correlation, target-slot seeding, correlation aux loss, and multi-object loss cleared. Separate compiled `AdjacentFrameCostVolume` matmul still downcasts (`[P2-P2-1]`). |

---

## 2. Verified Findings (Ordered P0 → P3)

### P0
None (`0`).

---

### P1

#### `[P2-P1-1]` Full (`600s`) Can Silently Accept Completed Gate (`120s`) Runs as Its Own (or Overwrite Them)
- **Locations:**
  - [run_vos_study.py](file:///home/catid/second/scripts/run_vos_study.py#L2198-L2215) (destination directory & `--resume` acceptance)
  - [run_vos_study.py](file:///home/catid/second/scripts/run_vos_study.py#L3222) (shared default `--output-dir`)
  - [gen11_attnres_power_aug_gate.json](file:///home/catid/second/results_vos/specs/gen11_attnres_power_aug_gate.json#L173-L327) & [gen11_attnres_power_aug_full.json](file:///home/catid/second/results_vos/specs/gen11_attnres_power_aug_full.json#L174-L332) (identical 8 `run_name`s)
- **Affected Gen 11 Arms / Trigger:** All 8 arms in both Gate and Full sweeps when invoked against the default (or shared) `--output-dir`.
- **Root Cause & Proof:**
  - Both Gate (`budget_seconds: 120.0`) and Full (`budget_seconds: 600.0`) specs declare the exact same 8 `run_name`s (`g11_1_slimb_ic2_ampfix_ctrl` through `g11_8_slimb_s8win2_attnres_full_dualtap`).
  - `VOSStudyRunner.execute_run` resolves `run_dir = self.output_dir / spec.run_name` without scoping by `generation` or `budget_seconds`.
  - Under `--resume`, `is_valid_completed_run(...)` checks only `expected_train_sha`, `expected_val_sha`, and completion — never `generation`, `budget_seconds`, or effective recipe.
  - **CPU Repro:** Given a completed 120s Gate summary in `output_dir / run_name`, executing the Full spec with `--resume` returned the Gate artifact verbatim with `phase="full"`, `train_wall_clock_s=120.0`, and launched **zero** training subprocesses. Without `--resume`, Full overwrites the Gate directories in place.
- **Minimal Recommended Fix:** Give Gate and Full distinct `run_name` prefixes/suffixes (e.g., `g11g_...` vs `g11f_...`) or distinct `--output-dir` roots, **and** validate `budget_seconds` + effective spec/generation hash inside `is_valid_completed_run` before accepting a `--resume` hit.

#### `[P2-P1-2]` Gen 11 Specs Bundle Multiple Independent Changes in Single Arms (Violates 1-Variable Attribution)
- **Locations:**
  - [gen11_attnres_power_aug_gate.json](file:///home/catid/second/results_vos/specs/gen11_attnres_power_aug_gate.json#L193-L342)
  - [gen11_attnres_power_aug_full.json](file:///home/catid/second/results_vos/specs/gen11_attnres_power_aug_full.json#L194-L349)
- **Affected Gen 11 Arms / Trigger:** Arm 4 (`g11_4_slimb_ic2_occsweep_no_cp`), Arms 2 & 3 (`dynmbs_optA` / `dynmbs_optB`), and cross-arm architecture comparisons (Arms 5–8) in both Gate and Full.
- **Root Cause & Proof:**
  - **Arm 1 → Arm 4** changes **four independent augmentation knobs simultaneously**: `copy_paste_prob: 0.35 → 0.0`, `occluder_sweep_prob: 0.0 → 0.25`, `camera_affine_prob: 0.0 → 0.35`, and `aug_downscale_aa: false → true`. Despite being named `occsweep_no_cp`, any J&F delta on Arm 4 cannot distinguish whether removing copy-paste, adding moving-occluder sweep, adding camera affine, or enabling downscale AA drove the gain or regression.
  - **Arm 1 → Arms 2 & 3** jointly vary `prog_res_mbs`, `prog_res_stages`, `warmup_frac` (`0.08 → 0.05`), `prog_res_lr_mults`, and Horizon-Law weight decays (and Arm 3 additionally changes base `lr`, `aux_lr`, `mlp_lr`, `aux_conv_lr`, `ema_update_every: 4 → 2`, `refresh_freq: 24 → 20`, and `okls_rf_anneal`).
  - **Arms 5 & 6** (`attnres_n4`, `attnres_full_dualtap`) drop `ic2` + `unc_weight`/`pass1_aux_weight` and shift WD relative to Arm 1 (so Arm 5 vs Arm 6 isolates `N=4` vs `Full DualTap` without `IC2`, and Arm 1 vs Arm 7 isolates `Full DualTap` on `IC2` modulo small Horizon-Law WD shifts, but Arms 5/6 have no non-IC2 baseline arm in the sweep).
- **Minimal Recommended Fix:** For true single-variable attribution, isolate each new augmentation (or keep `camera_affine_prob`/`aug_downscale_aa` fixed when testing `occsweep_no_cp`). If Arms 2, 3, and 4 are intentionally multi-knob recipe bundles, document and label them explicitly as bundled recipes (e.g., `g11_4_slimb_ic2_pro6k_aug_bundle`) before launching so post-hoc analysis does not misattribute results.

#### `[P2-P1-3]` Moving-Occluder Sweep Planner Accepts Clips with Zero Post-Sweep Target Visibility
- **Locations:**
  - [vos_aug_triton.py](file:///home/catid/second/src/second_opt/vos/vos_aug_triton.py#L1304-L1331) (`_plan_occ_sweep_kernel` post-sweep reappearance check)
  - [vos_aug_triton.py](file:///home/catid/second/src/second_opt/vos/vos_aug_triton.py#L2839-L2846) (final pixel-count presence calculation)
- **Affected Gen 11 Arms / Trigger:** Arm 4 (`occluder_sweep_prob = 0.25`) in both Gate and Full whenever a non-convex / disconnected mask under scale-jitter / zoom has its transformed bounding box intersect the viewport while all actual foreground pixels fall outside the crop (or are subsequently occluded by overlays).
- **Root Cause & Proof:**
  - At [vos_aug_triton.py:1308-1322](file:///home/catid/second/src/second_opt/vos/vos_aug_triton.py#L1308-L1322), `_plan_occ_sweep_kernel` checks two proxy conditions for post-sweep frames `tt > t_e_c`: (1) pre-warp source mask area `a_tt >= min_reapp_src` from `stats_i_ptr`, and (2) intersection of the forward-transformed **axis-aligned bounding box** (`_fwd_transform_bbox_dev`) with the output viewport (`fov_r` and width/height `>= 2.0`).
  - Because an axis-aligned bounding box of a disconnected or corner-spanning mask can intersect the viewport even when zero foreground pixels lie inside the output crop, `is_vw` evaluates `True` and schedules the moving-occluder sweep on frames where the target never actually reappears afterward!
  - **CPU Repro:** Executed the full CPU-interpreted Triton augmentation pipeline on a `64×64` clip with `256` target pixels at frame 0 and `1.6×` zoom:

    | `T` | Frames Flagged for Sweep | Final Visible Target Pixels in Every Post-Sweep Frame |
    |---:|---|---|
    | `8` | `2–4` | `0, 0, 0` |
    | `16` | `7–10` | `0, 0, 0, 0, 0` |

    Final `present` at `L2844-2845` correctly became `False` on every post-sweep frame, confirming the clip became an unrecoverable disappearance rather than a sweep-and-reappear example.
- **Minimal Recommended Fix:** Verify sufficient actual visible post-warp (and post-overlay) target pixel coverage in at least one valid frame `tt > chosen_te` before accepting/committing the sweep (e.g., via a cheap post-warp pixel-count check or tighter in-viewport visibility test).

#### `[P2-P1-4]` NVFP4 `grad_checkpoint=True` Recomputation Uses Wrong Delayed Scale, Un-Snapshotted GPU SR Seed, and Clobbers `_SR_STEP_COUNTER`
- **Locations:**
  - [models.py](file:///home/catid/second/src/second_opt/vos/models.py#L7919-L7956) (`_grad_ckpt_nvfp4_safe`)
  - [nvfp4_mlp.py](file:///home/catid/second/src/second_opt/vos/nvfp4_mlp.py#L2653-L2654) (rotation skipped when `_is_checkpoint_recomputing()`)
  - [nvfp4_mlp.py](file:///home/catid/second/src/second_opt/vos/nvfp4_mlp.py#L840-L841) & [nvfp4_qkv.py](file:///home/catid/second/src/second_opt/vos/nvfp4_qkv.py#L739-L743) (GPU `int32` SR seed reads)
- **Affected Gen 11 Arms / Trigger:** Any run with `grad_checkpoint=True` and warm NVFP4 delayed-amax rings. *(All 16 supplied Gen 11 specs currently run with `grad_checkpoint=False`, so this does **not** trigger unless gradient checkpointing is enabled, e.g., as an OOM mitigation for `mbs=16/8`.)*
- **Root Cause & Proof:**
  1. **Scale mismatch (`4×` error in repro):** On forward (`calls == 0`), `_grad_ckpt_nvfp4_safe` snapshots `state["pre"] = _snap()` **before** `_nvfp4_rotate_amax_ring_v1(amax_ring)` runs inside `fn(*xs)`. Forward rotates the ring (moving pending amax into slot 4) and quantizes using the **post-rotation** amax. During backward recomputation (`calls == 1`), `_restore(state["pre"])` overwrites `amax_ring` back to the **pre-rotation** state, while `nvfp4_mlp.py:2653` skips rotation because `_is_checkpoint_recomputing()` is `True`. Recomputation therefore reads the stale pre-rotation slot 4!
  2. **Missing GPU SR seed snapshot:** `_snap()` saves only host `_SR_STEP_COUNTER`, completely omitting `_GPU_SR_SEED_BUFS` which the Triton MLP/QKV quantizers actually read when `USE_GPU_SEED=True` (`nvfp4_mlp.py:841`, `nvfp4_qkv.py:740`).
  3. **Counter clobbering on exit:** `finally: _restore(state["post"])` restores `_SR_STEP_COUNTER` to its value right after this block's forward, erasing counter advances made by later blocks during forward/backward.
  - **CPU Repro:** Running the actual CPU delayed quantizer with an `[8, 6]` `int32` ring (`current amax = 1.0`, `pending amax = 4.0`) yielded effective scale **`4.0` in forward** vs **`1.0` in recompute**; for `sin(0.2 * scale)`, backward returned **`0.9800666`** instead of **`2.7868268`**.
- **Minimal Recommended Fix:** Capture the post-rotation effective per-call `amax_ring` state and `_GPU_SR_SEED_BUFS` snapshot (or let forward record the exact post-rotation active slots + GPU seed for recompute replay), and on recompute `finally:` restore the live state captured upon **entry** to recomputation rather than `state["post"]`.

---

### P2

| ID | Location | Affected Path, Root Cause & Verified CPU Proof | Minimal Recommended Fix |
|---|---|---|---|
| **`[P2-P2-1]`** *(Live on all 8 Gen 11 arms)* | [models.py:17161](file:///home/catid/second/src/second_opt/vos/models.py#L17161) · [regional_compile.py:60-61](file:///home/catid/second/src/second_opt/vos/regional_compile.py#L60-L61) | All Gen 11 arms set `compile_conv_heads=True`, which compiles `adj_corr_in` and `mid_corr_block`. Inside `AdjacentFrameCostVolume.forward`, `torch.compiler.is_compiling()` forces the PyTorch fallback (`L17158-17165`), where `torch.matmul(attn_adj, grid)` (`[1,2,12,12,49] @ [49,2]`, both FP32) runs without `autocast(enabled=False)` and is auto-downcast to BF16. Holding cost volume and final BF16 output fixed, disabling autocast for that single matmul changed **200/576** motion components (max **`0.00390625`**). | Wrap `L17158-17165` in `with torch.amp.autocast(device_type=phi.device.type, enabled=False):` while keeping the final `.to(dtype=dtype)` cast. |
| **`[P2-P2-2]`** *(Live on Arm 4, `B > 1`)* | [vos_aug_triton.py:1131-1150](file:///home/catid/second/src/second_opt/vos/vos_aug_triton.py#L1131-L1150) · [vos_aug_triton.py:1774-1784](file:///home/catid/second/src/second_opt/vos/vos_aug_triton.py#L1774-L1784) | `_C_FLAG_AA_DOWNSCALE` is set from recipient `b`'s `m_base` (`L1136`). During Occ-v2 donor cutaway (`L1774-1784`), `m_eff` is replaced by `donor_b`'s transform while `flags_ptr` keeps recipient `b`'s stale `fl_cur` AA bit (`fl_cur \| _C_FLAG_ZERO_MASKS`). End-to-end CPU run produced final `J_step = [1.4285715, 1.0]` with inverted AA bits `[off, on]`; fixing the bits changed normalized frame RGB by up to **`1.3027`** and **`1.6171`**. | Recompute `_C_FLAG_AA_DOWNSCALE` from final `m_eff` (or copy `donor_b`'s AA bit when adopting `donor_b`'s transform). |
| **`[P2-P2-3]`** | [models.py:8133](file:///home/catid/second/src/second_opt/vos/models.py#L8133) · [models.py:8166-8183](file:///home/catid/second/src/second_opt/vos/models.py#L8166-L8183) | PyTorch AttnRes fallback (and parity oracle) keeps Phase-1 `h1` in FP32 and blends it directly in Phase 2, whereas Triton K2 stores `h1` in activation dtype (BF16). An FP32 `partial` also bypasses the activation cast. With BF16 sources (`B=2, L=3, D=64, K=2`), **128/384** normalized outputs differed vs Triton K2/K3 (max **`0.015625`**). | Round `h1` (and `partial` when `out_dtype` is low-precision) at the exact same dtype boundary as Triton K2/K3 before FP32 accumulation. |
| **`[P2-P2-4]`** | [attnres_triton.py:3926-3930](file:///home/catid/second/src/second_opt/vos/attnres_triton.py#L3926-L3930) · [attnres_triton.py:3966](file:///home/catid/second/src/second_opt/vos/attnres_triton.py#L3966) | `_TapeCommitFn.forward` uses `allow_alias=True` and appends `b_k.detach()` to `tape.sources` without a saved-tensor version check. Mutating `x` in-place after eager `commit(x, None)` silently alters backward gradients (`dq` changed `3×`: `[0.3651..1.4606] → [1.0954..4.3818]` after `x.mul_(3)` on a retained `K=1` graph). No such in-place mutation exists in the supplied Gen 11 model path. | Record/verify `a_in._version` before tape consumers read `b_k` (raising the standard in-place modification error), or clone when mutation must be tolerated. |
| **`[P2-P2-5]`** | [attnres_triton.py:5371-5378](file:///home/catid/second/src/second_opt/vos/attnres_triton.py#L5371-L5378) · [models.py:8215-8230](file:///home/catid/second/src/second_opt/vos/models.py#L8215-L8230) | Both sessions replace `nn.RMSNorm(eps=None)` with `1e-6` instead of `torch.finfo(x.dtype).eps` (yielding **`0.7071068`** vs PyTorch **`0.9452449`** on four FP32 `0.001` values). In `_PyTorchAttnResSession.phase2_merge_mlp`, backward hooks are not checked (`0` invocations) and non-affine `norm2.weight is None` skips normalization entirely (returning **`0.001`**). Gen 11 uses explicit `eps=1e-6` affine `RMSNorm` with no hooks. | Fall back to `norm2(h_raw)` whenever `norm2.eps is None`, `norm2.weight is None`, or any forward/backward hooks are registered; share one guard helper across both sessions. |
| **`[P2-P2-6]`** | [attnres_triton.py:581](file:///home/catid/second/src/second_opt/vos/attnres_triton.py#L581) · [attnres_triton.py:838](file:///home/catid/second/src/second_opt/vos/attnres_triton.py#L838) | For two large equal logits `2**24`, K2 computes correct weights `[0.5, 0.5]`, but FP32 `L_val = m_max + log(2)` rounds back to `2**24` (ULP = 2). K3 then computes `delta = 2**24 - 2**24 = 0`, assigning weight `0.5` (instead of `1/3`) to an equal third source (CPU merge: **`[16, 32]`** vs exact joint-softmax **`[10.6667, 32]`**). | Carry `(m_max, log_se)` separately and compute K3 `delta = (s_p - m_max) - log_se`. |
| **`[P2-P2-7]`** | [run_vos_study.py:2047](file:///home/catid/second/scripts/run_vos_study.py#L2047) · [run_vos_study.py:1906](file:///home/catid/second/scripts/run_vos_study.py#L1906) · [run_vos_study.py:1960](file:///home/catid/second/scripts/run_vos_study.py#L1960) · [run_vos_study.py:1703-1707](file:///home/catid/second/scripts/run_vos_study.py#L1703-L1707) | In optional external calibration (unused by Gen 11 because all arms set `self_calibrate_budget > 0`): (1) `stage1_size = None if int(hw) >= 512` makes a `640:16:1.0` stage probe **`512:16:1.0`** while recording it under **`hw_640_t16_mbs4_ms`**; (2) probe uses `self.pinned["train_manifest"]` ignoring `spec.train_manifest`; (3) calibration cache key omits `occluder_sweep_prob`, `camera_affine_prob`, and `aug_downscale_aa`. | Pass `hw` explicitly (`stage1_size=int(hw)` whenever `hw != 512`), honor `spec.train_manifest` in probe commands, and include the 3 new aug knobs in calibration cache keys. |
| **`[P2-P2-8]`** | [models.py:8964-8967](file:///home/catid/second/src/second_opt/vos/models.py#L8964-L8967) · [train_vos.py:1831,1884](file:///home/catid/second/src/second_opt/vos/train_vos.py#L1831-L1884) · [nvfp4_mlp.py:193](file:///home/catid/second/src/second_opt/vos/nvfp4_mlp.py#L193) | Salience-TopK delayed NVFP4 Q projection creates `_nvfp4_salience_wq_amax_ring`, but fork save/load (`train_vos.py:1831, 1884`) and `reset_nvfp4_amax_rings` (`nvfp4_mlp.py:193`) enumerate only `("_nvfp4_amax_ring", "_nvfp4_qkv_amax_ring")`. CPU check: export omitted it, and `reset_nvfp4_amax_rings` returned `1` leaving the salience ring at **`77`**. Gen 11 uses `--nvfp4-qkv-hybrid-hg-only`, excluding this attention Q path. | Add `"_nvfp4_salience_wq_amax_ring"` to shared save, restore (materializing lazy buffers if absent), and reset ring enumeration. |
| **`[P2-P2-9]`** | [data.py:1258-1296](file:///home/catid/second/src/second_opt/vos/data.py#L1258-L1296) | Eager pre-aug resize helper (`_resize_vos_pre_aug`) uses scalar `k = h // th` on both axes when `h % th == 0 and w % th == 0`, crashing on rectangular inputs (`[1, 2, 8, 12, 3]` -> `th=4` raised `shape '[1, 2, 1, 4, 4]' is invalid for input of size 48`). Trainer helper [train_vos.py:590](file:///home/catid/second/src/second_opt/vos/train_vos.py#L590) correctly uses `kh, kw = H // th, W // th`. | Use `(h // th, w // th)` for `kernel_size` and `stride` in target, ignore, and distractor pooling in [data.py:1258-1296](file:///home/catid/second/src/second_opt/vos/data.py#L1258-L1296). |

---

### P3

| ID | Location | Trigger & Verified CPU Proof | Minimal Recommended Fix |
|---|---|---|---|
| **`[P2-P3-1]`** | [attnres_triton.py:1337-1340](file:///home/catid/second/src/second_opt/vos/attnres_triton.py#L1337-L1340) · [attnres_triton.py:1428-1431](file:///home/catid/second/src/second_opt/vos/attnres_triton.py#L1428-L1431) | Both `K5b` and `K5b-pair` narrow `m_offs` to `int32` and compute `b_m * (R_prefix + L_tok) + R_prefix + l_m` in `int32` before casting to `int64`. For `m=32768, L=1, R=65535`, arithmetic wraps to **`-2147418113`** instead of `2147549183`. Well above Gen 11 dimensions. | Compute `b_m`, `l_m`, and `reg_row` directly in `tl.int64`. |
| **`[P2-P3-2]`** | [models.py:8470-8471](file:///home/catid/second/src/second_opt/vos/models.py#L8470-L8471) | `AttnResRouter(...).to("meta")` raises `variable.set_data(tensor) ... incompatible tensor type` at the explicit `is_meta` branch (`self.queries.data = torch.empty(..., device="meta")`). Ordinary CPU `.bfloat16()` preserves FP32 queries & grads cleanly. | Replace the parameter (or use PyTorch's `_apply` swap semantics) across meta-device transitions, then call `self._retag_params()`. |
| **`[P2-P3-3]`** | [data.py:1415](file:///home/catid/second/src/second_opt/vos/data.py#L1415) | Eager `gpu_vos_augment` checks `probs_tensor.numel() >= _AUG_PROB_TENSOR_LEN` (now `32`) before reading B1 slots `19..21`, ignoring them in legacy 24-element buffers (CPU repro with host B1 enabled & zeroed buffer slots gave max normalized RGB diff **`4.18962`**). Fused Triton legacy-24 path passed cleanly. | Gate B1 slots `19..21` on `probs_tensor.numel() >= 22` independently of the 32-element Pro6k extension. |

---

## 3. Checked & Cleared

- **Pass-2 `AttnRes` Kernels (`K5a` 1-warp barrier-free, `K5b-pair`, Tape Pairing Guard):**
  - All `72` `(K, S_Q)` combinations (`K=1..18, S_Q=1..4`) passed at `D=64` (max FP32 error **`1.20e-6`**), plus `K5a` checks at `D=192, 1664`, `M=1, 576`, inactive gradients, register prefixes, and mixed spatial layouts ([attnres_triton.py:2364](file:///home/catid/second/src/second_opt/vos/attnres_triton.py#L2364)).
  - `K5b-pair` source gradients matched FP32 reference within **`9.54e-7`**. End-to-end `retain_graph=True` and selective `autograd.grad` exercised actual pairing at `K=2, 3`, skipped pairing at `K=1`, and matched within **`1.5e-5`** including query gradients ([attnres_triton.py:4023](file:///home/catid/second/src/second_opt/vos/attnres_triton.py#L4023)).
- **`K1`/`K1b`, `K2`/`K2b`/`K2c`, `K3`/`K4` (`RECONSTRUCT_H`), `K4b`, Wave-6, Strided Views:**
  - Verified prefix-strided `[B, L_tok, D]` addressing (`SUPPORTS_STRIDED_SPATIAL_VIEW`), alignment/dtype cache keys across all 16 `_fast_triton_launch` call sites, and fallback flattening ([attnres_triton.py:222](file:///home/catid/second/src/second_opt/vos/attnres_triton.py#L222)).
  - At `D=64, 192, 1664` with `R_prefix=2`, all 6 `K4` backward outputs were **bit-identical** with `RECONSTRUCT_H` vs saved BF16 activations for both ordinary RMSNorm and Wave-6 interleaved `x_sum` ([attnres_triton.py:992](file:///home/catid/second/src/second_opt/vos/attnres_triton.py#L992), [attnres_triton.py:4872](file:///home/catid/second/src/second_opt/vos/attnres_triton.py#L4872)). Compiled FP64 readout passed.
- **`MemQualityHead` Pure Monotone Attenuation:**
  - `write_scale` stays strictly in `[0.2, 1.0]` and equals `1.0` at init; `q_score < 1` has live gradient at `0` and leaky STE below `0` while unsaturated; `q_score == 1` has zero write-scale gradient; `eff_thresh` is detached and starts at `0` ([hier_rec_mem_triton.py:2419](file:///home/catid/second/src/second_opt/vos/hier_rec_mem_triton.py#L2419)).
- **Pro6k Fused Triton Augmentations (Cleared Invariants):**
  - Sweep-off and legacy-24 runs matched identically on RGB & target masks; enabled sweep preserves frame 0 and produces zero RGB diff on void pixels; `K=1` matches padded `K=3` for RGB and original target; sweep takes precedence over ordinary/B1 occlusion, composites after paste, clears covered target/distractor bits, uses 1.5px rim + translated texture coords, and derives `present` from final pixel counts ([vos_aug_triton.py:2596](file:///home/catid/second/src/second_opt/vos/vos_aug_triton.py#L2596)).
  - Camera affine preserves frame 0, excludes B1, and composes its quadratic trajectory with base affine after temporal ordering ([vos_aug_triton.py:744](file:///home/catid/second/src/second_opt/vos/vos_aug_triton.py#L744)).
  - Downscale AA uses 4 quarter-pixel offsets with per-sample padding and preserves exact RGB identity at unit stride ([vos_aug_triton.py:2187](file:///home/catid/second/src/second_opt/vos/vos_aug_triton.py#L2187)).
- **Prefetch Overflow Rollback & Cooldown Propagation:**
  - Partial 2-slot pull returned `None`, preserved `[101]` in `_ready_overflow`, then returned `[101, 202]` FIFO with empty overflow; raw host slots survive logical MBS changes across `flush_gpu_queue()`, and `close()` clears them ([data.py:4445](file:///home/catid/second/src/second_opt/vos/data.py#L4445)).
  - `occluder_sweep_prob` and `camera_affine_prob` propagate cleanly to main, mono, and real-T16 prefetchers and decay from progress `0.65` to `0.90`; `aug_downscale_aa` stays a configured boolean; Arm 4 disables ordinary `copy_paste` while keeping B1 distractor paste ([data.py:4255](file:///home/catid/second/src/second_opt/vos/data.py#L4255), [train_vos.py:10644](file:///home/catid/second/src/second_opt/vos/train_vos.py#L10644)).
- **Gen 11 CLI Dry-Run & Effective Settings (`16/16` Commands Parsed):**
  - `0` unknown args, `0` duplicate flags, all presets valid, manifest resolves to `train_manifest_v9_noleak.json`, all arms use `T=8` and `temporal_stride_prob=0.0`.
  - Initial budgeted steps: `774` (Gate) / `3871` (Full). Control warmup: `62` / `310` (`0.08`); dynamic-MBS Arms 2 & 3 warmup: `39` / `194` (`0.05`).

| Recipe | MBS (`256/384/512`) | Stage Fractions | Stage LR Mults | OKLS Refresh (`0/.40/.70`) | EMA Cadence |
|---|---|---|---|---|---:|
| Arms 1, 4–8 | `4 / 4 / 4` | `.15 / .35 / .50` | `1.00 / 1.00 / 1.00` | `24 / 32 / 48` | `4` |
| Arm 2 (Opt A) | `16 / 8 / 4` | `.07 / .20 / .73` | `1.50 / 1.30 / 1.00` | `24 / 32 / 48` | `4` |
| Arm 3 (Opt B) | `16 / 8 / 8` | `.10 / .25 / .65` | `1.15 / 1.00 / 1.00` | `20 / 28 / 40` | `2` |

| Arm | Gate WD (`attn / mlp / conv`) | Full WD (`attn / mlp / conv`) | Gate / Full Embed WD | Gate / Full Fork Frac |
|---:|---|---|---:|---:|
| 1 | `.0091 / .0321 / .0239` | `.0051 / .0186 / .0130` | `.018 / .026` | `0 / 0` |
| 2 | `.0090 / .0319 / .0237` | `.0050 / .0185 / .0130` | `.018 / .026` | `0 / .55` |
| 3 | `.0112 / .0396 / .0295` | `.0066 / .0242 / .0170` | `.018 / .025` | `0 / 0` |
| 4 | `.0091 / .0321 / .0239` | `.0051 / .0186 / .0130` | `.018 / .026` | `0 / 0` |
| 5 | `.0084 / .0297 / .0221` | `.0047 / .0172 / .0121` | `.018 / .027` | `0 / 0` |
| 6 | `.0086 / .0303 / .0226` | `.0048 / .0176 / .0123` | `.018 / .027` | `0 / 0` |
| 7 | `.0093 / .0330 / .0246` | `.0052 / .0192 / .0134` | `.018 / .026` | `0 / .55` |
| 8 | `.0090 / .0319 / .0238` | `.0051 / .0186 / .0130` | `.018 / .026` | `0 / .55` |
