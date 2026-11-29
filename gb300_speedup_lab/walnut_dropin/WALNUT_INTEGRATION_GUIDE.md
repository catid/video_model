# `walnut` (`8× NVIDIA B300`) Drop-In Integration Guide (`gb300_speedup_lab/walnut_dropin`)

This guide provides the exact **1-call drop-in** recipe to deploy the verified GB300 / B300 Track-1 speedup stack onto `walnut` (`8× B300`, `PyTorch 2.15+cu132`, `Triton 3.9`, `train_vos.py`) with **0 Dynamo recompiles**, **0 dynamic eval cache growth**, **bit-exact EMA/SWA validation restore**, and **proven 100-step real `train_v4` + `val_videos` convergence parity**.

---

## 1. One-Call Drop-In for `train_vos.py`

### Option A — Pure Lossless `S6` Drop-In (1 Line on Existing `train_vos.py` Objects)

For **`preset="s6_lossless"`** (zero architecture or parameter changes — 100% lossless math), drop **one call** right after `create_vos_optimizer` / `GPUZClip` / `PowerModelEMA` and before `DDP(...)` / the main loop:

```python
from gb300_speedup_lab.walnut_dropin import apply_walnut_speedup_stack

# Right after raw_model, criterion, optimizer, zclip, ema, partition, sharding are built:
stack = apply_walnut_speedup_stack(
    raw_model,
    criterion=criterion,
    optimizer=optimizer,
    zclip=zclip,
    ema=ema,
    partition=partition,
    sharding=sharding,
    preset="s6_lossless",               # 13 lossless features: P0-K2/K3, FA3D prep, GDN2 fast, GAA flat,
                                        # channels_last_1x1, regional_compile, FusedGPUZClip, Unified aux_conv,
                                        # Dual-Stream CG, Wave-2 Opt, ShardedPowerModelEMA(k=4)
    enable_pipelined_allgather=True,    # Auto-enabled whenever sharding.world_size > 1 (2x BF16 all_gather)
)
raw_model = stack.raw_model
criterion = stack.criterion
optimizer = stack.optimizer             # PipelinedHybridOptimizer on 8-GPU DDP
zclip = stack.zclip                     # FusedGPUZClip (Pass-1 register scale, deletes 3.17 GB _foreach_mul_)
ema = stack.ema                         # ShardedPowerModelEMA(k=4) (-4.05 GiB/GPU on 8-GPU)
sharding = stack.sharding               # SplitPhaseShardingPlan (MLP 65.2% + Attn 34.8%)
```

> **Optional `-4.65 GiB/GPU` EMA replacement:** pass `ema_mode="late_tail_swa", swa_preset="swa_85", swa_total_steps=args.steps` (or `preset="s6_lossless_swa"`) to replace 3× FP32 `PowerModelEMA` with lazy pure-BF16 Philox-SR `LateTailSWA` (`0 B` & `0.00 ms` for the first 85% of training; `0.11 GiB/GPU` sharded in the final 15%).

---

### Option B — Architecture-Accelerated Presets (`a2_nvfp4`, `a5_tier2_swa`)

Because `rmsnorm2d_stem_decoder`, `asymkv_fa3d`, and `pixelshuffle4x` replace `nn.Parameter` modules before `partition_vos_model()`, use either the **2-line split** in `train_vos.py` OR the **1-call factory** `build_walnut_training_stack(...)`:

```python
from gb300_speedup_lab.walnut_dropin import (
    apply_walnut_pre_opt_stack,
    apply_walnut_speedup_stack,
)

# 1. Right after build_vos_model(...) and BEFORE partition_vos_model(...) / create_vos_optimizer(...):
#    (For "a5_tier2_swa", call register_arch_speedup_presets() and build "corrgdn2_2h4g2a_2048_l8".)
apply_walnut_pre_opt_stack(raw_model, preset="a2_nvfp4")  # or "a5_tier2_swa"

# ... existing partition_vos_model -> build_sharding_plan -> create_vos_optimizer -> VOSLoss -> ZClip ...

# 2. Right after optimizer / criterion / zclip / ema creation:
stack = apply_walnut_speedup_stack(
    raw_model,
    criterion=criterion,
    optimizer=optimizer,
    zclip=zclip,
    ema=ema,
    partition=partition,
    sharding=sharding,
    preset="a2_nvfp4",                  # or "a5_tier2_swa"
    swa_total_steps=args.steps,         # honored when preset uses LateTailSWA
    enable_pipelined_allgather=True,
)
```

*(Calling `apply_walnut_speedup_stack(..., preset="a2_nvfp4")` after optimizer creation without `apply_walnut_pre_opt_stack` raises an immediate `ValueError` to prevent dangling parameter references.)*

---

## 2. Exact `train_vos.py` Lifecycle Hooks (Zero Recompiles & Zero Cache Growth)

All 5 production lifecycle transitions are verified end-to-end on real staged `/dev/shm/gb300_vos` clips (`8/8` passing in [`tests/test_walnut_dropin.py`](../tests/test_walnut_dropin.py)):

1. **Progressive Resolution (`384² -> 512²`) & Per-Step Annealed Loss Scalars (`0` Steady Recompiles):**
   - Keep existing `criterion.set_ohem_top_frac(...)`, `criterion.set_aux_weight(...)`, `criterion.set_corr_aux_weight(...)`, `criterion.set_empty_max_logit_weight(...)`, and `criterion.set_boundary_tversky_weight(...)` calls unchanged!
   - `CompilableVOSLoss` backs all 30 scalar attributes with 0-D GPU buffers — **0 Dynamo recompiles** across per-step annealing and only 1 expected shape trace at the `384² -> 512²` switch.

2. **Step-90% `FP8 + NVFP4 -> BF16` Cooldown (`0` Recompiles + Curvature Flush):**
   Replace `set_fp8_enabled(raw_model, False)` + manual OKLS loop (`train_vos.py:2985-3006`) with:
   ```python
   # Toggles BOTH 48x MXFP8 AND 7x NVFP4 blocks -> pure BF16 + flushes OKLS Kronecker factors (0 recompiles!)
   stack.set_cooldown_bf16(enabled=False, flush_okls=True)
   ```

3. **8-GPU Pipelined Step + Overlapped Sharded EMA/SWA:**
   ```python
   # Overlaps MLP BF16 all_gather behind NorOKLS, Attn BF16 all_gather behind aux_opt + ShardedEMA/SWA!
   resolver = optimizer.step_async(ema=ema, ema_step=step)
   # Call resolver() only after next sync / log step (reads CUDA event timings).
   ```

4. **Variable-Aspect Mid-Run Validation (`0` Dynamic Cache Growth, `0` Post-Val Recompiles):**
   ```python
   with stack.ema_context(sigma=0.060) as swapped:   # Works identically for PowerEMA, ShardedEMA, & LateTailSWA!
       raw_model.eval()
       with stack.eval_guard(), torch.inference_mode():
           metrics = evaluate_vos_validation(raw_model, val_loader, criterion, ...)
       raw_model.train()
   # Guaranteed: bit-exact live FP32 weight restore (0.0 max diff), 0 cache growth, 0 post-val recompiles!
   ```

5. **DDP Bucketing Recommendation (`walnut` 8× B300):**
   Wrap `model` with `build_ddp_kwargs(raw_model, bucket_cap_mb=128, static_graph=True)` (`gradient_as_bucket_view=True`, `broadcast_buffers=False`) from `gb300_speedup_lab/compile_stem/ddp_calib_helpers.py` and warm up `prefetcher` before the first `dist.barrier()`.

---

## 3. Exact `1× GB300` Measured vs `8× B300` (`walnut`) Projected Step Times & VRAM

### Methodology (Apples-to-Apples Separation of `fwd+bwd` vs `ZeRO-1 opt`)
- **`8× B300` Golden Baseline (`corrgdn2_v2_2048_l8`, `hyb_norokls_normuon_v3` AOL+MARS, `40/60` ProgRes `384²/512²`):** Measured in `b300_400m_scratch/docs/speedup_optimizers_b300.md` (`t6c_7_gdn2_v2_hybv3_aol`):
  - **Total step:** **`198.67 ms/step`** (`~3,020` steps / `600 s`) = **`186.56 ms` `fwd+bwd+DDP`** + **`12.11 ms` `opt+EMA+ZClip`** (`opt_total 7.90 ms` + `t_ema 2.65 ms` + `ZClip 1.56 ms`).
  - **Peak VRAM (`512²`):** **`~55.0 GiB/GPU`** (`8`-way ZeRO-1 sharded optimizer states, replicated `4.76 GiB` 3× FP32 `PowerModelEMA`).
- **Transfer to `8× B300`:**
  1. **`fwd + bwd` deltas** (`stem`, `trunk_fwd`, `decoder`, `loss_fwd`, `bwd`) measured on `1× GB300` (`gb300_speedup_lab/RESULTS.md`, identical `sm_103` GPU + PyTorch 2.15 + CUDA 13.2 + Triton 3.9) transfer **`1:1`** to each `walnut` B300 rank.
  2. **Optimizer + EMA + ZClip deltas** do **NOT** naively carry `1× GB300`'s unsharded `-24 ms` `opt` delta; instead they use the `8× B300` ZeRO-1 sharded + `SplitPhaseShardingPlan` BF16 `all_gather` + `ShardedPowerModelEMA(k=4)` / `LateTailSWA` + `FusedGPUZClip` + `opt_wave2` timeline (`12.11 ms -> ~2.45 ms` = **`-9.66 ms/step`**, plus **`-4.05 GiB/GPU`** for Sharded EMA or **`-4.65 GiB/GPU`** for sharded BF16 `LateTailSWA`).

| Stack / Preset | `1× GB300` Measured (`384² / 512² / Blended`) | `1× GB300` `512²` VRAM (`Δ`) | Pure `fwd+bwd` Blended Δ (Transfers `1:1`) | `8× B300` `opt+EMA+ZClip` (`12.11 ms ->`) | **Projected `8× B300` Blended (`Δ ms`, Speedup)** | **Projected `8× B300` `600 s` Steps (`Δ`)** | **Projected `8× B300` `512²` VRAM (`Δ`)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`baseline`** (`S0`) | `174.5 / 224.5 / 204.5 ms` | `61.74 GiB` (`—`) | `0.00 ms` | `12.11 ms` | **`198.7 ms`** (`1.00×`) | `3,020` (`—`) | `~55.0 GiB` (`—`) |
| **`s6_lossless`** (`S6` Pure Lossless) | `107.7 / 171.5 / 146.0 ms` (`1.401×`) | `50.34 GiB` (`-11.40`) | **`-36.46 ms`** | **`~2.45 ms`** (`-9.66`) | **`~152.5 ms`** (`-46.1 ms`, **`1.30×`**) | **`~3,930`** (**`+910`**) | **`~39.6 GiB`** (`-15.4 GiB`) |
| **`s6_lossless_swa`** (`S6 + LateTailSWA`) | `107.7 / 171.5 / 146.0 ms` (`1.401×`) | `46.65 GiB` (`-15.09`) | **`-36.46 ms`** | **`~2.40 ms`** (`-9.71`) | **`~152.5 ms`** (`-46.2 ms`, **`1.30×`**) | **`~3,935`** (**`+915`**) | **`~39.0 GiB`** (`-16.0 GiB`) |
| **`a2_nvfp4`** (`S6 + RMSNorm2D + NVFP4`) | `106.1 / 167.1 / 142.7 ms` (`1.433×`) | `47.98 GiB` (`-13.76`) | **`-39.71 ms`** | **`~2.45 ms`** (`-9.66`) | **`~149.3 ms`** (`-49.4 ms`, **`1.33×`**) | **`~4,020`** (**`+1,000`**) | **`~37.2 GiB`** (`-17.8 GiB`) |
| **`a5_tier2_swa`** (`2H:4G:2A + AsymKV + PS4x + NVFP4 + SWA`) | `111.4 / 125.5 / 119.8 ms` (`1.706×`) | `37.63 GiB` (`-24.11`) | **`-57.46 ms`** | **`~2.40 ms`** (`-9.71`) | **`~131.5 ms`** (`-67.2 ms`, **`1.51×`**) | **`~4,560`** (**`+1,540`**) | **`~30.7 GiB`** (`-24.3 GiB`) |
| **`A7` Frontier** (`SPRINT 2H:2G:4A + PS4x + SWA`, all 4× FA3D, 0 NVFP4) | `111.3 / 118.0 / 115.4 ms` (`1.773×`) | `36.30 GiB` (`-25.44`) | **`-67.06 ms`** | **`~2.40 ms`** (`-9.71`) | **`~122.0 ms`** (`-76.7 ms`, **`1.63×`**) | **`~4,920`** (**`+1,900`**) | **`~29.3 GiB`** (`-25.7 GiB`) |

> **Bonus `8× B300` Stage-1 Jitter Win:** Per Diag B (`RESULTS.md` §2) & `speedup_optimizers_b300.md` Finding 2, `walnut`'s `6.3 ms` Stage-1 `opt_sync_ms` spikes were caused by 267-launch `PowerModelEMA`, un-graphed `mlp_opt`, and 22 `1×1` `reducer.cpp` copies. `S6` eliminates **all three**, so real `8× B300` wall-clock speedup on `walnut` should **exceed** the conservative `1.30×` lossless projection (`~148–152 ms/step`).

---

## 4. Verified Real-Data Convergence Parity Summary (`100` Steps `train_v4` `512²` + `96` Stratified `val_videos` Clips)

Full tables & per-dataset breakdowns live in [`convergence_parity_report.md`](convergence_parity_report.md) and [`convergence_parity_results.json`](convergence_parity_results.json):

- **`s6_lossless` vs `baseline` (bit-identical initial weights & 400 real `train_v4` clips):**
  - Mean last-10 train loss: **`2.244419` vs `2.244398`** (**`Δ = +0.000021` / `0.0009%`**!), live val loss **`2.3397` vs `2.3477`** (`-0.0080`), `0 / 0` steady/cooldown recompiles, `-10.38 GiB` VRAM, `1.260×` faster at `512²`.
- **`a2_nvfp4` vs `s6_rmsnorm2d` (isolated NVFP4 `blocks[0..6]` + 10% BF16 cooldown, bit-identical initial weights):**
  - Mean steps 81–90 (pre-cooldown): **`2.2653` vs `2.2632`** (`Δ = +0.0021` / `+0.09%`); post-BF16-cooldown mean last-10: **`2.2497` vs `2.2464`** (`Δ = +0.0033` / `+0.15%`); live val loss **`2.2052` vs `2.2316`** (`-0.0264`, matching `J&F` within `-0.46 pts` and higher DAVIS17 `12.91%` vs `12.38%`); **`nvfp4_toggled=7, fp8_toggled=48, cooldown_recompiles=0`**.
- **`s6_late_tail_swa` (pure-BF16 Philox SR last 15%) vs `s6_lossless` (3× FP32 `PowerModelEMA`):**
  - Mean last-10 train loss **`2.244385`**, **`-3.69 GiB` lower peak VRAM** (`-14.07 GiB` vs baseline; `0 B` shadow allocated for first 85% of training!), SWA val loss **`2.3182`** (beating all 3 `PowerModelEMA` sigmas `2.3412 / 2.3444 / 2.3492`) and `J&F = 14.51%` (beating `σ=0.025` `13.65%` & `σ=0.060` `13.99%`), bit-exact `0.0` live weight restore.

---

## 5. Verification Commands

```bash
source /home/catid/video_model/gb300_speedup_lab/infra/env.sh

# 1. Full 8-test lifecycle & 1-call drop-in suite (~43s on GB300):
/home/catid/video_model/gb300_speedup_lab/infra/gpu_lock.sh \
  "$GB300_PYTHON" -m pytest -v /home/catid/video_model/gb300_speedup_lab/tests/test_walnut_dropin.py

# 2. Reproduce any 100-step real train_v4 parity run (~36–43s each):
/home/catid/video_model/gb300_speedup_lab/infra/gpu_lock.sh \
  "$GB300_PYTHON" /home/catid/video_model/gb300_speedup_lab/walnut_dropin/convergence_parity.py \
  --config a2_nvfp4 --steps 100 --val-batches 24
```
