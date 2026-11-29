# `walnut` (`8× NVIDIA B300`) Drop-In Integration Guide (`gb300_speedup_lab/walnut_dropin`)

This guide provides the exact **1-call drop-in** recipe to deploy the verified Gen-7 GB300 / B300 Track-1 + Track-2 speedup stack (`701f844` / `eb087db` / `be4ca92`) onto `walnut` (`8× B300`, `PyTorch 2.15+cu132`, `Triton 3.9`, `train_vos.py`) with **100% original `nn.GroupNorm` intact (`0` `RMSNorm2D`)**, **0 Dynamo recompiles**, **0 dynamic eval cache growth**, **bit-exact EMA/SWA validation restore**, and **proven real-data convergence parity**.

> [!WARNING]
> **Hard Empirical Law #1 (Track 2 Dual-Val Bisect `70fc036` / `fe2d087`):** **NEVER** deploy `rmsnorm2d_stem_decoder` (`s6_rmsnorm2d`, `a2_nvfp4`, `a5_tier2_swa`) in `walnut` production — replacing `GroupNorm` with `BF16 RMSNorm2D` drops Primary HMM-Bayes by **`-3.28 pp`** due to losing spatial mean-centering. **ALWAYS use the Gen-7 `s9_*` / `a12*` presets below**, which recover the full pure-BF16 NHWC stem/decoder speedup **100% losslessly** via `P1-K6` **`fused_gn_gelu`** (`701f844`).

---

## 1. One-Call Drop-In for `train_vos.py`

### Option A — Gen-7 Pure Lossless (`s9_lossless`) OR Dense-Query Champion (`s9_asymkv_champ`) — Literal 1-Line Drop-In!

Both **`preset="s9_lossless"`** (`S9-CG`: `105.96 / 168.57 ms`, **`35.02 GiB`** `-26.72 GiB` vs S0, 100% dense `FA3D` & exact `GroupNorm`) and **`preset="s9_asymkv_champ"`** (`S9-CG+AsymKV(min_hw=24)`: **`99.58 / 153.06 ms`**, **`131.67 ms` blended `1.553×`**, **`34.70 GiB`** `-27.04 GiB`, `#1` ALL-TIME Custom Micro `64.41%` with zero token dropping) preserve **100% of `nn.Parameter` IDs & `GroupNorm` weights in-place**. Drop **one call** right after `create_vos_optimizer` / `GPUZClip` / `PowerModelEMA` and before `DDP(...)` / the main loop:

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
    preset="s9_asymkv_champ",           # OR "s9_lossless" (100% dense FA3D) / "s9_lossless_no_cg" / "s9_lossless_swa"
    enable_pipelined_allgather=True,    # Auto-enabled whenever sharding.world_size > 1 (2x BF16 all_gather)
)
raw_model = stack.raw_model             # 17/17 original GroupNorm intact via fused_gn_gelu + TrunkCUDAGraph!
criterion = stack.criterion             # FastVOSLossV2Wave3 (striped hist + CUDAGraph)
optimizer = stack.optimizer             # PipelinedHybridOptimizer + W6/Wave-2 (fixed on be4ca92)
zclip = stack.zclip                     # FusedGPUZClip (native set_fused_clip_scale, deletes 3.17 GB _foreach_mul_)
ema = stack.ema                         # ShardedPowerModelEMA(k=4) (-4.05 GiB/GPU on 8-GPU)
sharding = stack.sharding               # SplitPhaseShardingPlan (MLP 65.2% + Attn 34.8%)
```

> **Optional `-4.65 GiB/GPU` EMA replacement:** pass `ema_mode="late_tail_swa", swa_preset="swa_85", swa_total_steps=args.steps` (or `preset="s9_lossless_swa"`) to replace 3× FP32 `PowerModelEMA` with lazy pure-BF16 Philox-SR `LateTailSWA` (`0 B` & `0.00 ms` for the first 85% of training; `0.11 GiB/GPU` sharded in the final 15%).

---

### Option B — Gen-7 `SPRINT-VOS` Flagships (`s9_ult2_nvfp4_cudnn_fp8` / `s9_sprint_2h4g2a` / `s9_sprint_2h2g4a` / `a12_sprint_ps4x_swa`)

Because `SPRINT-VOS` selects a SPRINT layer pattern (`H-G-G-A-G-G-A-H` or `H-G-A-A-G-A-A-H`) and adds `SprintDenseResidualFusion` 1D parameters before `partition_vos_model()`, use either the **2-line split** in `train_vos.py` OR the **1-call factory** `build_walnut_training_stack(preset="s9_ult2_nvfp4_cudnn_fp8")`:

> **#1 ALL-TIME OVERALL CHAMPION (`preset="s9_ult2_nvfp4_cudnn_fp8"`, `ec5f145`):** Adds native Blackwell **`NVFP4` MLPs (`blocks[0..6]`, `min_m=10000`, RHT+SR)** + **`cuDNN 9.26 FP8 SDPA`** + `P1-K6` `fused_gn_gelu` (`17/17` original `GroupNorm` intact!) + `TrunkCUDAGraph` on `corrgdn2_sprint_2h4g2a_2048_l8` -> **`40.50%` Pri HMM** (all `6/6` tags `>= 40.27%`), **`65.02%` Cust Micro** (first `>= 65%`!), **`49.62%` DAVIS17**, **`35.60%` LVOS**, **`23.48%` `reappear_J`**, **`36.83 GiB`**, **`1,456` steps** (`0` recompiles across `SPRINT->Dense` & `FP8+NVFP4+cuDNN-FP8->BF16` cooldown)!

```python
from gb300_speedup_lab.compile_stem.sprint_vos import register_sprint_presets
from gb300_speedup_lab.walnut_dropin import (
    apply_walnut_pre_opt_stack,
    apply_walnut_speedup_stack,
)

# 1. Register SPRINT presets & build model ("corrgdn2_sprint_2h4g2a_2048_l8" for ult2 / champ2 / A12,
#    or "corrgdn2_sprint_2048_l8" for champ1 / A12b), then apply pre-partition hooks:
register_sprint_presets()
raw_model = build_vos_model("corrgdn2_sprint_2h4g2a_2048_l8", t_len=8, img_size=512, fov_norm_rope=True).to(device)
apply_walnut_pre_opt_stack(raw_model, preset="s9_ult2_nvfp4_cudnn_fp8")  # auto-sets nvfp4_min_m=10000!

# ... existing partition_vos_model -> build_sharding_plan -> create_vos_optimizer -> VOSLoss -> ZClip -> EMA ...

# 2. Right after optimizer / criterion / zclip / ema creation:
stack = apply_walnut_speedup_stack(
    raw_model,
    criterion=criterion,
    optimizer=optimizer,
    zclip=zclip,
    ema=ema,
    partition=partition,
    sharding=sharding,
    preset="s9_ult2_nvfp4_cudnn_fp8",   # or "s9_sprint_2h4g2a" / "s9_sprint_2h2g4a" / "a12_sprint_ps4x_swa"
    swa_total_steps=args.steps,         # honored when preset uses LateTailSWA (e.g. s9_ult2_nvfp4_cudnn_fp8_swa)
    enable_pipelined_allgather=True,
)
# 3. Wrap BOTH forward AND `loss.backward()` (or the train loop) in `stack.sprint_cudnn_fp8_context()`
#    so SPRINT sparse 'A' blocks (L_sub=4,616) dispatch native cuDNN 9.26 FP8 SDPA identically on
#    forward AND grad_checkpoint backward recomputation:
with stack.sprint_cudnn_fp8_context():
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out = stack.model(frames, prompt_mask, return_aux=True)
        loss, _ = criterion(out["mask_logits"], target_masks, ...)
    loss.backward()
```

*(Calling `apply_walnut_speedup_stack(..., preset="s9_ult2_nvfp4_cudnn_fp8")` after optimizer creation without `apply_walnut_pre_opt_stack` raises an immediate `ValueError` to prevent dangling parameter references.)*

---

## 2. Exact `train_vos.py` Lifecycle Hooks (Zero Recompiles & Zero Cache Growth)

All production lifecycle transitions are verified end-to-end on real staged `/dev/shm/gb300_vos` clips (`12/12` passing in [`tests/test_walnut_dropin.py`](../tests/test_walnut_dropin.py)):

1. **Progressive Resolution (`256² -> 384² -> 512²`) & Per-Step Annealed Loss Scalars (`0` Steady Recompiles):**
   - Keep existing `criterion.set_ohem_top_frac(...)`, `criterion.set_aux_weight(...)`, `criterion.set_corr_aux_weight(...)`, `criterion.set_empty_max_logit_weight(...)`, and `criterion.set_boundary_tversky_weight(...)` calls unchanged!
   - `FastVOSLossV2Wave3` & `CompilableVOSLoss` back all annealed scalars with 0-D GPU buffers (**`0` Dynamo recompiles**), and `TrunkCUDAGraph(max_cached_stages=1)` automatically evicts prior-stage graph pools on every resolution switch (`active_stages == 1`, zero VRAM bloat!).
   - With `s9_asymkv_champ`, `FusedAsymKVFlashAttention3D(min_hw=24)` automatically stays **100% dense `P0-K3`** at `256²` (`16×16 < 24`, zero `SA-V` tiny-object loss!) and activates fused `2×2` K/V pooling at `384²` (`24×24`) and `512²` (`32×32`).

2. **`SPRINT -> Dense` 20% Cooldown (`progress >= 0.80`) & Step-90% BF16 Cooldown (`progress >= 0.90`, NEVER `>= 0.95`):**
   ```python
   # For SPRINT presets (`s9_sprint_*`, `a12*`): switch to 100% dense trunk for final 20% (0 recompiles!)
   if progress >= 0.80:
       stack.set_sprint_active(False)

   # At Step-90% BF16 cooldown: toggles 48x MXFP8 + NVFP4 + cuDNN FP8 SDPA -> BF16 & flushes OKLS (0 recompiles!)
   if progress >= 0.90:
       stack.set_cooldown_bf16(enabled=False, flush_okls=True)
   ```

3. **8-GPU Pipelined Step + Overlapped Sharded EMA/SWA:**
   ```python
   # Overlaps MLP BF16 all_gather behind NorOKLS, Attn BF16 all_gather behind aux_opt + ShardedEMA/SWA!
   resolver = optimizer.step_async(ema=ema, ema_step=step)
   # Call resolver() only after next sync / log step (reads CUDA event timings).
   ```

4. **Variable-Aspect Mid-Run Validation (`0` Dynamic Cache Growth, `0` Post-Val Recompiles, `0` Extra CG Captures):**
   ```python
   with stack.ema_context(sigma=0.060) as swapped:   # Works identically for PowerEMA, ShardedEMA, & LateTailSWA!
       raw_model.eval()
       with stack.eval_guard(), torch.inference_mode():
           metrics = evaluate_vos_validation(raw_model, val_loader, criterion, ...)
       raw_model.train()
   # Guaranteed: bit-exact live FP32 weight restore (0.0 max diff), 0 cache growth, 0 post-val recompiles,
   # and 0 spurious TrunkCUDAGraph captures during variable-aspect validation!
   ```

5. **DDP Bucketing Recommendation (`walnut` 8× B300):**
   Wrap `model` with `build_ddp_kwargs(raw_model, bucket_cap_mb=128, static_graph=True)` (`gradient_as_bucket_view=True`, `broadcast_buffers=False`) from `gb300_speedup_lab/compile_stem/ddp_calib_helpers.py` and warm up `prefetcher` before the first `dist.barrier()`.

---

## 3. Exact `1× GB300` Measured (`eb087db` / `701f844`) vs `8× B300` (`walnut`) Projected Step Times & VRAM

### Methodology (Apples-to-Apples Separation of `fwd+bwd` vs `ZeRO-1 opt`)
- **`8× B300` Golden Baseline (`corrgdn2_v2_2048_l8`, `hyb_norokls_normuon_v3` AOL+MARS, `40/60` ProgRes `384²/512²`):** Measured in `b300_400m_scratch/docs/speedup_optimizers_b300.md` (`t6c_7_gdn2_v2_hybv3_aol`):
  - **Total step:** **`198.67 ms/step`** (`~3,020` steps / `600 s`) = **`186.56 ms` `fwd+bwd+DDP`** + **`12.11 ms` `opt+EMA+ZClip`** (`opt_total 7.90 ms` + `t_ema 2.65 ms` + `ZClip 1.56 ms`).
  - **Peak VRAM (`512²`):** **`~55.0 GiB/GPU`** (`8`-way ZeRO-1 sharded optimizer states, replicated `4.76 GiB` 3× FP32 `PowerModelEMA`).
- **Transfer to `8× B300`:**
  1. **`fwd + bwd` deltas** measured on `1× GB300` (`gb300_speedup_lab/RESULTS.md`, identical `sm_103` GPU + PyTorch 2.15 + CUDA 13.2 + Triton 3.9) transfer **`1:1`** to each `walnut` B300 rank.
  2. **Optimizer + EMA + ZClip deltas** use the `8× B300` ZeRO-1 sharded + `SplitPhaseShardingPlan` BF16 `all_gather` + `ShardedPowerModelEMA(k=4)` / `LateTailSWA` + `FusedGPUZClip` + `opt_wave2` timeline (`12.11 ms -> ~2.45 ms` = **`-9.66 ms/step`**, plus **`-4.05 GiB/GPU`** for Sharded EMA or **`-4.65 GiB/GPU`** for sharded BF16 `LateTailSWA`).

| Stack / Preset (`Commit`) | `1× GB300` Measured (`384² / 512² / Blended`) | `1× GB300` `512²` VRAM (`Δ`) | Pure `fwd+bwd` Blended `Δ` | `8× B300` `opt+EMA+ZClip` | **Projected `8× B300` Blended (`Speedup`)** | **Projected `8× B300` `600 s` Steps (`Δ`)** | **Projected `8× B300` `512²` VRAM (`Δ`)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`baseline`** (`S0`, `0e15fad`) | `174.5 / 224.5 / 204.5 ms` | `61.74 GiB` (`—`) | `0.00 ms` | `12.11 ms` | **`198.7 ms`** (`1.00×`) | `3,020` (`—`) | `~55.0 GiB` (`—`) |
| **`s9_lossless_no_cg`** (`S9` Pure Lossless, `701f844`) | `109.9 / 164.8 / 142.8 ms` (`1.432×`) | `48.56 GiB` (`-13.18`) | **`-39.6 ms`** | **`~2.45 ms`** | **`~149.4 ms`** (`1.33×`) | **`~4,015`** (`+995`) | **`~37.8 GiB`** (`-17.2`) |
| **`s9_lossless`** (`S9-CG` Pure Lossless, `701f844`) | **`106.0 / 168.6 / 143.5 ms`** (`1.425×`) | **`35.02 GiB` (`-26.72`)** | **`-38.9 ms`** *(256²: `-45 ms`!)* | **`~2.45 ms`** | **`~150.1 ms`** (`1.32×`; `~1.37×` 3-st) | **`~4,000–4,150`** (`+1,050`) | **`~24.3 GiB`** (`-30.7`!) |
| **`s9_asymkv_champ`** (`S9-CG+AsymKV min_hw=24`, `eb087db`) | **`99.6 / 153.1 / 131.7 ms` (`1.553×`)** | **`34.70 GiB` (`-27.04`)** | **`-50.7 ms`** | **`~2.45 ms`** | **`~138.3 ms`** (**`1.44×`**) | **`~4,340`** (**`+1,320`**) | **`~24.0 GiB`** (`-31.0`!) |
| **`s9_sprint_2h4g2a`** / **`s9_sprint_2h2g4a`** (`champ2/1`, `GroupNorm` intact, full `s=2` dec) | `~100.3 / 148.3 / 129.1 ms` *(256²: `67.2 ms`)* | **`~36.5–38.0 GiB`** | **`~-55 ms`** | **`~2.45 ms`** | **`~128–133 ms`** (**`1.49–1.55×`**) | **`~4,500–4,680`** (**`+1,550`**) | **`~26–28 GiB`** (`-27..29`!) |
| **`s9_ult2_nvfp4_cudnn_fp8`** (`#1` ALL-TIME OVERALL, `ec5f145`: SPRINT 3:1 + `NVFP4[0..6]` + `cuDNN 9.26 FP8 SDPA` + `fused_gn_gelu`) | **`100.6 / 145.3 / 123.6 ms`** *(256²: `74.2 ms`; `1,456` st!)* | **`36.83 GiB` (`-24.91`)** | **`~-60 ms`** | **`~2.45 ms`** | **`~124–129 ms`** (**`1.54–1.60×`**) | **`~4,650–4,840`** (**`+1,630–1,820`**) | **`~25–27 GiB`** (`-28..30`!) |
| **`a12_sprint_ps4x_swa`** (`SPRINT 2H:4G:2A + PS4x + fused_gn_gelu + TrunkCG + SWA`, `eb087db`) | **`80.6 / 116.7 / 102.2 ms` (`2.001×`!)** | **`29.73 GiB` (`-32.01`!)** | **`-80.2 ms`** | **`~2.40 ms`** | **`~108.8 ms`** (**`1.83×`**!) | **`~5,515`** (**`+2,495`**!) | **`~18.4 GiB`** (`-36.6`!) |
| **`a12b_sprint_ps4x_swa`** (`SPRINT 2H:2G:4A + PS4x + fused_gn_gelu + TrunkCG + SWA`, `eb087db`) | **`80.1 / 118.3 / 103.0 ms` (`1.985×`!)** | **`29.73 GiB` (`-32.01`!)** | **`-79.4 ms`** | **`~2.40 ms`** | **`~109.6 ms`** (**`1.81×`**!) | **`~5,475`** (**`+2,455`**!) | **`~18.4 GiB`** (`-36.6`!) |
| *Legacy `s6_lossless`* (`f488fab`) | `107.7 / 171.5 / 146.0 ms` (`1.401×`) | `50.34 GiB` (`-11.40`) | `-36.5 ms` | `~2.45 ms` | `~152.5 ms` (`1.30×`) | `~3,930` (`+910`) | `~39.6 GiB` (`-15.4`) |

> **Zero `RMSNorm2D` Penalty on `A12` / `A12b`:** Replacing `RMSNorm2D` with 100% lossless `fused_gn_gelu` (`P1-K6`) costs **`+0.48 ms` / `+0.00 GiB`** on `A12` (`2.001×`, `29.73 GiB`) and **`0.00 ms` / `0.00 GiB`** on `A12b` (`1.985×`, `29.73 GiB`), completely eliminating the `-3.3 pp` `RMSNorm2D` accuracy regression!

---

## 4. Verified Real-Data Convergence Parity Summary

- **`S9` Pure Lossless (`701f844`) vs `S8` on `be4ca92` (real `train_v4` `512²`):** `2.06369` vs `2.06122` (`Δ = +0.00247`, `-2.88 ms` & `-0.72 GiB`, 100% identical `GroupNorm` math!).
- **100-Step Real `train_v4` `512²` + `96` Stratified `val_videos` Clips (`convergence_parity_report.md`):**
  - **`s6_lossless` vs `baseline`:** Mean last-10 train loss `2.244419` vs `2.244398` (`Δ = +0.000021` / `0.0009%`), live val loss `2.3397` vs `2.3477` (`-0.0080`), `0 / 0` steady/cooldown recompiles.
  - **`s6_late_tail_swa` vs `s6_lossless`:** Mean last-10 train loss `2.244385`, `-3.69 GiB` peak VRAM, SWA val loss `2.3182` (beating all 3 `PowerModelEMA` sigmas), bit-exact `0.0` restore.
- **Full `180s` `1,883`-Track Dual-Val Leaderboard:** See [`gb300_frontier_archs/WALNUT_GEN7_PROMOTION_SPEC.md`](../../gb300_frontier_archs/WALNUT_GEN7_PROMOTION_SPEC.md) for the complete Track 2 proof across `arm0..arm14`, `champ1/2`, `t16_stage3_fwd_interleave50`, and `CorrYaad-ETTT` (`yaad_arm4/5`).

---

## 5. Verification Commands

```bash
source /home/catid/video_model/gb300_speedup_lab/infra/env.sh

# 1. Full 12-test Gen-7 S9 + Ult2 (NVFP4 + cuDNN FP8) + AsymKV(min_hw=24) + SPRINT + 8-GPU lifecycle suite on GB300:
/home/catid/video_model/gb300_speedup_lab/infra/gpu_lock.sh \
  "$GB300_PYTHON" -m pytest -v /home/catid/video_model/gb300_speedup_lab/tests/test_walnut_dropin.py

# 2. Reproduce any 100-step real train_v4 parity run (~36–43s each):
/home/catid/video_model/gb300_speedup_lab/infra/gpu_lock.sh \
  "$GB300_PYTHON" /home/catid/video_model/gb300_speedup_lab/walnut_dropin/convergence_parity.py \
  --config s6_lossless --steps 100 --val-batches 24
```
