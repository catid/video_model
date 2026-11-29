# `walnut` (`8× NVIDIA B300`) Drop-In Integration Guide (`gb300_speedup_lab/walnut_dropin`)

This guide provides the exact **1-call drop-in** recipe to deploy the verified Gen-7 Wave-4/5 GB300 / B300 Track-1 + Track-2 speedup stack (`7285e23` `S10`, `bba28c3` / `b3e4db7` `opt_wave3_syrk_ns`, `f8b5f07` `ult3`, `189a65f` `ult5`, `ec5f145` `ult2`, `6c29c46` sync) onto `walnut` (`8× B300`, `PyTorch 2.15+cu132`, `CUDA 13.2`, `cuDNN 9.26`, `Triton 3.9`, `train_vos.py`) with **100% original `nn.GroupNorm` intact (`17/17`, `0` `RMSNorm2D`)**, **0 Dynamo recompiles**, **0 dynamic eval cache growth**, **bit-exact EMA/SWA validation restore**, and **proven real-data convergence parity**.

> [!WARNING]
> **Hard Empirical Law #1 (Track 2 Dual-Val Bisect `70fc036` / `fe2d087`):** **NEVER** deploy `rmsnorm2d_stem_decoder` (`s6_rmsnorm2d`, `a2_nvfp4`, `a5_tier2_swa`) in `walnut` production — replacing `GroupNorm` with `BF16 RMSNorm2D` drops Primary HMM-Bayes by **`-3.28 pp`** due to losing spatial mean-centering. **ALWAYS use the Gen-7 `s10_*` / `s9_*` / `a12*` presets below**, which keep `17/17` original `nn.GroupNorm` intact via `P1-K6` **`fused_gn_gelu`** (`701f844`) + Wave-5 **`stem_decoder_wave5`** (`7285e23`).

> [!NOTE]
> **Gen 7A / 7B Native `8× B300` `walnut` Integration (`6c29c46`):**
> - On standard `corrgdn2_v2_2048_l8` runs (`devos_skip=None`, `iter_corr=None`, `pixelshuffle_4x=None`), ALL `s10_*` presets below work out-of-the-box as literal 1-line drop-ins (use `s10_lossless_no_cg` if running `8× B300` DDP with `--overlap-trunk-opt`).
> - On `8× B300` `walnut` runs using Gen 7A native decoder extensions (`DeVOSDeformableSkip`, `DecoderIterCorr2Pass`, `PixelShuffle4x`) + DDP bucket overlap, use the **zero-monkeypatch native path** specified in [`b300_400m_scratch/docs/gen7b_s9_nvfp4_promotion_plan.md`](../../b300_400m_scratch/docs/gen7b_s9_nvfp4_promotion_plan.md) (native `fused_gn_gelu` inside `ConvGNAct`/`ConvNeXtBlock2D`, zero-subclass `NVFP4[0..6]` inside `VOSHybridBlock._apply_norm2_mlp` with `seed_nvfp4_sr_rank(rank, seed)`, and `--fp8-sdpa-allow-asym-t8` without `TrunkCUDAGraph` or `SimpleFPNSkipDecoder.forward` replacement).

---

## 1. One-Call Drop-In for `train_vos.py`

### Option A — Gen-7 Wave-5 Flagships (`s10_lossless`, `s10_ult3_nvfp4_dense_asymkv`, `s10_ult5_nvfp4_dense_asymkv_t16`) — ALL Literal 1-Line Drop-Ins!

Every Wave-5 `s10_*` preset preserves **100% of `nn.Parameter` IDs & all `17/17` `nn.GroupNorm` modules in-place** (ZERO pre-partition split required!):

- **`preset="s10_lossless"`** (**#1 ALL-TIME Pure Lossless**, `7285e23` + `bba28c3` + `b3e4db7`): `S10-CG + opt_wave3_syrk_ns` (`stem_decoder_wave5` zero-cat `ConvGNAct` + pure-Triton fused `SobelBoundaryConvexUpsample2x` + `fused_gn_gelu` + Blackwell 2D-TMA upper-tri `SYRK` & fused `A^2+Poly`) -> **`384² 97.75 ms` (`1.785×`) / `512² 155.73 ms` (`1.442×`)**, blended **`132.54 ms` (`1.543×` vs S0)**, **`34.65 GiB` (`-27.09 GiB`)**! *(Use `"s10_lossless_no_cg"` for `512² 153.73 ms` without `TrunkCUDAGraph`, or `"s10_lossless_swa"` for lazy BF16 `LateTailSWA`.)*
- **`preset="s10_ult3_nvfp4_dense_asymkv"`** (**#1 ALL-TIME 5/5 `T=8` Dense-Query Grand Slam**, `f8b5f07` + `7285e23` + `bba28c3`): `100%` dense query (ZERO token dropping!), `FusedAsymKV(min_hw=24)` + `NVFP4[0..6]` (`min_m=10000`, `16×16` RHT + SR bwd, `_FusedAsymKVNorm2NVFP4HybridBlock` MRO) + `4×` native `cuDNN 9.26` FP8 SDPA (`(8200, 2824)`) + `S10` pure-lossless stem/decoder + `opt_wave3_syrk_ns` -> **`40.60%` Pri HMM**, **`40.56%` Occ@0.50**, **`39.48%` Raw**, **`64.48%` Cust Macro**, **`65.20%` Cust Micro**, **`49.83%` DAVIS17**, **`23.89%` `reappear_J`**, **`61.02%` Cust SA-V** @ **`36.26 GiB`** (`1,434` steps!).
- **`preset="s10_ult5_nvfp4_dense_asymkv_t16"`** (**#1 ALL-TIME Unified `T=8 + T=16` Flagship**, `189a65f` + `7285e23` + `bba28c3`): Exact `s10_ult3_nvfp4_dense_asymkv` stack auto-configured with **`TrunkCUDAGraph(max_cached_stages=2)`** + **`FastVOSLossV2Wave3(max_graph_entries=4)`** + `4× cuDNN 9.26` FP8 SDPA firing on **BOTH `T=8 (8200, 2824)` AND `T=16 (16392, 4872)`** -> **FIRST `>= 44%` `T=16` HMM (`44.00%`)**, **`43.89%` `T=16` Occ@0.50**, **#1 ALL-TIME `T=8` Raw (`39.51%`)**, **`40.32%` `T=8` HMM**, **`63.82%` Cust Micro**, **`277.6 ms` `512² T=16` (`1.36×` faster than SPRINT!)**, **`53.08 GiB` VRAM**!

Drop **one call** right after `create_vos_optimizer` / `GPUZClip` / `PowerModelEMA` and before `DDP(...)` / the main loop:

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
    preset="s10_ult3_nvfp4_dense_asymkv",  # OR "s10_lossless" (pure lossless) / "s10_ult5_nvfp4_dense_asymkv_t16" (T=8+16)!
    enable_pipelined_allgather=True,       # Auto-enabled whenever sharding.world_size > 1 (2x BF16 all_gather)
)
raw_model = stack.raw_model                # 17/17 original GroupNorm intact via fused_gn_gelu + stem_decoder_wave5 + TrunkCG!
criterion = stack.criterion                # FastVOSLossV2Wave3 (striped hist + CUDAGraph; max_graph_entries=4 for ult5!)
optimizer = stack.optimizer                # PipelinedHybridOptimizer + W6/Wave-2 + opt_wave3_syrk_ns (6c29c46-safe!)
zclip = stack.zclip                        # FusedGPUZClip (native set_fused_clip_scale, deletes 3.17 GB _foreach_mul_)
ema = stack.ema                            # ShardedPowerModelEMA(k=4) (-4.05 GiB/GPU on 8-GPU)
sharding = stack.sharding                  # SplitPhaseShardingPlan (MLP 65.2% + Attn 34.8%)
```

> **Optional `-4.65 GiB/GPU` EMA replacement:** pass `ema_mode="late_tail_swa", swa_preset="swa_85", swa_total_steps=args.steps` (or use any `*_swa` preset such as `"s10_lossless_swa"`, `"s10_ult3_nvfp4_dense_asymkv_swa"`, `"s10_ult5_nvfp4_dense_asymkv_t16_swa"`) to replace 3× FP32 `PowerModelEMA` with lazy pure-BF16 Philox-SR `LateTailSWA` (`0 B` & `0.00 ms` for the first 85% of training; `0.11 GiB/GPU` sharded in the final 15%).
> **Optional Wave-5B FP8 SYRK (`opt_wave3_syrk_ns_fp8`):** pass `features=["opt_wave3_syrk_ns_fp8"]` alongside `preset="s10_lossless"` to enable row-scaled pure-FP8 `D(QQ^T)D` (`384² 97.39 ms` / `p90 99.89 ms` — first sub-`100 ms` p90 dense `384²`!, `512² 155.27 ms`, blended `132.12 ms` `1.548×`).

---

### Option B — Gen-7 `SPRINT-VOS` Flagships (`s9_ult2_nvfp4_cudnn_fp8` / `s9_sprint_2h4g2a` / `s9_sprint_2h2g4a` / `a12_sprint_ps4x_swa`)

Because `SPRINT-VOS` selects a SPRINT layer pattern (`H-G-G-A-G-G-A-H` or `H-G-A-A-G-A-A-H`) and adds `SprintDenseResidualFusion` 1D parameters before `partition_vos_model()`, use either the **2-line split** in `train_vos.py` OR the **1-call factory** `build_walnut_training_stack(preset="s9_ult2_nvfp4_cudnn_fp8")`:

> **#1 SPRINT CHAMPION (`preset="s9_ult2_nvfp4_cudnn_fp8"`, `ec5f145`):** Adds native Blackwell **`NVFP4` MLPs (`blocks[0..6]`, `min_m=10000`, RHT+SR)** + **`2× cuDNN 9.26 FP8 SDPA`** + `P1-K6` `fused_gn_gelu` (`17/17` original `GroupNorm` intact!) + `TrunkCUDAGraph` on `corrgdn2_sprint_2h4g2a_2048_l8` -> **`40.50%` Pri HMM** (all `6/6` tags `>= 40.27%`), **`65.02%` Cust Micro**, **#1 ALL-TIME `LVOS_v2` `35.60%`**, **#1 ALL-TIME `mosev2` `40.07%`**, `49.62%` DAVIS17, `23.48%` `reappear_J`, `36.83 GiB`, **`1,456` steps**!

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

All production lifecycle transitions are verified end-to-end on real staged `/dev/shm/gb300_vos` clips in [`tests/test_walnut_dropin.py`](../tests/test_walnut_dropin.py):

1. **Progressive Resolution (`256² -> 384² -> 512² -> 512² T=16`) & Per-Step Annealed Loss Scalars (`0` Steady Recompiles):**
   - Keep existing `criterion.set_ohem_top_frac(...)`, `criterion.set_aux_weight(...)`, `criterion.set_corr_aux_weight(...)`, `criterion.set_empty_max_logit_weight(...)`, and `criterion.set_boundary_tversky_weight(...)` calls unchanged!
   - `FastVOSLossV2Wave3` & `CompilableVOSLoss` back all annealed scalars with 0-D GPU buffers (**`0` Dynamo recompiles**).
   - For `T=8`-only presets, `TrunkCUDAGraph(max_cached_stages=1)` evicts prior-stage graph pools on every resolution switch (`active_stages == 1`, zero VRAM bloat!).
   - For **`s10_ult5_nvfp4_dense_asymkv_t16`** (or any call with `trunk_cg_max_stages=2, loss_cg_max_entries=4` / `t_len >= 16`), `TrunkCUDAGraph` retains BOTH `512² T=8` AND `512² T=16` stages simultaneously (`active_stages == 2`, **`0` stage evictions** during `50/50` `T=8 <-> T=16` interleaving!).
   - With `s10_ult3_*` / `s10_ult5_*` / `s9_asymkv_champ`, `FusedAsymKVFlashAttention3D(min_hw=24)` stays **100% dense `P0-K3`** at `256²` (`16×16 < 24`, zero `SA-V` tiny-object loss!), activates fused `2×2` K/V pooling at `384²` (`24×24`) and `512²` (`32×32`), keeps `256²` (`M=8,224 < 10,000`) in MXFP8 while engaging `NVFP4[0..6]` at `384²`/`512²`/`T=16`, and dispatches native `cuDNN 9.26` FP8 SDPA on `(8200, 2824)` and `(16392, 4872)`!

2. **`SPRINT -> Dense` 20% Cooldown (`progress >= 0.80`) & Step-90% BF16 Cooldown (`progress >= 0.90`, NEVER flush OKLS at `>= 0.94`):**
   ```python
   # For SPRINT presets (`s9_ult2_*`, `s9_sprint_*`, `a12*`): switch to 100% dense trunk for final 20% (0 recompiles!)
   if progress >= 0.80:
       stack.set_sprint_active(False)

   # At Step-90% BF16 cooldown: toggles 48x MXFP8 + 7x NVFP4 + 4x/2x cuDNN FP8 SDPA -> BF16 & flushes OKLS (0 recompiles!)
   # Law #4 guard: pass flush_okls=False if remaining steps < 150 or progress >= 0.94!
   if progress >= 0.90:
       stack.set_cooldown_bf16(enabled=False, flush_okls=(remaining_steps >= 150 and progress < 0.94))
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

## 3. Exact `1× GB300` Measured (`b3e4db7` / `7285e23` / `f8b5f07` / `189a65f`) vs `8× B300` (`walnut`) Projected Step Times & VRAM

### Methodology (Apples-to-Apples Separation of `fwd+bwd` vs `ZeRO-1 opt`)
- **`8× B300` Golden Baseline (`corrgdn2_v2_2048_l8`, `hyb_norokls_normuon_v3` AOL+MARS, `40/60` ProgRes `384²/512²`):** Measured in `b300_400m_scratch/docs/speedup_optimizers_b300.md` (`t6c_7_gdn2_v2_hybv3_aol`):
  - **Total step:** **`198.67 ms/step`** (`~3,020` steps / `600 s`) = **`186.56 ms` `fwd+bwd+DDP`** + **`12.11 ms` `opt+EMA+ZClip`** (`opt_total 7.90 ms` + `t_ema 2.65 ms` + `ZClip 1.56 ms`).
  - **Peak VRAM (`512²`):** **`~55.0 GiB/GPU`** (`8`-way ZeRO-1 sharded optimizer states, replicated `4.76 GiB` 3× FP32 `PowerModelEMA`).
- **Transfer to `8× B300`:**
  1. **`fwd + bwd` deltas** measured on `1× GB300` (`gb300_speedup_lab/RESULTS.md`, identical `sm_103` GPU + PyTorch 2.15 + CUDA 13.2 + Triton 3.9) transfer **`1:1`** to each `walnut` B300 rank.
  2. **Optimizer + EMA + ZClip deltas** use the `8× B300` ZeRO-1 sharded + `SplitPhaseShardingPlan` BF16 `all_gather` + `ShardedPowerModelEMA(k=4)` / `LateTailSWA` + `FusedGPUZClip` + `opt_wave2` + `opt_wave3_syrk_ns` (`-0.113 ms` BF16 / `-0.229 ms` FP8 on `8× B300` `K=2`) timeline (`12.11 ms -> ~2.30–2.45 ms` = **`-9.66 to -9.81 ms/step`**, plus **`-4.05 GiB/GPU`** for Sharded EMA or **`-4.65 GiB/GPU`** for sharded BF16 `LateTailSWA`).

| Stack / Preset (`Commit`) | `1× GB300` Measured (`384² / 512² / Blended`) | `1× GB300` `512²` VRAM (`Δ`) | Pure `fwd+bwd` Blended `Δ` | `8× B300` `opt+EMA+ZClip` | **Projected `8× B300` Blended (`Speedup`)** | **Projected `8× B300` `600 s` Steps (`Δ`)** | **Projected `8× B300` `512²` VRAM (`Δ`)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`baseline`** (`S0`, `0e15fad`) | `174.5 / 224.5 / 204.5 ms` | `61.74 GiB` (`—`) | `0.00 ms` | `12.11 ms` | **`198.7 ms`** (`1.00×`) | `3,020` (`—`) | `~55.0 GiB` (`—`) |
| **`s10_lossless_no_cg`** (`S10 + opt_wave3`, `7285e23`+`bba28c3`) | `107.0 / 152.2 / 134.1 ms` (`1.525×`) | `47.89 GiB` (`-13.85`) | **`-46.8 ms`** | **`~2.34 ms`** | **`~142.1 ms`** (`1.40×`) | **`~4,220`** (`+1,200`) | **`~37.1 GiB`** (`-17.9`) |
| **`s10_lossless`** (**#1 ALL-TIME Pure Lossless**, `S10-CG + opt_wave3`, `b3e4db7`) | **`97.75 / 155.73 / 132.54 ms` (`1.543×`!)** *(FP8: `132.12 ms` `1.548×`)* | **`34.65 GiB` (`-27.09`!)** | **`-48.3 ms`** | **`~2.34 ms`** | **`~140.6 ms`** (**`1.41×`**; `~1.46×` 3-st) | **`~4,270–4,420`** (`+1,320`) | **`~23.9 GiB`** (`-31.1`!) |
| **`S10-CG + AsymKV(min_hw=24)`** (`7285e23`, pure MXFP8 dense-Q) | **`93.73 / 141.21 / 122.22 ms` (`1.673×`!)** | **`34.41 GiB` (`-27.34`!)** | **`-60.1 ms`** | **`~2.34 ms`** | **`~128.8 ms`** (**`1.54×`**) | **`~4,660`** (**`+1,640`**) | **`~23.7 GiB`** (`-31.3`!) |
| **`s10_ult3_nvfp4_dense_asymkv`** (**#1 5/5 `T=8` Grand Slam**, `f8b5f07`+`7285e23`+`bba28c3`) | **`~93 / 139 / 120.6 ms` (`1.696×`!)** *(S9 base `ult3`: `71.3/103.2/153.0 ms`, `1,434` st!)* | **`~34.4–36.3 GiB`** | **`~-62 ms`** | **`~2.34 ms`** | **`~126–128 ms`** (**`1.55–1.58×`**) | **`~4,690–4,760`** (**`+1,700`**) | **`~23.7–25.5 GiB`** (`-30..31`!) |
| **`s10_ult5_nvfp4_dense_asymkv_t16`** (**#1 Unified `T=8+16`**, `189a65f`+`7285e23`+`bba28c3`) | `73.5 / 103.6 / 152.9` (`T=8`) / **`277.6 ms` (`512² T=16`, `-99.1 ms` vs SPRINT!)** | **`53.08 GiB` (`T=16`, `-32.3 GiB` vs dense `T=16`!)** | **`-99.1 ms` @ `T=16`** | **`~2.34 ms`** | **`~255–265 ms` @ `512² T=16`** | **`~4,350–4,550`** (`4-st T=8+16`) | **`~42.3 GiB` (`T=16`)** |
| **`s9_ult2_nvfp4_cudnn_fp8`** (`#1` SPRINT `3:1`, `ec5f145`) | `100.6 / 145.3 / 123.6 ms` *(256²: `74.2 ms`; `1,456` st!)* | `36.83 GiB` (`-24.91`) | `~-60 ms` | `~2.45 ms` | `~124–129 ms` (`1.54–1.60×`) | `~4,650–4,840` (`+1,720`) | `~25–27 GiB` (`-28..30`) |
| **`a12_sprint_ps4x_swa`** (`SPRINT 3:1 + PS4x + fused_gn_gelu + TrunkCG + SWA`, `eb087db`) | **`80.6 / 116.7 / 102.2 ms` (`2.001×`!)** | **`29.73 GiB` (`-32.01`!)** | **`-80.2 ms`** | **`~2.40 ms`** | **`~108.8 ms`** (**`1.83×`**!) | **`~5,515`** (**`+2,495`**!) | **`~18.4 GiB`** (`-36.6`!) |
| *Wave-4 `s9_lossless`* (`S9-CG`, `701f844`) | `106.0 / 168.6 / 143.5 ms` (`1.425×`) | `35.02 GiB` (`-26.72`) | `-38.9 ms` | `~2.45 ms` | `~150.1 ms` (`1.32×`) | `~4,000` (`+980`) | `~24.3 GiB` (`-30.7`) |
| *Wave-4 `s9_asymkv_champ`* (`S9-CG+AsymKV`, `eb087db`) | `99.6 / 153.1 / 131.7 ms` (`1.553×`) | `34.70 GiB` (`-27.04`) | `-50.7 ms` | `~2.45 ms` | `~138.3 ms` (`1.44×`) | `~4,340` (`+1,320`) | `~24.0 GiB` (`-31.0`) |
| *Legacy `s6_lossless`* (`f488fab`) | `107.7 / 171.5 / 146.0 ms` (`1.401×`) | `50.34 GiB` (`-11.40`) | `-36.5 ms` | `~2.45 ms` | `~152.5 ms` (`1.30×`) | `~3,930` (`+910`) | `~39.6 GiB` (`-15.4`) |

---

## 4. Verified Real-Data Convergence Parity Summary

- **`S10` Pure Lossless (`7285e23`) on real `train_v4` `512²`:** **`152.86 ms`** (`dec 18.65 -> 7.47 ms` `2.50×`!), step-0 `Δ = 0.000021`, `267/267` exact gradient parity, `17/17` original `GroupNorm` intact!
- **`opt_wave3_syrk_ns` (`bba28c3` / `b3e4db7`):** `0.0` exact bitwise upper-tri SYRK symmetry, orthogonalization strictly closer to `||Q^T Q - I||_F = 0` than cuBLAS, **`72/72` optimizer tests passing on live `6c29c46`** (`pre/post_aux_conv_opt` + `steady_mono_graphs`), `-1.57 ms` (`BF16`) / `-1.99 ms` (`FP8`) on `S10-CG` (`+0.00 GiB` VRAM in BF16!).
- **100-Step Real `train_v4` `512²` + `96` Stratified `val_videos` Clips (`convergence_parity_report.md`):**
  - **`s6_lossless` vs `baseline`:** Mean last-10 train loss `2.244419` vs `2.244398` (`Δ = +0.000021` / `0.0009%`), live val loss `2.3397` vs `2.3477` (`-0.0080`), `0 / 0` steady/cooldown recompiles.
  - **`s6_late_tail_swa` vs `s6_lossless`:** Mean last-10 train loss `2.244385`, `-3.69 GiB` peak VRAM, SWA val loss `2.3182` (beating all 3 `PowerModelEMA` sigmas), bit-exact `0.0` restore.
- **Full `180s` `1,883`-Track Dual-Val & Native `T=16` Leaderboard:** See [`gb300_frontier_archs/WALNUT_GEN7_PROMOTION_SPEC.md`](../../gb300_frontier_archs/WALNUT_GEN7_PROMOTION_SPEC.md) for the complete Track 2 proof across `ult1..ult5`, `arm0..arm14`, `champ1/2`, `t16_arm5/6`, and `CorrYaad-ETTT` (`yaad_arm4/5/6`).

---

## 5. Verification Commands

```bash
source /home/catid/video_model/gb300_speedup_lab/infra/env.sh

# 1. Full Gen-7 S10 + Ult3 + Ult5 (T=8<->T=16) + S9 + Ult2 + SPRINT + 8-GPU lifecycle suite on GB300:
/home/catid/video_model/gb300_speedup_lab/infra/gpu_lock.sh \
  "$GB300_PYTHON" -m pytest -v /home/catid/video_model/gb300_speedup_lab/tests/test_walnut_dropin.py

# 2. Reproduce any 100-step real train_v4 parity run (~36–43s each):
/home/catid/video_model/gb300_speedup_lab/infra/gpu_lock.sh \
  "$GB300_PYTHON" /home/catid/video_model/gb300_speedup_lab/walnut_dropin/convergence_parity.py \
  --config s6_lossless --steps 100 --val-batches 24
```
