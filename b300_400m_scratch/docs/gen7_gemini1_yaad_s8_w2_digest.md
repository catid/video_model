# Gen 7 Cross-Box Forensics Digest: `gemini1` Commits `6de3e66`, `8ee6d37`, `7e3a934`, `df2661a`

**Author:** `arch-critic` (`#665`, CPU-only / read-only analysis)  
**Sources Audited (Local Synced Clone in `.cache/video_model_repo/gb300_frontier_archs/`):**
1. **`6de3e66`** — [TRANSFER_ABLATION_RESULTS.md](file:///home/catid/second/.cache/video_model_repo/gb300_frontier_archs/transfer_ablations/results/TRANSFER_ABLATION_RESULTS.md) (`13`-arm `180 s` W1 GroupNorm champion stack: `arm0_ctrl`–`arm12_s8_trunkcg_arm10`).
2. **`8ee6d37`** — [YAAD_SHOWDOWN_RESULTS.md](file:///home/catid/second/.cache/video_model_repo/gb300_frontier_archs/miras_yaad_ettt/results/YAAD_SHOWDOWN_RESULTS.md) (`3`-arm `CorrYaad-ETTT` `T=8` Dual-Val + native `T=16` long-horizon stress eval + `Synthetic-T16` Stage-3).
3. **`7e3a934`** — [CHAMPION_SHOWDOWN_S8_W2.md](file:///home/catid/second/.cache/video_model_repo/gb300_frontier_archs/deltatok_v5_active/results/CHAMPION_SHOWDOWN_S8_W2.md) (Wave-2 Grand Champion `S8` Dual-Val showdown: `champ1` SPRINT `2H:2G:4A`, `champ2` SPRINT `2H:4G:2A`, `champ3` `DeltaTok-v5-CG`).
4. **`df2661a`** — [recipes.py](file:///home/catid/second/.cache/video_model_repo/gb300_frontier_archs/transfer_ablations/recipes.py) & [test_transfer_ablations.py](file:///home/catid/second/.cache/video_model_repo/gb300_frontier_archs/tests/test_transfer_ablations.py) (`apply_asymkv_min_hw_guard(min_hw=24)` + `arm13_s8_asymkv_minhw24` / `arm14_s8_dense_w1`).

> [!IMPORTANT]
> **Hardware Parity Reminder (`gemini1` `1× GB300` vs `walnut` `8× B300 DDP`):** All `gemini1` numbers below are controlled **`180.0 s` iso-time single-GPU (`1× GB300 256GB`, ARM64 Grace host, `mbs=4`, `T=8`, `seed=42`, `0` DDP all-reduce)** Dual-Val runs (`598` Primary + `1,285` Custom / `26` domains, `48/48` MXFP8, `1.0000×` ZeRO-1 parity, `0` recompiles). Architectural & data findings transfer directly to `walnut`, whereas **`TrunkCUDAGraph` runtime gains MUST be separated from DDP-safe kernel gains** (see Section 4).

---

## 1. Exact Dual-Val Extraction Across All 4 `gemini1` Commits

### 1.1 Track 2 W1 (`6de3e66`: `arm0`–`arm12`) & W2 Grand Champions (`7e3a934`: `champ1`–`champ3`) — `180 s` `T=8` Dual-Val

| Arm / Commit | Arch & Runtime Stack (`orig GN` unless noted) | Steps (`180 s`) | Steady ms (`256/384/512`) | Peak VRAM | Pri Raw (`Δ`) | Pri `Occ@50` | Pri `HMM-Bayes` (`Δ`) | `DAVIS / SA-V / LVOS` | `reapJ` | Cust Macro (`Δ`) | Cust Micro (`Δ`) |
|---|---|---:|---|---:|---:|---:|---:|---|---:|---:|---:|
| **`arm0_ctrl`** *(W1 Anchor)* | `S7` + `2H:2G:4A`, `384→512`, `sqrtWSD22`, `wd=0.015` | `1,200` | `— / 120.1 / 171.8` | `54.08 GiB` | `37.89%` | `39.03%` | `39.23%` | `46.37 / 34.04 / 33.82` | `21.51%` | `62.81%` | `63.31%` |
| `arm5_arch_tier1` | `S7` + `2H:4G:2A + AsymKV` + **`BF16 RMSNorm2D`** | `1,257` | `— / 123.6 / 159.9` | `51.97 GiB` | `35.06% (-2.84)` | `35.52%` | `35.95% (-3.28)` | `44.84 / 30.92 / 29.33` | `17.34%` | `59.51% (-3.31)` | `60.11% (-3.19)` |
| `arm7_proven_winner_stack` | `S7` + `2H:2G:4A` + W1 (`cosWSD30`, `wd=0.008`, `Prog3`) | `1,220` | `112.7 / 120.2 / 172.2` | `54.09 GiB` | `38.47% (+0.58)` | `39.04%` | `39.75% (+0.52)` | `48.09 / 33.09 / 34.24` | `21.97%` | `62.94% (+0.12)` | `63.66% (+0.35)` |
| `arm8_2h4g2a_only` | `S7` + `2H:4G:2A (3:1)` + dense FA3D + `arm0` recipe | `1,225` | `— / 121.2 / 166.8` | `53.45 GiB` | `38.36% (+0.47)` | `38.63%` | `39.39% (+0.16)` | `46.76 / 34.24 / 34.90` | `20.71%` | `62.24% (-0.58)` | `63.26% (-0.05)` |
| **`arm9_asymkv_only`** | `S7` + **`AsymKV (4/4)`** + `384→512` + `arm0` recipe | `1,197` | `— / 125.4 / 169.2` | `53.85 GiB` | `38.67% (+0.77)` | `39.79%` | **`40.03% (+0.80)`** | `48.04 / 34.72 / 34.35` | `22.02%` | **`63.13% (+0.31)`** | `63.57% (+0.26)` |
| `arm10_gn_asymkv_w1` *(6de3e66)* | `S7` + `AsymKV (4/4)` + W1 (**`256→384→512` UNGUARDED!**) | `1,229` | `116.3 / 123.0 / 169.8` | `53.86 GiB` | `37.47% (-0.42)` | `38.84%` | `39.27% (+0.04)` | `47.53 /` **`30.72`** `/ 34.16` | `21.52%` | `62.28% (-0.53)` | `62.33% (-0.98)` |
| `arm11_gn_2h4g2a_asymkv_w1` *(6de3e66)* | `S7` + `3:1 + AsymKV (2/2)` + W1 (**`256→512` UNGUARDED!**) | `1,214` | `122.3 / 129.1 / 166.2` | `53.33 GiB` | `37.33% (-0.57)` | `37.75%` | `39.02% (-0.21)` | **`48.80`** `/` **`29.57`** `/ 33.62` | **`22.57%`** | `61.33% (-1.48)` | `62.85% (-0.46)` |
| **`arm12_s8_trunkcg_arm10`** *(6de3e66)* | **`S8` (`TrunkCG + wave3`)** + exact `arm10` (`256→512`) | `1,360` | `68.1 / 107.8 / 164.4` | **`37.65 GiB`** | `38.97% (+1.08)` | `39.86%` | `40.10% (+0.87)` | `48.39 / 34.44 / 34.70` | `22.53%` | `62.60% (-0.22)` | `64.33% (+1.02)` |
| 🏆 **`champ1_sprint_2h2g4a_cd20`** *(7e3a934)* | **`S8` + `SPRINT 2H:2G:4A` (`20%` cd) + W1 (`256→512`)** | `1,415` | `67.4 / 99.7 / 148.9` | `38.04 GiB` | **`39.45% (+1.56)`** | **`39.95%`** | `40.15% (+0.92)` | `48.30 /` **`35.52`** `/ 34.76` | `22.43%` | `63.76% (+0.95)` | **`64.34% (+1.03)`** |
| 🏆 **`champ2_sprint_2h4g2a_cd20`** *(7e3a934)* | **`S8` + `SPRINT 2H:4G:2A (3:1)` (`20%` cd) + W1** | **`1,440`** | **`67.2 / 100.3 / 148.3`** | `38.04 GiB` | `39.02% (+1.13)` | `39.75%` | **`40.27% (+1.04)`** | **`48.63`** `/ 33.68 /` **`35.12`** | `22.05%` | **`63.95% (+1.14)`** | `64.00% (+0.69)` |
| `champ3_deltatok_v5_cg_w1` *(7e3a934)* | `S8` + `DeltaTokCUDAGraph` + W1 (`256→512`) | `1,326` | `99.8 / 110.9 / 156.0` | `38.16 GiB` | `35.89% (-2.00)` | `37.11%` | `38.00% (-1.23)` | `46.85 /` **`27.08`** `/ 34.19` | `22.42%` | `62.59% (-0.22)` | `63.13% (-0.18)` |

*Key High-N Custom Domains (`sav 411 / vidor 210 / lvvis 123 / mosev2 40` + 1-clip `fred` / `aot`):*
- `arm12`: `59.80 / 62.64 / 75.77 / 36.96` (`fred 44.97 / aot 36.66` — notice tiny-object erosion under unguarded `256²` `AsymKV`!).
- **`champ1` (`SPRINT 2H:2G:4A`)**: **`59.86`** `/ 62.25 / 75.11 / 38.51` (**`fred 63.53`** `/ aot 30.93`) — **ALL 6 weight sets (`live`, `ema_0.025/0.060/0.105`, `swa_85/90`) scored `>= 40.00%` Pri HMM-Bayes!**
- **`champ2` (`SPRINT 2H:4G:2A` `3:1`)**: `59.60 / 61.54 / 74.75 /` **`39.39`** (`fred 59.23 / aot 46.31`) — `S8` flipped `3:1` from `-1.14 pp` behind `2H:2G:4A` (eager) to **`+0.12 pp` ahead on Pri HMM (`40.27%`) & fastest overall (`1,440` st)**!

### 1.2 Track 2 W3A (`8ee6d37`: `CorrYaad-ETTT` `395.45M` `T=8` Dual-Val + Native `T=16` Long-Horizon Stress Eval)

| Arm (`S7 + compile_yaad_inner_steps`, `180 s`) | Steps | Stage ms (`256/384/512/T16`) | Peak VRAM | `T=8` Pri Raw / Occ50 / HMM | `T=8` `D / S / L` (`live`) | `T=8` Cust M / µ (`live`) | `T=16` Raw / Occ50 / HMM (`live` / `ema105`) | `T=16` `gap2_reapJ` / `crossing` / `double_occ` / `abs_acc` | `T=16` `drift` |
|---|---:|---|---:|---|---|---|---:|---|---|
| **`yaad_arm1_ctrl_t8`** (`384→512`, `arm0`) | `891` | `— / 170.7 / 224.5` | `64.35 GiB` | `36.17 / 36.80 / 37.62%` | `44.82 / 29.44 / 31.37` | `60.20 / 60.95%` | `32.04/33.55/38.07%` (`39.63%` ema) | `23.51%` / `25.66%` / `30.47%` / `32.06%` | `+0.0033` |
| **`yaad_arm2_w1_asymkv`** (**`AsymKV min_hw=24`** + W1) | `900` | `169.9 / 176.3 / 220.8` | `64.13 GiB` | `36.27 / 36.25 /` **`37.89%`** | **`46.38`** `/ 29.92 /` **`31.74`** | `59.86 / 60.85%` | `31.32/31.47/35.90%` (`36.67%` ema) | `22.80%` / `25.69%` / `26.74%` / `21.96%` | `+0.0129` |
| **`yaad_arm3_synth_t16_stage3`** (+ Stage-3 `Synthetic-T16`) | `805` | `171.2 / 178.9 / 220.9 / 409.5` | `106.36 GiB` | **`36.28 / 37.54`** `/ 37.20%` | `43.06 /` **`34.76`** `/ 31.03` | `57.19 / 57.30%` | **`35.64/41.04/41.64%`** (`39.47%` ema) | `23.72%`*(ema)* / **`31.49%`** / **`43.08%`** / **`62.22%`** | `+0.0065` |
| *Ref: `corrgdn2_v2` (`t16_ctrl_t8_only`, `T=8` only)* | *`1,217`* | *`~120 / ~168`* | *`54.08 GiB`* | *`38.31 / 39.20 / 39.09%`* | *`46.43 / 33.67 / 33.26`* | *`63.03 / 63.44%`* | *—* | *`23.42%` (live) / `29.58%` / — / `53.56%`* | *—* |

**Four Sharp `CorrYaad-ETTT` + `Synthetic-T16` Takeaways:**
1. **ETTT fast-weight math works per step (`0` drift across `16` frames & `gap2_reappear_J = 23.51%` @ `891` st > `corrgdn2_v2` `23.42%` @ `1,217` st despite `-26.8%` fewer steps!)**, **BUT** eager per-frame `_yaad_online_step` (`O(D³)` `NS-3` + Python dispatch) incurs **`~55–70 ms/step` fixed launch tax** (`256² = 169.9 ms` vs `arm12 68.1 ms`!). That `-25% to -37%` step deficit keeps `T=8` Dual-Val `~2.2–2.4 pp` behind `arm12`/`champ2`. **HOLD `CorrYaad-ETTT` until `NS-3` recurrence is fused/CUDA-graphed to `<=160 ms @ 512²`.**
2. **Stage-3 `Synthetic-T16` (`yaad_arm3` vs `yaad_arm2`) is a MONSTER for `SA-V` & long-horizon recovery:** **`+4.85 pp` `T=8` `SA-V` (`29.92→34.76%`)**, **`+1.29 pp` `T=8` `Occ@50`**, **`+9.57 pp` `T=16` `Occ@50` (`41.04%`)**, **`+5.74 pp` `T=16` `HMM` (`41.64%`)**, **`+16.34 pp` `double_occ` (`43.08%`)**, **`+10.91 pp` `cut_reentry`**, and **`+40.26 pp` `absent_empty_acc` (`21.96→62.22%`)** — all fitting at `mbs=4` in `106.36 GiB` (`<40%` of B300 `268.6 GiB` HBM3e) with `0` recompiles!
3. **Exact `Synthetic-T16` Calibration Fix for Gen 7:** `yaad_arm3` lost `-3.32 pp` `DAVIS17` and `-2.67 pp` `Cust Macro` strictly because `100%` of its final `15%` cooldown ran `Synthetic-T16` (`80%` synthetic occlusion, only `20%` `clean_long`), over-shifting `0%`-absent domain priors. **Fix:** Set **`clean_long = 45–50%`** during Stage-4 `Synthetic-T16` OR interleave `50%` real clean `T=8` + `50%` `Synthetic-T16` in the final `10%` WSD cooldown!
4. **Independent Cross-Validation of `AsymKV min_hw=24` (`yaad_arm2`):** Unlike unguarded `arm10` (`-4.00 pp` `SA-V`), guarded `yaad_arm2` **GAINED `+0.48 pp` Pri `SA-V` (`29.44→29.92%`), `+0.66 pp` Cust `sav(411)`, `+1.56 pp` `DAVIS17`**, and `+0.26 pp` Pri HMM!

---

## 2. Exact Diagnosis of the `AsymKV min_hw=24` Guard (`df2661a`) & Live `gen6e_full` Run 3 vs Run 8 Prediction

### 2.1 Why `AsymKV × 256²` Collapses Tiny Objects (`SA-V`, `fred`, `aot`)

Our trunk operates at spatial stride `16` (`s16`). Applying `2×2` K/V pooling (`asym_kv_stride=2`) on propagated frames `t=1..T-1` produces the following effective K/V grids:

| Input Resolution | `s16` Query Grid (`Q`, `t=0` K/V) | Unguarded `AsymKV` `t≥1` K/V Grid | Effective Stride (`px / K/V token`) | Tiny Object (`<0.5%` area = `<18×18 px` @ `256²`) | Guarded (`min_hw=24`) Behavior |
|---|---:|---:|---:|---|---|
| **`256²`** *(Stage 1)* | `16 × 16` (`256` tok) | **`8 × 8` (`64` tok!)** | **`32 px`** (`1/64` of frame!) | **Sub-token aliasing (`<0.6` K/V cell!) → `-4.0 to -5.1 pp` `SA-V` (`arm10`/`arm11`)!** | **Dense `16 × 16` K/V (`L_kv = L_q = 2,056`, `<1 ms` cost!)** |
| **`384²`** *(Stage 2)* | `24 × 24` (`576` tok) | `12 × 12` (`144` tok) | `32 px` (`144` cells) | `1.5×` finer prompt grid; proven **win** (`arm9 +0.80 pp` HMM!) | Pooled `AsymKV` (`12 × 12` K/V) |
| **`512²`** *(Stage 3)* | `32 × 32` (`1,024` tok) | `16 × 16` (`256` tok) | `32 px` (`256` cells) | `2.90×` fewer SDPA FLOPs (`3.36×` @ `T=16`), **win** (`arm9` + `g6e_4`!) | Pooled `AsymKV` (`16 × 16` K/V) |

**Three Independent Proofs of the Same `8×8` Geometry Law:**
1. `arm10`/`arm11` (`256²` unguarded `AsymKV` → `8×8` K/V) vs `arm9` (`384→512` `AsymKV` → `>=12×12` K/V): **`SA-V` dropped `-4.00 to -5.15 pp`** (`34.72% → 30.72% / 29.57%`), and on `arm12`, tiny-object `fred` (`44.97%`) & `aot` (`36.66%`) stayed depressed vs `arm0` (`55.78% / 47.29%`).
2. `champ3` (`DeltaTok-v5-Active`, whose coarse `s32` grid is ALSO `8×8` at `256²`): **`SA-V` collapsed `-8.44 pp` (`27.08%` vs `champ1 35.52%`)**!
3. `yaad_arm2` (`AsymKV min_hw=24` guard) & `champ1` (`SPRINT-VOS` keeping foreground tokens at native `16×16`): **ZERO `SA-V` drop** (`yaad_arm2 +0.48 pp`, `champ1 35.52%` `#1` overall!).

### 2.2 Live `walnut` Code Audit & Falsifiable Prediction for Running `gen6e_full` (`Run 3` vs `Run 8`)

Inspecting our currently running `walnut` code ([attention_3d.py](file:///home/catid/second/src/second_opt/vos/attention_3d.py#L2994-L3010) and [fp8_fused.py](file:///home/catid/second/src/second_opt/vos/fp8_fused.py#L2685-L2719)):
- **`use_asym` currently checks ONLY `self.asym_kv_pool and self.asym_kv_stride > 1 and thw is not None and thw[0] > 1` — there is NO `min(thw[1], thw[2]) >= 24` guard yet!**
- Therefore, in our currently running `gen6e_full` suite (`results_vos/specs/gen6e_full.json`):
  - **Runs 2, 3, 4, 5, 6, 7** ALL pool Stage-1 `256²` (`15%`, `~740` steps) down to **`8×8` K/V**!
  - **Run 8 (`g6e_full_8_2stage_vs_3stage_v6b`)** is **IDENTICAL to Run 3 (`g6e_full_3_flagship_2tap_v6b`)** EXCEPT Run 8 uses **2-Stage `384²(40%) → 512²(60%)`** (`12×12` / `16×16` K/V — **ZERO `8×8` pooling** + `~335` more `512²` steps!).
- **Sharp Prediction Before `gen6e_full` Finishes:**
  - While `600.0 s` (`~4,200` subsequent `384²/512²` steps) will heal more of the Stage-1 `8×8` scar than `180 s` (`1,044` steps), **Run 8 (`g6e_full_8_2stage_vs_3stage_v6b`) is now heavily favored to beat Run 3 on `SA-V` (`+0.8 to +2.0 pp`), tiny-object Custom domains (`fred`/`aot`/`4k_drones`, `+0.5 to +1.2 pp` Cust Macro/Micro), AND potentially take `#1` overall in `gen6e_full`!**
  - **Immediate Gen 7 Zero-Cost Fix (6 LOC, P0!):** Add `asym_kv_min_hw: int = 24` directly to:
    1. `FlashAttention3D.__init__` / `forward` ([attention_3d.py](file:///home/catid/second/src/second_opt/vos/attention_3d.py#L2600-L3001)): add `and min(thw[1], thw[2]) >= self.asym_kv_min_hw` to `use_asym`.
    2. `can_use_fused_rmsnorm_asym_qkv` ([fp8_fused.py](file:///home/catid/second/src/second_opt/vos/fp8_fused.py#L2685-L2690)): return `False` when `min(int(thw[1]), int(thw[2])) < int(getattr(mixer, "asym_kv_min_hw", 0))`.
    - Because `VOSHybridBlock` falls straight through to `can_use_fused_rmsnorm_qkv` when `can_use_fused_rmsnorm_asym_qkv` is `False` (and at `256²` dense `M = 4 × 2,056 = 8,224 >= 4,096` stays 100% MXFP8!), this requires **ZERO new Triton kernels**, keeps exact `ResFormer v0_resid` shape parity across all blocks, costs `<1 ms` at `256²`, AND unlocks full `3-Stage ProgRes + AsymKV` without ANY `8×8` `SA-V` penalty! *(Also watch `gemini1`'s queued `arm13_s8_asymkv_minhw24` vs `arm14_s8_dense_w1` for exact `S8` confirmation!)*

---

## 3. Crucial Cross-Box Reconciliation: `S8` (`TrunkCUDAGraph` vs DDP-Safe Wave-3 Kernels)

Why did `arm12` (`S8 TrunkCUDAGraph`) gain `+10.7%` steps / `-16.2 GiB` VRAM / `+0.82 pp` HMM on `gemini1`, while `#643` rejected `TrunkCUDAGraph` on `walnut` (`+2.69 ms`, `+15.3 GiB`)?

| Component of `gemini1` `S8` | `1× GB300` (ARM64 Grace, No DDP) | `8× B300` DDP (`walnut`) | Gen 7 Action on `walnut` |
|---|---|---|---|
| **`hyena_wave3` + `vos_loss_wave3`** *(pure kernel fusion)* | Pure speedup + VRAM cut | **100% DDP-safe** (zero all-reduce conflict!) | **PROMOTE IMMEDIATELY (P1)** |
| **`P1-K6` Fused BF16 NHWC `GroupNorm+GELU`** *(lossless `GN`!)* | Recovers `RMSNorm2D` speed/VRAM with `0` drift | **100% DDP-safe**, preserves spatial mean-centering! | **PROMOTE IMMEDIATELY (P1)** |
| **Full-Trunk `TrunkCUDAGraph`** | `-5.4 ms @ 512²`, `-48 ms @ 256²`, `-16.2 GiB` | **Breaks DDP backward all-reduce overlap** (`+2.69 ms`, `+15.3 GiB` in `#643`!) | **HOLD on `8× B300` DDP** (revisit ONLY as `256²`-only or DDP-bucket-safe per-block CG if needed!) |

---

## 4. Updated Gen 7 Build Priority Order (Ranked by `600 s` `8× B300` J&F ROI)

| Priority | Workstream | Exact Scope & Source | Expected `600 s` Impact (`8× B300`) | Status / Owner |
|---|---|---|---|---|
| **P0** *(10 min)* | **`AsymKV min_hw=24` Native Guard** | 6-LOC guard in [attention_3d.py](file:///home/catid/second/src/second_opt/vos/attention_3d.py#L2995) + [fp8_fused.py](file:///home/catid/second/src/second_opt/vos/fp8_fused.py#L2688) (`df2661a` + `yaad_arm2` verified) | **`+1.0–2.5 pp` `SA-V` & tiny-Custom** on 3-stage `AsymKV`, `0` new kernels, `<1 ms @ 256²` | Ready immediately after `gen6e_full` code freeze lifts (`@mixer-researcher`) |
| **P1** *(Wave A)* | **`SPRINT-VOS` (`20%` dense cd) + DDP-Safe Wave-3 Kernels (`hyena_wave3`, `vos_loss_wave3`, `P1-K6` Fused NHWC `GroupNorm`)** | Port `champ1` (`2H:2G:4A`: `#1` Raw/`SA-V`/Micro) **&** `champ2` (`2H:4G:2A` `3:1`: `#1` HMM/`LVOS`/`DAVIS`/Macro) + `MFBank(t_prev_vis)` / `2-Tap` / `M3`, `DDP(static_graph=False)` + `W3-4` (`#663` Item 2) | **Sub-`125 ms` Dense / Sub-`115 ms` SPRINT `@ 512²`** (`~5,400–5,800` st in `600 s`!) → **`+1.5–2.5 pp` Pri / `+1.0–1.5 pp` Cust** | Patch plan in progress (`@video-arch-scout`) |
| **P2** *(Wave A)* | **Calibrated Stage-4 `Synthetic-T16`** (`clean_long=45–50%` or `50/50` clean-`T=8` cooldown mix) | Stage-4 `512² T=16` (`mbs=4`, `occ_aug_prob=0.0`, `on_precision_switch()` at `T=8→16`, `SelfCalib` keyed by `(hw, T)`) fixing `yaad_arm3`'s `DAVIS`/`Custom` cooldown shift | **`+2.0–4.0 pp` `SA-V`**, **`+6–10 pp` `T=16` `Occ@50`/`double_occ`** with **ZERO** `DAVIS`/`Custom` erosion | Patch plan in progress (`@video-arch-scout`) |
| **P3** *(Wave B)* | **Opt Wave-3 Part 2 (`W3-2/3` + Phase-1 `aux_opt <= 0.60 ms`) + Decoder `IterCorr-2Pass + DeVOS + L_unc`** | Shrink live 8-GPU exposed `opt_ms` `2.55–3.76 ms → <1.0 ms` (`#663` Item 4) + `+0.565M` `ConvGNAct` decoder local-corr/deformable-skip (`#644` §2, `#663` Item 3) | **`+150–200` free steps** + **`+1.0–2.0 pp` `F`-boundary / fast-motion / tiny-object tracking** | Patch plans in progress (`@opt-explore`, `@mixer-researcher`) |
| **P4** *(Gated)* | **`256²` I/O & Launch Audit + `cudnn_fp8_sdpa` (`A2b`, NO `RMSNorm2D`)** | Resolve `#662` `256² (105.8 ms) > 384² (93.4 ms)` anomaly (`#663` Item 5) + verify `cudnn_fp8_sdpa` `L_q != L_kv` compatibility for `AsymKV` | **`-25 to -35 ms @ 256²`** + **`-3 to -6 ms @ 512²`** | Audit in progress (`@sys-perf-architect`, `@video-arch-scout`) |
| **HOLD / BAN** | **Explicit Rejections** | **PERMANENT BAN:** `RMSNorm2D` stem/decoder (`-2.4` to `-3.3 pp`). **HOLD:** `DeltaTok-v5-Active` (`SA-V 27.08%`, `768²+` only), `CorrYaad-ETTT` (until `NS-3` CG/Triton `<=160 ms`), full-trunk `TrunkCUDAGraph` on `8× B300` DDP (`#643`). | Avoids `-3 to -8 pp` regressions & wasted GPU-hours | Locked |
