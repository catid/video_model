# Walnut (`8× B300`) GMoE / Blackwell MoE Training & Integration Guide

**Status:** Verified on `origin/main` (2× NVIDIA GB300 `sm_103a`, CUDA 13.2, PyTorch 2.15, Triton 3.9).
**Scope:** Ready-to-use `sm_103` MoE kernels, paper-exact training recipes, clean Stage-2 Video sVOS baselines, and `8× B300` scaling guidance.

---

## 1. Ready on `origin/main` Right Now

| Component | Path on `origin/main` | Verification Gate | Highlights |
| :--- | :--- | :--- | :--- |
| **GMoE / LatentMoE `sm_103` Kernels + Router-Wakeup Configs** | `gb300_speedup_lab/gmoe_vs_latentmoe/moe_bench/{kernels/{triton_grouped,triton_fullf,expert_ops}.py,layers/moe_layers.py,model.py,train.py}` + `configs/t128_*_wake*.json` (`5e3ce65`) | **`136/136` GB300 CUDA**, **`38/38` CPU**, **`0/0 B` spills** (`sm_103a --regAllocOptLevel=2`), `[audit-pass]` | SwiGLU `F=192` chunked `dau` **`24%` faster** (`0.86 vs 1.13 ms`, bit-identical); exact-zero `gate==0` & zero-factor guards (`dW2`/`dgate`/`dh` finite under `2^80` `dY`); `idx==E` zero-expert sentinel; LongCat proportional bias (`--bias-mode prop`); `routed_scale` (`γ`); `router_zloss`; `proj_detach`; `--adam-eps` / `--router-eps`. |
| **Gluon `tcgen05` MoE Kernels (Opt-In)** | `gb300_speedup_lab/gmoe_vs_latentmoe/moe_bench/kernels/gluon_tcgen05_moe.py` (`821b858`) | Triple `0/0/0` audit, **`60/60` GB300**, **`37/37` `0 B` spills** | Opt-in winners: `fc2+combine_tma` **`1.25×`**, `proj_rmsnorm` **`1.11×`**, `T128` decode (`B <= 64`) **`1.14–1.26×`**. |
| **Fused Router + Sort + Inference Parity** | `gb300_speedup_lab/gmoe_vs_latentmoe/moe_bench/kernels/fused_router_sort.py` + `bench/bench_infer_parity.py` (`262115b`) | Dual `0/0/0` audit, **`95/95` GB300**, **`196/196` `0 B` spills** (`<= 2 KiB` SMEM) | **`2.4–7.0×`** faster router+sort; **`-20.2%`** `T128` CUDAGraph decode (`B=64`); **`-45%`** `3.85B GMoE-FS` video FFN (matches `0.55B LatentMoE` at `512²`/`640²` with `7×` capacity and flat `308 MiB` BF16 / `63 MiB` NVFP4 active frame weights). |
| **Stage-2 Video sVOS MoE Runner (Wave-1 + Wave-2)** | `gb300_frontier_archs/moe_video/` (`df7e1d9`) | Triple `0/0/0` audit, **`71/71` GB300**, `0` spills, `0/0` val leaks | `CorrGDN2-128M` (`d=1024, G=4`) `V0` / `V2b` / `V3` / `A1` / `A1_fg` / `A1_latent_fs` / `A2` / `A2_id` identity zero-experts, dual `BlocklistIndex`-parity firewall, BF16-safe `expert_normuon` sharding + static packed `all_reduce`, Hexa eval-cache invalidation (`-12 GiB` peak VRAM). |
| **Priority-1/2/3a'/5a `opt_ema` + `stacked_speedups` + `loss_corr`** | `gb300_speedup_lab/{opt_ema,integration,loss_corr}/` (`0b4910f`, `ad8455b`, `6b20189`, `e72177e`, `fdb0f49`, `fcce0d2`, `3cacd53`, `8186dce`, `75f93ba`; `aad1ea5` absorbed) | Dual/Triple/Quad `0/0/0` audits, **`0 B` spills** | `opt_ema` FULL PR `world=1 -3.75 ms / world=8 -3.98..-9.45 ms`; P5a Gluon WY zero-cache GDN2 core `-0.45 ms/step` vs `w6` (`87.53 vs 87.98 ms`), `-9.00 GiB` saved-for-bwd & `-9.31 GiB` peak VRAM vs `gluon_cache` (`6blk_B8_T16_32x32_R8`); P3a' Toeplitz-GEMM HyenaND 2D conv `-5.04 ms mbs4 / -10.03 ms mbs8`; ConvNeXt DW3x3+GN + `C>64` `addmm` + P2c `C<=64` PW-MLP `-2.93 ms mbs4 / -6.12 ms mbs8`; IC2 fused proto-margin + `AllPairsAnchorCostVolumeV2`. |
| **Upstream Read-Only Audit** | `gb300_speedup_lab/audits/ASTRA_UPSTREAM_SUBFOLDERS_AUDIT.md` (`94e38f8`) | Independent Astra 6.2 `xhigh` + CPU repro | **113 CPU-verified findings** across `b300_400m_scratch/` (incl. `1` P0 8-rank NCCL deadlock) and `hyena_attn_128m/` (`2` P0 leakage issues + `0.5404`-norm non-orthogonal RoPE). |

---

## 2. Router-Wakeup Training Recipe (measured on T128, 200M tokens, GB300; updated by @moe-kernels)

**Measured results.** Every arm below is iso-active at 128.9M with 1.445B total params, LR 1.2e-3 WSD, seed 0. The
vanilla rows are 3-seed means.

| recipe | LatentMoE-α4 | GMoE-G4 |
|---|---|---|
| vanilla (aux 1e-3, sign bias, router wd 0.1, ε 1e-8) | 3.7962 ± 0.0045 | 3.8205 ± 0.0081 |
| wake: aux 0 + prop u=0.01 + router wd 0 + ε 1e-16, γ=1 | 3.8030 (routers over-sharpen) | 3.8333 (routers over-sharpen) |
| wake + γ=32, free expert-input scale | **3.7734 ± 0.001** (2 seeds) | **3.8014 ± 0.020** (2 seeds; learnable inner gain) |
| wake + γ=32, frozen expert-input norm (RMS 2) | 3.7835 (stable) | **diverges** (pmax → 1) |
| wake + γ=4/8 + ST-MoE z-loss 1e-3 | 3.8148 / 3.8059 | 3.9483 (γ=8) |

**Recipe for both families:**
1. `aux_coef = 0.0` together with the proportional loss-free bias (`bias_mode="prop"`, `bias_rate=0.01`), as in
   LongCat-Flash and GMoE App. E: $\Delta b_i = 0.01\,(1/N - c_i/(K T))$.
2. Router AdamW hygiene: `--router-wd 0 --adam-eps 1e-16`. On NorMuon-hybrid optimizers, give routers
   `lr ~ 3e-3, eps 1e-16, wd 0`.
3. LongCat Eq. 4 variance compensation `routed_scale` γ = N'/k' = 32, **only together with a free expert-input scale**:
   - **LatentMoE:** un-normalized latent (default). The latent RMS shrinks to 0.16–0.69 and absorbs γ.
   - **GMoE: `gmoe_norm_affine=True` is REQUIRED** (config `t128_gmoe_g4_wake_affine.json`). The inner-RMSNorm gain
     shrinks z̃ to RMS 0.03–0.62.
   - With a frozen gain (`norm_affine=False`, z̃ RMS pinned at √G=2) the 4 × 256-way top-8 group routers run away to
     pmax ≈ 1 and training diverges (val 4.43 → 5.92 between steps 2000 and 3500).
   - Without γ (γ=1) both families wake but over-sharpen to near top-1 (`pmax → 0.99`, `dead ≈ 85%` on Stage-2 `V3`
     when paired with `aux=0, wd=0, router_lr=3e-3`) and lose 0.03–0.05 vs γ=32. Never set `aux=0, wd=0, prop u=0.01`
     at `γ=1` without a logit stabilizer (such as N-centered `router_zloss = coef·mean((lse − ln N_router)²)`).
4. Do **not** add uncentred ST-MoE z-loss to bias-free softmax routers. `mean(lse²)` with lse ≈ ln N at uniform acts
   as an N-dependent flattening penalty: maxvio 25–28 and worse loss for both families. Use N-centered
   `mean((lse − ln N_router)²)` instead (`moe_video/` `df7e1d9`).
5. **Tune GMoE's peak LR separately — zero-tuning LR transfer from FG fails (`0.5×–0.7×` peak LR required).** Full
   9-cell `200M`-token vanilla LR-transfer grid (`seed=0`, `pilot_code_v4`):

   | Family (`s0`, `200M` tok) | `LR = 1.2e-3` (`1.0×`) | `LR = 8.4e-4` (`0.7×`) | `LR = 6.0e-4` (`0.5×`) | Family Argmin (`s0`) | Δ vs Tuned FG |
   |---|---|---|---|---|---|
   | **FG** (`N=256, K=8`) | **`3.7713`** (`vio 3.70`) | `3.7718` (`vio 2.03`) | `3.7763` (`vio 1.12`) | **`1.2e-3` (`3.7713`)** | `0.0000` |
   | **LatentMoE-α4** (`N=1024, K=32`) | `3.8008` (`vio 5.12`) | **`3.7914`** (`vio 4.16`) | `3.7948` (`vio 3.76`) | **`8.4e-4` (`3.7914`)** | `+0.0201` |
   | **GMoE-G4** (`G=4, N'=256, K'=8`) | `3.8117` (`vio 3.81`) | `3.7979` (`vio 2.69`) | **`3.7946`** (`vio 0.84`) | **`<= 6.0e-4` (`3.7946`)** | `+0.0233` |

   - **Mechanism (`log.jsonl` telemetry):** Halving LR (`1.2e-3 → 6e-4`) slows Adam's shrinkage of `inner_norm.weight`,
     raising `z̃` RMS `~0.75 → 1.165 → 1.531`, cutting `|b|max` `0.240 → 0.072` & `maxvio` **`3.81 → 0.84`**, and waking
     early-layer L2/L3 `pmax` **`4.6× / 3.6×`** (`[0.0079, 0.0070] → [0.0363, 0.0253]`). *(Caution: under `wake_affine`
     `γ=32`, fast `inner_norm.weight` shrinkage is what damps the `32×` routed scale, so validate LR separately per
     recipe rather than copying vanilla's `0.5×` LR blindly into `γ=32`.)*
   - **Always include `0.7×` and `0.5×` peak-LR arms in Gen 12 `GMoE-G4` gates.**
6. Keep √G forward scaling (removing it costs +0.092). Zero-computation experts must be identity maps (LongCat Eq. 1 /
   GMoE App. E), not zeros: Stage-2 Wave-2 **`A2_id`** (`E_zero(z) = z`) cured `fg_zero` from **`90.8% → 45.4%`** and
   `boundary_zero` from **`88.6% → 38.8%` (`< bg_zero 40.3%`)**, gaining **`+0.95 pp` Pri Raw / `+0.69 pp` Pri HMM** and
   `maxvio = 1.36` (`0%` dead on 6/7 blocks).

**Complete 11-Arm `1B` Leaderboard & Symmetric `2 × 2` (`{vanilla, wake} × {1.2e-3, opt-LR}`) Matrix (`gemini2` GB300, `seed=0`, `pilot_code_v8` / `v4_1B`).**

| Rank | Arm (`30,517` st = `1.000B` tok; `Dense` `53,552` st = `1.755B`) | Recipe & LR | `ms/step` (`train_s`) | VRAM | `maxvio` | `\|b\|max` | `β` (`200M→1B`) | `6k` | `15k` | `24.5k` | **Final** | **Δ vs `FG-1B`** | **Δ vs `Dense`** |
|---:|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | **`LatentMoE-α4-wake @ 8.4e-4`** (`N=1024, K=32`) | **`wake, γ=32`, `8.4e-4`** | `139.0 ms` (`4241 s`) | `62.63 GiB` | **`2.35`** | `0.040` | — (`1B`-only) | **`3.9230`** | **`3.6826`** | **`3.5939`** | **`3.3175`** | **`−0.0338`** | **`−0.0983`** |
| 2 | **`LatentMoE-α4-wake @ 1.2e-3`** (`N=1024, K=32`) | `wake, γ=32`, `1.2e-3` | `139.5 ms` (`4256 s`) | `62.63 GiB` | `3.87` | `0.050` | `0.0774` | `3.9388` | `3.7103` | `3.6347` | **`3.3305`** | `−0.0208` | `−0.0853` |
| 3 | **`GMoE-G4-wake-affine @ 6.0e-4`** (`G=4, N'=256, K'=8`) | **`wake, γ=32`, `6.0e-4`** | `140.7 ms` (`4293 s`) | `64.25 GiB` | `2.46` | **`0.012`** | — (`1B`-only) | `3.9467` | `3.6921` | `3.5969` | **`3.3315`** | **`−0.0198`** | **`−0.0843`** |
| 4 | **`LatentMoE-α4 @ 8.4e-4`** (`N=1024, K=32`) | **vanilla, `8.4e-4`** | `135.4 ms` (`4132 s`) | `62.63 GiB` | `4.89` | `0.331` | `0.0786` | `3.9384` | `3.6963` | `3.6051` | **`3.3410`** | `−0.0103` | `−0.0748` |
| 5 | **`GMoE-G4 @ 6.0e-4`** (`G=4, N'=256, K'=8`) | **vanilla, `6.0e-4`** | `135.8 ms` (`4145 s`) | `64.25 GiB` | `2.82` | `1.261` | **`0.0790`** | `3.9660` | `3.7025` | `3.6067` | **`3.3416`** | `−0.0097` | `−0.0742` |
| 6 | **`GMoE-G4-wake-affine @ 1.2e-3`** (`G=4, N'=256, K'=8`) | `wake, γ=32`, `1.2e-3` | `141.1 ms` (`4306 s`) | `64.25 GiB` | `4.13` | `0.023` | `0.0763` | `3.9692` | `3.7412` | `3.6626` | **`3.3497`** | `−0.0016` | `−0.0661` |
| 7 | **`FG-1B` (`N=256, K=8`)** | **vanilla, `1.2e-3`** | **`111.5 ms`** (**`3403 s`**) | `55.40 GiB` | `6.07` | `1.314` | `0.0734` | `3.9507` | `3.7229` | `3.6451` | **`3.3513`** | `0.0000` | `−0.0645` |
| 8 | **`LatentMoE-α4` vanilla** (`N=1024, K=32`) | vanilla, `1.2e-3` | `135.8 ms` (`4143 s`) | `62.63 GiB` | `6.55` | `0.330` | `0.0771` | `3.9664` | `3.7324` | `3.6517` | **`3.3575`** | `+0.0062` | `−0.0583` |
| 9 | **`FG-wake-1B` (`N=256, K=8`)** | **`wake, γ=32`, `1.2e-3`** | `112.6 ms` (`3436 s`) | `55.39 GiB` | `9.33` | `0.996` | — (`1B`-only) | `3.9477` | `3.7242` | `3.6466` | **`3.3602`** | `+0.0089` | `−0.0556` |
| 10 | **`GMoE-G4` vanilla** (`G=4, N'=256, K'=8`) | vanilla, `1.2e-3` | `136.6 ms` (`4168 s`) | `64.25 GiB` | `6.14` | `1.728` | `0.0777` | `3.9897` | `3.7597` | `3.6737` | **`3.3637`** | `+0.0124` | `−0.0521` |
| 11 | **`Dense-128M` (`isotime`)** | dense, `1.2e-3` | **`77.4 ms`** (`4143 s`) | **`38.54 GiB`** | `0.00` | — | `0.0552`* | — | — | — | **`3.4158`** | `+0.0645` | `0.0000` |

*\*Dense `β = 0.0552` is fitted from `200M` (`3.8511`) to `1.755B` (`3.4158`).*

- **`89–92%` orthogonal additivity across the `2 × 2` (`{vanilla, wake} × {1.2e-3, opt-LR}`) factorial + `FG-wake-1B` closure (`#1724`–`#1779`):**
  - **`LatentMoE-α4`:** `3.3575` (`1.2e-3` van) → `−0.0165` (`8.4e-4` van `3.3410`) + `−0.0270` (`1.2e-3` wake `3.3305`) =
    **`3.3175` (`−0.0400` combined = `92.0%` additive**, **`maxvio = 2.35`** lowest of all 10 MoE runs, `|b|max = 0.040`,
    `entropy = 5.90`, `12/12` layers awake `pmax = 0.007..0.057`, monotone `lrms = 0.071..0.613`).
  - **`GMoE-G4`:** `3.3637` (`1.2e-3` van) → `−0.0221` (`6.0e-4` van `3.3416`) + `−0.0140` (`1.2e-3` wake `3.3497`) =
    **`3.3315` (`−0.0322` combined = `89.2%` additive**, `maxvio = 2.46`, **`|b|max = 0.0123`** `102×` smaller than vanilla,
    `entropy = 5.20`). Lowering LR to `6.0e-4 = 1/√G × 1.2e-3` **completely cures `1.2e-3`'s `L1/L2` overshoot** (`L2 zrms`
    rises `10.7×` from `0.0092 → 0.0983`, waking `12/12` layers and equilibrating `zrms` `~2×` higher at `mean 0.492`,
    `L6..L10 = 0.57..0.75` for `~3.6×` higher routed residual authority).
  - **`FG-wake-1B` negative control (`3.3602`, `+0.0089` worse than vanilla `FG-1B` `3.3513`) closes `#1634`:** Without a
    dedicated bottleneck (`W_down` or `inner_norm`), `Block.n2` feeds `shared` (`I_s=960`), `routed` (`γ=32`), and `W_r`
    together — shrinking `Block.n2` in `L1` (`n2_rms = 0.084 → 1/0.084² ≈ 142×` SwiGLU `shared` attenuation) while
    unattenuated layers (`L0/L11/L2`) hit `W_r · n2` router collapse (`pmax = 0.9997 / 0.9843 / 0.5347`, `maxvio = 9.33`,
    `|b|max = 0.996`, `entropy = 3.87`). Best-per-family `1B` ranking (`0` recipe/LR confound): **`LatentMoE-α4` (`3.3175`) <
    `GMoE-G4` (`3.3315`) < `FG` (`3.3513`) << `Dense-128M` (`3.4158` isotime)**.
  - **Zero-confound vanilla triad & scaling (`#1676`–`#1689`, `#1766`):** At optimal vanilla LR, `Latent @ 8.4e-4` (`3.3410`) and
    `GMoE @ 6.0e-4` (`3.3416`, leading `20/21` evals in `20k–30k` with `1.73×` tighter `maxvio = 2.82 vs 4.89`) tie within
    `+0.0006` nats and both overtake `FG-1B` (`3.3513`). Every `4×`-subspace MoE (`β = 0.0763–0.0790`) out-scales `FG`
    (`β = 0.0734`) and `Dense` (`β = 0.0552`); equal-wall-clock break-even vs `FG` (`111.5 ms/step`) is `< 115.8 ms/step`
    (vanilla) / `< 126.8 ms/step` (`Latent-wake @ 8.4e-4`, already `−0.0122` ahead of `FG` on WSD-matched 1-GPU eager
    wall-clock: `3.6329` @ `19.5k / 2711 s` vs `3.6451` @ `24.5k / 2729 s`), beaten by `torch.compile` (`88.2 ms/step`) and
    `8× B300` EP.
- **Locked Walnut Gen-15 `GMoE` Training Recipe (`#1726`, `#1766`, `#1802`, `#1805`, live-verified on GB300 atop `aad1ea5` & `1cbf1c7`):**
  1. **Decoupled `1/√G` Expert LR Law:** Set `η_GMoE = η_FG / √G` (`0.5×` for `G=4`; `0.7×` for `LatentMoE-α4`) when training all-MoE trunks, **or** keep dense blocks + stem + IC2 at **`1.00×` `B0` LR** (`lr=0.0255, aux_lr=0.000937, mlp_lr=0.000894, aux_conv_lr=0.000852`) and apply `1/√G` **exclusively** via `"gmoe_expert_lr": 0.0014` on hybrid sparse blocks (`[5, 7]`).
  2. **Wake-Affine Router Stack (Post-Softmax `routed_scale` Guard & Pure-AdamW vs `NorMuon/NorOKLS` Calibration!):**
     - `routed_scale` (`"gmoe_routed_scale"` in `b300_400m_scratch`) scales **post-softmax** expert output $\gamma \sum g_i E_i(\tilde{z})$ — **never** pre-softmax router logits (scaling logits by `16–32×` causes instant step-0 softmax collapse `pmax → 1`!). Step-0 branch balance requires keeping `routed_scale * w2_mult = 32.0` (`Merged/Shared ≈ 1.10×`, e.g. `8.0 × 4.0` or `16.0 × 2.0`), paired with **learnable `"gmoe_norm_affine": true`**, `"gmoe_aux_coef": 0.0`, and `router_wd = 0, adam_eps = 1e-16`.
     - **Pure AdamW (`T128` Stage-1):** `inner_norm.weight` freely shrinks `zrms` (`2.0 → 0.35..0.75`), so full `routed_scale = N'/k' = 32`, `router_z_loss_coef = 0`, and LongCat `prop` `u = 0.01` equilibrate cleanly at `6.0e-4` (`3.3315`).
     - **Orthogonalized `hyb_norokls_normuon_v3` (`CorrGDN2` VOS, live GB300 `#1802` + `#1805`):** NorMuon/NorOKLS orthogonalizes `W_proj`/`W_merge` and places `inner_norm.weight` in `aux_norms` (`lr = 9.37e-4`), **pinning `zrms = 2.005–2.011` (`gnorm_w_rms ≈ 1.003`)**. On `zrms ≈ 2.0`, `rlr = 2.5e-3, z = 0, b = 0.01` over-sharpens `pmax → 0.81..0.89` (`50–59%` batch-dead) within 25 steps, and `routed_scale = 16.0` amplifies learned `Δw2` updates `2×` harder than `8.0`. The live-verified 150-step optimum (**`probeD`**) keeps **`"gmoe_routed_scale": 8.0, "gmoe_w2_mult": 4.0`** (`2.74×` lower peak `merged_rms` than `16.0 × 2.0`) with **`"gmoe_router_lr": 0.0008`**, N-centered **`"gmoe_router_z_loss_coef": 0.0001`** (`"gmoe_z_loss_centered": true` — never uncentered `mean(lse²)`), **`"gmoe_aux_coef": 0.0`**, and **`"gmoe_bias_rate": 0.025`**.
  3. **Depth Placement & Optional Equilibrium Init:** Keep `first_k_dense >= 1` (`blk0` dense, since `L0..L2` naturally attenuate `zrms` `3–7×` vs `L9..L10`); optionally initialize `inner_norm.weight = 1/√γ` (`γ · γ_norm² = 1` at step 0) or feed router logits pre-`γ_norm` (`√G · RMSNorm_noaffine(W_proj x)`) while experts read `γ_norm · z̃`.
  4. **Diagnosis of `1cbf1c7` / `aad1ea5` `g13_1hr_gmoe_h2_k4_lr07x_sm103`, Live GB300 Pilot (`#1802`, `#1805`), & Copy-Paste Gen-15 `H2-K4` JSON (`b300_400m_scratch/results_vos/specs/gen13_1hr_teacher_scale.json`):**
     - In `b300_400m_scratch/docs/gen13_sm103_and_1hr_scale.md`, `g13_1hr_gmoe_h2_k4_lr07x_sm103` (`681.6M / 398.5M`, `[5, 7]`, `G=4, N'=64, k'=4, F=384`) already beat `g13_1hr_dense_slimb_ic2_sm103` at `3,630 s` (`18,884 vs 22,537` steps, `−15.8%` clips) on Primary Raw Loss (`1.0283 vs 1.0366`), EMA Loss (`1.0341 vs 1.0415`), Ev3TTA (`70.52% vs 70.27%`), and 325-video MS-640 LVOS Reapp (`54.38% vs 52.92%`, **`+1.46 pp`**) & SA-V Reapp (`45.71% vs 45.35%`, **`+0.36 pp`**) — **while its routers were still completely asleep at step `18,884`: `pmax = 0.031` (`1.98×` uniform `1/64`), `H = 0.977` (`97.7%` max entropy), `z = 0.0000`** (locked by `rlr=5e-4, z=1e-3, aux=5e-4` stacked onto `b=0.025`), and `0.70×` global trunk LR starved the 6 dense blocks `[0..4, 6]` (`−1.65 pp` EMA DAVIS-17: `77.87% vs 79.52%`).
     - **Live GB300 `T=8, 512²` speed/VRAM verification with `75f93ba` `patch_gdn2_gluon_wy` (`P5a`, `2/2` GDN2 blocks, `0` NaN/Inf across `17/17` runs, `/home/catid/gb300_runs/gen15_h2k4_pilot/results/`):**

       | Run (`50` steps, `--telemetry 0`) | `mbs` | `P5a` WY | `p50` step (`ms`) | `fwd / bwd / opt` `p50` (`ms`) | `TF/s` | Peak Alloc VRAM | Peak Res VRAM | Step-50 Loss |
       |---|---:|---|---:|---|---:|---:|---:|---:|
       | `g13_mbs4_speed` (`0.70×` LR) | `4` | Off | `123.52` | `40.08 / 66.31 / 2.87` | `682.9` | `65.27 GB` | `78.99 GB` | `0.5699` |
       | `g15_mbs4_speed` (`1.00× B0` LR) | `4` | Off | `125.94` | `39.97 / 66.33 / 2.87` | `669.8` | `65.27 GB` | `78.99 GB` | **`0.4315`** (`−24.3%`) |
       | **`g15_wy_mbs4_speed`** | `4` | **On (`2/2`)** | **`125.60` (`−0.34`)** | **`39.91 / 67.11 / 2.87`** | `671.6` | **`64.52 GB` (`−764 MiB`)** | **`78.25 GB` (`−754 MiB`)** | **`0.4315`** |
       | `g13_mbs8_speed` (`0.70×` LR) | `8` | Off | `211.41` | `69.78 / 124.83 / 2.87` | `798.0` | `95.00 GB` | `108.18 GB` | `0.5843` |
       | `g15_mbs8_speed` (`1.00× B0` LR) | `8` | Off | `211.20` | `69.47 / 125.07 / 2.87` | `798.8` | `95.00 GB` | `108.20 GB` | **`0.4437`** |
       | **`g15_wy_mbs8_speed`** | `8` | **On (`2/2`)** | `213.36` (`+2.16`) | **`68.78` (`−0.69`)** / `126.80` (`+1.73`) / `2.87` | `790.7` | **`93.50 GB` (`−1,532 MiB`)** | **`106.73 GB` (`−1,509 MiB`)** | **`0.4437`** |

     - **Live GB300 `50`-step & `150`-step router calibration (`mbs=4, P5a wy=1`, `#1802` + `#1805`):**
       - At 50 steps, un-damped `(rlr=2.5e-3, z=0, aux=0, b=0.01)` over-sharpens `pmax → 0.808` (`H_norm = 0.168`, `50.0%` batch-dead), whereas adding `aux=5e-4` (`probeC`: `rlr=1e-3, z=3e-4, aux=5e-4, b=0.025`) immediately re-induces uniform sleep (`pmax = 0.049, H_norm = 0.965`, loss `0.4369` vs `0.4319`) — confirming **`gmoe_aux_coef = 0.0` is essential**.
       - Over `150` steps (`s1 → s50 → s100 → s150`), **`probeD` (`rs=8.0, w2m=4.0, rlr=8e-4, z=1e-4, aux=0, b=0.025`)** strictly dominates `probeA` (`rs=16.0, w2m=2.0`) and `g13`:

       | Arm (`mbs=4, P5a wy=1`, `64.58 GB` alloc) | `pmax` (`s1→50→100→150`) | `H_norm` (`s1→50→100→150`) | `dead%` / `wdead%` (`s150`) | `\|b\|max` (`s150`) | Peak `merged_rms` (`s100`) | `M/S` `blk5, blk7` (`s150`) | **Loss (`s50 → s150`)** |
       |---|---|---|---|---:|---:|---|---|
       | **`probeD` (`rs=8, w2m=4, rlr=8e-4, z=1e-4, aux=0, b=0.025`)** | **`.050→.295→.250→.233`** | **`.965→.689→.732→.753`** | **`8.6%` / `2.9%`**\* | **`0.352`** | **`384.6`** (**`2.74×` lower**) | **`189.8, 153.9`** | **`0.3919 → 0.0455` (`−60.5%`)** |
       | `probeA` (`rs=16, w2m=2, rlr=8e-4, z=1e-4, aux=0, b=0.025`) | `.050→.290→.258→.229` | `.965→.701→.725→.748` | `9.8%` / `3.7%`\* | `0.389` | `1053.7` | `572.6, 129.7` | `0.3921 → 0.0457` |
       | `g13` (`rs=8, w2m=4, 0.7× LR, rlr=5e-4, z=1e-3, aux=5e-4`) | `.050→.040→.044→.038` | `.965→.980→.979→.983` | `0.0%` / `0.0%` | `0.011` | `62.6` | `132.0, 34.7` | `0.5325 → 0.1152` |

       *\*Remaining `~8.6%` batch-dead (`2.9%` window-dead) at `aux=0` on `--data-root synthetic` reflects `~90%` homogeneous i.i.d. Gaussian background pixels routing together while `prop` bias (`pmax` self-stabilizing `0.295 → 0.233`, `H_norm` rising `0.689 → 0.753`) spreads load.*
     - **Co-basin `55%`-fork soup compatibility (`1cbf1c7` `soup_2way_v9` = `68.96%` Pri / `69.13%` Indep / `80.18%` DAVIS-17 Indep on 325-video streaming):** Forking `H2-K4` at `--save-fork-frac 0.55` (`fork_step10386`, post-specialization, same `v9_noleak` manifest) locks expert slot alignment `(g, i)` across branches `B0 + B1` so FP64 weight-space averaging of `ema_state_dict` + `route_bias` suffers `0` expert-permutation collapse.
     - **Exact live-verified Gen-15 `H2-K4` (`probeD`) override for `b300_400m_scratch/results_vos/specs/gen13_1hr_teacher_scale.json`:**
       ```json
       {
         "run_name": "g15_1hr_gmoe_h2_k4_wake_b0lr_sm103",
         "model_preset": "corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_slimb_hprefp8_ic2_gmoe_a_2048_l8",
         "optimizer": "hyb_norokls_normuon_v3",
         "lr": 0.0255,
         "aux_lr": 0.000937,
         "weight_decay": 0.0042,
         "gmoe_routed_scale": 8.0,
         "gmoe_w2_mult": 4.0,
         "gmoe_norm_affine": true,
         "gmoe_router_lr": 0.0008,
         "gmoe_router_z_loss_coef": 0.0001,
         "gmoe_aux_coef": 0.0,
         "gmoe_router_init_std": 0.012,
         "gmoe_expert_lr": 0.0014,
         "gmoe_expert_wd": 0.032,
         "gmoe_bias_rate": 0.025,
         "gmoe_use_gluon_fc2_combine_tma": true,
         "model_kwargs": {
           "gmoe_layer_indices": [5, 7],
           "gmoe_experts_per_group": 64,
           "gmoe_top_k": 4,
           "gmoe_expert_ffn": 384,
           "gmoe_z_loss_centered": true
         },
         "optimizer_kwargs": {
           "mlp_lr": 0.000894,
           "mlp_wd": 0.0155,
           "aux_conv_lr": 0.000852,
           "aux_conv_wd": 0.0109
         }
       }
       ```
- **Walnut Gen-12 `SlimB` (`D=2048`, `395.70M`-active) Gate-A Anchor Matrix** (block 0 dense `d_ff=7680`, blocks 1–7
  `ReLU²` MoE, `d_e=512, k'=8`; `d_sub = 512` sits squarely inside `arXiv:2611.36205`'s `d >= 1536..3072` sweet spot —
  always include **`FG`** as Gate-A anchor alongside `0.7×` / `0.5×`-LR `GMoE-G4` & `LatentMoE-α4`):

  | Arm (`N'=128` → `2.157B` `5.45×` / `N'=256` → `4.036B` `10.20×`) | `d_in` | `E / K` (`N'=128` \| `256`) | `I_s` (`N'=128` \| `256`) | Active Params |
  |---|---:|---|---|---:|
  | **`FG` Gate-A Anchor** (`1.0×` LR) | `2048` | `128/8` \| `256/8` | `3520` \| `3456` | **`395.70M`** |
  | **`LatentMoE-α4`** (`0.7×` LR) | `512` | `512/32` \| `1024/32` | `2816` \| `2560` | **`395.70M`** |
  | **`GMoE-G4`** (`0.7×` & `0.5×` LR) | `512` | `512/32` \| `1024/32` | `1472` \| `1408` | **`395.70M`** |

  *(Optional paper-protocol `GMoE-G4` without taxing the shared expert: keep `I_s = 2816 | 2560` matching
  `LatentMoE-α4` → `434.25M | 428.74M` active, `+9.7% | +8.4%`.)* See `REPORT.md` §4.3c–4.4 for full trajectories.

### Quick-start commands
```bash
cd gb300_speedup_lab/gmoe_vs_latentmoe
python -m pytest -q tests/test_cpu.py tests/test_gpu_kernels.py      # 38 CPU, 136 GB300 (0 spills)
# GMoE-G4, router wakeup (gamma=32 REQUIRES the learnable inner gain):
python -m moe_bench.train --config configs/t128_gmoe_g4_wake_affine.json \
  --steps 6103 --batch 16 --seq 2048 --lr 1.2e-3 --seed 0 --router-wd 0 --adam-eps 1e-16 --out runs/gmoe_wake_affine
# LatentMoE-alpha4, router wakeup:
python -m moe_bench.train --config configs/t128_latent_a4_wake.json \
  --steps 6103 --batch 16 --seq 2048 --lr 1.2e-3 --seed 0 --router-wd 0 --adam-eps 1e-16 --out runs/latent_wake
```
`configs/t128_gmoe_g4_wake.json` (γ=32 with a frozen gain) is kept only as the divergence reproducer.

---

## 3. Clean Stage-2 Video sVOS Wave-1 Results (`CorrGDN2-128M`, `d=1024, G=4`)

Clean apple-to-apple `180s` iso-time showdown on GB300 (`2fc0289`, leak-quarantined `2746` clips, `0/0` val leaks, `0` spills, `0` non-finite steps):

| Arm | Total / Active Params | Steps (`ms/step`) | Ev3 Pri MS-640 (`val_loss`) | Ev3 Cust MS-640 (`val_loss`) | T=16 HMM (`reappear_J`) | Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`V0_clean` (Dense)** | `128.2M / 128.2M` | `1486` (`112.7`) | **`44.04%`** (`1.5681`) | **`70.61%`** (`1.0200`) | **`39.99%`** (`27.98%`) | Clean iso-time baseline |
| **`V3` (`GMoE-G4`)** | `554.0M / 128.2M` | `1041` (`163.0`) | `42.01%` (**`1.5694`**) | `68.24%` (`1.0544`) | **`38.44%`** (`25.10%`) | **Beats `V2b_clean` on every Pri & T=16 metric (`+0.33..+1.85 pp`); matches Dense `val_loss` in `30%` fewer steps** |
| **`A2` (`Zero-Exp`)** | `554.9M / 114.5M` | `1091` (`155.6`) | **`42.10%`** (`1.5917`) | **`68.47%`** (`1.0608`) | `36.01%` (`26.66%`) | Top MoE MS-640 on both splits; `fg_zero=90.8%` vs `bg_zero=33.5%` under `E_zero=0` |
| **`V2b_clean` (`LatentMoE`)** | `554.0M / 128.2M` | `1089` (`157.4`) | `41.68%` (`1.5937`) | `68.13%` (`1.0800`) | `36.59%` (`26.09%`) | `mean_latent_rms=2.000` locked, `0%` dead, cold `99.1%`-entropy routers |
| **`A1` (`GMoE-FS 1B`)** | **`1.024B`** `/ 128.2M` | `979` (`175.8`) | `41.18%` (`1.5966`) | `67.38%` (`1.0849`) | `36.23%` (**`26.82%`**) | Only `+7.8%` step time for `1.85×` params; `subset_miss=56.7%` under uniform `pbar` |

### Video sVOS Foreground-Aware Frame Selection (`A1_fg` — 0 New Params)
- Across 497 decoded `train_v2` windows, **median FG pixel share is only `0.47%`** (`99.02%` of 32×32 patches have `<= 0.05` FG). Uniform `pbar` frame selection admits `0/12` FG specialists (`56.7%` miss rate in `A1` above).
- **Recommended rule (`SPEC_VIDEO_MOE §8.4`):** Reserved-slot union **`M = 24 BG + 8 FG`** with a separate FG bias `c_fg` and distractor-safe FG/salient score `s_fg = 0.5·P_fg(q_t) + 0.5·spatial_p95(p_t)` (using existing pre-trunk `q_t` prompt cue so unprompted newly-entering distractors when `q_t ≈ 0` also win specialist slots).

---

## 4. `8× B300` (`walnut`) Systems & Scaling Recommendations

1. **Use `torch.compile` immediately:** On 12-layer `T128` (`d=768, G=4`), stock `torch.compile` over our Triton MoE kernels already drops step latency from **`136.3 ms → 88.24 ms/step`** (`1.54×` speedup, within `13%` of Dense `78.0 ms`), while preserving `0` spills and full numerical parity.
2. **Use Group-Parallel (`G=4 × DP2`) instead of `EP8` on `8× B300`:**
   - Each group owns `d/G` subspace and its own `N'` experts (`256` experts/group). Sharding the `G=4` groups across 4 ranks (`× DP2` across 8 GPUs) reduces activation communication by **`9.3×` vs `EP8`** (`18–24 MiB/layer` vs `168–336 MiB/layer`).
   - Pair with **ZeRO-1** expert optimizer sharding (cuts `1.445B` AdamW HBM floor `5.06 → 0.63 ms/rank`) and a **single packed `int64` `all_reduce(SUM)`** across all `[L, G, N']` expert counts before bias updates (zero-filling any empty local counts so ranks stay strictly aligned).
3. **3-Point Gen-14 `H2-K4` `−25..30 ms/step` `8× B300` Speedup Recipe (`#1715`, measured on `aad1ea5`'s `second_opt.vos.gmoe.layers.VideoGroupedMoE`):**
   - On 1× GB300 at `M = 16,448` (`mbs=8, T=8, 512²`), Walnut's `H2-K4` (`[5,7]`, `D=2048, G=4, d_g=512, N'=64, k'=4, F=384, shared_ffn=2176`) runs in **`6.03 ms/layer` (`12.06 ms` across 2 layers, only `~8 ms` over Dense)** — so **`~31 ms/step` of Walnut's `+39.4 ms` (`214.0 vs 174.6 ms`) `H2-K4` step overhead is DDP8 communication + cast traffic**:
     1. **Replace full `302M`-param expert `BF16ZClipCppCommHook` `all_reduce` with `gmoe_expert_sharding.py` ZeRO-1 `reduce_scatter` / `GP4×DP2` (`~20–25 ms/step` win on `8× B300`):** `H2-K4` holds `151M` FP32 expert params/layer (`302M` on `H2-K4`, `604M` on `H4-K4`). `reduce_scatter`ing each rank's `1/8` owned shard cuts `1.06 GB` NCCL grad traffic `2×` and the `302M`-elem ZClip norm scan `8×` (or `GP4×DP2` cuts expert weights, casts, & grad comm `4×`). Note `create_fast_video_optimizer` (`fused_expert_opt.py`) already supports `second_opt.vos.gmoe.layers.VideoGroupedMoE` out of the box.
     2. **Persistent BF16 `w1/w2` shadow buffers (`−0.28 ms/layer`, eliminating `3.62 GB/step` `fp32 ↔ bf16` HBM cast traffic on `H2-K4`):** Refreshing persistent BF16 `w1/w2` shadows directly from `gmoe_expert_sharding`'s post-step BF16 `all_gather` eliminates per-step `w1.to(bf16)`/`w2.to(bf16)` + `dw1.to(fp32)`/`dw2.to(fp32)` (`1.81 GB/layer`), while keeping Walnut's `d_g=512` `F.rms_norm` + cuBLAS `einsum` router (`0.55 ms/layer` faster than small-`D` Triton prologue at `D=2048, M=16,448`).
     3. **`MXFP8` / `NVFP4` quantization of `VideoGroupedMoE.{proj, merge, shared}`:** Include `VideoGroupedMoE.{proj, merge, shared}` (`21.5M` dense active params/layer = `43M` on `H2-K4`, `86M` on `H4-K4`) in `convert_vos_trunk_to_fp8` (`FP8Linear`) / `nvfp4_mlp.py` (`SwiGLUMLP`).
4. **Avoid three measured Blackwell traps:**
   - **Keep `W_merge` and `shared.fc2` on `cuBLASLt` `2CTA` (`tcgen05`):** Already runs at `24 µs/layer` (`1,580 TFLOPS`); do **not** add explicit-`cat` horizontal output fusion (net HBM regression on Video V3/A1).
   - **Keep `infer_wfmt="bf16"` default for sparse MoE:** Un-packed MXFP8/W4A8 grouped GEMM is currently `2.0–2.8×` slower than BF16 on sparse `BM=128` buckets (`0.76 vs 0.37 ms` video, `2.03 vs 0.72 ms` T128).
   - **Pull `moe_video/` at `df7e1d9` or later for `comm_dtype=bf16`:** `df7e1d9` fixed `sync_sharded_experts` so FP32 owner masters are preserved bit-exact on BF16 gather and bias `all_reduce` uses deterministic static-layout `[L, ...]` int64 packing.

---

## 5. Remaining Bundles in Final Audit

- **Remaining `fp8_trunk/`, `loss_corr/` Gen-10/11/12 (`aad1ea5`) drift, `compile_stem/` Priority-5b, & `gmoe_fast/` (`snap_v4` compat hook) bundles:** finishing dual/triple non-Anthropic audits before landing on `origin/main`.
