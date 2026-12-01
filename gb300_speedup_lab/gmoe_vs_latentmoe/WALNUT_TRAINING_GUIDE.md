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
| **Priority-1/2/3a' `opt_ema` + `stacked_speedups` + `loss_corr`** | `gb300_speedup_lab/{opt_ema,integration,loss_corr}/` (`0b4910f`, `ad8455b`, `6b20189`, `e72177e`, `fdb0f49`, `fcce0d2`, `3cacd53`, `8186dce`) | Dual/Triple `0/0/0` audits, **`0 B` spills** | `opt_ema` FULL PR `world=1 -3.75 ms / world=8 -3.98..-9.45 ms`; P3a' Toeplitz-GEMM HyenaND 2D conv `-5.04 ms mbs4 / -10.03 ms mbs8` (`0 MiB` extra saved-for-bwd); ConvNeXt DW3x3+GN + `C>64` `addmm` PW-MLP `-2.45 ms mbs4 / -5.16 ms mbs8` + P2c `C<=64` persistent PW-MLP `-0.48 ms mbs4 / -0.96 ms mbs8`; IC2 fused proto-margin `-1.26 ms mbs4 / -1.86 ms mbs8` + `AllPairsAnchorCostVolumeV2` `tcgen05` drop-in. |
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

**Complete 8-Arm `1B` Optimal-LR Vanilla + Wake Leaderboard (`gemini2` GB300, `seed=0`, `pilot_code_v8` / `v4_1B`).**

| Rank | Arm (`30,517` st = `1.000B` tok; `Dense` `53,552` st = `1.755B`) | Recipe & LR | `ms/step` (`train_s`) | VRAM | `maxvio` | `\|b\|max` | `6k` | `15k` | `24.5k` | **Final** | **Δ vs `FG-1B`** | **Δ vs `Dense`** |
|---:|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | **`LatentMoE-α4-wake`** (`N=1024, K=32`) | `wake, γ=32`, `1.2e-3` | `139.5 ms` (`4256 s`) | `62.63 GiB` | `3.87` | `0.050` | `3.9388` | `3.7103` | `3.6347` | **`3.3305`** | **`−0.0208`** | **`−0.0853`** |
| 2 | **`LatentMoE-α4 @ 8.4e-4`** (`N=1024, K=32`) | **vanilla, `8.4e-4`** | `135.4 ms` (`4132 s`) | `62.63 GiB` | `4.89` | `0.331` | **`3.9384`** | **`3.6963`** | **`3.6051`** | **`3.3410`** | **`−0.0103`** | **`−0.0748`** |
| 3 | **`GMoE-G4 @ 6.0e-4`** (`G=4, N'=256, K'=8`) | **vanilla, `6.0e-4`** | `135.8 ms` (`4145 s`) | `64.25 GiB` | **`2.82`** | `1.261` | `3.9660` | `3.7025` | `3.6067` | **`3.3416`** | **`−0.0097`** | **`−0.0742`** |
| 4 | **`GMoE-G4-wake-affine`** (`G=4, N'=256, K'=8`) | `wake, γ=32`, `1.2e-3` | `141.1 ms` (`4306 s`) | `64.25 GiB` | `4.13` | **`0.023`** | `3.9692` | `3.7412` | `3.6626` | **`3.3497`** | **`−0.0016`** | **`−0.0661`** |
| 5 | **`FG-1B` (`N=256, K=8`)** | **vanilla, `1.2e-3`** | **`111.5 ms`** (**`3403 s`**) | **`55.40 GiB`** | `6.07` | `1.314` | `3.9507` | `3.7229` | `3.6451` | **`3.3513`** | `0.0000` | **`−0.0645`** |
| 6 | **`LatentMoE-α4` vanilla** (`N=1024, K=32`) | vanilla, `1.2e-3` | `135.8 ms` (`4143 s`) | `62.63 GiB` | `6.55` | `0.330` | `3.9664` | `3.7324` | `3.6517` | **`3.3575`** | `+0.0062` | **`−0.0583`** |
| 7 | **`GMoE-G4` vanilla** (`G=4, N'=256, K'=8`) | vanilla, `1.2e-3` | `136.6 ms` (`4168 s`) | `64.25 GiB` | `6.14` | `1.728` | `3.9897` | `3.7597` | `3.6737` | **`3.3637`** | `+0.0124` | **`−0.0521`** |
| 8 | **`Dense-128M` (`isotime`)** | dense, `1.2e-3` | **`77.4 ms`** (`4143 s`) | **`38.54 GiB`** | `0.00` | — | — | — | — | **`3.4158`** | `+0.0645` | `0.0000` |

- **Zero-confound vanilla `1B` triad (`#1676`–`#1689`):** Under 100% identical `aux=1e-3 + sign` routing at each family's
  verified `200M` argmin LR (`FG 1.2e-3`, `LatentMoE 8.4e-4`, `GMoE 6.0e-4 = 1/√G × 1.2e-3`), **both `4×`-subspace
  families overtake `FG-1B` (`3.3513`) by `−0.0103` (`Latent 3.3410`) and `−0.0097` (`GMoE 3.3416`), tying within `+0.0006`
  nats (`0.6` mnat)**:
  - `GMoE @ 6.0e-4` leads `Latent @ 8.4e-4` on **`20/21` eval checkpoints across `20k–30k`** (matched `24.5k → 30.5k`
    cooldown drops `−0.2651` vs `−0.2641`), wakes **`12/12` layers** (`pmax = 0.074..0.256`, `zrms` mean `1.177`), and
    achieves **`1.73×` tighter load balance (`maxvio = 2.82` vs `4.89`; `FG = 6.07`)**.
  - **Steeper decayed token-scaling exponents (`L(D) ∝ D^{-β}`, `200M → 1B` WSD endpoints):** `GMoE @ 6.0e-4` (**`β =
    0.0790`**, `+7.7%` steeper than `FG`) and `Latent @ 8.4e-4` (**`β = 0.0786`**, `+7.1%` steeper) out-scale `FG @ 1.2e-3`
    (`β = 0.0734`), crossing `FG` around `~600M` tokens (equal-wall-clock break-even vs `FG` `< 115.8 ms/step`, already
    beaten by `torch.compile` `88.2 ms/step` and `8× B300` EP).
- **Router-wakeup recipe at `1.2e-3` sets the `1B` SOTA (`3.3305`, `#1633`–`#1658`):** **`LatentMoE-α4-wake` (`3.3305`)**
  gains `−0.0270` over `1.2e-3` vanilla (`−0.0105` over tuned `8.4e-4` vanilla) and **`−0.0208` over `FG-1B`** (`−9.0%`
  tokens-to-target on plateau; `< 122.5 ms/step` wall-clock break-even vs `FG-1B`). *(Caveat: `FG-1B` used the vanilla
  recipe without an `FG-wake-1B` control.)*
- **Why `Latent-wake` (`3.3305`) leads `GMoE-wake-affine` (`3.3497`) at `LR = 1.2e-3`, and how to avoid `L2` overshoot on
  Gen-12 `GMoE` (`#1655`, `#1658`):**
  - `GMoE-wake-affine` **leads all 8 runs at steps `500..1,000`** (`5.5254 / 4.8870`), and `L6..L10` converge to the
    quadratic SwiGLU/ReLU² equilibrium **`γ · γ_norm² = 1` ⇒ `zrms = 2/√32 = 0.3536`** (`L6..L10` mean `0.358`, `pmax =
    0.059..0.103`), while step-0 `γ_norm = 1` shock at `LR = 1.2e-3` overshoots `L2` down to `zrms = 0.0092, pmax = 0.0041`
    (muting `L2` `99.93%`, vs `LatentMoE`'s decoupled `W_r x`).
  - **Gen-12 `SlimB` (`D=2048`) `wake_affine` best practices:** (a) keep `blk0` dense (`first_k_dense >= 1`); (b) pair
    `wake_affine` with **`0.5×–0.7×` peak LR** (`6e-4..8.4e-4`); (c) initialize `inner_norm.weight = 1/√γ` (`0.177` at
    `γ=32`) so step-0 starts at exact `γ · γ_norm² = 1` equilibrium without overshoot; and (d) optionally feed router
    logits pre-`γ_norm` (`√G · RMSNorm_noaffine(W_proj x)`) while experts read `γ_norm · z̃`.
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
3. **Avoid three measured Blackwell traps:**
   - **Keep `W_merge` and `shared.fc2` on `cuBLASLt` `2CTA` (`tcgen05`):** Already runs at `24 µs/layer` (`1,580 TFLOPS`); do **not** add explicit-`cat` horizontal output fusion (net HBM regression on Video V3/A1).
   - **Keep `infer_wfmt="bf16"` default for sparse MoE:** Un-packed MXFP8/W4A8 grouped GEMM is currently `2.0–2.8×` slower than BF16 on sparse `BM=128` buckets (`0.76 vs 0.37 ms` video, `2.03 vs 0.72 ms` T128).
   - **Pull `moe_video/` at `df7e1d9` or later for `comm_dtype=bf16`:** `df7e1d9` fixed `sync_sharded_experts` so FP32 owner masters are preserved bit-exact on BF16 gather and bias `all_reduce` uses deterministic static-layout `[L, ...]` int64 packing.

---

## 5. In Flight (Overnight Scaling & Remaining Bundles)

- **Overnight `1B`-token `wake + optimal-LR` runs (`gemini2`, completing the symmetric `2×2` `{vanilla, wake} × {1.2e-3, opt-LR}` `1B` matrix):** `t128_gmoe_g4_wake_affine_lr6e-4_1B_s0` (`6e-4` GMoE wake-affine, live now) → `t128_latent_a4_wake_lr8p4e-4_1B_s0` (`8.4e-4` LatentMoE wake).
- **Remaining `fp8_trunk/`, `loss_corr/` Gen-10/11 `b6a1e0c` drift, `gdn2_wy/` Priority-5a, & `gmoe_fast/` bundles:** finishing dual/triple non-Anthropic audits before landing on `origin/main`.
