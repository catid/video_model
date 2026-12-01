# Gen 12 `GMoE-G4` (`1.53B–2.74B` / `~400M` Active) Experiment Matrix & Optimization Theory (`8× B300`)

> **Author:** `opt-theorist` (`#1174` Item 4) — strictly CPU-only (`CUDA_VISIBLE_DEVICES=""`), read-only on code (`0` edits to `src/`, `scripts/`, `tests/`). Built on live Gen 11 Full v2 (`results_vos/gen11_full_v2/`), [docs/gmoe_b300_integration_plan.md](file:///home/catid/second/docs/gmoe_b300_integration_plan.md) (Rev 2), [docs/dynamic_mbs_scaling_theory.md](file:///home/catid/second/docs/dynamic_mbs_scaling_theory.md), and `catid/video_model` commits `b6a1e0c`, `3fefb1d` (`REPORT.md` §4.3b), and `821b858` (`gluon_tcgen05` `fc2+combine_tma`). Strictly **100% from-scratch** (zero SAM-2/2.1, DINOv2/v3, SigLIP, or banned datasets).

---

## 1. Live Gen 11 Full v2 Champion Anchor & Critical `3fefb1d` Router-Divergence Catch

### 1.1 Live Gen 11 Full v2 (`8 × 600.0 s`) Anchor Metrics (`SlimB+IC2`, `398.76M`)

| Run (`results_vos/gen11_full_v2/`) | Config (`mbs`, Aug, LR) | `T` (`ms/st`) | Peak VRAM | Clip% (`Spk`) | Val Loss | **Pri EMA** (`src`) | **Pri MS-640** *(std / v2)* | **Cust EMA** | **Cust MS-640** *(cmp)* |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `g11f_1_slimb_ic2_ampfix_ctrl` | `4/4/4`, Base, `lr=0.030` | `5,561` (`104.9`) | `36.9 G` | `0.79%` (`1`) | `1.2057` | `58.81%` (`0.06`) | `62.73% / 63.08%` | `78.81%` | `80.68%` |
| **`g11f_2_slimb_ic2_dynmbs_optB` 🏆** | **`16/8/8`, Base, `lr=0.039`** | **`3,715` (`166.4`)** | **`65.3 G`** | **`0.27%` (`0`)** | **`1.1646`** | **`59.86%` (`swa_95`)** | **`63.66% / 63.58%`** | **`79.15%`** | **`81.07%`** |
| **`g11f_4_slimb_ic2_dynmbs_optB_pro6k` 🏆** | **`16/8/8`, Pro6k, `lr=0.039`** | **`3,711` (`166.7`)** | **`65.3 G`** | **`0.24%` (`0`)** | **`1.1614`** | **`59.99%` (`0.06`)** | **`63.38% / 63.27%`** | **`79.51%`** | **`81.84%`** |
| **`g11f_8_slimb_ic2_dynmbs_optB_pro6k_lr35_s370`** | **`16/8/8`, Pro6k, `lr=0.035`, `s3=0.70`** | **`3,630` (`170.4`)** | **`65.3 G`** | **`0.22%` (`0`)** | **`1.1595`** | **`59.78%` (`0.015`)** | **`63.65% / 63.43%`** | **`78.87%`** | **`81.83%`** |
| `g11f_7_slimb_s8win2_dynmbs_optB_pro6k` | `16/8/8`, Pro6k, `S8-Win2` | `3,848` (`171.4`) | `63.4 G` | `0.29%` (`0`) | `1.1880` | `58.91%` (`0.06`) | `63.37% / 63.56%` | `78.65%` | `80.92%` |

**Why Gen 12 MUST Anchor Directly on `DynMBS Opt B (16/8/8)` (Triple Hardware Synergy with `GMoE-G4`!):**
1. **Beat `4/4/4` Across Every Metric with Zero Instability:** `DynMBS Opt B` (`~1,013 W` p90) crushed `4/4/4` by **`-0.045` `val_loss`**, **`+1.18 pp` PriEMA**, **`+0.93 pp` PriMS-640**, **`+1.16 pp` CustMS-640**, **`3×` lower grad clipping (`0.22–0.27%` vs `0.79%`)**, and **`0` loss spikes across all 4 Opt B arms** (vs `11` spikes across `4/4/4` arms!).
2. **`2×` Expert Arithmetic Intensity & Halved Expert Grad Noise at `512²`:** At `512² mbs=8` (`T_tok = 65,600` tokens/rank), mean tokens/expert **doubles** from `2,050 → 4,100` (`G12-A`) and `1,025 → 2,050` (`G12-B`), pushing BF16 grouped GEMMs deep into compute-bound `sm_103a` utilization while cutting per-expert gradient noise variance `2×` (`32,800` global tokens/expert/step on `G12-A`, `16,400` on `G12-B`)!
3. **`-44%` Relative DDP8 Expert Comm Overhead:** Fixed Whole-Tensor ZeRO-1 DDP8 comm (`15.8 ms` `G12-A`, `31.6 ms` `G12-B` ideal AR+AG at `400.8 GB/s`) amortizes over a `180 ms` Opt B step instead of a `100 ms` `mbs=4` step (`8.8%` vs `15.8%` on `G12-A`; `17.6%` vs `31.6%` on `G12-B`)!

### 1.2 P0 Safety Catch from `3fefb1d` (`REPORT.md` §4.3b): Frozen-Gain `GMoE-G4` Divergence Without Router Z-Loss

> [!CAUTION]
> **CRITICAL FINDING (`catid/video_model@3fefb1d:gb300_speedup_lab/gmoe_vs_latentmoe/REPORT.md` L163–179):**
> On GB300×2 `128M`, **frozen-gain `GMoE-G4 wake` with `γ = 32` and `z_loss = 0` DIVERGED catastrophically** (`val_loss = 4.430 @ 2,000 → 5.915 @ 3,500`, routers collapsed to `pmax ≈ 1.0`, `maxvio = 11`). Even **`γ = 1, z_loss = 0`** over-sharpened (`pmax = 0.42–0.997`, `maxvio = 15`, `|b| ≈ 1.0`, `+0.013` worse than vanilla). Moreover, `REPORT.md` L119 proved **doubling `router_lr` HURT (`+0.005`)**!
>
> **Exact Mathematical Root Cause (Twin of `#1163` `AttnRes` `O(D)` Logit Overshoot):**
> Frozen `RMSNorm · √G` pins $\|z_g\|_2 = \sqrt{512} \cdot 2.0 = 45.25$ permanently — unlike LatentMoE (whose unnormalized latent shrank to `0.16–0.69`), `z_g` **cannot shrink** to damp runaway router logits. With `aux_coef = 0, wd = 0, z_loss = 0`, large `γ` amplifies the effective routed gain $\gamma \cdot p_{\max}$ (`16–32×` at `pmax = 0.5–1.0`!) into a positive-feedback top-1 collapse loop.

**Mandatory Two-Part Guardrail for ALL Gen 12 `GMoE-G4` Primary Arms:**
1. **Enable ST-MoE Router Z-Loss (`router_z_loss_coef = 1e-3`) ON BY DEFAULT** across every primary GMoE arm:
   $$\mathcal{L}_{\text{z}} = \frac{\lambda_z}{L G T_{\text{tok}}} \sum_{\ell, g, t} \Big(\log \sum_{j=1}^{N'} e^{\ell_{t,g,j}}\Big)^2, \qquad \lambda_z = 10^{-3}$$
   Bounding log-sum-exp directly caps router logit norm without biasing relative expert preferences (matching `3fefb1d`'s `t128_gmoe_g4_wake_{g4z,g8z}.json`).
2. **Safe Primary `γ = 8` + Cap `router_lr = 2.0e-3` (NEVER Scale `router_lr` with `DynMBS`!) + Re-Calibrated `w2_mult`:**
   Because Rev 2 §1.1 MC proved step-0 `Merged/Shared` scales linearly in $\gamma \cdot \text{w2\_mult}$ (`0.477×` for `G12-A` at `γ=16, w2_mult=1`, `0.605×` for `G12-B` at `γ=32, w2_mult=1`, `base_out_std = 0.005`), capping `w2_mult <= 4.0` (`out_std_exp <= 0.020`) yields the exact safe calibration table:

| Architecture | `γ` | Max Peak Gain (`γ·0.5`) | Uncal `M/S` | Cal `w2_mult` (`out_std_exp`) | **Cal Step-0 `Merged/Shared`** | `z_loss` Policy & Gen 12 Role |
|---|---:|---:|---:|---:|---:|---|
| **`G12-A` (`1.531B`, `N'=128`)** | `4` | `2.0×` | `0.119×` | `4.00` (`0.0200`) | `0.477×` | `1e-3` — Soft-routing sensitivity (`g12g_4`, matches `g4z`) |
| **`G12-A` (`1.531B`, `N'=128`)** | **`8` 🏆** | **`4.0×`** | `0.238×` | **`4.00` (`0.0200`)** | **`0.954×`** *(exact `~1.0×`!)* | **`1e-3` — SAFE PRIMARY (`g12g_2`, `g12g_6`, `g12g_7`)** |
| **`G12-A` (`1.531B`, `N'=128`)** | `16` | `8.0×` | `0.477×` | `2.10` (`0.0105`) | `1.002×` | `1e-3` **MANDATORY** — LongCat `N'/k'` sensitivity (`g12g_3`) |
| **`G12-B` (`2.741B`, `N'=256`)** | **`8` 🏆** | **`4.0×`** | `0.151×` | **`4.00` (`0.0200`)** | **`0.605×`** *(safe `[0.6,1.5]`!)* | **`1e-3` — SAFE PRIMARY (`g12g_5`)** |
| **`G12-B` (`2.741B`, `N'=256`)** | `16` | `8.0×` | `0.302×` | `3.30` (`0.0165`) | `0.998×` | `1e-3` **MANDATORY** — Promote to `600 s` `g12f_5` ONLY if `g12g_3` beats `g12g_2` cleanly |
| `G12-B` (`2.741B`, `N'=256`) | `32` | `16.0×` | `0.605×` | `1.65` (`0.0083`) | `0.998×` | **FORBIDDEN at `z_loss=0`** (`3fefb1d` divergence!); defer unless `γ=16` is rock-solid |

---

## 2. `GMoE-G4` Optimization Theory Under `DynMBS Opt B (16/8/8)`

### 2.1 Why BF16-Cooldown Slowdown Shrinks on GMoE (`1.32× → 1.14×`) & Live-Anchored Peak HBM
- **Reduced BF16-CD Penalty:** Dense `SlimB+IC2` drops from `180 → 238 ms` (`1.32×`, `+58 ms`) during the final `10%` BF16 cooldown because NVFP4 `VOSMLP` + FP8 mixers both revert to BF16. Under `GMoE-G4`, routed experts **already run in BF16** throughout training (`infer_wfmt="bf16"`), so BF16 cooldown only slows the `H/G/A` mixers + `shared/proj/merge` (`~+30 ms` instead of `+58 ms` → **`1.14×` CD slowdown**!), partially offsetting MoE's `+16–29%` main-phase step time!
- **Live-Anchored Peak HBM at `DynMBS Opt B (16/8/8)` (`g11f_2` live baseline = `65.3 GiB`):**
  - Adding Whole-Tensor FP32 Expert ZeRO-1 + `3×EMA/8` + `3×SWA/8` + DDP ZClip (`14.0 B/param`: `+15.75 GiB` `G12-A`, `+31.50 GiB` `G12-B`) + net `mbs=8` MoE preactivations (`+8.1 GiB`) + transient Eval FP32 weight backup (`+4.50 / +9.00 GiB`) yields **`~93.7 GiB` peak (`35%` HBM3e)** for `G12-A` and **`~113.9 GiB` peak (`42%` HBM3e)** for `G12-B` — **`>150 GiB` headroom** on `268.6 GiB` B300!

### 2.2 Exact Horizon-Law WD, Warmup, EMA & OKLS-`rf` Tables (`120 s` Gate & `600 s` Full)
All arms use `hyb_norokls_normuon_v3` with `cosWSD(0.30)`, `fp8_bf16_cooldown_frac=0.10`, `prog_res_mbs="16,8,8"`, `prog_res_stages="256:0.10,384:0.25,512:0.65"`, `prog_res_lr_mults="1.15,1.00,1.00"`, `ema_power_sigmas="0.015,0.030,0.060"`, `ema_update_every=2`, `okls_rf_anneal="0.0:20,0.40:28,0.70:40"`, and exact Cautious-WD Horizon Law $\lambda_g = \Lambda_g / (c_{\text{cwd}} \cdot \eta_{g,0} \cdot I_{\text{LR}})$ ($c_{\text{cwd}} = 0.47$, $I_{\text{LR}} = \sum_{t=1}^T m(t) s_{\text{lr}}(t)$):
- **Shared Targets:** `600 s` Full $\Lambda = (0.370, 0.0475, 0.0317)$ (`OKLS / NorMuon / Conv`); `120 s` Gate $\Lambda = (0.125, 0.0155, 0.0110)$.
- **Sparse Expert WD Law (`aux_experts`, Whole-Tensor FP32 ZeRO-1, `CautiousAdamW`, `lr = aux_lr`):** Because each expert in `G12-A` (`k'/N' = 1/16`) receives dense nonzero gradients on `~4,100` tok/rank (`32,800` global tok/step) while `G12-B` (`1/32`) receives half as many tokens/expert (`16,400` global tok/step), decoupled weight decay decays *all* experts every step regardless of hit rate! To prevent over-decaying tail specialists in `G12-B`, we target **$\Lambda_{\text{exp}} = 0.045$ (`G12-A`, `600 s`) / `0.016` (`120 s`)** and **$\Lambda_{\text{exp}} = 0.036$ (`G12-B`, `600 s`) / `0.013` (`120 s`)** (`0.80×` sparse damping on `256`-expert banks).
- **Warmup Calibration (`init_steps = budget / 0.155` in `train_vos.py`):** Setting `warmup_frac = 0.05` (Dense, `194` st), `0.045` (`G12-A`, `174` st), and `0.040` (`G12-B`, `155` st) locks warmup strictly at **`~52–55%` of Stage 1 (`256²`)** across every arm!

| Regime (`Opt B 16/8/8`, `lr=0.039`, `mlp=1.365e-3`, `conv=1.30e-3`, `aux=1.43e-3 [600s] / 1.56e-3 [120s]`) | Stage `ms` (`256/384/512/CD`) | Avg `ms` | `T` (`s1/s2/s3`) | `warm_frac` (`w`) | Clips | `I_lr` | **`wd`** | **`mlp_wd`** | **`conv_wd`** | **`exp_wd`** | `ewd` |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **600s `G12-0` Dense Ctrl** *(live `g11f_2` `T=3,715`)* | `105/114/180/238` | `161.8` | `3,708` (`371/927/2410`) | `0.050` (`194`) | `261.1k` | `3,097` | **`0.0066`** | **`0.0244`** | **`0.0170`** | `—` | `0.025` |
| **600s `G12-A` `1.53B` Triton** (`+20%` FP8) | `126/137/216/246` | `190.3` | `3,154` (`315/788/2051`) | `0.045` (`174`) | `222.0k` | `2,629` | **`0.0077`** | **`0.0282`** | **`0.0197`** | **`0.0255`** | `0.025` |
| **600s `G12-A` `1.53B` + Gluon TMA** (`+16%`) | `122/133/209/239` | `184.3` | `3,256` (`326/814/2116`) | `0.045` (`174`) | `229.2k` | `2,718` | **`0.0074`** | **`0.0272`** | **`0.0191`** | **`0.0246`** | `0.025` |
| **600s `G12-B` `2.74B` Triton** (`+29%` FP8) | `136/147/232/262` | `204.2` | `2,939` (`294/735/1910`) | `0.040` (`155`) | `206.9k` | `2,454` | **`0.0082`** | **`0.0302`** | **`0.0211`** | **`0.0218`** | `0.025` |
| *600s `G12-A` `lr=0.035`, `s3=0.70` (`g11f_8` twin)* | `126/137/216/246` | `194.4` | `3,086` (`247/679/2160`) | `0.045` (`174`) | `213.3k` | `2,561` | **`0.0088`** | **`0.0322`** | **`0.0226`** | **`0.0291`** | `0.025` |
| **120s `G12-0` Dense Ctrl** | `105/114/180/238` | `161.8` | `742` (`74/186/482`) | `0.050` (`39`) | `52.2k` | `620` | **`0.0110`** | **`0.0389`** | **`0.0290`** | `—` | `0.018` |
| **120s `G12-A` `1.53B` Triton** | `126/137/216/246` | `190.3` | `631` (`63/158/410`) | `0.045` (`35`) | `44.4k` | `527` | **`0.0129`** | **`0.0459`** | **`0.0342`** | **`0.0414`** | `0.018` |
| **120s `G12-A` `1.53B` + Gluon TMA** | `122/133/209/239` | `184.3` | `651` (`65/163/423`) | `0.045` (`35`) | `45.8k` | `544` | **`0.0125`** | **`0.0444`** | **`0.0331`** | **`0.0401`** | `0.018` |
| **120s `G12-B` `2.74B` Triton** | `136/147/232/262` | `204.2` | `588` (`59/147/382`) | `0.040` (`31`) | `41.4k` | `492` | **`0.0139`** | **`0.0491`** | **`0.0366`** | **`0.0360`** | `0.018` |

*(If live B300 `120 s` Gate timings differ by `>8%` from the `+20% / +16% / +29%` step-time priors above, rescale `wd / mlp_wd / conv_wd / exp_wd` inversely by `T_proj / T_meas` before launching the `600 s` Showdown!)*

### 2.3 Parameter Group Partitioning, `route_bias` Cooldown Stationarity & EMA Shadowing
- **`mlp` (`NorMuon`, `mlp_lr=1.365e-3`, `mlp_wd` above):** `proj`, `merge`, `shared.fc1`, `shared.fc2` (`32` dense 2D matrices across `8L`); frozen `inner_norm.weight` (`requires_grad=False`) excluded from all optimizer groups.
- **`aux_router` (Plain AdamW inside 1-CG `aux_opt`):** `router_w` (`lr = base_lr = 2.0e-3` safe primary [or `3.0e-3` in `γ=16` check], `eps = 1e-16`, `wd = 0.0`, `cautious = False`, `cautious_wd = False`, scaled by WSD `set_lr_scale`).
- **`aux_experts` (Whole-Tensor FP32 ZeRO-1 `CautiousAdamW`, `1×w1 + 1×w2` per rank):** `lr = base_lr = aux_lr`, `eps = 1e-8`, `wd = exp_wd`, `cautious = True`, `cautious_wd = True`.
- **`route_bias` Proportional Controller (`u_0 = 0.01`) Cooldown Lock & EMA Parity:**
  1. **Schedule-Coupled Rate $u(t) = u_0 \cdot \text{lr\_scale}(t)$ (with hard freeze at `progress >= 0.90` BF16 CD):** Prevents `route_bias` from oscillating against frozen `router_w` during the WSD cosine tail and guarantees stationary routing assignments during SWA (`swa_tail_fracs="0.05,0.10,0.15"`).
  2. **Joint `ShardedPowerModelEMA` & SWA Shadowing:** Shadow persistent `route_bias` (`64 KiB` total) with the exact same `σ ∈ {0.015, 0.030, 0.060}` / SWA weights as `parameters()` so slow-EMA `router_w` and slow-EMA `route_bias` remain strictly time-aligned during online `eval_v3`, shadow soup, and offline FP64 Fork-After-Rewind Soup!

---

## 3. Exact 8-Arm Gen 12 `120 s` Gate (`g12g_*`) & `600 s` Showdown (`g12f_*`) Matrix

**Common Pinned Defaults (All 8 Arms):** `train_manifest_v9_noleak.json`, `v9_sav_long_balanced_v2`, `DynMBS Opt B (16/8/8)`, `prog_res_stages="256:0.10,384:0.25,512:0.65"`, `prog_res_lr_mults="1.15,1.00,1.00"`, `lr=0.039`, `mlp_lr=1.365e-3`, `aux_conv_lr=1.30e-3`, `aux_lr=1.43e-3` (`600 s`) / `1.56e-3` (`120 s`), `cosWSD(0.30)`, `fp8_bf16_cooldown_frac=0.10`, `temporal_stride_prob=0.0`, `ema_update_every=2`, `okls_rf="0.0:20,0.40:28,0.70:40"`, `NCCL_NVLS_ENABLE=0`, `--eval-v3 --eval-multiscale-640 --in-eval-shadow-soup --save-checkpoint`, `seed=42`. Disjoint prefixes **`g12g_0..7`** (`120 s` Gate) and **`g12f_0..7`** (`600 s` Full) guarantee zero `--resume` collisions.

| Arm | Run Name (`120 s` / `600 s`) | Attribution & Contrast | Arch / Active (`Total`) | `N', k'` / `γ` / `w2_mult` | `z_loss` / `router_lr` / Kernel | Aug Stack | `600 s` Fork (`0.55`) & Scientific Question |
|---:|---|---|---|---|---|---|---|
| **0** | `g12g_0` / `g12f_0_dense_ctrl_optB` | `anchor` (`g11f_2`) | Dense `SlimB+IC2` (`398.8M`) | Dense `ReLU² 7680` | `—` | Base (`cp=0.35`) | No — **`63.66%` PriMS / `59.86%` PriEMA** dense anchor |
| **1** | `g12g_1` / `g12f_1_dense_ctrl_pro6k` | `anchor` (`g11f_4`) | Dense `SlimB+IC2` (`398.8M`) | Dense `ReLU² 7680` | `—` | **Pro6k** *(below)* | No — **`59.99%` PriEMA / `81.84%` CustMS** dense anchor |
| **2** | `g12g_2` / `g12f_2_gmoe1p5b_g8_zloss` | `strict_1var` vs `0` 🏆 | **`G12-A` `398.8M` (`1.531B`)** | **`128, 8` / `γ=8` / `4.00`** | **`1e-3` / `2.0e-3` / Triton** | Base | **YES** — **Safe Primary `G12-A`**: `+3.84×` capacity at iso-active! |
| **3** | `g12g_3` / `g12f_3_gmoe1p5b_g16_zloss` | `strict_1var` vs `2` | `G12-A` `398.8M` (`1.531B`) | `128, 8` / **`γ=16`** / `2.10` | `1e-3` / `2.0e-3` / Triton | Base | **YES** — Tests LongCat `γ=N'/k'=16` WITH `z_loss=1e-3` safety! |
| **4** | `g12g_4_gmoe1p5b_g4_zloss` *(Gate)* / `g12f_4_gmoe1p5b_zloss0_or_lr35` *(Full)* | `strict_1var` vs `2` *(Gate)*; adaptive *(Full)* | `G12-A` `398.8M` (`1.531B`) | Gate: **`γ=4`** / `4.00` *(Full: win `γ*`)* | Gate: `1e-3` *(Full: **`z_loss=0` ablation** OR **`lr=0.035, s3=0.70`**)* | Gate: Base *(Full: Pro6k if `lr35`)* | **YES (`600 s`)** — Gate sweeps `γ ∈ {4,8,16}`; Full tests `z_loss=0` necessity (only if `γ*<=8`) OR `g11f_8` `lr=0.035, s3=0.70` sweet spot! |
| **5** | `g12g_5` / `g12f_5_gmoe2p7b_g8_zloss` | `strict_1var` vs `2` 🏆 | **`G12-B` `400.9M` (`2.741B`)** | **`256, 8` / `γ=8` / `4.00`** *(Full: `γ=16 / 3.30` if Arm 3 wins Gate!)* | **`1e-3` / `2.0e-3` / Triton** | Base | **YES** — **Capacity Scaling**: does `2.74B` (`N'=256`) beat `1.53B` iso-time despite `-7%` steps? |
| **6** | `g12g_6` / `g12f_6_gmoe1p5b_pro6k_dream` | `bundled_recipe` vs `1` & `2` 🏆 | **`G12-A` `398.8M` (`1.531B`)** | Gate: `γ=8 / 4.00` *(Full: winning `γ*`)* | `1e-3` / `2.0e-3` / Triton | **Pro6k** *(below)* | **YES** — **Gen 12 Dream Stack**: MoE capacity + Pro6k Aug Stack (`g11f_4` + `G12-A`)! |
| **7** | `g12g_7` / `g12f_7_gmoe1p5b_gluon_tma` | `strict_1var` vs `2` | `G12-A` `398.8M` (`1.531B`) | `128, 8` / `γ=8` / `4.00` | `1e-3` / `2.0e-3` / **`gluon_tcgen05`** (`821b858`) | Base | **No** — Opt-in **`fc2+combine_tma`** speed arm: live `ms/step`, `+100` st gain, `0` spills, parity! |

*(**Pro6k Aug Stack** = exact `g11f_4` config: `copy_paste_prob=0.0, occluder_sweep_prob=0.25, camera_affine_prob=0.35, aug_downscale_aa=True, temporal_stride_prob=0.0`. **Arm 7 Pre-Flight Gate:** Enable `821b858` `gluon_tcgen05` `fc2+combine_tma` ONLY after CPU/1-GPU audit verifies `0/0 B` register spills and `< 1e-2` BF16 parity vs `triton_grouped.py`; if `gluon_tcgen05` fails audit before launch, repurpose Arm 7 to **`router_lr = 3.0e-3` vs `2.0e-3`** strict 1-var ablation against Arm 2 so zero GPU slot is wasted!)*

---

## 4. Quantitative Router-Wakeup, Systems, Promotion & Post-Gen-12 Soup Gates

### 4.1 Mandatory Router-Wakeup & Systems Health Gates (Logged Every `100` Steps Across `L0..L7`)

| Gate Metric | Step-0 Baseline (`G12-A` / `G12-B`) | **120 s Gate PASS (`g12g_*`)** | **600 s Full PASS (`g12f_*`)** | Hard Fail / Abort Trigger |
|---|---|---|---|---|
| **Dead Experts (`count == 0` over last `50` st)** | `0.0%` | **`0.0%`** across all `L0..L7` | **`0.0%`** across all `L0..L7` | Any expert dead `> 100` consecutive steps |
| **Mean Router `pmax` (`L0..L7`)** | `0.058` / `0.036` | **`> 1.35× pmax_0`** AND **`< 0.35`** | **`[0.10, 0.45]`** (sharp, non-collapsed) | Flat `<= pmax_0` (dead router) OR **`> 0.65`** (top-1 collapse!) |
| **Normalized Entropy `H / H_max`** | `0.918` / `0.927` | Strictly `< H_0/H_max`, **`> 0.55`** | **`[0.45, 0.85]`** | `> 0.91` (unwoken) OR `< 0.30` (collapsed) |
| **Load Imbalance `maxvio`** | `~0.00` | **`< 0.25`** steady-state | **`< 0.20`** steady-state | **`> 0.60`** sustained (signals `3fefb1d`-style divergence!) |
| **Controller Bias `max(|route_bias|)`** | `0.000` | **`< 0.35`** | **`< 0.50`** (`0` drift in BF16 CD) | **`> 0.85`** (bias windup) or rank-to-rank mismatch `> 0` |
| **Peak Allocated HBM (`8× B300`, `268.6 G`)** | `65.3 G` (Dense) | **`< 115 G`** (`G12-A`) / **`< 135 G`** (`G12-B`) | Same + **`0` Triton spills** | OOM or `> 160 G` (indicates broken ZeRO-1 sharding!) |
| **Training Stability (`grad_clip`, `spikes`, `NaN`)** | `0.24–0.27%`, `0` | **`0` NaN**, **`<= 1` spike**, `gc < 1.0%` | **`0` NaN**, **`<= 1` spike**, `gc < 0.6%` | Any NaN or `>= 3` spikes (immediately cut `γ` or raise `z_loss`) |

### 4.2 `120 s` Gate → `600 s` Full Promotion & Post-Gen-12 Fork-After-Rewind Soup Protocol
1. **`120 s` Gate → `600 s` Full Promotion Criteria:**
   - **Promote `G12-A` / `G12-B` to `600 s` Full** if (a) **100% of §4.1 Router & Systems Gates PASS**, (b) measured B300 step overhead is **`<= +30%` (`G12-A`) / `<= +40%` (`G12-B`)** vs `g12g_0`, and (c) iso-time `120 s` `val_loss` is **within `+0.010` of Dense** (or strictly lower — note MoE capacity gains compound monotonically with steps `T` from `630 → 3,150+`!).
   - **Auto-Select Winning `γ*` from `g12g_2` (`γ=8`), `g12g_3` (`γ=16`), `g12g_4` (`γ=4`):** Propagate `γ*` (+ matched `w2_mult`) into `600 s` `g12f_6` (Dream Stack) and `g12f_5` (`G12-B`), and recalibrate all `600 s` Horizon-Law WDs from live `120 s` measured `ms/step`.
2. **Post-Gen-12 Fork-After-Rewind Soup & Streaming Eval (`#1168`):**
   - Take the top `600 s` GMoE winner (`g12f_2` / `g12f_5` / `g12f_6`, saved at `--save-fork-frac 0.55` with owned FP32 expert moments + `route_bias`), launch **2–3 `270 s` `seed ∈ {101, 202}` cosine-rewind forks** with **`budget_seconds = 900.0`** (preventing the `#1168` `600 s` timeout bug!) and `route_bias` frozen during BF16 cooldown (`progress >= 0.90`).
   - Run **FP64 weight soup** (`weighted_soup`, averaging ALL floating tensors including `router_w`, `experts.{w1,w2}`, AND `route_bias` — safe because all forks share the identical `0.55` router basin, so expert indices stay 100% permutation-aligned!) and verify on the full **325-video streaming benchmark** (`DAVIS17 + YouTube-VOS + SA-V + MOSE + LVOS` + Custom Val) vs our live `g11f_2` / `g11f_4` dense champions!
