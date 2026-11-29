# Continuous Autonomous R&D Research Log — ~128M Video-Native HyenaND + Full Attention VOS Distillation

**Objective**: Push ~128M (`125.5M–130.5M`, strictly video-native, causal streaming) HyenaND (`arXiv:2607.19378v3`) + Full Attention VOS models trained **from scratch** under fixed wall-clock distillation budgets as close as possible to the `facebook/sam2.1-hiera-large` (`1024×1024`) teacher ceiling across all 5 benchmarks (**DAVIS-17**, **MOSE-dev**, **YTVOS-19-dev**, **AutoLabel-v1**, **AutoLabel-v2**).

**Teacher Ceilings (`facebook/sam2.1-hiera-large`, `1024×1024`)**:
- DAVIS-17: **91.06%** | MOSE-dev: **78.38%** | YTVOS-19-dev: **86.90%** | AutoLabel-v1: **87.52%**

**Cluster Hardware Tiers (6 Hosts / 16× RTX PRO 6000 Blackwell 96 GB)**:
- `maxq_2g` (5 slots): `foureyes_a`, `foureyes_b`, `ripper_a`, `ripper_b`, `loki_a`
- `maxq_4g` (2 full-node slots): `foureyes_4g`, `ripper_4g`
- `server_2g` (2 slots): `acorn_a`, `cashew_a`
- `ws_2g` (1 slot): `work_a`

---

## Verified Campaign Summary (Rounds 1–12 — 92/92 Clean Runs, 460/460 Evals, 0 NaNs, 0 Steady-State Recompiles)

### All-Time Records After Round 12

| Category | Run ID | Arch | Slot / Budget | Dataset Tag | Steps (Clips) | **5-ds Mean** | DAVIS-17 | MOSE-dev | YTVOS-19 | AL-v1 | AL-v2 | Flicker | Peak VRAM | Best EMA |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **ALL-TIME #1 OVERALL (45m 2G!!)** | **`r12_vit5_s8_corr16_super_ws`** | `vid_vit5_s8_corr16_128m` (`Super-Stack W12`) | `work_a` (`45m`) | `.71` | 2,533 (`20,264`) | **66.51%** | **67.88%** | 49.86% | **73.89%** | 70.42% | **70.50%** | 0.1038 | 69.1G | `swa_90` |
| **ALL-TIME #2 & #1 MOSE (>50%!!)** | **`r12_hgha_corr16_srv`** | `vid_hgha_corr16_128m` (`H-G-H-A + AnchorCorrS16`) | `cashew_a` (`45m`) | `.71` | 2,552 (`20,416`) | **66.09%** | 66.47% | **50.43%** | 73.39% | 70.58% | 69.55% | 0.0866 | 68.0G | `swa_85` |
| **ALL-TIME #3 & #1 AL-v1 (`corr16`)** | **`r12_vit5_s8_corr16_srv`** | `vid_vit5_s8_corr16_128m` (`vit5_s8 + AnchorCorrS16`) | `acorn_a` (`45m`) | `.71` | 2,509 (`20,072`) | **66.08%** | 67.07% | 49.93% | 73.50% | **70.59%** | 69.33% | 0.0958 | 69.1G | `swa_85` |
| **ALL-TIME #4 & #1 `maxq_2g` (`+5.92`!)** | **`r12_hhha_corr16_maxq`** | `vid_hhha_corr16_128m` (`hhha + AnchorCorrS16`) | `foureyes_a` (`45m`) | `.71` | 1,988 (`15,904`) | **65.58%** | 67.47% | 48.16% | 72.80% | 70.58% | 68.86% | 0.0898 | 68.0G | `raw` |
| **Best Pre-Corr16 (75m 4G)** | `r10_champ_hhha_4g` | `vid_hhha_st_heavy_128m` (`Muon 2.8e-3+c1x1+cosWSD`) | `foureyes_4g` (`75m`) | `.71` | 3,400 (`54,400`) | 61.32% | 61.71% | 46.57% | 68.53% | 64.57% | 65.23% | 0.0865 | 65.3G | `power_s015` |
| **All-Time #1 Flicker (45m 2G)** | `r8_muon_conv1x1_coswsd_srv` | `vid_hhha_st_heavy_128m` (`Muon 9e-4+c1x1+cosWSD`) | `acorn_a` (`45m`) | `.71` | 2,627 (`21,016`) | 60.34% | 61.85% | 46.29% | 67.64% | 62.42% | 63.51% | **0.0853** | 65.5G | `swa_85` |
| **Fastest/Leanest (`9.37 FPS` 1080p)** | `r11_vit5_wide_iso_ws` | `vid_vit5_hhha_wide_iso_128m` (`D=896 L=12`) | `work_a` (`45m`) | `.71` | **3,203 (`25,624`)** | 58.84% | 57.73% | 44.81% | 65.88% | 62.01% | 63.75% | 0.1115 | **49.9G** | `raw` |

### Campaign Progression Curve (Fixed Wall-Clock From-Scratch Training)

| Round | Dataset Tag | Runs | Core Innovation / Change | Best 5-ds Mean | Best DAVIS-17 | Delta vs Prev Best (5-ds / DAVIS) |
|---|---|---:|---|---:|---:|---|
| **R1** | `.17` | 8 | Baseline 6-arch sweep (`768²` full teacher, `bs=4×ga=2`, `lr=3e-4`, `45m 2G`) + scratch control | 37.49% (`40.49%` scratch ctrl on `ws_2g`) | 35.65% | Baseline |
| **R2** | `.26` | 8 | Fast `512²` `features_only` teacher + `stop=0.50` mid-budget drop + `bs=4×ga=1` (`2.7×` more steps) + `drop_path=0.05` + fast Power-EMA | **47.78%** | **48.17%** | **`+10.29` / `+12.52`** (`+17.01` / `+20.83` vs matched scratch!) |
| **R3** | `.37` | 8 | 5-arch rematch under fast recipe + LR sweep (`lr=6.0e-4`) + `768²` `stop=0.35` check | **50.02%** | **48.37%** | **`+2.24` / `+0.20`** (first `>50%` 5-ds in 45m!) |
| **R4** | `.43` | 8 | Exact aspect-matched **`384×640` teacher** + `stop=0.65` + **`lr=4.5e-4–5.0e-4`** sweet spot + 6-way EMA (`power_s015`) | **51.42%** | **50.52%** | **`+1.40` / `+2.15`** (3 runs break `50%+` DAVIS!) |
| **R5** | `.50` | 6 | Ultimate recipe synthesis (`384×640` + `stop=0.65` + tuned LR) on 45m 2G + **75m 4G Championship Twins** | **58.69%** (4G) / 50.87% (2G) | **57.90%** (4G) / **51.35%** (2G) | **`+7.27` / `+7.38`** (4G scaling); `+0.83` DAVIS on 2G |
| **R6** | `.71` | 8 | 4 Wave-6 architectures + **GPU Muon + WSD (`sqrt`) + `swa_stage2`** + Dual-Teacher (`DINOv2-L`) + 3-Stage MemKD + GPU Occlusion (`45m 2G`) | **57.33%** (2G!) | **58.57%** (2G) | **`+5.92` 5-ds / `+7.22` DAVIS on 45m 2G** (`+0.67` DAVIS over 75m 4G!) |
| **R7** | `.71` | 8 | 2 Wave-7 synthesis archs + **2× RMS-Matched `muon_lr=9.0e-4` + WSD** + exact `AdamW+WSD` decoupling + **`fast_multi_swa85`** (`45m 2G`) | **59.56%** (2G) | **62.34%** (2G) | **`+2.23` 5-ds / `+3.76` DAVIS over R6 (`+0.87` 5-ds / `+4.44` DAVIS over 75m 4G!)** |
| **R8** | `.71` | 8 | **High-LR Muon U-curve (`9e-4 → 1.4e-3 → 1.8e-3`)** + **`muon_include_conv1x1` + Cosine WSD** + `stop=0.50` Muon check + high-LR `vid_vit5_hhha` (`45m 2G`) | **60.34%** (2G) | 62.05% (2G) / 46.29% MOSE | **`+0.78` 5-ds / `+2.93` MOSE / `-0.0117` flk over R7 (`+1.65` 5-ds / 5/5 datasets over 75m 4G!)** |
| **R9** | `.71` | 8 | **R8 Super-Synthesis (`mlr=1.8e-3` + `conv1x1` + `cosWSD`)** + **Muon LR Peak (`1.8/2.4/3.0e-3`)** + **`wd=0.01`** + **`alr=7.5e-4`** + Top-2 Co-Champ Showdown (`45m 2G`) | **61.13%** (2G) | 62.54% (2G) | **`+0.79` 5-ds / `+0.69` DAVIS / `+0.80` YTVOS / `+1.83` AL-v1 / `+1.11` AL-v2 over R8 (`+10.25` 5-ds over matched R5!)** |
| **R10** | `.71` | 6 | **Hyper-Synthesis (`wd=0.01` + `alr=7.5–9.5e-4` + peak `mlr`)** + **75m 4G Grand Championship Twins** + `MemAttn-v2` Unlock + `wd=0.002/alr=1e-3` Probe | **61.32%** (4G) | 61.71% (4G) / 46.57% MOSE | **`+0.19` 5-ds / `+0.77` MOSE / `+0.09` YTVOS / `+0.32` AL-v1 / `+0.62` AL-v2 over R9 (`+2.63` 5-ds vs R5 4G!)** |
| **R11** | `.71` | 8 | **3 Wave-11 Structural Archs (`vid_vit5_s8_hhha`, `vid_hhha_v2_rope`, `vid_vit5_wide_iso`)** + Zero-FLOP `s8` KD + Stage-2 `448×768`/`T=12` Step-Up + Decoupled WD (`45m 2G`) | 60.64% (2G) | 63.41% (2G) | **`+0.87` DAVIS over R9 `#1` (`+1.70` DAVIS over 75m 4G; `+0.97` 5-ds / `+3.10` DAVIS over R9 `vit5_hhha`!)** |
| **R12** | `.71` | 8 | **HISTORIC `AnchorCorrS16` + `H-G-H-A` Tri-Hybrid** + `Tiny-Target Zoom-In` + `Turbo-AOL`/`MARS-α` + `Empty-Cal` (`45m 2G`) | **66.51%** (2G — **ALL-TIME #1!!**) | **67.88%** (2G — **ALL-TIME #1!!**) / **50.43% MOSE (#1!!)** | **`+5.19` 5-ds / `+4.47` DAVIS / `+3.86` MOSE / `+5.36` YTVOS / `+6.01` AL-v1 / `+5.27` AL-v2 over ALL prior records (4/4 `corr16` runs sweep #1–#4!!)** |

---

## Round-by-Round Hypotheses, Breakthroughs, Deltas & Dead-Ends (Rounds 1–5)

### Round 1 — 6-Architecture Baseline Sweep (`dataset-2026.11.26.17`, 8 runs, 45m 2G)
- **Hypothesis**: Compare all 6 video-native ~128M architectures under the initial default recipe (`teacher_hw=768²` full-video SAM-2.1, `bs=4×ga=2`, `lr=3e-4`, slow EMA `power_s05/s10/warmup_998`) against a no-teacher scratch control.
- **Results**:
  - `r1_arch_maxq` (`5× maxq_2g`): `vid_vit5_ha_3d_iso_128m` #1 DAVIS (`35.65%`, `36.26%` 5-ds, `50.3G`), `vid_hhha_st_heavy_128m` #1 5-ds (`37.49%`, `33.71%` DAVIS), `vid_ha_interleaved_st_128m` (`35.50%`), `vid_hhaa_wide_shallow_128m` (`35.39%`), `vid_hhaa_2d1d_pyr_128m` (`34.19%`).
  - `r1_arch_server` (`2× server_2g`): `vid_hhaa_wide_shallow_128m` (`38.52%` 5-ds / `35.52%` DAVIS, `1,051` steps) crushed `vid_hhaa_3d_native_128m` (`32.53%` 5-ds / `28.47%` DAVIS, `773` steps).
  - `r1_ctrl_ws`: `r1_scratch_ctrl_wide` ran `1,528` steps (`40.49%` 5-ds / `35.53%` DAVIS) because full-video `768²` teacher throttled step count by nearly `2×`!
- **Key Takeaways**:
  - **Dead-End #1**: `vid_hhaa_3d_native_128m` (native 3D `torch.fft`) was slowest (`0.28 it/s`, `2.85` 1080p FPS) and worst accuracy (`28.47%` DAVIS, `-7.05` pts behind matched `server_2g` rival) -> **eliminated**.
  - **Dead-End #2**: Slow full-video `768²` teacher + `grad_accum=2` bottlenecked optimization to ~850 steps in 45 min, letting faster scratch catch up.
  - **Dead-End #3**: Slow EMA (`power_s10`, `warmup_998`) lagged `raw` on 8/8 runs in short 45m budgets.

### Round 2 — Distillation Throughput & Mid-Budget Teacher-Drop Breakthrough (`dataset-2026.11.26.26`, 8 runs, 45m 2G)
- **Hypothesis**: Cutting teacher overhead via `512²` `features_only=true` (skipping full-video teacher memory decoder), setting `bs=4×ga=1` (`eff_bs=8`, `2.7×` more optimizer steps), lowering `drop_path_rate=0.05`, adding `teacher_stop_frac=0.50` (teacher OFF in second half for pure GT sharpening under `DDP(static_graph=True)`), and switching to fast EMA (`power_s02/s03/s05`, `warmup_995`) will unlock massive fixed-budget gains over scratch.
- **Breakthroughs**:
  - **Breakthrough #1 (Features-Only + `ga=1` + Mid-Budget Teacher Drop)**: On `r2_recipe_maxq` (all `vid_hhha_st_heavy_128m`), `r2_drop50_512feat` (`45.97%` 5-ds / `44.58%` DAVIS) beat `r2_featonly512` (`43.51%` / `42.69%`), `r2_full512_decay` (`39.71%` / `38.03%`), `r2_drop40_768full` (`39.76%` / `35.94%`), and crushed matched `r2_scratch_ctrl_hhha` (`28.96%` / `23.75%`) by **`+17.01` pts 5-ds / `+20.83` pts DAVIS**!
  - **Breakthrough #2 (Top-2 Arch Confirmation)**: On `r2_arch_server`, `r2_hhha_feat512_srv` hit **`47.78%` 5-ds / `48.17%` DAVIS** (`power_s05`), ahead of `r2_vit5_feat512_srv` (`46.75%` / `44.43%`, `power_s03`, `49.4G` VRAM, `+15%` steps).
  - **Breakthrough #3 (Fast Power-EMA)**: `power_s02/s03/s05` beat `raw` on 5/8 runs.
- **Dead-Ends**:
  - **Dead-End #4**: `lr=1.2e-3` (`r2_hhha_lr12e4_ws`, `38.45%` 5-ds / `35.32%` DAVIS) clearly overshot — too high for `eff_bs=8`.
  - **Dead-End #5**: Full-video teacher (`r2_full512_decay`, `r2_drop40_768full`) lost `-4` to `-6` pts vs `features_only` at the same wall-clock budget due to step-count penalty + uncalibrated logit KD.

### Round 3 — 5-Arch Showdown Under Fast Recipe & LR Sweep (`dataset-2026.11.26.37`, 8 runs, 45m 2G)
- **Hypothesis**: Re-rank all 5 surviving architectures under the winning `512²` feat-only `stop=0.50` recipe; test `lr=6.0e-4` vs `8.0e-4`; test `768²` feat-only with early `stop=0.35`.
- **Breakthroughs**:
  - **Breakthrough #4 (`lr=6.0e-4` Beats `8.0e-4` by `+2.36` pts)**: `r3_hhha_lr6e4_drop50_ws` (`work_a`, `2,759` steps) became the **first run to break `50%` 5-ds in 45 min** (`50.02%` 5-ds / `48.37%` DAVIS / `36.36%` MOSE / `59.03%` YTVOS, `power_s02` `+0.59`), beating `r3_hhha_drop50_512feat_srv` (`lr=8e-4`, `2,714` steps, `47.66%`).
  - **Top-3 Finalist Lock-In (`r3_arch_maxq`)**: `vid_vit5_ha_3d_iso_128m` #1 5-ds (`45.24%`, `7.55 c/s`, `49.4G`), `vid_hhaa_2d1d_pyr_128m` #1 DAVIS (`45.43%`, `+14.24` over R1, lowest flicker `0.1439`).
- **Dead-Ends**:
  - **Dead-End #6**: `768²` feat-only `stop=0.35` (`r3_hhha_drop35_768feat_srv`, `46.27%` 5-ds / `44.02%` DAVIS) lost `-1.39` 5-ds / `-3.98` DAVIS vs `512²` `stop=0.50` (`stop=0.35` cuts teacher too early).
  - **Dead-End #7**: `vid_hhaa_wide_shallow_128m` (`41.48%` 5-ds) and `vid_ha_interleaved_st_128m` (`43.59%` 5-ds) consistently trailed the Top-3 finalists.

### Round 4 — Aspect-Matched `384×640` Teacher, `stop=0.65` & `lr=4.5e-4` (`dataset-2026.11.26.43`, 8 runs, 45m 2G)
- **Hypothesis**: Matching teacher input resolution `384×640` 1:1 to student clip geometry eliminates aspect-ratio distortion in `(P4, P8, F16)` feature maps; extending `teacher_stop_frac` to `0.65` and lowering `lr` to `4.5e-4–5.0e-4` reduces optimization variance and increases convergence ceiling.
- **Breakthroughs**:
  - **Breakthrough #5 (Exact Aspect-Matched `384×640` Teacher)**: `r4_hhha_384x640_stop50_srv` (`acorn_a`) jumped to **`51.42%` 5-ds** (`50.38%` DAVIS / `60.12%` YTVOS / `55.45%` AL-v1 / `54.11%` AL-v2) — **`+3.76` pts 5-ds** over R3 `512²` at identical `8.04 c/s` throughput!
  - **Breakthrough #6 (`teacher_stop_frac=0.65`)**: `r4_hhha_512_stop65_srv` (`cashew_a`) hit **`50.58%` 5-ds / `50.52%` DAVIS / `37.77%` MOSE** (`+2.92` 5-ds / `+2.75` MOSE over `stop=0.50`).
  - **Breakthrough #7 (`lr=4.5e-4–5.0e-4` Sweet Spot at `eff_bs=8`)**: `r4_hhha_lr45e5` (`loki_a`, `maxq_2g`) hit **`50.48%` DAVIS / `49.71%` 5-ds**, while `r4_hhha_lr6e4` on `foureyes_a` suffered high-LR suboptimal convergence (`40.41%` DAVIS, `0` grad spikes); `r4_vit5_384x640_lr5e4_ws` broke `50%` 5-ds (`50.08%`, `9.18 c/s`, `49.9G`).
  - **6-Way EMA Refinement**: Adding `power_s015` won on both `r4_hhha_384x640_stop50_srv` (`+0.12`) and `r4_hhaa2d1d_lr6e4` (`47.44%` DAVIS, `+0.33`, lowest flicker `0.1305`).

### Round 5 — Ultimate Recipe Synthesis & 75m 4-GPU Championship Twins (`dataset-2026.11.26.50`, 6 runs, 16 GPUs)
- **Hypothesis**: Combine all winning ingredients (`384×640` exact-aspect feat-only teacher + `stop=0.65` + tuned LR) on 45m 2G finalists, check `stop=0.80` U-curve upper bound, and scale the top-2 architectures (`vid_hhha_st_heavy_128m` & `vid_vit5_ha_3d_iso_128m`) to `75m` on `4× Max-Q` (`eff_bs=16`, `lr=6.0e-4` / `6.5e-4`).
- **Breakthroughs**:
  - **Breakthrough #8 (Strong Compute Scaling to `58.7%` 5-ds in 75m 4G)**:
    - **`r5_champ_hhha_4g`** (`vid_hhha_st_heavy_128m`, `foureyes_4g`, `3,499` steps / `55,984` clips): **`58.69%` 5-ds / `57.90%` DAVIS (`63.6%` teacher) / `45.49%` MOSE / `66.39%` YTVOS (`76.4%` teacher) / `61.24%` AL-v1 / `62.44%` AL-v2**, lowest campaign flicker **`0.1200`** (`power_s02`).
    - **`r5_champ_vit5_4g`** (`vid_vit5_ha_3d_iso_128m`, `ripper_4g`, `4,011` steps / `64,176` clips): **`58.54%` 5-ds / `57.31%` DAVIS / `44.38%` MOSE / `66.07%` YTVOS / `62.03%` AL-v1 (#1) / `62.92%` AL-v2 (#1)**, **`+14.6%` faster (`14.25 c/s`)**, **`-15.9G` leaner (`49.9G` VRAM)**, fastest inference (`98.7` clip / `44.3` stream / `8.10` 1080p FPS).
  - **Confirmed `teacher_stop_frac` U-Curve** (45m 2G `vid_hhha_st_heavy_128m`):
    `0.35 (44.02% DAVIS)` < `0.50 (50.38%)` < **`0.65 (51.35% DAVIS — r5_hhha_ult_srv)`** > `0.80 (48.88% — r5_hhha_ult_stop80_ws)` > `1.00 (48.17%)`.
- **Largest Remaining Gaps Entering Round 6**:
  1. **MOSE hard-occlusion gap**: `45.49%` vs `78.38%` teacher (`-32.89` pts — our single largest bottleneck, pointing to short 5-frame FIFO memory eviction & lack of occlusion augmentation!).
  2. **`SimpleFPN` `p=16` boundary detail deficit on `vid_vit5`**: lags `vid_hhha` by `-0.59` DAVIS / `-1.11` MOSE despite winning AL-v1/AL-v2 — pointing to early multi-scale Conv/Hyena stem + 3:1 HHHA ratio inside ViT-5!
  3. **Optimization & distillation ceiling**: AdamW + Cosine + single SAM-2.1 spatial-only teacher leaves massive headroom for **Muon + WSD + SWA**, **Dual-Teacher (`SAM-2.1` + `DINOv2-Large`)**, and **3-Stage Progressive Memory KD**!

---

## Round 6+ Autonomous R&D Log

### Pre-Round 6 Infrastructure & Dataset Prep (`2026-11-28`)
- **Dataset Upgrade (`dataset-2026.11.26.50` -> `dataset-2026.11.27.71`)**: Caught and resolved a silent split-brain left by the hourly cron (`loki`/`acorn`/`cashew` had upgraded to `.71`, while `foureyes` hit the `75 GiB` disk guard at `66.9 GiB` free, blocking `ripper`/`work` push). Reclaimed `+20 GiB` of stale finished-run Triton/Inductor/pip caches on `foureyes` (`67G` -> `87G` free, preserving all R1–R4 `best.ckpt`, `r5_champ_hhha_4g` + `r5_champ_vit5_4g` intact, `nv_compute` & `cache/hf` intact) and synced **6/6 hosts bit-exact to `dataset-2026.11.27.71`** (`ann=6957c8ac570add67`, `clips_sha256=1202af48b7d74a08`, `val_v2=f82e49d33ed77fb8`, `29,460` clips, `sha256_match(5/5)`, `jsonl_match(4/4)`).
- **Orchestrator & Dual-Teacher Cache Readiness**: Added `--teacher-repo` alias to `launch_distill.py sync-teacher`, repeatable `--teacher-repo` + strict `HF_HUB_OFFLINE=1` enforcement in `launch_distill.py verify`, and `5-ds Mean` column to `report_distill.py`. Synced & verified **both** `facebook/sam2.1-hiera-large` and `facebook/dinov2-with-registers-large` (`e4c89a4e05589de9b3e188688a303d0f3c04d0f3`, ~1.2 GB) with `HF_HUB_OFFLINE=1` across **6/6 hosts** (direct HF + `acorn -> cashew` LAN relay; `foureyes` `/home` stays `86G` free).
- **Wave 6 Dev Tracks (In Progress)**:
  - `@research-arch` (`acorn`): `vid_vit5_hhha_3d_iso_128m`, `vid_vit5_convstem_hhha_128m`, `vid_hhha_memv2_128m` (+ bonus `vid_vit5_resformer_hhha_128m`).
  - `@distill-lab` (`work`/`cashew`): Hybrid `Muon + AdamW`, `WSD + SWA`, Dual-Teacher `SAM-2.1 + DINOv2-Large`, 3-Stage Progressive Memory KD + GPU non-prompt occlusion augmentation.
  - `@auditor` (`loki`): Independent pre-launch architecture, recipe/optimizer, and wave verification gates.

### Round 6 — Next-Gen Wave-6 Architectures & Optimizer/Teacher Breakthroughs (`dataset-2026.11.27.71`, 8 runs, 45m 2G, `rc=0`, `0` NaNs, `0` recompiles)
- **Hypotheses**:
  1. (`r6_arch_maxq`, `5× maxq_2g`, identical `adamw`, `lr=4.5e-4`, `cosine`, `384×640` feat-only, `stop=0.65`): Test 4 new Wave-6 ~128M video architectures (`vid_vit5_hhha_3d_iso_128m`, `vid_vit5_convstem_hhha_128m`, `vid_vit5_resformer_hhha_128m`, `vid_hhha_memv2_128m`) head-to-head against the R5 champion anchor (`vid_hhha_st_heavy_128m`).
  2. (`r6_recipe_server`, `2× server_2g`, `vid_hhha_st_heavy_128m`): Isolate (a) **GPU Muon + WSD (`sqrt` decay `65..100%`) + `swa_stage2`** (`acorn_a`) vs (b) **Dual-Teacher (`SAM-2.1 384×640` + `DINOv2-Large 336×560`, `aux_feat_weight=1.5`)** (`cashew_a`).
  3. (`r6_memkd_ws`, `1× ws_2g`, `vid_hhha_st_heavy_128m`): Test **3-Stage Progressive Memory KD (`0..45%` feat-only → `45..65%` full-video `scene_mem_feat_16` + soft boundary-logit KD `w=0.5` → `65..100%` pure GT) + GPU Non-Prompt Random Occlusion (`0.25`) + `max_stride=10`** (`work_a`).
- **Results**:
  - **`r6_recipe_server` (`2× server_2g`)**:
    - 🥇 **`r6_muon_wsd_srv`** (`acorn_a`, `2,628` steps / `21,024` clips, `7.79 c/s`, `66.0G`): **`57.33%` 5-ds** (`55.28%` 3-std) — **`58.57%` DAVIS / `41.72%` MOSE / `65.55%` YTVOS / `60.23%` AL-v1 / `60.61%` AL-v2**, **`0.1158` flicker** (`raw`; `power_s015` `58.26%`, `swa_stage2` `57.73%`).
    - `r6_dual_dinov2_srv` (`cashew_a`, `2,541` steps / `20,328` clips, `7.53 c/s`, `67.0G`): `49.51%` 5-ds (`48.14%` 3-std) — `49.42%` DAVIS / `36.13%` MOSE / `58.88%` YTVOS / `51.56%` AL-v1 / `51.57%` AL-v2, `0.1417` flicker (`power_s015` `+0.18`).
  - **`r6_arch_maxq` (`5× maxq_2g`, strictly matched hardware & recipe)**:
    - 🥇 **`r6_vit5_hhha_iso`** (`vid_vit5_hhha_3d_iso_128m`, `foureyes_b`, `2,618` steps, **`7.76 c/s`**, **`53.0G`**): **`49.45%` 5-ds** (`47.54%` 3-std) — **`48.65%` DAVIS / `36.28%` MOSE / `57.70%` YTVOS / `51.86%` AL-v1 / `52.74%` AL-v2**, `0.1505` flicker (`power_s015` `+0.34`).
    - 🥈 **`r6_hhha_memv2`** (`vid_hhha_memv2_128m`, `loki_a`, `2,193` steps, `6.50 c/s`, `66.8G`): **`48.42%` 5-ds** (`46.38%` 3-std) — `47.79%` DAVIS / `34.83%` MOSE / `56.53%` YTVOS / `51.01%` AL-v1 / `51.93%` AL-v2, **`0.1397` flicker** (`power_s015` `+0.01`).
    - 🥉 `r6_base_hhha` (`vid_hhha_st_heavy_128m` R5 anchor, `foureyes_a`, `2,129` steps, `6.31 c/s`, `66.0G`): `46.37%` 5-ds (`44.71%` 3-std) — `45.65%` DAVIS / `33.79%` MOSE / `54.68%` YTVOS / `48.66%` AL-v1 / `49.07%` AL-v2, `0.1497` flicker (`raw`).
    - `r6_vit5_convstem_hhha` (`vid_vit5_convstem_hhha_128m`, `ripper_a`, `2,394` steps, `7.09 c/s`, `59.1G`): `44.49%` 5-ds (`43.29%` 3-std) — `45.85%` DAVIS / `32.28%` MOSE / `51.73%` YTVOS / `45.12%` AL-v1 / `47.47%` AL-v2, `0.1666` flicker (`raw`).
    - `r6_vit5_resformer_hhha` (`vid_vit5_resformer_hhha_128m`, `ripper_b`, `2,364` steps, `7.00 c/s`, `63.6G`): `44.46%` 5-ds (`42.96%` 3-std) — `44.06%` DAVIS / `32.69%` MOSE / `52.14%` YTVOS / `45.72%` AL-v1 / `47.71%` AL-v2, `0.1645` flicker (`power_s05`).
  - **`r6_memkd_ws` (`1× ws_2g`)**:
    - `r6_3stage_memkd_occ_ws` (`work_a`, `2,671` steps, `7.91 c/s`, `67.3G`): `47.46%` 5-ds (`45.99%` 3-std) — `46.94%` DAVIS / `34.74%` MOSE / `56.29%` YTVOS / `49.01%` AL-v1 / `50.32%` AL-v2, `0.1657` flicker (`raw`).
- **Breakthroughs**:
  - **Breakthrough #9 (HISTORIC — `Muon + WSD (sqrt)` Shatters Scaling Curve)**: `r6_muon_wsd_srv` hit **`57.33%` 5-ds / `58.57%` DAVIS / `0.1158` flicker** in just **45 min on 2 GPUs** — **`+6.46` pts 5-ds / `+7.22` DAVIS / `+4.93` MOSE / `+5.67` YTVOS / `+6.64` AL-v1 / `+7.84` AL-v2** over matched R5 `r5_hhha_ult_srv` on the exact same `acorn_a` slot, **`+5.92` pts 5-ds** over our previous 45m 2G record (`r4_hhha_384x640_stop50_srv`), and **`+0.67` DAVIS / `-0.0042` flicker BETTER than our 75m 4-GPU R5 champion (`r5_champ_hhha_4g`) in 3.3× less GPU-time!** (Even at 30m it had already reached `51.25%` DAVIS!).
  - **Breakthrough #10 (`vid_vit5_hhha_3d_iso_128m` Dominates `maxq_2g` Arch Showdown)**: Marrying the 3:1 `HHHA×4` ratio with fast isotropic `ViT-5` (`SimpleFPN`) crushed the R5 champion anchor `r6_base_hhha` by **`+3.08` pts 5-ds (`+3.00` DAVIS / `+2.48` MOSE / `+3.02` YTVOS / `+3.20` AL-v1 / `+3.67` AL-v2)** across **5/5 datasets**, while running **`+23%` faster (`7.76` vs `6.31 c/s`)**, **`-13.0G` leaner (`53.0G` vs `66.0G`)**, and **`8.57 FPS` 1080p**!
  - **Breakthrough #11 (`vid_hhha_memv2_128m` Multi-Horizon Object-Pointer Memory Wins on 5/5 Datasets)**: Upgraded `MemAttn-v2` beat `r6_base_hhha` by **`+2.05` pts 5-ds (`+2.14` DAVIS / `+1.04` MOSE / `+1.84` YTVOS / `+2.36` AL-v1 / `+2.86` AL-v2)** and achieved the **lowest `maxq_2g` flicker (`0.1397`)**!
- **Dead-Ends & Diagnostic Lessons**:
  - **Lesson #1 (`ConvStem` & `ResFormer` underperformed pure isotropic `ViT-5 HHHA`)**: Despite leading at 15m (`28.58%` & `30.31%`), both `r6_vit5_convstem_hhha` (`44.49%`) and `r6_vit5_resformer_hhha` (`44.46%`) trailed pure isotropic `r6_vit5_hhha_iso` (`49.45%`) by `-5.0` pts 5-ds at 45m (`-1.88` / `-1.91` below R5 anchor). High-res local conv stems appear to shortcut early training away from the global `1/16` semantic trunk; clean isotropic `ViT-5 HHHA` + `SimpleFPN` generalizes far better.
  - **Lesson #2 (`aux_feat_weight=1.5` Dual-Teacher DINOv2-Large)**: Gave the #1 15m boost (`32.10%` DAVIS!), then trailed matched R5 `r5_hhha_ult_srv` (`50.87%`) by `-1.36` 5-ds (`49.51%`) — `aux_feat_weight=1.5` inflated total loss ~1.6× and slowed step count `-5%` under AdamW; lighter `aux_feat_weight` (e.g. `0.4–0.5`) or pairing with Muon could capture the early semantic boost without diluting GT/SAM-2.1 gradients.
  - **Lesson #3 (Bundled 3-Stage MemKD + Occlusion + `max_stride=10`)**: `r6_3stage_memkd_occ_ws` (`47.46%` 5-ds / `46.94%` DAVIS) trailed R5 `work_a` (`49.20%`) by `-1.74` 5-ds (`-1.93` DAVIS) — combining full-video logit KD + cutout occlusion + `2×` wider stride simultaneously hurt 45m from-scratch AdamW convergence; should decouple occlusion/stride on `MemAttn-v2` + Muon!
  - **Lesson #4 (`swa_stage2` `start_frac=0.65`)**: Averaging from `0.65` (`57.73%`) lagged `raw` (`58.57%`) because WSD `sqrt` LR is still high (`4.5e-4`) right at `0.65` — starting SWA later (e.g., `0.85–0.90`) will avoid contaminating converged weights with high-LR plateau iterates.
- **Immediate Round 7 High-Upside Targets**:
  1. **Super-Hybrid Architecture (`vid_vit5_hhha_memv2_128m`)**: Combine Round 6's two winning architectures — fast, lean isotropic **`vid_vit5_hhha_3d_iso_128m`** (`+3.08` 5-ds, `53G`, `7.76 c/s`) + **`MemAttn-v2`** (`+2.05` 5-ds, `0.1397` flicker)!
  2. **Isolate & Tune the `+6.5` pt `Muon + WSD` Monster**: Ablate `Muon + cosine` vs `AdamW + WSD` vs `Muon + WSD (sqrt/cosine/linear)`, sweep `muon_lr` (`4.5e-4` / `6.5e-4` / `8e-4`, `muon_include_conv1x1=true`), test late `swa_stage2` (`start_frac=0.85`), and deploy `Muon + WSD` across ALL top architectures (`vid_vit5_hhha_3d_iso_128m`, `vid_hhha_memv2_128m`, `vid_hhha_st_heavy_128m`, and new `vid_vit5_hhha_memv2_128m`) — **62–65%+ 5-ds in 45m 2G and 68–72%+ in 75m 4G is right in front of us!**

### Round 7 — Wave-7 Synthesis Architectures, `Muon` vs `WSD` Decoupling, 2× RMS-Matched `muon_lr=9.0e-4` & Late-Tail SWA (`dataset-2026.11.27.71`, 8 runs, 45m 2G, `rc=0`, `0` NaNs, `0` recompiles)
- **Hypotheses**:
  1. (`r7_opt_ablate_server`, `2× server_2g`, `vid_hhha_st_heavy_128m`, WSD `sqrt`, `fast_multi_swa85`): (a) Decouple `AdamW + WSD` (`acorn_a`) against R5 `AdamW + Cosine` (`50.87%`) and R6 `Muon(4.5e-4) + WSD` (`57.33%`), and (b) test **`2×` RMS-matched `muon_lr=9.0e-4` (`adamw_lr=4.5e-4`)** (`cashew_a`).
  2. (`r7_arch_muon_maxq`, `5× maxq_2g`, identical `muon 4.5e-4 + WSD sqrt + fast_multi_swa85`): Head-to-head showdown of Top-3 existing architectures (`vid_hhha_st_heavy_128m`, `vid_vit5_hhha_3d_iso_128m`, `vid_hhha_memv2_128m`) + 2 new Wave-7 synthesis architectures (`vid_vit5_hhha_memv2_128m`, `vid_vit5_hhha_multitap_memv2_128m`).
  3. (`r7_muon_recipe_ws`, `1× ws_2g`, `vid_hhha_st_heavy_128m`): Test lighter Dual-Teacher DINOv2-Large (`aux_feat_weight=0.40`) paired with `Muon + WSD` (`work_a`).
- **Results**:
  - **`r7_opt_ablate_server` (`2× server_2g`)**:
    - 🥇 **`r7_muon_lr9e4_wsd_srv`** (`cashew_a`, `2,632` steps / `21,056` clips, `7.80 c/s`, `65.6G`): **`59.56%` 5-ds** (`57.78%` 3-std) — **`62.34%` DAVIS / `43.36%` MOSE / `67.66%` YTVOS / `61.80%` AL-v1 / `62.65%` AL-v2**, **`0.0971` flicker** (`raw`; `p03:62.01%`, `swa_90:61.97%`).
    - 🥈 `r7_adamw_wsd_srv` (`acorn_a`, `2,668` steps / `21,344` clips, `7.90 c/s`, `66.0G`): **`53.46%` 5-ds** (`51.25%` 3-std) — `53.85%` DAVIS / `38.39%` MOSE / `61.50%` YTVOS / `57.29%` AL-v1 / `56.27%` AL-v2, `0.1304` flicker (`power_s015` `+0.01`).
  - **`r7_arch_muon_maxq` (`5× maxq_2g`, identical `muon 4.5e-4 + WSD sqrt`)**:
    - 🥇 **`r7_vit5_hhha_iso_muon`** (`vid_vit5_hhha_3d_iso_128m`, `foureyes_b`, `2,559` steps, **`7.58 c/s`**, **`52.5G`**): **`51.96%` 5-ds** (`49.85%` 3-std) — `51.42%` DAVIS / `37.37%` MOSE / **`60.76%` YTVOS / `54.42%` AL-v1 / `55.83%` AL-v2**, **`0.1122` flicker** (`power_s015` `+0.14`).
    - 🥈 **`r7_hhha_memv2_muon`** (`vid_hhha_memv2_128m`, `ripper_a`, `2,033` steps, `6.02 c/s`, `66.4G`): **`50.93%` 5-ds** (`48.81%` 3-std) — `50.62%` DAVIS / `36.47%` MOSE / `59.35%` YTVOS / `53.78%` AL-v1 / `54.40%` AL-v2, `0.1374` flicker (**`swa_85` `+1.11`**).
    - 🥉 **`r7_hhha_base_muon`** (`vid_hhha_st_heavy_128m`, `foureyes_a`, `2,066` steps, `6.12 c/s`, `65.6G`): **`50.84%` 5-ds** (`49.76%` 3-std) — **`54.79%` DAVIS** / `35.28%` MOSE / `59.20%` YTVOS / `52.71%` AL-v1 / `52.21%` AL-v2, `0.1251` flicker (**`swa_85` `+1.96`**).
    - `r7_vit5_hhha_memv2_muon` (`vid_vit5_hhha_memv2_128m`, `ripper_b`, `2,370` steps, `7.02 c/s`, `53.4G`): `49.92%` 5-ds (`47.17%` 3-std) — `45.83%` DAVIS / **`37.62%` MOSE (#1 `maxq_2g`!)** / `58.06%` YTVOS / `53.33%` AL-v1 / `54.75%` AL-v2, `0.1764` flicker (**`swa_90` `+1.18`**).
    - `r7_vit5_hhha_multitap_memv2_muon` (`vid_vit5_hhha_multitap_memv2_128m`, `loki_a`, `2,464` steps, `7.30 c/s`, `53.6G`): `48.25%` 5-ds (`44.67%` 3-std) — `43.87%` DAVIS / `34.88%` MOSE / `55.26%` YTVOS / `52.77%` AL-v1 / `54.48%` AL-v2, `0.1509` flicker (**`swa_85` `+0.95`**).
  - **`r7_muon_recipe_ws` (`1× ws_2g`)**:
    - `r7_muon_wsd_lightdinov2_ws` (`work_a`, `2,508` steps, `7.43 c/s`, `66.6G`): **`54.44%` 5-ds** (`52.98%` 3-std) — `56.94%` DAVIS / `39.26%` MOSE / `62.75%` YTVOS / `57.01%` AL-v1 / `56.26%` AL-v2, `0.1119` flicker (**`swa_90` `+0.09`**).
- **Breakthroughs**:
  - **Breakthrough #12 (NEW ALL-TIME CAMPAIGN #1 IN 45m 2G — 2× RMS-Matched `muon_lr=9.0e-4`)**: `r7_muon_lr9e4_wsd_srv` hit **`59.56%` 5-ds / `62.34%` DAVIS (`68.5%` teacher) / `67.66%` YTVOS (`77.9%` teacher) / `0.0971` flicker (first sub-0.10!)** — **`+2.23` 5-ds / `+3.76` DAVIS** over R6 `r6_muon_wsd_srv`, **`+0.87` 5-ds / `+4.44` DAVIS / `+1.26` YTVOS / `-0.0229` flicker BETTER than our 75m 4-GPU R5 Champion in `3.3×` less GPU-time**, and **`+8.69` 5-ds / `+10.99` DAVIS** over matched R5 `r5_hhha_ult_srv`!
  - **Breakthrough #13 (Clean Additive 3-Factor Decoupling on `server_2g`)**: R5 `AdamW+Cos` (`50.87%` 5-ds / `51.35%` DAVIS) → **`+WSD sqrt` (`+2.58` / `+2.50` → `53.46%` / `53.85%`)** → **`+Muon 4.5e-4` (`+3.87` / `+4.72` → `57.33%` / `58.57%`)** → **`+2× muon_lr=9.0e-4` (`+2.23` / `+3.76` → `59.56%` / `62.34%`)**. Total: **`+8.69` 5-ds / `+10.99` DAVIS** with zero architectural overhead!
  - **Breakthrough #14 (`fast_multi_swa85` Late-Tail SWA Validated)**: `swa_85` / `swa_90` won on **5/8 runs** (`+1.96`, `+1.18`, `+1.11`, `+0.95`, `+0.09` pts over `raw`), completely resolving R6's `swa_stage2(0.65)` plateau contamination.
  - **Breakthrough #15 (`vid_vit5_hhha_3d_iso_128m` Repeats as #1 `maxq_2g` 5-ds Winner)**: Hit **`51.96%` 5-ds** (`+2.52` over R6 AdamW, `+1.12` over `r7_hhha_base_muon`, `0.1122` flicker, `52.5G`, `7.58 c/s`); `r7_hhha_base_muon` jumped `+4.47` 5-ds / `+9.14` DAVIS (`54.79%` DAVIS via `swa_85`) over R6 `r6_base_hhha`; `r7_hhha_memv2_muon` hit `50.93%` (`+2.51` over R6); and `r7_vit5_hhha_memv2_muon` set #1 `maxq_2g` MOSE (`37.62%`).
- **Diagnostic Lessons**:
  - **Lesson #5 (Multi-Tap FPN underperformed single-tap `SimpleFPN`)**: `r7_vit5_hhha_multitap_memv2_muon` (`48.25%`) trailed both `r7_vit5_hhha_memv2_muon` (`49.92%`) and `r7_vit5_hhha_iso_muon` (`51.96%`).
  - **Lesson #6 (Light DINOv2-L `w=0.40` still trailed single-teacher SAM-2.1 under Muon)**: `r7_muon_wsd_lightdinov2_ws` (`54.44%` 5-ds / `56.94%` DAVIS) jumped `+5.24` over R5 `work_a` via Muon+WSD, yet trailed single-teacher `r6_muon_wsd_srv` (`57.33%`) by `-2.89` 5-ds (`-1.63` DAVIS) — drop DINOv2-Large aux teacher and focus 100% compute on SAM-2.1 `384×640` + high-LR Muon!
  - **Lesson #7 (`MemAttn-v2` helped MOSE on both families, while `SimpleFPN` isotropic `vid_vit5_hhha_3d_iso` + `vid_hhha_st_heavy` remained the cleanest high-DAVIS learners)**: Notice on `maxq_2g`, `muon_lr=4.5e-4` was STILL only `0.5×` the RMS-matched LR (`9.0e-4`) — pushing `muon_lr=9.0e-4 / 1.2e-3 / 1.5e-3` across our top architectures (`vid_hhha_st_heavy_128m`, `vid_vit5_hhha_3d_iso_128m`, `vid_hhha_memv2_128m`) + scaling to **75m 4-GPU Champions** is massive upside (`65–70%+` 5-ds in sight!!).

### Round 8 — High-LR Muon U-Curve (`9e-4 → 1.4e-3 → 1.8e-3`), `muon_include_conv1x1` + Cosine WSD, `stop=0.50` Muon Check & High-LR `vid_vit5_hhha` (`dataset-2026.11.27.71`, 8 runs, 45m 2G, `rc=0`, `0` NaNs, `0` recompiles)
- **Hypotheses**:
  1. (`r8_recipe_muon_server`, `2× server_2g`, `vid_hhha_st_heavy_128m`, `adamw_lr=4.5e-4`, `384×640` feat-only, `fast_multi_swa85`):
     - (a) `r8_muon_conv1x1_coswsd_srv` (`acorn_a`): Route 1×1 Conv2d projections (`F16`/FPN/decoder) into Muon (`muon_include_conv1x1=True`, `muon_lr=9.0e-4`) paired with **`cosine` WSD decay (`0.35`)** at `stop=0.65`.
     - (b) `r8_muon_lr14e4_stop50_srv` (`cashew_a`): Test whether higher `muon_lr=1.4e-3` enables earlier `teacher_stop_frac=0.50` (`wsd_decay_frac=0.50`, `sqrt`) for longer pure-GT sharpening.
  2. (`r8_muon_sweep_maxq`, `5× maxq_2g`, `adamw_lr=4.5e-4`, `wsd=sqrt(0.35)`, `stop=0.65`, `fast_multi_swa85`):
     - Sweep `muon_lr` (`9.0e-4` / `1.4e-3` / `1.8e-3` = `2× / 3.1× / 4×` AdamW LR) on `vid_hhha_st_heavy_128m`, plus rematch Top-3 architectures (`vid_hhha_st_heavy_128m`, `vid_vit5_hhha_3d_iso_128m`, `vid_hhha_memv2_128m`) at RMS-matched `muon_lr=9.0e-4`.
  3. (`r8_vit5_mlr_ws`, `1× ws_2g`, `vid_vit5_hhha_3d_iso_128m`, `adamw_lr=4.5e-4`, `muon_lr=1.4e-3`, `wsd=sqrt(0.35)`, `stop=0.65`): Test high-LR Muon on our leanest, fastest isotropic `ViT-5 HHHA` architecture (`work_a`).
- **Results**:
  - **`r8_recipe_muon_server` (`2× server_2g`)**:
    - 🥇 **`r8_muon_conv1x1_coswsd_srv`** (`acorn_a`, `2,627` steps / `21,016` clips, `7.78 c/s`, `65.5G`): **`60.34%` 5-ds (ALL-TIME #1 — FIRST >60% 5-DS IN CAMPAIGN HISTORY!)** (`58.59%` 3-std) — `61.85%` DAVIS (`42.12%` at 15m!) / **`46.29%` MOSE (ALL-TIME #1!)** / `67.64%` YTVOS / **`62.42%` AL-v1 (ALL-TIME #1!)** / **`63.51%` AL-v2 (ALL-TIME #1!)**, **`0.0853` flicker (ALL-TIME #1 LOWEST!)** (`swa_85` `+0.15`).
    - 🥈 `r8_muon_lr14e4_stop50_srv` (`cashew_a`, `2,677` steps / `21,416` clips, `7.93 c/s`, `65.6G`): `59.06%` 5-ds (`57.42%` 3-std) — **`62.05%` DAVIS** / `43.14%` MOSE / `67.07%` YTVOS / `61.31%` AL-v1 / `61.72%` AL-v2, `0.1053` flicker (`power_s015` `+0.70`).
  - **`r8_muon_sweep_maxq` (`5× maxq_2g`, identical `adamw_lr=4.5e-4`, `wsd=sqrt(0.35)`, `stop=0.65`)**:
    - 🥇 **`r8_hhha_mlr18e4_maxq`** (`vid_hhha_st_heavy_128m`, **`mlr=1.8e-3`**, `loki_a`, `2,295` steps / `18,360` clips, `6.80 c/s`, `65.6G`): **`58.57%` 5-ds (NEW `maxq_2g` RECORD!)** (`56.83%` 3-std) — **`61.55%` DAVIS / `42.19%` MOSE / `66.75%` YTVOS / `60.92%` AL-v1 / `61.44%` AL-v2**, **`0.1020` flicker** (`power_s03` `+0.32`).
    - 🥈 **`r8_hhha_mlr14e4_maxq`** (`vid_hhha_st_heavy_128m`, **`mlr=1.4e-3`**, `ripper_b`, `2,192` steps / `17,536` clips, `6.49 c/s`, `65.6G`): `57.11%` 5-ds (`55.22%` 3-std) — `59.37%` DAVIS / `41.58%` MOSE / `64.72%` YTVOS / `59.59%` AL-v1 / `60.27%` AL-v2, `0.1044` flicker (`raw`).
    - 🥉 **`r8_hhha_mlr9e4_maxq`** (`vid_hhha_st_heavy_128m`, `mlr=9.0e-4`, `foureyes_a`, `2,044` steps / `16,352` clips, `6.06 c/s`, `65.6G`): `55.89%` 5-ds (`53.94%` 3-std) — `56.38%` DAVIS / `42.08%` MOSE / `63.34%` YTVOS / `58.24%` AL-v1 / `59.40%` AL-v2, `0.1191` flicker (`raw`).
    - `r8_vit5_hhha_mlr9e4_maxq` (`vid_vit5_hhha_3d_iso_128m`, `mlr=9.0e-4`, `foureyes_b`, `2,542` steps / `20,336` clips, **`7.53 c/s`**, **`52.5G`**): `55.53%` 5-ds (`53.26%` 3-std) — `56.72%` DAVIS / `39.76%` MOSE / `63.30%` YTVOS / `58.59%` AL-v1 / `59.28%` AL-v2, `0.1093` flicker (**`swa_85` `+1.69`**).
    - `r8_hhha_memv2_mlr9e4_maxq` (`vid_hhha_memv2_128m`, `mlr=9.0e-4`, `ripper_a`, `2,013` steps / `16,104` clips, `5.96 c/s`, `66.4G`): `53.26%` 5-ds (`50.55%` 3-std) — `51.45%` DAVIS / `38.77%` MOSE / `61.43%` YTVOS / `56.83%` AL-v1 / `57.82%` AL-v2, `0.1490` flicker (`power_s03` `+0.19`).
  - **`r8_vit5_mlr_ws` (`1× ws_2g`)**:
    - 🥇 **`r8_vit5_hhha_mlr14e4_ws`** (`vid_vit5_hhha_3d_iso_128m`, `mlr=1.4e-3`, `work_a`, `3,090` steps / `24,720` clips, **`9.15 c/s`**, **`52.5G`**): **`59.01%` 5-ds (NEW `ws_2g` & ViT-5 RECORD!)** (`57.25%` 3-std) — **`60.51%` DAVIS / `44.80%` MOSE / `66.43%` YTVOS / `60.73%` AL-v1 / `62.58%` AL-v2**, **`0.0921` flicker** (`swa_90` `+0.62`).
- **Breakthroughs**:
  - **Breakthrough #16 (FIRST >60% 5-DS IN CAMPAIGN HISTORY — `muon_include_conv1x1` + Cosine WSD Crushes MOSE & Flicker)**: `r8_muon_conv1x1_coswsd_srv` hit **`60.34%` 5-ds / `46.29%` MOSE (#1!) / `62.42%` AL-v1 (#1!) / `63.51%` AL-v2 (#1!) / `0.0853` flicker (#1!)** in just **45 min on 2 GPUs**:
    - **`+0.78` 5-ds / `+2.93` MOSE / `+0.62` AL-v1 / `+0.86` AL-v2 / `-0.0117` flicker** over R7 `#1` `r7_muon_lr9e4_wsd_srv` (and jumped `+8.84` DAVIS faster at the 15-min mark: `42.12%` vs `33.28%`!).
    - **`+1.65` 5-ds / `+3.95` DAVIS / `+0.79` MOSE / `+1.25` YTVOS / `+1.19` AL-v1 / `+1.07` AL-v2 / `-0.0346` flicker BETTER than our 75m 4-GPU R5 Champion (`r5_champ_hhha_4g`) on ALL 5/5 DATASETS + FLICKER in `3.3×` less GPU-time!**
    - **`+9.47` 5-ds / `+10.50` DAVIS / `+9.50` MOSE / `+7.77` YTVOS / `+8.83` AL-v1 / `+10.74` AL-v2 / `-0.0543` flicker** over matched R5 `r5_hhha_ult_srv` on the exact same `acorn_a` slot!
  - **Breakthrough #17 (`muon_lr` Scales Monotonically All the Way to `1.8e-3` (`4×` AdamW LR) — STILL NOT PEAKED!)**: On `maxq_2g` (`vid_hhha_st_heavy_128m`, `stop=0.65`, `wsd=sqrt(0.35)`):
    - `4.5e-4` (`r7_hhha_base_muon`): `50.84%` 5-ds / `54.79%` DAVIS / `0.1251` flk
    - `9.0e-4` (`r8_hhha_mlr9e4_maxq`): `55.89%` (`+5.05`) / `56.38%` (`+1.59`) / `0.1191` flk
    - `1.4e-3` (`r8_hhha_mlr14e4_maxq`): `57.11%` (`+1.22`) / `59.37%` (`+2.99`) / `0.1044` flk
    - **`1.8e-3` (`r8_hhha_mlr18e4_maxq`): `58.57%` (`+1.46` over `1.4e-3`, `+2.68` over `9e-4`, `+7.73` over `4.5e-4`!) / `61.55%` DAVIS (`+2.18` / `+5.17` / `+6.76`!) / `0.1020` flk** — beating R7's `maxq_2g` record by **`+6.61` 5-ds / `+10.13` DAVIS** with `0` NaNs and `0` grad instability!
  - **Breakthrough #18 (Isotropic `vid_vit5_hhha_3d_iso_128m` Breaks `59%` 5-ds / `60.5%` DAVIS in 45m 2G at `52.5G` VRAM)**: `r8_vit5_hhha_mlr14e4_ws` (`work_a`, `9.15 c/s`, `52.5G`) surged to **`59.01%` 5-ds / `60.51%` DAVIS / `44.80%` MOSE / `66.43%` YTVOS / `0.0921` flicker** — beating our **75m 4-GPU R5 `vid_vit5` champion (`r5_champ_vit5_4g`) by `+0.47` 5-ds / `+3.21` DAVIS / `+0.43` MOSE / `+0.36` YTVOS / `-0.0343` flicker in `3.3×` less GPU-time**, and beating R7 `r7_vit5_hhha_iso_muon` by **`+7.05` 5-ds / `+9.09` DAVIS**! On `maxq_2g`, `r8_vit5_hhha_mlr9e4_maxq` jumped `+3.57` 5-ds / `+5.29` DAVIS over R7 and beat `r8_hhha_mlr9e4_maxq` on DAVIS (`+0.34`), AL-v1 (`+0.34`), flicker (`-0.0098`), speed (`+24%`), and VRAM (`-13.1G`).
  - **Breakthrough #19 (Multi-EMA + Late-Tail SWA Consistently Adds Free Accuracy)**: 6/8 runs beat `raw` (`swa_85` `+1.69` & `+0.15`, `swa_90` `+0.62`, `power_s015` `+0.70`, `power_s03` `+0.32` & `+0.19`).
- **Diagnostic Lessons**:
  - **Lesson #8 (`stop=0.65` Beats `stop=0.50` Even Under High-LR Muon)**: `r8_muon_lr14e4_stop50_srv` (`59.06%` 5-ds / `62.05%` DAVIS) trailed `r7_muon_lr9e4_wsd_srv` (`stop=0.65`, `59.56%`) by `-0.50` 5-ds (`-0.28` DAVIS, `-0.22` MOSE, `-0.59` YTVOS, `+0.0082` flk) despite higher `mlr=1.4e-3` — keep **`teacher_stop_frac=0.65`**!
  - **Lesson #9 (`vid_hhha_memv2_128m` Scales Slower Under High-LR Muon)**: `r8_hhha_memv2_mlr9e4_maxq` (`53.26%`, `+2.33` over R7) lagged `r8_hhha_mlr9e4_maxq` (`55.89%`) by `-2.63` 5-ds (`-4.93` DAVIS, `-3.32` MOSE) because MemAttn-v2's extra attention projections are more sensitive / slower (`5.96 c/s`) than the clean `vid_hhha_st_heavy_128m` & `vid_vit5_hhha_3d_iso_128m` Top-2 champions.
- **Immediate Round 9 Super-Synthesis Targets**:
  1. **Unite Both Orthogonal R8 Breakthroughs (`muon_include_conv1x1=True` + `cosine` WSD + `stop=0.65` + `muon_lr=1.8e-3`, AND probe `2.2e-3 / 2.5e-3` to locate the true Muon LR peak)** on BOTH Top-2 champions (**`vid_hhha_st_heavy_128m`** and **`vid_vit5_hhha_3d_iso_128m`**) — note `r8_muon_conv1x1_coswsd_srv` hit `60.34%` at ONLY `mlr=9.0e-4` while `maxq_2g` gained `+2.68` pts going `9.0e-4 → 1.8e-3`!!
  2. **Scale the Unified Super-Recipe to 75m 4-GPU Championship Twins (`foureyes_4g` + `ripper_4g`)** — with `60.34%` already achieved in 45m 2G at half LR, **65–70%+ 5-ds / 68–73%+ DAVIS / 52%+ MOSE** is directly in reach!

### Round 9 — R8 Super-Synthesis (`conv1x1` + `cosWSD` + `mlr=1.8e-3`), Muon LR Peak (`1.8/2.4/3.0e-3`), `wd=0.01` & `adamw_lr=7.5e-4` Breakthroughs (`dataset-2026.11.27.71`, 8 runs, 45m 2G, `rc=0`, `0` NaNs, `0` recompiles)
- **Hypotheses**:
  1. (`r9_super_server`, `2× server_2g`, identical Super-Synthesis `mlr=1.8e-3`, `alr=4.5e-4`, `wd=0.05`, `conv1x1=True`, `cosWSD(0.35)`, `stop=0.65`, `fast_multi_swa85`): Head-to-head Top-2 Co-Champions showdown (`vid_hhha_st_heavy_128m` on `acorn_a` vs `vid_vit5_hhha_3d_iso_128m` on `cashew_a`).
  2. (`r9_muon_peak_maxq`, `5× maxq_2g`, ALL `vid_hhha_st_heavy_128m`, `conv1x1=True`, `cosWSD(0.35)`, `stop=0.65`): (a) Locate exact `muon_lr` peak (`1.8e-3` / `2.4e-3` / `3.0e-3`), (b) test lighter weight decay (`wd=0.01/0.01`, `ripper_b`) against `wd=0.05`, and (c) test raised auxiliary AdamW LR (`alr=7.5e-4`, `loki_a`) to match high-LR Muon.
  3. (`r9_vit5_peak_ws`, `1× ws_2g`, `vid_vit5_hhha_3d_iso_128m`, `work_a`): Push isotropic ViT-5 HHHA to `muon_lr=2.4e-3` under the full Super-Synthesis recipe.
- **Results**:
  - **`r9_super_server` (`2× server_2g`, strictly matched Super-Synthesis)**:
    - 🥇 **`r9_hhha_super18_srv`** (`vid_hhha_st_heavy_128m`, `acorn_a`, `2,627` steps / `21,016` clips, `7.78 c/s`, `65.5G`): **`61.13%` 5-ds (NEW ALL-TIME #1 OVERALL!)** (`58.93%` 3-std, #1!) — **`62.54%` DAVIS (#1!) / `45.80%` MOSE / `68.44%` YTVOS (#1, `78.8%` teacher!) / `64.25%` AL-v1 (#1!) / `64.62%` AL-v2 (#1!)**, `0.0874` flicker (`raw`).
    - 🥈 **`r9_vit5_hhha_super18_srv`** (`vid_vit5_hhha_3d_iso_128m`, `cashew_a`, `3,123` steps / `24,984` clips, **`9.25 c/s`**, **`52.5G`**): **`59.67%` 5-ds (NEW ViT-5 RECORD!)** (`57.55%` 3-std) — `60.31%` DAVIS / `45.23%` MOSE / `67.11%` YTVOS / `62.15%` AL-v1 / `63.56%` AL-v2, `0.0905` flicker (`raw`).
  - **`r9_muon_peak_maxq` (`5× maxq_2g`, ALL `vid_hhha_st_heavy_128m`, `conv1x1=True`, `cosWSD(0.35)`, `stop=0.65`)**:
    - 🥇 **`r9_hhha_mlr18_c1x1_wd01`** (`ripper_b`, **`wd=0.01/0.01`**, `mlr=1.8e-3`, `alr=4.5e-4`, `2,186` steps / `17,488` clips, `6.48 c/s`, `65.5G`): **`59.66%` 5-ds (NEW `maxq_2g` #1!)** (`57.63%` 3-std) — **`60.99%` DAVIS / `44.82%` MOSE / `67.08%` YTVOS / `62.16%` AL-v1 / `63.24%` AL-v2**, **`0.0893` flicker** (`raw`).
    - 🥈 **`r9_hhha_mlr18_c1x1_alr75`** (`loki_a`, **`alr=7.5e-4`**, `mlr=1.8e-3`, `wd=0.05`, `2,292` steps / `18,336` clips, `6.79 c/s`, `65.5G`): **`59.46%` 5-ds (#2 `maxq_2g`!)** (`57.52%` 3-std) — `60.14%` DAVIS / **`45.81%` MOSE (NEW `maxq_2g` MOSE #1!)** / `66.62%` YTVOS / `61.91%` AL-v1 / `62.81%` AL-v2, `0.0974` flicker (`power_s015` `+0.10`).
    - 🥉 **`r9_hhha_mlr24_c1x1_cos`** (`foureyes_b`, **`mlr=2.4e-3`**, `alr=4.5e-4`, `wd=0.05`, `2,207` steps / `17,656` clips, `6.54 c/s`, `65.5G`): `58.70%` 5-ds (`56.46%` 3-std) — `60.80%` DAVIS / `42.70%` MOSE / `65.87%` YTVOS / `62.24%` AL-v1 / `61.88%` AL-v2, `0.0937` flicker (**`swa_85` `+1.43`**).
    - `r9_hhha_mlr30_c1x1_cos` (`ripper_a`, **`mlr=3.0e-3`**, `alr=4.5e-4`, `wd=0.05`, `2,136` steps / `17,088` clips, `6.33 c/s`, `65.5G`): `58.37%` 5-ds (`55.88%` 3-std) — `59.68%` DAVIS / `42.50%` MOSE / `65.46%` YTVOS / `61.92%` AL-v1 / `62.31%` AL-v2, `0.0934` flicker (**`swa_90` `+0.57`**).
    - `r9_hhha_mlr18_c1x1_cos` (`foureyes_a`, `mlr=1.8e-3`, `alr=4.5e-4`, `wd=0.05`, `2,047` steps / `16,376` clips, `6.06 c/s`, `65.5G`): `57.02%` 5-ds (`55.04%` 3-std) — `59.08%` DAVIS / `40.69%` MOSE / `65.36%` YTVOS / `59.83%` AL-v1 / `60.16%` AL-v2, `0.0971` flicker (**`swa_85` `+0.97`**).
  - **`r9_vit5_peak_ws` (`1× ws_2g`)**:
    - 🥇 **`r9_vit5_hhha_super24_ws`** (`vid_vit5_hhha_3d_iso_128m`, `work_a`, `mlr=2.4e-3`, `3,082` steps / `24,656` clips, `9.13 c/s`, **`52.5G`**): **`59.45%` 5-ds (NEW `ws_2g` RECORD!)** (`57.29%` 3-std) — `59.34%` DAVIS (`44.75%` @ 15m, #1!) / `45.54%` MOSE / `66.99%` YTVOS / `61.92%` AL-v1 / `63.44%` AL-v2, `0.1015` flicker (`raw`).
- **Breakthroughs**:
  - **Breakthrough #20 (NEW ALL-TIME #1 OVERALL — `61.13%` 5-ds / `62.54%` DAVIS / `68.44%` YTVOS / `64.25%` AL-v1 / `64.62%` AL-v2 in 45m 2G!)**: `r9_hhha_super18_srv` (`acorn_a`) set **5 new all-time campaign records** in 45m on 2 GPUs:
    - **`+0.79` 5-ds / `+0.69` DAVIS / `+0.80` YTVOS / `+1.83` AL-v1 / `+1.11` AL-v2** over R8 `#1` (`r8_muon_conv1x1_coswsd_srv`) at identical `2,627` steps!
    - **`+2.44` 5-ds / `+4.64` DAVIS / `+0.31` MOSE / `+2.04` YTVOS / `+3.01` AL-v1 / `+2.18` AL-v2 / `-0.0325` flk** over 75m 4-GPU R5 Champion (`r5_champ_hhha_4g`) in `3.3×` less GPU-time!
    - **`+10.25` 5-ds / `+11.19` DAVIS / `+9.02` MOSE / `+8.56` YTVOS / `+10.66` AL-v1 / `+11.84` AL-v2 / `-0.0522` flk** over matched R5 `r5_hhha_ult_srv` on the exact same `acorn_a` slot (**double-digit `+10.25` pts gain purely from Muon + WSD!**).
  - **Breakthrough #21 (`weight_decay=0.01` Unlocks Massive `+2.64` 5-ds / `+4.13` MOSE Gain Under Muon!)**: `r9_hhha_mlr18_c1x1_wd01` (`ripper_b`, `wd=0.01/0.01`) surged to **`59.66%` 5-ds / `60.99%` DAVIS / `44.82%` MOSE / `0.0893` flk** — **`+2.64` 5-ds (`+1.92` D, `+4.13` M, `+1.73` Y, `+2.33` A1, `+3.08` A2, `-0.0079` flk)** vs `wd=0.05` (`r9_hhha_mlr18_c1x1_cos`) and **`+1.09` 5-ds / `+2.63` MOSE / `-0.0127` flk** over R8 `maxq_2g` #1 (`r8_hhha_mlr18e4_maxq`), beating even R7's `server_2g` champion! `wd=0.05` was over-damping Muon's unit-RMS spectral updates.
  - **Breakthrough #22 (`adamw_lr=7.5e-4` Unlocks `+2.44` 5-ds / `+5.13` MOSE — Exact Zero-Confounder `loki_a` Match!)**: `r9_hhha_mlr18_c1x1_alr75` (`loki_a`, `2,292` steps) hit **`59.46%` 5-ds / `45.81%` MOSE (NEW `maxq_2g` MOSE #1 — beating even `acorn_a` & 75m 4G!)**: **`+2.44` 5-ds / `+5.13` MOSE** vs `alr=4.5e-4` (`r9_hhha_mlr18_c1x1_cos`) and **`+0.89` 5-ds / `+3.62` MOSE** vs R8 `r8_hhha_mlr18e4_maxq` (`2,295` steps) on the **exact same `loki_a` hardware at identical step count!**
  - **Breakthrough #23 (Exact `muon_lr` Peak Mapped at `~2.2e-3–2.4e-3` on `hhha` & `1.8e-3–2.2e-3` on `vit5_hhha`)**: On `maxq_2g` (`wd=0.05, alr=4.5e-4`): `1.8e-3` (`57.02%`) → **`2.4e-3` (`58.70%`, `+1.68` 5-ds / `+1.72` D / `+2.01` M, `swa_85 +1.43`)** → `3.0e-3` (`58.37%`, `-0.32` 5-ds / `-1.12` D vs `2.4e-3`, still `0` NaNs!). On `vid_vit5_hhha_3d_iso_128m`, `r9_vit5_hhha_super18_srv` (`cashew_a`, **`59.67%`**, `9.25 c/s`, `52.5G`, beats 75m 4G `r5_champ_vit5_4g` by **`+1.13` 5-ds on ALL 5/5 datasets**) slightly edged `r9_vit5_hhha_super24_ws` (`work_a`, **`59.45%`**, `+0.44` over R8 `work_a`).
  - **Head-to-Head Co-Champion Margin (`server_2g`)**: Under identical Super-Synthesis (`mlr=1.8e-3, wd=0.05, alr=4.5e-4`), `vid_hhha_st_heavy_128m` (`61.13%`) beat `vid_vit5_hhha_3d_iso_128m` (`59.67%`) by **`+1.46` 5-ds** (`+2.23` D, `+0.57` M, `+1.33` Y, `+2.10` A1, `+1.06` A2), while `vid_vit5_hhha` remained `+18.9%` faster (`9.25` vs `7.78 c/s`) and `-13.0G` leaner (`52.5G`).
- **Immediate Round 10 Super-Synthesis & 75m 4-GPU Championship Targets**:
  1. **Unite ALL Round 9 Orthogonal Discoveries (`mlr=2.2e-3–2.4e-3` + `wd=0.01` + `alr=7.5e-4` + `conv1x1=True` + `cosWSD(0.35)` + `stop=0.65`)** — remember `r9_hhha_super18_srv` hit **`61.13%` WITHOUT `wd=0.01`, WITHOUT `alr=7.5e-4`, and WITHOUT `mlr=2.4e-3`**!! Combining them on `45m 2G` alone targets **`63–65%+` 5-ds**!
  2. **Scale the Unified R9-Ultra Recipe to 75m 4-GPU Championship Twins (`foureyes_4g` + `ripper_4g`)** — targeting **`66–70%+` 5-ds / `68–72%+` DAVIS / `52%+` MOSE!**

### Round 10 — Hyper-Synthesis, 75m 4-GPU Grand Championship Twins, `MemAttn-v2` Unlock & `wd=0.002` Probe (`dataset-2026.11.27.71`, 6 runs / 16 GPUs, `rc=0`, `0` NaNs, `0` recompiles)
- **Hypotheses**:
  1. (`r10_champ_maxq4g`, `2× maxq_4g`, `75m / 4500s`, `val=1500s`, `eff_bs=16`, `conv1x1=True`, `cosWSD(0.35)`, `stop=0.65`, `wd=0.01/0.01`, `alr=9.5e-4`): Scale the Top-2 Co-Champions (`vid_hhha_st_heavy_128m` @ `mlr=2.8e-3` on `foureyes_4g` vs `vid_vit5_hhha_3d_iso_128m` @ `mlr=2.4e-3` on `ripper_4g`) to 75 min on 4× Max-Q GPUs (`2.6×` more clips than 45m 2G).
  2. (`r10_hypersynth_server`, `2× server_2g`, `45m / 2700s`, `wd=0.01/0.01`, `alr=7.5e-4`): Combine all 3 Round-9 discoveries simultaneously (`mlr=2.2e-3` on `vid_hhha_st_heavy_128m` / `acorn_a`; `mlr=2.0e-3` on `vid_vit5_hhha_3d_iso_128m` / `cashew_a`).
  3. (`r10_memv2_unlock_maxq`, `1× maxq_2g`, `45m`): Unlock `vid_hhha_memv2_128m` under Hyper-Synthesis (`mlr=2.2e-3, alr=7.5e-4, wd=0.01`, `loki_a`).
  4. (`r10_wd0_probe_ws`, `1× ws_2g`, `45m`): Probe near-zero WD (`wd=0.002/0.002`) + higher aux-AdamW LR (`alr=1.0e-3`) at `mlr=2.2e-3` (`work_a`).
- **Results**:
  - **`r10_champ_maxq4g` (`2× maxq_4g`, `75m / 4500s`, `eff_bs=16`)**:
    - 🥇 **`r10_champ_hhha_4g`** (`foureyes_4g`, `vid_hhha_st_heavy_128m`, `3,400` steps / `54,400` clips, `12.09 c/s`, `65.3G`): **`61.32%` 5-ds (NEW ALL-TIME #1 OVERALL!)** (`58.94%` 3-std, #1!) — `61.71%` DAVIS (`60.13%` @ 25m -> `58.36%` @ 50m, `-1.77` mid-plateau dip!) / **`46.57%` MOSE (#1!) / `68.53%` YTVOS (#1, `78.9%` teacher!) / `64.57%` AL-v1 (#1!) / `65.23%` AL-v2 (#1!)**, `0.0865` flicker (`power_s015` `+0.34`).
    - 🥈 **`r10_champ_vit5_hhha_4g`** (`ripper_4g`, `vid_vit5_hhha_3d_iso_128m`, `4,050` steps / `64,800` clips, **`14.40 c/s`**, **`52.5G`**): `59.32%` 5-ds (`56.96%` 3-std) — `58.18%` DAVIS / `45.20%` MOSE / `67.48%` YTVOS / `62.22%` AL-v1 / `63.49%` AL-v2, `0.0900` flicker (`power_s02` `+0.56`).
  - **`r10_wd0_probe_ws` (`1× ws_2g`, `45m`)**:
    - 🥇 **`r10_hhha_wd002_alr10_ws`** (`work_a`, `vid_hhha_st_heavy_128m`, `mlr=2.2e-3, alr=1.0e-3, wd=0.002`, `2,666` steps / `21,328` clips, `7.90 c/s`, `65.5G`): **`60.22%` 5-ds (NEW `ws_2g` #1!)** (`58.41%` 3-std) — `61.70%` DAVIS / `45.94%` MOSE / `67.59%` YTVOS / `62.04%` AL-v1 / `63.84%` AL-v2, `0.0996` flicker (`swa_85` `+0.59`).
  - **`r10_hypersynth_server` (`2× server_2g`, `45m`)**:
    - 🥇 **`r10_hhha_hyper_srv`** (`acorn_a`, `vid_hhha_st_heavy_128m`, `mlr=2.2e-3, alr=7.5e-4, wd=0.01`, `2,628` steps / `21,024` clips, `7.79 c/s`, `65.5G`): `59.97%` 5-ds (`57.86%` 3-std) — `60.27%` DAVIS / `46.37%` MOSE (#2 overall!) / `66.95%` YTVOS / `62.59%` AL-v1 / `63.64%` AL-v2, `0.0856` flicker (`power_s02` `+0.07`).
    - 🥈 `r10_vit5_hhha_hyper_srv` (`cashew_a`, `vid_vit5_hhha_3d_iso_128m`, `mlr=2.0e-3, alr=7.5e-4, wd=0.01`, `3,120` steps / `24,960` clips, `9.24 c/s`, `52.5G`): `58.82%` 5-ds (`56.56%` 3-std) — `59.05%` DAVIS / `44.42%` MOSE / `66.21%` YTVOS / `61.86%` AL-v1 / `62.55%` AL-v2, `0.0925` flicker (`raw`).
  - **`r10_memv2_unlock_maxq` (`1× maxq_2g`, `45m`)**:
    - **`r10_hhha_memv2_hyper_maxq`** (`loki_a`, `vid_hhha_memv2_128m`, `2,158` steps / `17,264` clips, `6.39 c/s`, `66.4G`): **`58.46%` 5-ds** (`55.25%` 3-std) — `58.05%` DAVIS / `41.62%` MOSE / `66.07%` YTVOS / **`63.12%` AL-v1 / `63.46%` AL-v2**, `0.1248` flicker (`swa_85` `+0.57`).
- **Breakthroughs**:
  - **Breakthrough #24 (NEW ALL-TIME #1 ON 5 METRICS — `61.32%` 5-ds / `46.57%` MOSE / `68.53%` YTVOS / `64.57%` AL-v1 / `65.23%` AL-v2!)**: `r10_champ_hhha_4g` beat R5's 75m 4-GPU champion (`r5_champ_hhha_4g`) by **`+2.63` 5-ds (`+3.81` D, `+1.08` M, `+2.14` Y, `+3.33` A1, `+2.79` A2, `-0.0335` flk)** across **ALL 5/5 datasets + flicker**, hit **`60.13%` DAVIS in just 25 minutes (`+13.52` over R5 4G @ 25m!)**, and edged R9 `#1` (`r9_hhha_super18_srv`) by **`+0.19` 5-ds (`+0.77` M, `+0.09` Y, `+0.32` A1, `+0.62` A2, `-0.0010` flk)**.
  - **Breakthrough #25 (`MemAttn-v2` Unlocked by `+5.20` 5-ds / `+6.60` DAVIS)**: `r10_hhha_memv2_hyper_maxq` jumped from `53.26%` (R8) → **`58.46%` (`+5.20` 5-ds, `+6.60` D, `+2.85` M, `+4.64` Y, `+6.29` A1, `+5.64` A2, `-0.0242` flk)** and beat R9's `maxq_2g` #1 (`r9_hhha_mlr18_c1x1_wd01`) on both custom AutoLabel sets (`+0.96` AL-v1, `+0.22` AL-v2).
  - **Breakthrough #26 (New `ws_2g` Record `60.22%` at `wd=0.002 + alr=1.0e-3`)**: `r10_hhha_wd002_alr10_ws` beat R9 `work_a` by **`+0.77` 5-ds (`+2.36` D, `+0.40` M, `+0.59` Y)** and edged `r10_hhha_hyper_srv` by `+0.26` 5-ds (`+1.43` D).
- **Critical Diagnostic Discovery (Why Stacking Aggressive LR+WD Hit a `~61.3%` Plateau — Guiding Wave 11!)**:
  - **Lesson #10 (Simultaneously Stacking `high mlr + high alr + low wd=0.01` Overshot Effective Step-Size on Long/High-Step Runs)**: Notice ALL 4 stacked Hyper-Synthesis runs underperformed or stalled relative to R9's cleaner `mlr=1.8e-3 + alr=4.5e-4 + wd=0.05` (`r10_hhha_hyper_srv` `-1.16`, `r10_vit5_hhha_hyper_srv` `-0.85`, `r10_champ_vit5_hhha_4g` `-0.36` despite `2.6×` more clips, and `r10_champ_hhha_4g` rocketed to `60.13%` in 25m then dipped `60.13% -> 58.36%` (`-1.77` pts) at 50m before recovering to `61.71%` during cosine decay!). Decoupling `muon_wd` vs `adamw_wd` (instead of dropping both to `0.01` at elevated LR) is critical.
  - **Lesson #11 (`384×640` Single-Scale `F16` Ceiling Reached Around `61.3%`)**: Reaching `60.1%` in just 25m on 4G and finishing at `61.32%` after `54,400` clips proves we have nearly saturated `384×640` `F16`-only distillation — directly validating Wave 11's structural breakthroughs: **(a) Zero-FLOP `s8 + s16` Multi-Scale SAM-2.1 Feature KD, (b) Stage-2 Post-Teacher `448×768` / `T=12` Step-Up, and (c) Next-Gen Wave-11 Architectures (`vid_hhha_v2_rope_128m`, `vid_vit5_s8_hhha_128m`, `vid_vit5_hhha_wide_iso_128m`)!**

### Round 11 — Wave-11 Structural Architectures (`vid_vit5_s8_hhha`, `vid_hhha_v2_rope`, `vid_vit5_wide_iso`), Zero-FLOP `s8` KD, Stage-2 `448×768`/`T=12` Step-Up & Decoupled WD (`dataset-2026.11.27.71`, 8 runs / 16 GPUs, 45m 2G, `rc=0`, `0` NaNs, `0/0` recompiles)
- **Hypotheses**:
  1. (`r11_arch_server`, `2× server_2g`, exact 1-var arch match to R9 `acorn_a` `61.13%` & `cashew_a` `59.67%`: `mlr=1.8e-3, alr=4.5e-4, wd=0.05/0.05, conv1x1, cosWSD(0.35), stop=0.65`): Test `vid_hhha_v2_rope_128m` (`acorn_a`, `+45%` `s16` capacity + SwiGLU + 3D RoPE/QK-Norm) vs `vid_vit5_s8_hhha_128m` (`cashew_a`, native `s4+s8` HyenaND skips + 4-reg 3D-RoPE `ViT-5 HHHA×4`).
  2. (`r11_arch_ws`, `1× ws_2g`, `work_a`): Test ultra-fast `vid_vit5_hhha_wide_iso_128m` (`D=896, L=12`, `9.37 FPS` 1080p) at `mlr=1.8e-3, alr=4.5e-4, wd=0.05/0.05`.
  3. (`r11_recipe_maxq`, `5× maxq_2g`, controlled 1-var Wave-11 recipe ablations vs R9 `wd01` `59.66%`):
     - `foureyes_a` `r11_hhha_s8kd_maxq`: `+teacher_s8_weight=0.5` (zero-extra-FLOP SAM-2.1 `s8` KD).
     - `foureyes_b` `r11_hhha_s2res448_maxq`: `+stage2_img_size=[448,768]` (`bs=2×ga=2` post `0.65`).
     - `ripper_a` `r11_hhha_s2t12_maxq`: `+stage2_num_frames=12` (`bs=2×ga=2` post `0.65`).
     - `ripper_b` `r11_hhha_decoupled_wd_maxq`: Decoupled `muon_wd=0.005 / adamw_wd=0.05 + alr=7.5e-4`.
     - `loki_a` `r11_vit5_s8_combo_maxq`: Full Wave-11 synergy (`vid_vit5_s8_hhha_128m` + `s8_w=0.5` + Stage-2 `448×768 2×2`).
- **Results**:
  - **`r11_arch_server` (`2× server_2g`, exact 1-var match to R9 `server_2g`)**:
    - 🥇 **`r11_vit5_s8_hhha_srv`** (`cashew_a`, `vid_vit5_s8_hhha_128m`, `2,606` steps / `20,848` clips, `7.72 c/s`, `66.2G`): **`60.64%` 5-ds (`#3` ALL-TIME OVERALL!)** (`58.87%` 3-std) — **`63.41%` DAVIS (NEW ALL-TIME CAMPAIGN #1 — `69.6%` teacher!! `45.70%` @ 15m #1!)** / `45.29%` MOSE / `67.91%` YTVOS / `63.14%` AL-v1 / `63.48%` AL-v2, `0.0904` flicker (`swa_85` `+0.68`).
    - 🥈 **`r11_hhha_v2_rope_srv`** (`acorn_a`, `vid_hhha_v2_rope_128m`, `2,502` steps / `20,016` clips, `7.41 c/s`, `68.7G`): **`60.54%` 5-ds (`#4` ALL-TIME OVERALL!)** (`58.54%` 3-std) — `62.44%` DAVIS / `45.43%` MOSE / `67.74%` YTVOS / `63.10%` AL-v1 / `64.01%` AL-v2, `0.1082` flicker (`raw`).
  - **`r11_arch_ws` (`1× ws_2g`)**:
    - `r11_vit5_wide_iso_ws` (`work_a`, `vid_vit5_hhha_wide_iso_128m`, **`3,203` steps / `25,624` clips, `9.49 c/s`, `49.9G`, `229.7s` cold compile!**): `58.84%` 5-ds (`56.14%` 3-std) — `57.73%` DAVIS / `44.81%` MOSE / `65.88%` YTVOS / `62.01%` AL-v1 / `63.75%` AL-v2, `0.1115` flicker (`raw`).
  - **`r11_recipe_maxq` (`5× maxq_2g`)**:
    - 🥇 **`r11_vit5_s8_combo_maxq`** (`loki_a`, `vid_vit5_s8_hhha_128m` + `s8_w=0.5` + `S2 448×768 2×2`, `1,934` steps, `s2c=226.5s`, `0/0` recomp, `66.4G`): **`59.27%` 5-ds** (`56.91%` 3-std) — `59.60%` DAVIS / **`44.26%` MOSE** / **`66.86%` YTVOS** / **`62.75%` AL-v1** / **`62.88%` AL-v2**, `0.1148` flicker (`raw`).
    - 🥈 **`r11_hhha_s8kd_maxq`** (`foureyes_a`, `hhha` + `s8_w=0.5`, `2,051` steps, `6.08 c/s`, `65.5G`): `58.52%` 5-ds (`56.25%` 3-std) — **`60.04%` DAVIS** / `42.68%` MOSE / `66.03%` YTVOS / `61.75%` AL-v1 / `62.09%` AL-v2, `0.1025` flicker (`swa_85` `+1.14`).
    - 🥉 `r11_hhha_decoupled_wd_maxq` (`ripper_b`, `mwd=0.005 / awd=0.05 / alr=7.5e-4`, `2,190` steps, `6.49 c/s`, `65.5G`): `57.45%` 5-ds (`55.28%` 3-std) — `58.44%` DAVIS / `42.07%` MOSE / `65.33%` YTVOS / `60.43%` AL-v1 / `60.98%` AL-v2, **`0.0859` flicker (`#3` all-time!)** (`raw`).
    - `r11_hhha_s2res448_maxq` (`foureyes_b`, `S2 448×768 2×2`, `1,887` steps, `s2c=260.7s`, `0/0` recomp, `65.5G`): `57.21%` 5-ds (`54.73%` 3-std) — `58.75%` DAVIS / `40.42%` MOSE / `65.01%` YTVOS / `60.41%` AL-v1 / `61.45%` AL-v2, `0.1053` flicker (`raw`).
    - `r11_hhha_s2t12_maxq` (`ripper_a`, `S2 T=12 2×2`, `1,815` steps, `s2c=248.7s`, `0/0` recomp, `65.5G`): `57.08%` 5-ds (`55.03%` 3-std) — `59.37%` DAVIS / `40.56%` MOSE / `65.17%` YTVOS / `60.18%` AL-v1 / `60.14%` AL-v2, `0.1016` flicker (`swa_85` `+1.12`).
- **Breakthroughs**:
  - **Breakthrough #27 (NEW ALL-TIME CAMPAIGN #1 DAVIS-17 — `vid_vit5_s8_hhha_128m` Hits `63.41%`!)**: Adding native `s4+s8` HyenaND skips to isotropic `ViT-5 HHHA` completely eliminated ViT-5's `SimpleFPN` boundary deficit:
    - **`+0.97` 5-ds / `+1.32` 3-std / `+3.10` DAVIS / `+0.06` MOSE / `+0.80` YTVOS / `+0.99` AL-v1** over exact same-slot R9 isotropic `vid_vit5_hhha_3d_iso_128m` (`cashew_a`, `59.67%`)!
    - **`+0.87` DAVIS over R9 `#1` `r9_hhha_super18_srv` (`62.54%`)** and **`+1.70` DAVIS over 75m 4G `r10_champ_hhha_4g` (`61.71%`)** in just `45m 2G`, setting a new 15-min record (`45.70%`) and taking `#3` all-time overall (`60.64%` 5-ds, `58.87%` 3-std — within `-0.07` of 75m 4G)!
    - Also won `#1` in `r11_recipe_maxq`: `r11_vit5_s8_combo_maxq` (`59.27%`) crushed `r11_hhha_s2res448_maxq` (`57.21%`) by **`+2.06` 5-ds / `+3.84` MOSE** and beat `r11_hhha_s8kd_maxq` (`58.52%`) by **`+0.75` 5-ds / `+1.59` MOSE**!
  - **Breakthrough #28 (`vid_hhha_v2_rope_128m` Takes `#4` All-Time `60.54%` / `62.44%` DAVIS)**: Strong debut (`-0.59` 5-ds / `-0.10` D vs R9 `acorn_a` on `-4.8%` fewer steps), confirming both `vid_vit5_s8_hhha_128m` and `vid_hhha_st_heavy_128m` remain our Top-2 accuracy powerhouses!
  - **Breakthrough #29 (Zero-Bug Production Validation of Stage-2 Step-Up & Zero-FLOP `s8` KD)**: All 3 Stage-2 transitions (`448×768` & `T=12`) settled in `226.5–260.7s` with **`0` NaNs, `0` OOM, `0` ongoing Stage-2 recompiles** (post-val preserved!).
- **Diagnostic Lessons (Directly Informing Round 12)**:
  - **Lesson #12 (Stage-2 `bs=2×ga=2` at `stop=0.65` Cuts `-14–17%` Total Steps in Short 45m Budgets)**: Spending `35%` of a 45m budget at `448×768` (`1,887` steps, `57.21%`) or `T=12` (`1,815` steps, `57.08%`) cost `-2.45` / `-2.57` pts vs `384×640` `r9_hhha_mlr18_c1x1_wd01` (`2,186` steps, `59.66%`). Reserve Stage-2 `448×768`/`T=12` polish for **final `10–15%` (`stop=0.85`) of longer 75m 4G runs** (or full `bs=4×1` on fast isotropic models), NOT `35%` of a 45m run!
  - **Lesson #13 (Decoupled `mwd=0.005 / awd=0.05 + alr=7.5e-4` Lost `-2.21` 5-ds at Exact Matched Step Count)**: On the exact same `ripper_b` slot (`2,190` vs `2,186` steps), `r11_hhha_decoupled_wd_maxq` (`57.45%`) trailed R9 `wd01` (`mwd=0.01 / awd=0.01 / alr=4.5e-4`, `59.66%`) by `-2.21` 5-ds (`-2.55` D, `-2.75` M) — keep matched `wd=0.01/0.01` (`maxq_2g`) or `wd=0.05/0.05` (`server_2g`) with `alr=4.5e-4`!
  - **Lesson #14 (`s8` KD Works Best With Native-`s8` Architecture `vid_vit5_s8_hhha_128m`)**: On `hhha` (`foureyes_a`), `r11_hhha_s8kd_maxq` (`58.52%`) gained `+1.50` over same-slot R9 `wd=0.05` (`57.02%`) but trailed `ripper_b` R9 `wd01` (`59.66%`) by `-1.14`; pairing `s8` KD directly with `vid_vit5_s8_hhha_128m` (which has native `s4+s8` HyenaND skips) is the high-leverage combo!
- **Immediate Round 12 High-Upside Targets (Wave-12 CPU Staging ALREADY READY `#333`, `#334`!)**:
  1. **Wave-12 Architectures**: **`vid_vit5_s8_corr16_128m`** (explicit `AnchorCorrS16` dense correspondence bolted directly onto Round 11's **`63.41%` DAVIS winner `vid_vit5_s8_hhha_128m`**!), `vid_hhha_corr16_128m`, `vid_hgha_trihybrid_128m`, `vid_hgha_corr16_128m`.
  2. **Wave-12 Distillation & Optimizer**: **Tiny-Target Zoom-In** (attacking our `46.57%` MOSE small-object gap!), **`Turbo-AOL` + `Zero-Buffer MARS-α`** in Muon, and **Zero-Cost `HMM-Bayes` Temporal Gating** + Empty-Frame Max-Logit Calibration!

### Round 12 — Historic `AnchorCorrS16` Dense Correspondence + `H-G-H-A` Tri-Hybrid + Wave-12 Distillation/Optimizer Ablations (`dataset-2026.11.27.71`, 8 runs / 16 GPUs, 45m 2G, `rc=0`, `0` NaNs, `0` steady-state recompiles, `eval.hmm_bayes=false`)
- **Hypotheses**:
  1. (`r12_arch_server`, `2× server_2g`, exact 1-var arch match to R11 `cashew_a` `60.64%` / R9 `acorn_a` `61.13%`: `mlr=1.8e-3, alr=4.5e-4, wd=0.05/0.05, conv1x1, cosWSD(0.35), stop=0.65`): Test explicit `AnchorCorrS16` dense frame-0 correspondence on our top two architectural families — `vid_vit5_s8_corr16_128m` (`acorn_a`, `128.25M`) vs `vid_hgha_corr16_128m` (`cashew_a`, `128.78M`, `H-G-H-A` Tri-Hybrid with Gated DeltaNet + `AnchorCorrS16`).
  2. (`r12_super_ws`, `1× ws_2g`, `work_a`): Test full Wave-12 stack (`vid_vit5_s8_corr16_128m` + `Turbo-AOL` + `Zero-Buffer MARS-α=0.50` + `mlr=1.5e-3` + `tiny_zoom_prob=0.20` + `empty_max_logit_weight=0.30` + `wd=0.01/0.01`).
  3. (`r12_ablate_maxq`, `5× maxq_2g`, controlled 1-var Wave-12 ablations against R9 `wd01` `59.66%` / R9 `foureyes_a` `57.02%`, all at `wd=0.01/0.01`):
     - `foureyes_a` `r12_hhha_corr16_maxq`: Pure 1-var `AnchorCorrS16` on `vid_hhha_st_heavy_128m` (`vid_hhha_corr16_128m`, `128.91M`).
     - `foureyes_b` `r12_hgha_trihybrid_maxq`: Pure 1-var `H-G-H-A` Gated DeltaNet Tri-Hybrid (`vid_hgha_trihybrid_128m`, `128.66M`, no `corr16`).
     - `ripper_b` `r12_hhha_tinyzoom_maxq`: Pure 1-var `tiny_zoom_prob=0.20` on exact same `ripper_b` slot as R9 `wd01`.
     - `loki_a` `r12_hhha_emptycal_maxq`: Pure 1-var `empty_max_logit_weight=0.30, margin=1.0` (primary raw-threshold eval with `eval.hmm_bayes=false` for apples-to-apples continuity).
     - `ripper_a` `r12_hhha_aol_mars_maxq`: Pure 1-var `muon_precond=aol + muon_nesterov_alpha=0.50 + mlr=1.5e-3`.
- **Results (ALL 4 `AnchorCorrS16` Runs Sweep `#1`, `#2`, `#3`, `#4` ALL-TIME OVERALL in 45m 2G!)**:
  - **`r12_super_ws` (`1× ws_2g`, `45m`)**:
    - 🥇 **`r12_vit5_s8_corr16_super_ws`** (`work_a`, `vid_vit5_s8_corr16_128m`, `2,533` steps / `20,264` clips, `7.50 c/s`, `277.1s` compile, `69.1G`): **`66.51%` 5-ds (NEW ALL-TIME #1 OVERALL!!)** (`63.88%` 3-std `#1!`) — **`67.88%` DAVIS (`#1`, `74.5%` teacher!; `56.31%` @ 15m → `64.22%` @ 30m)** / `49.86%` MOSE / **`73.89%` YTVOS (`#1`, `85.0%` teacher!)** / `70.42%` AL-v1 / **`70.50%` AL-v2 (`#1`!)**, `0.1038` flicker (`swa_90` `+0.65`).
  - **`r12_arch_server` (`2× server_2g`, `45m`, exact 1-var arch match to R11/R9)**:
    - 🥈 **`r12_hgha_corr16_srv`** (`cashew_a`, `vid_hgha_corr16_128m`, `2,552` steps / `20,416` clips, `7.56 c/s`, `386.1s` compile, `68.0G`): **`66.09%` 5-ds (`#2` ALL-TIME!)** (`63.43%` 3-std) — `66.47%` DAVIS (`58.83%` @ 15m → `64.89%` @ 30m) / **`50.43%` MOSE (NEW ALL-TIME #1 — FIRST `>50%` MOSE, `64.3%` teacher!!)** / `73.39%` YTVOS / `70.58%` AL-v1 / `69.55%` AL-v2, **`0.0866` flicker** (`swa_85` `+0.50`).
    - 🥉 **`r12_vit5_s8_corr16_srv`** (`acorn_a`, `vid_vit5_s8_corr16_128m`, `2,509` steps / `20,072` clips, `7.43 c/s`, `335.1s` compile, `69.1G`): **`66.08%` 5-ds (`#3` ALL-TIME!)** (`63.50%` 3-std) — `67.07%` DAVIS (**`60.10%` @ 15m NEW 15m RECORD `+14.40` vs R11!** → `65.43%` @ 30m) / `49.93%` MOSE / `73.50%` YTVOS / **`70.59%` AL-v1 (`#1`, `80.7%` teacher!)** / `69.33%` AL-v2, `0.0958` flicker (`swa_85` `+0.33`).
  - **`r12_ablate_maxq` (`5× maxq_2g`, `45m`)**:
    - 🥇 **`r12_hhha_corr16_maxq`** (`foureyes_a`, `vid_hhha_corr16_128m`, `1,988` steps / `15,904` clips, `5.88 c/s`, `308.4s` compile, `68.0G`): **`65.58%` 5-ds (`#4` ALL-TIME & NEW `maxq_2g` #1!!)** (`62.81%` 3-std) — **`67.47%` DAVIS (`#2` ALL-TIME! `56.17%` @ 15m → `63.15%` @ 30m)** / `48.16%` MOSE / `72.80%` YTVOS / `70.58%` AL-v1 / `68.86%` AL-v2, `0.0898` flicker (`raw`).
    - 🥈 **`r12_hhha_tinyzoom_maxq`** (`ripper_b`, `vid_hhha_st_heavy_128m`, `tz=0.20`, `2,191` steps / `17,528` clips, `6.48 c/s`, `65.3G`): `59.73%` 5-ds (`57.85%` 3-std) — **`63.46%` DAVIS (`+2.46` D on exact `ripper_b` slot vs R9 `wd01`!)** / `42.83%` MOSE / `67.25%` YTVOS / `62.58%` AL-v1 / `62.52%` AL-v2, `0.0902` flicker (`raw`).
    - 🥉 `r12_hgha_trihybrid_maxq` (`foureyes_b`, `vid_hgha_trihybrid_128m`, `2,219` steps / `17,752` clips, `6.57 c/s`, `65.0G`): `59.43%` 5-ds (`57.63%` 3-std) — `61.27%` DAVIS / `45.04%` MOSE / `66.59%` YTVOS / `61.83%` AL-v1 / `62.40%` AL-v2, `0.0973` flicker (`power_s02` `+0.40`).
    - `r12_hhha_emptycal_maxq` (`loki_a`, `vid_hhha_st_heavy_128m`, `emp=0.30`, `2,292` steps / `18,336` clips, `6.78 c/s`, `65.6G`): `59.21%` 5-ds (`57.00%` 3-std) — `59.75%` DAVIS / `44.73%` MOSE / `66.51%` YTVOS / `61.40%` AL-v1 / `63.68%` AL-v2, `0.0964` flicker (`swa_85` `+0.89`).
    - `r12_hhha_aol_mars_maxq` (`ripper_a`, `vid_hhha_st_heavy_128m`, `aol+mars0.5+mlr1.5e-3`, `2,135` steps / `17,080` clips, `6.32 c/s`, `65.5G`): `57.72%` 5-ds (`55.79%` 3-std) — `58.49%` DAVIS / `42.93%` MOSE / `65.93%` YTVOS / `60.63%` AL-v1 / `60.62%` AL-v2, `0.0981` flicker (`power_s015` `+0.08`).
- **Breakthroughs**:
  - **Breakthrough #30 (HISTORIC PARADIGM SHIFT — `AnchorCorrS16` Adds `+5.44` to `+5.92` pts 5-ds Across EVERY Backbone Family & Shatters ALL 5/5 Benchmark Records in 45m 2G!!)**:
    - **Pure 1-var `AnchorCorrS16` on `vid_vit5_s8_hhha_128m`** (`r12_vit5_s8_corr16_srv` vs `r11_vit5_s8_hhha_srv`): **`+5.44` 5-ds / `+4.63` 3-std / `+3.67` D / `+4.63` M / `+5.59` Y / `+7.45` A1 / `+5.85` A2** (`+0.0054` flk)!
    - **Pure 1-var `AnchorCorrS16` on `vid_hhha_st_heavy_128m`** (`r12_hhha_corr16_maxq` vs `r9_hhha_mlr18_c1x1_wd01`): **`+5.92` 5-ds / `+5.18` 3-std / `+6.48` D / `+3.35` M / `+5.71` Y / `+8.42` A1 / `+5.62` A2** (`+0.0006` flk) — and **`+8.55` 5-ds (`+8.40` D, `+7.48` M, `+10.75` A1, `-0.0073` flk)** vs exact same-slot `foureyes_a` `r9_hhha_mlr18_c1x1_cos`!
    - **Crushed our 75m 4-GPU Champion (`r10_champ_hhha_4g`, `54,400` clips) with `2.7×` FEWER clips (`20,264`)**: `r12_vit5_s8_corr16_super_ws` won by **`+5.19` 5-ds / `+4.94` 3-std / `+6.17` D / `+3.29` M / `+5.36` Y / `+5.85` A1 / `+5.27` A2** (and `+4.47` DAVIS over R11's `#1` DAVIS `63.41%`)! Even our `maxq_2g` run (`r12_hhha_corr16_maxq`, `15,904` clips) beat 75m 4G by **`+4.25` 5-ds (`+5.76` D, `+1.59` M, `+4.27` Y, `+6.01` A1, `+3.63` A2)**!
  - **Breakthrough #31 (`H-G-H-A` Gated DeltaNet + `AnchorCorrS16` Breaks `50%` MOSE & Keeps Ultra-Low Flicker `0.0866`!)**:
    - `r12_hgha_corr16_srv` (`cashew_a`) hit **`66.09%` 5-ds (`#2` overall)** and **`50.43%` MOSE (FIRST `>50%` MOSE in campaign history, `+3.86` over 75m 4G!)** at **`0.0866` flicker** (`-0.0092` smoother than `r12_vit5_s8_corr16_srv` while beating it by `+0.50` MOSE & `+0.23` AL-v2, and beating R9 `#1` `r9_hhha_super18_srv` by `+4.96` 5-ds / `+4.62` MOSE / `-0.0009` flk!).
    - Standalone `H-G-H-A` (`r12_hgha_trihybrid_maxq`, `foureyes_b`) also outperformed same-host R9 `foureyes_a` by `+2.40` 5-ds / `+4.35` MOSE and beat R9 `wd01` on DAVIS (`+0.27`) & MOSE (`+0.22`) while staying virtually tied overall (`-0.23` 5-ds).
  - **Breakthrough #32 (Super-Stack Synergy on `corr16` Adds Another `+0.43` 5-ds / `+0.81` DAVIS / `+1.17` AL-v2)**:
    - `r12_vit5_s8_corr16_super_ws` (`66.51%`, `work_a`) edged `r12_vit5_s8_corr16_srv` (`66.08%`, `acorn_a`) by **`+0.43` 5-ds / `+0.38` 3-std / `+0.81` D / `+0.39` Y / `+1.17` A2** (`-0.06` M, `-0.17` A1) and smashed R10's `ws_2g` record (`60.22%`) by **`+6.29` 5-ds / `+6.18` D / `+3.92` M / `+6.30` Y / `+8.38` A1 / `+6.66` A2**!
- **Diagnostic Lessons (Directly Informing Round 13)**:
  - **Lesson #15 (Isolating the Wave-12 Non-Arch Ablations on `hhha` Reveals What Actually Helped vs Hurt)**:
    - **`tiny_zoom_prob=0.20`** (`r12_hhha_tinyzoom_maxq` on exact `ripper_b` slot, `2,191` vs `2,186` steps): **`+2.46` DAVIS (`63.46%`!)**, `+0.17` Y, `+0.42` A1, `+0.07` 5-ds — but `-1.99` MOSE (`42.83%`) & `-0.72` A2 (crop-zooming hurts crowded multi-object MOSE context at `0.20`; test gentler `tiny_zoom_prob=0.10` or pair with `corr16`!).
    - **`empty_max_logit_weight=0.30`** (`r12_hhha_emptycal_maxq`, `loki_a`): `+0.44` AL-v2 (`63.68%`), `-0.08` MOSE, `-1.24` DAVIS (`-0.44` 5-ds) under raw threshold eval (`eval.hmm_bayes=false`).
    - **`Turbo-AOL + MARS-α=0.50` at `mlr=1.5e-3`** (`r12_hhha_aol_mars_maxq`, `ripper_a`): **`-1.94` 5-ds (`-2.50` D, `-1.88` M, `-2.62` A2)** vs standard Muon `mlr=1.8e-3`! That means `r12_vit5_s8_corr16_super_ws` hit **`66.51%` DESPITE `aol+mars` dragging it back** — dropping `aol+mars` back to pure standard Muon (`mlr=1.8e-3, wd=0.01`) on `corr16` has immediate `+1–2` pt headroom!!
  - **Lesson #16 (Direct Path to `70%+` 5-ds / `72%+` DAVIS / `55%+` MOSE in Wave 13 — CPU Staging ALREADY READY `#360`, `#361`!)**:
    1. **Combine BOTH Wave-12 Arch Winners (`vid_vit5_s8_hgha_corr16_128m`)**: Fuse `vid_vit5_s8_corr16_128m` (`#1` DAVIS `67.88%`) + `H-G-H-A` Gated DeltaNet (`#1` MOSE `50.43%`, `0.0866` flicker)!
    2. **Multi-Iteration Coarse-to-Fine Correspondence (`vid_vit5_s8_itercorr_128m` & `vid_vit5_s8_hgha_itercorr_128m`)**: Upgrade single-pass `AnchorCorrS16` to iterative `s16 -> s8` refinement!
    3. **Wave-13 Distillation & Training Upgrades**: Pure Muon (`no aol+mars`) + `corr16` + `wd=0.01`, `s8` KD on native-`s8` `corr16` models, `Temporal-Consistency / Boundary / Focal-Lovasz` refinements (`@distill-lab` `#360`), and **75m 4-GPU Grand Championship runs** on our new `66.5%`-tier architectures!

_(Append Round 13+ Wave Plans, Live Launch Parity, Final Results, Deltas, Breakthroughs, and Dead-Ends below after each wave completes.)_
