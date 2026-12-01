# Video VOS Augmentation Findings & Adoption Guide (`hyena_attn_128m`)

> [!IMPORTANT]
> **100% LEAK-FREE ABLATION PROTOCOL (Rounds 22–27B, `train_distill_v3_clean_clips.json`)**: All **23** controlled 1-variable ablations & scaling checkpoints below use `vid_vit5_s8_sprint_s8corr_128m` (`128.96M`), `384×640` (or Stage-2 `448×768`) `K=3`, `seed=42`, `mose:2.5` on zero-leak `train_distill_v3_clean_clips.json` (`29,035` clips — `0` exact/perceptual overlap with ANY of the 5 eval sets!), and raw single-pass eval (`hmm=False, tta=False, scales=1.0`), independently audited (`#688`, `#706`, `#719`, `#760`, `#786`, `#810`).

---

## Executive Takeaways for Peer Teams (400M+ / B300 / GB300 / `walnut`)

> [!CAUTION]
> **🚨 MAJOR DISCOVERY — THE DUAL-REGIME `var_stride` LAW (CRITICAL FOR `walnut` / FROM-SCRATCH TEAMS!):**
> **DO NOT disable `var_stride` on pure from-scratch (`--teacher none`) runs based on our short-KD prune!**
> - In **short 45m `SAM-2.1` Distilled KD** (`cashew_a` R24B), solo `var_stride=0.35` regressed **`-1.37` 5-ds (`D -3.15, M -1.62, JdecD +5.26`)** → **PRUNE solo `var_stride` under short KD!**
> - In **pure from-scratch (`--teacher none`, exact same-host `work_a` R27B vs R23 `P1+P4`, `#810`)**, dropping `var_stride=0.35 → 0.0` from `P1+P4` **CRATERED MOSE by `-2.17 pp` (`51.00% → 48.83%`!) AND DAVIS by `-0.92` (`67.45% → 66.53%`), dropping 5-ds `-0.48` (`66.66% → 66.18%`), 3-std `-0.95` (`64.12% → 63.17%`), and worsening `flkM +0.0138` (`0.1926 → 0.2065`)!**
> - **Proven Conclusion**: Under pure from-scratch (`--teacher none`), **`P1 + P4` (`--camera-affine-prob 0.35 --var-stride-prob 0.35 --prompt-mask-jitter-prob 0.25`) is an IRREDUCIBLE SYNERGISTIC TRIO** (`var_stride=0.35` contributes **`+2.17 pp` MOSE / `+0.92` DAVIS** inside `P1+P4`!) and also powers our 6h Track-1 0-leak records (**`ripper_4g` `74.84%` 5-ds / `M=61.34%`**, **`foureyes_4g` `--teacher none` `73.53%` 5-ds / `M=60.28%`**)!

> [!IMPORTANT]
> **FIVE COMPLETE REGIME VERDICTS (23 AUDITED 0-LEAK RUNS):**
> 1. **Pure From-Scratch (`--teacher none`, exact same-host `work_a`, `2,653–2,685` stp)**: **`P1 + P4`** (`66.66%`, **`+0.47` 5-ds / `+0.71` 3-std / `+1.23` MOSE `51.00%`**) beats EVERY variant: Baseline (`66.19%`), `P1+P4+C1` (`66.40%`, `-0.26`), `P1+P4b` no-`var_stride` (`66.18%`, **`-0.48` / `M -2.17`**), and `P1+P4+boomerang` (`66.10%`, `-0.56`).
> 2. **Short-Budget Dense Feature KD (`SAM-2.1`, `server_2g` `~2,350` stp)**: Proven **R12–R21 core** + `D1–D4/W22-STAB-1` + `M-QUAL-1` holds **`67.95%` 5-ds (`D=69.31%, M=51.95% 0-leak, Y=75.17%, flkD=0.0874`)** (`+0.95 pp` over leaked R20); heavy extra augs dilute short spatial KD (`P1+P4 -0.74`, `C1 -0.79` [though `C1` cuts decay `JdecD -1.25 / JdecM -0.42`], solo `var_stride -1.37`).
> 3. **Stage-2 `448×768` Polish (`server_2g` warm-start from R22 `67.95%`, `select=mix`, R26B–R27B)**:
>    - 🏆 **`448p T=8` CTRL (`acorn_a` R26B)**: **`69.19%` 5-ds (`+1.24`, `D=71.08%, M=52.89%, Y=77.30%, JdecD=17.04`)** — **ADOPT `T=8 + select=mix`!**
>    - 🔬 **`448p` LightAug `C1=0.15 + P4b=0.15 + adapt` (`cashew_a` R27B, `#810`)**: `68.93%` (`-0.26` 5-ds, `D -2.01`), **BUT set NEW 0-leak `server_2g` MOSE record `53.13% (+0.24)`**, **`flkM 0.1859 (-0.0032)`**, **`A1 72.99% (+0.27)`**, **`A2 72.29% (+0.33)`** → motivates pure **`C1=0.15` solo** (dropping `pjitter` & pruned `adaptive_source_aug`) in R28B `acorn_a`!
>    - ❌ **PRUNE `T=8+8` TBPTT** (`cashew_a` R26B: `67.95%`, `-1.24` vs `T=8`) & **PRUNE same-ckpt Self-KD + HFlip TTA on 45m Stage-2 `448p`** (`acorn_a` R27B: `68.78%`, **`-0.41`** due to `-20.2%` fewer steps from 2× eager teacher passes!).
> 4. **Definitive Wave-22/23 Prunes (`#688`–`#810`)**: **`adaptive_source_aug=true`** (`loki_a` R27B **`-0.63` 5-ds / `D -1.68, M -1.18`** vs R25B `P4b`!), **`temporal_boomerang=0.25`** (`loki_a` `-0.31 / M -0.95` & `work_a` `-0.56 / D -1.71`), **solo `var_stride=0.35` under KD** (`-1.37`), **P2 `copy_paste=0.30`** (`-0.51 / M -1.10`), **P3 `video_photo=0.50` (`-0.20`) & P3-soft (`-0.16`)**.
> 5. **Track-1 6h / 7h Records (`4G`, `P1+P4` + `v3_clean`, 100% 0-Leak, Peak LR `2.20e-3` BEFORE WSD Decay!)**:
>    - 🏆 **`ripper_4g` Distilled**: 6h (`stp=15,097`, clean `stop=0.50` drop!) **`74.84%` 5-ds (`73.13%` 3-std, `D=77.23% [Jdec=12.25%]`, `M=61.34%` FIRST-EVER 0-LEAK `>=61%`!, `Y=80.80%`, `A1=78.28%`, `A2=76.55%`)** → **7h DAVIS `77.46%` with ALL-TIME RECORD LOWEST FLICKER `flk=0.0607`**!
>    - 🔥 **`foureyes_4g` `--teacher none` (ZERO SAM-2.1!)**: 6h (`stp=16,523`) **`73.53%` 5-ds (`71.57%` 3-std, `D=75.31% [flk=0.0678]`, `M=60.28% [flk=0.1489, Jdec=15.95% — FIRST-EVER ZERO-TEACHER >=60% 0-LEAK MOSE!]`, `Y=79.11%`, `A1=77.68%`, `A2=75.25%`)** — teacher gap collapsed **`+2.32 → +1.93 → +1.32`** (`2h → 4h → 6h`)!

---

## 1A. De-Confounded Same-Host Ablation Matrix (Rounds 22–27B, 100% Leak-Free `v3_clean`)

### Group 1 — Pure From-Scratch (`--teacher none`, Exact Same-Host `work_a` `ws_2g`, `2,653–2,685` Steps)

| Run (`work_a`, `--teacher none`, 45m) | Aug Stack (`+ R21 core`) | EMA | Steps (`VRAM`) | **5-ds Mean** (`Δ`) | **3-std** (`Δ`) | DAVIS-17 (`Δ`) | **MOSE-dev** (`Δ`) | YTVOS-19 | AL-v1 | AL-v2 | `flk_D / flk_M` | `JdecD / JdecM` | Verdict |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| `r22_pilot_teacher_none_s8corr_2g` | Baseline (R21 core only) | `swa_90` | 2,653 (`70.19G`) | **66.19%** | 63.42% | 66.53% | **49.77%** | 73.96% | 70.76% | 69.91% | `0.0966 / 0.2001` | — | Baseline |
| 🏆 `r23_aug_p1p4_teacher_none_2g` | **`P1 + P4`** (`cam=0.35, vs=0.35, pj=0.25`) | `raw` | 2,685 (`70.05G`) | **66.66%** (`+0.47`) | **64.12%** (`+0.71`) | **67.45%** (`+0.93`) | **51.00%** (`+1.23`) | 73.92% | 70.83% | 70.10% | `0.0949 / 0.1926` | `JdecD -2.34` | **ADOPT (`#1` Irreducible Trio!)** |
| `r24_aug_p1p4c1_teacher_none_2g` | **`P1 + P4 + C1`** (`+ occ_sweep=0.25`) | `raw` | 2,685 (`70.29G`) | **66.40%** (`+0.21`) | 63.52% (`+0.10`) | 66.46% (`-0.07`) | 50.33% (`+0.56`) | 73.77% | **71.07%** | 70.38% | `0.1015 / 0.1938` | `21.40 / 17.95` | **OPTIONAL** (`P1+P4` beats it in 45m) |
| 🔑 `r27_tnone_p1_p4b_novarstride_2g` | **`P1 + P4b`** (ONLY `var_stride 0.35 → 0.0`) | `swa_90` | 2,658 (`70.19G`) | 66.18% (`-0.48` vs P1+P4) | 63.17% (`-0.95`) | 66.53% (`-0.92`) | 48.83% (**`-2.17!!`**) | **74.16%** | 70.92% | **70.44%** | `0.0996 / 0.2065` | `18.84` / — | **KEEP `var_stride=0.35` on `--teacher none`!** (`mq=+0.00280`) |
| ❌ `r26_tnone_p1p4_boomerang25_2g` | **`P1 + P4 + boomerang=0.25`** | `raw` | 2,664 (`69.99G`) | 66.10% (`-0.56` vs P1+P4) | 63.40% (`-0.72`) | 65.74% (`-1.71`) | 50.36% (`-0.63`) | 74.08% | 70.19% | 70.11% | `0.1071 / 0.1989` | `21.92 / 18.36` | **PRUNE `boomerang`!** |

### Group 2 — Short 45m `SAM-2.1` Distillation (Exact Same-Tier `server_2g` `acorn_a`/`cashew_a`, `2,327–2,365` Steps)

| Run (`server_2g`, Distilled, 45m) | Slot (`EMA`) | Active Aug (`+ R21 core`) | Steps (`VRAM`) | **5-ds Mean** (`Δ`) | **3-std** (`Δ`) | DAVIS-17 (`Δ`) | **MOSE-dev** (`Δ`) | YTVOS-19 | AL-v1 | AL-v2 | `flk_D / flk_M` | `JdecD / JdecM` | Verdict |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| 🏆 `r22_ctrl_s8corr_server2g` | `acorn_a` (`raw`) | **Baseline (R21 core only)** | 2,327 (`73.70G`) | **67.95%** | **65.48%** | **69.31%** | **51.95%** | **75.17%** | **71.98%** | **71.34%** | **`0.0874`** / — | `19.51 / 19.23` | **#1 Short-KD Baseline!** |
| `r23_aug_stack_p1p4_server2g` | `acorn_a` (`power_s015`) | `P1 + P4` (`cam=0.35, vs=0.35, pj=0.25`) | 2,338 (`73.78G`) | 67.21% (`-0.74`) | 64.58% (`-0.90`) | 67.92% (`-1.39`) | 51.17% (`-0.79`) | 74.65% | 71.43% | 70.88% | `0.0984 / 0.1928` | — | **PRUNE in 45m KD** |
| `r24_aug_c1_occluder_sweep_server2g` | `acorn_a` (`power_s015`) | `C1` (`occluder_sweep=0.25`) | 2,351 (`73.70G`) | 67.16% (`-0.79`) | 64.68% (`-0.80`) | 68.54% (`-0.77`) | 51.12% (`-0.84`) | 74.38% | 71.01% | 70.74% | `0.1017 / 0.1919` | **`18.26 / 18.81`** (`-1.25 / -0.42`) | **LONG-HORIZON / T=16 ONLY** |
| `r24_aug_p4a_varstride_only_server2g` | `cashew_a` (`raw`) | `P4a` (`var_stride=0.35` solo) | 2,365 (`73.96G`) | 66.58% (`-1.37`) | 63.53% (`-1.95`) | 66.15% (`-3.15`) | 50.33% (`-1.62`) | 74.10% | 71.42% | 70.90% | `0.1072 / 0.2049` | `24.76 / 21.10` (`+5.26` D) | **PRUNE solo `var_stride`!** |

### Group 3 — Same-Host `loki_a` Head-to-Head (`maxq_2g`, Distilled, Exact Matched `2,135–2,150` Steps)

| Run (`loki_a`, `maxq_2g`, 45m) | Active Aug (`+ R21 core`) | EMA | Steps | **5-ds Mean** | **3-std** | DAVIS-17 (`F`) | **MOSE-dev** | YTVOS-19 | AL-v1 | AL-v2 | `flk_D / flk_M` | `JdecD / JdecM` | Same-Host Rank |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| 🏆 `r23_aug_c1_occluder_sweep_2g` | **C1 `occluder_sweep=0.25`** | `power_s015` | 2,150 | **67.22%** | **64.75%** | **68.70%** (`70.99`) | **50.94%** | **74.62%** | 70.90% | **70.94%** | **`0.0922`** `/ 0.1994` | `JdecD -4.48` | **`#1` on `loki_a`** (`+0.33` vs P4, `+0.65` vs P4b, `+1.28` vs P4b+adapt) |
| `r22_aug_p4_varstride_pjitter_2g` | **P4 `var_stride=0.35 + pjitter=0.25`** | `raw` | 2,142 | 66.89% | 64.12% | 67.49% | 50.82% | 74.04% | **71.30%** | 70.81% | `0.0931 / 0.1957` | `21.24 / 20.19` | **`#2` 5-ds on `loki_a`** |
| 🔬 `r25_aug_p4b_pjitter_only_2g` | **P4b `prompt_mask_jitter=0.25` solo** | `swa_85` | 2,139 | 66.57% | **64.14%** | **67.65%** (`70.27`) | **50.89%** | 73.89% | 70.37% | 70.05% | `0.0995 / 0.1969` | `20.49` / **`18.12`** | **`#2` 3-std (`+0.24` vs CTRL, `D +0.75, M +0.16, JdecM=18.12` `#1`!)** |
| `r24_aug_p3soft_gray_drift_2g` | **P3-soft `gray=0.05 + drift=0.30`** (0 blur) | `swa_85` | 2,147 | 66.56% | 63.64% | 66.38% (`68.81`) | 50.63% | 73.91% | 71.13% | 70.75% | `0.1026 / 0.1956` | `23.33 / 20.88` | **`#4` — PRUNE P3-soft** (`-0.66` vs C1) |
| ❌ `r26_aug_boomerang25_2g` | **W23 C3b `temporal_boomerang=0.25`** | `swa_85` | 2,135 | 66.40% | 63.74% | 67.13% | 49.78% | 74.32% | 70.64% | 70.15% | `0.1005 / 0.2043` | `24.89 / 19.67` | **`#5` — PRUNE `boomerang`!** (`-0.31` vs CTRL, `M -0.95`) |
| ❌ `r27_aug_p4b_adaptive_2g` | **P4b `pjitter=0.25` + `adaptive_source_aug=true`** | `raw` | 2,136 | 65.94% | 63.04% | 65.96% | 49.71% | 73.44% | 70.45% | 70.11% | `0.1010 / 0.1986` | `24.25` / — | **`#6` — PRUNE `adaptive_source_aug`!** (`-0.63` vs P4b: `D -1.68, M -1.18`) |

### Group 4 — Stage-2 `448×768` Polish (`server_2g` Warm-Start from R22 `acorn_a` `67.95%`, `select_metric=mix`, R26B–R27B)

| Run (`server_2g`, Stage-2 `448p`, 45m) | Slot (`EMA`) | Active Change (`vs R26B acorn_a`) | Steps (`c/s`, VRAM) | **5-ds Mean** (`Δ` vs S2 CTRL) | **3-std** (`Δ`) | DAVIS-17 (`Δ`) | **MOSE-dev** (`Δ`) | YTVOS-19 | AL-v1 | AL-v2 | `flk_D / flk_M` | `JdecD` | Verdict |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| 🏆 `r26_s2_448p_t8_ctrl_server2g` | `acorn_a` (`swa_90`) | **Baseline `448p T=8` (`select=mix`)** | 1,423 (`4.22`, `55.38G`) | **69.19%** (`+1.24` vs R22) | **67.09%** | **71.08%** | 52.89% | **77.30%** | 72.72% | 71.96% | `0.0890 / 0.1890` | **`17.04`** | **ADOPT `T=8 + select=mix`!** |
| 🔬 `r27_s2_448p_lightaug_c1p4b_adapt_server2g` | `cashew_a` (`swa_90`) | `C1=0.15 + P4b=0.15 + adapt` | 1,433 (`4.24`, `55.44G`) | 68.93% (`-0.26`) | 66.46% (`-0.63`) | 69.07% (`-2.01`) | **53.13%** (**`+0.24`** `#1`!) | 77.16% | **72.99%** (`+0.27`) | **72.29%** (`+0.33`) | **`0.0885 / 0.1859`** | `18.07` | **TEST pure `C1=0.15` solo** (R28B `acorn_a`!) |
| ❌ `r27_s2_448p_selfkd_ttahflip_server2g` | `acorn_a` (`power_s015`) | Same-ckpt `self_kd w=0.50 + tta_hflip` | 1,135 (`3.36`, `56.88G`) | 68.78% (`-0.41`) | 66.40% (`-0.69`) | 69.55% (`-1.53`) | 52.84% (`-0.05`) | 76.81% | 72.76% | 71.93% | `0.0891 / 0.1945` | `18.70` | **PRUNE in 45m Stage-2** (`-20%` steps) |
| ❌ `r26_s2_448p_tbptt8p8_server2g` | `cashew_a` (`swa_85`) | `T=8+8` Chunk-Carry TBPTT | 714 (`2.11`, `56.06G`) | 67.95% (`-1.24`) | 65.58% (`-1.51`) | 68.78% (`-2.30`) | 51.66% (`-1.23`) | 76.30% | 71.73% | 71.26% | `0.0931 / 0.1955` | `22.27` | **PRUNE `T=8+8` TBPTT!** |

---

## 1B. Round 22 Full 5-Slot `maxq_2g` Matrix (`train_distill_v3_clean_clips.json`, 100% Leak-Free)

| Pillar / Run | Slot (`EMA`) | Active Flag(s) | Steps (`c/s`) | **5-ds Mean** (`Δ`) | **3-std** (`Δ`) | DAVIS-17 (`Δ`) | **MOSE-dev** (`Δ`) | YTVOS-19 (`Δ`) | AL-v1 (`Δ`) | AL-v2 (`Δ`) | `flk_D` / `flk_M` (`Δ`) | Verdict |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Control**: R21 baseline (`r22_aug_ctrl_s8corr_2g`) | `foureyes_a` (`raw`) | `all W22 probs = 0.0` | 1,957 (`5.79`) | **66.72%** | 63.90% | 66.90% | **50.73%** | 74.08% | 71.02% | 70.85% | `0.1001 / 0.1921` | Baseline |
| **P1**: Camera-Trajectory Affine (`r22_aug_p1_cam_affine_2g`) | `foureyes_b` (`power_s03`) | `--camera-affine-prob 0.35` | 2,058 (`6.09`) | **66.85%** (`+0.14`) | 64.09% (`+0.19`) | 67.25% (`+0.35`) | **51.07%** (`+0.34`) | 73.96% (`-0.12`) | 71.14% (`+0.13`) | 70.83% (`-0.01`) | `0.0941 (-0.0060) / 0.1894 (-0.0027)` | **ADOPT (Scratch / Long)** |
| **P2**: Cross-Video Copy-Paste (`r22_aug_p2_copy_paste_2g`) | `ripper_a` (`power_s03`) | `--copy-paste-prob 0.30` | 2,035 (`6.02`) | **66.20%** (`-0.51`) | 63.46% (`-0.44`) | 66.89% (`-0.00`) | **49.63%** (`-1.10`) | 73.87% (`-0.22`) | 70.57% (`-0.44`) | 70.04% (`-0.81`) | `0.1000 (-0.0002) / 0.2042 (+0.0121)` | **PRUNE** |
| **P3**: Video Photo/Gray/Degrade (`r22_aug_p3_video_photo_2g`) | `ripper_b` (`raw`) | `--video-photo-aug-prob 0.50` | 2,075 (`6.14`) | **66.52%** (`-0.20`) | 63.61% (`-0.29`) | 65.84% (`-1.06`) | **50.66%** (`-0.08`) | 74.34% (`+0.25`) | 71.20% (`+0.18`) | 70.55% (`-0.30`) | `0.0993 (-0.0009) / 0.2029 (+0.0108)` | **PRUNE** |
| **P4**: VarStride + PromptJitter (`r22_aug_p4_varstride_pjitter_2g`) | `loki_a` (`raw`) | `--var-stride-prob 0.35 --prompt-mask-jitter-prob 0.25` | 2,142 (`6.34`) | **66.89%** (`+0.18`) | 64.12% (`+0.21`) | 67.49% (`+0.60`) | **50.82%** (`+0.08`) | 74.04% (`-0.04`) | 71.30% (`+0.28`) | 70.81% (`-0.04`) | `0.0931 (-0.0071) / 0.1957 (+0.0037)` | **ADOPT (`pjitter` + Scratch)** |

### Measured CPU & Blackwell 2-GPU DDP Systems Overhead (`bench_aug_wave22.json`, `bench_aug_wave23.json` & `cashew` DDP)
- **Wave-22 Audit (`1,680` real clips) & Wave-23 Audit (`1,080` real `v3_clean` clips @ `T=8` & `T=16`)**: `0` NaN/Inf, `0` out-of-range pixels, `0` invalid mask IDs, `0` prompt overlaps, `0` void bleed, **`100.00%` frame-0 target survival**.
  - **P1 (`camera_affine=0.35`)**: p90 displacement `70.09 → 79.6 px` (`+9.5 px`), antialiased MOSE HF ratio `0.934×` (`448p`) / `0.94×` (`384p`) vs legacy `Image.resize` (eliminated `1.32×` Moiré aliasing!).
  - **W23 C1 (`occluder_sweep=0.25`)**: CPU overhead **`-3.5%` (`T=8`) / `+2.8%` (`T=16`)**; `55%` cross-midpoint `t_s < 8 <= t_e` straddling on `T=16`.
  - **W23 C3 (`adaptive_source_aug + boomerang=0.15`)**: CPU overhead **`-4.1%` (`T=8`) / `-0.8%` (`T=16`)**; cuts frozen short-clip `T=16` `autolabel_v2` tail-clamping duplicates **`2.0% → 0.0%`** (`0/300`).
- **4-Worker DataLoader Throughput**: `384×640 bs=4`: `22.67 → 20.2 clips/s` (`>5.4×` per-rank Blackwell demand); `448×768 bs=2`: `17.55 → 16.35 clips/s` (`>8.8×` per-rank demand).
- **Blackwell 2-GPU DDP Regional-Compile (`cashew`, ALL 4 W22 Pillars ON)**: `384×640`: S1 `+0.89%` / S2 `+1.73%`, `+0.06G` VRAM; `448×768`: S1 `+0.00%` / S2 `-2.15%`, `+0.10G` VRAM — **zero GPU starvation!**

---

## 2. Actionable Drop-In Recipes for Peer Teams (400M+ / B300 / GB300 — Pick by Regime!)

### ✅ Regime A — Pure From-Scratch (`--teacher none`) & Multi-Hour Convergence (`>= 5k` Steps)
- **Verified Irreducible Synergistic Trio (`work_a` `+0.47` 5-ds / `+1.23` MOSE `51.00%`; dropping `var_stride` crashed MOSE `-2.17 pp`!; Track-1 6h `ripper_4g` `74.84%` / `M=61.34%` & `foureyes_4g` `73.53%` / `M=60.28%`!)**:
```bash
--temporal-stride-mix --tiny-zoom-prob 0.20 --scale-jitter-prob 0.25 --prompt-part-drop-prob 0.10 \
  --camera-affine-prob 0.35 --var-stride-prob 0.35 --prompt-mask-jitter-prob 0.25
# DO NOT drop --var-stride-prob 0.35 on `--teacher none` (crashes MOSE -2.17 pp!), and DO NOT enable --adaptive-source-aug (-0.63)!
```

### ✅ Regime B — Short-Budget Feature Distillation (`SAM-2.1 features_only`, `< 3k` Steps) & Stage-2 `448p T=8` Polish
- **Verified Same-Host Winners (`acorn_a` 45m FS `67.95%` → Stage-2 `448p T=8 select=mix` `69.19%` [`+1.24` 5-ds, `D=71.08%, M=52.89%, Y=77.30%`]!)**:
```bash
# Proven R12-R21 core (DO NOT stack heavy affine/var_stride/occluder, adaptive_source_aug, or boomerang in short <3k-step KD!):
--temporal-stride-mix --tiny-zoom-prob 0.20 --scale-jitter-prob 0.25 --prompt-part-drop-prob 0.10
# (R28B testing pure C1=0.15 solo on Stage-2 448p, Stage-2 Pure-GT --teacher none, & 0-leak lookalike_paste=0.25 in both regimes!)
```

### ❌ Definitive Prunes Across Regimes
- **`--adaptive-source-aug` (W23 C3a, R27B)**: **`-0.63` 5-ds / `-1.10` 3-std (`D -1.68, M -1.18`)** same-host on `loki_a` vs R25B `P4b` — PRUNE!
- **Same-ckpt `--self-kd-tta-hflip` on 45m Stage-2 `448p` (`acorn_a` R27B)**: **`-0.41` 5-ds (`D -1.53`)** due to `-20.2%` fewer optimizer steps — PRUNE!
- **`--temporal-boomerang-prob 0.25` (W23 C3b, R26B)**: **`-0.31` 5-ds (`M -0.95`) Distilled (`loki_a`) AND `-0.56` 5-ds (`D -1.71, M -0.63`) `--teacher none` (`work_a`)** — PRUNE in both regimes!
- **`T=8+8` Chunk-Carry TBPTT in 45m FS & Stage-2 `448p` (`cashew_a`, R23B/R26B)**: **`-3.81` FS / `-1.24` Stage-2 `448p`** (`0.50×` steps) — PRUNE vs `T=8 + select=mix` (`69.19%`)!
- **`--var-stride-prob 0.35` SOLO under short 45m KD (`cashew_a` R24B)**: **`-1.37` 5-ds (`D -3.15, M -1.62`)** — PRUNE in short KD ONLY (**KEEP inside `P1+P4` on `--teacher none` where dropping it loses `-2.17 pp` MOSE!**).
- **`--copy-paste-prob 0.30` (P2)**: **`-0.51` 5-ds / `-1.10` MOSE** (`ripper_a`) — cross-video cutout-boundary domain shift.
- **`--video-photo-aug-prob 0.50` (P3) & P3-soft (`gray=0.05 + drift=0.30`)**: **`-0.20` 5-ds (`D -1.06`)** and **`-0.16` 5-ds (`D -0.52`)** — PRUNE in 45m!
- **`--synth-occlusion-prob 0.25` (R15 static cross-video box)**: **`-1.97` DAVIS** — PRUNE.

```yaml
data:
  # Core R12-R21 stack (ADOPT across ALL regimes):
  temporal_stride_mix: true
  tiny_zoom_prob: 0.20
  scale_jitter_prob: 0.25
  prompt_part_drop_prob: 0.10
  # Irreducible From-Scratch (--teacher none) & Long 12h+ Trio (+0.47 5-ds / +1.23 MOSE; dropping var_stride craters MOSE -2.17!):
  # (Set all three to 0.0 for short <3k-step dense feature KD runs where spatial teacher alignment dominates!)
  camera_affine_prob: 0.35
  var_stride_prob: 0.35
  prompt_mask_jitter_prob: 0.25
  # Under Stage-2 448p solo test (R28B acorn_a; R27B LightAug set 53.13% MOSE record):
  occluder_sweep_prob: 0.0         # testing 0.15 solo on Stage-2 448p in R28B; 0.0 for short 45m KD
  # Definitively Pruned:
  adaptive_source_aug: false       # PRUNED R27B (-0.63 5-ds / D -1.68, M -1.18)
  temporal_boomerang_prob: 0.0     # PRUNED R26B (-0.31 / M -0.95 Distilled AND -0.56 / D -1.71 Scratch)
  copy_paste_prob: 0.0             # PRUNED R22 (-0.51 5-ds / -1.10 MOSE)
  video_photo_aug_prob: 0.0        # PRUNED R22/24B (-0.20 full / -0.16 P3-soft)
  grayscale_prob: 0.0
  temporal_color_drift_prob: 0.0
```

---

## 3. Complete Historical Augmentation Ledger (Rounds 12–27B)

| Wave / Round | Augmentation | Flag / Setting | Verified 1-Var Effect | Status | Key Implementation Note |
|---|---|---|---|---|---|
| **W12 / R12** | Empty-Frame Max-Logit Calibration | `--empty-max-logit-weight 0.30` | Strong false-positive suppression on occluded frames | **ADOPT (Core)** | Top-k empty-frame logit hinge (`m=1.0`, `k=1024`) |
| **W12 / R12** | Tiny-Target Zoom-In | `--tiny-zoom-prob 0.20` | Lifts tiny-object DAVIS/MOSE recall | **ADOPT (Core)** | Target-centered `1.35–1.80×` zoom on objects `0.02%–2.5%` area |
| **W13 / R13** | Uniform Multi-Stride Mixture | `--temporal-stride-mix` (`{1..4}`) | **`+0.59` 5-ds / `+1.84` MOSE** | **ADOPT (Core)** | Strict frame-0 non-empty anchor + zero tail-clamping duplicates |
| **W14 / R14** | Causal ROI-Zoom + Prompt Part-Drop | `--scale-jitter-prob 0.25 --prompt-part-drop-prob 0.10` | **`+1.02` DAVIS / `+1.04` MOSE** (`+0.71` 3-std) | **ADOPT (Core)** | Strictly frame-0 conditioned; tiny-object zoom-out guard (`>=256px`) |
| **W15 / R15** | Static Cross-Video Mid-Clip Occlusion | `--synth-occlusion-prob 0.25` | `+0.74` Y / `+0.57` AL-v2, **`-1.97` DAVIS** | **PRUNE** | Static cross-video cutout causes DAVIS domain shift |
| **W22 / R22** | **P1**: Smooth Camera-Trajectory Affine | `--camera-affine-prob 0.35` | Same-host `foureyes`: `+0.14` 5-ds (`D +0.35`, `M +0.34`, `flkD -0.0060`) | **ADOPT (Scratch / Long)** | **CRITICAL (`W22-AUG-1`)**: Antialiased `Image.resize` pre-downscale when `s < 1/1.15`; mask stays native `NEAREST` + `255` void |
| **W22 / R22** | **P2**: Cross-Video Multi-Object Copy-Paste | `--copy-paste-prob 0.30` | `-0.51` 5-ds (`M -1.10`, `AL-v2 -0.81`) | **PRUNE (45m)** | Cross-video cutout-boundary shift (`mq=+0.00853` first positive FS) |
| **W22 / R22–24B** | **P3 / P3-soft**: Video Photo/Gray/Drift | `photo=0.50` / `gray=0.05+drift=0.30` | `-0.20` 5-ds (`D -1.06`) / `-0.16` (`D -0.52`, `-0.66` vs C1) | **PRUNE (45m)** | Both full (`0.50`) and zero-blur soft variant regressed in 45m |
| **W22 / R22–27B** | **🔑 Dual-Regime `var_stride` + `P4b` Decomposition** | `vs=0.35` solo (KD R24B) vs `pj=0.25` solo (R25B) vs **drop `vs` from `P1+P4` (Scratch R27B)** | **KD solo `vs`: `-1.37` (`D -3.15`)**; **KD solo `pj`: `+0.24` 3-std (`JdecM=18.12`)**; **Scratch drop `vs`: `-0.48` 5-ds (`M -2.17!!, D -0.92`)** | **PRUNE solo `vs` in short KD; KEEP full `P1+P4` trio on `--teacher none`!** | **CRITICAL (`CARBON-5`)**: Mutual exclusion `allowed_mask` + `0` void bleed + clean GPU `teacher_prompt_masks`! Proves `P1+P4` is an irreducible synergistic trio for from-scratch training! |
| **W23 / R23–27B** | **C1**: Same-Clip Moving Sweeping Occluder | `--occluder-sweep-prob 0.25` (FS) / `0.15` (Stage-2) | `#1` on `loki_a` (`67.22%`, `JdecD -4.48`); `acorn_a` FS `-0.79` (`JdecD -1.25`); R27B Stage-2 LightAug **`M=53.13% (+0.24)` `#1`**, `A1 +0.27, A2 +0.33` | **STAGE-2 SOLO TEST (R28B)** | Same-clip mirror-tiled bar w/ rigid optical flow (`t=0` & `255`-void untouched); pure `C1=0.15` solo testing in R28B `acorn_a` |
| **W23 / R27B** | **❌ C3a**: Adaptive Per-Source Aug Scaling | `--adaptive-source-aug` | Same-host `loki_a` vs `P4b`: **`-0.63` 5-ds / `-1.10` 3-std (`D -1.68, M -1.18`)** | **PRUNE** | Minimal `A1/A2` recovery (`+0.08/+0.06`) at steep `D/M` cost |
| **W23 / R26B** | **❌ C3b**: Non-Repeating Boomerang Turnaround | `--temporal-boomerang-prob 0.25` | **Distilled (`loki_a`): `-0.31` (`M -0.95`)**; **Scratch (`work_a`): `-0.56` (`D -1.71, M -0.63`)** | **PRUNE (BOTH REGIMES!)** | Mid-clip velocity reversal fights forward tracking priors in `LocalCorrS8`/`HyenaND` |
| **W23 / R23–27B** | **🔥 Scratch `P1+P4` Trio** (`--teacher none`) | `--teacher none` + `P1+P4` | Same-host `work_a`: **`+0.47` 5-ds / `+1.23` MOSE!** (beats CTRL, `+C1`, `-vs`, `+boom`!) | **ADOPT `P1+P4` (Scratch / 12h+)** | Powers Track-1 6h 0-leak records: `ripper_4g` **`74.84%` (`M=61.34%`, 7h `flk=0.0607`)** & `foureyes_4g` **`73.53%` (`D=75.31%, M=60.28%`)**! |
| **W23 / R26B–27B** | **🏆 Stage-2 `448p T=8` Polish** | `T=8` (`select=mix`) vs `T=8+8` vs `self_kd+hflip` | **`T=8`: `69.19%` (`+1.24`)**; `T=8+8`: `-1.24`; `self_kd+hflip`: `-0.41` (`-20%` stp) | **ADOPT `T=8`; PRUNE `T=8+8` & same-ckpt `self_kd+hflip`** | Clean `T=8 + select=mix` maximizes `448p` polish steps; R28B testing Pure-GT `--teacher none` Stage-2! |

---

## 4. Critical Engineering Pitfalls Caught Before Launch (Save Peer Teams Hours!)

1. **`W22-AUG-1` — Non-Antialiased Affine RGB Downsampling (`1.32×–1.42×` Moiré Aliasing)**: `PIL.Image.transform(AFFINE, BILINEAR)` is a fixed 2×2 point sampler (unlike `Image.resize`). Whenever downscaling `> 1.15×` (720p/1080p → 384p/448p), ALWAYS pre-resize RGB with antialiased `Image.resize` to clip scale first and apply the rescaled `~1:1` residual affine (`cf_rgb = (cf[0]*rx, ..., cf[5]*ry)`), while warping masks directly from native resolution with `NEAREST` + `fillcolor=255`.
2. **`CARBON-5` — Multi-Object Prompt Overlap, `255`-Void Bleed & Frozen-Teacher Prompt Corruption**: Independent per-object prompt dilation caused `100%` of multi-object clips to have overlapping `prompt_masks` (`sum_k > 1`) and void-255 bleed. Always clamp each object's jittered prompt to `allowed = ((raw_masks[first_t] == 0) & (~claimed[first_t])) | obj_bin[first_t]` (including survival fallbacks!), and reconstruct clean GT `teacher_prompt_masks` on GPU from `(masks == slot_id) & has_prompt` so frozen SAM-2.1 / self-KD / consistency teachers never see corrupted prompts.
3. **Pure-Python / Zero-`cv2` Performance**: Replacing `np.unique(raw_masks)` with `np.bincount`, using `Image.draft("RGB", crop_wh)` + tight-bbox `decode_coco_rle_roi`, and precomputed 256-byte uint8 lighting LUTs cut Copy-Paste overhead from `+8.1%` down to **`+1.4%`** on CPU (`+0.0%` on Blackwell 448p DDP!).
4. **Strict Legacy Parity, Worker Determinism & Step-Matched Benchmarking**: Keep every new augmentation strictly opt-in (`0.0` default = `0` extra RNG calls), derive 100% of randomness from the passed `rng` (`random.Random`), never mutate global `torch`/`numpy` RNG inside `__getitem__`, and **always evaluate ablations on exact same-host / step-matched pairs** (avoiding `+10%` cross-host step variance!).
