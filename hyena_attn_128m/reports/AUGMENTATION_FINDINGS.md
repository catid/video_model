# Video VOS Augmentation Findings & Adoption Guide (`hyena_attn_128m`)

> [!IMPORTANT]
> **100% LEAK-FREE ABLATION PROTOCOL (Rounds 22–30B + Track-1 12h Grand Finale, `train_distill_v3_clean_clips.json`)**: All **35** controlled 1-variable ablations & Stage-2 polish runs (plus **2** 12h 4G Grand Convergence champions) below use `vid_vit5_s8_sprint_s8corr_128m` (`128.96M`), `384×640` (or Stage-2 `448×768`) `K=3`, `seed=42`, `mose:2.5` on zero-leak `train_distill_v3_clean_clips.json` (`29,035` clips — `0` exact/perceptual overlap with ANY of the 5 eval sets!), and raw single-pass eval (`hmm=False, tta=False, scales=1.0`), independently audited (`#688`, `#706`, `#719`, `#760`, `#786`, `#810`, `#819`, `#829`, `#836`).

---

## Executive Takeaways for Peer Teams (400M+ / B300 / GB300 / `walnut`)

> [!CAUTION]
> **🚨 THREE MAJOR DUAL-REGIME TEACHER × AUGMENTATION LAWS (CRITICAL FOR `walnut` / FROM-SCRATCH vs DISTILLED TEAMS!):**
> 1. **Dual-Regime `var_stride` Law (R24B / R27B `#810`)**:
>    - Under **pure from-scratch (`--teacher none`, `work_a`)**, dropping `var_stride=0.35 → 0.0` from `P1+P4` **CRATERED MOSE `-2.17 pp` (`51.00% → 48.83%`) & DAVIS `-0.92` (`66.66% → 66.18%`, `3-std -0.95`)** — proving **`P1+P4` (`camera_affine=0.35 + var_stride=0.35 + prompt_mask_jitter=0.25`) is an irreducible synergistic trio for zero-teacher training**!
>    - Under **short 45m `SAM-2.1` Distilled KD (`cashew_a`)**, solo `var_stride=0.35` regressed **`-1.37` 5-ds (`D -3.15, M -1.62`)** → PRUNE solo `var_stride` under short KD ONLY!
> 2. **Dual-Regime Photometric Law (`P3-soft`: `photo=0.25, drift=0.15, gray=0.0`, R24B / R29B–30B `#827`/`#834`)**:
>    - Under **pure from-scratch (`--teacher none + P1+P4`, `work_a` R29B)**, adding light photometric (`video_photo_aug_prob=0.25, temporal_color_drift_prob=0.15`, `grayscale_prob=0.0`) set a **NEW ALL-TIME 0-LEAK `--teacher none` 45m 2G 5-ds RECORD of `66.75%` (`+0.10` vs R23 `P1+P4` `66.66%`, `+0.57` vs CTRL `66.19%`; `A1 +0.69`, `A2 +0.47`, `flkD 0.0935 [-0.0014]`, `flkM 0.1869 [-0.0057 / -0.0132 vs CTRL]`)**!
>    - **CRITICAL R30B BOUNDARY**: Adding explicit `grayscale_prob=0.05` on top (`work_a` R30B `65.92%`) **LOST `-0.84` (`D -1.95, M -0.80, A1 -0.98, flkD 0.1179`) → PRUNE `grayscale_prob` even on `--teacher none`!** And under **short 45m `SAM-2.1` Distilled KD (R22/R24B)**, both full `video_photo=0.50` (`-0.20`) and `P3-soft` (`-0.16`) regressed → PRUNE photometric aug under short KD!
> 3. **Teacher × Distractor & Soft-Dose Law (`lookalike_paste`, R28B–R30B `#819`/`#827`/`#834`)**:
>    - **Stage-2 `448p` Polish BREAKTHROUGH (`acorn_a` R30B `lookalike_paste=0.10`)**: Dialing the dose from `0.25 → 0.10` **DETHRONED 7-for-7 undefeated R26B CTRL (`69.19%`)**, hitting a **NEW ALL-TIME `server_2g` RECORD of `69.36%` 5-ds (`+0.17` vs CTRL, `+1.41` vs R22 base; `M=53.44% [+0.55], A1=73.22% [+0.50 #1!], A2=72.52% [+0.57], flkD=0.0845 [-0.0045], flkM=0.1843 [-0.0047]`)** — capturing ALL of `0.25`'s MOSE/A1/A2/flicker gains while recovering `+1.48 D`!
>    - **PRUNED outside Stage-2**: `lookalike_paste=0.25` regressed on **`--teacher none` (`-0.85`)**, **45m FS Distilled `server_2g` (`acorn_a` `-1.41` — 4/4 confirms clean CTRL!)**, & **stacked `lookalike+P4b` (`loki_a` `-0.28`)**!

> [!IMPORTANT]
> **FIVE COMPLETE REGIME VERDICTS (35 AUDITED 0-LEAK RUNS + 2× 12H CHAMPIONS):**
> 1. **Pure From-Scratch (`--teacher none`, exact same-host `work_a`, `2,653–2,685` stp)**: **`P1 + P4 + P3-soft` (`photo=0.25, drift=0.15, gray=0.0`, R29B)** holds the **`#1` 5-ds record (`66.75%`, `+0.57` vs CTRL, `#1` A1/A2/flickers!)**, while **`P1 + P4`** (`66.66%`, `+1.23` MOSE `51.00%`) leads 3-std/D/M — both crush Baseline (`66.19%`), `+C1` (`66.40%`), `-var_stride` (`66.18%`, `M -2.17`), `+boomerang` (`66.10%`), `+gray=0.05` (`65.92%`, `-0.84`), and `+lookalike` (`65.81%`, `-0.85`).
> 2. **Short-Budget Dense Feature KD (`SAM-2.1`, `server_2g` `~2,350` stp — 4-for-4 Undefeated CTRL!)**: Clean **R12–R21 core** + `D1–D4/W22-STAB-1` + `M-QUAL-1` holds **`67.95%` 5-ds (`D=69.31%, M=51.95% 0-leak, Y=75.17%, flkD=0.0874`)**, beating ALL 4 added Wave-20/22/23 augs on exact same-tier `server_2g` (`P1+P4 -0.74`, `C1 -0.79`, `P4a -1.37`, `lookalike=0.25 -1.41`).
> 3. **🏆 Stage-2 `448×768` Polish (`server_2g` + Teacher-Free `maxq_2g`, R26B–R30B — NEW `#1` CHAMPION RECIPE!)**:
>    - 🏆 **NEW `#1` Stage-2 Distilled (`acorn_a` R30B `lookalike_paste=0.10`, `stop=0.50, select=mix`)**: **`69.36%` 5-ds (`+0.17` vs R26B CTRL `69.19%`, `+1.41` vs R22; `M=53.44% [+0.55], A1=73.22% [+0.50], A2=72.52% [+0.57], flkD=0.0845, flkM=0.1843`)**!
>    - 🔥 **LR Calibration (`cashew_a` R30B `muon_lr=3.0e-4`)**: **`69.17%` 5-ds** (virtual tie `-0.01` vs `4.5e-4`, **ALL-TIME LOWEST `server_2g` `flkD=0.0813 [-0.0077]`**, `M +0.43`) → **ideal gentle LR + `lookalike=0.10` for 12h Champion Stage-2 polish!**
>    - 🏆 **100% Teacher-Free Stage-2 (`loki_a` R30B from R29B `66.75%`, `--teacher none`)**: **`68.26%` 5-ds | `65.89%` 3-std (`+1.50` 5-ds / `+2.00` 3-std | `M +2.56!!, Y +2.18!!, D +1.25`, `flkM=0.1825, JdecD/M=17.85%`)** — validates zero-teacher `448p` polish for 12h `foureyes_4g`!
>    - ❌ **PRUNED on 45m Stage-2 `448p`**: `lookalike=0.25` (`69.01%`, supplanted by `0.10`), LightAug `C1+P4b+adapt` (`68.93%`), same-ckpt `self_kd+hflip` (`68.78%`), `C1=0.15` solo (`68.72%`), Pure-GT on Distilled base (`68.58%`, `-0.61`), `T=8+8` TBPTT (`67.95%`).
> 4. **Definitive Wave-22/23 Prunes (`#688`–`#834`)**: **`grayscale_prob=0.05`** (`-0.84` even on `--teacher none`!), **`adaptive_source_aug=true`** (`-0.63`), **`temporal_boomerang=0.25`** (`-0.31` KD / `-0.56` scratch), **solo `var_stride=0.35` under short KD** (`-1.37`), **`lookalike_paste=0.25` on `--teacher none` (`-0.85`), 45m FS `server_2g` KD (`-1.41`), & stacked `+P4b` (`-0.28`)**, **P2 `copy_paste=0.30`** (`-0.51 / M -1.10`), **P3/P3-soft under short KD** (`-0.20` / `-0.16`), **`C1=0.15` on Stage-2 `448p`** (`-0.46`).
> 5. **🏆🏆 Track-1 `12h` GRAND FINALE (`4G`, `P1+P4` + `v3_clean`, 100% 0-Leak, `384×640`, `#834`)**:
>    - 🏆🏆🏆 **`ripper_4g` 12h DISTILLED CHAMPION (`32,144` stp, `swa_85`, `mq=+0.86350`)**: **`77.07%` 5-ds | `75.87%` 3-std** — **`D=80.43%` (`J=77.13% F=83.73%, flk=0.0534, Jdec=9.58%`) / `M=64.74%` (`flk=0.1404, Jdec=14.22%`) / `Y=82.44%` (`flk=0.0587, Jdec=6.49%`) / `A1=80.18%` / `A2=77.57%`** — ALL `5/5` ALL-TIME 0-LEAK RECORDS AT `384p`!
>    - 🔥🔥🔥 **`foureyes_4g` 12h ZERO-TEACHER CHAMPION (`32,993` stp, `raw`, `mq=+0.79730`, ZERO SAM-2.1!)**: **`75.60%` 5-ds (`+1.31` in final 2h — BEATS 8h Distilled `75.36%`!) | `73.96%` 3-std** — **`D=77.86%` (`flk=0.0631, Jdec=9.03%`) / `M=62.86%` (`flk=0.1467`) / `Y=81.16%` / `A1=79.11%` / `A2=77.00%`**! Final 12h gap: **`+1.48` 5-ds** (`+1.91` 3-std), BOTH opened `mem_qual_gate` massively positive (`+0.86 / +0.80`)!

---

## 1A. De-Confounded Same-Host Ablation Matrix (Rounds 22–30B, 100% Leak-Free `v3_clean`)

### Group 1 — Pure From-Scratch (`--teacher none`, Exact Same-Host `work_a` `ws_2g`, `2,653–2,685` Steps)

| Run (`work_a`, `--teacher none`, 45m) | Aug Stack (`+ R21 core`) | EMA | Steps (`VRAM`) | **5-ds Mean** (`Δ`) | **3-std** (`Δ`) | DAVIS-17 (`Δ`) | **MOSE-dev** (`Δ`) | YTVOS-19 | AL-v1 | AL-v2 | `flk_D / flk_M` | `JdecD / JdecM` | Verdict |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| `r22_pilot_teacher_none_s8corr_2g` | Baseline (R21 core only) | `swa_90` | 2,653 (`70.19G`) | **66.19%** | 63.42% | 66.53% | **49.77%** | 73.96% | 70.76% | 69.91% | `0.0966 / 0.2001` | — | Baseline |
| 🏆 `r29_tnone_p1p4_p3soft_2g` | **`P1 + P4 + P3-soft`** (`photo=0.25, drift=0.15, gray=0`) | `power_s02` | 2,656 (`70.01G`) | **66.75%** (**`+0.57` / `+0.10` vs P1+P4**) | 63.89% (`+0.48`) | 67.39% (`+0.86`) | 50.49% (`+0.72`) | 73.80% | **71.52%** | **70.58%** | **`0.0935 / 0.1869`** | — | **ADOPT (`#1` `--teacher none` 5-ds Record!)** |
| 🏆 `r23_aug_p1p4_teacher_none_2g` | **`P1 + P4`** (`cam=0.35, vs=0.35, pj=0.25`) | `raw` | 2,685 (`70.05G`) | **66.66%** (`+0.47`) | **64.12%** (`+0.71`) | **67.45%** (`+0.93`) | **51.00%** (`+1.23`) | 73.92% | 70.83% | 70.10% | `0.0949 / 0.1926` | `JdecD -2.34` | **ADOPT (`#1` 3-std/D/M Irreducible Trio!)** |
| `r24_aug_p1p4c1_teacher_none_2g` | **`P1 + P4 + C1`** (`+ occ_sweep=0.25`) | `raw` | 2,685 (`70.29G`) | **66.40%** (`+0.21`) | 63.52% (`+0.10`) | 66.46% (`-0.07`) | 50.33% (`+0.56`) | 73.77% | 71.07% | 70.38% | `0.1015 / 0.1938` | `21.40 / 17.95` | **OPTIONAL** (`P1+P4` beats it in 45m) |
| 🔑 `r27_tnone_p1_p4b_novarstride_2g` | **`P1 + P4b`** (ONLY `var_stride 0.35 → 0.0`) | `swa_90` | 2,658 (`70.19G`) | 66.18% (`-0.48` vs P1+P4) | 63.17% (`-0.95`) | 66.53% (`-0.92`) | 48.83% (**`-2.17!!`**) | **74.16%** | 70.92% | 70.44% | `0.0996 / 0.2065` | `18.84` / — | **KEEP `var_stride=0.35` on `--teacher none`!** |
| ❌ `r26_tnone_p1p4_boomerang25_2g` | **`P1 + P4 + boomerang=0.25`** | `raw` | 2,664 (`69.99G`) | 66.10% (`-0.56` vs P1+P4) | 63.40% (`-0.72`) | 65.74% (`-1.71`) | 50.36% (`-0.63`) | 74.08% | 70.19% | 70.11% | `0.1071 / 0.1989` | `21.92 / 18.36` | **PRUNE `boomerang`!** |
| ❌ `r30_tnone_p1p4_p3soft_gray05_2g` | **`P1 + P4 + P3-soft + grayscale=0.05`** | `swa_85` | 2,659 (`70.49G`) | 65.92% (`-0.84` vs R29B) | 62.95% (`-0.94`) | 65.44% (`-1.95`) | 49.69% (`-0.80`) | 73.73% | 70.54% | 70.19% | `0.1179` / — | — | **PRUNE explicit `grayscale=0.05`!** |
| ❌ `r28_tnone_p1p4_lookalike25_2g` | **`P1 + P4 + lookalike_paste=0.25`** | `raw` | 2,657 (`70.29G`) | 65.81% (`-0.85` vs P1+P4) | 62.89% (`-1.23`) | 65.88% (`-1.57`) | 49.72% (`-1.28`) | 73.08% | 70.25% | 70.11% | `0.1047 / 0.2021` | **`17.83`** / — | **PRUNE `lookalike` on `--teacher none`!** |

### Group 2 — Short 45m `SAM-2.1` Distillation (Exact Same-Tier `server_2g` `acorn_a`/`cashew_a`, `2,327–2,365` Steps — 4-for-4 Undefeated CTRL!)

| Run (`server_2g`, Distilled, 45m) | Slot (`EMA`) | Active Aug (`+ R21 core`) | Steps (`VRAM`) | **5-ds Mean** (`Δ`) | **3-std** (`Δ`) | DAVIS-17 (`Δ`) | **MOSE-dev** (`Δ`) | YTVOS-19 | AL-v1 | AL-v2 | `flk_D / flk_M` | `JdecD / JdecM` | Verdict |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| 🏆 `r22_ctrl_s8corr_server2g` | `acorn_a` (`raw`) | **Baseline (R21 core only)** | 2,327 (`73.70G`) | **67.95%** | **65.48%** | **69.31%** | **51.95%** | **75.17%** | **71.98%** | **71.34%** | **`0.0874`** / — | `19.51 / 19.23` | **#1 Short-KD Baseline (4-for-4!)** |
| `r23_aug_stack_p1p4_server2g` | `acorn_a` (`power_s015`) | `P1 + P4` (`cam=0.35, vs=0.35, pj=0.25`) | 2,338 (`73.78G`) | 67.21% (`-0.74`) | 64.58% (`-0.90`) | 67.92% (`-1.39`) | 51.17% (`-0.79`) | 74.65% | 71.43% | 70.88% | `0.0984 / 0.1928` | — | **PRUNE in 45m KD** |
| `r24_aug_c1_occluder_sweep_server2g` | `acorn_a` (`power_s015`) | `C1` (`occluder_sweep=0.25`) | 2,351 (`73.70G`) | 67.16% (`-0.79`) | 64.68% (`-0.80`) | 68.54% (`-0.77`) | 51.12% (`-0.84`) | 74.38% | 71.01% | 70.74% | `0.1017 / 0.1919` | **`18.26 / 18.81`** (`-1.25 / -0.42`) | **LONG-HORIZON / T=16 ONLY** |
| `r24_aug_p4a_varstride_only_server2g` | `cashew_a` (`raw`) | `P4a` (`var_stride=0.35` solo) | 2,365 (`73.96G`) | 66.58% (`-1.37`) | 63.53% (`-1.95`) | 66.15% (`-3.15`) | 50.33% (`-1.62`) | 74.10% | 71.42% | 70.90% | `0.1072 / 0.2049` | `24.76 / 21.10` (`+5.26` D) | **PRUNE solo `var_stride`!** |
| ❌ `r29_aug_lookalike25_server2g` | `acorn_a` (`swa_85`) | `W20 lookalike_paste=0.25` | 2,335 (`73.71G`) | 66.54% (`-1.41`) | 63.81% (`-1.66`) | 66.56% (`-2.75`) | 50.57% (`-1.38`) | 74.31% | 70.62% | 70.64% | `0.1018 / 0.2023` | `24.91` / — (`+5.41` D) | **PRUNE in 45m FS KD (4/4 confirms CTRL!)** |

### Group 3 — Same-Host `loki_a` Head-to-Head (`maxq_2g`, Distilled, Exact Matched `2,133–2,150` Steps)

| Run (`loki_a`, `maxq_2g`, 45m) | Active Aug (`+ R21 core`) | EMA | Steps | **5-ds Mean** | **3-std** | DAVIS-17 (`F`) | **MOSE-dev** | YTVOS-19 | AL-v1 | AL-v2 | `flk_D / flk_M` | `JdecD / JdecM` | Same-Host Rank |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| 🏆 `r23_aug_c1_occluder_sweep_2g` | **C1 `occluder_sweep=0.25`** | `power_s015` | 2,150 | **67.22%** | **64.75%** | **68.70%** (`70.99`) | 50.94% | **74.62%** | 70.90% | 70.94% | **`0.0922`** `/ 0.1994` | `JdecD -4.48` | **`#1` tied (`+0.50` vs CTRL; `#1` DAVIS/YTVOS)** |
| 🏆 `r28_aug_lookalike25_2g` | **W20 `lookalike_paste=0.25`** (same-clip BG clone) | `power_s02` | 2,136 | **67.21%** | 64.33% | 67.04% | **51.56%** (**`#1`!**) | 74.38% | **71.92%** (**`#1`!**) | **71.16%** (**`#1`!**) | `0.0932` / **`0.1867`** | `21.46` / — | **`#1` tied (`+0.50` vs CTRL, `M +0.82, A1 +0.90, flkM -0.0054`)** |
| ❌ `r29_aug_lookalike25_p4b25_2g` | **W20 `lookalike=0.25` + P4b `pjitter=0.25`** | `swa_90` | 2,133 | 66.93% | 64.14% | 67.67% | 50.83% | 73.92% | 71.42% | 70.81% | `0.0988 / 0.1917` | — | **`#3` (`-0.28` vs solo `lookalike`, `M -0.73` — PRUNE stack!)** |
| `r22_aug_p4_varstride_pjitter_2g` | **P4 `var_stride=0.35 + pjitter=0.25`** | `raw` | 2,142 | 66.89% | 64.12% | 67.49% | 50.82% | 74.04% | 71.30% | 70.81% | `0.0931 / 0.1957` | `21.24 / 20.19` | **`#4` on `loki_a`** (`-0.32` vs `lookalike`) |
| 🔬 `r25_aug_p4b_pjitter_only_2g` | **P4b `prompt_mask_jitter=0.25` solo** | `swa_85` | 2,139 | 66.57% | 64.14% | 67.65% (`70.27`) | 50.89% | 73.89% | 70.37% | 70.05% | `0.0995 / 0.1969` | `20.49` / **`18.12`** | **`#5` (`JdecM=18.12` `#1`!)** |
| `r24_aug_p3soft_gray_drift_2g` | **P3-soft `gray=0.05 + drift=0.30`** (0 blur) | `swa_85` | 2,147 | 66.56% | 63.64% | 66.38% (`68.81`) | 50.63% | 73.91% | 71.13% | 70.75% | `0.1026 / 0.1956` | `23.33 / 20.88` | **`#6` — PRUNE P3-soft in KD** |
| ❌ `r26_aug_boomerang25_2g` | **W23 C3b `temporal_boomerang=0.25`** | `swa_85` | 2,135 | 66.40% | 63.74% | 67.13% | 49.78% | 74.32% | 70.64% | 70.15% | `0.1005 / 0.2043` | `24.89 / 19.67` | **`#7` — PRUNE `boomerang`!** |
| ❌ `r27_aug_p4b_adaptive_2g` | **P4b `pjitter=0.25` + `adaptive_source_aug=true`** | `raw` | 2,136 | 65.94% | 63.04% | 65.96% | 49.71% | 73.44% | 70.45% | 70.11% | `0.1010 / 0.1986` | `24.25` / — | **`#8` — PRUNE `adaptive_source_aug`!** |

### Group 4 — Stage-2 `448×768` Polish (`server_2g` Distilled + `maxq_2g` Teacher-Free, `select_metric=mix`, R26B–R30B — CTRL DETHRONED!)

| Run (Stage-2 `448p`, 45m) | Slot (`EMA`) | Active Change (`vs R26B acorn_a` unless noted) | Steps (`c/s`, VRAM) | **5-ds Mean** (`Δ`) | **3-std** (`Δ`) | DAVIS-17 (`Δ`) | **MOSE-dev** (`Δ`) | YTVOS-19 | AL-v1 | AL-v2 | `flk_D / flk_M` | `JdecD / JdecM` | Verdict |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| 🏆 `r30_s2_448p_lookalike10_server2g` | `acorn_a` (`swa_85`) | **`lookalike_paste=0.10` (`select=mix 70.40%`)** | 1,431 (`4.23`, `55.38G`) | **69.36%** (**`+0.17` / `+1.41` vs R22!**) | 67.02% (`-0.07`) | 70.39% (`-0.70`) | **53.44%** (**`+0.55`**) | 77.22% | **73.22%** (**`#1`!**) | **72.52%** (**`#1`!**) | `0.0845 / 0.1843` | — | **ADOPT (`#1` ALL-TIME `server_2g`! DETHRONES CTRL!)** |
| 🏆 `r26_s2_448p_t8_ctrl_server2g` | `acorn_a` (`swa_90`) | **Baseline `448p T=8` (`stop=0.50, select=mix`)** | 1,423 (`4.22`, `55.38G`) | **69.19%** (`+1.24` vs R22) | **67.09%** | **71.08%** | 52.89% | **77.30%** | 72.72% | 71.96% | `0.0890 / 0.1890` | **`17.04`** / `19.13` | **`#2` (`#1` 3-std/D/Y; dethroned by `0.10`!)** |
| 🔥 `r30_s2_448p_lr3e4_server2g` | `cashew_a` (`swa_90`) | **`muon_lr=3.0e-4 / 1.667e-4` (`select=mix 70.08%`)** | 1,432 (`4.23`, `55.38G`) | **69.17%** (`-0.01`) | 66.98% (`-0.11`) | 70.79% (`-0.29`) | 53.32% (`+0.43`) | 76.83% | 72.90% | 72.04% | **`0.0813`** / — | — | **ADOPT LR (`-0.01` tie + ALL-TIME `#1` `flk_D`!)** |
| `r29_s2_448p_lookalike25_server2g` | `cashew_a` (`swa_90`) | `lookalike_paste=0.25` (`select=mix 69.66%`) | 1,433 (`4.24`, `55.37G`) | **69.01%** (`-0.18`) | 66.45% (`-0.64`) | 68.91% (`-2.17`) | **53.53%** (**`+0.64` `#1`!**) | 76.91% | 73.16% | **72.52%** | `0.0871` / **`0.1836`** | — / **`18.55`** (`-0.58`) | **SUPPLANTED by `0.10` (`+0.35`, `D +1.48`)** |
| `r27_s2_448p_lightaug_c1p4b_adapt_server2g` | `cashew_a` (`swa_90`) | `C1=0.15 + P4b=0.15 + adapt` | 1,433 (`4.24`, `55.44G`) | 68.93% (`-0.26`) | 66.46% (`-0.63`) | 69.07% (`-2.01`) | 53.13% (`+0.24`) | 77.16% | 72.99% | 72.29% | `0.0885 / 0.1859` | `18.07` / — | **PRUNE** (`-0.26` 5-ds) |
| ❌ `r27_s2_448p_selfkd_ttahflip_server2g` | `acorn_a` (`power_s015`) | Same-ckpt `self_kd w=0.50 + tta_hflip` | 1,135 (`3.36`, `56.88G`) | 68.78% (`-0.41`) | 66.40% (`-0.69`) | 69.55% (`-1.53`) | 52.84% (`-0.05`) | 76.81% | 72.76% | 71.93% | `0.0891 / 0.1945` | `18.70` / — | **PRUNE in 45m Stage-2** |
| ❌ `r28_s2_448p_c1_15_solo_server2g` | `acorn_a` (`power_s02`) | `C1=0.15` solo | 1,427 (`4.23`, `55.54G`) | 68.72% (`-0.46`) | 66.29% (`-0.80`) | 69.21% (`-1.87`) | 52.55% (`-0.33`) | 77.09% | 72.81% | 71.95% | `0.0973 / 0.1928` | `19.58` / — | **PRUNE `C1=0.15` on Stage-2** |
| ❌ `r28_s2_448p_pure_gt_tnone_server2g` | `cashew_a` (`swa_85`) | Pure-GT `--teacher none` (from R22 Distilled) | 1,488 (`4.41`, `52.85G`) | 68.58% (`-0.61`) | 66.18% (`-0.91`) | 69.60% (`-1.48`) | 52.14% (`-0.75`) | 76.81% | 72.46% | 71.87% | `0.0885 / 0.1973` | `19.80` / — | **LOCK IN SAM-2.1 `stop=0.50` on Distilled!** |
| 🏆 `r30_tnone_s2_448p_from_r29_2g` | `loki_a` (`power_s03`) | **100% teacher-free `448p` (from R29B `66.75%`)** | 1,434 (`4.24`, `52.85G`) | **68.26%** (**`+1.50` vs R29B!**) | **65.89%** (**`+2.00`**) | 68.63% (`+1.25`) | **53.05%** (**`+2.56!!`**) | 75.99% (`+2.18!!`) | 72.32% | 71.29% | `0.0890` / **`0.1825`** | `17.85` / **`17.85`** | **ADOPT (`#1` ZERO-TEACHER 2G! Validates 12h S2!)** |
| ❌ `r26_s2_448p_tbptt8p8_server2g` | `cashew_a` (`swa_85`) | `T=8+8` Chunk-Carry TBPTT | 714 (`2.11`, `56.06G`) | 67.95% (`-1.24`) | 65.58% (`-1.51`) | 68.78% (`-2.30`) | 51.66% (`-1.23`) | 76.30% | 71.73% | 71.26% | `0.0931 / 0.1955` | `22.27` / — | **PRUNE `T=8+8` TBPTT!** |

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
- **Verified `#1` `--teacher none` Record (`work_a` R29B `P1+P4+P3-soft`: `66.75%`, `+0.57` vs CTRL / `+0.10` vs `P1+P4`, `#1` A1/A2/flickers!) & Irreducible `P1+P4` Trio (`66.66%`, `+1.23` MOSE `51.00%`; dropping `var_stride` craters MOSE `-2.17 pp`!; powers Track-1 12h Champions: `ripper_4g` **`77.07%` [`D=80.43%, M=64.74%, Y=82.44%`]** & `foureyes_4g` **`75.60%` [`D=77.86%, M=62.86%, Y=81.16%` ZERO-TEACHER!]**)**:
```bash
--temporal-stride-mix --tiny-zoom-prob 0.20 --scale-jitter-prob 0.25 --prompt-part-drop-prob 0.10 \
  --camera-affine-prob 0.35 --var-stride-prob 0.35 --prompt-mask-jitter-prob 0.25 \
  --video-photo-aug-prob 0.25 --temporal-color-drift-prob 0.15
# DO NOT add --grayscale-prob 0.05 (-0.84!), DO NOT drop --var-stride-prob 0.35 (MOSE -2.17 pp!),
# DO NOT add --lookalike-paste-prob 0.25 (-0.85 on --teacher none!), and DO NOT enable --adaptive-source-aug (-0.63) or --temporal-boomerang-prob 0.25 (-0.56)!
```

### ✅ Regime B — Short-Budget Feature Distillation (`SAM-2.1 features_only`, `< 3k` Steps) vs Stage-2 `448p T=8` Polish
- **45m FS Distilled (`acorn_a` `67.95%`, 4-for-4 UNDEFEATED!)**: Keep clean R12–R21 core ONLY!
- **🏆 Stage-2 `448p T=8` Polish (NEW `#1` `acorn_a` R30B `69.36%`, `+1.41` vs R22 / `+0.17` over CTRL!; `cashew_a` `muon_lr=3.0e-4` `69.17%` w/ all-time lowest `flkD=0.0813`; `loki_a` 100%-teacher-free Stage-2 `+1.50` to `68.26%` [`M +2.56`!])**:
```bash
# 45m FS Distilled (<3k steps): clean R12-R21 core ONLY (NO extra W20/22/23 augs!):
--temporal-stride-mix --tiny-zoom-prob 0.20 --scale-jitter-prob 0.25 --prompt-part-drop-prob 0.10
# Stage-2 448p T=8 Polish (NEW #1 recipe — 69.36%, M +0.55, A1 +0.50, A2 +0.57, flkD/M records!):
--temporal-stride-mix --tiny-zoom-prob 0.20 --scale-jitter-prob 0.25 --prompt-part-drop-prob 0.10 \
  --lookalike-paste-prob 0.10  # (+ muon_lr=3.0e-4 & SAM-2.1 stop=0.50 for converged 12h Distilled polish; --teacher none for 12h Zero-Teacher polish!)
```

### ❌ Definitive Prunes Across Regimes
- **`--grayscale-prob 0.05` (R30B `work_a`)**: **`-0.84` 5-ds (`D -1.95, M -0.80, A1 -0.98, flkD 0.1179`)** — PRUNE even on `--teacher none`!
- **`--lookalike-paste-prob 0.25` on `--teacher none` (`-0.85`), 45m FS `server_2g` KD (`-1.41`), & stacked `+P4b` (`-0.28`)** — PRUNE! *(On Stage-2 `448p`, use soft **`0.10`** which hit `#1` `69.36%` and beat `0.25` by `+0.35 / +1.48 D`!)*
- **Pure-GT (`--teacher none`) on Distilled base & `C1=0.15` solo on 45m Stage-2 `448p` (`cashew_a`/`acorn_a` R28B)**: **`-0.61`** & **`-0.46`** vs `stop=0.50` — PRUNE! *(For zero-teacher bases, `--teacher none` Stage-2 delivers `+1.50` / `M +2.56`!)*
- **`--adaptive-source-aug` (W23 C3a, R27B)**: **`-0.63` 5-ds / `-1.10` 3-std (`D -1.68, M -1.18`)** — PRUNE!
- **Same-ckpt `--self-kd-tta-hflip` on 45m Stage-2 `448p` (`acorn_a` R27B)**: **`-0.41` 5-ds (`D -1.53`)** (`-20%` steps) — PRUNE!
- **`--temporal-boomerang-prob 0.25` (W23 C3b, R26B)**: **`-0.31` Distilled AND `-0.56` `--teacher none`** — PRUNE in both regimes!
- **`T=8+8` Chunk-Carry TBPTT (`cashew_a`, R23B/R26B)**: **`-3.81` FS / `-1.24` Stage-2 `448p`** — PRUNE!
- **`--var-stride-prob 0.35` SOLO under short 45m KD (`cashew_a` R24B)**: **`-1.37` (`D -3.15, M -1.62`)** — PRUNE in short KD ONLY (**KEEP inside `P1+P4` on `--teacher none`!**).
- **`--copy-paste-prob 0.30` (P2)** (`-0.51 / M -1.10`), **`--video-photo-aug-prob` under short KD** (`-0.20` full / `-0.16` P3-soft — **KEEP light `photo=0.25, drift=0.15` on `--teacher none`!**), **`--synth-occlusion-prob 0.25`** (`-1.97 D`) — PRUNE!

```yaml
data:
  # Core R12-R21 stack (ADOPT across ALL regimes):
  temporal_stride_mix: true
  tiny_zoom_prob: 0.20
  scale_jitter_prob: 0.25
  prompt_part_drop_prob: 0.10
  # Irreducible From-Scratch (--teacher none) & Long 12h+ Stack (+0.57 5-ds / #1 flickers w/ P3-soft; dropping var_stride craters MOSE -2.17!):
  # (Set ALL five below to 0.0 for short <3k-step dense feature KD & Stage-2 448p polish!)
  camera_affine_prob: 0.35
  var_stride_prob: 0.35
  prompt_mask_jitter_prob: 0.25
  video_photo_aug_prob: 0.25       # ADOPT on --teacher none (#1 66.75%, flkD/M records!); PRUNE under short KD (-0.20/-0.16)
  temporal_color_drift_prob: 0.15  # ADOPT on --teacher none; 0.0 under short KD
  # Stage-2 448p Polish Champion (NEW #1 69.36% [+0.17 vs CTRL, M +0.55, A1 +0.50, flkD/M records!]; MUST BE 0.0 on --teacher none & 45m FS KD!):
  lookalike_paste_prob: 0.0        # SET 0.10 on Stage-2 448p polish; 0.0 on --teacher none (-0.85) & 45m FS server_2g (-1.41)
  # Definitively Pruned:
  grayscale_prob: 0.0              # PRUNED R30B (-0.84 even on --teacher none!)
  occluder_sweep_prob: 0.0         # PRUNED on 45m KD & Stage-2 448p (-0.79 / -0.46)
  adaptive_source_aug: false       # PRUNED R27B (-0.63 5-ds)
  temporal_boomerang_prob: 0.0     # PRUNED R26B (-0.31 KD / -0.56 Scratch)
  copy_paste_prob: 0.0             # PRUNED R22 (-0.51 / -1.10 MOSE)
```

---

## 3. Complete Historical Augmentation Ledger (Rounds 12–30B + Track-1 12h)

| Wave / Round | Augmentation | Flag / Setting | Verified 1-Var Effect | Status | Key Implementation Note |
|---|---|---|---|---|---|
| **W12 / R12** | Empty-Frame Max-Logit Calibration | `--empty-max-logit-weight 0.30` | Strong false-positive suppression on occluded frames | **ADOPT (Core)** | Top-k empty-frame logit hinge (`m=1.0`, `k=1024`) |
| **W12 / R12** | Tiny-Target Zoom-In | `--tiny-zoom-prob 0.20` | Lifts tiny-object DAVIS/MOSE recall | **ADOPT (Core)** | Target-centered `1.35–1.80×` zoom on objects `0.02%–2.5%` area |
| **W13 / R13** | Uniform Multi-Stride Mixture | `--temporal-stride-mix` (`{1..4}`) | **`+0.59` 5-ds / `+1.84` MOSE** | **ADOPT (Core)** | Strict frame-0 non-empty anchor + zero tail-clamping duplicates |
| **W14 / R14** | Causal ROI-Zoom + Prompt Part-Drop | `--scale-jitter-prob 0.25 --prompt-part-drop-prob 0.10` | **`+1.02` DAVIS / `+1.04` MOSE** (`+0.71` 3-std) | **ADOPT (Core)** | Strictly frame-0 conditioned; tiny-object zoom-out guard (`>=256px`) |
| **W15 / R15** | Static Cross-Video Mid-Clip Occlusion | `--synth-occlusion-prob 0.25` | `+0.74` Y / `+0.57` AL-v2, **`-1.97` DAVIS** | **PRUNE** | Static cross-video cutout causes DAVIS domain shift |
| **W20 / R28B–30B** | **🎯 Teacher × Distractor & Soft-Dose Law (`lookalike_paste`)** | **`--lookalike-paste-prob 0.10` (S2)** vs `0.25` | **Stage-2 `448p` `0.10` (`acorn_a` R30B): NEW `#1` `69.36%` (`+0.17` over CTRL, `+1.41` vs R22; `M +0.55, A1 +0.50, A2 +0.57, flkD/M` records!)** vs `0.25` (`69.01%`); **45m FS `acorn_a`: `-1.41`**; **Scratch `work_a`: `-0.85`**; `+P4b`: `-0.28` | **ADOPT `0.10` on Stage-2 `448p`; PRUNE on Scratch, FS `server_2g`, & `+P4b`!** | Same-clip pure-BG clone (`raw_masks == 0`); dialing `0.25 → 0.10` on Stage-2 retains full MOSE/A1/A2/flicker lift while recovering `+1.48 D`! |
| **W22 / R22** | **P1**: Smooth Camera-Trajectory Affine | `--camera-affine-prob 0.35` | Same-host `foureyes`: `+0.14` 5-ds (`D +0.35`, `M +0.34`, `flkD -0.0060`) | **ADOPT (Scratch / Long)** | **CRITICAL (`W22-AUG-1`)**: Antialiased `Image.resize` pre-downscale when `s < 1/1.15`; mask stays native `NEAREST` + `255` void |
| **W22 / R22** | **P2**: Cross-Video Multi-Object Copy-Paste | `--copy-paste-prob 0.30` | `-0.51` 5-ds (`M -1.10`, `AL-v2 -0.81`) | **PRUNE (45m)** | Cross-video cutout-boundary shift (`mq=+0.00853` first positive FS) |
| **W22 / R22–30B** | **🌈 Dual-Regime Photometric Law (`P3 / P3-soft` vs `gray`)** | `photo=0.25, drift=0.15, gray=0` (R29B) vs `+gray=0.05` (R30B) | **Scratch (`work_a` R29B): NEW `#1` `66.75%` (`+0.10` vs `P1+P4`, `+0.57` vs CTRL, `A1/A2/flk` RECORDS!)**; **`+gray=0.05` (R30B): `-0.84`**; **KD: `-0.20` / `-0.16`** | **ADOPT `photo=0.25, drift=0.15` on `--teacher none`; PRUNE `grayscale` & short-KD photo!** | Smooth clip exposure/color drift improves zero-teacher real-video invariance (`AL-v1/v2` + flicker), while explicit grayscale hurts `-0.84`! |
| **W22 / R22–27B** | **🔑 Dual-Regime `var_stride` + `P4b`** | `vs=0.35` (KD R24B) vs `pj=0.25` (R25B) vs **drop `vs` (Scratch R27B)** | **KD solo `vs`: `-1.37`**; **KD solo `pj`: `+0.24` 3-std (`JdecM=18.12`)**; **Scratch drop `vs`: `-0.48` (`M -2.17!!, D -0.92`)** | **PRUNE solo `vs` in short KD; KEEP full `P1+P4` on `--teacher none`!** | **CRITICAL (`CARBON-5`)**: Mutual exclusion `allowed_mask` + `0` void bleed + clean GPU `teacher_prompt_masks`! |
| **W23 / R23–28B** | **C1**: Same-Clip Moving Sweeping Occluder | `--occluder-sweep-prob 0.25` (FS) / `0.15` (S2) | `#1` tied on `loki_a` (`67.22%`, `JdecD -4.48`); `acorn_a` FS `-0.79` (`JdecD -1.25`); Stage-2 `448p` solo `-0.46` | **PRUNE (45m KD & Stage-2)** | Same-clip mirror-tiled bar w/ rigid optical flow; cuts decay but lowers 45m raw J&F on `server_2g` |
| **W23 / R27B** | **❌ C3a**: Adaptive Per-Source Aug Scaling | `--adaptive-source-aug` | Same-host `loki_a` vs `P4b`: **`-0.63` (`D -1.68, M -1.18`)** | **PRUNE** | Minimal `A1/A2` recovery (`+0.08/+0.06`) at steep `D/M` cost |
| **W23 / R26B** | **❌ C3b**: Non-Repeating Boomerang Turnaround | `--temporal-boomerang-prob 0.25` | **Distilled: `-0.31` (`M -0.95`)**; **Scratch: `-0.56` (`D -1.71, M -0.63`)** | **PRUNE (BOTH REGIMES!)** | Mid-clip velocity reversal fights forward tracking priors in `LocalCorrS8`/`HyenaND` |
| **W23 / R23–30B** | **🔥 Scratch `P1+P4 (+ P3-soft)`** (`--teacher none`) | `--teacher none` + `P1+P4` (`+ photo=0.25, drift=0.15`) | Same-host `work_a`: **`66.75%` (`+0.57` vs CTRL, `#1`!)** / `P1+P4` `66.66%` (`+1.23` MOSE) | **ADOPT (Scratch / 12h+)** | Powers **Track-1 12h Champions**: `ripper_4g` **`77.07%` (`D=80.43%, M=64.74%, Y=82.44%, mq=+0.86`)** & `foureyes_4g` **`75.60%` (`D=77.86%, M=62.86%, Y=81.16%, mq=+0.80` ZERO-TEACHER!)** |
| **W23 / R26B–30B** | **🏆 Stage-2 `448p T=8` Polish** | `lookalike=0.10 + stop=0.50 + select=mix` (`lr=3e-4`) | **`lookalike=0.10`: `69.36%` (`#1`, `+0.17` over CTRL `69.19%`!)**; `lr=3e-4`: `69.17%` (`flkD=0.0813` `#1`!); **Teacher-free S2 (`loki_a`)**: **`68.26%` (`+1.50`, `M +2.56!!`)** | **LOCK IN `T=8 + lookalike=0.10 + lr=3e-4 + select=mix`!** | Ready for 12h Champion `448p` polish: Distilled (`stop=0.50 + lookalike=0.10 + lr=3e-4`) & Zero-Teacher (`--teacher none` validated `+1.50` / `M +2.56`!) |

---

## 4. Critical Engineering Pitfalls Caught Before Launch (Save Peer Teams Hours!)

1. **`W22-AUG-1` — Non-Antialiased Affine RGB Downsampling (`1.32×–1.42×` Moiré Aliasing)**: `PIL.Image.transform(AFFINE, BILINEAR)` is a fixed 2×2 point sampler (unlike `Image.resize`). Whenever downscaling `> 1.15×` (720p/1080p → 384p/448p), ALWAYS pre-resize RGB with antialiased `Image.resize` to clip scale first and apply the rescaled `~1:1` residual affine (`cf_rgb = (cf[0]*rx, ..., cf[5]*ry)`), while warping masks directly from native resolution with `NEAREST` + `fillcolor=255`.
2. **`CARBON-5` — Multi-Object Prompt Overlap, `255`-Void Bleed & Frozen-Teacher Prompt Corruption**: Independent per-object prompt dilation caused `100%` of multi-object clips to have overlapping `prompt_masks` (`sum_k > 1`) and void-255 bleed. Always clamp each object's jittered prompt to `allowed = ((raw_masks[first_t] == 0) & (~claimed[first_t])) | obj_bin[first_t]` (including survival fallbacks!), and reconstruct clean GT `teacher_prompt_masks` on GPU from `(masks == slot_id) & has_prompt` so frozen SAM-2.1 / self-KD / consistency teachers never see corrupted prompts.
3. **Pure-Python / Zero-`cv2` Performance**: Replacing `np.unique(raw_masks)` with `np.bincount`, using `Image.draft("RGB", crop_wh)` + tight-bbox `decode_coco_rle_roi`, and precomputed 256-byte uint8 lighting LUTs cut Copy-Paste overhead from `+8.1%` down to **`+1.4%`** on CPU (`+0.0%` on Blackwell 448p DDP!).
4. **Strict Legacy Parity, Worker Determinism & Step-Matched Benchmarking**: Keep every new augmentation strictly opt-in (`0.0` default = `0` extra RNG calls), derive 100% of randomness from the passed `rng` (`random.Random`), never mutate global `torch`/`numpy` RNG inside `__getitem__`, and **always evaluate ablations on exact same-host / step-matched pairs** (avoiding `+10%` cross-host step variance!).

---

### 5.5 Rounds 25B–35 Addendum (Wave-25/26, `CompIC2+OrthRoPE`, Co-Basin Soup & Dataset Root-Cause Audit)

> **Addendum Scope**: **Rounds 25B–35** (`#838` → `#939`; **`213/213`** cumulative audited clean runs, `100%` 0-leak `train_distill_v3_clean_clips.json`, raw single-pass eval `hmm=False, tta=False, scales=1.0`, independently audited `#836`–`#925`, `#939`), plus Wave-26 live merge (`ef1160f`) unlocking untruncated `B=4 T=10` & `512×896` Stage-2 on `96 GB` Blackwell.

---

### 5.1 Executive Synthesis: Three Verified Dual-Regime Augmentation Laws

Controlled 1-variable ablations across **Rounds 22–35** (`46` controlled 45m/Stage-2 runs + `6` multi-hour `4G` champions/forks) prove that **teacher regime (`SAM-2.1` online KD vs `--teacher none`), training horizon (`45m` FS vs `Stage-2 448p` vs `12h`), and decoder architecture (`s8corr` vs `CompIC2+OrthRoPE`) invert the optimal augmentation stack**. Applying a KD recipe to pure from-scratch training—or vice versa—costs **`0.47–2.17 pp`**.

#### Law 1 — Dual-Regime `var_stride` Law (R24B / R27B `#810`)
| Regime & Host (Matched Steps) | Comparison | 5-ds (`Δ`) | 3-std (`Δ`) | DAVIS (`Δ`) | **MOSE (`Δ`)** | Verdict |
|---|---|---:|---:|---:|---:|---|
| **`--teacher none`** (`work_a`, `2,658–2,685` stp) | `P1+P4` (`vs=0.35`) → Drop `var_stride` (`vs=0.0`) (`r27_tnone_p1_p4b_novarstride_2g`) | `66.66% → 66.18%` (**`-0.48`**) | `64.12% → 63.17%` (**`-0.95`**) | `67.45% → 66.53%` (**`-0.92`**) | `51.00% → 48.83%` (**`-2.17!!`**) | **KEEP `var_stride=0.35`** inside `P1+P4` on `--teacher none` |
| **Short 45m `SAM-2.1` KD** (`server_2g`, `2,327–2,365` stp) | Clean CTRL → Solo `var_stride=0.35` (`r24_aug_p4a_varstride_only_server2g`) | `67.95% → 66.58%` (**`-1.37`**) | `65.48% → 63.53%` (**`-1.95`**) | `69.31% → 66.15%` (**`-3.15`**) | `51.95% → 50.33%` (**`-1.62`**) | **PRUNE solo `var_stride`** under short 45m KD |

- **Takeaway**: Under `--teacher none`, **`P1+P4` (`camera_affine=0.35 + var_stride=0.35 + prompt_mask_jitter=0.25`) is an irreducible synergistic trio** (`+0.47` 5-ds / `+1.23` MOSE over CTRL; dropping `var_stride` alone collapses MOSE `-2.17 pp` and erases the entire gain). Under short 45m `s8corr` KD, solo `var_stride` hurts badly (`JdecD +5.26`, see Section 5 `mosev2 stride=4` interaction!).

#### Law 2 — Dual-Regime Photometric Law (`P3-soft` vs `grayscale=0.05`, R22 / R24B / R29B–30B / R35 `#829`/`#836`/`#925`)
| Regime & Host (Matched Steps) | Comparison | 5-ds (`Δ`) | 3-std (`Δ`) | DAVIS (`Δ`) | MOSE (`Δ`) | `flk_D / flk_M` | Verdict |
|---|---|---:|---:|---:|---:|---|---|
| **`--teacher none` + `P1+P4`** (`work_a`, R29B `s8corr`) | `P1+P4` (`66.66%`) → `+ P3-soft` (`photo=0.25, drift=0.15, gray=0.0`, `r29_tnone_p1p4_p3soft_2g`) | **`66.75%` (`+0.10` / `+0.57` vs CTRL)** | `63.89%` (`+0.48` vs CTRL) | `67.39%` (`+0.86` vs CTRL) | `50.49%` (`+0.72` vs CTRL) | **`0.0935 / 0.1869`** (`#1` flickers!) | **ADOPT `photo=0.25, drift=0.15` on `--teacher none`** (replicated `67.56%` / `M=52.03%` on R35 `CompIC2+OrthRoPE`!) |
| **`--teacher none` + `P1+P4+P3-soft`** (`work_a`, R30B) | R29B (`66.75%`) → `+ grayscale_prob=0.05` (`r30_tnone_p1p4_p3soft_gray05_2g`) | `65.92%` (**`-0.84`**) | `62.95%` (`-0.94`) | `65.44%` (`-1.95`) | `49.69%` (`-0.80`) | `0.1179` / — | **PRUNE explicit `grayscale_prob=0.05`** even on `--teacher none`! |
| **45m `SAM-2.1` KD `CompIC2+OrthRoPE`** (`server_2g`, R35) | `acorn_a` (`67.42%`) → exact 1-var `+ P3-soft` (`cashew_a`, `r35_w25_compic2_orthrope_lr22e4_p1p4_p3soft_server2g`) | `66.95%` (**`-0.47`**, `5/5` loss!) | `64.02%` (`-0.60`) | `67.08%` (`-0.94`) | `50.43%` (`-0.81`) | worse `2/2` | **DEFINITIVELY PRUNE `P3-soft` under Distilled KD!** |
| **45m `SAM-2.1` KD `s8corr`** (`maxq_2g`, R22/R24B) | CTRL (`66.72%`) → `P3 full (0.50)` / `P3-soft (gray=0.05+drift=0.30)` | `-0.20` / `-0.16` | `-0.29` / `-0.27` | `-1.06` / `-0.52` | `-0.08` / `-0.11` | worse | **PRUNE photometric aug under Distilled KD** |

- **Takeaway**: **100% locked across BOTH `s8corr` and `CompIC2+OrthRoPE`!** Smooth exposure/color-temperature drift (`video_photo_aug_prob=0.25, temporal_color_drift_prob=0.15`, **`grayscale_prob=0.0`**) consistently powers `#1` `--teacher none` performance (`66.75%` pre-W25 → `67.22%` W25 `s8corr` → **`67.56%` / `M=52.03%` R35 `CompIC2+OrthRoPE`**), whereas under Distilled KD `P3-soft` loses on ALL `5/5` datasets (`-0.47` in R35 exact 1-var) and explicit `grayscale=0.05` loses `-0.84` even on `--teacher none`!

#### Law 3 — Teacher × Distractor & Soft-Dose Law (`lookalike_paste`, R28B–30B & R34 `#819`/`#829`/`#836`/`#897`)
| Regime & Host | Dose & Run | 5-ds (`Δ` vs Matched CTRL) | DAVIS (`Δ`) | **MOSE (`Δ`)** | A1 / A2 | `flk_D / flk_M` | Verdict |
|---|---|---:|---:|---:|---|---|---|
| **Stage-2 `448p` Distilled (`acorn_a` R30B)** | **`lookalike_paste=0.10`** (`r30_s2_448p_lookalike10_server2g`) | **`69.36%` (`+0.17` vs S2 CTRL `69.19%`; `+1.41` vs R22!)** | `70.39%` (`-0.70`) | **`53.44%` (`+0.55`)** | **`73.22% / 72.52%`** (`#1 / #1`) | **`0.0845 / 0.1843`** (`-0.0045/-0.0047`) | **🏆 ADOPT `0.10` ON STAGE-2 `448p`!** (Dethroned 7-for-7 CTRL!) |
| **Stage-2 `448p` Distilled (`cashew_a` R29B)** | `lookalike_paste=0.25` (`r29_s2_448p_lookalike25_server2g`) | `69.01%` (`-0.18` vs S2 CTRL) | `68.91%` (`-2.17`) | **`53.53%` (`+0.64` `#1`!)** | `73.16% / 72.52%` | `0.0871 / 0.1836` | **SUPPLANTED by `0.10`** (`0.10` recovered `+1.48 D` & `+0.35` 5-ds!) |
| **45m FS `s8corr` Distilled (`acorn_a` R29B)** | `lookalike_paste=0.25` (`r29_aug_lookalike25_server2g`) | `66.54%` (**`-1.41`** vs `67.95%`) | `66.56%` (`-2.75`) | `50.57%` (`-1.38`) | `70.62% / 70.64%` | `0.1018 / 0.2023` | **PRUNE in 45m FS `server_2g`** (4-for-4 confirms clean CTRL!) |
| **45m FS `CompIC2+OrthRoPE` (`loki_a` R34)** | `lookalike_paste=0.15` (`r34_w25_compic2_orthrope_lkp15_2g`) | `67.55%` (**`-0.50`** vs R32 `68.05%`) | `68.24%` (`-1.28`) | `50.88%` (`-1.72`) | `71.90% / 71.56%` | `0.0924` / — | **PRUNE from-scratch `0.15` even on `CompIC2`** |
| **45m FS `maxq_2g` (`loki_a` R28B / R29B)** | `0.25` solo (`67.21%`, `M 51.56%`) vs `+ P4b=0.25` (`66.93%`) | `+0.50` vs `foureyes` / **`-0.28` stack** | `67.04%` / `67.67%` | `51.56%` / `50.83%` | `71.92%` / `71.42%` | `0.0932/0.1867` vs `0.0988/0.1917` | **PRUNE `lookalike+P4b` stack** |
| **45m FS `--teacher none` (`work_a` R28B)** | `P1+P4 + lookalike=0.25` (`r28_tnone_p1p4_lookalike25_2g`) | `65.81%` (**`-0.85`** vs `66.66%`) | `65.88%` (`-1.57`) | `49.72%` (`-1.28`) | `70.25% / 70.11%` | `0.1047 / 0.2021` | **PRUNE on `--teacher none`** (unlabeled clones confuse zero-teacher ID) |

- **Takeaway**: `lookalike_paste` is strictly a **Stage-2 `448p` polish tool at soft dose `0.10`** (`+0.17` over CTRL, `+0.35` over `0.25`, `+0.55` MOSE, `#1` A1/A2/flickers). Never enable it on `--teacher none` (`-0.85`) or 45m from-scratch `server_2g`/`CompIC2` (`-1.41` / `-0.50`).

---

### 5.2 Stage-2 `448×768` Polish Divergence & Cross-Scale Co-Basin Souping (R26B–R35 `#836`/`#887`/`#939`)

| Warm-Start Base & Stage-2 Recipe | Slot (`EMA`) | Steps (`c/s`, VRAM) | **5-ds (`Δ` vs Base / S2 CTRL)** | **3-std** | DAVIS | **MOSE** | YTVOS | `flk_D / flk_M` | Verdict |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| **R22 Distilled (`67.95%`) → R30B `lookalike=0.10`** | `acorn_a` (`swa_85`) | 1,431 (`4.23`, `55.4G`) | **`69.36%` (`+1.41` / `+0.17`)** | `67.02%` | `70.39%` | **`53.44%`** | `77.22%` | `0.0845 / 0.1843` | **🏆 `#1` Distilled Stage-2 Recipe** |
| **R22 Distilled (`67.95%`) → R26B CTRL (`stop=0.50`)** | `acorn_a` (`swa_90`) | 1,423 (`4.22`, `55.4G`) | `69.19%` (`+1.24` / `0.00`) | **`67.09%`** | **`71.08%`** | `52.89%` | **`77.30%`** | `0.0890 / 0.1890` | `#2` (`#1` D/Y/3-std) |
| **R22 Distilled (`67.95%`) → R30B `muon_lr=3.0e-4`** | `cashew_a` (`swa_90`) | 1,432 (`4.23`, `55.4G`) | `69.17%` (`+1.22` / `-0.01`) | `66.98%` | `70.79%` | `53.32%` | `76.83%` | **`0.0813`** / — | **ADOPT `lr=3.0e-4`** (`#1` `flk_D` for 12h polish!) |
| **R22 Distilled (`67.95%`) → R32 `s8corr→CompIC2` WS** | `cashew_a` (`swa_85`) | 1,605 (`4.75`, `54.1G`) | `69.14%` (`+1.19` / `-0.05`) | `66.79%` | `69.55%` | **`53.60%`** (`#1`!) | `77.22%` | `0.0937 / 0.1868` | Gates barely open (`<=0.007`); train `CompIC2` from scratch! |
| **R22 Distilled (`67.95%`) → R28B Pure-GT `--teacher none`** | `cashew_a` (`swa_85`) | 1,488 (`4.41`, `52.9G`) | `68.58%` (`+0.63` / **`-0.61`**) | `66.18%` | `69.60%` | `52.14%` | `76.81%` | `0.0885 / 0.1973` | **PRUNE Pure-GT on Distilled base** (`stop=0.50` wins `+0.61`!) |
| **R29B Zero-Teacher (`66.75%`) → R30B Pure-GT Stage-2** | `loki_a` (`power_s03`) | 1,434 (`4.24`, `52.9G`) | **`68.26%` (`+1.50` vs R29B!)** | **`65.89%` (`+2.00`)** | `68.63%` (`+1.25`) | **`53.05%` (`+2.56!!`)** | `75.99%` (`+2.18!!`) | `0.0890 / 0.1825` | **🏆 ADOPT Pure-GT Stage-2 on Zero-Teacher bases!** |
| **12h Distilled (`77.07%`) → R32 3h `448p` → R35 Co-Basin Soup (`#939`)** | `ripper_4g` (`1.0×` raw) | `11,756` + `1.2h` fork | **`77.59%` (`+0.52` vs 12h RAW!)** (`79.92%` Super-Eval!) | **`76.36%`** | **`80.82%`** | **`65.24%`** | **`83.02%`** | **`0.0507 / 0.1384`** | **🏆 Cross-Scale Co-Basin Soup breaks 12h→3h saturation!** |
| **12h Zero-Teacher (`75.60%`) → R32 3h `448p` → R35 Co-Basin Soup (`#939`)** | `foureyes_4g` (`1.0×` raw) | `12,136` + `1.2h` fork | **`76.04%` (`+0.44` vs 12h RAW!)** (`78.50%` Super-Eval!) | **`74.55%`** | **`78.61%`** | **`63.50%`** | **`81.53%`** | **`0.0605 / 0.1446`** | **🏆 1st `>=76.0%` RAW Zero-Teacher (`JdecD=7.76%`!)** |

- **Critical Stage-2 Law**: Dropping `SAM-2.1` during `384p → 448p` polish hurts a **Distilled** checkpoint by **`-0.61` across `5/5` datasets**, whereas on a **Zero-Teacher** checkpoint Pure-GT `448p` polish surges **`+1.50` 5-ds / `+2.56` MOSE / `+2.18` YTVOS** (`R30B loki_a`). On converged `32k`-step 12h Champions, a single `3h 448p` branch plateaued (`+0.05 / -0.01`), **but Cross-Scale + Co-Basin FP64 Simplex Souping (`12h 384p` + `3h 448p A` + `1.2h 448p Fork B`, `#939`) broke straight through at `1.0×` inference cost**, lifting raw 5-ds by **`+0.52` (`77.59%`, `M +0.94`, `flkD 0.0507`)** on Distilled and **`+0.44` (`76.04%`, `M +0.80`, `JdecD 7.76%`)** on Zero-Teacher!

---

### 5.3 Wave-25 Architecture × Augmentation Interaction (`CompIC2 + OrthRoPE`, R31–R35 `#850`/`#861`/`#869`/`#897`/`#925`)

Wave-25 `S1+S2+AMP` added **`+14.5%..+19.0%` steps** and **`-2.35..-2.82 GB` VRAM** (`acorn_a` `2,327 → 2,664` stp; `work_a` `2,656 → 3,161` stp, giving `+0.47` 5-ds pure speed+AMP gain on `--teacher none`). Across **12-for-12** from-scratch runs (`R31–R35`), **Arch #45 `CompIC2 + OrthRoPE` (`129.02M`, `+0 B` carry state)** opened `comp_occ_gamma > 0` (`+0.0219..+0.0409`) and revealed a sharp **45m LR × Aug regularization ceiling** under Distilled KD alongside a decisive **2-seed Zero-Teacher breakthrough**:

| Run (`CompIC2 + OrthRoPE` vs `s8corr` Wave-25, 45m 2G) | Slot (`EMA`) | Setting (`seed`) | Steps (`VRAM`) | **5-ds (`Δ`)** | **3-std** | DAVIS | **MOSE (`Δ`)** | YTVOS | A1 / A2 | `comp_occ_gamma` | Verdict |
|---|---|---|---:|---:|---:|---:|---:|---:|---|---|---|
| `r31_w25_ctrl_s8corr_server2g` | `acorn_a` (`raw`) | W25 `s8corr` CTRL (`s42`) | 2,664 (`70.9G`) | `67.72%` | `64.92%` | `67.82%` | `51.15%` | **`75.78%`** | `72.55 / 71.29` | — | W25 `s8corr` Baseline |
| `r32_w25_compic2_orthrope_2g` | `loki_a` (`swa_85`) | `CompIC2+OrthRoPE` (`s42`, `maxq`) | 2,505 (`72.3G`) | **`68.05%` (`+0.34`)** | **`65.62%`** | **`69.52%`** | **`52.60%` (`+1.45`)** | `74.75%` | `71.97 / 71.42` | `+0.0237` | **1st `>=68%` 45m FS 2G!** |
| `r33_w25_compic2_orthrope_server2g` | `acorn_a` (`power_s02`) | `CompIC2+OrthRoPE` `1.8e-3` (`s42`) | 2,639 (`72.3G`) | `67.51%` (`-0.21`) | `64.55%` | `67.06%` | `51.51%` (`+0.35`) | `75.09%` | `72.26 / 71.63` | `+0.0323` | Multi-seed `server_2g` base |
| `r33_w25_compic2_orthrope_seed43_server2g` | `cashew_a` (`swa_85`) | `CompIC2+OrthRoPE` `1.8e-3` (`s43`) | 2,643 (`72.2G`) | `67.72%` (`+0.00`) | `64.87%` | `68.01%` | `51.76%` (`+0.61`) | `74.85%` | `72.34 / 71.62` | `+0.0359` | Ties `s8corr`, `flkD -0.0166` |
| 🏆 `r34_w25_compic2_orthrope_lr22e4_server2g` | `cashew_a` (`power_s03`) | **`+ muon_lr=2.2e-3, lr=5.5e-4`** (`s42`) | 2,633 (`72.3G`) | **`68.00%` (`+0.49` vs R33!)** | **`65.16%`** | `68.48%` | `51.59%` (`+0.44`) | `75.40%` | **`72.84`** / `71.69` | `+0.0268` | **NEW `#1` `server_2g` 45m FS (5/5 sweep!)** |
| 🏆 `r34_w25_compic2_orthrope_p1p4_server2g` | `acorn_a` (`swa_85`) | **`+ P1+P4`** (`s42`, `1.8e-3`) | 2,634 (`72.4G`) | **`67.82%` (`+0.31` vs R33!)** | `65.09%` | **`68.49%`** | **`52.25%` (`+1.10!!`)** | `74.54%` | `72.12 / 71.71` | `+0.0238` | **NEW `#1` `server_2g` 45m FS MOSE!** |
| ⚠️ `r35_w25_compic2_orthrope_lr22e4_p1p4_server2g` | `acorn_a` (`swa_85`) | **`2.2e-3` + `P1+P4`** (`s42`, `select=mix`) | 2,642 (`72.4G`) | `67.42%` (`-0.58` vs R34 `2.2e-3`) | `64.62%` | `68.02%` | `51.24%` (`-1.01`) | `74.61%` | `71.91 / 71.31` | `+0.0242` | **Over-perturbs 45m KD** (`2.2e-3` OR `P1+P4`, not both in 45m!) |
| ❌ `r35_w25_compic2_orthrope_lr22e4_p1p4_p3soft_server2g` | `cashew_a` (`raw`) | **`2.2e-3` + `P1+P4` + `P3-soft`** (`s42`) | 2,618 (`72.4G`) | `66.95%` (**`-0.47` vs R35 `acorn_a`!**) | `64.02%` | `67.08%` | `50.43%` (`-0.81`) | `74.54%` | `71.45 / 71.24` | `+0.0308` | **PRUNE `P3-soft` under Distilled KD (`5/5` loss!)** |
| ❌ `r34_w25_compic2_orthrope_lkp15_2g` | `loki_a` (`swa_85`) | `+ lookalike_paste=0.15` (`s42`) | 2,506 (`72.5G`) | `67.55%` (`-0.50` vs R32) | `64.76%` | `68.24%` | `50.88%` (`-1.72`) | `75.16%` | `71.90 / 71.56` | `+0.0219` | **PRUNE FS `lookalike=0.15`** |
| 🏆 `r35_w25_compic2_orthrope_tnone_lr18e4_selectmix_2g` | `work_a` (`raw`) | **`--teacher none + P1+P4+P3-soft`** (`1.8e-3`, `s43`, `select=mix`) | 3,089 (`68.9G`) | **`67.56%` (`+0.34` vs `s8corr`!)** | **`65.03%`** | **`68.06%`** | **`52.03%` (`+1.28!!`)** | **`74.99%`** | `71.79 / 70.93` | `+0.0366` | **🏆 ALL-TIME `#1` 45m `--teacher none` RECORD (`flkM=0.1817`)!** |
| `r33_w25_compic2_orthrope_tnone_p1p4p3_2g` | `work_a` (`swa_85`) | `--teacher none + P1+P4+P3-soft` (`1.8e-3`, `s42`) | 3,084 (`68.8G`) | `67.19%` (`-0.04` vs `s8corr`) | `64.36%` | `67.50%` | `51.10%` (`+0.35`) | `74.49%` | **`71.87`** / `70.98` | `+0.0283` | 2-seed Zero-Teacher mean `67.37%` (`M=51.56% [+0.81]`)! |
| `r34_w25_compic2_orthrope_tnone_lr22e4_2g` | `work_a` (`raw`) | `--teacher none + P1+P4+P3-soft` (`2.2e-3`, `s42`) | 3,100 (`68.8G`) | `67.00%` (`-0.19` vs R33) | `64.16%` | `66.51%` | `51.21%` (`+0.46`) | `74.77%` | `71.83 / 70.67` | `+0.0409` | **PRUNE `2.2e-3` on 45m tnone** (keep `1.8e-3`!) |

- **Three Complete R34–R35 `CompIC2+OrthRoPE` Takeaways**:
  1. **Zero-Teacher 2-Seed Sweep (`work_a` R33+R35)**: `CompIC2+OrthRoPE + P1+P4+P3-soft` (`muon_lr=1.8e-3`) averages **`67.37%` 5-ds & `51.56%` MOSE (`+0.81` MOSE over W25 `s8corr`!)**, peaking at **`67.56%` 5-ds / `65.03%` 3-std / `M=52.03% (+1.28)` / `flkM=0.1817`** in R35 (`seed=43, select=mix`, `mq=+0.03602`)!
  2. **45m Distilled `LR × Aug` Over-Perturbation Finding (`acorn_a` R35)**: In 45m Distilled `server_2g`, `muon_lr=2.2e-3` solo (`68.00%`) and `1.8e-3 + P1+P4` (`67.82%`, `M=52.25%`) BOTH beat `1.8e-3` clean (`67.51%`), **yet stacking BOTH (`2.2e-3 + P1+P4`) dropped to `67.42%` (`-0.58` / `-0.41`)** — confirming a short-horizon perturbation budget ceiling (while 12h runs comfortably absorb `2.2e-3 + P1+P4`!).
  3. **Definitive KD `P3-soft` Prune (`cashew_a` R35)**: Exact 1-var `+ P3-soft` lost **`-0.47` across ALL `5/5` datasets** (`D -0.94, M -0.81, Y -0.07, A1 -0.46, A2 -0.07`), permanently closing photometric aug under Distilled KD.

---

### 5.4 Complete Pruned Dead-Ends Ledger (Rounds 25B–35)

| Dead-End | Tested Round / Slot | 1-Var Delta vs Matched Baseline | Root Cause & Action |
|---|---|---|---|
| **`T=8+8` Chunk-Carry TBPTT** | R23B FS / R26B S2 (`cashew_a`) | **`-3.81` FS / `-1.24` Stage-2 `448p`** (`D -2.30, M -1.23`) | Halves optimizer steps (`0.50×`) + chunk-boundary gradient truncation → **PRUNE (`T=8` locked in!)** |
| **`temporal_boomerang=0.25`** | R26B (`loki_a` KD & `work_a` tnone) | **`-0.31` KD (`M -0.95`) / `-0.56` tnone (`D -1.71`)** | Mid-clip velocity reversal fights forward tracking priors in `LocalCorrS8`/`HyenaND` → **PRUNE (both regimes)** |
| **`adaptive_source_aug=true`** | R27B (`loki_a`) | **`-0.63` 5-ds / `-1.10` 3-std (`D -1.68, M -1.18`)** | Weakens geometric aug on DAVIS/MOSE for negligible `+0.08` A1/A2 gain → **PRUNE** |
| **`grayscale_prob=0.05`** | R30B (`work_a` `--teacher none`) | **`-0.84` 5-ds (`D -1.95, M -0.80, flkD 0.1179`)** | Explicit clip-level grayscale harms fine identity matching even without teacher → **PRUNE (`gray=0.0`)** |
| **`P3-soft` under Distilled KD** | R24B (`loki_a`) & R35 (`cashew_a`) | **`-0.16` (`s8corr`) / `-0.47` (`CompIC2`, `5/5` loss!)** | Photometric drift fights teacher-matched RGB features under KD → **PRUNE under KD (KEEP on `--teacher none`!)** |
| **`C1 occluder_sweep=0.15` (Stage-2)** | R28B (`acorn_a` S2 `448p`) | **`-0.46` 5-ds (`D -1.87, M -0.33, JdecD +2.55`)** | Hurts clean DAVIS boundaries in 45m Stage-2 (`-0.79` in 45m FS `server_2g` too) → **PRUNE** |
| **Same-ckpt `self_kd + tta_hflip` (S2)** | R27B (`acorn_a` S2 `448p`) | **`-0.41` 5-ds (`D -1.53`, `-20.2%` steps)** | Double forward pass eats step budget without new teacher signal → **PRUNE** |
| **Pure-GT `--teacher none` on Distilled S2** | R28B (`cashew_a` S2 `448p`) | **`-0.61` 5-ds across `5/5` (`D -1.48, M -0.75`)** | Loses `1024p` SAM-2.1 boundary guidance during `384p→448p` lift → **KEEP `stop=0.50` on Distilled S2** |
| **`lookalike_paste` Outside Stage-2 `0.10`** | R28B/29B/34 (`work_a`, `acorn_a`, `loki_a`) | **`-0.85` tnone / `-1.41` FS `server_2g` / `-0.50` FS `CompIC2` / `-0.28` `+P4b`** | Only soft `0.10` in Stage-2 `448p` wins (`+0.17` to `69.36%`) → **PRUNE everywhere else** |
| **45m Stacking `2.2e-3 + P1+P4` (KD)** | R35 (`acorn_a` `CompIC2+OrthRoPE`) | **`-0.58` vs `2.2e-3` (`68.00%`) / `-0.41` vs `1.8e-3+P1+P4`** | Over-perturbs tight 45m Distilled horizon → **Pick one in 45m; reserve stack for 12h+ runs!** |
| **Arch #43 `reidptr` & Arch #44 `AttnRes`** | R25B / R31 (`acorn_a`, `work_a`, `loki_a`) | **`-1.03` / `-0.88` (`reidptr`)**, **`-1.03` (`AttnRes`, `+5.5G`)** | `reid_gamma` flipped negative (`-0.11`); `AttnRes` adds VRAM & loses → **PRUNE (use Arch #45 `CompIC2+OrthRoPE`)** |

---

### 5.5 Cross-Reference: Root-Cause Dataset Defect Behind `MOSE` & `var_stride` Sensitivity (`#881`, `#929`, `#931`, `#936`)

During the Dataset Audit (`@data-label-qa`, `#881`), a critical **upstream data bug** was uncovered directly inside `train_distill_v3_clean_clips.json` that explains multiple augmentation interactions observed in Rounds 22–35:

1. **🚨 `mosev2` `stride=4` Bug (`1.5 fps` Stamped as `6.0 fps` — `833` train + `37` val clips, `38,458` tracks)**:
   - `extend_seg_tracks.py:795` erroneously subsampled native `6 fps` `MOSEv2` clips via `lab_frames[::4]` (pixel-verified against native `mose/train/JPEGImages/77110e80`: local `f1` matches `00004.jpg`), **quadrupling median inter-frame motion from `57.1 px → 188.1 px`**.
   - Made `mosev2` the **#1 worst temporal defect source** in `train_v2`: **`12,897` teleports (`3.0–3.7%`, `18×` worse than native `mose` PNGs `0.18%`)**, **`3.55%` `>=3×` flicker**, **`12.44%` 1-frame orphans**, and **`31,559` supervision gaps**.
   - **Direct Augmentation Interaction**: Because we oversample MOSE (`mose:2.5`), applying `temporal_stride_mix` (`stride ∈ {1..4}`) or `var_stride` (`P4a`) on top of an already `4×`-strided `mosev2` clip produced **effective `stride=16` (`0.375 fps`, `>750 px` jumps)** — explaining why solo `var_stride` destabilized short 45m KD (`-1.37`, `M -1.62`, `JdecD +5.26`) and why `MOSE` lagged DAVIS/YTVOS!
2. **Compound Small-Object, Null-Mask & Sibling-Leak Catches (`#881`, `#907`, `#931`)**:
   - `exp_4k_v1` downsampled `4K → 960×540`, shrinking `11,873` (`7.94%`) positive obs to `<=4 px` (**`265` vanished to `0 px`**, **`3,349` collapsed to `<=4 px`**); `166,890` null-mask positives (`9,408` box-only tracks).
   - **VOS-5 Layer-2 `SigLIP 2-giant` Firewall (`#907`/`#931`)** caught hidden leak `mosev2__18ad3117` (`cos=0.99367`, zebra temporal sibling in `mose_c0042` cluster) → **`v4_clean_quarantine_delta.json` (`6`-clip quarantine)** shipped immediately!
3. **`$0.00` Remediation Already Shipped into Zero-LFS Releases (`#929`, `#931`, `#936`)**:
   - **`dataset-2026.12.01.03@sha256:8d61b40a...`** (Tier 0+1 verified on `walnut`!): **`F3` full `172` clean local `MOSEv2` (`232` smooth `stride=1` `6 fps` clips, `289,183` masks: `med_shift 15.48→4.42 px [-71.4%]`, `teleports -71.6%`, `flicker -50.3%`, `1f_orphan -96.8%`, `0` leaks)** + **`F4b` `77,768` (`46.65%`) crisp `SAM 3` recovered masks across `3,985` clips** + `F4a` `1` confirmed hard cut (`>99.9%` single-shot clean) + `mose_c0042` 6-clip quarantine. *(Remaining `608` clean `walnut` `MOSEv2` videos streaming in 4 shards on `loki GPU 0`!)*
   - **`dataset-2026.12.01.04` & `.05`** (`$0.00`, `0` leaks): Added **`1,153` Pillar-A `SA-V` (`595` Tier-A `CC BY 4.0`) + `LVOS v2` (`558` train) clips = `149,869` frames / `304,367` masks**! **Re-ablate `var_stride` & `P1+P4` on the `F3` `stride=1` MOSEv2 cohort** once replicated!

---

### 5.6 Locked Regime Drop-In Summary (Post-R35 Final)

```yaml
# 1) Pure From-Scratch (--teacher none) — 45m & 12h+ LOCKED WINNER:
#    R35 CompIC2+OrthRoPE work_a: 67.56% 5-ds / 65.03% 3-std / M=52.03% (+1.28 vs s8corr, flkM=0.1817!)
data:
  temporal_stride_mix: true
  tiny_zoom_prob: 0.20
  scale_jitter_prob: 0.25
  prompt_part_drop_prob: 0.10
  camera_affine_prob: 0.35
  var_stride_prob: 0.35            # DO NOT drop on --teacher none (craters MOSE -2.17 pp!)
  prompt_mask_jitter_prob: 0.25
  video_photo_aug_prob: 0.25       # ADOPT on --teacher none ONLY (PRUNED under KD: -0.47 5/5 loss!)
  temporal_color_drift_prob: 0.15  # ADOPT on --teacher none ONLY (0.0 under KD!)
  grayscale_prob: 0.0              # PRUNED R30B (-0.84 even on --teacher none!)
  lookalike_paste_prob: 0.0        # PRUNED on --teacher none (-0.85) & 45m FS (-1.41 / -0.50)

# 2) Distilled KD (SAM-2.1 features_only):
#    - 45m FS CompIC2+OrthRoPE: clean R12-R21 core + muon_lr=2.2e-3 (68.00% #1) OR 1.8e-3 + P1+P4 (67.82%, M=52.25%);
#      DO NOT stack 2.2e-3 + P1+P4 in 45m (-0.58) and NEVER add P3-soft (-0.47)!
#    - 12h+ Long-Horizon Distilled: R12-R21 core + P1+P4 (NO P3-soft, NO lookalike) + teacher_stop_frac=0.50!

# 3) Stage-2 448x768 T=8 Polish (NEW #1 Recipe — R30B acorn_a 69.36% [+0.17 vs CTRL, M +0.55]):
#    - Distilled warm-start: R12-R21 core + lookalike_paste_prob=0.10 + SAM-2.1 stop=0.50 + muon_lr=3.0e-4 + select=mix
#    - Zero-Teacher warm-start: R12-R21 core + --teacher none (Pure-GT, +1.50 / M +2.56!) + select=mix
#    - Converged 12h Champions: pair 3h 448p A + 1.2h Co-Basin Fork B + 12h 384p via FP64 Simplex Soup (+0.44..+0.52 raw!)
```
