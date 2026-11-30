# Gen 10A (`10 × 120.0 s` screen) — independent audit

**Auditor:** `vos-verifier`. CPU only (`CUDA_VISIBLE_DEVICES=""`), read-only on `src/`, `scripts/`, `tests/`.
**Sources:** `results_vos/gen10a_screen/*/{summary.json, metrics.jsonl, stdout.log}` and `gen10a_screen_summary.json`. Extraction script: `audit_gen10a_screen.py` (kept in the auditor's scratch space; it reads only the files above).
**Not audited:** `results_vos/gen10a_screen_aborted_r1_eye_race/` (the run that hit the `#938` race). It is not counted in the leaderboard.

## 1. Verdict

**Integrity: PASS on 10/10 runs.**

- 10,068 total steps. 0 NaN/Inf, 0 `reducer.cpp:337` warnings, 0 OOM, 0 DDP finite-guard trips, 0 tracebacks in any `stdout.log`.
- Timing accounting is consistent: `sum_ratio` ∈ [0.9988, 0.9997], identical 6-phase event counts on every run, `t_ema_ms = 0.000`, `data_ms` p50 0.003–0.004 ms.
- The `#938` fix holds: across all 22 `refresh_freq` transitions there was **no** VRAM step (0 MiB change in the 30 steps after each transition) and no gradient blow-up (max late `grad_norm` 5.24, on `g10a_3`).
- 1 loss spike in the whole screen (`g10a_9`), from the loss-value rule, not a gradient event (§5.3).
- Clip rate 0.16–1.26% on 9 runs, 4.74% on `g10a_3` (§5.4).

**Numbers check.**

- Coordinator table in `#957`: all 50 values (10 runs × steps, Pri EMA, Pri MS-640, Cust MS-640, vLoss) match the summaries to rounding.
- `#955` table: 112 of 120 values match. The 8 that differ are the "Cust comp" column, which used `extra_val_ema_composed_s2l_rz_jf` (no HMM). Those 8 match that key exactly; the HMM key is 0.01–0.02 pp lower.
- Final EMA and Raw J&F in each `summary.json` equal the final `eval` event in `metrics.jsonl` on 10/10 runs.

**Main findings beyond the coordinator's read** (details in §5):

1. The summary's `step_total_ms` p50 hides periodic slow steps. It understates `g10a_6` by 3.9 ms/step (Recycled-Top2 runs an extra no-grad pass on 25% of steps) and `g10a_4` by 1.5 ms. True 512² numbers are in §2.
2. Self-calibration under-booked 3 arms. The C2 step-time estimate was 6–9% too high on `g10a_6`, `g10a_2` and `g10a_9`, so they trained 112.7–114.4 s instead of ~118 s, which is roughly 27–54 fewer steps each.
3. The OKLS `refresh_freq` anneal is keyed on the provisional C1 step total. The 24→32 change fired at 32–38% of the run instead of 40% on 8 runs, and on `g10a_4` it went 24→32→24→32. No harm is visible.
4. SlimB's quality edge over control shrinks as post-processing is added, and it is slightly behind control on Custom. Its clear wins are speed and memory (§4).

## 2. True 512² steady-state step time

Method: the window starts 25 steps after the 512² stage entry and ends at the `[fp8-cd]` step (BF16 cooldown). For each pair of consecutive `metrics.jsonl` rows (logged every 10 steps), TRUE ms/step = Δ`wall_clock_s` / Δstep, which is the mean over those 10 steps. The table reports the median of those 10-step means, and the whole-window mean beside it. The BF16-CD column uses the same method from 10 steps after the CD switch to the end of the run.

| Run | Arm | Steps | 512² window (steps) | **TRUE ms/step** (p50) | Window mean | Summary `step_total` p50 (mixed) | Δ TRUE vs ctrl | `fwd / bwd` p50 | BF16-CD TRUE | 256² / 384² TRUE | VRAM 512² NVFP4 / peak (GB) | Active / JIT (s) | Clips/s (harmonic) |
|---|---|---:|---|---:|---:|---:|---:|---|---:|---|---|---|---:|
| `g10a_0` | Control: Sprint-1 lossless speedups | 1,188 | 503–1070 | **100.83** | 101.39 | 100.27 | — | 35.50 / 64.49 | 126.47 | 79.45 / 88.01 | 31.95 / 36.25 | 118.4 / 76.0 | 321.0 |
| `g10a_1` | K=3 shared trunk, natural siblings | 937 | 441–844 | **139.19** | 139.27 | 138.64 | +38.36 | 47.33 / 91.34 | 167.28 | 87.10 / 101.58 | 42.39 / 47.82 | 117.2 / 245.6 | 255.9 |
| `g10a_2` | K=3 + B1 multi-object paste 0.45 | 899 | 453–810 | **139.30** | 139.49 | 138.64 | +38.47 | 47.38 / 91.48 | 167.42 | 86.91 / 101.23 | 42.39 / 47.82 | 114.4 / 46.3 | 251.5 |
| `g10a_3` | IC2 + K=3 + paste 0.35 | 801 | 395–721 | **159.05** | 159.15 | 158.33 | +58.22 | 56.99 / 101.50 | 186.77 | 94.47 / 110.19 | 47.21 / 52.64 | 117.0 / 151.2 | 219.1 |
| `g10a_4` | DiscMF + ObjPtr + MemQuality | 1,062 | 415–956 | **110.01** | 110.99 | 108.47 | +9.18 | 36.91 / 71.66 | 130.52 | 95.85 / 105.98 | 32.33 / 36.64 | 119.4 / 139.8 | 284.6 |
| `g10a_5` | S8-RecMem | 1,110 | 493–999 | **107.32** | 107.69 | 106.52 | +6.49 | 37.62 / 68.69 | 132.32 | 82.50 / 91.53 | 32.99 / 37.30 | 117.9 / 126.3 | 301.2 |
| `g10a_6` | ClosedLoop + AsymKV-v2 + Recycled-Top2 | 1,087 | 507–979 | **106.25** | 106.40 | 102.31 | +5.42 | 35.92 / 65.99 | 131.67 | 79.95 / 93.58 | 32.98 / 37.01 | 112.7 / 83.9 | 308.6 |
| `g10a_7` | SlimB + Gluon w1 fwd + h_pre FP8 | 1,221 | 533–1099 | **97.63** | 98.53 | 97.06 | -3.20 | 35.09 / 61.64 | 123.64 | 76.02 / 85.58 | 31.02 / 35.81 | 117.9 / 91.8 | 331.4 |
| `g10a_8` | Stage-4 T=16 (v10_t16_longsav) + 5% BF16 CD | 1,115 | 329–939 | **101.11** (T=16 stage: 130.5 mixed; C3 `ms_s4=192.0` / `ms_t8=101.4`) | 101.47 | 100.59 | +0.28 | 35.48 / 64.38 | 272.69 (BF16 + T=16 mix) | 79.79 / 88.88 | 31.95 / 63.77 | 119.1 / 78.4 | 299.5 |
| `g10a_9` | G10 Apex K=3 preview | 648 | 313–584 | **189.34** | 189.73 | 188.63 | +88.51 | 68.19 / 120.58 | 216.02 | 133.29 / 150.16 | 53.53 / 58.68 | 113.3 / 309.9 | 182.9 |

Notes:

- **Only SlimB is faster than control:** 97.63 vs 100.83 ms (-3.20 ms), with -0.93 GB at 512² NVFP4 and -0.44 GB peak.
- **Where the summary p50 misleads:** on `g10a_6` it reads 102.31 ms, but the true cost is 106.25 ms. Recycled-Top2 adds a no-grad pass on 1 in 4 steps, and a median skips those steps. On `g10a_4` the gap is 1.5 ms. On the other 8 runs the summary p50 is within 0.8 ms of the true number. Steps per budget follow the mean, not the median.
- **K=3 cost:** 139.2 ms/step at 512² (+38% vs control) for 3× the object-frames, so about 2.17× object-frames per second. IC2 + K=3 costs 159.1 ms, and Apex K=3 costs 189.3 ms.
- **`g10a_8`:** the T=8 512² part runs at control speed. Stage 4 mixes T=16 steps (192.0 ms) with 65% interleaved T=8 steps (101.4 ms), which averages ~130 ms, and peak memory reaches 63.8 GB.
- The `#955` "p50 ms" column is the summary p50, so its `g10a_6` value (102.3) carries the same 3.9 ms understatement.

## 3. Quality (sorted by Primary MS-640 `hmm_v2`)

Primary = locked `val_videos.json` (598 clips). Custom = `custom_val_videos.json` (1,285 clips, 26 domains; `M23` = macro over the 23 domains with ≥2 clips). EMA columns use the best EMA/SWA shadow. "LegComp" = SAM2Long + ROI-Zoom + HMM. "LegTTA" adds H-flip TTA. "Ev3" = `Eval-v3`. "MS-640 v2" = `eval_v3_ms640_hmm_v2`. "Cust MS-640" = `ms640_tta_composed`.

| Rank | Run | K | Pri EMA (Raw) | `J / F` | Pri LegComp / LegTTA | Pri Ev3Comp / Ev3TTA | **Pri MS-640 v2** (std) | EMA `D / S / L` | `reappear_J` EMA (raw) | vLoss | Shadow soup | Cust EMA (`M23`) | Cust LegTTA / Ev3TTA | **Cust MS-640** (std) | Clip % | Spikes | Max late `gnorm` |
|---:|---|---:|---|---|---|---|---|---|---|---:|---|---|---|---|---:|---:|---:|
| 1 | `g10a_0` | 1 | 49.91 (49.94) | 46.70 / 53.12 | 52.27 / 52.80 | 52.56 / 53.17 | **53.77** (53.71) | 62.54 / 45.58 / 41.60 | 27.85 (28.01) | 1.4329 | 49.95 | 72.16 (73.93) | 74.94 / 74.74 | **75.33** (75.32) | 0.17 | 0 | 2.71 |
| 2 | `g10a_7` | 1 | 50.46 (50.15) | 47.30 / 53.61 | 52.51 / 53.01 | 53.00 / 53.32 | **53.71** (53.63) | 61.63 / 46.33 / 43.42 | 28.25 (28.24) | 1.4071 | 50.42 | 72.22 (73.46) | 74.78 / 74.58 | **75.24** (75.23) | 0.16 | 0 | 2.91 |
| 3 | `g10a_8` | 1 | 49.62 (49.29) | 46.66 / 52.58 | 52.16 / 52.97 | 52.77 / 53.38 | **53.48** (53.38) | 61.67 / 44.88 / 42.31 | 28.38 (28.79) | 1.4204 | 49.53 | 71.70 (73.17) | 74.79 / 74.35 | **74.37** (74.35) | 1.26 | 0 | 3.59 |
| 4 | `g10a_4` | 1 | 49.08 (49.00) | 46.12 / 52.05 | 51.79 / 52.33 | 52.33 / 52.72 | **53.11** (53.04) | 60.88 / 44.39 / 41.99 | 27.75 (26.83) | 1.4420 | 49.03 | 70.79 (72.74) | 74.55 / 74.39 | **74.22** (74.22) | 0.28 | 0 | 3.29 |
| 5 | `g10a_6` | 1 | 49.18 (49.07) | 46.16 / 52.20 | 51.23 / 52.28 | 51.57 / 52.31 | **53.04** (52.84) | 61.05 / 45.52 / 40.96 | 27.00 (27.06) | 1.4281 | 49.17 | 71.25 (73.68) | 74.64 / 74.26 | **74.81** (74.80) | 0.18 | 0 | 2.98 |
| 6 | `g10a_5` | 1 | 49.03 (48.95) | 46.04 / 52.02 | 51.48 / 52.43 | 51.73 / 52.42 | **52.44** (52.49) | 60.70 / 44.71 / 41.67 | 26.68 (26.37) | 1.4329 | 49.04 | 71.11 (73.60) | 74.19 / 73.93 | **74.60** (74.60) | 0.18 | 0 | 3.03 |
| 7 | `g10a_2` | 3 | 47.98 (48.01) | 44.49 / 51.46 | 50.52 / 51.17 | 51.05 / 51.71 | **52.11** (51.80) | 60.42 / 42.02 / 41.50 | 28.61 (28.58) | 1.4490 | 47.94 | 71.03 (73.14) | 73.77 / 73.71 | **74.11** (74.10) | 0.56 | 0 | 4.82 |
| 8 | `g10a_1` | 3 | 47.94 (47.96) | 44.67 / 51.21 | 50.00 / 51.00 | 50.97 / 51.70 | **51.95** (51.46) | 60.46 / 41.98 / 41.37 | 27.71 (27.73) | 1.4420 | 47.93 | 70.62 (73.05) | 73.59 / 73.47 | **73.73** (73.64) | 0.32 | 0 | 4.13 |
| 9 | `g10a_3` | 3 | 48.35 (48.41) | 45.16 / 51.54 | 49.95 / 50.89 | 50.63 / 51.47 | **51.74** (51.69) | 60.82 / 42.91 / 41.32 | 27.92 (27.97) | 1.4528 | 48.38 | 70.29 (72.94) | 73.46 / 72.93 | **73.44** (73.44) | 4.74 | 0 | 5.24 |
| 10 | `g10a_9` | 3 | 47.01 (47.08) | 43.85 / 50.17 | 48.83 / 49.42 | 48.60 / 49.34 | **49.73** (49.81) | 57.94 / 42.50 / 40.59 | 26.27 (26.47) | 1.4519 | 46.97 | 68.27 (71.31) | 72.71 / 72.32 | **73.01** (73.00) | 0.46 | 1 | 4.27 |

## 4. Single-factor deltas vs `g10a_0`

| Arm | Variable vs `g10a_0` | Δ Steps | Δ TRUE ms | Δ Pri EMA | Δ Pri Ev3TTA | **Δ Pri MS-640** | Δ `reappear_J` | Δ Cust `M23` | **Δ Cust MS-640** | Δ vLoss |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `g10a_7` | SlimB + Gluon w1 fwd + h_pre FP8 | +33 | -3.20 | +0.55 | +0.15 | **-0.06** | +0.40 | -0.47 | **-0.09** | -0.0258 |
| `g10a_8` | Stage-4 T=16 (v10_t16_longsav) + 5% BF16 CD | -73 | +0.28 | -0.29 | +0.21 | **-0.29** | +0.53 | -0.76 | **-0.96** | -0.0125 |
| `g10a_4` | DiscMF + ObjPtr + MemQuality | -126 | +9.18 | -0.83 | -0.45 | **-0.66** | -0.10 | -1.19 | **-1.11** | +0.0091 |
| `g10a_6` | ClosedLoop + AsymKV-v2 + Recycled-Top2 | -101 | +5.42 | -0.73 | -0.86 | **-0.73** | -0.85 | -0.25 | **-0.52** | -0.0048 |
| `g10a_5` | S8-RecMem | -78 | +6.49 | -0.88 | -0.75 | **-1.33** | -1.17 | -0.33 | **-0.73** | +0.0000 |
| `g10a_2` | K=3 + B1 multi-object paste 0.45 | -289 | +38.47 | -1.93 | -1.46 | **-1.66** | +0.76 | -0.79 | **-1.22** | +0.0161 |
| `g10a_1` | K=3 shared trunk, natural siblings | -251 | +38.36 | -1.97 | -1.47 | **-1.82** | -0.14 | -0.88 | **-1.60** | +0.0091 |
| `g10a_3` | IC2 + K=3 + paste 0.35 | -387 | +58.22 | -1.56 | -1.70 | **-2.03** | +0.07 | -0.99 | **-1.89** | +0.0199 |
| `g10a_9` | G10 Apex K=3 preview | -540 | +88.51 | -2.90 | -3.83 | **-4.04** | -1.58 | -2.62 | **-2.32** | +0.0190 |

How to read this:

- **SlimB (`g10a_7`)** gains the most on the raw model: Pri EMA +0.55, best vLoss (1.4071 vs 1.4329), best SA-V and LVOS EMA (46.33 / 43.42). The gap closes as post-processing is added: LegTTA +0.21, Ev3TTA +0.15, MS-640 -0.06. On Custom it ties on EMA (+0.06) but trails on `M23` (-0.47) and on Cust LegTTA, Ev3TTA and MS-640 (−0.09 to −0.16). This screen has no seed replicate, so gaps of a few tenths of a pp cannot be separated from noise. The defensible statement is: SlimB is faster (+33 steps) and lighter (−0.9 GB at 512² NVFP4, −0.4 GB peak), with quality no worse than control. That supports making it the Gen 10B base, which matches the coordinator's call.
- **`g10a_8` (T=16 + 5% CD)** has the best Primary Ev3TTA (53.38) and the best `reappear_J` among K=1 arms (28.38), but it loses -0.96 on Custom MS-640 and -0.76 on `M23`, and peaks at +27.5 GB.
- **K=3 arms** lose 1.7–4.0 pp on Primary MS-640. They ran with fewer steps (−251 to −540) and **without `corr_aux`** (§5.5), so this screen cannot tell step starvation and missing supervision apart from real interference. Two K=3 signals still show up: paste (`g10a_2` vs `g10a_1`, both K=3) gives +0.16 Pri MS-640, +0.38 Cust MS-640 and +0.90 `reappear_J`, despite 38 fewer steps. And `g10a_2` has the highest `reappear_J` of the screen (28.61).
- **`g10a_4/5/6`** each trail control by 0.7–1.3 pp on Primary MS-640 at 78–126 fewer steps. `g10a_6` lost about half of its step deficit to calibration (§5.2).

**Compared with Gen 9A (120 s).** Two things changed at once: data (`v8_clean` → `v9_sav_long_balanced_v2`) and the lossless speed sprint. So these are context, not single-factor results.

- New 120 s highs: Pri EMA 50.46 (`g10a_7`; was 49.10, `g9a_1`), Pri Ev3TTA 53.38 (`g10a_8`; was 53.12), Pri MS-640 53.77 (`g10a_0`; only earlier 120 s value was 50.78 on `g9a_9`), vLoss 1.4071 (was 1.4287), Cust EMA 72.22 (was 71.75).
- Not new highs: Cust `M23` best is 73.93 (was 74.06, `g9a_8`), and Cust LegTTA best is 74.94 (was 76.42, `g9a_8`). In Gen 9A the v9 data arm also cost Custom (`g9a_4`).

## 5. Findings

### 5.1 Summary p50 vs true step time

See §2. For any arm with periodic extra work, use the window mean or the median of 10-step means, not the summary p50. Those arms are Recycled-Top2, the ObjPtr/DiscMF path, and Stage-4 interleave.

### 5.2 Self-calibration under-booked 3 arms

| Run | C1 total | C2 step | C2 `ms_final` | TRUE 512² ms | C2 error | Locked steps | Active (s) | Est. steps lost vs ctrl's 118.4 s (negative = gained) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `g10a_0` | 956 | 494 | 101.2 | 100.83 | +0.4% | 1,188 | 118.4 | — |
| `g10a_1` | 832 | 432 | 139.3 | 139.19 | +0.1% | 937 | 117.2 | +9 |
| `g10a_2` | 855 | 444 | 149.8 | 139.30 | +7.5% | 899 | 114.4 | +29 |
| `g10a_3` | 741 | 386 | 159.5 | 159.05 | +0.3% | 801 | 117.0 | +9 |
| `g10a_4` | 781 | 406 | 108.0 | 110.01 | -1.8% | 1,062 | 119.4 | -9 |
| `g10a_5` | 935 | 484 | 107.9 | 107.32 | +0.5% | 1,110 | 117.9 | +5 |
| `g10a_6` | 964 | 498 | 115.4 | 106.25 | +8.6% | 1,087 | 112.7 | +54 |
| `g10a_7` | 1,016 | 524 | 99.1 | 97.63 | +1.5% | 1,221 | 117.9 | +5 |
| `g10a_8` | 868 | 320 | 101.3 | 101.11 | +0.2% | 1,126 | 119.1 | -7 |
| `g10a_9` | 576 | 304 | 200.9 | 189.34 | +6.1% | 648 | 113.3 | +27 |

- C2 sets the final step count from `steady_ms_for_key(..., window=10)` at `src/second_opt/vos/train_vos.py:9609`. It runs about 16 steps after the 512² stage entry, so its 10-step median can still include post-compile warm-up steps.
- On `g10a_6`, `g10a_2` and `g10a_9` the estimate was 6.1–8.6% high. Those runs stopped at 112.7–114.4 s of active time while control used 118.4 s.
- `g10a_4` went the other way: a 2% low estimate, 119.4 s active.
- Effect: a 3–5% step handicap on those three arms. It matters most for `g10a_6`, whose −101 step gap to control is about half calibration.
- Options for the owner: measure C2 later in the stage, or add a C3-style re-lock after ~100 steps at 512² for every run, as Stage-4 runs already do.

### 5.3 The one loss spike (`g10a_9`)

- `loss_spike_count = 1` comes from the rule at `train_vos.py:8588`: a step counts as a spike when step > 20 and loss > max(1.6 × EMA, EMA + 0.5).
- `metrics.jsonl` logs every 10 steps, so the exact step is not recorded. The largest logged jumps are at steps 430, 540 and 570 (for example 1.36 → 2.18). Grad norm stayed ≤ 3.0 at those rows, max late `grad_norm` was 4.27, and the clip rate was 0.46%.
- This is a loss-value outlier, consistent with batch-to-batch variance in the K=3 loss (the number of active objects changes per clip). It is not a gradient event. The same rule counted 0 on the other three K=3 arms.

### 5.4 Clip rate on IC2 + K=3

`g10a_3` clipped 4.74% of steps, which is 28× control (0.17%). The plain K=3 arms clipped 0.32–0.56%. Its max late `grad_norm` was 5.24, the highest of the screen. This agrees with `#956`: the extra clipping comes from IC2's 2-pass gradients stacked on the K=3 loss, so `--zclip-max-norm 7.5` should apply to IC2+K=3 arms only.

### 5.5 K=3 ran without `corr_aux`

The `(not use_mo_step)` guards at `train_vos.py:9232, 9246, 9248, 9250, 9260, 9296` turn `corr_aux` off for K=3. The loss backend was `multi_obj_q4` on `g10a_1/2/3/9` and `compilable` on the K=1 arms. Any K=3 conclusion from this screen carries that confound.

### 5.6 `refresh_freq` anneal uses the provisional step total

| Run | `refresh_freq` transitions (step → rf, share of final run) |
|---|---|
| `g10a_0` | st 384→32 (32%), st 833→48 (70%) |
| `g10a_1` | st 334→32 (36%), st 657→48 (70%) |
| `g10a_2` | st 343→32 (38%), st 631→48 (70%) |
| `g10a_3` | st 298→32 (37%), st 562→48 (70%) |
| `g10a_4` | st 314→32 (30%), st 407→24 (38%), st 426→32 (40%), st 745→48 (70%) |
| `g10a_5` | st 375→32 (34%), st 778→48 (70%) |
| `g10a_6` | st 387→32 (36%), st 762→48 (70%) |
| `g10a_7` | st 408→32 (33%), st 856→48 (70%) |
| `g10a_8` | st 452→32 (41%), st 790→48 (71%) |
| `g10a_9` | st 232→32 (36%), st 455→48 (70%) |

- `progress` comes from the C1 provisional total until C2 re-locks the step count, and the anneal at `train_vos.py:9054–9061` reads it directly. As a result, the 24→32 change (specified at 40%) fired at 32–38% of the final run on 8 of 10 runs. On `g10a_8`, C2 ran before 40%, so the change landed at 41%.
- On `g10a_4`, C2 raised the total from 781 to 1,062, so the rate went 24→32 (st 314), back to 24 (st 407), to 32 (st 426), then to 48 (st 745).
- All 32→48 changes fired after C2, at the intended 70%.
- No harm is visible: 0 MiB VRAM change at every transition and max late `grad_norm` 3.29 on `g10a_4`. For 600 s runs, the owner may want the anneal to start only after C2, or to never lower `refresh_freq`.

### 5.7 Peak-VRAM rows are read at flush time

In `metrics.jsonl`, the jump to the BF16-CD memory level shows up 0–32 steps before the `[fp8-cd]` step. The rows are written in batches, so the peak is sampled when a batch is flushed. This is cosmetic, but it is why §2 reads the NVFP4 level just after 512² entry instead of taking the window maximum.

## 6. Integrity and configuration

- **Manifests:** all 15 manifest sidecars match on disk, including the 11 locked ones: `val_videos` `4484cfb5c484cb17`, `custom_val_videos` `239345defbce4304`, `test_videos` `8d6c22124cd8d2ee`, `v8_clean` `0c18bab4c1898c21`, `v9_mevis_lvis_longsav` `63eb2c93385f3b1e`, `v10_t16_longsav` `73a53311add43f1b`.
- **Embedded SHAs:** all 10 summaries embed val `4484cfb5c484cb17`, custom `239345defbce4304` and train `63eb2c93385f3b1e`. `g10a_8` also used `train_manifest_v10_t16_longsav.json`, certified in `#908`.
- **`results/` + `results_d4096/`:** 468 files, `sha256sum` tree digest `baa36e8cd79466a7710b5298b866c6c360cff502b1713737a77e4466f6a79744`. Unchanged.
- **Same on all 10 runs:**
  - 48 2D matrices, 6 per rank, cubic and numel sharding imbalance 1.0000.
  - `NCCL_NVLS_ENABLE=0`, world size 8.
  - `A5-cpp` DDP hook, `G9-S3c` background refresh, Triton GPU aug and `okls_rf_anneal 0.0:24,0.40:32,0.70:48` all active.
- **Params (M):** `g10a_0` 398.57, `g10a_1` 398.95, `g10a_2` 398.95, `g10a_3` 399.26, `g10a_4` 400.98, `g10a_5` 398.97, `g10a_6` 399.38, `g10a_7` 398.45, `g10a_8` 398.57, `g10a_9` 404.45.
- **GPUs** were idle (0 MiB) when this audit ran. The audit itself used no GPU.
