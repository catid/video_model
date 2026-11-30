# Gen 10B (`8 × 600.0 s` Mega-Showdown) — Independent Audit

**Auditor:** `vos-verifier`. CPU-only (`CUDA_VISIBLE_DEVICES=""`), strictly read-only on `src/`, `scripts/`, `tests/`, `data/`, `results/`, and `results_d4096/`.
**Sources:** `results_vos/gen10b_full/*/{summary.json, metrics.jsonl, stdout.log, checkpoint.pt, fork_step*}` and `results_vos/gen10b_full/gen10b_full_summary.json`. Extraction script: `audit_gen10b_full.py` (in auditor scratch).
**Cohort note:** Gen 10B is the **first full `600.0 s` campaign trained exclusively on leak-purged `*_noleak` manifests** (`train_manifest_v9_noleak.json`, `train_manifest_v8_noleak.json`, `train_manifest_v10_t16_noleak.json`; `241` quarantine recording keys / `818` v9 clips, `807` v8 clips, `140` v10 T=16 clips removed) and evaluated with strict **`roi_zoom_mode="causal_chunked"`** (`Eval-v3 + MS-640` headline). Direct comparisons against pre-Gen-10B runs (`Gen 1–Gen 10A`, which trained before the `#1024`/`#1050` cross-dataset pixel-dedup purge) should account for the removed Primary LVOS (`33` train keys → `19` val videos) and Custom Val (`38` train keys) overlaps.

---

## 1. Verdict

**Integrity: PASS on 8/8 runs (`44,471` total steps).**

- **Zero failures:** `0` NaN/Inf, `0` `reducer.cpp:337` warnings, `0` OOM, `0` DDP finite-guard trips, `0` recompiles, `0` tracebacks, `0` late `grad_norm > 15` (`max_late_gnorm` `7.51–8.44` across all 8 arms).
- **Timing accounting:** `sum_ratio ∈ [0.99923, 0.99945]` (all `<= 1.05`), identical 6-phase CUDA-event counts on `8/8` runs, `t_ema_ms = 0.000` max, `data_ms` p50 `= 0.003 ms`.
- **Monotone `okls_rf` anneal (`#982` fix):** Strictly monotone `24 → 32 → 48` on `8/8` runs (`0` downward bounces, unlike Gen 10A `g10a_4`), with **`0.0 MB` peak-VRAM jump** across all `16/16` transitions (`rf=24→32` and `rf=32→48`).
- **Clip rates & loss spikes:** `clip% ∈ [0.59%, 0.97%]` across all 8 arms — **every arm `< 1.0%`**, including `g10b_8` (`K=3` + restored `corr_aux` + FiLM `p_mid` + conditioned `aux_heads` at `0.59%` under the Gate advisory `zclip_max_norm=7.5`, down from `11.07%` at `5.0`). Total `16` loss spikes across `44,471` steps (`0–2` on `K=1` arms, `7` on `K=3` `g10b_8`), all from the batch-variance loss-value rule (`train_vos.py` `> max(1.6×EMA, EMA+0.5)`), not gradient explosions (§5.3).
- **Artifacts (`8/8` checkpoints + `2/2` 55% forks):** Every `checkpoint.pt` (`2.969–2.987 GB`) and both 55% forks (`g10b_1/fork_step3323` `17.89 GB`, `g10b_2/fork_step3144` `17.92 GB`, including all `8/8` `rank0..7.pt` shards) load cleanly with `weights_only=True`, have **`0` `_orig_mod.`/`module.` wrapper keys**, and **`0` non-finite parameters** in both `model_state_dict` and `ema_state_dict` (§6).
- **Clean manifests & immutability:** `18/18` manifest `.sha256` sidecars `OK`, `audit_data_overlap.py check` **3/3 PASS (`exit 0`)**, all `8/8` summaries embed exact `*_noleak` + frozen `val_videos` (`4484cfb5c484cb17`) + `custom_val_videos` (`239345defbce4304`) SHAs, and `results/` + `results_d4096/` (`468` files) SHA-256 digest `baa36e8cd79466a7710b5298b866c6c360cff502b1713737a77e4466f6a79744` is bit-for-bit unchanged.

**Numbers cross-check vs `#1079`:**
- All **128/128 non-timing values** (`8` runs × `16` fields: steps, active, JIT, peak VRAM, clip%, spikes, Pri EMA, DAVIS/SA-V/LVOS, Ev3TTA, MS-640 `hmm_v2`/`std`, Cust EMA/Ev3TTA/MS-640) match raw `summary.json` to rounding (`0` discrepancies).
- Final EMA and Raw `J&F` in `summary.json` match the final `eval` and `extra_eval` rows in `metrics.jsonl` on **8/8** runs.
- The `#1079` `512² ms` column tracks `summary_step_p50` (within `0.1–1.1 ms`) and therefore **understates `g10b_6` (Recycled-Top2) by `-4.3 ms`** (`99.4 ms` reported vs **`103.72 ms` TRUE `512²` p50** / `104.37 ms` clean mean) and `g10b_7` (DiscMF) by `-1.3 ms` (`110.6` vs `111.87 ms`). True `512²` numbers are in §2.

**Key findings beyond `#1079` (details in §5):**
1. **New all-time Primary records on leak-purged data:** `g10b_4_slimb_s8win2_ring_v9` set a new all-time **Primary `MS-640 hmm_v2 = 62.91%`** (`+0.47 pp` over Gen 9B `g9b_2` `62.44%`, with `59.13%` SA-V MS-640) — **despite losing ~293 steps (`-29.6 s`) to C2 over-estimation**! `g10b_2_slimb_ic2_v9_flagship` set new all-time highs in **Primary Base EMA (`58.58%`)**, **Shadow Soup (`58.61%`)**, **Occ@50 (`59.62%`)**, **`vLoss` (`1.1837`)**, and **`reappear_J` EMA (`39.10%`)**, plus `#1` clean Custom (`78.50%` EMA / `80.55%` MS-640 v2 / `80.68%` comp). `g10b_8` (`K=3` + restored `corr_aux`) set a new all-time **DAVIS17 EMA (`71.62%`)**.
2. **C2 still under-booked `g10b_4` (`568.4 s`, `-29.6 s`) and `g10b_6` (`573.2 s`, `-24.8 s`):** Even with `#982`'s `check2_offset_steps=30`, post-switch settle / autotune bursts persisted through `s512 + 27..30`, inflating C2 by `+8.7%` on `g10b_4` (`109.9` vs `101.07 ms`) and `+7.7%` on `g10b_6` (`111.7` vs `103.72 ms`) (§5.1).
3. **`g10b_7` `K=1` Term-4 `MemQualityHead` worked cleanly (`mem_qual_gate = +0.1555 > 0`),** but DiscMF+ObjPtr+MemQual still costs `+14.0 ms/step` (`-805` steps vs `g10b_1`) and trails control by `-1.49 pp` Pri MS-640 (`60.83%`).

---

## 2. True `512²` Steady-State Step Time & Timing Audit

Method: window starts `25` steps after `512²` stage entry and ends at `[fp8-cd]` (or `512×16` entry on `g10b_5`). Each 10-step `metrics.jsonl` interval yields `TRUE ms/step = Δwall_clock_s / Δstep`. Below reports the median (`TRUE p50`), outlier-rejected clean mean (`<= 1.15× p50`, excluding isolated compile/fork intervals), raw window mean, and `summary_step_p50` (mixed stages).

| Run | Arm | Steps (`Frames`) | `512²` window | **TRUE `512²` p50** | Clean mean (raw) | Summary `p50` (mixed) | Δ TRUE vs `g10b_1` | `fwd / bwd` `512²` p50 | BF16-CD TRUE | `256² / 384²` TRUE p50 | VRAM NVFP4 / Peak (GB) | Active / JIT (s) | Harmonic clips/s | `sum_ratio` |
|---|---|---:|---|---:|---:|---:|---:|---|---:|---|---|---|---:|---:|
| `g10b_1` | SlimB v9 flagship (ctrl) | **6,041** (`1.55M`) | 2460–5430 | **97.89** | 98.62 (106.72) | 96.71 | — | 35.00 / 61.43 | 122.24 | 78.33 / 92.11 | 31.02 / 36.43 | 589.6 / 221.4 | **327.9** | 0.99942 |
| `g10b_2` | SlimB + FastIC2 (v9) | 5,715 (`1.46M`) | 2340–5140 | **104.31** | 105.39 (107.25) | 103.73 | +6.42 | 38.30 / 65.20 | 129.26 | 83.20 / 95.86 | 32.66 / 37.02 | 598.7 / 92.2 | 305.5 | 0.99931 |
| `g10b_3` | SlimB + FastIC2 (`v8_noleak`) | 5,771 (`1.48M`) | 2340–5190 | **104.39** | 105.47 (105.47) | 103.69 | +6.50 | 38.32 / 65.34 | 129.18 | 81.93 / 93.92 | 32.67 / 37.78 | 592.2 / 51.0 | 311.8 | 0.99929 |
| `g10b_4` | SlimB + S8Win2 + RingProto | 5,693 (`1.46M`) | 2390–5120 | **101.07** | 101.84 (101.90) | 100.11 | +3.18 | 36.43 / 63.56 | 125.58 | 80.58 / 92.36 | 31.66 / 36.03 | 568.4 / 74.1 | 320.5 | 0.99923 |
| `g10b_5` | SlimB + Stage-4 T=16 + 5% CD | 5,767 (`1.56M`) | 1610–4790 | **97.22** *(S4 T=16 mix: 128.41 p50; C3 `ms_s4=186.8`/`ms_t8=97.7`)* | 98.68 (100.52) | 96.84 | **-0.67** | 35.02 / 61.37 | 165.17 *(T=16 mix)* | 77.65 / 88.27 | 31.02 / **62.00** | 601.9 / 115.5 | 306.6 | 0.99935 |
| `g10b_6` | SlimB + ClosedLoop + FGKV | 5,484 (`1.40M`) | 2470–4930 | **103.72** | 104.37 (104.44) | 99.41 | +5.83 | 35.39 / 63.48 | 127.12 | 79.75 / 97.25 | 31.68 / 36.72 | 573.2 / 74.7 | 306.2 | 0.99925 |
| `g10b_7` | SlimB + DiscMF + ObjPtr + MQ | 5,236 (`1.34M`) | 2120–4710 | **111.87** | 112.79 (112.93) | 109.46 | +13.98 | 36.70 / 73.62 | 126.29 | 94.75 / 106.30 | 31.43 / 36.42 | 581.7 / 80.3 | 288.0 | 0.99937 |
| `g10b_8` | SlimB + MO-IDBank K=3 + `corr_aux` | 4,764 (`1.22M`) | 2130–4280 | **133.99** | 134.30 (138.54) | 133.39 | +36.10 | 46.40 / 87.11 | 160.97 | 94.27 / 108.54 | 40.07 / 45.60 | 594.4 / 187.8 | 256.5 | 0.99945 |

Notes:
- **SlimB `512²` speed:** `g10b_1` (`97.89 ms`) and `g10b_5` `T=8` (`97.22 ms`) hold sub-`98 ms` at `31.02 GB` NVFP4 (`36.0–36.4 GB` peak), matching Gen 10A `g10a_7` (`97.63 ms`) even with all CroissAttn NVFP4 ceil+col-SR (`+0.23 ms`), S15 `dS` ring (`+0.06 ms`), and OKLS finite guard fixes enabled!
- **`g10b_8` (`SlimB K=3` + restored `corr_aux`):** `133.99 ms` TRUE `512²` (`-5.3 ms` faster than non-SlimB `g10a_2` `139.30 ms` while adding full `corr_aux` + FiLM `p_mid` + conditioned `aux_heads`!), delivering `2.19×` object-frames/sec vs `g10b_1` at `45.60 GB` peak VRAM.
- **Hidden periodic cost on `g10b_6`:** Summary `p50` (`99.41 ms`) skips Recycled-Top2's 1-in-4 extra no-grad pass (`-4.31 ms` below `103.72 ms` TRUE `512²` p50).

---

## 3. Quality Results (Sorted by Primary `MS-640 hmm_v2 J&F`)

Primary = frozen `val_videos.json` (`598` clips, `4484cfb5c484cb17`). Custom = frozen `custom_val_videos.json` (`1,285` clips, `26` domains, `239345defbce4304`; `M23` = macro over the `23` multi-clip domains; `DT` = DanceTrack). `MS-640 v2` = `eval_v3_ms640_hmm_v2_jf`; `Cust MS-640` = `extra_val_ema_eval_v3_ms640_hmm_v2_jf` (`comp` = `ms640_tta_composed_jf`).

| Rank | Run | K | Pri EMA (Raw) | `J / F` | Occ@50 | Shadow Soup | Pri LegTTA / Ev3TTA | **Pri MS-640 v2** (`std`) | EMA `D / S / L` | MS-640 `D / S / L` | `reapp_J` EMA (`MS-640`) | `vLoss` | Cust EMA (`M23`, `DT`) | Cust LegTTA / Ev3TTA | **Cust MS-640 v2** (`comp`) | Clip % | Spikes | Max late `gn` |
|---:|---|---:|---|---|---:|---:|---|---|---|---|---|---:|---|---|---|---:|---:|---:|
| **1** | **`g10b_4_slimb_s8win2_ring_v9`** | 1 | 58.37 (58.35) | 54.82 / 61.92 | 59.39 | 58.31 | **61.97** / 62.17 | **62.91** (62.64) | 71.18 / 52.38 / 51.54 | 75.15 / **59.13** / 54.44 | 37.82 (38.95) | 1.2200 | 78.18 (78.99, **54.80**) | 80.73 / 80.17 | 80.01 (80.05) | 0.79 | 1 | 7.62 |
| **2** | `g10b_3_slimb_ic2_v8_clean` | 1 | 58.35 (58.04) | 54.90 / 61.79 | 59.37 | 58.27 | 61.62 / 62.10 | **62.76** (**62.80**) | 70.85 / 51.32 / **52.87** | **75.66** / 57.19 / **55.44** | 38.23 (**38.98**) | 1.2038 | 78.47 (**79.36**, 54.12) | **81.38** / 80.53 | 80.00 (80.07) | 0.97 | 2 | 7.93 |
| **3** | **`g10b_2_slimb_ic2_v9_flagship`** | 1 | **58.58** (**58.54**) | **55.10 / 62.06** | **59.62** | **58.61** | 61.62 / **62.18** | **62.75** (62.65) | 70.66 / 52.32 / 52.77 | 75.08 / 58.19 / 55.00 | **39.10** (37.09) | **1.1837** | **78.50** (79.35, 53.35) | 81.00 / 80.31 | **80.55** (**80.68**) | 0.79 | 2 | 8.25 |
| **4** | `g10b_1_slimb_v9_flagship` | 1 | 58.27 (58.12) | 54.82 / 61.72 | 59.34 | 58.21 | 61.29 / 61.93 | **62.32** (62.39) | 70.33 / **52.56** / 51.91 | 74.19 / 58.55 / 54.22 | 36.97 (37.32) | 1.2210 | 77.55 (78.98, 54.78) | 81.05 / 79.85 | 80.07 (80.15) | 0.79 | 1 | 7.68 |
| **5** | **`g10b_8_mo_idbank_k3_corr_aux_v9`** | 3 | 58.19 (58.00) | 54.60 / 61.78 | 59.22 | 58.14 | 61.27 / 61.64 | **62.07** (62.07) | **71.62** / 51.12 / 51.82 | 74.99 / 57.61 / 53.61 | 36.87 (37.16) | 1.2219 | 77.17 (78.80, 53.93) | 80.54 / 80.47 | **80.41** (80.46) | **0.59** | 7 | 8.44 |
| **6** | `g10b_5_slimb_v10_t16_cd5` | 1 | 57.90 (57.96) | 54.40 / 61.39 | 58.79 | 57.91 | 60.84 / 61.62 | **62.05** (62.30) | 69.92 / 51.69 / 52.08 | 73.67 / 57.68 / 54.79 | 37.43 (38.83) | 1.2191 | 77.21 (78.89, 53.56) | 80.52 / 79.76 | 79.45 (79.50) | 0.71 | **0** | 7.94 |
| **7** | `g10b_6_slimb_closedloop_fgkv` | 1 | 57.39 (57.11) | 54.03 / 60.75 | 58.51 | 57.30 | 60.46 / 61.15 | **61.88** (61.61) | 70.17 / 51.04 / 50.97 | 74.67 / 57.46 / 53.50 | 37.73 (38.12) | 1.2210 | 77.25 (79.00, 53.95) | 80.72 / **80.54** | 79.70 (79.83) | 0.66 | 1 | 7.51 |
| **8** | `g10b_7_slimb_discmf_ptr_mq` | 1 | 56.78 (56.68) | 53.19 / 60.36 | 57.95 | 56.77 | 60.19 / 60.65 | **60.83** (60.72) | 70.21 / 50.79 / 49.33 | 73.29 / 56.87 / 52.35 | 36.19 (35.18) | 1.2550 | 77.57 (78.61, 53.06) | 80.12 / 79.53 | 78.47 (78.62) | 0.88 | 2 | 8.06 |

---

## 4. Clean Single-Factor Deltas

### 4.1 Architecture / Horizon / Multi-Object Arms vs `g10b_1` (Control, `v9_noleak`)

| Arm | Single Factor vs `g10b_1` | Δ Steps | Δ TRUE `512²` ms | Δ Pri EMA | Δ Pri Ev3TTA | **Δ Pri MS-640 v2** | Δ DAVIS EMA | Δ `reapp_J` EMA | Δ Cust EMA (`M23`) | **Δ Cust MS-640 v2** | Δ `vLoss` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `g10b_4` | `+ S8Win2 + RingProto` *(under-booked −29.6 s!)* | -348 | +3.18 | +0.10 | +0.24 | **+0.59** | +0.85 | +0.85 | +0.63 (+0.01) | **-0.06** | -0.0010 |
| `g10b_2` | `+ FastIC2` | -326 | +6.42 | **+0.31** | **+0.25** | **+0.43** | +0.33 | **+2.13** | **+0.95** (+0.37) | **+0.48** | **-0.0373** |
| `g10b_8` | `+ MO-IDBank K=3 + corr_aux + paste 0.45` | -1,277 | +36.10 | -0.08 | -0.29 | **-0.25** | **+1.29** | -0.10 | -0.38 (-0.18) | **+0.34** | +0.0009 |
| `g10b_5` | `+ Stage-4 T=16 (v10_t16_noleak) + 5% CD` | -274 | -0.67 *(T=8)* | -0.37 | -0.31 | **-0.27** | -0.41 | +0.46 | -0.34 (-0.09) | **-0.62** | -0.0019 |
| `g10b_6` | `+ ClosedLoop + AsymKV-v2 + RecTop2` *(−24.8 s!)* | -557 | +5.83 | -0.88 | -0.78 | **-0.44** | -0.16 | +0.76 | -0.30 (+0.02) | **-0.37** | 0.0000 |
| `g10b_7` | `+ DiscMF + ObjPtr + MemQual (K=1 Term-4)` | -805 | +13.98 | -1.49 | -1.28 | **-1.49** | -0.12 | -0.78 | +0.02 (-0.37) | **-1.60** | +0.0340 |

### 4.2 Data Ablation (`g10b_2` `v9_noleak` vs `g10b_3` `v8_noleak`, both SlimB + FastIC2)

- **`v9_noleak` (`g10b_2`) vs `v8_noleak` (`g10b_3`):** `+0.23 pp` Pri EMA (`58.58` vs `58.35`), **`+1.00 pp` SA-V EMA** (`52.32` vs `51.32`) and **`+1.00 pp` SA-V MS-640** (`58.19` vs `57.19`), `-0.0201` `vLoss` (`1.1837` vs `1.2038`), `+0.87 pp` `reapp_J` EMA (`39.10` vs `38.23`), and **`+0.55 pp` Cust MS-640 v2** (`80.55` vs `80.00`, `+0.61 pp` comp). `v8_noleak` retains slight edges on DAVIS17 MS-640 (`+0.58 pp`), LVOS v2 MS-640 (`+0.44 pp`), and Pri MS-640 std (`+0.15 pp`). On clean leak-free data, `v9_noleak` wins cleanly on overall balance and SA-V generalization.

### 4.3 Context vs Gen 9B (`600.0 s`, pre-purge manifests)

- **New all-time Primary highs (even after purging 241 leak keys):**
  - Pri `MS-640 hmm_v2`: **`62.91%`** (`g10b_4`, vs `g9b_2` `62.44%`, `+0.47 pp`; `g10b_3` `62.76%` & `g10b_2` `62.75%` also beat `62.44%`)
  - Pri `MS-640 std`: **`62.80%`** (`g10b_3`, vs `g9b_7` `62.27%`, `+0.53 pp`)
  - Pri Base EMA: **`58.58%`** (`g10b_2`, vs `g9b_7` `58.28%`, `+0.30 pp`) | Shadow Soup: **`58.61%`** (`g10b_2`)
  - Pri Occ@50: **`59.62%`** (`g10b_2`, vs `g9b_7` `59.09%`, `+0.53 pp`) | Pri LegTTA: **`61.97%`** (`g10b_4`, vs `g9b_7` `61.35%`, `+0.62 pp`)
  - Pri `vLoss`: **`1.1837`** (`g10b_2`, vs `g9b_3` `1.2082`, `-0.0245`)
  - DAVIS17 EMA: **`71.62%`** (`g10b_8` K=3, vs `g9b_7` `71.10%`, `+0.52 pp`) | DAVIS17 MS-640: **`75.66%`** (`g10b_3`) | SA-V MS-640: **`59.13%`** (`g10b_4`) | LVOS v2 MS-640: **`55.44%`** (`g10b_3`)
- **Custom Val shift (expected post-purge):** `g10b_2` leads the clean `*_noleak` cohort at **`78.50%` Cust EMA / `79.35%` M23 / `80.55%` Cust MS-640 v2 (`80.68%` comp)** (Gen 9B `g9b_3` reached `79.25% / 79.75% / 81.59%` before the `38` Custom Val leaks were removed from `v8`/`v9`).

---

## 5. Deep-Dive Engineering Findings

### 5.1 Self-Calibration C2 Under-Booking on `g10b_4` and `g10b_6`

| Run | C1 total | `s512` | C2 step | C2 `ms_final` | TRUE `512²` p50 | C2 error | Locked steps | Active (s) | Est. steps lost vs `598 s` target |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `g10b_1` | 4,855 | 2,429 | 2,459 | 100.7 | 97.89 | +2.9% | 6,041 | 589.6 | ~86 |
| `g10b_2` | 4,627 | 2,315 | 2,345 | 105.9 | 104.31 | +1.5% | 5,715 | 598.7 | -7 |
| `g10b_3` | 4,615 | 2,309 | 2,339 | 106.2 | 104.39 | +1.7% | 5,771 | 592.2 | ~56 |
| `g10b_4` | 4,715 | 2,359 | 2,389 | **109.9** | **101.07** | **+8.7%** | 5,693 | **568.4** | **~293** |
| `g10b_5` | 4,509 | 1,579 | 1,609 | 101.4 *(C3: 186.8/97.7)* | 97.22 | +4.3% | 5,767 | 601.9 | -38 |
| `g10b_6` | 4,885 | 2,443 | 2,473 | **111.7** | **103.72** | **+7.7%** | 5,484 | **573.2** | **~239** |
| `g10b_7` | 4,179 | 2,091 | 2,121 | 115.1 | 111.87 | +2.9% | 5,236 | **581.7** | ~146 |
| `g10b_8` | 4,205 | 2,103 | 2,133 | 134.2 | 133.99 | **+0.2%** | 4,764 | 594.4 | ~27 |

- **Root cause:** Inspecting `metrics.jsonl` around `C2` (`s512 + 30`) shows that `512²` Triton/Inductor/autotune warmup had not fully settled by step `s512 + 30`: on `g10b_4`, 10-step means were `109.8 / 110.8 / 107.2 ms` at steps `2370 / 2380 / 2390` before dropping to `100.6–102.9 ms` from step `2400` onward; on `g10b_6`, intervals `2460` (`239.1 ms`) and `2470` (`365.1 ms`) still contained compile spikes right inside C2's window before settling to `104 ms` at step `2480+`.
- **Impact:** `g10b_4` won `#1` Primary `MS-640` (`62.91%`) despite a ~`293`-step handicap, and `g10b_6` lost ~`239` steps (`-43%` of its step gap to `g10b_1`).
- **Recommendation for Gen 11 / 1-hr+ runs:** Increase `check2_offset_steps` from `30 → 60` (or add a C2b re-lock at `s512 + 150` on runs `>= 300 s`) and take a trimmed mean over 4-step blocks so periodic 1-in-4 passes are preserved while residual compile steps are excluded.

### 5.2 Monotone `okls_rf` Anneal & Zero VRAM Jump

- Every run followed strictly monotone `24 → 32 → 48` (`0` bounces) with **`0.0 MB`** VRAM delta across all `16/16` transitions.
- On the 7 3-stage runs, `rf=24→32` fired at `32.0%–35.6%` of final steps (because `40%` of provisional C1 `total_steps` falls in `384²` before C2 locks the final total at `50%`), while `g10b_5` (`C2` at `27.9%`) fired at `40.0%` exact and all `8/8` runs fired `rf=32→48` at `69.9%–70.0%` exact.

### 5.3 Loss Spikes & `K=3` Stability (`zclip_max_norm=7.5`)

- All `16` loss spikes (`g10b_1/4/6`: `1` each; `g10b_2/3/7`: `2` each; `g10b_5`: `0`; `g10b_8`: `7`) are single-batch loss-value jumps (`> max(1.6×EMA, EMA+0.5)`), not gradient instabilities: across all 8 runs, logged `grad_norm` at the top loss jumps was `1.05–3.12` (except one early warmup-phase `g10b_3` step `190` at `7.93`), and `max_late_gnorm` never exceeded `8.44` (`0` steps `> 15.0`).
- On `g10b_8` (`K=3`), bumping `zclip_max_norm` from `5.0 → 7.5` (per `#1058` Gate advisory) brought clip rate down from `11.07%` (Gate) to **`0.59%`** (lowest in Gen 10B!) while achieving `71.62%` DAVIS17 EMA (`#1` all-time) and `80.41%` Cust MS-640 (`#2` in Gen 10B).
- On `g10b_7`, the newly wired `K=1` Term-4 `MemQualityHead` supervision drove `mid_corr_block.mem_quality.mem_qual_gate` cleanly positive to **`+0.155522`** (`gate_s = +0.1543 >= 0`), confirming active non-negative gating without gradient collapse.

---

## 6. Checkpoints, Forks, Manifests & Immutability

| Run | `checkpoint.pt` (`weights_only=True`) | Tensors / Params (`non-finite` / `_orig_mod.`) | Best EMA Key | 55% Fork (`weights_only=True`) |
|---|---|---|---:|---|
| `g10b_1` | **2.969 GB** (step `6,041`) | `268` / `398.45M` (`0` / `0`) | `0.06` | **`fork_step3323`** (`17.89 GB`, `0.5501`, `rf=32`, `C2=True`, `8/8` ranks, `0` non-fin) |
| `g10b_2` | **2.971 GB** (step `5,715`) | `293` / `398.76M` (`0` / `0`) | `0.015` | **`fork_step3144`** (`17.92 GB`, `0.5501`, `rf=32`, `C2=True`, `8/8` ranks, `0` non-fin) |
| `g10b_3` | **2.971 GB** (step `5,771`) | `293` / `398.76M` (`0` / `0`) | `swa_90` | — |
| `g10b_4` | **2.971 GB** (step `5,693`) | `284` / `398.72M` (`0` / `0`) | `0.06` | — |
| `g10b_5` | **2.969 GB** (step `5,767`) | `268` / `398.45M` (`0` / `0`) | `swa_97` | — |
| `g10b_6` | **2.975 GB** (step `5,484`) | `281` / `399.26M` (`0` / `0`) | `0.06` | — |
| `g10b_7` | **2.987 GB** (step `5,236`) | `342` / `400.86M` (`0` / `0`, `mq_gate=+0.1555`) | `0.06` | — |
| `g10b_8` | **2.972 GB** (step `4,764`) | `281` / `398.83M` (`0` / `0`) | `0.06` | — |

- **Manifests (`18/18` `.sha256` sidecars OK):** `train_manifest_v9_noleak.json` (`9fd02f2e67051c3d`, `91,314` active clips on `g10b_1/2/4/5/6/7/8`), `train_manifest_v8_noleak.json` (`711ecbebbdef9445`, `70,804` active clips on `g10b_3`), `train_manifest_v10_t16_noleak.json` (`21,564` active clips Stage-4 on `g10b_5`), frozen `val_videos.json` (`4484cfb5c484cb17`), frozen `custom_val_videos.json` (`239345defbce4304`), locked `test_videos.json` (`8d6c22124cd8d2ee`, never evaluated). `audit_data_overlap.py check` exited `0` (`0` eval/blocklist/Tier-A/rec-Tier-B leaks).
- **Shared configuration across `8/8` runs:** `48` 2D matrices (`[6]*8` per rank, cubic & numel sharding imbalance `1.0000`), world size `8`, `roi_zoom_mode="causal_chunked"`, `eval_v3=True`, `eval_multiscale_640=True`, `A5-cpp` DDP hook, `G9-S3c` background refresh, Triton GPU aug, `FP8/NVFP4 → BF16` cooldown (`curv_flush=True` on all `10%` CD runs `g10b_1..4,6..8`, `False` on `5%` CD `g10b_5`).
- **`results/` + `results_d4096/`:** `468` files, tree SHA-256 `baa36e8cd79466a7710b5298b866c6c360cff502b1713737a77e4466f6a79744` — bit-for-bit untouched.
- **Audit footprint:** Zero GPU usage (`CUDA_VISIBLE_DEVICES=""`); zero edits to `src/`, `scripts/`, `tests/`, or `data/`.
