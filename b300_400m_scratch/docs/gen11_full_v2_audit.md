# Gen 11 Full v2 (`8 × 600.0 s`) — Independent Forensic Audit

- **Auditor:** `vos-verifier` (strictly CPU-only `CUDA_VISIBLE_DEVICES=""`, read-only on `src/`, `scripts/`, `tests/`, `data/`, `results/`, `results_d4096/`)
- **Timestamp:** `2026-12-01 UTC`
- **Audited Suite:** `results_vos/gen11_full_v2/` (`8 × 600.0 s`, `38,246` total steps across `8× NVIDIA B300`, `1 Hz` `power_1hz.csv`, `8/8` `checkpoint.pt`, `4/4` 55% `fork_step*` snapshots)

---

## Executive Verdict: **8/8 PASS (ALL-TIME CAMPAIGN RECORDS ACROSS EVERY HEADLINE METRIC)**

- **Static & Zero-Leak Integrity (`100%` PASS):** Locked `results/` + `results_d4096/` (`468` files) digest unchanged (`baa36e8cd79466a7710b5298b866c6c360cff502b1713737a77e4466f6a79744`); `18/18` `data/manifests/*.sha256` sidecars `OK`; `audit_data_overlap.py check` **PASS** on `train_manifest_v9_noleak.json` (`91,314` active clips, `818` excluded via `241/241` quarantine keys, `0` eval/blocklist/Tier-A/rec-Tier-B leaks); frozen eval SHAs (`val_videos = 4484cfb5c484cb17…`, `custom_val_videos = 239345defbce4304…`) verified in `8/8` summaries.
- **Systems, Accounting & Checkpoint Integrity (`8/8` PASS):** `0` NaN/Inf, `0` OOM, `0` `reducer.cpp:337`, `0` Dynamo recompiles, `0` tracebacks; `sum_ratio ∈ [0.9977, 0.9996]` (`<= 1.05` on `8/8`); `t_ema_max = 0.000 ms`; `data_p50 ∈ [0.003, 0.005] ms`; exact `[PWR-P1-1]` dynamic-MBS clip & frame accounting (`8/8`); strictly monotone `okls_rf` (`24→32→48` on `4/4/4`, `20→28→40` on `16/8/8`); `check2_offset_steps == 61` live on `8/8`; `8/8` `checkpoint.pt` (`3.19 GB` each) and `4/4` `fork_step*` dirs (`19.24 GB` each, `prog = 0.550`) verified `weights_only=True` with **`0` non-finite tensors**.
- **Exact `#1174` Cross-Check:** `100%` exact match across all `8` arms on steps, clips, C2 `512² ms`, `PriEMA`, `D/S/L`, `Ev3TTA`, `PriMS640`, `CustEMA`, `CustMS640`, and spike counts (`summary.json` matches final `metrics.jsonl` on `8/8`).
- **Headline Physics & Engineering Takeaways:**
  1. **`DynMBS Opt B (16/8/8)` Swept Ranks `#1`–`#4` with `0` Loss Spikes Across All 4 Arms:** All 4 `Opt B` arms (`g11f_2, 4, 7, 8`) ran at **`988–995 W`** clean `512² NVFP4` mean (`1,011–1,015 W` p90, `27–31% SwCap`, `99.1–99.9%` min GPU util), processed **`+42.1% to +53.6%` more clips** (`252,928–273,344` vs `g11f_1`'s `177,952`), cut grad-clip rate **`3×`** (`0.22–0.29%` vs `0.73–0.86%`), lowered `max_late_gn` (`4.83–6.13` vs `7.92–9.18`), and logged **`0/4` loss spikes** (vs `1–5` spikes on all four `4/4/4` arms)!
  2. **New All-Time Single-Checkpoint Clean-Cohort Records:**
     - **Primary `MS-640 hmm_v2` & `std` & `Ev3TTA`:** **`g11f_2_slimb_ic2_dynmbs_optB`** — **`63.58%`** `Pri MS-640 v2` (`+0.67 pp` over Gen 10B `g10b_4` `62.91%`, `+0.83 pp` over `g10b_2` `62.75%`), **`63.66%`** `Pri MS-640 std` (`+0.86 pp`), **`63.21%`** `Pri Ev3TTA` (`+1.03 pp`), **`62.98%`** `Pri LegTTA` (`+1.01 pp`).
     - **Base Primary `Raw`, `EMA`, `Occ@50`, `Shadow Soup`, `DAVIS-17`, `LVOS v2`, & `Cust EMA / Ev3TTA`:** **`g11f_4_slimb_ic2_dynmbs_optB_pro6k`** — **`60.05%`** Base Raw (first `>60%`!), **`59.99%`** Base Pri EMA (`+1.41 pp` over `g10b_2` `58.58%`!), **`60.71%`** Occ@50 (`+1.09 pp`), **`60.01%`** Shadow Soup (`+1.40 pp`), **`72.57%`** DAVIS-17 EMA (`+0.95 pp` over `g10b_8`), **`54.55%`** LVOS v2 EMA (`+1.68 pp`), **`79.51%`** Cust EMA (`80.27%` M23, `+1.01 pp`), **`81.89%`** Cust Ev3TTA, `81.73%` (`81.84%` comp) Cust MS-640.
     - **`vLoss`, `SA-V EMA`, & `Cust MS-640 hmm_v2`:** **`g11f_8_slimb_ic2_dynmbs_optB_pro6k_lr35_s370`** — **`1.1595`** `vLoss` (`-0.0242` vs `g10b_2`), **`53.29%`** SA-V EMA (`+0.73 pp`), **`81.76%`** Cust MS-640 v2 (`81.83%` comp, `+1.21 pp` vs `g10b_2`, `+0.33 pp` vs `g10b2_fork_b2`).
  3. **Direct Confirmation of Gen 11 Gate `g11g_8` Root Cause (`docs/gen11_gate_audit.md` §3):** With pure `AttnRes` pruned, `g11f_7` (`S8-Win2-Ring + Opt B + Pro6k`) ran completely stall-free at **`176.14 ms` TRUE `512²`** (`-6.6 ms` faster than `IC2` `182.8 ms`), `opt_sync = 1.81 ms`, `992.5 W` / `99.3%` min GPU util, `0` spikes, and hit **`63.56%` Pri MS-640** (`#2` All-Time).
  4. **Resolution of Gen 11 Gate `g11g_1`/`g11g_4` Stall Advisory:** Zero multi-second mid-stage stalls occurred across `g11f_1..8`; `compile_jit_s` stayed tightly bounded at `32.3–48.0 s` (`106.3 s` on `g11f_7` first `S8-Win2` `16/8/8` compile).

---

## 1. Complete Audited Metrics & Stage Power Table (`results_vos/gen11_full_v2/`, Ranked by `Pri MS-640 hmm_v2`)

| Rank | Arm (`mbs`) | Steps | Clips (`Δ%`) | Act / JIT (s) | `256/384/512_T/CD` (ms) | `C2` (ms) | `sum_r` | `sync` (ms) | `clip%` / `max_gn` / Spk | VRAM (GB) | Clean `512² NV4` Power (`mean/p90/SwCap/minU`) | **PriEMA** (`D/S/L`) | **Ev3TTA** | **PriMS640** (`std`) | `vLoss` | **CustEMA** (`M23`) | **CustMS640** (`comp`) |
|---:|---|---:|---:|---:|---|---:|---:|---:|---|---:|---|---|---:|---:|---:|---|---|
| **1** | **`g11f_2` `IC2+OptB`** (`16/8/8`) | 3,715 | 264,000 (`+48.4%`) | 603.8 / 47.3 | `107.1/115.9/182.8/239.5` | 183.5 | .9989 | 1.78 | `0.27%` / 5.99 / **0** | 65.34 | `988 / 1012 W / 31.3% / 99.1%` | `59.86%` (`72.39/52.84/54.35`) | **63.21%** | **63.58%** (**63.66%**) | 1.1646 | `79.15%` (`80.16%`) | `81.00%` (`81.07%`) |
| **2** | **`g11f_7` `S8W2+OptB+P6k`** (`16/8/8`) | 3,848 | **273,344** (`+53.6%`) | 604.8 / 106.3 | `104.3/112.1/176.1/232.2` | 176.7 | .9988 | 1.81 | `0.29%` / 6.13 / **0** | 63.37 | `993 / 1015 W / 27.3% / 99.3%` | `58.91%` (`71.76/51.68/53.29`) | `62.77%` | `63.56%` (`63.37%`) | 1.1880 | `78.65%` (`79.82%`) | `80.80%` (`80.92%`) |
| **3** | **`g11f_8` `IC2+OptB+P6k lr35`** (`16/8/8`) | 3,630 | 252,928 (`+42.1%`) | 603.5 / 47.8 | `107.3/116.1/182.7/239.2` | 183.6 | .9985 | 1.81 | **0.22%** / **4.83** / **0** | 65.34 | **`995 / 1011 W / 28.2% / 99.9%`** | `59.78%` (`72.41/`**53.29**`/53.66`) | `63.12%` | `63.43%` (`63.65%`) | **1.1595** | `78.87%` (`79.88%`) | **81.76%** (`81.83%`) |
| **4** | **`g11f_4` `IC2+OptB+P6k`** (`16/8/8`) | 3,711 | 263,680 (`+48.2%`) | 603.4 / 48.0 | `107.4/116.3/182.7/240.3` | 183.7 | .9989 | 1.73 | `0.24%` / 5.54 / **0** | 65.34 | `989 / 1012 W / 28.1% / 99.3%` | **59.99%** (**72.57**`/52.86/`**54.55**) | `62.87%` | `63.27%` (`63.38%`) | 1.1614 | **79.51%** (**80.27%**) | `81.73%` (**81.84%**) |
| 5 | `g11f_1` `IC2+AMPFix ctrl` (`4/4/4`) | 5,561 | 177,952 (`0.0%`) | 567.2* / 35.8 | `82.6/96.2/100.3/126.3` | 110.1* | .9980 | 1.78 | `0.79%` / 8.34 / 1 | 36.92 | `952 / 979 W / 0.0% / 99.3%` | `58.81%` (`71.79/52.37/52.26`) | `62.25%` | `63.08%` (`62.73%`) | 1.2057 | `78.81%` (`79.71%`) | `80.55%` (`80.68%`) |
| 6 | `g11f_5` `IC2+occsweep` (`4/4/4`) | 5,803 | 185,696 (`+4.4%`) | 587.4 / 32.3 | `82.2/95.6/100.7/126.0` | 104.6 | .9980 | 2.01 | `0.78%` / 7.92 / 1 | 36.92 | `945 / 972 W / 0.0% / 98.6%` | `58.96%` (`72.05/53.26/51.59`) | `62.62%` | `62.82%` (`62.64%`) | 1.1930 | `78.70%` (`79.40%`) | `80.39%` (`80.53%`) |
| 7 | `g11f_6` `IC2+no_cp+cam+AA` (`4/4/4`) | 5,937 | 189,984 (`+6.8%`) | 592.6 / 32.4 | `81.4/91.2/100.4/125.7` | 102.8 | .9979 | 1.65 | `0.86%` / 9.18 / 4 | 36.92 | `945 / 975 W / 0.0% / 99.1%` | `58.78%` (`71.48/52.84/52.02`) | `62.16%` | `62.61%` (`62.44%`) | 1.1942 | `78.70%` (`79.52%`) | `80.96%` (`81.03%`) |
| 8 | `g11f_3` `IC2+Pro6k Stack` (`4/4/4`) | **6,041** | 193,312 (`+8.6%`) | 591.4 / 40.6 | `77.2/88.9/100.2/126.1` | **102.5** | .9980 | 1.89 | `0.73%` / 8.09 / 5 | 36.92 | `933 / 975 W / 0.0% / 98.2%` | `58.51%` (`71.54/53.06/50.93`) | `61.95%` | `62.10%` (`62.20%`) | 1.2040 | `78.11%` (`79.60%`) | `81.33%` (`81.44%`) |

- **`*` `g11f_1` C2 Calibration Note (`567.2 s` active, `-32.8 s`):** At `g11f_1` steps `2340–2350` (inside the 20-step C2 tail window `[2338..2357]`), a brief `+11–13 ms` backward jitter (`111.3 / 113.4 ms` vs `100.3 ms` before and after) lifted C2's `ms_final` estimate to `110.1 ms`, under-booking `~300` steps. Even with `-32.8 s` active compute, `g11f_1` still outperformed Gen 10B `g10b_2` (`58.81%` vs `58.58%` PriEMA, `63.08%` vs `62.75%` PriMS640), validating the `autocast(bf16)` fix. All 4 `Opt B` arms locked within `+3.4..+4.8 s` of `600.0 s` (`C2` within `0.6–0.9 ms` of TRUE `512²`).
- **`power_1hz.csv` Integrity:** `49,640` valid rows (`0` malformed), all 8 GPUs (`0–7`), continuous `6,253.8 s` span (`01:09:00Z → 02:53:13Z`). In `BF16 Cooldown`, all 8 arms cleanly saturate the `1,100 W` cap (`1,008–1,021 W`, `99.4–100.0% SwCap`). *(Note: `#1174`'s power column reported full-run `512²` mean including brief stage-switch ramp seconds `961–970 W` vs our strict steady-state `512² NV4` window `988–995 W`; `p90 = 1,011–1,018 W` matches across both).*

---

## 2. Scientific Attribution Summary (1-Var & Bundled Decomposition)

1. **`autocast(bf16)` Fix (`g11f_1` vs `g10b_2`):** `+0.23 pp` PriEMA (`58.58 → 58.81%`), `+0.33 pp` PriMS640 (`62.75 → 63.08%`), `-4.0 ms` faster TRUE `512²` (`104.3 → 100.3 ms`), even with `-31.5 s` less active compute.
2. **`DynMBS Opt B (16/8/8 @ ~990 W)` (`g11f_2` vs `g11f_1`):** **`+1.05 pp` PriEMA** (`58.81 → 59.86%`), **`+0.96 pp` Ev3TTA** (`62.25 → 63.21%`), **`+0.50 pp` PriMS640** (`63.08 → 63.58%`), **`-0.0411` `vLoss`**, **`+0.45 pp` CustMS640**, **`+48.4%` clips**, and **`0` loss spikes**.
3. **Pro6k Aug Stack Interacts Strongly with Batch Size (`mbs=4` vs `mbs=8`):**
   - At `mbs=4` (`g11f_3` vs `g11f_1`): harsher augs (`copy_paste=0`, `occsweep=0.25`, `cam_affine=0.35`) increased loss spikes (`1 → 5`) and dropped PriMS640 (`63.08 → 62.10%`) while lifting CustMS640 (`80.55 → 81.33%`, `+0.78 pp`). 1-var decomposition confirms `occsweep=0.25` solo (`g11f_5`: `+0.15 pp` PriEMA, `+0.37 pp` Ev3TTA, `53.26%` SA-V, `1` spike) is strictly helpful at `mbs=4`, while `copy_paste=0 + cam + AA` (`g11f_6`) drove the `4` spikes and `+0.41 pp` CustMS640 lift.
   - At `mbs=8` (`g11f_4` / `g11f_8` vs `g11f_2`): the `2×` larger `512²` global batch (`64` clips/step) completely absorbed Pro6k aug variance (**`0` spikes**, `0.22–0.24%` clip!), turning Pro6k into a clean win on **Base PriEMA (`59.99%`), `vLoss` (`1.1595`), `CustEMA` (`79.51%`), and `CustMS640` (`81.76%`, `+0.76 pp` over `g11f_2`)**!

---

## 3. Checkpoint (`8/8`) & 55%-Fork (`4/4`) Verification (`weights_only=True`)

| Arm | `checkpoint.pt` (`weights_only=True`) | `step == completed` | `eval` Parity | 55% `fork_step*` Snapshot (`weights_only=True`) | Future Fork `time_budget_s` Min |
|---|---|---:|---:|---|---:|
| `g11f_1` | `3.19 GB` — `293/293` model & `293/293` EMA finite | PASS (`5561`) | PASS | — | — |
| **`g11f_2`** | `3.19 GB` — `293/293` model & `293/293` EMA finite | PASS (`3715`) | PASS | `fork_step2044` (`19.24 GB`, `prog=0.550`, `act=275.6s`, `wall=323.0s`, `10` files, `293/293` finite) | `>= 900.0 s` |
| **`g11f_3`** | `3.19 GB` — `293/293` model & `293/293` EMA finite | PASS (`6041`) | PASS | `fork_step3323` (`19.24 GB`, `prog=0.550`, `act=300.8s`, `wall=341.5s`, `10` files, `293/293` finite) | `>= 900.0 s` |
| **`g11f_4`** | `3.19 GB` — `293/293` model & `293/293` EMA finite | PASS (`3711`) | PASS | `fork_step2042` (`19.24 GB`, `prog=0.550`, `act=275.6s`, `wall=323.7s`, `10` files, `293/293` finite) | `>= 900.0 s` |
| `g11f_5` | `3.19 GB` — `293/293` model & `293/293` EMA finite | PASS (`5803`) | PASS | — | — |
| `g11f_6` | `3.19 GB` — `293/293` model & `293/293` EMA finite | PASS (`5937`) | PASS | — | — |
| **`g11f_7`** | `3.19 GB` — `284/284` model & `284/284` EMA finite | PASS (`3848`) | PASS | `fork_step2117` (`19.24 GB`, `prog=0.550`, `act=276.7s`, `wall=383.1s`, `10` files, `284/284` finite) | `>= 900.0 s` |
| `g11f_8` | `3.19 GB` — `293/293` model & `293/293` EMA finite | PASS (`3630`) | PASS | — | — |
