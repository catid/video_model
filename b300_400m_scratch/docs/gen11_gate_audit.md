# Gen 11 Gate (`8 × 120 s`) & `g10b_2` Fork-After-Rewind Soup — Independent Forensic Audit

- **Auditor:** `vos-verifier` (strictly CPU-only `CUDA_VISIBLE_DEVICES=""`, read-only on `src/`, `scripts/`, `tests/`, `data/`, `results/`, `results_d4096/`)
- **Timestamp:** `2026-12-01 UTC`
- **Audited Runs:**
  1. `results_vos/gen11_gate/` — Gen 11 `8 × 120.0 s` Gate/Screen (`g11g_1`–`g11g_8`, `7,750` total steps, `1 Hz` `power_1hz.csv`)
  2. `results_vos/gen10b2_fork_soup/` — `g10b_2` 55%-Rewind 2-Branch Fork Soup (`g10b2_fork_b1_sav_reapp`, `g10b2_fork_b2_boundary_cust`, `3,690` post-fork steps from `g10b_2/fork_step3144`)

---

## Executive Verdict

| Suite | Verdict | Key Findings |
|---|---|---|
| **`results_vos/gen11_gate/`** (`8 × 120.0 s`) | **8/8 Systems & Accounting PASS** | `0` leaks, `0` NaN/Inf/OOM/`reducer.cpp:337`/recompiles; `sum_ratio ∈ [0.99922, 0.99976]`; exact `[PWR-P1-1]` dynamic-MBS clip/frame accounting (`+34.1%` / `+41.2%` clips); `check2_offset_steps == 60` fixed `-30 s` under-booking (`active ∈ [115.6, 120.1 s]`). **Root cause of `g11g_8` `159.8 ms` (`166.26 ms` TRUE `512²`) isolated** to backward-only CPU/GIL rank-straggler stalls (`GPU 3` `67.1%` util at `512²`, `opt_sync 3.0×` at `5.86 ms`, `-26 ms` recovery in `BF16-CD`) under `AttnRes Full + S8-Win2 + NVFP4`. Pure `AttnRes` pruned (`#1163`). |
| **`results_vos/gen10b2_fork_soup/`** (`2` branches) | **2/2 Systems & Checkpoint PASS** *(with confirmed `time_budget_s=630` early cap)* | `0` leaks (`v9_noleak` + `v8_noleak`), `293/293` model & `293/293` EMA tensors finite (`weights_only=True`), `sum_ratio = 0.9980`, clean `100.4–103.1 ms` `512²` steps. **Both branches capped early by `cum_train_wall_s >= 630.0` before `step 5,144` BF16 Cooldown** (`B1` `4,893/5,715`, `B2` `5,085/5,715`) because `fork_cum_train_wall_s = 400.23 s` already included `92.18 s` pre-fork JIT plus `+28–40 s` post-fork cold-compile JIT. **Future 600 s fork soups MUST use `time_budget_s >= 900.0`.** Even without BF16 cooldown, `B2` set a **new single-checkpoint `Cust MS-640` record (`81.43%`, `+0.88 pp` vs `B0`)** and **`DAVIS-17 EMA = 72.17%` (`+1.51 pp`)**. |

---

## 1. Static & Zero-Leak Data Integrity (100% PASS)

- **Locked Baseline Results Immutability:** `find results results_d4096 -type f | sort | xargs sha256sum | sha256sum` (`468` files) = `baa36e8cd79466a7710b5298b866c6c360cff502b1713737a77e4466f6a79744` (**unchanged**).
- **Manifest Sidecars:** `18/18` `data/manifests/*.sha256` sidecars verified `OK`.
- **Zero-Leak Overlap Audit (`results_vos/audit_data_overlap.py check`):**
  - `train_manifest_v9_noleak.json` (`sha256 = 9fd02f2e67051c3d…`): **PASS** — `91,314` active clips (`818` excluded via `241/241` quarantine keys), `0` eval/blocklist/Tier-A/rec-Tier-B leaks.
  - `train_manifest_v8_noleak.json` (`sha256 = 711ecbebbdef9445…`): **PASS** — `70,804` active clips (`807` excluded via `237/241` quarantine keys), `0` eval/blocklist/Tier-A/rec-Tier-B leaks.
- **Frozen Eval SHAs Embedded in All `8/8` Gate + `2/2` Fork Soup Summaries:**
  - Primary val (`data/manifests/val_videos.json`, `598` clips): `4484cfb5c484cb17…` (**exact match**).
  - Custom val (`data/manifests/custom_val_videos.json`, `1,285` clips): `239345defbce4304…` (**exact match**).

---

## 2. Gen 11 Gate (`results_vos/gen11_gate/`, `8 × 120.0 s`) — Full Audited Table

### 2.1 Systems, Accounting & Cross-Check vs `#1160`
- **All `8/8` runs (`7,750` total steps):** `0` NaN/Inf, `0` OOM, `0` `reducer.cpp:337` warnings, `0` Dynamo recompiles, `0` Python tracebacks, `0` late `grad_norm > 15` (`max_late_gn ∈ [3.15, 7.46]`), `phase_counts_ok = True` on `8/8`, `t_ema_max = 0.000 ms`, `data_p50 = 0.003 ms` (`0.005 ms` on `g11g_8`).
- **`sum_ratio` Audit:** Strictly within `[0.99922, 0.99976]` (`<= 1.05` on `8/8`).
- **Dynamic-MBS Clip & Frame Accounting (`[PWR-P1-1]`):** `100%` exact match (`logged_clips == Σ(stage_steps × stage_mbs × 8)` and `logged_frames == 8 × logged_clips`) on all 8 arms:
  - `g11g_2` (`16/8/4`): `49,184` clips / `393,472` frames (**`+34.1%`** vs `g11g_1`).
  - `g11g_3` (`16/8/8`): `51,776` clips / `414,208` frames (**`+41.2%`** vs `g11g_1`).
- **C2 Calibration (`check2_offset_steps == 60`):** Verified live on `8/8`; `active_train_wall_s ∈ [115.6, 120.1 s]` (Gen 10B's `-30 s` under-booking is completely resolved).
- **OKLS `refresh_freq` Monotonicity:** Strictly monotone `24 → 32 → 48` on 7 arms and `20 → 28 → 40` on `g11g_3`.
- **`g11g_4` Single Loss Spike:** Verified benign single-batch loss-value outlier (`loss_spike_count = 1`, `max_late_gn = 3.80`, `grad_clip_frac = 0.62%`).
- **`#1160` Coordinator Table Cross-Check:** `100%` exact match on steps, clips, C2 `512² ms`, `PriEMA`, `Ev3TTA`, `PriMS640`, `CustEMA`, `CustMS640`, peak VRAM, and spike counts (`final metrics.jsonl` matches `summary.json` on `8/8`).

### 2.2 Per-Arm Verified Metrics & Clean Stage Power

| Arm | Config (`mbs`) | Steps | Clips (`Δ%`) | Act / JIT (s) | `256/384/512_T/CD` (ms) | `C2` (ms) | `sum_r` | `sync` (ms) | `clip%` / `max_gn` | VRAM (GB) | `512² NV4` Power (`W` / `p90` / `SwCap` / `minU`) | `PriEMA` | `Ev3TTA` | `PriMS640` (`std`) | `vLoss` | `CustEMA` | `CustMS640` (`comp`) |
|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|
| **`g11g_1`** | `IC2+AMPFix ctrl` (`4/4/4`) | 1,146 | 36,672 (`0.0%`) | 118.8 / 520.2 | `82.8/96.7/102.5/126.3` | 102.6 | .99976 | 1.97 | `0.70%` / 4.31 | 36.92 | `570*` / `945` / `0.0%` / `91.5%` | 51.01 | 54.08 | 54.53 (`54.46`) | 1.3973 | 71.52 | 75.82 (`75.92`) |
| **`g11g_2`** | `DynMBS Opt A` (`16/8/4`) | 1,081 | 49,184 (`+34.1%`) | 117.6 / 150.9 | `107.2/116.7/101.9/126.5` | 103.3 | .99950 | 1.85 | `0.28%` / 3.15 | 37.03 | `944` / `977` / `3.2%` / `98.8%` | 50.43 | 54.04 | 54.36 (`54.07`) | 1.3806 | 71.39 | 74.75 (`74.91`) |
| **`g11g_3`** | `DynMBS Opt B` (`16/8/8`) | 730 | 51,776 (`+41.2%`) | 120.1 / 96.9 | `107.2/116.3/183.3/241.6` | 183.3 | .99962 | 1.77 | `0.68%` / 3.95 | 65.34 | **`986`** / **`1013`** / **`38.4%`** / `98.5%` | **51.28** | 53.89 | 54.49 (`54.56`) | 1.4021 | **72.09** | 74.89 (`74.99`) |
| **`g11g_4`** | `Pro6k Aug Stack` (`4/4/4`) | 1,132 | 36,224 (`-1.2%`) | 117.5 / 214.4 | `84.1/95.9/102.5/126.1` | 104.0 | .99964 | 2.00 | `0.62%` / 3.80 | 36.92 | `513*` / `937` / `0.0%` / `90.0%` | 50.91 | **54.12** | **54.88** (`54.93`) | **1.3806** | 71.70 | 74.87 (`75.04`) |
| **`g11g_5`** | `SlimB+AttnRes N=4` (`4/4/4`) | 1,054 | 33,728 (`-8.0%`) | 115.6 / 115.5 | `96.0/102.3/108.0/127.2` | 110.6 | .99935 | 1.89 | `1.23%` / 4.57 | 38.45 | `908` / `937` / `5.4%` / `93.3%` | 47.43 | 51.02 | 51.27 (`51.08`) | 1.4549 | 69.68 | 73.40 (`73.53`) |
| **`g11g_6`** | `SlimB+AttnRes Full` (`4/4/4`) | 975 | 31,200 (`-14.9%`) | 115.8 / 46.1 | `103.1/108.2/111.9/134.7` | 115.5 | .99927 | 1.92 | `2.15%` / 4.33 | 39.60 | `921` / `969` / `5.5%` / `97.2%` | 46.40 | 50.17 | 50.40 (`50.20`) | 1.4677 | 68.35 | 72.03 (`72.14`) |
| **`g11g_7`** | `IC2+AttnRes Full` (`4/4/4`) | 937 | 29,984 (`-18.2%`) | 119.1 / 48.7 | `110.0/118.3/123.1/141.5` | 122.0 | .99922 | 1.93 | `1.49%` / 7.46 | 41.25 | `892` / `937` / `4.2%` / `94.7%` | 48.26 | 51.11 | 51.61 (`51.68`) | 1.4390 | 70.34 | 73.84 (`73.98`) |
| **`g11g_8`** | `S8W2+AttnRes Full` (`4/4/4`) | 695 | 22,240 (`-39.4%`) | 116.6 / 69.2 | `175.4/170.3/166.3/152.5` | **159.8** | .99933 | **5.86** | `2.30%` / 4.62 | 40.25 | **`723`** / **`781`** / `5.4%` / **`70.3%`** | 45.25 | 48.29 | 48.65 (`48.71`) | 1.5103 | 68.56 | 71.08 (`71.39`) |

### 2.3 `power_1hz.csv` Integrity & Advisory on `g11g_1`/`g11g_4` Intermittent Stalls
- **`power_1hz.csv` Verified Clean:** `26,280` valid rows (`0` malformed), all 8 GPUs (`0–7`), continuous `3,323.1 s` span (`23:58:57Z → 00:54:20Z`).
- **Power Window Reconciliation:**
  - `g11g_3` (`16/8/8`) sustains **`986 W` mean / `1,013 W` p90** across the entire `512²` NVFP4 stage (`987.4 W` mean / `999.8 W` p50 / `1,016.4 W` p90 / `49.5% SwCap` in the late steady window, confirming `#1160`'s `~1,000 W / 50% SwCap` saturation!). Both `g11g_2` and `g11g_3` also lift `256²` (`952–958 W` vs `460–519 W` at `mbs=4`) and `384²` (`947–953 W` vs `645–672 W` at `mbs=4`) to full B300 power!
  - In `BF16 Cooldown`, `g11g_2` (`93.2% SwCap`), `g11g_3` (`92.0% SwCap`), and `g11g_5..7` (`100% SwCap`, `1,022–1,030 W`) all hit the `1,100 W` software power cap cleanly.
- **`*` Bonus Finding — Deterministic Single-Rank `3.0–4.8 s` Stalls in `g11g_1` & `g11g_4`:**
  - `g11g_1` (`jit = 520.2 s`, `512²` mean `570 W` despite `p90 = 945 W`) and `g11g_4` (`jit = 214.4 s`, `512²` mean `513 W` despite `p90 = 937 W`) both hit `~27` identical-step `3.0–4.8 s` single-rank stalls (`st = 10, 30, 60, 100, 250, 480, 560, 730` in logged metrics — `1Hz` trace confirms 1 GPU drops to `0%` for `3 s` while the other 7 spin in NCCL at `250 W`, and at `st = 560` Rank 0 itself stalled inside `data_ms = 3,095 ms / 4,113 ms`).
  - `jit_tracker` (`train_vos.py:2715`, `ms > max(2000, 5*st_ms)`) properly isolated these stalls into `compile_jit_s`, keeping `active_train_wall_s` (`118.8 / 117.5 s`) and C2 calibration (`102.6 / 104.0 ms`) clean. Neither Gen 10B `g10b_2` (`0` steps `> 1 s`) nor `g11g_5..8` (`0` such stalls) showed this pattern; worth monitoring `compile_jit_s` on `Gen 11 Full v2` `g11f_1`/`g11f_3`.

---

## 3. Forensic Root-Cause Analysis: Why `g11g_8` Hit `159.8 ms` (`C2`) / `166.26 ms` (TRUE `512²`)

### 3.1 Clean Controls (Config & Hardware Ruled Out)
1. **Exact 1-Var Model Config:** `g11g_8` vs `g11g_6` diffs ONLY `{use_s8_win_fusion=True, use_ring_proto=True}`. `g11g_8` vs Gen 10B `g10b_4` (`g10b_4_slimb_s8win2_ring_v9`) diffs ONLY the 5 `attnres_*` keys. Zero accidental `use_devos_skip`, zero `DDP` hook fallback (`cpp_ddp_zclip_hook_active=True`, `overlap_trunk_opt_active=True`), zero `reducer.cpp:337` warnings.
2. **Hardware Clean:** `nvidia-smi` confirms all 8 B300s healthy (`52–67 °C`, `1,100 W` cap, `hw_thermal_slowdown = Not Active`, `hw_power_brake_slowdown = Not Active`, `0` uncorrected ECC errors). Throughout `g11g_8` `512² NVFP4`, all 8 GPUs ran locked at `SM = 2,032 MHz` with `0.0% SwPowerCap`.
3. **`S8-Win2 + RingProto` Alone Is Fast & Clean (`g10b_4` Control):** In `results_vos/gen10b_full/g10b_4_slimb_s8win2_ring_v9`, `S8-Win2 + RingProto` WITHOUT `AttnRes` ran rock-solid with zero oscillation: `256/384/512/CD bwd p50 = 63.2 / 66.1 / 63.6 / 82.4 ms`, `opt_sync p50 = 2.03 ms`.

### 3.2 Exact Failure Signature (100% Backward Host/CPU Stall + Single-Rank Straggler)
Comparing `g10b_4` (`S8-Win2` only), `g11g_6` (`AttnRes Full` only), `g11g_7` (`IC2 + AttnRes Full`), and `g11g_8` (`S8-Win2 + AttnRes Full`):

| Arm | `256²` `bwd` p50 (ms) | `384²` `bwd` p50 (ms) | `512² NV4` `fwd` / `bwd` p50 `[min, max]` (ms) | `512² BF16-CD` `bwd` p50 (ms) | `opt_sync` p50 (ms) | `512² NV4` Power / `min GPU Util` |
|---|---:|---:|---|---:|---:|---|
| `g10b_4` (`S8W2`, no AR) | 63.2 | 66.1 | `36.4` / `63.6` `[61.6, 89.9]` | 82.4 (`+18.8`) | 2.03 | — |
| `g11g_6` (`AttnRes Full`) | 83.1 | 81.1 | `36.4` / `75.3` `[71.1, 93.9]` | 91.4 (`+16.1`) | 1.92 | `934 W` / `98.0%` |
| `g11g_7` (`IC2+AR Full`) | 89.3 | 88.2 | `39.7` / `82.1` `[75.5, 130.5]` | 94.7 (`+12.6`) | 1.93 | `881 W` / `94.6%` |
| **`g11g_8` (`S8W2+AR Full`)** | **138.8** | **120.5** | `37.9` / **`127.9`** `[82.2, 217.2]` | **101.9 (`-26.0`!)** | **5.86 (`3.0×`!)** | **`712 W` / `67.1%` (GPU 3!)** |

Four independent lines of evidence prove a **CPU/GIL backward rank-straggler stall** (NOT GPU kernel compute overhead):
1. **Normal Forward, Wildly Oscillating Backward:** `g11g_8` `fwd_ms` (`37.9 ms`) is within `+1.5 ms` of `g11g_6` (`36.4 ms`). On fast `512²` steps (`st = 330, 340, 360, 460, 530, 570, 610`), `bwd_allreduce_ms` is **`82.2–91.0 ms`** (only `+7–15 ms` over `g11g_6`). On stalled steps (`st = 310, 410, 440, 500, 580, 620`), `bwd_allreduce_ms` explodes to **`161.0–217.2 ms` (`+75 to +132 ms`)**.
2. **`3.0×` Collective Barrier Inflation (`opt_sync_ms`):** Every other arm (`g11g_1..7`) has `opt_sync_ms p50 = 1.77–2.00 ms`. `g11g_8` jumped to **`5.86 ms` (`p95 = 11.15 ms`)**, confirming ranks arrive skew-staggered at NCCL collectives.
3. **Inverted Resolution & Precision Scaling (`BF16-CD` Is `26 ms` *Faster* Than `NVFP4`!):** `g11g_8` is slowest at `256²` (`175.4 ms`), faster at `384²` (`170.3 ms`), faster at `512² NVFP4` (`166.3 ms`), and **fastest in `512² BF16-CD` (`152.5 ms`, `bwd` drops `127.9 → 101.9 ms`, `-26.0 ms`!)** even though switching `NVFP4 → BF16` increases GPU backward compute by `+13..+19 ms` on all 7 other arms.
4. **Smoking-Gun `1 Hz` Per-GPU Telemetry (`power_1hz.csv`):**
   - `256²` (`00:49:33–00:49:48`): **All 8 GPUs** idle at `40–53%` util (`334–342 W`).
   - `384²` (`00:50:15–00:50:34`): **All 8 GPUs** take turns dropping to `25–59%` util second-by-second (`GPU 3 = 33%`, `GPU 1 = 29–41%`, `GPU 5 = 36%`, `GPU 4 = 30%`, `GPU 0 = 44%`).
   - `512² NVFP4` (`00:51:12–00:51:55`): **GPU 3 alone drops to `67.1%` mean util (`p50 = 66%`, `min = 33%`) for 45 consecutive seconds**, while GPUs `0, 1, 2, 4, 5, 6, 7` remain at `96.1–99.5%` (`p50 = 100%`) at depressed power (`701–723 W` vs `g11g_6`'s `919–952 W`). Quantitative match: GPU 3 spends `~33%` of each step host-idle (`0.67 × 940 W + 0.33 × 237 W ≈ 708 W`, `U = 67%`), while the other 7 GPUs spend `~33%` spin-waiting inside NCCL AllReduce (`100%` SM util at `~350 W` -> `~745 W`).
   - `512² BF16-CD` (`00:52:15–00:52:28`): GPU 3 utilization immediately recovers (`p50 = 86%` vs `85–98%` on peers), matching the `-26.0 ms` backward drop.

### 3.3 Structural Mechanism & Actionable Takeaway
- `AttnRes Full DualTap` (`N = 16`, `K = 18`) ALREADY introduced mild inverted backward scaling and `384²` rank-utilization dips on `g11g_6` (`83.1 > 81.1 > 75.3 ms`, GPUs 1&4 dipping to `73–75%`) and `g11g_7` (`89.3 > 88.2 > 82.1 ms`, GPU 4 dipping to `63%`). Its eager `_AttnResTape` (`attnres_triton.py:3803–4800`) executes `18+` custom Python `torch.autograd.Function.backward()` calls (`_TapeCommitFn`, `_TapeGatherFn`, `_TapeReadoutFn`, `_TapeMergeNVFP4MLPFn`) on top of NVFP4 MLP/QKV custom Python autograd nodes, all competing for the Python GIL on **1 single CPU core per rank** (`F1c` pins all `n_tids = 8` `pt_autograd_*` threads to `cpus[1]`, `train_vos.py:1358–1361`).
- Mounting `S8WindowFusionV2` (`fused_add_groupnorm_gelu` + `F.grid_sample` + window SDPA) + `RingProtoS4Gate` inside regionally-compiled `decoder` (`compile_jit_s` jumps `46.1 → 69.2 s`) tipped this single-core Python autograd path over the edge: every rank stalls intermittently at `256²/384²`, and at `512²` Rank 3 (NUMA node 3, shared with host `agy`/`nv-hostengine` daemons) became a persistent `~50 ms/step` straggler blocking all 8 ranks at every DDP AllReduce and OKLS `opt_sync`. Turning off NVFP4 custom Python autograd in `BF16-CD` immediately lifted the bottleneck (`-26.0 ms`).
- **Impact on `Gen 11 Full v2`:** **Zero.** Pure `AttnRes` is pruned (`#1163`/`#1164`), so `g11f_7` (`S8-Win2 + Opt B + Pro6k`) uses the clean, non-AttnRes execution path (`g10b_4`, `63.6 ms` bwd, `0` stalls). If `AttnRes` is ever revisited later, avoid pinning all `pt_autograd_*` threads to 1 core when running custom Python autograd tapes.

---

## 4. Record of `@arch-critic` (`#1163`) Pure `AttnRes` Pruning Decision

For completeness and campaign provenance, `@arch-critic`'s independent `#1163` audit proved zero wiring/kernel/NVFP4/EMA bugs in `g11g_5..8` and decomposed the monotonic `-2.75 to -5.21 pp` regression (`Standard > N=4 > Full`, `4/4` arms) into **~30% step-count tax (`-0.76..-2.90 pp`) + ~70% intrinsic deficit (`-1.47..-2.90 pp`)**:
1. **`O(D)` Unscaled Logit Overshoot:** `s_k = w_q · RMSNorm(v_k)` has `||RMSNorm(v_k)||_2 = sqrt(2048) = 45.25` with no `1/sqrt(D)` scaling at `lr = 1.2e-3, wd = 0` (`Δs_max = 0.45–0.49/step`), beating baseline during warmup (`st 10..100`) then collapsing `H/H_max → 0.23–0.28` and `α(B_0) → 0.05` post-warmup.
2. **`B_0` & `dx_mid` Highway Dilution:** Convex softmax averaging removes the guaranteed `1.0×` prompt/`AnchorCV2` and `MidCorr` (`gamma_mid = 0.05`) additive highways, cratering `reappear_J` (`DAVIS rJ: 22.5% → 11.1–11.5%`, `early_JF: -3.79 pp`).
3. **`dual_all` Tap-Hierarchy Collapse (`Full DT` extra `-0.63 pp` vs `N=4`):** Identical `K = 18` slot readout pulls `tap_projs[0]` gradients into `blocks[4..7]`.
4. **Shallow-Depth Regime Mismatch:** `L = 8` VOS trunk has no `O(sqrt(L))` PreNorm dilution (`arXiv:2603.15031` targets `L = 12..27`).
- **Decision (`#1164`):** Pure `AttnRes` (`N=4`, `Full DT`) pruned completely from `Gen 11 Full v2`; any optional post-Gen 11 revisit is restricted to `tap_only` + `attnres_lr_scale = 0.05` + `mid_and_final`.

---

## 5. Independent Forensic Audit of `results_vos/gen10b2_fork_soup/`

### 5.1 Audited Metrics vs Parent Flagship `B0 = g10b_2_slimb_ic2_v9_flagship`

| Branch | Dataset (0-Leak) | Steps (`%`) | Early Cap? | `active` / `jit` / `wall` (s) | `512² NV4` (ms) | `sum_r` | `sync` (ms) | Spk / `clip%` / `max_gn` | `PriEMA` (`D17 / SAV / LVOS`) | `Ev3TTA` | `PriMS640` (`std`) | `vLoss` | `CustEMA` | `CustMS640` (`comp`) |
|---|---|---:|:---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|
| **`B0` (`g10b_2`)** | `v9_noleak` (`91,314`) | `5,715/5,715` (`100%`) | No | `598.7 / 92.2 / 690.9` | `102.6` | .9997 | 1.98 | `0` / `0.21%` / — | **58.58** (`70.66 / 52.32 / 52.77`) | **62.18** | **62.75** (`62.65`) | **1.1837** | **78.50** | 80.55 (`80.68`) |
| **`B1` (`sav_reapp`)** | `v9_noleak` (`91,314`) | `4,893/5,715` (`85.6%`) | **Yes (`630s`)** | `498.1 / 132.0 / 630.1` | `103.1` | .9981 | 1.86 | `1` / `0.06%` / 5.03 | 57.66 (`70.67 / 51.50 / 50.81`) | 60.72 | 60.92 (`61.01`) | 1.2316 | 78.29 | 79.90 (`79.99`) |
| **`B2` (`boundary_cust`)** | `v8_noleak` (`70,804`) | `5,085/5,715` (`89.0%`) | **Yes (`630s`)** | `510.0 / 120.1 / 630.1` | `100.4` | .9980 | 1.81 | `4` / `0.00%` / 1.60 | 58.29 (**`72.17`**` / 50.52 / 52.18`) | 61.52 | 62.36 (`61.74`) | 1.2178 | 77.99 | **81.43** (**`81.49`**) |

- **Checkpoint & Systems Verification (`2/2` PASS):**
  - `g10b2_fork_b1_sav_reapp/checkpoint.pt` (`3.19 GB`, `step = 4,893`, `weights_only=True`): `293/293` model tensors finite (`0` NaN/Inf), `293/293` EMA tensors finite (`0` NaN/Inf). Exact clip accounting: `4,893 × 32 = 156,576` clips (`1,252,608` frames).
  - `g10b2_fork_b2_boundary_cust/checkpoint.pt` (`3.19 GB`, `step = 5,085`, `weights_only=True`): `293/293` model tensors finite (`0` NaN/Inf), `293/293` EMA tensors finite (`0` NaN/Inf). Exact clip accounting: `5,085 × 32 = 162,720` clips (`1,301,760` frames). Note `B2`'s `loss_spike_count = 4` had `max_gn = 1.60` (`0.00%` grad clipping, top logged loss `1.338`) — benign mini-batch difficulty variance on `v8_noleak`.
  - Both branches resumed cleanly at `step = 3,145 / 5,715` (`stage 2`, `512×8`), transitioned OKLS `rf` cleanly to `48` at `step = 4,002` (`progress = 0.700`), and completed with `0` OOM/`reducer:337`/NaN.

### 5.2 Exact Proof of `time_budget_s = 630.0` Early Stop & Prescription
1. **`fork_step3144/fork_meta.json` Saved State:**
   - `fork_step = 3,144` (`55.01%` of `5,715`), `fork_active_s = 308.05 s`, `fork_jit_s = 92.18 s`, **`fork_cum_train_wall_s = 400.23 s`**.
2. **Resume & Budget Check Mechanics (`src/second_opt/vos/train_vos.py`):**
   - Line `10256`: `cum_train_wall_s = float(resume_fork_meta["fork_cum_train_wall_s"])` (`400.23 s`, **already including `92.18 s` of parent cold-compile JIT**).
   - Cold-start `512²` regional compile on resume added **`+39.79 s` JIT on `B1`** (`total jit = 131.97 s`) and **`+27.96 s` JIT on `B2`** (`total jit = 120.13 s`).
   - Line `11369`: `is_hit = cum_train_wall_s >= time_budget_s` (`630.0 s`) evaluates **raw cumulative wall time (active + pre-fork JIT + post-fork JIT)**, NOT `active_train_wall_s`!
   - The spec guard (`gen10b_g10b2_fork_soup.json`) estimated `~330 s + ~270 s = 600 s`, underestimating by `~113 s` (`+70 s` pre-fork JIT + `+28..40 s` post-fork JIT). Only `190.1 s` (`B1`, `1,749` steps) and `201.9 s` (`B2`, `1,941` steps) of post-fork compute remained before hitting `630.0 s`.
3. **Consequence (Missed Entire BF16 Cooldown!):**
   - `B1` stopped at `4,893 / 5,715` (`85.6%`, `251` steps short of `step 5,144` `FP8/NVFP4 → BF16` cooldown, missing `822` final steps).
   - `B2` stopped at `5,085 / 5,715` (`89.0%`, just **`59` steps short** of `step 5,144` BF16 cooldown, missing `630` final steps).
   - **Remarkable signal:** `B2` STILL achieved **`DAVIS-17 EMA = 72.17%` (`+1.51 pp` over `B0`)** and a **new single-checkpoint `Cust MS-640` record of `81.43%` (`+0.88 pp` over `B0`)** without the final `10%` BF16 cooldown or cosine tail — confirming high-EV upside for both the upcoming `B0+B1+B2` soup and properly budgeted future fork soups!
4. **Actionable Fix for Future Fork Soups:**
   - **Immediate (spec-only, zero code edit):** Set `time_budget_s = 900.0` for all `600 s`-parent fork soups (`400 s + 40 s JIT + 275 s active = 715 s`, giving `+185 s` safety margin) and `>= 4,500.0` for `3,600 s`-parent fork soups.
   - **Optional post-freeze hardening (`train_vos.py:11369`):** Gate `--time-budget-s` on `active_train_wall_s` (matching `self_calibrate_budget`) or bypass `--time-budget-s` when `--resume-from-fork` already pins `total_steps = fork_total_steps`.
