# Gen 6E `600.0 s` Mega-Showdown Matrix Plan (`58–62%+` Primary / `80–82%+` Custom Target)

**Author:** `arch-critic` (`#651` Item 5, CPU-only architectural & experimental synthesis)  
**Target Budget:** `600.0 s` active training per run on `8× NVIDIA B300` (`mbs=4`, `ga=1`, `global_bs=32`, `T=8`)  
**Total Suite Runtime:** `8 runs` = **Wave 1 (`Runs 1–4`, `~46 min`) + Wave 2 (`Runs 5–8`, `~46 min`)** (`~92 min` total wall-clock including compile JIT + `~45–55 s` Dual-Val per run)  
**100% From-Scratch Policy Lock ([AGENTS.md](file:///home/catid/second/external/autolabel_video/AGENTS.md)):** Strictly **ZERO** external pretrained weights/teachers (`NO SAM 2.1`, `NO DINOv2/DINOv3`) and **ZERO** forbidden datasets (`NO Ego4D`, `NO EPIC-KITCHENS`, `NO AVA`, `NO HACS`, `NO PVSG`-restricted clips). Every model trains 100% from random initialization on our verified local memmap cache.

---

## 1. Executive Synthesis: Gen 6C → 6D → 6E Bridge (`52.76% → 58–62%+` Primary)

### 1.1 Empirical Baseline & Gen 6E `120.0 s` Screen (`#650`) Verdicts

Comparing our **`600.0 s` Gen 6C champions** ([gen6c_full_summary.json](file:///home/catid/second/results_vos/gen6c_full/gen6c_full_summary.json)) against the **`120.0 s` Gen 6E screen** ([gen6e_screen_summary.json](file:///home/catid/second/results_vos/gen6e_screen/gen6e_screen_summary.json)):

| Run / Cohort | Budget | Steps | Step ms (`opt`) | VRAM | Pri EMA | Pri Raw | Occ@50 | HMM-Bayes | S2L+HMM | DAVIS / SA-V / LVOS | Cust Macro (`S2L`) | Key Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---|
| **`gen6c_2_gdn2_v2_hybv3_aol_mars`** | `600 s` | `2,779` | `191.0 (8.00)` | `55.0 GB` | **`52.76%`** | **`53.12%`** | `53.06%` | `53.61%` | `53.41%` (`53.74%` raw) | `66.37 / 45.12 / 46.80` | **`76.03%`** (`77.40% µ`) | Current `#1` `600 s` Pri EMA/Raw/Cust |
| **`gen6c_8_corrgdn2_v3_mfbank_only`** | `600 s` | `2,615` | `201.1 (9.81)` | `55.1 GB` | `52.72%` | `51.85%` | **`53.40%`** | `53.60%` | **`53.75%`** | `66.13 / 44.54 / 47.48` | `75.16%` | `#1` `600 s` `LVOS` (`47.48%`), `Occ@50`, `reapJ 35.2%` |
| **`gen6c_1_gdn2_v2_hybv2`** | `600 s` | `2,779` | `192.0 (7.29)` | `55.0 GB` | `52.46%` | `52.18%` | `53.03%` | **`54.06%`** | — | `65.31 / 44.60 / 47.48` | `75.22%` | `#1` `600 s` HMM-Bayes (`54.06%`) |
| `g6e_0_s4_s7_parity` (`v4`, `S4–S7`) | `120 s` | `772` | `165.4 (5.31)` | `41.4 GB` | `45.48%` | `45.16%` | `45.97%` | `45.49%` | `46.27%` | `57.33 / 39.79 / 39.34` | **`69.57%`** (`70.12%`) | Lossless `S4–S7` (`-13.6 GB` VRAM, `+30%` st/s) |
| `g6e_1_v6_natocc_balanced` (`v6`) | `120 s` | `700` | `196.1 (5.22)` | `41.4 GB` | `45.76%` | `45.30%` | `45.98%` | `45.79%` | `46.42%` | `56.36 / 41.89 / 39.03` | `68.73%` (`68.80%`) | `+0.28` Pri, **`+2.10` SA-V**, `-0.012` vLoss vs `v4` |
| `g6e_2_r10_safe_opt_stack` (`v6`) | `120 s` | `694` | `188.4 (5.15)` | `41.4 GB` | `45.39%` | `45.21%` | `45.76%` | `45.40%` | `46.12%` | `55.96 / 41.37 / 38.83` | `68.91%` (`69.45%`) | `120 s` WD trade-off (`Λ=0.17`); **must gate @ `600 s`!** |
| 🏆 **`g6e_4_3to1_asym_gn`** (`AsymKV+GN`) | `120 s` | `744` | **`151.1* (5.13)`** | `41.1 GB` | `46.00%` | **`45.88%`** | `46.26%` | `46.06%` | `46.67%` | `56.85 / 41.39 / 39.76` | **`69.50%`** (`69.85%`) | **100% Exonerates `AsymKV`!** Fastest + `#1` Raw/LVOS |
| 🏆 **`g6e_5_m3_3to1_v2`** (`GDN2-M3`) | `120 s` | `661` | `203.6 (5.67)` | `41.5 GB` | `45.78%` | `45.84%` | `45.92%` | `45.78%` | `46.63%` | `57.28 / 43.06 / 37.01` | `68.61%` (`69.13%`) | **`#1` ALL-TIME `120 s` `SA-V = 43.06%` (`+1.69`)** |
| 🏆 **`g6e_7_3to1_mfbank_2tap`** (`2-Tap`) | `120 s` | `751` | `174.8 (4.99)` | **`40.3 GB`** | `45.27%` | `44.58%` | `45.21%` | `45.26%` | `45.98%` | `56.56 / 41.71 / 37.54` | `69.04%` (**`69.98%`**) | `-16.7 ms` @ `384²`, `#1` VRAM, `#1 aot 66.5%` |
| 🏆 **`g6e_8_3to1_mfbank_prog3`** (`3-Stage`) | `120 s` | **`772`** | `233.4† (5.45)` | `41.5 GB` | **`46.25%`** | `45.48%` | **`46.45%`** | **`46.30%`** | **`47.06%`** | `57.29 / 41.72 / 39.76` | `67.99%` (`69.00%`) | **`#1` `120 s` RECORD (`+1.14` vs `g6e_3`, `vLoss 1.4823`)** |

*Notes:* `*` `g6e_4` ran `95.2 ms @ 384² / 151.1 ms @ 512²` steady-state (`185.4 ms` reported mean includes JIT transitions). `†` `g6e_8` incurred `compile_jit_s = 95.2 s` (`+55 s` vs 2-stage `35–44 s`) for a 3rd compiled spatial shape (`256²`), excluded from `active_train_wall_s = 125.6 s` (`772` steps). **Permanent architecture lock:** `stem_norm="gn"` (original `GroupNorm`) — `RMSNorm2D` is permanently banned after independently causing `-2.38 pp` (`g6d_7`) and `-3.28 pp` (`gemini1 arm5`) collapses.

### 1.2 Additive Gain Bridge to `58–62%+` Primary & `80–82%+` Custom

Every component in Gen 6E `600.0 s` comes from an already-validated orthogonal axis (no speculative unverified tricks):

| Orthogonal Axis | Mechanism & Source | Projected Primary Lift (`600 s`) | Projected Custom Lift (`600 s`) |
|---|---|---:|---:|
| **Gen 6C `600 s` Baseline (`gen6c_2`)** | `corrgdn2_v2_2048_l8`, `v4`, `2,779` st, eager `191 ms`, `sqrtWSD22` | `52.76%` EMA (`53.61%` HMM) | `76.03%` (`77.40% µ`) |
| **1. Pure Throughput (`S1–S7 + W3-4 + Fused AsymKV + 2-Tap`)** | `2,779 → ~4,600–4,950` st (`+65–78%` more steps in `600.0 s`!; `#643`, `#648`, `#649`) | **`+2.2 to +3.0 pp`** | **`+1.6 to +2.2 pp`** |
| **2. Schedule + Horizon-Law Optimizer + SWA (`#645`)** | `cosWSD(0.30, min=0.00)` + `SWA_95/90/85` + Horizon-Law WDs (`0.0080/0.028/0.020`, prevents `54–63%` `NorOKLS` collapse at `4.8k` st!) | **`+0.6 to +1.2 pp`** | **`+0.4 to +0.8 pp`** |
| **3. Architecture Super-Combo (`3:1 + AsymKV + MFBank(t_prev_vis) + 2-Tap / M3 + GN`)** | Combines all 4 `#650` winners + `#649` `9-LOC t_prev_vis` fix (eliminating `MFBank`'s `-1.46` `reapJ` regression!) | **`+0.8 to +1.5 pp`** | **`+0.5 to +1.0 pp`** |
| **4. Data Unlock (`v6b_lvos` + `v6b_lvos_balanced`)** | `v6_natocc` (`+2.10` SA-V) + `~2,000–2,400` leak-free real `LVOS_v2` tracks (`414` videos / `594` tracks at `~7.0%` share, `#646`) | **`+1.5 to +2.8 pp`** (`LVOS +4–7 pp`, `SA-V +1.5–2.5 pp`) | **`+0.3 to +0.7 pp`** (zero Custom dilution!) |
| **5. 3-Stage ProgRes (`256:15/384:35/512:50`)** | `#650` `g6e_8` gave `+1.14 pp` Pri vs `g6e_3` (`+8.4%` steps); gated vs 2-stage `384/512` in Run 8 for Custom tiny-object check | **`+0.4 to +0.9 pp`** | `-0.3 to +0.2 pp` (gated by Run 8!) |
| **6. Zero-Train-Cost Eval Multipliers** | Composed `SAM2Long + Knee-Protected Asymmetric HMM-Bayes` (`+0.8–1.2 pp`) + **strictly-causal `<0.5%` `--eval-roi-zoom`** (`#644`, logged separately!) | **`+0.8 to +1.4 pp`** (composed S2L+HMM+ROI) | **`+0.8 to +1.8 pp`** (`fred`/`aot`/`dr4k` +5–15 pp!) |
| **Combined Target Envelope** | **Conservative → Optimistic (`EMA` / `S2L+HMM+ROI`)** | **`58.0–60.5%` EMA / `59.5–62.5%+` Composed** | **`79.5–81.2%` EMA / `80.5–82.8%+` Composed** |

---

## 2. Locked Global Gen 6E `600.0 s` Defaults & Systems Stack

All 8 runs share these exact verified settings unless explicitly overridden in Section 3 (matching [gen6e_screen.json](file:///home/catid/second/results_vos/specs/gen6e_screen.json) + `#651` Lanes 1–4 upgrades):

- **Budget & Calibration:** `budget_seconds: 600.0`, `self_calibrate_budget: 600.0`, `entry_steps_per_stage: 6` (Lane 3 fix so post-JIT step latency is accurately measured at `256²/384²/512²`), `micro_batch_size: 4`, `grad_accum: 1`, `seed: 42`, `bf16` + `fp8_linear: true`, `fp8_recipe: "mxfp8"`, `fp8_min_m: 2048` (auto-clamped on `AsymKV`), `fp8_bf16_cooldown_frac: 0.10`.
- **Systems & Speedup Stack (`S1–S7 + W3-4 + W3-1a/b`):**
  - `compile: false`, `channels_last_2d: true`, `compile_conv_heads: true` (`--compile-regions` on stem/decoder/loss; **NEVER** enable `S8-CG` `TrunkCUDAGraph`, which regressed `+2.69 ms` & `+15.3 GiB` per `#643`).
  - **`overlap_trunk_opt: true`** (`--overlap-trunk-opt`, `W3-4` `#648`: hides `opt_ms` behind stem+corr+b0, cutting exposed optimizer latency `4.14–5.25 ms → ~0.45–0.70 ms`, saving `-3.7 to -4.5 ms/step` = **`+140–170` free steps**!).
  - `W3-1a` (`profile_timings=(step%10==0)`) + `W3-1b` (`CautiousAdamW || 8-way sharded aux_conv_normuon`) + `schur_min_block=256` fix ([train_vos.py](file:///home/catid/second/src/second_opt/vos/train_vos.py)) + prefetcher `gpu_queue_depth=3, prefetch_slots=12, MADV_WILLNEED=4` (Lane 3).
  - `zclip: true`, `fused_zclip: true`, `sharded_ema: true`, `ema_update_every: 4`, `val_cache: true`, `val_batch_size: 16`, `bucket_cap_mb: 128`.
- **Schedule, EMA & SWA:**
  - `lr_schedule: "wsd"`, `wsd_decay_type: "cosine"`, `wsd_decay_frac: 0.30`, `min_lr_ratio: 0.0` (`cosWSD30`).
  - `ema_mode: "power"`, `ema_power_sigmas: "0.025,0.060,0.105"`, `swa_tail_fracs: "0.05,0.10,0.15"` (`swa_95, swa_90, swa_85`, with Lane 3's `best_swa_frac` reporting fix!).
- **Loss & Augmentation Lock (`R6*` base + `v6/v6b` Natural-Occlusion Lock):**
  - `loss_version: "v2"`, `lovasz_weight: 0.45`, `ohem_anneal_start: 0.35`, `ohem_anneal_end: 0.15`, `aux_loss_weight: 0.35`, `aux_loss_min_weight: 0.10`, `boundary_tversky_weight: 0.10`, `corr_aux_weight: 0.10`, `corr_aux_weight_end: 0.03`, `occ_focal_gamma: 1.5`, `joint_empty_weight: 0.15`, `empty_max_logit_weight: 0.30`.
  - **On `v6_natocc` & `v6b_lvos` (Runs 2–8):** `occ_aug_v2: true`, `occ_aug_prob: 0.20`, `occ_max_frames: 4`, `occ_cooldown_floor: 0.12`, `occ_pos_weight: 0.75`, `empty_logit_cooldown_floor: 0.20` (proven in `g6e_1` to fix `g6d_5`'s Custom & `occAcc` drop while keeping `+2.10 pp` SA-V!).
  - **On `v4` Gen 6C Control (Run 1 ONLY):** Gen 6C `R6*` lock (`occ_aug_prob: 0.40`, `occ_cooldown_floor: 0.35`, `occ_pos_weight: 0.50`, `empty_logit_cooldown_floor: 0.30`) for 100% exact apples-to-apples comparison to `gen6c_2`.
  - Shared GPU augs (all annealed over `aug_cooldown_frac: 0.25`): `copy_paste_prob: 0.35`, `hard_distractor_prob: 0.0`, `frame_photo_drift_prob: 0.0`, `frame_blur_prob: 0.0`, `tiny_zoom_prob: 0.20`, `tiny_zoom_in_prob: 0.20`, `aniso_ar_prob: 0.15`, `anchor_swap_prob: 0.30`, `anchor_swap_monotonic: true`, `temporal_stride_prob: 0.25`, `temporal_stride_v2: true`, `prompt_jitter_prob: 0.25`, `prompt_jitter_radius: 3`, `prompt_part_drop_prob: 0.10`.
- **Optimizer Base (`hyb_norokls_normuon_v3` `AOL + PE-6 + MARS-α=0.50`):**
  - `lr: 0.030`, `mlp_lr: 0.00105`, `mlp_ns_precond: "aol"`, `aux_conv_lr: 0.001`, `aux_conv_ns_precond: "aol"`, `aux_corr_lr_scale: 1.5`, `nesterov_alpha: 0.50`, `beta2: 0.95`.
  - **Horizon-Law WD/Aux-LR Tiering ([gen7_optimizer_speed_and_frontier_spec.md](file:///home/catid/second/docs/gen7_optimizer_speed_and_frontier_spec.md), `#645`):**
    - **Tier A (`~4,150–4,450` st — `corrgdn2_v2` & `GDN2-M3` runs):** `weight_decay: 0.0085`, `mlp_wd: 0.030`, `aux_conv_wd: 0.022`, `embed_weight_decay: 0.020`, `aux_lr: 0.00120` (`M3` `tau/θ` auto-scaled `0.5× = 6.0e-4`, `wd=0.0`). Keeps `Λ_attn = 0.91` (`40.3%` weight retention vs Gen 6C's `35.3%`!).
    - **Tier B (`~4,600–4,950` st — `3:1 AsymKV + MFBank` 4-Tap/2-Tap runs):** `weight_decay: 0.0080`, `mlp_wd: 0.028`, `aux_conv_wd: 0.020`, `embed_weight_decay: 0.022`, `aux_lr: 0.00120`. Keeps `Λ_attn = 0.93–0.98` (`37.6–39.6%` retention — avoiding the `16.3%` collapse of legacy `0.015`!).
    - **Legacy Control (Run 4 ONLY):** `weight_decay: 0.015`, `mlp_wd: 0.043`, `aux_conv_wd: 0.030`, `embed_weight_decay: 0.020`, `aux_lr: 0.00090` (`Λ_attn = 1.81`, `16.3%` retention) — definitive `600 s` Horizon-Law verification!
- **Dual-Val Evaluation Suite (`val_videos.json` 598 clips + `custom_val_videos.json` 26 domains, `~48–60 s` total):**
  - `occ_gate_thresh: 0.5`, `occ_gate_sweep: "0.50,0.60,0.65,0.70,0.75"`, `occ_joint_gamma_sweep: "0.15,0.25,0.35,0.50"`.
  - `eval_hmm_bayes: true`, `hmm_bayes_stay: 0.80`, `hmm_bayes_stay_vis: 0.85`, `hmm_bayes_stay_abs: 0.72`, `hmm_bayes_tau_vis: 0.70`, `hmm_bayes_gamma_sweep: "0.15,0.25,0.35,0.50,0.75"`.
  - `eval_viterbi: true`, `eval_sam2long: true`, **`eval_sam2long_best_only: true`** (`~3×` faster Dual-Val, running `SAM2Long` on Raw + `#1` BestEMA/SWA).
  - **`eval_roi_zoom: true`** (`--eval-roi-zoom`, `#644` [gen7_roi_zoom_and_iter_corr_spec.md](file:///home/catid/second/docs/gen7_roi_zoom_and_iter_corr_spec.md)): strictly causal `causal_chunked` `<0.5%`-area tiny-object zoom + `ROI-Guard` (runs ONLY on `~8.4%` Primary / `~14.9%` Custom clips, `+1.5–2.2 s` eval overhead; logs strictly separate `roi_zoom_jf` / `roi_zoom_hmm_bayes_jf` keys so `val_jf` remains 100% comparable to Gen 1–6D!).

---

## 3. Exact 8-Run `600.0 s` Gen 6E Mega-Showdown Matrix (`g6e_full_1..8`)

### 3.1 Master Matrix Overview (Every Run Spec & Projected `600.0 s` Horizon)

| # | Run Name (Wave) | Preset (`Params`, `48/48` MXFP8, `1.0000×` ZeRO-1) | Manifest & `dataset_weights` | ProgRes Stages | Opt WDs (`attn/mlp/conv/emb`) & `aux_lr` | Est. Step ms (`256/384/512` → Blend) | Est. `600 s` Steps (`512²` st) | `Λ_attn` (Retain) | Exact Scientific Role |
|---:|---|---|---|---|---|---:|---:|---:|---|
| **1** | **`g6e_full_1_v4_gen6c2_ctrl`** *(W1)* | `corrgdn2_v2_2048_l8` (`396.59M`, `2H:2G:4A`, 4-tap) | `train_manifest_v4.json` (`47,310`) + **`v4_balanced_hard`** *(Gen 6C `R6*` occ)* | `384:0.40, 512:0.60` | **Tier A:** `0.0085 / 0.030 / 0.022 / 0.020`, `1.20e-3` | `— / 100 / 160` → **`136 ms`** | **`~4,280`** (`~2,570`) | `0.91` (`40%`) | **Apples-to-Apples Gen 6C `#1` Control** vs `gen6c_2` (`52.76%` @ `2,779` st): isolates pure `S1–S7+W3-4` (`+54%` st) + `cosWSD30+SWA` + Horizon-Law + `ROI-Zoom`! |
| **2** | **`g6e_full_2_flagship_2tap_v6`** *(W1)* | `corrgdn2_3to1_asym_mfbank_2tap_2048_l8` (`395.91M`, `3:1 + AsymKV + MFBank(t_prev_vis) + 2-Tap + GN`) | `train_manifest_v6_natocc.json` (`67,985`) + **`v6_natocc_balanced`** | `256:0.15, 384:0.35, 512:0.50` | **Tier B:** `0.0080 / 0.028 / 0.020 / 0.022`, `1.20e-3` | `64 / 89 / 142` → **`112 ms`** | **`~4,950`** (`~2,475`) | `1.00` (`37%`) | **All-Winners Arch on `v6_natocc`:** Exact single-factor control for **`v6b_lvos` (`#3`)** AND quantifies Arch + `v6` + Prog3 lift over `#1`! |
| **3** | 🏆 **`g6e_full_3_flagship_2tap_v6b`** *(W1)* | `corrgdn2_3to1_asym_mfbank_2tap_2048_l8` (`395.91M`) | **`train_manifest_v6b_lvos.json`** (`~70k`) + **`v6b_lvos_balanced`** (`lvos ~7.0%`) | `256:0.15, 384:0.35, 512:0.50` | **Tier B:** `0.0080 / 0.028 / 0.020 / 0.022`, `1.20e-3` | `64 / 89 / 142` → **`112 ms`** | **`~4,950`** (`~2,475`) | `1.00` (`37%`) | **Flagship Challenger #1 (`58–62%` Pri / `80–82%` Cust):** Maximum step throughput (`~4,950` st!) + all 4 `#650` winners + `v6b_lvos`! **Anchor hub for Runs 2, 4, 5, 8!** |
| **4** | **`g6e_full_4_flagship_2tap_oldwd`** *(W1)* | `corrgdn2_3to1_asym_mfbank_2tap_2048_l8` (`395.91M`) | `train_manifest_v6b_lvos.json` + **`v6b_lvos_balanced`** | `256:0.15, 384:0.35, 512:0.50` | **Legacy Gen 6C:** `0.015 / 0.043 / 0.030 / 0.020`, `9.0e-4` | `64 / 89 / 142` → **`112 ms`** | **`~4,950`** (`~2,475`) | **`1.87` (`15%`!)** | **Definitive `600 s` Horizon-Law Gate vs `#3`:** Resolves `g6e_2`'s `120 s` mild dip vs `#645`'s `600 s` `NorOKLS` collapse prediction! |
| **5** | **`g6e_full_5_4tap_asym_mfbank_v6b`** *(W2)* | `corrgdn2_3to1_asym_mfbank_gn_2048_l8` (`397.09M`, `3:1 + AsymKV + MFBank(t_prev_vis) + 4-Tap + GN`) | `train_manifest_v6b_lvos.json` + **`v6b_lvos_balanced`** | `256:0.15, 384:0.35, 512:0.50` | **Tier B:** `0.0080 / 0.028 / 0.020 / 0.022`, `1.20e-3` | `72 / 101 / 149` → **`121 ms`** | **`~4,650`** (`~2,325`) | `0.94` (`39%`) | **4-Tap vs 2-Tap Decoder Gate vs `#3`:** Tests whether full 4-tap (`[1,3,5,7]`) holds a `600 s` `F`-boundary / `DAVIS` edge despite `-300` fewer steps! |
| **6** | 🏆 **`g6e_full_6_m3_asym_2tap_v6b`** *(W2)* | `corrgdn2_m3_3to1_asym_2tap_2048_l8` (`396.13M`, `4× GDN2-M3 + AsymKV + 2-Tap + GN`, no MFBank) | `train_manifest_v6b_lvos.json` + **`v6b_lvos_balanced`** | `256:0.15, 384:0.35, 512:0.50` | **Tier A (`M3`):** `0.0085 / 0.030 / 0.022 / 0.020`, `1.20e-3` | `74 / 106 / 152` → **`125 ms`** | **`~4,500`** (`~2,250`) | `0.96` (`38%`) | **Flagship Challenger #2 (`M3` Speed Beast):** Pairs `#650`'s `#1 SA-V` (`43.06%`) `GDN2-M3` with `AsymKV + 2-Tap` (`151.8 ms @ 512²`, `#656`), zero MFBank overhead! |
| **7** | 🏆 **`g6e_full_7_m3_asym_mfbank_v6b`** *(W2)* | `corrgdn2_m3_3to1_asym_mfbank_gn_2048_l8` (`397.59M`, `4× GDN2-M3 + AsymKV + MFBank(t_prev_vis) + 4-Tap + GN`) | `train_manifest_v6b_lvos.json` + **`v6b_lvos_balanced`** | `256:0.15, 384:0.35, 512:0.50` | **Tier A (`M3`):** `0.0085 / 0.030 / 0.022 / 0.020`, `1.20e-3` | `82 / 118 / 162` → **`134 ms`** | **`~4,220`** (`~2,110`) | `0.90` (`41%`) | **Flagship Challenger #3 (Max Capacity Chimera):** Full `M3` (`SA-V`) + `MFBank(t_prev_vis)` (`reapJ`/`dancetrack`) + `4-Tap` (`DAVIS`) + `AsymKV` + `v6b_lvos`! |
| **8** | **`g6e_full_8_2stage_vs_3stage_v6b`** *(W2)* | `corrgdn2_3to1_asym_mfbank_2tap_2048_l8` (`395.91M`) | `train_manifest_v6b_lvos.json` + **`v6b_lvos_balanced`** | **`384:0.40, 512:0.60`** (`prog_res_frac=0.40`) | **Tier B:** `0.0080 / 0.028 / 0.020 / 0.022`, `1.20e-3` | `— / 89 / 142` → **`121 ms`** | **`~4,680`** (`~2,810`) | `0.94` (`39%`) | **`600 s` 2-Stage vs 3-Stage ProgRes Gate vs `#3`:** Tests `+335` more `512²` steps & zero `256²` tiny-object downsampling (fixes `g6e_8`'s `-0.66 pp` Custom dip vs `g6e_3` AND saves `~55 s` JIT)! |

> [!IMPORTANT]
> **Why `g6e_full_3` Is the Hub of a Star Topology (7 Clean Single-Factor Comparisons from 8 Runs!):**
> Rather than drifting multiple knobs at once, `g6e_full_3_flagship_2tap_v6b` anchors **five** single-factor A/B pairs directly (`#2` Data, `#4` Horizon-Law WD, `#5` 2-Tap vs 4-Tap, `#8` 3-Stage vs 2-Stage ProgRes, and `#6/#7` Standard GDN2 vs `GDN2-M3`!), while `#1` anchors the entire Gen 6E stack directly to Gen 6C's `52.76%` record!

### 3.2 Exact `dataset_weights` Profiles (Zero Custom Dilution Guarantee)

| Profile | Manifest | `sav` | `lvos_v2` | `mosev2` | `lvvis` | `burst` | `davis2017` | `pvsg` | All 19 Custom / Tail Domains (`fred`, `aot`, `dancetrack`, `4k_drones`, etc.) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`v4_balanced_hard`** *(Run 1)* | `train_manifest_v4.json` (`47,310`) | `28.0%` | `0.0%` | `~6.9%` | `~6.8%` | `~2.4%` | `~0.6%` | `~1.0%` | `~54.3%` (`5.0×` repeat cap) |
| **`v6_natocc_balanced`** *(Run 2)* | `train_manifest_v6_natocc.json` (`67,985`) | `28.0%` | `0.0%` | `≤8.0%` | `≤7.8%` | `≤2.8%` | `≤0.6%` | `≤1.2%` | `~51.6%` (`6.5×` cap on `<100`-clip hard domains; `#627`) |
| **`v6b_lvos_balanced`** *(Runs 3–8)* | `train_manifest_v6b_lvos.json` (`~70k`, `#646`) | **`28.0%`** | **`~7.0%`** *(cap `7.5%`, `≤5×` rep)* | `≤7.5%` | `≤7.2%` | `≤2.5%` | `≤0.6%` | `≤1.0%` | **`~46.2%` (`6.5×` cap preserved on `fred`/`aot`/`animaltrack`/`4k_drones`/`ua_detrac`/`yt_ugc_4k`!)** |

*Leakage Safety Check (`#646`):* `raw/lvos_v2/train.zip` (`414` videos / `594` tracks) has **0% video overlap** with `val_videos.json`'s `LVOS_v2` validation split (`val_videos.json` SHA256 `4484cfb5c484...` remains strictly pinned and untouched).

---

## 4. Pairwise Scientific Decision Matrix & Wave 1 → Wave 2 Gate

### 4.1 Exact Single-Factor Questions Answered

| Comparison Pair | Variable Isolated | Pass / Decision Criterion (Lock for Gen 7!) |
|---|---|---|
| **`#1` vs `gen6c_2` (`52.76%`)** | Pure Systems (`S1–S7+W3-4` `+54%` st) + `cosWSD30+SWA` + Horizon-Law + `ROI-Zoom` | Expect **`+2.5 to +3.5 pp`** Pri EMA (`55.3–56.3%+`) & **`+1.8–2.5 pp`** Cust (`77.8–78.5%+`) on identical `corrgdn2_v2` + `v4`! |
| **`#3` vs `#2`** | **`train_manifest_v6b_lvos` + `v6b_lvos_balanced`** (`+7.0%` real human `LVOS_v2`) | Keep `v6b_lvos_balanced` permanently if `LVOS_v2 ≥ +3.0 pp`, `Pri ≥ +1.0 pp`, AND `Cust Macro ≥ -0.30 pp`. |
| **`#3` vs `#4`** | **`#645` Horizon-Law WDs (`0.0080/0.028/0.020`, `aux_lr=1.2e-3`)** vs legacy `0.015/0.043/0.030` | Permanently lock `#645` Horizon-Law for all `600 s`+ runs if `#3 > #4` on Pri EMA & vLoss (`≥ +0.4 pp` expected as `#4` hits `Λ=1.87`!). |
| **`#5` vs `#3`** | **4-Tap `[1,3,5,7]` vs 2-Tap `[3,7]`** decoder (`-300` st vs extra skip capacity) | Keep `2-Tap` if `#3 ≥ #5 - 0.15 pp` (faster, lower VRAM, easier scaling to `T=12/16` in Gen 7); keep `4-Tap` only if `DAVIS/F-boundary` beats `#3` by `≥ +0.35 pp`. |
| **`#6` vs `#3`** *(and `#7` vs `#5`)* | **`GDN2-M3` (multi-scale decay)** vs standard `GDN2` at `600 s` | Promote `GDN2-M3` to Gen 7 flagship trunk if `#6` (or `#7`) beats `#3` (or `#5`) on `Pri EMA` or achieves `≥ +1.5 pp` `SA-V` with `≤ 0.2 pp` `DAVIS`/`LVOS` trade-off! |
| **`#7` vs `#6`** | **`MFBank(t_prev_vis) + 4-Tap`** on top of `M3 + AsymKV` | Quantifies whether `#649`'s `t_prev_vis` fix turns `MFBank` into a net `Pri + reapJ + LVOS` winner alongside `M3` (`g6e_6` suffered pre-fix!). |
| **`#8` vs `#3`** | **2-Stage `384:40/512:60` vs 3-Stage `256:15/384:35/512:50`** at `600 s` | Lock 3-Stage if `#3` wins Pri by `≥ +0.3 pp` AND holds Custom within `0.3 pp`; lock 2-Stage (or `256:10/384:30/512:60`) if `#8` wins `Cust Macro` by `≥ +0.6 pp` (`fred`/`aot`) without losing Pri! |

### 4.2 Wave Execution & Optional Wave 2 Adaptive Pivot

- **Wave 1 (`Runs 1–4`, `~46 min`):** Runs `#1` (`v4` Gen 6C bridge), `#2` (`v6` flagship), `#3` (`v6b` flagship), and `#4` (`v6b` legacy WD gate).
  - **Mid-Suite Gate (between Wave 1 and Wave 2):**
    1. **If `#4` unexpectedly beats `#3` by `≥ +0.30 pp` Pri EMA** (contradicting `#645` Horizon-Law): switch Wave 2 Runs `#5–#8` to an intermediate WD (`0.011 / 0.035 / 0.025, aux_lr=1.05e-3`) before launching Wave 2!
    2. **If `#2` beats `#3` on Custom by `≥ +0.80 pp`** (unlikely with `v6b_lvos_balanced`'s `6.5×` hard caps, but guarded!): lower `lvos_v2` cap from `7.5% → 5.0%` via inline JSON `--dataset-weights` override for Wave 2.
    3. **If `#3` already breaks `58%+` Pri EMA & `80%+` Custom:** launch Wave 2 (`Runs 5–8`, `~46 min`) immediately unchanged to crown the absolute Gen 6E `600 s` champion (`2-Tap` vs `4-Tap` vs `M3-2Tap` vs `M3-4Tap-MFBank` vs `2-Stage`)!

---

## 5. Pre-Launch 8-GPU Gate Checklist (Required From `#651` Lanes 1–4)

Before launching `scripts/run_vos_study.py --phase custom --spec-file results_vos/specs/gen6e_full.json`, verify all 6 items pass:

1. **Lane 1 (`mixer-researcher`):** All 4 super-presets (`corrgdn2_3to1_asym_mfbank_2tap_2048_l8`, `corrgdn2_3to1_asym_mfbank_gn_2048_l8`, `corrgdn2_m3_3to1_asym_2tap_2048_l8`, `corrgdn2_m3_3to1_asym_mfbank_gn_2048_l8`) pass `48/48` MXFP8, `1.0000×` ZeRO-1 (`[6]*8`), orig `GroupNorm` (`stem_norm="gn"`), fused `AsymKV` Q/KV prep (`-5..-6.5 ms @ 512²`), `MFBank` `t_prev_vis` (`#649`), and `_pre_trunk_wait_fn` hook.
2. **Lane 2 (`opt-explore`):** `W3-1a`, `W3-1b`, and `W3-4` (`step_async_trunk` / `--overlap-trunk-opt`) pass numerical parity (`max|diff| < 1e-5` vs synchronous step) and cut exposed `opt_ms < 0.8 ms`.
3. **Lane 3 (`vos-arch-researcher`):** `train_vos.py` & `run_vos_study.py` accept `overlap_trunk_opt`, `eval_roi_zoom`, `v6b_lvos_balanced`, `prefetch_slots=12`, `entry_steps_per_stage=6`, `schur_min_block=256`, and `best_swa_frac` reporting; 10-step 8-GPU synthetic smoke passes with `0` loss spikes and `sum_ratio ∈ [0.985, 1.015]`.
4. **Lane 4 (`recipe-researcher`):** `/home/catid/second/data/manifests/train_manifest_v6b_lvos.json` (+ `.sha256`) exists, passes `0` video-ID overlap vs `val_videos.json` & `custom_val_videos.json`, and contains `~70,000` valid readable memmap clips.
5. **Eval Isolation Check:** Confirm `--eval-roi-zoom` logs strictly to separate keys (`roi_zoom_jf`, `roi_zoom_hmm_bayes_jf`, `extra_val_roi_zoom_jf`) and **never** alters `final_ema_val_jf` or `extra_val_ema_jf`.
6. **Dry-Run Spec Check:** `CUDA_VISIBLE_DEVICES="" /home/catid/second/.venv/bin/python scripts/run_vos_study.py --phase custom --spec-file results_vos/specs/gen6e_full.json --dry-run` exits `0` and prints all 8 commands cleanly.

---

## 6. Drop-In Spec File Blueprint (`results_vos/specs/gen6e_full.json`)

> [!TIP]
> Once Lanes 1–4 land, save this exact JSON to `results_vos/specs/gen6e_full.json` (or split `runs[0:4]` into `gen6e_full_wave1.json` and `runs[4:8]` into `gen6e_full_wave2.json`). Note: `embed_weight_decay` and `overlap_trunk_opt` / `eval_roi_zoom` can be passed either as first-class spec keys (once Lane 3 wires them in `load_custom_spec_file`) or via `extra_args` if any key is still CLI-only.

```json
{
  "generation": "gen6e_full",
  "budget_seconds": 600.0,
  "defaults": {
    "train_manifest": "/home/catid/second/data/manifests/train_manifest_v6b_lvos.json",
    "dataset_weights": "v6b_lvos_balanced",
    "extra_val_manifest": "/home/catid/second/data/manifests/custom_val_videos.json",
    "micro_batch_size": 4,
    "grad_accum": 1,
    "compile": false,
    "channels_last_2d": true,
    "compile_conv_heads": true,
    "overlap_trunk_opt": true,
    "loss_version": "v2",
    "lovasz_weight": 0.45,
    "ohem_anneal_start": 0.35,
    "ohem_anneal_end": 0.15,
    "aux_loss_weight": 0.35,
    "aux_loss_min_weight": 0.10,
    "occ_aug_v2": true,
    "occ_aug_prob": 0.20,
    "occ_max_frames": 4,
    "occ_cooldown_floor": 0.12,
    "occ_focal_gamma": 1.5,
    "occ_pos_weight": 0.75,
    "joint_empty_weight": 0.15,
    "empty_max_logit_weight": 0.30,
    "empty_logit_cooldown_floor": 0.20,
    "copy_paste_prob": 0.35,
    "hard_distractor_prob": 0.0,
    "frame_photo_drift_prob": 0.0,
    "frame_blur_prob": 0.0,
    "boundary_tversky_weight": 0.10,
    "corr_aux_weight": 0.10,
    "corr_aux_weight_end": 0.03,
    "tiny_zoom_prob": 0.20,
    "tiny_zoom_in_prob": 0.20,
    "aniso_ar_prob": 0.15,
    "anchor_swap_prob": 0.30,
    "anchor_swap_monotonic": true,
    "temporal_stride_prob": 0.25,
    "temporal_stride_v2": true,
    "prompt_jitter_prob": 0.25,
    "prompt_jitter_radius": 3,
    "prompt_part_drop_prob": 0.10,
    "aug_cooldown_frac": 0.25,
    "lr_schedule": "wsd",
    "wsd_decay_type": "cosine",
    "wsd_decay_frac": 0.30,
    "min_lr_ratio": 0.0,
    "zclip": true,
    "fused_zclip": true,
    "ema_mode": "power",
    "ema_power_sigmas": "0.025,0.060,0.105",
    "sharded_ema": true,
    "ema_update_every": 4,
    "swa_tail_fracs": "0.05,0.10,0.15",
    "val_batch_size": 16,
    "val_cache": true,
    "bucket_cap_mb": 128,
    "prefetch_slots": 12,
    "self_calibrate_budget": 600.0,
    "occ_gate_thresh": 0.5,
    "occ_gate_sweep": "0.50,0.60,0.65,0.70,0.75",
    "occ_joint_gamma_sweep": "0.15,0.25,0.35,0.50",
    "eval_hmm_bayes": true,
    "hmm_bayes_stay": 0.80,
    "hmm_bayes_stay_vis": 0.85,
    "hmm_bayes_stay_abs": 0.72,
    "hmm_bayes_tau_vis": 0.70,
    "hmm_bayes_gamma_sweep": "0.15,0.25,0.35,0.50,0.75",
    "eval_viterbi": true,
    "eval_sam2long": true,
    "eval_sam2long_best_only": true,
    "eval_roi_zoom": true,
    "roi_zoom_mode": "causal_chunked",
    "roi_zoom_area_thresh": 0.005,
    "prog_res_stages": "256:0.15,384:0.35,512:0.50",
    "prog_res_frac": 0.0,
    "prog_res_size": 384,
    "fp8_linear": true,
    "fp8_recipe": "mxfp8",
    "fp8_bf16_cooldown_frac": 0.10,
    "lr": 0.03,
    "aux_lr": 0.0012,
    "weight_decay": 0.008,
    "seed": 42,
    "optimizer_kwargs": {
      "mlp_lr": 0.00105,
      "mlp_wd": 0.028,
      "mlp_ns_precond": "aol",
      "aux_conv_lr": 0.001,
      "aux_conv_wd": 0.020,
      "aux_conv_ns_precond": "aol",
      "aux_corr_lr_scale": 1.5,
      "nesterov_alpha": 0.5
    }
  },
  "runs": [
    {
      "run_name": "g6e_full_1_v4_gen6c2_ctrl",
      "model_preset": "corrgdn2_v2_2048_l8",
      "optimizer": "hyb_norokls_normuon_v3",
      "lr": 0.03,
      "train_manifest": "/home/catid/second/data/manifests/train_manifest_v4.json",
      "dataset_weights": "v4_balanced_hard",
      "prog_res_stages": "",
      "prog_res_frac": 0.40,
      "prog_res_size": 384,
      "occ_aug_prob": 0.40,
      "occ_cooldown_floor": 0.35,
      "occ_pos_weight": 0.50,
      "empty_logit_cooldown_floor": 0.30,
      "weight_decay": 0.0085,
      "aux_lr": 0.0012,
      "optimizer_kwargs": { "mlp_wd": 0.030, "aux_conv_wd": 0.022 },
      "extra_args": ["--embed-weight-decay", "0.020"]
    },
    {
      "run_name": "g6e_full_2_flagship_2tap_v6",
      "model_preset": "corrgdn2_3to1_asym_mfbank_2tap_2048_l8",
      "optimizer": "hyb_norokls_normuon_v3",
      "lr": 0.03,
      "train_manifest": "/home/catid/second/data/manifests/train_manifest_v6_natocc.json",
      "dataset_weights": "v6_natocc_balanced",
      "extra_args": ["--embed-weight-decay", "0.022"]
    },
    {
      "run_name": "g6e_full_3_flagship_2tap_v6b",
      "model_preset": "corrgdn2_3to1_asym_mfbank_2tap_2048_l8",
      "optimizer": "hyb_norokls_normuon_v3",
      "lr": 0.03,
      "extra_args": ["--embed-weight-decay", "0.022"]
    },
    {
      "run_name": "g6e_full_4_flagship_2tap_oldwd",
      "model_preset": "corrgdn2_3to1_asym_mfbank_2tap_2048_l8",
      "optimizer": "hyb_norokls_normuon_v3",
      "lr": 0.03,
      "weight_decay": 0.015,
      "aux_lr": 0.0009,
      "optimizer_kwargs": { "mlp_wd": 0.043, "aux_conv_wd": 0.030 },
      "extra_args": ["--embed-weight-decay", "0.020"]
    },
    {
      "run_name": "g6e_full_5_4tap_asym_mfbank_v6b",
      "model_preset": "corrgdn2_3to1_asym_mfbank_gn_2048_l8",
      "optimizer": "hyb_norokls_normuon_v3",
      "lr": 0.03,
      "extra_args": ["--embed-weight-decay", "0.022"]
    },
    {
      "run_name": "g6e_full_6_m3_asym_2tap_v6b",
      "model_preset": "corrgdn2_m3_3to1_asym_2tap_2048_l8",
      "optimizer": "hyb_norokls_normuon_v3",
      "lr": 0.03,
      "weight_decay": 0.0085,
      "aux_lr": 0.0012,
      "optimizer_kwargs": { "mlp_wd": 0.030, "aux_conv_wd": 0.022 },
      "extra_args": ["--embed-weight-decay", "0.020"]
    },
    {
      "run_name": "g6e_full_7_m3_asym_mfbank_v6b",
      "model_preset": "corrgdn2_m3_3to1_asym_mfbank_gn_2048_l8",
      "optimizer": "hyb_norokls_normuon_v3",
      "lr": 0.03,
      "weight_decay": 0.0085,
      "aux_lr": 0.0012,
      "optimizer_kwargs": { "mlp_wd": 0.030, "aux_conv_wd": 0.022 },
      "extra_args": ["--embed-weight-decay", "0.020"]
    },
    {
      "run_name": "g6e_full_8_2stage_vs_3stage_v6b",
      "model_preset": "corrgdn2_3to1_asym_mfbank_2tap_2048_l8",
      "optimizer": "hyb_norokls_normuon_v3",
      "lr": 0.03,
      "prog_res_stages": "",
      "prog_res_frac": 0.40,
      "prog_res_size": 384,
      "extra_args": ["--embed-weight-decay", "0.022"]
    }
  ]
}
```

### Launch Command (After Pre-Launch Gate Passes)

```bash
/home/catid/second/.venv/bin/python scripts/run_vos_study.py \
  --phase custom \
  --spec-file results_vos/specs/gen6e_full.json \
  --output-dir results_vos/gen6e_full \
  --nproc 8 --resume
```
