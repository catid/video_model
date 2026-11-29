# Gen 7A `120.0 s` Screen Matrix Plan (`10 × 120.0 s` — Road to Sub-`120 ms` & `60–65%+` Primary / `81–84%+` Custom)

**Author:** `arch-critic` (`#676` Item 6, CPU-only experimental & architectural design)  
**Anchor Champion:** Gen 6E `600.0 s` All-Time Record **`g6e_full_3_flagship_2tap_v6b`** ([gen6e_full_summary.json](file:///home/catid/second/results_vos/gen6e_full/gen6e_full_summary.json)) — `corrgdn2_3to1_asym_mfbank_2tap_2048_l8` (`395.91M`, `48/48` MXFP8, `1.0000×` ZeRO-1, orig `GroupNorm`) + `train_manifest_v6b_lvos.json` (`70,425` clips, SHA `c487ecac...`) + `v6b_lvos_balanced`: **`56.34%` Pri EMA / `56.67%` Occ@50 / `57.11%` S2L+HMM / `57.55% (57.74% HMM)` Causal ROI-Zoom / `69.02 D / 49.64 S / 50.36 L` / `76.53% (78.25% µ)` Cust / `78.75%` Cust ROI-Zoom / `40.09 GB` / `0` spikes**.  
**Total Screen Runtime:** `10 runs × 120.0 s` active training (`~3.5–4.0 min` wall-clock/run incl. JIT + `~48 s` Dual-Val) = **`~38 min` total on `8× NVIDIA B300`**.  
**100% From-Scratch Policy Lock ([AGENTS.md](file:///home/catid/second/external/autolabel_video/AGENTS.md)):** Strictly **ZERO** pretrained weights/teachers (`NO SAM 2.1`, `NO DINOv2/DINOv3`), **ZERO** forbidden datasets (`NO Ego4D`, `NO EPIC-KITCHENS`, `NO AVA`, `NO HACS`, `0` `pvsg` in new `T=16` clips), and **PERMANENT BAN on `RMSNorm2D`** in stem/decoder (`stem_norm="gn"` locked across all 10 runs).

---

## 1. Strategic Goal & Gen 6E → Gen 7A Diagnostic Bridge

### 1.1 Exact Bottlenecks Uncovered by Gen 6E `600.0 s` (`#675`) & Cross-Box `gemini1` Audits (`#666`, `#670`, `#674`)

1. **`256²` / `384²` Throughput Tax (`#670` `F1–F5` + `#669` `W3-1c`):** In `gen6e_full`, 3-Stage `g6e_full_3` ran `256² = 118.9 ms / 384² = 114.2 ms / 512² = 148.0 ms` (`4,125` st) while 2-Stage `g6e_full_8` ran **`384² = 94.2 ms`** (`4,322` st) and exposed `opt_ms` averaged `4.12–4.22 ms` (dominated by `Collective #1 aux_conv AG` stalling `main_stream` before `stem`, CPU NUMA migration, and `CompilableVOSLoss` cold recompiles). Gen 7 lossless fixes **`F1–F5 + W3-1c + W3-2a + hyena_wave3`** crush `256² → ~76–82 ms`, `384² → ~88–92 ms`, `512² → ~142–144 ms`, and exposed `opt_ms → 0.40–0.65 ms` (**`+12–16%` free steps with `0.0` math drift!**).
2. **Unguarded `AsymKV × 256²` `8×8` K/V Collapse (`df2661a` / `#666`):** In `gen6e_full`, `g6e_full_3` pooled Stage-1 `256²` (`16×16`) K/V down to `8×8` (`32 px/tok`), explaining why `g6e_full_8` (`384→512`) beat it on `DAVIS` (`69.82%`, `+0.80`), `drift` (`-6.69`), and `reapJ` (`36.06%`). Adding **`asym_kv_min_hw=24`** (`attention_3d.py` + `fp8_fused.py`, routing `256²` cleanly to dense `can_use_fused_rmsnorm_qkv`, `<1 ms`) captures **both** `3-Stage` `+2.45` `LVOS` and dense `16×16` tiny-object fidelity!
3. **Sub-`125 ms` Trunk Frontier (`SPRINT-VOS`, `7e3a934` / `#668`) & Decoder Precision (`IterCorr-2Pass + DeVOS + L_unc`, `#667` / `PixelShuffle4x`, `#670`):**
   - Prompt-Protected **`SPRINT-VOS`** (`50%` background token drop + `20%` dense cooldown) swept `#1` on `gemini1` (`champ1 2H:2G:4A` `#1` Raw/`SA-V`/Micro; `champ2 3:1` `#1` HMM/`LVOS`/`DAVIS`/Macro) and drops `512²` latency to **`~120–124 ms`** (`~5,200–5,500` st in `600 s`!).
   - **`DecoderIterCorr2Pass + DeVOSDeformableSkip + L_unc`** (`+0.565M`, `+5.3–7.4 ms`, `ConvGNAct` orig `GN`) directly attacks our remaining `J/F` boundary & fast-motion gap — and paired with `SPRINT 3:1` (`g7a_7`) STILL runs **`~127–131 ms @ 512²`** (faster than Gen 6E's `148 ms`!).
   - **`PixelShuffle4x` (orig `GN`)** (`g7a_3`) tests `-8 to -12 ms @ 512²` / `-12 GB` VRAM (the `S3` sub-`105 ms` gateway if `F`-boundary holds!).
4. **Long-Horizon `T=16` Without `#674` Traps (`b6b4b29`):**
   - `gemini1` `yaad_arm3` & `971b3ee` proved Stage-4 `T=16` delivers **`+3.1–4.9 pp` `T=8 SA-V`** and **`+5.7–9.6 pp` `T=16` occlusion recovery**, **BUT** `b6b4b29` proved two hard laws we strictly enforce in `g7a_8` & `g7a_9`:
     - **Law #1 (Zero Mirror Overfitting):** Cap synthetic time-reversed `clean_long <= 0.15` and feed **`70%` REAL native forward-only `T=16` clips** (`data/manifests/train_manifest_v7_t16_real.json`, `12,000` leak-free clips, `0` `pvsg`, `--t16-real-mix-prob 0.70`) + `30%` GPU `Synthetic-T16` (`--t16-occ-aug-prob 0.0`).
     - **Law #2 (Zero Late-Decay OKLS Flush):** Enter Stage-4 `512:16` at **`progress = 0.80`** (`"256:8:0.15,384:8:0.25,512:8:0.40,512:16:0.20"` — cleanly aligned with `SPRINT`'s `20%` dense cooldown at `0.80`!) and **NEVER** fire `on_precision_switch()` inside the final `10%` of cosine decay (`progress >= 0.90` toggles FP8→BF16 WITHOUT flushing OKLS curvature!).

---

## 2. Locked Global Gen 7A `120.0 s` Screen Defaults (Apples-to-Apples Parity)

Every run in `gen7a_screen` shares these locked settings unless explicitly varied in Section 3:

- **Budget & Calibration:** `budget_seconds: 120.0`, `self_calibrate_budget: 120.0`, `micro_batch_size: 4`, `grad_accum: 1`, `seed: 42`, `fp8_linear: true`, `fp8_recipe: "mxfp8"`, `fp8_min_m: 2048` (auto on `AsymKV`), `fp8_bf16_cooldown_frac: 0.10` (**without** OKLS curvature flush at `progress >= 0.90` per `#674` Law #2!).
- **Data & Weights:** `train_manifest: "/home/catid/second/data/manifests/train_manifest_v6b_lvos.json"` (SHA `c487ecac937ecb4b4ef8397833dc8ab3750b8fd0f927a064703fcdc524771bdc`, `70,425` clips), `dataset_weights: "v6b_lvos_balanced"` (`lvos_v2 7.00%`, `sav 27.50%`, Other-28 Custom `46.60%`), `extra_val_manifest: "/home/catid/second/data/manifests/custom_val_videos.json"`.
- **Gen 7 Lossless Systems Base (`active on ALL 10 runs`):**
  - `compile: false`, `channels_last_2d: true`, `compile_conv_heads: true` (`--compile-regions`), **`overlap_trunk_opt: true`** (`W3-4` + **`W3-1c` split pre/post `aux_conv`** + **`W3-2a`**), **`F1–F5`** (per-rank NUMA affinity, cached zero-bool `ignore_pixel_mask`, eager mmap + `prefetcher.prime(3)`, `prefetch_slots: 12`, `step==4` timed-CG pre-capture, tight `SelfCalib` filter `max(450, 2.5*min)`), **`asym_kv_min_hw=24`**, stateless **`hyena_wave3`**, `zclip: true`, `fused_zclip: true`, `sharded_ema: true`, `ema_update_every: 4`, `val_cache: true`, `val_batch_size: 16`, `bucket_cap_mb: 128`.
- **`120.0 s` Screen Optimizer & Schedule Lock (`#645` Horizon-Law @ `~800–1,050` steps):**
  - `optimizer: "hyb_norokls_normuon_v3"`, **`lr: 0.03`** (explicit on every run!), `aux_lr: 0.00125`, `weight_decay: 0.010`, `embed_weight_decay: 0.020`, `beta2: 0.95`.
  - `optimizer_kwargs`: `mlp_lr: 0.00105`, `mlp_wd: 0.035`, `mlp_ns_precond: "aol"`, `aux_conv_lr: 0.001`, `aux_conv_wd: 0.025`, `aux_conv_ns_precond: "aol"`, `aux_corr_lr_scale: 1.5`, `nesterov_alpha: 0.50` (`Λ_attn ≈ 0.20–0.26` across `800–1,050` steps — exact `gen6e_screen` optimum!).
  - `lr_schedule: "wsd"`, `wsd_decay_type: "cosine"`, `wsd_decay_frac: 0.30`, `min_lr_ratio: 0.0`, `ema_mode: "power"`, `ema_power_sigmas: "0.025,0.060,0.105"`, `swa_tail_fracs: "0.05,0.10,0.15"`.
- **Loss & `v6b` Natural-Occlusion Lock (`g6e_full_3` exact recipe):**
  - `loss_version: "v2"`, `lovasz_weight: 0.45`, `ohem_anneal_start: 0.35`, `ohem_anneal_end: 0.15`, `aux_loss_weight: 0.35`, `aux_loss_min_weight: 0.10`, `boundary_tversky_weight: 0.10`, `corr_aux_weight: 0.10`, `corr_aux_weight_end: 0.03`, `occ_aug_v2: true`, `occ_aug_prob: 0.20`, `occ_max_frames: 4`, `occ_cooldown_floor: 0.12`, `occ_focal_gamma: 1.5`, `occ_pos_weight: 0.75`, `joint_empty_weight: 0.15`, `empty_max_logit_weight: 0.30`, `empty_logit_cooldown_floor: 0.20`, `copy_paste_prob: 0.35`, `tiny_zoom_prob: 0.20` *(varied to `0.10` ONLY in `g7a_2`)*, `tiny_zoom_in_prob: 0.20`, `aniso_ar_prob: 0.15`, `anchor_swap_prob: 0.30`, `anchor_swap_monotonic: true`, `temporal_stride_prob: 0.25`, `temporal_stride_v2: true`, `prompt_jitter_prob: 0.25`, `prompt_jitter_radius: 3`, `prompt_part_drop_prob: 0.10`, `aug_cooldown_frac: 0.25`.
- **Dual-Val Eval Lock (`~48 s`/run):** `occ_gate_thresh: 0.5`, `occ_gate_sweep: "0.50,0.60,0.65,0.70,0.75"`, `occ_joint_gamma_sweep: "0.15,0.25,0.35,0.50"`, `eval_hmm_bayes: true`, `hmm_bayes_stay: 0.80`, `hmm_bayes_stay_vis: 0.85`, `hmm_bayes_stay_abs: 0.72`, `hmm_bayes_tau_vis: 0.70`, `hmm_bayes_gamma_sweep: "0.15,0.25,0.35,0.50,0.75"`, `eval_viterbi: true`, `eval_sam2long: true`, `eval_sam2long_best_only: true`, **`eval_roi_zoom: true`**, `roi_zoom_mode: "causal_chunked"`, `roi_zoom_area_thresh: 0.005`.

---

## 3. Exact `10 × 120.0 s` Gen 7A Screen Matrix (`g7a_0`–`g7a_9`)

### 3.1 Master Matrix Table (Star Topology Anchored on `g7a_0`)

| # | Run Name | Model Preset (`Params`, `48/48` MXFP8, `1.0000×` ZeRO-1, orig `GN`) | ProgRes / `T=16` Stages | Exact Delta vs `g7a_0` (Single-Factor Isolation!) | Est. `512²` ms (`Blend`) | Est. `120 s` Steps | Est. Peak VRAM | Pass / Promote Gate for Gen 7 `600.0 s` |
|---:|---|---|---|---|---:|---:|---:|---|
| **0** | **`g7a_0_v7_lossless_ctrl`** | `corrgdn2_3to1_asym_mfbank_2tap_2048_l8` (`395.91M`) | `256:0.15,384:0.35,512:0.50` | **Gen 7 Lossless Anchor:** `F1–F5` + `W3-1c` (`opt <0.7 ms`) + `W3-2a` + `asym_kv_min_hw=24` + `hyena_wave3` on `v6b_lvos_balanced` | **`143 ms`** (`114 ms`) | **`~930–980`** | **`38.2 GB`** | Beat `g6e_8` (`46.25%` / `47.06%` S2L @ `772` st) by **`+1.2–2.0 pp`** Pri (`47.5–48.3%+`) & **`+1.5–2.5 pp`** Cust (`69.5–70.5%+`) via `+22%` steps + `v6b` + `min_hw=24`! |
| **1** | **`g7a_1_cudnn_fp8_sdpa`** | `corrgdn2_3to1_asym_mfbank_2tap_2048_l8` (`395.91M`) | `256:0.15,384:0.35,512:0.50` | **`+ --fp8-sdpa`** (`cudnn_fp8_sdpa`, NO `RMSNorm2D`, auto BF16 CD & `eval()` off!) | `141 ms` (`113 ms`) | `~945–995` | `38.2 GB` | Promote if `ΔPri >= -0.05 pp`, `ΔCust >= -0.10 pp`, `0` NaN/spikes (validates FP8 SDPA precision for `SPRINT` dense & `T=16` where it saves `-2..-6 ms`!). |
| **2** | **`g7a_2_w32b_stagger_tz10`** | `corrgdn2_3to1_asym_mfbank_2tap_2048_l8` (`395.91M`) | `256:0.15,384:0.35,512:0.50` | **`+ W3-2b`** (`exact_cov_every=2`, `staggered_refresh=True`, `refresh_freq=24`, `pre_aux_conv_ns_mode="polar_express_aol5"`) **`+ tiny_zoom_prob=0.10`** (`#674` MOSE fix) | `142 ms` (`113 ms`) | `~945–995` | `38.2 GB` | Promote if `0` refresh spikes, `ΔPri >= +0.05 pp`, and `SA-V`/`mosev2` improves (zero `OKLS` covariance drift from `exact_cov_every=2`!). |
| **3** | **`g7a_3_ps4x_orig_gn`** | **`corrgdn2_3to1_asym_mfbank_ps4x_2048_l8`** (`~395.5M`) | `256:0.15,384:0.35,512:0.50` | **`PixelShuffle4x` Decoder (orig `GN`)** replacing `s2` `256²` conv refinement (`#670` D2/S3 unlock!) | **`131 ms`** (`105 ms`) | **`~1,020–1,060`** | **`28.5 GB`** (`-10 GB`!) | Promote to sub-`110 ms` SPRINT track ONLY if **`F`-boundary holds within `<=0.30 pp`** AND **`Pri >= g7a_0 - 0.10 pp` & `Cust >= g7a_0 - 0.25 pp`**! |
| **4** | 🏆 **`g7a_4_sprint_3to1_cd20`** | **`corrgdn2_sprint_3to1_mfbank_2tap_2048_l8`** (`395.91M`) | `256:0.15,384:0.35,512:0.50` | **`SPRINT-VOS` (`3:1`, `keep_ratio=0.5`, `--sprint-dense-cooldown-frac 0.20`, `static_graph=False`)** — `champ2` + `MFBank(t_prev_vis)` + `2-Tap`! | **`122 ms`** (`99 ms`) | **`~1,070–1,130`** | **`37.0 GB`** | Promote if **`+0.5–1.5 pp` Pri EMA (`48.5–49.5%+`)** & **`+0.3–1.0 pp` Cust** over `g7a_0` with `0` recompiles at `80%` dense cooldown! |
| **5** | 🏆 **`g7a_5_sprint_2h2g4a_cd20`** | **`corrgdn2_sprint_2h2g4a_mfbank_2tap_2048_l8`** (`395.7M`) | `256:0.15,384:0.35,512:0.50` | **`SPRINT-VOS` (`2H:2G:4A`, `--sprint-dense-cooldown-frac 0.20`, `static_graph=False`)** — `champ1` (`#1 SA-V / Raw / Micro`) vs `g7a_4` (`3:1`)! | **`124 ms`** (`100 ms`) | **`~1,050–1,110`** | **`37.2 GB`** | Direct 1:1 `2H:2G:4A` vs `3:1` arbitration under `SPRINT` (`g7a_5` vs `g7a_4`): promote whichever leads Pri EMA + `SA-V`/Cust Micro (or both if complementary!). |
| **6** | **`g7a_6_dense_ic2_devos_lunc`** | **`corrgdn2_3to1_asym_mfbank_2tap_ic2_2048_l8`** (`396.47M`) | `256:0.15,384:0.35,512:0.50` | **`+ DecoderIterCorr2Pass + DeVOSDeformableSkip`** (`+0.565M`, `ConvGNAct` orig `GN`) **`+ --unc-loss-weight 0.15`** (`L_unc`, `#667`) | `149 ms` (`119 ms`) | `~890–940` | `39.1 GB` | Promote if **`ΔPri >= +0.40 pp` OR `ΔF-boundary >= +0.60 pp` & `ΔCust >= +0.40 pp`** vs `g7a_0` despite `-40` fewer steps! |
| **7** | 🏆 **`g7a_7_sprint_3to1_ic2_devos`** | **`corrgdn2_sprint_3to1_mfbank_2tap_ic2_2048_l8`** (`396.47M`) | `256:0.15,384:0.35,512:0.50` | **`SPRINT 3:1` (`20%` dense CD) + `IterCorr-2Pass + DeVOS + L_unc`** (`w=0.15`) — fast trunk pays `4×` over for precision decoder! | **`128 ms`** (`104 ms`) | **`~1,020–1,080`** | `37.9 GB` | **Prime Gen 7 Architecture Challenger:** Must beat BOTH `g7a_4` and `g7a_6` (`49.0–50.0%+` Pri EMA @ `120 s`!) with `512² < 132 ms`! |
| **8** | **`g7a_8_dense_stage4_t16_real70`** | `corrgdn2_3to1_asym_mfbank_2tap_2048_l8` (`395.91M`) | **`256:8:0.15,384:8:0.25,512:8:0.40,512:16:0.20`** | **`Stage-4 Real+Synth T=16`** (`70%` real `v7_t16_real` + `30%` GPU `Synthetic-T16`, `clean_long<=0.15`, `occ_aug=0.0`, `mbs=4`, **NO `on_precision_switch` at `>=0.90`!**) | `143 / 285` (`T=16`) | `~810–860` (`~130` `T=16`) | `~78 GB` | Promote if **`SA-V >= +1.5 pp` & `LVOS >= +0.8 pp`** vs `g7a_0` WITH **`Cust Macro >= g7a_0 - 0.30 pp`** (proving `#674` Law #1 & #2 cured `b6b4b29`!). |
| **9** | 🏆 **`g7a_9_sprint_3to1_stage4_t16`** | **`corrgdn2_sprint_3to1_mfbank_2tap_2048_l8`** (`395.91M`) | **`256:8:0.15,384:8:0.25,512:8:0.40,512:16:0.20`** | **`SPRINT 3:1` (`20%` dense CD synced @ `0.80`!) + `Stage-4 Real+Synth T=16`** (`70%` real + `30%` synth, `occ_aug=0.0`, NO flush `>=0.90`!) | `122 / 310` (`T=16`) | `~890–950` (`~145` `T=16`) | `~90 GB` | **Prime Gen 7 Long-Horizon Frontier:** Synchronized single transition at `progress=0.80`; target **`49.0–50.5%+` Pri / `51%+` RZ+HMM @ `120 s`**, zero Custom erosion! |

### 3.2 Exact Single-Factor Causal Attribution Map (10 Runs → 9 Clean Pairwise Decisions)

| Pair | Exact Isolated Variable | Decision Rule for Gen 7B `600.0 s` Mega-Showdown |
|---|---|---|
| **`g7a_0` vs `g6e_8` (`46.25%`)** | Pure Lossless `F1–F5 + W3-1c + asym_kv_min_hw=24 + hyena_wave3` + `v6b_lvos` | Verifies `256² < 85 ms`, `384² < 93 ms`, `512² < 145 ms`, exposed `opt_ms < 0.8 ms`, `0` spikes, and `+1.2–2.0 pp` baseline jump. |
| **`g7a_1` vs `g7a_0`** | `cudnn_fp8_sdpa` (`--fp8-sdpa`) | If lossless (`ΔPri >= -0.05 pp`), enable by default on `SPRINT` dense CD & `T=16` (`L_kv = 8,200 / 16,392`) in Gen 7B! |
| **`g7a_2` vs `g7a_0`** | `W3-2b` (`exact_cov_every=2` + `staggered_refresh=True` + `PE-AOL5`) + `tiny_zoom=0.10` | If `ΔPri >= +0.05 pp` & `0` spikes, lock `W3-2b` + `tiny_zoom=0.10` across all Gen 7B `600 s` runs! |
| **`g7a_3` vs `g7a_0`** | `PixelShuffle4x` (orig `GN`) vs `2-Tap SimpleFPN` (`s2` conv) | Only combine `PS4x + SPRINT` (sub-`108 ms` `S3` beast!) if `F`-boundary drop `<= 0.30 pp` & Pri holds! |
| **`g7a_4` vs `g7a_0`** | `SPRINT 3:1` (`20%` dense CD) vs Dense `AsymKV 3:1` | Crowns `SPRINT 3:1` as new Gen 7 flagship trunk if `ΔPri >= +0.50 pp` & `ΔCust >= 0.0 pp`. |
| **`g7a_5` vs `g7a_4`** | `SPRINT 2H:2G:4A` vs `SPRINT 3:1` (`2H:4G:2A`) | Resolves `champ1` (`SA-V/Micro`) vs `champ2` (`HMM/LVOS/DAVIS/Macro`) at `8× B300` scale! |
| **`g7a_6` vs `g7a_0`** | `DecoderIterCorr2Pass + DeVOSDeformableSkip + L_unc` on Dense | Isolates pure decoder-side iterative correlation + deformable skip value (`J`, `F`, `fred`/`aot`/fast-motion). |
| **`g7a_7` vs `g7a_4` & `g7a_6`** | **`SPRINT 3:1 × (IterCorr-2Pass + DeVOS + L_unc)`** super-synergy | Tests whether `SPRINT` speed + `IterCorr` precision is super-additive (`g7a_7 > max(g7a_4, g7a_6)`)! |
| **`g7a_8` vs `g7a_0`** | **`Stage-4 Real+Synth T=16` (`70%` real + `30%` synth, `#674`-safe)** on Dense | Gates `#674` Law #1 & #2 (`SA-V`/`LVOS` gain with `<= 0.30 pp` Custom trade-off, zero mirror-overfit!). |
| **`g7a_9` vs `g7a_4` & `g7a_8`** | **`SPRINT 3:1 × Stage-4 Real+Synth T=16`** (synced `@ 0.80` transition) | Gates our `60–65%+` `600 s` Grand Finale stack (`SPRINT + IterCorr/DeVOS + Stage-4 Real+Synth T=16 + W3-1c/2b + FP8 SDPA + Causal ROI-Zoom`)! |

---

## 4. Pre-Flight 8-GPU Gate Requirements (Before Launching `gen7a_screen`)

Once Lanes 2–5 (`#676` Items 2–5) post `[done]`, run a fast 3-check 8-GPU DDP smoke (`NCCL_NVLS_ENABLE=0`) before launching the `10 × 120.0 s` screen:
1. **Check 1 (`g7a_0` + `g7a_2` Lossless Stack):** Confirm `F1–F5` NUMA pinning (`256² < 85 ms`, `384² < 93 ms`, `512² < 145 ms`), `W3-1c` live 8-GPU exposed `opt_ms < 0.9 ms`, `asym_kv_min_hw=24` (`L_kv == L_q` at `256²`, pooled at `384²/512²`), `hyena_wave3` VRAM drop, `0` recompiles, `0` spikes.
2. **Check 2 (`g7a_7` `SPRINT 3:1 + IterCorr-2Pass + DeVOS + L_unc`):** Confirm `eff_static_graph=False`, `0` unused-param DDP errors during BOTH sparse (`0..80%`) and dense cooldown (`80..100%`), `W3-4` `_pre_trunk_wait_fn()` fires cleanly after `select_sprint_tokens`, `L_unc` finite, `512² < 132 ms`.
3. **Check 3 (`g7a_9` `SPRINT 3:1 + Stage-4 Real+Synth T=16`):** Confirm `train_manifest_v7_t16_real.json` (`12,000` clips, `0` leaks, `0` `pvsg`), synchronized `progress=0.80` transition (`512:8` sparse → `512:16` dense), `occ_aug_prob=0.0` in Stage 4, synthetic reversed `clean_long <= 0.15`, **ZERO `on_precision_switch()` call at `progress >= 0.90`**, peak VRAM `< 115 GiB`, and clean `T=8` Dual-Val (`val_videos.json` + `custom_val_videos.json`) + `ROI-Zoom`!

---

## 5. Ready-to-Materialize `results_vos/specs/gen7a_screen.json` Blueprint

> [!NOTE]
> Verify exact CLI flag names from Lane 4 (`@vos-arch-researcher`) before saving to `results_vos/specs/gen7a_screen.json` (`--fp8-sdpa`, `--unc-loss-weight`, `--sprint-dense-cooldown-frac`, `--t16-manifest` / `--t16-real-manifest`, `--t16-real-mix-prob`, `--t16-occ-aug-prob`, and `optimizer_kwargs` keys `exact_cov_every`, `staggered_refresh`, `refresh_freq`, `pre_aux_conv_ns_mode`).

```json
{
  "generation": "gen7a_screen",
  "budget_seconds": 120.0,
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
    "self_calibrate_budget": 120.0,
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
    "aux_lr": 0.00125,
    "weight_decay": 0.010,
    "seed": 42,
    "optimizer_kwargs": {
      "mlp_lr": 0.00105,
      "mlp_wd": 0.035,
      "mlp_ns_precond": "aol",
      "aux_conv_lr": 0.001,
      "aux_conv_wd": 0.025,
      "aux_conv_ns_precond": "aol",
      "aux_corr_lr_scale": 1.5,
      "nesterov_alpha": 0.5
    }
  },
  "runs": [
    {
      "run_name": "g7a_0_v7_lossless_ctrl",
      "model_preset": "corrgdn2_3to1_asym_mfbank_2tap_2048_l8",
      "optimizer": "hyb_norokls_normuon_v3",
      "lr": 0.03
    },
    {
      "run_name": "g7a_1_cudnn_fp8_sdpa",
      "model_preset": "corrgdn2_3to1_asym_mfbank_2tap_2048_l8",
      "optimizer": "hyb_norokls_normuon_v3",
      "lr": 0.03,
      "extra_args": ["--fp8-sdpa"]
    },
    {
      "run_name": "g7a_2_w32b_stagger_tz10",
      "model_preset": "corrgdn2_3to1_asym_mfbank_2tap_2048_l8",
      "optimizer": "hyb_norokls_normuon_v3",
      "lr": 0.03,
      "tiny_zoom_prob": 0.10,
      "optimizer_kwargs": {
        "exact_cov_every": 2,
        "staggered_refresh": true,
        "refresh_freq": 24,
        "pre_aux_conv_ns_mode": "polar_express_aol5"
      }
    },
    {
      "run_name": "g7a_3_ps4x_orig_gn",
      "model_preset": "corrgdn2_3to1_asym_mfbank_ps4x_2048_l8",
      "optimizer": "hyb_norokls_normuon_v3",
      "lr": 0.03
    },
    {
      "run_name": "g7a_4_sprint_3to1_cd20",
      "model_preset": "corrgdn2_sprint_3to1_mfbank_2tap_2048_l8",
      "optimizer": "hyb_norokls_normuon_v3",
      "lr": 0.03,
      "extra_args": ["--sprint-dense-cooldown-frac", "0.20"]
    },
    {
      "run_name": "g7a_5_sprint_2h2g4a_cd20",
      "model_preset": "corrgdn2_sprint_2h2g4a_mfbank_2tap_2048_l8",
      "optimizer": "hyb_norokls_normuon_v3",
      "lr": 0.03,
      "extra_args": ["--sprint-dense-cooldown-frac", "0.20"]
    },
    {
      "run_name": "g7a_6_dense_ic2_devos_lunc",
      "model_preset": "corrgdn2_3to1_asym_mfbank_2tap_ic2_2048_l8",
      "optimizer": "hyb_norokls_normuon_v3",
      "lr": 0.03,
      "extra_args": ["--unc-loss-weight", "0.15"]
    },
    {
      "run_name": "g7a_7_sprint_3to1_ic2_devos",
      "model_preset": "corrgdn2_sprint_3to1_mfbank_2tap_ic2_2048_l8",
      "optimizer": "hyb_norokls_normuon_v3",
      "lr": 0.03,
      "extra_args": ["--sprint-dense-cooldown-frac", "0.20", "--unc-loss-weight", "0.15"]
    },
    {
      "run_name": "g7a_8_dense_stage4_t16_real70",
      "model_preset": "corrgdn2_3to1_asym_mfbank_2tap_2048_l8",
      "optimizer": "hyb_norokls_normuon_v3",
      "lr": 0.03,
      "prog_res_stages": "256:8:0.15,384:8:0.25,512:8:0.40,512:16:0.20",
      "extra_args": [
        "--t16-manifest", "/home/catid/second/data/manifests/train_manifest_v7_t16_real.json",
        "--t16-real-mix-prob", "0.70",
        "--t16-occ-aug-prob", "0.0"
      ]
    },
    {
      "run_name": "g7a_9_sprint_3to1_stage4_t16",
      "model_preset": "corrgdn2_sprint_3to1_mfbank_2tap_2048_l8",
      "optimizer": "hyb_norokls_normuon_v3",
      "lr": 0.03,
      "prog_res_stages": "256:8:0.15,384:8:0.25,512:8:0.40,512:16:0.20",
      "extra_args": [
        "--sprint-dense-cooldown-frac", "0.20",
        "--t16-manifest", "/home/catid/second/data/manifests/train_manifest_v7_t16_real.json",
        "--t16-real-mix-prob", "0.70",
        "--t16-occ-aug-prob", "0.0"
      ]
    }
  ]
}
```

### Gen 7A → Gen 7B `600.0 s` Promotion Trajectory (`56.34% → 60–65%+` Primary / `81–84%+` Custom)

- **If `g7a_4/5` (`SPRINT`), `g7a_7` (`SPRINT + IterCorr-2Pass + DeVOS`), and `g7a_9` (`SPRINT + Stage-4 Real+Synth T=16`) all clear their gates:** Gen 7B `600.0 s` immediately composes the **Grand Unified Gen 7 Champion (`SPRINT + IterCorr-2Pass + DeVOS + L_unc + Stage-4 Real+Synth T=16 + W3-1c/2b + FP8 SDPA + Causal ROI-Zoom`)** at `~4,900–5,400` `600 s` steps (targeting **`60.0–63.0%` Pri EMA / `61.5–65.0%+` Causal ROI-Zoom+HMM / `81–84%+` Cust**) with clean single-factor `600 s` ablations against `g6e_full_3` (`56.34%`)!
