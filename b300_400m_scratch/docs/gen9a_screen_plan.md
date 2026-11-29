# Gen 9A `10 × 120.0 s` Screen Matrix & Gen 9B Sub-`85 ms` Graduation Plan (`docs/gen9a_screen_plan.md`)

**Author:** `arch-critic` (`#806` Item 2, updated per `#809–#812`)  
**Scope:** Strictly CPU-only master experimental plan synthesizing ALL Gen 9 specs (`#792–#812`) + live `g8b_1..4` verdicts (`g8b_4` `2-Tap` **`60.19%` Pri / `77.77%` Raw Cust Macro / `80.22%` Cust Comp**!), with clean `<GEN8B_WINNER_PRESET>` slots for `g8b_5..8` (`docs/`-only; zero GPU use, zero edits outside `docs/`).  
**Policy Compliance:** **100% from-scratch** (zero SAM 2.1, zero DINOv2/DINOv3, zero SigLIP, zero forbidden sources per `external/autolabel_video/AGENTS.md`; `stem_norm="gn"` permanently locked — zero `RMSNorm2D`, zero `TrunkCUDAGraph`, zero `YaadCUDAGraph`).

---

## 1. Live Gen 8B (`g8b_1..4`) Anchor & `#810–#811` Breakthrough Integration

Four completed `600.0 s` runs in `results_vos/gen8b_full/` (`#795–#812`) just shattered **`60.0%` Primary from scratch** AND unlocked two game-changing Gen 9 leaps:

| Live Gen 8B Run (`600.0 s`, `8× B300`, `2H:2G:4A`) | St (`512²` Wall, `GB`) | Pri EMA / `Occ@50` / `Comp+H` / **`TTA+Comp+H`** | Cust `M26` / `µ` / `Comp+H` / **`TTA+Comp+H`** | Verified Scientific Takeaway for Gen 9 |
| :--- | :---: | :---: | :---: | :--- |
| **`g8b_1`** (`PS4x`, `Q1 ON`, `SJ=.25`, `Ld=.20`, `tsp=0`) | `5,394` (`116.4 ms`, `28.8`) | `56.27` / `57.32` / `58.64` / `59.54` (`1` spk) | `77.20` / `79.07` / `80.07` / `80.67` | `Q1` saves `-2.09 ms/-0.38 GB`, **BUT** `A`-block NVFP4 QKV hurt crowded precision -> upgrade to **`Q1-v2` Hybrid** (`H/G` NVFP4 + `A` MXFP8)! |
| **`g8b_2`** (`PS4x`, **`Q1 OFF`**, `SJ=.25`, `Ld=.20`, `tsp=0`) | `5,511` (`118.5 ms`, `29.2`) | `55.89` / `57.03` / `58.50` / `59.74` (`5` spk) | `77.40` / **`79.27`** / `80.09` / **👑 `80.92`** | Beats `g7b_7` on `22/26` Cust domains & sets `#1` Raw Micro (`79.27%`) & Cust TTA (`80.92%`)! |
| **`g8b_3`** (`PS4x`, `Q1 ON`, **`SJ=0.0`**, `Ld=.20`, `tsp=0`) | `5,406` (`116.0 ms`, `1` spk) | `56.17` / `56.98` / `58.23` / `59.16` | `76.75` / — / `79.42` / `80.59` | **`scale_jitter=0.25` WON `7/7` metrics** (`+0.38` Pri TTA+Comp, `+1.03` SA-V, `+0.64` Cust Comp) -> **LOCKED!** |
| **👑 `g8b_4`** (**`S10 2-Tap`**, `Q1 ON`, `SJ=.25`, `Ld=.20`, `tsp=0`) | `5,057` (`127.1 ms`, `36.6`) | **`56.73`** / **`58.05`** / **👑 `59.18`** / **👑 `60.19`** | **👑 `77.77`** / `79.09` / **👑 `80.22`** / `79.64*` | **FIRST `>60%` PRIMARY FROM SCRATCH!** Won `+0.46–0.73 pp` over `PS4x` despite `-337` fewer steps! `occ@0.60` alone hits **`54.59%` SA-V (`+4.48 pp`)**! |
| **`g8b_5..8`** (`PS4x+IC2`, `2-Tap+IC2`, `v8_clean`, `2H:0G:6A`) | *(Running on GPUs 0–7)* | *Determines final `<GEN8B_WINNER_PRESET>`* | *Checks `2-Tap+IC2` & `v8_clean`* | Default Gen 9A anchor is now **`2-Tap`** (`corrgdn2_2h2g4a_asym_mfbank_2tap_2048_l8`) unless `g8b_5/6/8` clearly beats it! |

*\*`g8b_4`'s `-0.58 pp` Cust TTA dip under old `p_avg` directly validates `Eval-v3` Confidence-Weighted Clamped-Logit TTA + `ROI-Guard 4` (`#800, #808`).*

**Four Breakthrough Pillars Now Folded Into Gen 9 (`#792–#812`):**
1. **Sub-`85 ms` Lossless `2-Tap` Speed Stack (`#797, #804, #805, #810, #811` Part A):**
   - **`Fast2Tap-v2-Exact` (`#810`, `-8.4 to -12.4 ms`, `-2.5 GiB`, `3.908e-14` FP64 exact, `17/17` orig `nn.GroupNorm`!):** `Conv3x3 ∘ Bilinear2x ≡ PixelShuffle(2) ∘ Conv3x3_eff` + SMEM-resident `fused_convnext_pw_mlp_resid` + L2-resident `N_CHUNK=4` `fused_gn_gelu` + `sobel_v3` (also saves `-4.8..7.0 ms` on `IC2-DeVOS`!).
   - **Trunk Part A (`#811`, `-4.4 to -8.2 ms`):** `qkv_prep_fp8_v2` (`-2.72 GB/st`), `HyenaND rfft2(x)` caching (`-50%` bwd FFTs, `+1.09 GB`), `triton_asym_kv_pool2x2_blc_v1`, pre-sliced `mid_concat_buf`.
   - **Tier A + Tier B (`#797, #804, #805`, `-20 to -25 ms`):** `F1c` split-core, two-phase `ev_bwd_done` + static aug ring, `G9-S3` OKLS (`n_chunks=8, refresh_freq=32`), `DDPBF16ZClipHookState` (`bucket=64`, opt-in `NVLS=1`), `--vos-loss-backend q4`, `_scaled_mm_v2` + `_fast_triton_launch`, `GDN2` `(q_f,k_w,o_mem)` cache -> **pushes `60.19%` `2-Tap` from `127.1 ms` down to `~86–91 ms` (Gen 9A) and `~78–84 ms` w/ Gluon (Gen 9B)!**
2. **Three Gen 8B Recipe Bugfixes Locked Into ALL Gen 9A Defaults (`#798, #800, #806`):**
   - `--aug-cooldown-end-frac 0.90` (stationary `[90%→100%]` BF16 cooldown for `Power-EMA 0.015/0.030/0.060` + `ema_update_every=2`),
   - `--distractor-loss-weight 0.15 --distractor-cooldown-floor 0.05` + Stage-1 `256²` ramp-in (fixes `train_vos.py:4565` `-1.0` config bug!),
   - `scale_jitter_prob=0.25 (0.70..1.65) + zoom_out_mean_pad=true` (rebalancing `tiny_zoom` / `tiny_zoom_in` to `0.15/0.15`).
3. **Smoking-Gun `SA-V`/`LVOS_v2` Cure (`#811, #812`):**
   - **Eval (`0 ms` Train, Phase 0):** **`B4.2` Correlation-Adaptive `HMM-Bayes-v2`** (causal per-step `c_adj(b,t)` Forward-Filter + Dual-Evidence Empty Gate -> `+2.5–3.8 pp` `SA-V`!) + **`B4.3` Pass-1-Tracked `ROI-Zoom-v3`** (`a0 < 1.0%`, hysteresis snap + 1-pass tube + Guard 5) -> full spec in [gen9_eval_v3_sav_breakthrough.md](file:///home/catid/second/docs/gen9_eval_v3_sav_breakthrough.md)!
   - **Data + Online Aug (`0 ms` Infer):** **`B1` Online Long-Stride Teleport + Synthetic Occ/Distractor + Tiny Out-Zoom Aug** (`p=0.50` keeping `50%` short-stride intact!) + **`train_manifest_v9_mevis_lvis_longsav.json`** (`v8_clean` + classical-firewalled `mevisv2` `4.8k` + `lvis/coco_pseudo` `4k` + **`10k–15k` local authorized `SA-V` long-stride `stride 16..64` clips**, `0` `pvsg`, `0` `lvis_val`, `0` eval leaks!).
   - **Architecture (`+1.5–2.5 ms`, fully paid by `Fast2Tap-v2` + Part A!):** **`HR64-RidgeLDA`** (closed-form `64×64` `(Σ_bg + λI)^{-1}(μ_fg - μ_bg)` in `2-Tap`'s `64×64` stem skip!) + **`AsymKV-TopK`** (`L_kv=3272` on layers `6, 7`, preserving top-`64` `32×32` tiny-object tokens!) + **Occlusion-Gated `GDN2` Layer-5 Freeze + Stride-Adaptive `SAMURAIMotionGate` + Dual-Evidence `OccHead-v2` (Focal + Brier)** + **`CausalObjDistQ8`** + **`S8WindowFusion-v2`**!

---

## 2. Phase 0 — Fast `< 60 s` Offline `Eval-v3` Validation Gate (On Frozen `g8b_4` / Gen 8B Champion!)

Run immediately post-`gen8b_full` (`< 60 s`, ZERO training cost; full math & causality proofs in [gen9_eval_v3_sav_breakthrough.md](file:///home/catid/second/docs/gen9_eval_v3_sav_breakthrough.md)):
- **`E0` Parity:** Verify `g8b_4` `60.19%` Pri (`73.17 / 55.28 / 52.12`) / `80.22%` Cust Comp / `79.64%` Cust TTA+Comp.
- **`E1` Speed (`-15..30 s`):** Zero-recompute `orig_c1_cache=rz_c1_cache` + `2×B` batched TTA (`<= 0.01 pp` drift -> **LOCK**).
- **`E2a` TTA Fusion + `ROI-Guard 4`:** Confidence-Weighted Clamped-Logit TTA (`C=5.0, β=2.0`) + H-Flip agreement damping (`IoU < 0.20 -> 0.5×` blend) -> cures `g8b_4`'s `-0.58 pp` Cust TTA dip (`79.64 -> ~80.8%`!).
- **`E2b` `B4.2` Correlation-Adaptive `HMM-Bayes-v2`:** Causal per-step `c_adj(b,t)` Forward-Filter + Dual-Evidence Empty Gate (`τ_hard(u) ∈ [0.38, 0.52]`, `p_peak < 0.82`) -> **projected `~61.3–61.8%` Pri** (`SA-V +2.5–3.8 pp`, `>= -0.05` `LVOS`/`Custom`!).
- **`E3b` `B4.3` Pass-1-Tracked `ROI-Zoom-v3` (`a0 < 1.0%`):** Hysteresis-snapped `1`-pass object tube + Guard 5 -> **projected `~61.8–62.5%` Pri / `~81.3%+` Cust**!
- **`E4` Strictly-Causal `512² + 640²` Multi-Scale TTA (`0.35/0.65`):** Separate `tta_ms640_*` keys post-`hyena_nd` `coord_step` + `(12808,4408)` FP8 SDPA -> **projected `~62.5–63.2%+` Pri / `~82.0%+` Cust** on frozen Gen 8B weights!

---

## 3. Gen 9A `10 × 120.0 s` Pure 1-Variable Screen Matrix (`results_vos/specs/gen9a_screen.json`)

### 3.1 Shared Gen 9A Base Stack (`<GEN8B_WINNER_PRESET>`, default `2-Tap` @ **`~88–92 ms @ 512²`** -> `~1,500` Steps in `120.0 s`!)

- **Lossless Infra:** Full Tier A (`F1c`, two-phase `ev_bwd_done`+aug ring, `G9-S3 (32,8)`, `DDPBF16ZClipHook` `bucket=64`, `NVLS=1` post-gate) + Tier B (`_scaled_mm_v2` + `_fast_triton_launch`, `GDN2` cache, `--vos-loss-backend q4`, `640²` P0 fixes) + **`Fast2Tap-v2-Exact`** (`#810`, `17/17` orig `GN`) + **Trunk Part A** (`#811`, `qkv_prep_fp8_v2`, `HyenaND rfft2` cache, `asym_kv_pool2x2`).
- **Base Precision & Defaults:** `Q1 OFF` (`L2` MXFP8 QKV/O + `NVFP4` MLP `skip_last_n=1, min_m=10000`, `FP8 SDPA`), `v6b_lvos_balanced`, `scale_jitter=0.25 (0.70..1.65) + zoom_out_mean_pad`, `tiny_zoom/tiny_zoom_in=0.15/0.15`, `distractor_loss_weight=0.15 -> 0.05` + Stage-1 ramp, **`aug_cooldown_end_frac=0.90`**, **`Power-EMA (0.015,0.030,0.060)` (`ema_update_every=2`)**, `cosWSD(0.30)`, `tsp=0.0`, Phase-0 locked **`Eval-v3`**.
- **Uniform `120 s` (`T ≈ 1,500` st) Horizon-Law WDs (identical across all 10 arms = zero confounding):** `lr=0.030`, `mlp_lr=1.05e-3`, `aux_lr=1.20e-3`, `weight_decay=0.0085`, `mlp_wd=0.030`, `aux_conv_wd=0.022`, `--embed-weight-decay 0.018`.

### 3.2 Complete 10-Arm Causal Matrix (9 Pure 1-Variable Arms vs `g9a_0`!)

| Run Name | Exact 1-Variable Delta vs `g9a_0` Control (Exact CLI / Spec Keys) | Est. `512²` `ms/st` (`120 s` St) | Scientific Hypothesis & Hard Promotion Gate to Gen 9B (`600 s`) |
| :--- | :--- | :---: | :--- |
| **`g9a_0_fast2tap_s15_ctrl`** | **Gen 9A Lossless Anchor:** `<GEN8B_WINNER_PRESET>` (`2-Tap` default) + full Tier A/B + **`Fast2Tap-v2-Exact`** + **Part A Trunk**, `Q1 OFF`, all 3 Gen 8B bugfixes, `Eval-v3` | **`~89 ms`** (**`~1,530` st**, `~33 GB`) | **Gate:** `step_ms <= 94 ms @ 512²` (`-35 ms` vs `g8b_4`!), `opt_p50 <= 0.34 ms`, `0` `reducer:337`, `0` spikes, `sum_r >= 0.996`, beats `g8a_8` (`48.06%` EMA) by `>= +1.8 pp`! |
| **`g9a_1_b1_longstride_aug`** | **`--b1-longstride-aug-prob 0.50`** (`#811/#812`: online per-frame spatial teleport/scale jitter + synthetic full-frame occ + batch hard-distractor paste + tiny out-zoom, keeping `50%` short-stride intact, SymInt-compiled, `0.0 ms` infer!) | `~89 ms` (`~1,530` st) | **Highest-ROI zero-FLOP leap (`#811` Mode #1–3)!** Directly attacks `SA-V`/`LVOS` `8×` stride & `0.72` reap cliff. **Promote if** `>= +0.40 pp` Pri EMA (`SA-V/LVOS >= +0.8 pp`) & `M23 >= g9a_0 - 0.25 pp`! |
| **`g9a_2_q1v2_hybrid`** | **`--nvfp4-qkv --nvfp4-qkv-hybrid-hg-only`** (`B2` `#805`: packed `[M, 6144]` NVFP4 on `H/G` + `[M_kv, 4096]` AsymKV + **`A`-block `wq/wk/wv` strictly `MXFP8`**!) | **`~86.5 ms`** (**`~1,575` st**) | Tests `-2.5 ms/st` speedup WITHOUT `g8b_1`'s `dancetrack -2.72 / DAVIS -0.90` loss! **Promote if** `step_ms <= g9a_0 - 1.8 ms`, `Pri >= g9a_0 - 0.05 pp`, `M23 >= g9a_0 - 0.10 pp`! |
| **`g9a_3_coswsd35_q4_losses`** | **`--wsd-decay-frac 0.35 --proto-loss-weight 0.05 --flicker-loss-weight 0.10 --occ-flicker-weight 0.05 --distractor-top-k 512 --occ-brier-weight 0.25`** (`#792, #798, #805, #811 B4.1` fused in `Q4`!) | `~89.3 ms` (`~1,525` st) | Tests `cosWSD(0.35)` + `L_proto` + `L_flicker` + `L_dist v2` Top-`512` + **`OccHead-v2` Brier calibration** (`+0.3 ms`). **Promote if** `>= +0.25 pp` Pri EMA OR (`>= +0.05` Pri & `occ_acc >= +0.8 pp` / `M23 >= +0.4 pp`)! |
| **`g9a_4_v9_mevis_lvis_longsav`** | **`--train-manifest data/manifests/train_manifest_v9_mevis_lvis_longsav.json --dataset-weights v9_mevis_lvis_longsav_balanced`** (`#803/#812`: `v8_clean` + classical-firewalled `mevisv2` `4.8k` + `lvis/coco_pseudo` `4k` + **`10k–15k` local authorized `SA-V` long-stride `16..64` clips**, `0` `pvsg`, `0` `lvis_val` leaks!) | `~89 ms` (`~1,530` st) | Permanently eliminates the `0.0%` `SA-V` `stride > 20` cliff AND adds `mevisv2` + `lvis_pseudo`! **Promote if** `>= +0.35 pp` Pri (`SA-V/LVOS >= +0.8 pp`) OR `>= +0.75 pp` `M23`/`mosev2`/`dancetrack`! |
| **`g9a_5_hr64_ridgelda_asymtopk`** | **Preset `<GEN8B_WINNER>_hr64_asymtopk`** (`#811 B2`, `+1.4–1.8 ms`, `100%` orig `GN`): **`HR64-RidgeLDA`** (`64×64` `(Σ_bg + λI)^{-1}(μ_fg - μ_bg)` `0.04 ms` Cholesky + `4-FG/8-Neg` global matcher in `2-Tap`'s `s=8` skip) + **`AsymKV-TopK`** (`L_kv=3272` on layers `6, 7`!) | `~90.8 ms` (`~1,500` st) | **Signature Gen 9 Architecture #1 (`#811` Mode #1–3)!** Infinite search radius + `4×` tiny-object resolution + `Σ_bg^{-1}` distractor whitening + un-blurred deep KV! **Promote if** `>= +0.30 pp` Pri EMA (`SA-V/LVOS >= +0.6 pp`) at `<= +2.2 ms`! |
| **`g9a_6_gdn_freeze_motion_occ2`** | **Preset `<GEN8B_WINNER>_gdnfreeze_q8`** (`#793, #804, #811 B3`: **Occlusion-Gated `GDN2` Layer-5 Freeze** `β_eff=g_vis·β` + **Stride-Adaptive `SAMURAIMotionGate`** + **`CausalObjDistQ8`** Phase-2 routed under `mid_corr_block.obj_dist_q8` + `L_q_aux/L_q_dist`!) | `~91.5 ms` (`~1,490` st) | **Signature Gen 9 Memory #2!** Freezes `GDN2` $S_t$ across occlusions (`SA-V reapJ`), disables linear motion veto on `stride=63` jumps, and adds learned occlusion-frozen `Q=8` object+distractor queries! **Promote if** `>= +0.30 pp` Pri EMA OR `>= +1.2 pp` `reapJ`/`LVOS`/`dancetrack` at `<= +3.0 ms`! |
| **`g9a_7_s8win2_or_ringproto`** | **Preset `<GEN8B_WINNER>_s8win2`** (`#793, #796`: `decoder.s8_win_fusion` Phase-2 routed — `f_s4→f_s8` zero-cat skip + `u_flow` prev-mask warp + `(T×8×8)` Strided-KV Temporal + shifted `(8×8)` Spatial FlashAttn; swap to **`RingProto-PS4x`** `+0.8 ms` if `PS4x` wins Gen 8B!) | `~92.0 ms` (`~1,480` st) | Motion-aware `s=8` (`64×64`) attention for thin limbs, boundaries `F`, and `<0.5%` tiny targets! **Promote if** `>= +0.25 pp` Pri EMA OR (`>= 0.00` Pri & `>= +0.60 pp` `F`/`M23`/`DAVIS`) at `<= +3.5 ms`! |
| **`g9a_8_640_stage4_polish`** | **`--prog-res-stages 256:0.10,384:0.25,512:0.50,640:0.15`** + `640²` eval (`#793, #796`: `M=51,232 % 32 == 0`, `AsymKV 20×20`, `hyena_nd` `coord_step`, `STATIC_FP8_SDPA (12808,4408)`) | `~142 ms @ 640²` (`~1,420` st, `~48 GB`) | High-res Stage-4 polish (`+56%` spatial tokens, `mbs=4` fits `268 GB` effortlessly!). **Promote if** `>= +0.50 pp` Pri (`640²` eval) & `>= -0.10 pp` at `512²` eval! |
| **`g9a_9_t16_v2_fixed_c3`** | **`--prog-res-stages 256:8:0.10,384:8:0.25,512:8:0.50,512:16:0.15 --t16-manifest train_manifest_v7_t16_real.json --t16-real-mix-prob 0.70 --t16-t8-interleave-prob 0.65`** *(fixed `#747` `C3`!)* | `~122 ms` Stg-4 blended (`~1,470` st, `~55 GB`) | Clean post-`C3`-fix long-horizon test (`~185 ms` `T=16` w/ `Fast2Tap-v2` + Part A + Tier A/B!). **Promote if** `>= +0.15 pp` `T=8` Pri (or `>= +0.50 pp` `LVOS`/`reapJ`) & `>= +1.0 pp` `T=16` eval! |

*(Total Gen 9A wall-clock budget: `10 × (120 s + ~35 s JIT + ~28 s Eval-v3) ≈ 30 min` on `8× B300`! All 9 arms `g9a_1..9` are strictly 1-variable against `g9a_0`!)*

---

## 4. Gen 9B `8 × 600.0 s` Mega-Showdown & Gluon Sub-`85 ms` Graduation Plan (Chasing `65–68%+` Pri & `84–86%+` Cust!)

### 4.1 Parallel Gluon Sub-`85 ms` Graduation Track (`Lane 5`, `#797, #805` — Built & Gated While Gen 9A Screens!)

While `g9a_0..9` runs (`~30 min`), graduate live `Triton 3.9.0` Blackwell Gluon (`tcgen05_mma_scaled` / `TMEM`) & Tier-C kernels through 1-GPU + 40-step 8-GPU DDP Gates:
1. **`gdn2_gluon_sm103.py`** (`-2.0 to -3.8 ms @ T=8`, **`-5.0 to -9.0 ms @ T=16`**, `192 KB` TMEM, `0` spills, `0.0` det).
2. **`nvfp4_mlp_gluon_sm103.py`** (`-2.5 to -4.5 ms @ 512²`, **`-4.0 to -7.0 ms @ 640²`**) -> Option 1 (bit-exact BF16 `h_pre` save) unconditional; Option 2 (FP8 E4M3 `max(h_pre,0)` save) + Tier `C1` (`skip_last_n=0, min_m=8000`) 1-var precision-gated in `g9b_6`!
3. **Projected Live 8-GPU `512²` Step Time (`Fast2Tap-v2` + Part A + Tier A/B + Gluon):** **`~81–85 ms @ 512²` (`7,700–8,200` steps inside `600.0 s` on `2-Tap`!!)**!

### 4.2 Exact 8-Run Gen 9B `600.0 s` Mega-Showdown (`results_vos/specs/gen9b_full.json`)

Every run uses exact `#798` closed-form Horizon-Law WDs (`cosWSD(0.35)`: `wd=31.36/T, mwd=113.6/T, cwd=79.5/T`; 4-Stage `640²` `cosWSD(0.30)`: `wd=30.12/T, mwd=109.1/T, cwd=76.4/T`), `Power-EMA (0.015, 0.030, 0.060)` (`ema_update_every=2`), `aug_cooldown_end_frac=0.90`, and Phase-0 locked **`Eval-v3` (`B4.2` Adaptive `HMM-Bayes-v2` + `B4.3` Tracked `ROI-Zoom-v3` + Clamped-Logit Full TTA + `MS-640`)**:

| Gen 9B Run (`600.0 s`) | Configuration Stacked From Gen 9A Winners | Est. `512²` `ms/st` (Est. `T`) | Exact `#798` Horizon-Law WDs (`wd / mwd / cwd / ewd`, `alr`, `WSD`) | Campaign Goal |
| :--- | :--- | :---: | :---: | :--- |
| **`g9b_1_gluon_fast2tap_data`** | **`Fast2Tap-v2` + Gluon (`GDN2 + NVFP4-MLP Opt1`) + Part A** + `Q1-v2` (if `g9a_2` passed) + **`v9_mevis_lvis_longsav`** + **`B1` Aug** + `g9a_3` losses | **`~84.5 ms`** (**`~7,900` st**) | `.0040 / .0144 / .0101 / .029` (`1.05m`, `cosWSD 0.35`) | **FIRST `~8,000`-step `2-Tap` `600 s` anchor!** Isolates pure speed + `SA-V` long-stride data leap (`63%+` Pri!) |
| **`g9b_2_hr64_asymtopk`** | `g9b_1` + **`HR64-RidgeLDA` + `AsymKV-TopK` (`L_kv=3272`)** (`g9a_5`!) | `~86.5 ms` (`~7,650` st) | `.0041 / .0148 / .0104 / .029` (`1.05m`, `cosWSD 0.35`) | Isolates `64×64` whitened global matcher + un-blurred tiny-object KV at `~7,650` st! |
| **`g9b_3_gdnfreeze_q8`** | `g9b_1` + **Occlusion-Gated `GDN2` Layer-5 Freeze + Adaptive `SAMURAIMotionGate` + `CausalObjDistQ8`** (`g9a_6`!) | `~87.0 ms` (`~7,650` st) | `.0041 / .0148 / .0104 / .029` (`1.05m`, `cosWSD 0.35`) | Isolates occlusion memory freeze + learned `Q=8` object+distractor queries at `~7,650` st! |
| **`g9b_4_super_chimera_512`** | `g9b_1` + **Combined `HR64-RidgeLDA + AsymKV-TopK + GDN2-Freeze + CausalObjDistQ8`** (+ `S8WindowFusion-v2` if `g9a_7` wins!) | `~88.5 ms` (`~7,500` st) | `.0042 / .0151 / .0106 / .029` (`1.05m`, `cosWSD 0.35`) | **Primary `512²` Super-Chimera (`65%+` Pri / `84%+` Cust)!** |
| **👑 `g9b_5_super_chimera_640`** | **`g9b_4` + `640²` Stage-4 Polish (`10/25/50/15`, Gluon `-5 ms @ 640²`, `AsymKV-TopK L_kv=5080`!)** | `~134 ms @ 640²` (**`~7,000` st**) | **`.0043 / .0156 / .0109 / .028`** (`1.08m`, **`cosWSD 0.30`**!) | **👑 FLAGSHIP `66–68%+` PRIMARY & `85–86%+` CUSTOM CHALLENGER!** |
| **`g9b_6_precision_c1_ab`** | `g9b_1` + **`NVFP4 S14-Plus` (`skip_last_n=0, min_m=8000`) + Gluon Opt-2 FP8 `h_pre`** *(1-var vs `g9b_1`!)* | **`~81.5 ms`** (**`~8,250` st!**) | `.0038 / .0138 / .0096 / .030` (`1.05m`, `cosWSD 0.35`) | Clean `600 s` precision gate for sub-`82 ms` (`>8,200` st) stretch tier! |
| **`g9b_7_ic2_or_ps4x_v9`** | **Gen 8B Runner-Up Decoder** (`2-Tap+IC2` w/ `#810` `-7 ms` fast IC2, OR `PS4x+RingProto`) + Gluon + `v9_mevis_lvis_longsav` + `B1` | `~92–98 ms` (`~6,600` st) | `.0047 / .0172 / .0120 / .028` (`1.08m`, `cosWSD 0.35`) | Preserves our `IC2` / `PS4x` Custom specialist line (`85%+` Cust!) |
| **`g9b_8_long_horizon_t16`** | `g9b_4` + **Fixed-`C3` `Stage-4 T=16` 2.0 (`10/25/50/15`, `p_inter=0.65`, Gluon `GDN2` `-9 ms @ T=16`!)** | `~115 ms` Stg-4 blended (`~7,150` st) | `.0042 / .0153 / .0107 / .028` (`1.08m`, **`cosWSD 0.30`**!) | Long-horizon `LVOS` / `reapJ` / `T=16` world-record specialist! |

### 4.3 Mandatory Pre-Launch 8-GPU Gate Checklist (Before Gen 9A & Before Gen 9B)
- **Pre-Gen-9A Gate (`40` steps each on `g9a_0`, `g9a_2`, `g9a_5`, `g9a_6`, `g9a_8`):** Assert `Fast2Tap-v2-Exact` parity `<1e-4` & `g9a_0 <= 94 ms @ 512²`, `256²/384² data_ms <= 0.5 ms`, `opt_p50 <= 0.35 ms`, `G9-S3 (32,8)` `0` syncs & `steady_cg == 1`, `DDPBF16ZClipHook` `0` NaNs & `sum_r >= 0.996`, `0` `reducer.cpp:337` warnings, `g9a_5/6` `48/48` MXFP8 & `1.0000×` ZeRO-1, `AsymKV-TopK` `(3272, 5080)` FP8 SDPA active, and `g9a_8` `640²` `(12808, 4408)` FP8 SDPA + `hyena_nd` `coord_step` clean!
- **Pre-Gen-9B Gate (`40` steps on `g9b_1`, `g9b_5`, `g9b_6`):** Assert Gluon `GDN2` + `NVFP4-MLP` `0` spills, `0.0` determinism, `g9b_1 <= 86 ms @ 512²`, `g9b_5` `640²` `<= 140 ms`, `0` mid-run Dynamo recompiles across `256→384→512→640` & `90%` BF16 cooldown!
