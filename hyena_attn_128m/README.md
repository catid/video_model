# ~128M Video-Native HyenaND + Full Attention VOS Distillation (`hyena_attn_128m`)

> **Campaign Status**: **112/112 clean from-scratch & Stage-2 runs** across **15 completed rounds** (`560/560` 5-dataset evaluations, `28` tested ~128M video-native architectures, `0` NaNs, `0` steady-state & Stage-2 recompiles; **Round 15 DELIVERED A SINGLE-MODEL 5/5 BENCHMARK SWEEP — `71.21%` 5-ds / `71.70%` DAVIS / `56.19%` MOSE (`+2.31` jump, `71.7%` Teacher!) / `78.82%` YTVOS (`90.7%` OF SAM-2.1 LARGE `1024²` TEACHER RAW!!) / `75.20%` AL-v1 / `74.13%` AL-v2!!**).  
> **Hardware**: 6-host / 16× NVIDIA RTX PRO 6000 Blackwell (96 GB, `sm_120`) cluster.  
> **Teacher Ceiling (`facebook/sam2.1-hiera-large`, `1024×1024`)**: DAVIS-17 **91.06%** | MOSE-dev **78.38%** | YTVOS-19 **86.90%** | AutoLabel-v1 **87.52%**.

This subfolder shares our full audited **Wave-15 + Round-15 (`71.21%` 5/5 Sweep Milestone)** codebase, configs, orchestrator, test suites, and verified experimental results (`reports/DISTILL_REPORT.md`, `reports/RESEARCH_LOG.md`) for teams scaling video-native HyenaND + Full Attention + Discriminative Correspondence architectures to **400M+ parameters**.

---

## 1. 60-Second Executive Takeaways (112 Verified Runs — Single-Model 5/5 Benchmark Sweep!)

From **Round 1 (`37.49%` 5-ds / `35.65%` DAVIS)** → **Round 10 4G (`61.32%`)** → **Round 12 (`66.51%`, `AnchorCorrS16`)** → **Round 14 (`70.21%`, `MFBankCorr16` 90m 4G)** → **Round 15 (`71.21%` 5-ds / `71.70%` DAVIS / `56.19%` MOSE / `78.82%` YTVOS [`90.7%`T RAW!] / `75.20%` AL-v1 / `74.13%` AL-v2 — `+33.72` pts 5-ds & `+36.05` pts DAVIS from Round 1!!)**:

**Key Verified Round 15 Breakthroughs (ZERO NaNs, ZERO Recompiles)**:
1. **Single-Model 5/5 Record Sweep (`r15_stage2_448_champ_hgha_4g`, `vid_hgha_discmf_128m`, 75m 4G Stage-2 `448×768` Teacher-Anchored `SAM-2.1 448×768`)**:
   - Warm-started from R14 `#1` (`70.21%`), adding `DiscMFBankCorr16` (`OnlineDiscriminativeMatcher` Ridge-LDA + MIRAS-Yaad Hard-Neg Huber fast weights, `disc_q=-0.063, disc_out=-0.069` cleanly engaged!) + `448×768` Teacher-Anchored `SAM-2.1` (`stop=0.50`) delivered **`71.21%` 5-ds (`+0.99`) / `68.90%` 3-std (`+1.41`) / `71.70%` DAVIS (`+0.62`, `78.7%`T) / `56.19%` MOSE (`+2.31!!`, `71.7%`T) / `78.82%` YTVOS (`+1.03`, `90.7%`T RAW!!) / `75.20%` AL-v1 (`+0.09`, `85.9%`T) / `74.13%` AL-v2 (`+0.39`)**!
   - Confirmed on 2G too (`r15_stage2_448_teacher_ws`, `68.19%` NEW `#1` 2G): Teacher-Anchored `SAM-2.1 448×768` beat Pure-GT `448×768` (`67.98%`) by **`+0.21` 5-ds / `+0.60` MOSE (`51.84%`) / `+0.55` AL-v1 (`72.40%`) / `-0.0099` flicker (`0.0889`)**!
2. **`vid_vit5_s8_sprint_discmf_128m` (`SPRINT 2H:2G:4A AsymKV + DiscMFBankCorr16 + UncIterCorr2Pass`) Sets 3 New From-Scratch Records**:
   - **#1 From-Scratch DAVIS (`71.14%`) & #1 From-Scratch MOSE (`54.38%`, `+0.51` vs R14 `hgha_4g` / `+0.93` vs R14 `vit5_s8_4g`!)** on 90m 4G (`r15_champ_sprint_discmf_4g`, `70.08%` 5-ds, `11.91 c/s`, **`7.48 FPS / 4.69 GB` @ 1080p**)!
   - **#1 45m 2G From-Scratch Overall (`66.98%` 5-ds)** on `cashew_a` (`wd=0.05`): pure 1-var `DiscMF+UncIter` gained **`+0.17` 5-ds / `+0.29` 3-std / `+0.18` M / `+0.65` Y / `+0.29` A2** over R14 `SPRINT` and beat `vid_vit5_s8_discmf_128m` (`acorn_a`) by **`+0.44` 5-ds / `+0.70` M / `+0.79` Y** while `+9.5%` faster & `-3.7G` leaner!
3. **Zero-Train-Cost `--eval-tta-hflip` Bonus**: Pushed R14 `#1` (`70.21%`) → **`70.88%` 5-ds / `78.26%` YTVOS (`90.1%`T)** and R14 Stage-2 (`67.98%`) → **`68.74%` 5-ds (`+0.74 pp`)** across ALL 5/5 datasets!

| Rank / Category | Run ID | Arch | Budget / Tier | **5-ds Mean** | DAVIS-17 | MOSE-dev | YTVOS-19 | AL-v1 | AL-v2 | Flicker | Peak VRAM | Throughput |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **ALL-TIME #1 OVERALL (5/5 SWEEP!!)** | **`r15_stage2_448_champ_hgha_4g`** | `vid_hgha_discmf_128m` (`Stage-2 448×768 TA`) | 75m `4G` (`maxq_4g`) | **71.21%** | **71.70%** | **56.19%** | **78.82%** | **75.20%** | **74.13%** | 0.0883 | 55.4G | `7.18 c/s` |
| **#1 From-Scratch 5-ds (90m 4G)** | `r14_champ_hgha_mfcorr16_4g` | `vid_hgha_mfcorr16_128m` (`+ μP`) | 90m `4G` (`maxq_4g`) | **70.21%** | 71.07% | 53.87% | 77.53% | 75.10% | 73.49% | 0.0818 | 72.1G | `11.65 c/s` |
| **#1 From-Scratch DAVIS & MOSE (90m 4G)** | **`r15_champ_sprint_discmf_4g`** | `vid_vit5_s8_sprint_discmf_128m` | 90m `4G` (`maxq_4g`) | **70.08%** | **71.14%** | **54.38%** | 76.72% | 74.58% | 73.56% | 0.0897 | 70.5G | `11.91 c/s` |
| **#1 2G Overall (`Stage-2 448×768 TA`)** | **`r15_stage2_448_teacher_ws`** | `vid_vit5_s8_mfcorr16_128m` (`TA 448×768`) | 45m `2G` (`ws_2g`) | **68.19%** | 69.37% | 51.84% | 75.66% | 72.40% | 71.68% | 0.0889 | 54.6G | `4.52 c/s` |
| **#1 45m 2G From-Scratch Overall** | **`r15_vit5_s8_sprint_discmf_srv`** | `vid_vit5_s8_sprint_discmf_128m` | 45m `2G` (`server_2g`) | **66.98%** | 67.78% | 50.90% | 74.58% | 71.37% | 70.26% | 0.0969 | 70.3G | `7.48 c/s` |
| **ALL-TIME #1 FLICKER (`<0.079`!)** | `r14_vit5_s8_sprint_mfcorr16_srv` | `vid_vit5_s8_sprint_mfcorr16_128m` | 45m `2G` (`server_2g`) | 66.81% | 67.73% | 50.72% | 73.93% | 71.71% | 69.97% | **0.0785** | 69.5G | `7.66 c/s` |
| **Fastest/Leanest (`9.37 FPS` 1080p)** | `r11_vit5_wide_iso_ws` | `vid_vit5_hhha_wide_iso_128m` (`D=896 L=12`) | 45m `2G` (`ws_2g`) | 58.84% | 57.73% | 44.81% | 65.88% | 62.01% | 63.75% | 0.1115 | **49.9G** | **`9.49 c/s`** |

---

## 2. Verified Winning Recipe (Ready to Port Directly to 400M+)

### A. Architecture Stack (28 ~128M Architectures Tested — `src/models/` & `ARCHITECTURE_MATRIX.md`)
1. **`DiscMFBankCorr16` + `UncIterCorr2PassMaskDecoder` (`src/models/temporal_mem_attn.py`) — MUST-HAVE (`+6.5+` pts 5-ds, `+2.3` MOSE!)**:
   - **`AnchorCorrS16` + `MFBankCorr16`** (`t_anchor + t_prev + occlusion-frozen t_prev_vis + 7×7 Local4DCorr`) + **`OnlineDiscriminativeMatcher`** (closed-form `O(N_c·D_p)` Diagonal Ridge-LDA + 3-step Hard-Negative MIRAS-Yaad Huber / ETTT fast weights at `s16`, `388 B/obj`, strictly occlusion-frozen!) + `O(HW)` `s16→s8` flow-warped `prev_mask` prior + **`UncIterCorr2Pass`** (Pass-1 top-1 vs top-2 multi-object margin uncertainty gating). Zero-init residual gates give **exact `0.00e+00` Step-0 warm-start** from prior checkpoints at only `+0.28%` step cost!
2. **`vid_hgha_discmf_128m` (`129.04M`) + `Spectral-μP` — All-Time 5/5 Champion (`71.21%` 5-ds, `71.70%` D, `56.19%` M, `78.82%` Y, `75.20%` A1, `74.13%` A2, `6.94 FPS / 5.54G` @ 1080p)**.
3. **`vid_vit5_s8_sprint_discmf_128m` (`128.09M`) — #1 From-Scratch DAVIS (`71.14%`), MOSE (`54.38%`), 45m 2G (`66.98%`) & Speed/VRAM Champion (`7.48 FPS / 4.69G` @ 1080p)**:
   - Native `s4+s8` HyenaND skips + **`SPRINT 2H:2G:4A`** (`H_st - G_st - A_asym - A_asym × 4`) with Prompt-Pinned Asymmetric-KV (`-95 MB` bb state) + `DiscMFBankCorr16` + `UncIterCorr2Pass`.

### B. Optimizer, Schedule & Multi-GPU Scaling (`src/optim/muon.py`, `src/train_distill.py`)
1. **Standard Hybrid GPU Muon + Vectorized `_foreach_` `Cautious-AdamW`** (`+0.82` 5-ds / `+2.78` MOSE, `+0.35 ms/step`, `muon_include_conv1x1: true`, `muon_precond: none`, `muon_nesterov_alpha: 1.0`).
2. **Dual-Width `Spectral-μP` (`muon_scale_mode: mup`, `d_ref=768`)** on multi-width pyramids (`vid_hgha_*`); `spectral` on uniform-width `ViT-5`.
3. **WSD with Cosine Decay (`wsd_decay_type: cosine`)**:
   - Stage-1 `384×640` `2G` (`eff_bs=8`): `mlr=1.8e-3, alr=4.5e-4, wd=0.01`, `stop=0.65`, `wsd_decay_frac=0.35`.
   - Stage-1 `384×640` `4G` (`eff_bs=16`): conservative sqrt-scaled **`mlr=2.2e-3, alr=6.0e-4, wd=0.01`**, `stop=0.65`, `wsd_decay_frac=0.35`.
   - Stage-2 `448×768` Teacher-Anchored Polish (`bs=2×2`, `SAM-2.1 448×768`, `stop=0.50`, `freeze_bb=0.10–0.15`, `wsd_decay_frac=0.40`): **`mlr=4.5–5.5e-4, alr=3.0e-4, wd=0.01`** (`+0.99` to `+1.33` 5-ds, **`+2.31` MOSE!**).
4. **Late-Tail SWA (`fast_multi_swa85`)** + **Zero-Train-Cost Streaming H-Flip TTA (`--eval-tta-hflip`, `+0.66–0.74 pp` FREE across ALL 5/5 datasets!)**.

### C. Proven Augmentations & Distillation
- **`SAM-2.1 Large` `features_only=true` aspect-matched (`384×640` S1, `448×768` S2)** + `temporal_stride_mix: true` (`{1..4}`, `+0.59` / `+1.84` M) + `tiny_zoom_prob: 0.20` + `empty_max_logit_weight: 0.30` + `scale_jitter_prob: 0.25` + `prompt_part_drop_prob: 0.10` (`+1.02` D / `+1.04` M).

---

## 3. Dead-Ends & Trade-Offs to Skip at 400M+

1. **Native 3D FFT Hyena**, **ConvStem / ResFormer / Multi-Tap FPN**, **Isotropic `s16` `H-G-H-A` without `2×` Attention (`SPRINT` wins instead!)**, **Heavy `bnd=0.30 + tiny_boost=2.0`** (`-2.48` MOSE), **Heavy `synth_occ=0.25`** (helped YTVOS `+0.74` / AL-v2 `+0.57` but clipped DAVIS `-1.97`), **Dual-Teacher DINOv2-L**, **Full-Video Logit KD**, **Early SWA (`0.65`)**, **Mid-run Stage-2 `bs=2×2` (use dedicated warm-start polish instead!)**, **Decoupled `mwd=0.005/awd=0.05`**, **`Turbo-AOL + MARS-α=0.50`**, **`RMSNorm2D` (keep `GroupNorm`!)**.

---

## 4. Essential Blackwell `sm_120` Systems Fixes

See `OPTIMIZATION_REPORT.md`, `src/train_distill.py`, `src/models/{st_blocks,temporal_mem_attn}.py`, and `src/optim/{ema,muon,eval_utils}.py`:
1. **CUDA `13.2` / `13.4` ONLY (NEVER `13.5`)**; **Strictly `RMSNorm(..., use_quack=False)` everywhere**.
2. **Blackwell `sm_120` Non-Contiguous `bf16` Strided `aten.bmm` cuBLAS Fix**: `.contiguous()` on operands before `bmm`/SDPA/GEMMs — verified `0` cuBLAS faults across all `24/24` compiled `corr16`/`itercorr`/`mfcorr16`/`discmf` runs!
3. **Aliased Submodule EMA Reload & Warm-Start Reconcile**: verified exact `0.00e+00` diff across `570–919` pairs on all `56/56` live R12–R15 checkpoints!
4. **Vectorized `_foreach_` `Cautious-AdamW`** (`84×` faster: `+0.35 ms/step`), **Regional `.forward_clip` Compile**, **`subq_ops_auto` HyenaND FFT**, **OOM-Proof Streaming H-Flip TTA (`decode_hflip_tta_streaming`)**, **`_preserve_training_caches(model)`**, **DDP `static_graph=True` only when `grad_accum == 1`**, and **Strictly `/home`-Only Storage & Per-Rank Caches**.

---

## 5. Directory Map

- `src/models/` — All **28** ~128M video-native architectures (`distill_vos_models.py`, `video_backbones.py`, `st_blocks.py`, `temporal_mem_attn.py` incl. `AnchorCorrS16`, `IterCorr2Pass`, `MFBankCorr16`, `DiscMFBankCorr16`, & `UncIterCorr2Pass`, `components.py`, `base_vos.py`) + benchmarks (`bench_models*.json`).
- `src/optim/` — Hybrid GPU `Muon` (`muon.py`), `MultiEMA` + late-tail SWA (`ema.py`), GPU `F.conv2d` evaluator + `HMM-Bayes` + `decode_hflip_tta_streaming` (`eval_utils.py`), stack/Wave-12–15 tests.
- `src/losses/` — Multi-scale `s8+s16` Feature KD + Temporal-Delta + Affinity + Empty-Frame Calibration + Pass-1 Uncertainty Aux Loss + Hard GT VOS loss (`distill_loss.py`).
- `src/teacher/` — Online `SAM-2.1 Large` (`384×640` & `448×768`) & `DINOv2-Large` wrappers.
- `src/data/` — Video clip dataset (`vos_dataset.py` incl. `temporal_stride_mix`, `tiny_zoom_prob`, `scale_jitter_prob`, `prompt_part_drop_prob`, `synth_occlusion_prob`), tar reader, AutoLabel pipelines.
- `src/train_distill.py` — Full wall-clock DDP distillation & Stage-2 high-res Teacher-Anchored warm-start trainer.
- `configs/` — `base_distill.yaml` + all **28** per-architecture configs.
- `orchestrator/` — 6-host/16-GPU slot launcher (`launch_distill.py`), env builder (`env_distill.py`), auto-reporter (`report_distill.py`), and all wave manifests (`wave_r1.yaml` – `wave_r15.yaml`).
- `tests/` — Full GPU architecture & streaming parity suite (`test_models_128m.py`).
- `reports/` — Auto-generated **112-run** leaderboard (`DISTILL_REPORT.md`, 28/28 archs Sec-3) & cumulative R1–R15 research log (`RESEARCH_LOG.md`).
- Top-level technical reports: `ARCHITECTURE_MATRIX.md`, `OPTIMIZATION_REPORT.md`, `TEACHER_REPORT.md`, `AUTOLABEL_DATA.md`.
