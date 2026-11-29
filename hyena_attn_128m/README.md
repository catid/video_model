# ~128M Video-Native HyenaND + Full Attention VOS Distillation (`hyena_attn_128m`)

> **Campaign Status**: **106/106 clean from-scratch runs** across **14 completed rounds** (`530/530` 5-dataset evaluations, `25` tested ~128M video-native architectures, `0` NaNs, `0` steady-state & Stage-2 recompiles; **Round 14 SHATTERED THE `70%` 5-DATASET MEAN & `71%` DAVIS-17 BARRIERS FROM SCRATCH — `70.21%` 5-ds / `71.07%` DAVIS / `53.87%` MOSE / `77.78%` YTVOS (89.5% of SAM-2.1 Large `1024²` Teacher!) / `75.10%` AL-v1 (85.8% Teacher!) / `73.75%` AL-v2 / `0.0785` Flicker!!**).  
> **Hardware**: 6-host / 16× NVIDIA RTX PRO 6000 Blackwell (96 GB, `sm_120`) cluster.  
> **Teacher Ceiling (`facebook/sam2.1-hiera-large`, `1024×1024`)**: DAVIS-17 **91.06%** | MOSE-dev **78.38%** | YTVOS-19 **86.90%** | AutoLabel-v1 **87.52%**.

This subfolder shares our full audited **Wave-14 + Round-14 (`>70%` 5-ds Milestone)** codebase, configs, orchestrator, test suites, and verified experimental results (`reports/DISTILL_REPORT.md`, `reports/RESEARCH_LOG.md`) for teams scaling video-native HyenaND + Full Attention + Correspondence architectures to **400M+ parameters**.

---

## 1. 60-Second Executive Takeaways (106 Verified Runs — Historic `>70%` 5-ds From-Scratch Milestone!)

From **Round 1 (`37.49%` 5-ds / `35.65%` DAVIS)** → **Round 5 4G (`58.69%`)** → **Round 10 4G (`61.32%`)** → **Round 12 (`66.51%`, `AnchorCorrS16`)** → **Round 13 (`66.86%`)** → **Round 14 (`70.21%` 5-ds / `71.07%` DAVIS / `53.87%` MOSE / `77.78%` YTVOS / `75.10%` AL-v1 / `73.75%` AL-v2 / `0.0785` flicker — `+32.72` pts 5-ds & `+35.42` pts DAVIS from Round 1!!)**:

**ALL 6/6 Round 14 Hypotheses Won Cleanly (ZERO NaNs, ZERO Recompiles)**:
1. **BOTH 90m 4-GPU Grand Champions (`eff_bs=16`) Broke `70%` 5-ds From Scratch** (stacking ALL 5 proven R13 winners + Wave-14 `MFBankCorr16` + `IterCorr2Pass` at conservative sqrt-scaled `mlr=2.2e-3 / alr=6.0e-4` with strictly monotonic `30m → 60m → 90m` scaling!):
   - 🥇 **`r14_champ_hgha_mfcorr16_4g`** (`vid_hgha_mfcorr16_128m + Spectral-μP`): **`70.21%` 5-ds (`+8.89` vs R10 4G!!)** | **`71.07%` DAVIS (`78.1%`T)** | **`53.87%` MOSE (`68.7%`T)** | `77.53%` YTVOS (`89.2%`T) | **`75.10%` AL-v1 (`85.8%`T)** | `73.49%` AL-v2 | `0.0818` flk!
   - 🥈 **`r14_champ_vit5_s8_mfcorr16_4g`** (`vid_vit5_s8_mfcorr16_128m`): **`70.09%` 5-ds (`+8.77` vs R10 4G!!)** | `70.93%` DAVIS (`77.9%`T) | `53.45%` MOSE | **`77.78%` YTVOS (`89.5%`T!!)** | `74.53%` AL-v1 | **`73.75%` AL-v2** | `0.0864` flk!
2. **`SPRINT 2H:2G:4A Prompt-Pinned AsymKV` (`vid_vit5_s8_sprint_mfcorr16_128m`) = NEW #1 From-Scratch Architecture + All-Time #1 Flicker (`0.0785`)**: Beat `vid_vit5_s8_mfcorr16_128m` on matched `server_2g` by **`+0.14` 5-ds / `+0.38` 3-std / `+0.73` D / `+0.22` M / `-0.0198` flk** while running **`+9.3%` faster (`7.66` vs `7.01 c/s`), `-3.5G` leaner (`69.5G` vs `73.0G`), and `7.65 FPS` @ 1080p** (`60.69%` @ 15m new 15m record)!
3. **Dedicated Stage-2 `448×768` Warm-Start Polish (`r14_stage2_448_polish_ws`, 45m 2G Pure GT)**: Jumped R13 `#1` (`66.86%`) → **`67.98%` 5-ds (`+1.12` across ALL 5/5 datasets: `+1.35` M, `+1.70` Y, `+1.58` A1, `+0.94` A2)** — and adding zero-train-cost `--eval-tta-hflip` pushed it another **`+0.74 pp` → `68.74%` 5-ds / `69.92%` D / `52.11%` M / `76.88%` Y (`88.5%`T) / `72.62%` A1**!
4. **Pure 1-Var `MFBankCorr16` (`t_prev_vis + 7×7 Local4DCorr`)**: **`+0.33` 5-ds / `+0.62` Y / `+0.59` A1 / `+0.66` A2** over `IterCorr2Pass` (`+0.58` 5-ds vs `AnchorCorrS16`).
5. **Pure 1-Var Causal ROI-Zoom (`0.25`) + Tiny-Guarded Prompt-Part Drop (`0.10`)**: **`+0.25` 5-ds / `+0.71` 3-std / `+1.02` DAVIS (`68.49%`) / `+1.04` MOSE (`49.20%`)** over R12 `hhha_corr16_maxq`!

| Rank / Category | Run ID | Arch | Budget / Tier | **5-ds Mean** | DAVIS-17 | MOSE-dev | YTVOS-19 | AL-v1 | AL-v2 | Flicker | Peak VRAM | Throughput |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **ALL-TIME #1 OVERALL (90m 4G!!)** | **`r14_champ_hgha_mfcorr16_4g`** | `vid_hgha_mfcorr16_128m` (`+ μP`) | 90m `4G` (`maxq_4g`) | **70.21%** | **71.07%** | **53.87%** | 77.53% | **75.10%** | 73.49% | 0.0818 | 72.1G | `11.65 c/s` |
| **ALL-TIME #2 & #1 YTVOS/AL-v2** | **`r14_champ_vit5_s8_mfcorr16_4g`** | `vid_vit5_s8_mfcorr16_128m` | 90m `4G` (`maxq_4g`) | **70.09%** | 70.93% | 53.45% | **77.78%** | 74.53% | **73.75%** | 0.0864 | 73.0G | `10.98 c/s` |
| **ALL-TIME #1 2G (`Stage-2 448×768`)** | **`r14_stage2_448_polish_ws`** | `vid_vit5_s8_mfcorr16_128m` (`Warm-Start`) | 45m `2G` (`ws_2g`) | **67.98%** | 69.41% | 51.24% | 75.82% | 71.85% | 71.58% | 0.0988 | 51.9G | `4.75 c/s` |
| **#1 45m 2G From-Scratch** | `r13_vit5_s8_corr16_clean_ws` | `vid_vit5_s8_corr16_128m` (`Clean Muon`) | 45m `2G` (`ws_2g`) | **66.86%** | 69.37% | 49.89% | 74.12% | 70.28% | 70.64% | 0.0876 | 69.1G | `7.47 c/s` |
| **#1 `server_2g` & #1 FLICKER (`SPRINT`!)** | **`r14_vit5_s8_sprint_mfcorr16_srv`** | `vid_vit5_s8_sprint_mfcorr16_128m` | 45m `2G` (`server_2g`) | **66.81%** | 67.73% | 50.72% | 73.93% | 71.71% | 69.97% | **0.0785** | 69.5G | `7.66 c/s` |
| **#1 `maxq_2g` From-Scratch (`μP`)** | `r13_hgha_corr16_mup_maxq` | `vid_hgha_corr16_128m` (`+ Spectral-μP`) | 45m `2G` (`maxq_2g`) | **66.51%** | 68.49% | 50.17% | 73.42% | 70.63% | 69.86% | 0.0892 | 68.0G | `6.55 c/s` |
| **Fastest/Leanest (`9.37 FPS` 1080p)** | `r11_vit5_wide_iso_ws` | `vid_vit5_hhha_wide_iso_128m` (`D=896 L=12`) | 45m `2G` (`ws_2g`) | 58.84% | 57.73% | 44.81% | 65.88% | 62.01% | 63.75% | 0.1115 | **49.9G** | **`9.49 c/s`** |

---

## 2. Verified Winning Recipe (Ready to Port Directly to 400M+)

### A. Architecture Stack (25 ~128M Architectures Tested — `src/models/` & `ARCHITECTURE_MATRIX.md`)
1. **`MFBankCorr16` + `IterCorr2PassMaskDecoder` (`src/models/temporal_mem_attn.py`) — MUST-HAVE (`+6.0+` pts 5-ds!)**:
   - Builds on `AnchorCorrS16` (`+5.44–5.92` pts) by adding occlusion-frozen **`t_prev_vis`** memory (retains last confident visible frame across multi-frame occlusions!) + **`7×7` (`r=3`) Local4DCorr** at `s16` (`+0.33` over `IterCorr2Pass`) + Pass-2 multi-object competition & `O(HW)` `s8/s4` FG/BG/5×5-ring-BG cosine prototypes (`+0.26` over `AnchorCorrS16`). Zero-init gates ensure **exact `0.00e+00` Step-0 warm-start** from prior checkpoints!
2. **`vid_hgha_mfcorr16_128m` (`128.98M`) + `Spectral-μP` — Overall / DAVIS / MOSE / AL-v1 Champion (`70.21%` 5-ds, `71.07%` D, `53.87%` M, `75.10%` A1, `0.0818` flk, `7.08 FPS` 1080p)**:
   - 4-stage multi-width Tri-Hybrid **`H-G-H-A`** pyramid (`HyenaND + Causal Frame-Chunk GatedDeltaNet + HyenaND + Full Attention`, `dims=(128,256,576,896)`) + `MFBankCorr16` + `IterCorr2Pass`.
3. **`vid_vit5_s8_sprint_mfcorr16_128m` (`128.02M`) — #1 From-Scratch Speed-Accuracy & Flicker Champion (`66.81%` 45m 2G, `0.0785` flk, `7.65 FPS` / `4.68 GB` @ 1080p)**:
   - Native `s4+s8` HyenaND skips + **`SPRINT 2H:2G:4A`** (`H_st - G_st - A_asym - A_asym × 4`) with **Prompt-Pinned Asymmetric-KV** (1× full-res `t=0` anchor + `2×2` pooled `t>=1` K/V, `-95 MB` backbone state, `-812 MB` 1080p state!) + `MFBankCorr16` + `IterCorr2Pass`.
4. **`vid_vit5_s8_mfcorr16_128m` (`128.45M`) — #1 YTVOS (`77.78%`, `89.5%`T) & AL-v2 (`73.75%`) Champion (`70.09%` 5-ds, `70.93%` D)**.

### B. Optimizer, Schedule & Multi-GPU Scaling (`src/optim/muon.py`, `src/train_distill.py`)
1. **Standard Hybrid GPU Muon + Vectorized `_foreach_` `Cautious-AdamW` (`+0.82` 5-ds / `+2.78` MOSE, `+0.35 ms/step`)**:
   - `optimizer: muon`, `muon_precond: none`, `muon_nesterov_alpha: 1.0`, `muon_rms_scale: 0.2`, `ns_steps: 5`, Nesterov `0.95`, `muon_include_conv1x1: true` (`~92%` of weights), `adamw_cautious: true`.
   - **`muon_scale_mode: mup`** (Dual-Width `Spectral-μP`, `d_ref=768`) for multi-width pyramids (`vid_hgha_*`); `spectral` for uniform-width `ViT-5`.
2. **WSD with Cosine Decay (`lr_schedule: wsd`, `wsd_decay_type: cosine`, `wsd_decay_frac: 0.35`)**:
   - `eff_bs=8` (`2G`): `muon_lr=1.8e-3`, `adamw_lr=4.5e-4`, `wd=0.01/0.01`.
   - `eff_bs=16` (`4G`): **conservative sqrt-scaled `muon_lr=2.2e-3`, `adamw_lr=6.0e-4`, `wd=0.01/0.01`** — eliminates 4G plateau overheat and gives strictly monotonic scaling (`66.3 → 69.1/70.5 → 71.1%`!).
3. **Late-Tail SWA + Multi-EMA (`--ema-mode fast_multi_swa85`)** + **Zero-Train-Cost Streaming H-Flip TTA (`--eval-tta-hflip`, `+0.66–0.74 pp` FREE across ALL 5/5 datasets!)**.

### C. Online Distillation, Data & Stage-2 High-Res Warm-Start Recipe
- **Stage-1 (`384×640`, `teacher_stop_frac: 0.65`)**: Aspect-matched `SAM-2.1 Large` `features_only=true` (GT `1.5` + cosine Feature KD `2.5` + Affinity `0.25` + Temporal-Delta `0.25` + `empty_max_logit_weight=0.30`) → Stage-2 pure-GT cosine decay, `bs=4×ga=1`, `drop_path_rate=0.05`.
- **Proven Augmentations**: **`temporal_stride_mix: true` (`{1..4}`, `+0.59` / `+1.84` M)** + **`tiny_zoom_prob: 0.20`** + **`scale_jitter_prob: 0.25` + `prompt_part_drop_prob: 0.10` (`+1.02` D / `+1.04` M)**.
- **Dedicated Stage-2 `448×768` Warm-Start Polish (`--init-from <best.ckpt> --init-strict false --freeze-backbone-frac 0.15`, `bs=2×2`, `mlr=4.5e-4/alr=1.5e-4`, `cosWSD(0.40)`)**: Fresh warmup + plateau + cosine + SWA at `448×768` delivers **`+1.12` across ALL 5/5 datasets** (`+1.70` YTVOS, `+1.58` AL-v1, `+1.35` MOSE)!

---

## 3. Dead-Ends & Trade-Offs to Skip at 400M+

1. **Native 3D FFT Hyena (`vid_hhaa_3d_native_128m`)**: Slowest & worst (`-7.05` D) → use factorized `2D HyenaND + 1D Causal Temporal Hyena`.
2. **ConvStem / ResFormer / Multi-Tap FPN**: Trailed isotropic `ViT-5` by `-3.7` to `-5.0` pts (whereas native `s4+s8` HyenaND skips gained `+3.10` D!).
3. **Isotropic `s16` `H-G-H-A` (`vid_vit5_s8_hgha_*`) without `2×` Attention**: Trailed pure `HHHA` on DAVIS (`-0.46` to `-1.40`) — whereas **`SPRINT 2H:2G:4A` (`AsymKV`)** AND **4-stage `vid_hgha_*` pyramids** BOTH won decisively!
4. **Heavy `boundary_loss_weight=0.30 + tiny_obj_loss_boost=2.0`** (`-2.48` MOSE), **Dual-Teacher DINOv2-L**, **Full-Video Logit KD**, **Early SWA (`0.65`)**, **Mid-run Stage-2 `bs=2×2` (`-2.5` pts; use dedicated warm-start polish instead!)**, **Decoupled `mwd=0.005/awd=0.05` (`-2.21`)**, **`Turbo-AOL + MARS-α=0.50` (`-1.94`)**, **`RMSNorm2D` (keep `GroupNorm`!)**.

---

## 4. Essential Blackwell `sm_120` Systems Fixes

See `OPTIMIZATION_REPORT.md`, `src/train_distill.py`, `src/models/{st_blocks,temporal_mem_attn}.py`, and `src/optim/{ema,muon,eval_utils}.py`:
1. **CUDA `13.2` / `13.4` ONLY — NEVER `CUDA 13.5`**; **Strictly `RMSNorm(..., use_quack=False)` everywhere**.
2. **Blackwell `sm_120` Non-Contiguous `bf16` Strided `aten.bmm` cuBLAS Fix**: `.contiguous()` on operands before `bmm`/SDPA/GEMMs — verified `0` cuBLAS faults across all `18/18` compiled `corr16`/`itercorr`/`mfcorr16` runs!
3. **Aliased Submodule EMA Shadow Reload & Warm-Start Reconcile (`src/optim/ema.py`, `src/train_distill.py`)**: Deduplicate by `data_ptr()` and reconcile aliased pairs (`feature_encoder.{backbone,neck}.* == {backbone,neck}.*`) — verified exact `0.00e+00` across `570–919` pairs on all `44/44` live R12–R14 checkpoints!
4. **Vectorized `_foreach_` `Cautious-AdamW`** (`84×` faster: `+29.3 ms → +0.35 ms/step`), **Regional `.forward_clip` Compile**, **`subq_ops_auto` HyenaND FFT**, **OOM-Proof Streaming H-Flip TTA (`decode_hflip_tta_streaming`)**, **`_preserve_training_caches(model)`**, **DDP `static_graph=True` only when `grad_accum == 1`**, and **Strictly `/home`-Only Storage & Per-Rank Caches**.

---

## 5. Directory Map

- `src/models/` — All **25** ~128M video-native architectures (`distill_vos_models.py`, `video_backbones.py`, `st_blocks.py` incl. `CausalSTGatedDeltaNetBlock` & `CausalSTAsymKVAttentionBlock`, `temporal_mem_attn.py` incl. `AnchorCorrS16`, `IterCorr2PassMaskDecoder`, & `MFBankCorr16`, `components.py`, `base_vos.py`) + benchmarks (`bench_models*.json`).
- `src/optim/` — Hybrid GPU `Muon` (`muon.py` incl. `conv1x1`, `Spectral-μP`, `_foreach_` `Cautious-AdamW`, `freeze_backbone_frac`), `MultiEMA` + late-tail SWA (`ema.py`), GPU `F.conv2d` LPT evaluator + `HMM-Bayes` + `decode_hflip_tta_streaming` (`eval_utils.py`), stack/Wave-12/13/14 tests.
- `src/losses/` — Multi-scale `s8+s16` Feature KD + Temporal-Delta + Affinity + Empty-Frame Calibration + Hard GT VOS loss (`distill_loss.py`).
- `src/teacher/` — Online `SAM-2.1 Large` (`teacher_wrapper.py`) & `DINOv2-Large` (`dinov2_teacher.py`) wrappers.
- `src/data/` — Video clip dataset (`vos_dataset.py` incl. `temporal_stride_mix`, `tiny_zoom_prob`, `scale_jitter_prob`, `prompt_part_drop_prob`), tar reader (`tar_vos_reader.py`), AutoLabel pipelines.
- `src/train_distill.py` — Full wall-clock DDP distillation & Stage-2 warm-start polish trainer.
- `configs/` — `base_distill.yaml` + all **25** per-architecture configs.
- `orchestrator/` — 6-host/16-GPU slot launcher (`launch_distill.py`), env builder (`env_distill.py`), auto-reporter (`report_distill.py`), and all wave manifests (`wave_r1.yaml` – `wave_r14.yaml`).
- `tests/` — Full GPU architecture, `MFBankCorr16`, `SPRINT AsymKV`, `IterCorr2Pass`, and streaming parity suite (`test_models_128m.py`).
- `reports/` — Auto-generated **106-run** leaderboard (`DISTILL_REPORT.md`, 25/25 archs Sec-3) & cumulative R1–R14 research log (`RESEARCH_LOG.md`).
- Top-level technical reports: `ARCHITECTURE_MATRIX.md`, `OPTIMIZATION_REPORT.md`, `TEACHER_REPORT.md`, `AUTOLABEL_DATA.md`.
