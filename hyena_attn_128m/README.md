# ~128M Video-Native HyenaND + Full Attention VOS Distillation (`hyena_attn_128m`)

> **Campaign Status**: **124/124 clean from-scratch, Stage-2 (`448×768`), & Stage-3 (`512×896`) runs** across **17 completed rounds** (`620/620` 5-dataset evaluations, `32` tested ~128M video-native architectures, `0` NaNs, `0` steady-state & Stage-2/3 recompiles):
> - **All-Time #1 Overall RAW (`72.09%` 5-ds / `73.69%` DAVIS `80.9%`T / `57.73%` MOSE `73.7%`T / `79.27%` YTVOS `91.2%`T RAW)** on our fastest **`7.48 FPS / 4.69 GB` @ 1080p** `SPRINT+DiscMF` (`r16_stage2_448_mose_champ_sprint_4g`) — reaching **`72.94%` 5-ds / `71.06%` 3-std / `74.62%` DAVIS (`81.9%`T) / `58.14%` MOSE (`74.2%`T) / `80.42%` YTVOS (`92.5%`T!!)** with zero-train-cost streaming H-Flip TTA!
> - **NEW All-Time #1 From-Scratch (`71.13%` 5-ds / `72.83%` DAVIS `80.0%`T / `56.34%` MOSE `+1.96` / `75.17%` AL-v1)** in Round 17 (`r17_champ_sprint_memiou_4g`, `vid_vit5_s8_sprint_memiou_128m`, 90m 4G at `384×640`, `12.13 c/s`, `7.27 FPS / 4.81 GB` @ 1080p) — **FIRST from-scratch model `>71%` 5-ds & `80%` Teacher on DAVIS**, plus a **4/4 Part B Wave-17 sweep** (`68.61%` `#1` 2G, `67.08%`/`67.07%` first `>67%` 45m 2G from-scratch, `66.95%` `#1` 2G `H-G-H-A`)!
> **Hardware**: 6-host / 16× NVIDIA RTX PRO 6000 Blackwell (96 GB, `sm_120`) cluster.  
> **Teacher Ceiling (`facebook/sam2.1-hiera-large`, `1024×1024`)**: DAVIS-17 **91.06%** | MOSE-dev **78.38%** | YTVOS-19 **86.90%** | AutoLabel-v1 **87.52%**.

This subfolder shares our full audited **Wave-17 + Round-17 (`124`-Run Milestone)** codebase, configs, orchestrator, test suites, and verified experimental results (`reports/DISTILL_REPORT.md`, `reports/RESEARCH_LOG.md`) for teams scaling video-native HyenaND + Full Attention + Discriminative Correspondence architectures to **400M+ parameters**.

---

## 1. 60-Second Executive Takeaways (124 Verified Runs — `72.09%` RAW / `72.94%` H-Flip / `71.13%` From-Scratch!)

From **Round 1 (`37.49%` 5-ds / `35.65%` DAVIS)** → **Round 10 4G (`61.32%`)** → **Round 12 (`66.51%`, `AnchorCorrS16`)** → **Round 14 (`70.21%`, `MFBankCorr16` 90m 4G)** → **Round 16 (`72.09%` RAW / `72.94%` H-Flip)** → **Round 17 (`71.13%` 5-ds / `72.83%` D / `56.34%` M FROM SCRATCH + 4/4 Wave-17 Part B Sweep!)**:

**Key Verified Round 16–17 Breakthroughs (ZERO NaNs, ZERO Recompiles)**:
1. **New All-Time From-Scratch World Record (`r17_champ_sprint_memiou_4g`, `vid_vit5_s8_sprint_memiou_128m`, 90m 4G at `384×640`)**:
   - Combining SAM-2.1 **`MemQualityHead`** (`pred_iou` + `pred_occ`, `iou=0.50, occ=0.25`) + **Hard-Distractor Cosine Margin (`L_dist=0.20`)** + **`--source-weights "mose:2.5"`** from scratch delivered **`71.13%` 5-ds (`+1.05` vs R15 `SPRINT-DiscMF`, `+0.92` vs R14 `#1` `H-G-H-A`!) / `68.92%` 3-std (`+1.51` / `+1.43`, beating R15 Stage-2 `68.90%`!) / `72.83%` DAVIS (`80.0%`T, `+1.69`!) / `56.34%` MOSE (`71.9%`T, `+1.96` / `+2.46`!) / `77.61%` YTVOS / `75.17%` AL-v1 (`#1` FS) / `73.70%` AL-v2** at `12.13 c/s` (`+1.8%` faster than R15)!
2. **4/4 Wave-17 Part B Clean Sweep (Every Wave-17 Feature Proven Positive on Exact 1-Var Controls)**:
   - **`L_dist=0.20` 5/5 Sweep (`r17_stage2_448_refhw_mose_ldist_ws`, `68.61%` NEW `#1` ALL-TIME 2G)**: On exact matched steps (`1,528` vs `1,529`) vs R16 `#1` 2G (`68.44%`), pure 1-var `--distractor-margin-weight 0.20` (with `#480` post-drop `feat_16` survival fix!) lifted **ALL 5/5 datasets (`+0.16` 5-ds / `+0.31` D `70.66%` / `+0.01` M `52.56%` / `+0.03` Y `75.91%` / `+0.16` A1 `72.02%` / `+0.30` A2 `71.87%`)**!
   - **Cross-Family `MemQualityHead` 1-Var Wins (`iou=0.50, occ=0.25`)**: **`+0.19` 5-ds / `+0.42` 3-std (`+0.53` D, `+0.21` M, `+0.53` Y, `-0.0024` flk)** on `SPRINT` (`acorn_a` `67.07%`) AND **`+0.12` 5-ds / `+0.29` 3-std (`+0.29` D, `+0.23` M, `+0.37` Y, `-0.0023` flk)** on `H-G-H-A` (`cashew_a` **`66.95%` NEW `#1` 2G `H-G-H-A`, `0.0845` flk**)!
   - **First `>67%` 45m 2G From-Scratch (`loki_a` `r17_sprint_memiou_ldist_mose_maxq`, `67.08%` on slower `maxq_2g`!)**: Full Wave-17 stack gained **`+0.86` 5-ds / `+1.09` 3-std (`+1.55` D, `+1.20` M, `-0.0140` flk)** over R15 `loki_a` and beat R15 `#1` `server_2g` (`66.98%`) despite `-12.2%` fewer steps!
3. **All-Time Overall Champion + Zero-Cost Post-Processing (`72.09%` RAW → `72.94%` H-Flip; 3-Way Soup `69.24%`!)**:
   - **RAW `#1` (`r16_stage2_448_mose_champ_sprint_4g`)**: **`72.09%` 5-ds / `70.23%` 3-std / `73.69%` D (`80.9%`T) / `57.73%` M (`73.7%`T) / `79.27%` Y (`91.2%`T RAW) / `75.36%` A1 / `74.39%` A2 / `0.0855` flk** (`+2.01` 5-ds / `+3.35` M over its Stage-1 parent!).
   - **Zero-Train-Cost Streaming H-Flip TTA (`--eval-tta-hflip`) on R16 `#1`**: **`72.94%` 5-ds (`+0.85`) / `71.06%` 3-std (`+0.83`) / `74.62%` D (`81.9%`T) / `58.14%` M (`74.2%`T) / `80.42%` Y (`92.5%`T!!) / `76.36%` A1 / `75.14%` A2**!
   - **Zero-Infer-Cost 3-Way Uniform Model Soup (`r14+r15+r16`, `src/optim/model_soup.py`)**: **`69.24%` 5-ds (`+0.80` vs R16 `#1` 2G, `0%` extra infer cost!)** (`71.07%` D / `53.12%` M / `76.64%` Y / `72.98%` A1 / `72.41%` A2); stacking H-Flip TTA added another `+0.27` D (`71.34%`, `flk=0.0835`), whereas multi-scale TTA (`"1.0,1.15"` / `"0.85,1.0"`) hurt (`-0.42`/`-0.51` D) → keep `"1.0"` + Model Soup + H-Flip TTA!
4. **Resolution Sweet-Spot Finding (`448×768` vs `512×896` on `SPRINT`)**:
   - `r17_stage3_512_mose_champ_sprint_4g` (`71.09%`, `-0.99` vs R16 `448×768` `72.09%`) confirmed that `448×768` `bs=2×2` is the sweet spot for isotropic `SPRINT` (`ref_hw=[384,640]`), whereas `512×896` `bs=1×4` pushes `1.33×` past `480×854` eval resolution (unlike multi-width pyramid `H-G-H-A`, which gained `+0.35` at `512×896` to `71.55%` / `75.61%` AL-v1 `#1`!).

| Rank / Category | Run ID | Arch | Budget / Tier | **5-ds Mean** | DAVIS-17 | MOSE-dev | YTVOS-19 | AL-v1 | AL-v2 | Flicker | Peak VRAM | Throughput |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **ALL-TIME #1 OVERALL RAW (`72.94%` H-Flip!)** | **`r16_stage2_448_mose_champ_sprint_4g`** | `vid_vit5_s8_sprint_discmf_128m` (`Stage-2 448×768`) | 75m `4G` (`maxq_4g`) | **72.09%** | **73.69%** | **57.73%** | **79.27%** | 75.36% | **74.39%** | 0.0855 | 52.6G | `7.62 c/s` |
| **ALL-TIME #2 & #1 AL-v1 (`Stage-3 512×896`)** | **`r16_stage3_512_mose_champ_hgha_4g`** | `vid_hgha_discmf_128m` (`Stage-3 512×896`) | 75m `4G` (`maxq_4g`) | **71.55%** | 71.66% | 57.00% | 79.21% | **75.61%** | 74.30% | 0.0985 | 42.4G | `4.55 c/s` |
| **#3 Overall (`Stage-2 448×768 TA`)** | `r15_stage2_448_champ_hgha_4g` | `vid_hgha_discmf_128m` (`Stage-2 448×768`) | 75m `4G` (`maxq_4g`) | **71.21%** | 71.70% | 56.19% | 78.82% | 75.20% | 74.13% | 0.0883 | 55.4G | `7.18 c/s` |
| **ALL-TIME #1 FROM-SCRATCH (FIRST `>71%`!)** | **`r17_champ_sprint_memiou_4g`** | `vid_vit5_s8_sprint_memiou_128m` (`W17 Full`) | 90m `4G` (`maxq_4g`) | **71.13%** | **72.83%** | **56.34%** | 77.61% | **75.17%** | 73.70% | 0.0917 | 70.9G | **`12.13 c/s`** |
| **#1 2G Overall (`Stage-2 + L_dist`, 5/5 UP)** | **`r17_stage2_448_refhw_mose_ldist_ws`** | `vid_vit5_s8_mfcorr16_128m` (`448×768 + L_dist`) | 45m `2G` (`ws_2g`) | **68.61%** | **70.66%** | **52.56%** | **75.91%** | 72.02% | **71.87%** | 0.0904 | 54.9G | `4.52 c/s` |
| **#1 45m 2G From-Scratch (FIRST `>67%`!)** | **`r17_sprint_memiou_ldist_mose_maxq`** | `vid_vit5_s8_sprint_memiou_128m` (`W17 Full`) | 45m `2G` (`maxq_2g`) | **67.08%** | 68.07% | 50.67% | **74.67%** | 71.34% | 70.67% | 0.0910 | 70.9G | `6.57 c/s` |
| **#2 45m 2G From-Scratch (`1-var MemIoU`)** | **`r17_vit5_s8_sprint_memiou_srv`** | `vid_vit5_s8_sprint_memiou_128m` (`iou+occ`) | 45m `2G` (`server_2g`) | **67.07%** | 67.76% | 50.86% | 74.43% | 71.65% | 70.67% | 0.0872 | 70.9G | `7.15 c/s` |
| **#1 45m 2G From-Scratch `H-G-H-A`** | **`r17_hgha_memiou_srv`** | `vid_hgha_memiou_128m` (`iou+occ, μP`) | 45m `2G` (`server_2g`) | **66.95%** | 68.02% | 50.72% | 74.36% | 71.15% | 70.50% | 0.0845 | 73.6G | `6.69 c/s` |
| **ALL-TIME #1 FLICKER (`<0.079`!)** | `r14_vit5_s8_sprint_mfcorr16_srv` | `vid_vit5_s8_sprint_mfcorr16_128m` | 45m `2G` (`server_2g`) | 66.81% | 67.73% | 50.72% | 73.93% | 71.71% | 69.97% | **0.0785** | 69.5G | `7.66 c/s` |
| **Fastest/Leanest (`9.37 FPS` 1080p)** | `r11_vit5_wide_iso_ws` | `vid_vit5_hhha_wide_iso_128m` (`D=896 L=12`) | 45m `2G` (`ws_2g`) | 58.84% | 57.73% | 44.81% | 65.88% | 62.01% | 63.75% | 0.1115 | **49.9G** | **`9.49 c/s`** |

---

## 2. Verified Winning Recipe (Ready to Port Directly to 400M+)

### A. Architecture Stack (32 ~128M Architectures Tested — `src/models/` & `ARCHITECTURE_MATRIX.md`)
1. **`DiscMFBankCorr16` + `ObjPtrBank/ObjCrossAttn` + `MemQualityHead` + `UncIterCorr2Pass` (`src/models/temporal_mem_attn.py`)**:
   - **`AnchorCorrS16` + `MFBankCorr16`** (`t_anchor + t_prev + occlusion-frozen t_prev_vis + 7×7 Local4DCorr`) + **`OnlineDiscriminativeMatcher`** (closed-form Diagonal Ridge-LDA + 3-step Hard-Negative MIRAS-Yaad Huber fast weights at `s16`, `388 B/obj`) + `s16→s8` flow-warped `prev_mask` prior + **`ObjPtrBank (M=16) + ObjCrossAttn`** + SAM-2.1 **`MemQualityHead`** (`pred_iou`, `pred_occ`, unit-L2 `disc_s16_feats`, `+43.6K` params, `0B` extra state!) + **`UncIterCorr2Pass`**. Zero-init residual gates give **exact `0.00e+00` Step-0 warm-start** from prior checkpoints at `<0.5%` DDP overhead!
2. **`vid_vit5_s8_sprint_memiou_128m` (`128.90M`) — NEW #1 From-Scratch (`71.13%` 5-ds, `72.83%` D, `56.34%` M, `75.17%` A1, `7.27 FPS / 4.81 GB` @ 1080p)** & **`vid_vit5_s8_sprint_discmf_128m` (`128.09M`) — #1 Overall RAW (`72.09%`, `7.48 FPS / 4.69 GB` @ 1080p)**:
   - Native `s4+s8` HyenaND skips + **`SPRINT 2H:2G:4A`** (`H_st - G_st - A_asym - A_asym × 4`) with Prompt-Pinned Asymmetric-KV (`-95 MB` bb state).
3. **`vid_hgha_memiou_128m` (`129.85M`, `#1` 2G `H-G-H-A` `66.95%` / `0.0845` flk) & `vid_hgha_discmf_128m` (`129.04M`, `#2` Overall `71.55%` / `#1` AL-v1 `75.61%`)** + `Spectral-μP`.

### B. Optimizer, Losses & Progressive Resolution Ladder (`src/optim/muon.py`, `src/losses/distill_loss.py`, `src/train_distill.py`)
1. **Standard Hybrid GPU Muon + Vectorized `_foreach_` `Cautious-AdamW`** (`muon_include_conv1x1: true`, `muon_precond: none`, `muon_nesterov_alpha: 1.0`); `muon_scale_mode: mup` (`d_ref=768`) on multi-width pyramids, `spectral` on uniform-width `ViT-5`.
2. **Wave-17 Multi-Task VOS Supervision (`<0.5%` DDP overhead, ALL proven positive in Round 17)**:
   - `--iou-head-weight 0.50 --occ-head-weight 0.25` (SmoothL1 `pred_iou` + Focal BCE `pred_occ` on non-prompt slots) + **`--distractor-margin-weight 0.20`** (Hard-Distractor Cosine Margin Loss on `disc_s16_feats` / `feat_16` fallback — decoupled `run_projectors` keeps `loss_dist > 0` post-teacher-drop!).
3. **Progressive Resolution Polish (`384×640 → 448×768`) with Exact `0.00e+00` `ref_hw` Auto-Preservation & `--source-weights "mose:2.5"`**:
   - **Stage-1 `384×640` `4G`** (`eff_bs=16`, `clip_len=8`): `mlr=2.2e-3, alr=6.0e-4, wd=0.01`, `stop=0.65`, `wsd_decay_frac=0.35`.
   - **Stage-2 `448×768` Teacher-Anchored Polish** (`bs=2×2`, `static_graph=False`, `SAM-2.1 448×768`, `stop=0.50`, `mose:2.5`, `L_dist=0.20`, `ref_hw=(384,640)` auto-preserved, `wsd_decay_frac=0.40`): **`mlr=4.5e-4, alr=2.5e-4, wd=0.01`** (`+2.01` 5-ds / `+3.35` MOSE!).
4. **Zero-Cost Post-Training Stacking**: **Model Soup** (`src/optim/model_soup.py`, 3-way `+0.80` 5-ds FREE at `0%` infer cost!) + **Streaming H-Flip TTA** (`--eval-tta-hflip`, `+0.85` 5-ds on R16 `#1` → `72.94%`, stacks on top of Model Soup!).

### C. Proven Augmentations & Distillation
- **`SAM-2.1 Large` `features_only=true` aspect-matched (`384×640` S1, `448×768` S2)** + **`--source-weights "mose:2.5"`** (`mose=29.2%`) + `temporal_stride_mix: true` (`{1..4}`) + `tiny_zoom_prob: 0.20` + `empty_max_logit_weight: 0.30` + `scale_jitter_prob: 0.25` + `prompt_part_drop_prob: 0.10`.

---

## 3. Dead-Ends & Trade-Offs to Skip at 400M+

1. **Stage-3 `512×896` `bs=1×4` on Isotropic `SPRINT`** (`-0.99` vs `448×768` `72.09%`; keep `448×768` `bs=2×2` for `SPRINT`), **Multi-Scale Eval TTA (`"1.0,1.15"` / `"0.85,1.0"`)** (`-0.42`/`-0.51` D; keep `"1.0"` + H-Flip TTA + Model Soup), **`clip_len=12` From-Scratch Stage-1** (`-40%` steps, `-2.35` 5-ds), **Native 3D FFT Hyena**, **ConvStem / ResFormer / Multi-Tap FPN**, **Isotropic `s16` `H-G-H-A` without `2×` Attention**, **Heavy `bnd=0.30 + tiny_boost=2.0`** (`-2.48` MOSE), **Heavy `synth_occ=0.25`** (clipped DAVIS `-1.97`; use `--source-weights "mose:2.5"` instead!), **Dual-Teacher DINOv2-L**, **Full-Video Logit KD**, **Early SWA (`0.65`)**, **Decoupled `mwd=0.005/awd=0.05`**, **`Turbo-AOL + MARS-α=0.50`**, **`RMSNorm2D` (keep `GroupNorm`!)**.

---

## 4. Essential Blackwell `sm_120` Systems Fixes

See `OPTIMIZATION_REPORT.md`, `src/train_distill.py`, `src/models/{st_blocks,temporal_mem_attn}.py`, and `src/optim/{ema,muon,eval_utils,model_soup}.py`:
1. **CUDA `13.2` / `13.4` ONLY (NEVER `13.5`)**; **Strictly `RMSNorm(..., use_quack=False)` everywhere**.
2. **Exact `0.00e+00` `ref_hw`/`window_t` Auto-Preservation & Persistence (in BOTH `best.ckpt` AND `last.ckpt`)**: Warm-starting & resuming across resolution stages preserves HyenaND SIREN `ref_hw` with `0.00e+00` logit drift.
3. **Decoupled `run_projectors` vs `return_features` (`DistillTrainWrapper.forward`)**: Keeps `feat_16` available for `loss_dist` post-`teacher_stop_frac` and under `--teacher none` while zero-touching teacher projectors cleanly for `DDP(static_graph=True)`.
4. **Blackwell `sm_120` Non-Contiguous `bf16` Strided `aten.bmm` cuBLAS Fix**: `.contiguous()` on operands before `bmm`/SDPA/GEMMs — verified `0` cuBLAS faults across all `36/36` compiled `corr16`–`memiou` runs!
5. **Aliased Submodule EMA Reload & Warm-Start Reconcile**: verified exact `0.00e+00` diff across `570–919` pairs on all `80/80` live R12–R17 checkpoints!
6. **Vectorized `_foreach_` `Cautious-AdamW`**, **Regional `.forward_clip` Compile**, **`subq_ops_auto` HyenaND FFT**, **OOM-Proof Streaming H-Flip/Multi-Scale TTA (`eval_utils.py`)**, **`_preserve_training_caches(model)`**, **DDP `static_graph=True` ONLY when `grad_accum == 1`**, and **Strictly `/home`-Only Storage & Per-Rank Caches**.

---

## 5. Directory Map

- `src/models/` — All **32** ~128M video-native architectures (`distill_vos_models.py`, `video_backbones.py`, `st_blocks.py`, `temporal_mem_attn.py` incl. `AnchorCorrS16`, `IterCorr2Pass`, `MFBankCorr16`, `DiscMFBankCorr16`, `UncIterCorr2Pass`, `ObjPtrBank`, `ObjCrossAttn`, & `MemQualityHead`, `components.py`, `base_vos.py`) + benchmarks (`bench_models*.json`).
- `src/optim/` — Hybrid GPU `Muon` (`muon.py`), `MultiEMA` + late-tail SWA (`ema.py`), GPU `F.conv2d` evaluator + learned-occ `HMM-Bayes` + `decode_hflip_tta_streaming` / `decode_multiscale_tta_streaming` (`eval_utils.py`), Weight-Space `Model Soup` (`model_soup.py`), stack/Wave-12–17 tests.
- `src/losses/` — Multi-scale `s8+s16` Feature KD + Temporal-Delta + Affinity + Empty-Frame Calibration + Pass-1 Uncertainty Aux Loss + Wave-17 `pred_iou`/`pred_occ`/`L_dist` Supervision + Hard GT VOS loss (`distill_loss.py`).
- `src/teacher/` — Online `SAM-2.1 Large` (`384×640`, `448×768`, `512×896`) & `DINOv2-Large` wrappers.
- `src/data/` — Video clip dataset (`vos_dataset.py` incl. `--source-weights`, `temporal_stride_mix`, `tiny_zoom_prob`, `scale_jitter_prob`, `prompt_part_drop_prob`, `synth_occlusion_prob`), tar reader, AutoLabel pipelines.
- `src/train_distill.py` — Full wall-clock DDP distillation & Stage-2/Stage-3 progressive high-res Teacher-Anchored warm-start trainer with exact `ref_hw` auto-preservation.
- `configs/` — `base_distill.yaml` + all **32** per-architecture configs.
- `orchestrator/` — 6-host/16-GPU slot launcher (`launch_distill.py`), env builder (`env_distill.py`), auto-reporter (`report_distill.py`), and all wave manifests (`wave_r1.yaml` – `wave_r17.yaml`).
- `tests/` — Full GPU architecture & streaming parity suite (`test_models_128m.py`).
- `reports/` — Auto-generated **124-run** leaderboard (`DISTILL_REPORT.md`, 32/32 archs Sec-3) & cumulative R1–R17 research log (`RESEARCH_LOG.md`).
- Top-level technical reports: `ARCHITECTURE_MATRIX.md`, `OPTIMIZATION_REPORT.md`, `TEACHER_REPORT.md`, `AUTOLABEL_DATA.md`.
