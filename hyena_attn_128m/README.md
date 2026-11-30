# ~128M Video-Native HyenaND + Full Attention VOS Distillation (`hyena_attn_128m`)

> **Campaign Status**: **130/130 clean from-scratch, Stage-2 (`448×768`), & Stage-3 (`512×896`) runs** across **18 completed rounds** (`650/650` 5-dataset evaluations, `34` tested ~128M video-native architectures, `0` NaNs, `0` steady-state & Stage-2/3 recompiles):
> - **NEW All-Time #1 Overall RAW (SINGLE-MODEL 5/5 BENCHMARK SWEEP!!)**: **`72.55%` 5-ds RAW / `70.69%` 3-std RAW / `74.04%` DAVIS (`81.3%`T, FIRST RAW `>74%`!) / `58.31%` MOSE (`74.4%`T, FIRST RAW `>58%`!) / `79.72%` YTVOS (`91.7%`T RAW!!) / `76.02%` AL-v1 (`86.9%`T, FIRST RAW `>76%`!) / `74.68%` AL-v2 / `0.0837` flicker** (`r18_stage2_448_mose_ldist_sprint_memiou_4g`, `vid_vit5_s8_sprint_memiou_128m`, **`7.27 FPS / 4.81 GB` @ 1080p**, `swa_75` from `hexa_swa` `+0.37` over `raw`!)
> - **All-Time #1 From-Scratch**: **`71.13%` 5-ds / `72.83%` DAVIS (`80.0%`T) / `56.34%` MOSE / `75.17%` AL-v1** (`r17_champ_sprint_memiou_4g`, 90m 4G at `384×640`, `12.13 c/s`).
> - **All-Time #1 Lowest Flicker (`<0.078`!)**: **`0.0774`** (`r18_champ_sprint_multimask_selfkd_4g`).
> - **Zero-Cost Post-Processing**: Streaming H-Flip TTA pushed R16 `72.09%` → **`72.94%` 5-ds (`80.42%` YTVOS `92.5%`T!)**; 4-Way Uniform Model Soup (`r14+r15+r16+r17`, `0%` infer cost) hit **`69.35%` 5-ds / `67.09%` 3-std (`+0.74` vs `#1` 2G!)**.
> **Hardware**: 6-host / 16× NVIDIA RTX PRO 6000 Blackwell (96 GB, `sm_120`) cluster.  
> **Teacher Ceiling (`facebook/sam2.1-hiera-large`, `1024×1024`)**: DAVIS-17 **91.06%** | MOSE-dev **78.38%** | YTVOS-19 **86.90%** | AutoLabel-v1 **87.52%**.

This subfolder shares our full audited **Wave-18 + Round-18 (`130`-Run `72.55%` 5/5-Sweep Milestone)** codebase, configs, orchestrator, test suites, and verified experimental results (`reports/DISTILL_REPORT.md`, `reports/RESEARCH_LOG.md`) for teams scaling video-native HyenaND + Full Attention + Discriminative Correspondence architectures to **400M+ parameters**.

---

## 1. 60-Second Executive Takeaways (130 Verified Runs — `72.55%` Single-Model 5/5 Sweep!)

From **Round 1 (`37.49%` 5-ds / `35.65%` DAVIS)** → **Round 10 4G (`61.32%`)** → **Round 12 (`66.51%`, `AnchorCorrS16`)** → **Round 14 (`70.21%`)** → **Round 16 (`72.09%`)** → **Round 17 (`71.13%` From-Scratch)** → **Round 18 (`72.55%` 5-ds / `70.69%` 3-std / `74.04%` D / `58.31%` M / `79.72%` Y / `76.02%` A1 / `74.68%` A2 — `+35.06` pts 5-ds & `+38.39` pts DAVIS from Round 1!!)**:

**Key Verified Round 17–18 Breakthroughs (ZERO NaNs, ZERO Recompiles)**:
1. **Single-Model 5/5 World-Record Sweep (`r18_stage2_448_mose_ldist_sprint_memiou_4g`, `vid_vit5_s8_sprint_memiou_128m` `7.27 FPS / 4.81 GB @ 1080p`, 75m 4G Stage-2 `448×768`)**:
   - Warm-starting `strict=True` (`ref_hw=[384,640]` auto-preserved!) from R17's `71.13%` `#1` from-scratch `SPRINT-MemIoU` with `SAM-2.1 448×768` (`stop=0.50`) + `mose:2.5` + `iou=0.50, occ=0.25, dist=0.20` + **`--ema-mode hexa_swa` (`swa_75` won `+0.37` D over `raw`!)** swept **ALL 5/5 benchmarks** over R16 `#1` (`72.09%`): **`+0.47` 5-ds / `+0.46` 3-std (`+0.35` D `74.04%`, `+0.58` M `58.31%`, `+0.45` Y `79.72%`, `+0.66` A1 `76.02%`, `+0.29` A2 `74.68%`, `-0.0018` flk `0.0837`)** — and `+1.42` 5-ds / `+1.97` M / `+2.11` Y over its R17 Stage-1 parent!
2. **All-Time #1 From-Scratch (`r17_champ_sprint_memiou_4g`, 90m 4G at `384×640`, `12.13 c/s`)**:
   - **`71.13%` 5-ds (`+1.05` vs R15 `SPRINT`, `+0.92` vs R14 `#1`) / `72.83%` D (`80.0%`T!) / `56.34%` M (`+1.96`) / `77.61%` Y / `75.17%` A1**; proven across 4/4 controlled Part B controls (`L_dist` 5/5 UP on `work_a` `68.61%`; `MemQualityHead` `+0.19`/`+0.12` on `SPRINT`/`H-G-H-A`; first `>67%` 45m 2G FS `67.08%`).
3. **Zero-Infer-Cost 4-Way Model Soup (`69.35%`) & Streaming H-Flip TTA (`72.94%`)**:
   - **4-Way Uniform Model Soup** (`r14+r15+r16+r17`, `src/optim/model_soup.py`, `0%` extra train/infer cost): **`69.35%` 5-ds (`+0.74` vs `#1` 2G `r17`, `+0.11` vs 3-way) / `67.09%` 3-std (FIRST raw 2G `>67%` 3-std!)** — `71.04%` D / `53.40%` M / `76.84%` Y / `73.05%` A1 / `72.42%` A2.
   - **Streaming H-Flip TTA (`--eval-tta-hflip`)** on R16 `72.09%`: **`72.94%` 5-ds / `74.62%` D (`81.9%`T) / `58.14%` M (`74.2%`T) / `80.42%` Y (`92.5%`T!!)**!
4. **Sharp Round 18 Scientific Filtering & Wave-19 Empirical Mandate**:
   - **Born-Again Self-KD (`work_a` `68.16%`, `swa_75`)** set **NEW `#1` 2G MOSE (`52.78%`) & YTVOS (`76.07%`, FIRST 2G `>76%`!)** despite `-12.6%` steps, and on `foureyes_4g` set **ALL-TIME #1 LOWEST FLICKER (`0.0774`)**!
   - **Cleanly Pruned (3/3 decisive 1-var negatives)**: `train_fifo_size=2` (`-0.94`), SAM-2.1 3-Mask WTA from scratch (`-0.70`), and 20-block `D=640` `SPRINT-Deep` (`-0.50`) → **16-block `D=768` `SPRINT` + full 5-slot FIFO stays undisputed king!**
   - **9/9 Negative `mem_qual_gate` Empirical Mandate**: Across ALL 9/9 Wave-17/18 `MemQualityHead` runs (`R17` 4/4 + `R18` 5/5), unconstrained `mem_qual_gate` drifted slightly negative (`-0.0016` to `-0.0714`), keeping hard admission threshold at `0.0` while multi-task `pred_iou`/`pred_occ` drove `+0.29–+0.42` 3-std — directly motivating Wave-19's non-negative `MemQualityHeadV2` + `QualityRankedFIFO` + `PS4x-GN`!

| Rank / Category | Run ID | Arch | Budget / Tier | **5-ds Mean** | DAVIS-17 | MOSE-dev | YTVOS-19 | AL-v1 | AL-v2 | Flicker | Peak VRAM | Throughput |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **ALL-TIME #1 OVERALL RAW (5/5 SWEEP!!)** | **`r18_stage2_448_mose_ldist_sprint_memiou_4g`** | `vid_vit5_s8_sprint_memiou_128m` (`S2 448×768 + swa_75`) | 75m `4G` (`maxq_4g`) | **72.55%** | **74.04%** | **58.31%** | **79.72%** | **76.02%** | **74.68%** | 0.0837 | 54.0G | `7.63 c/s` |
| **ALL-TIME #2 OVERALL (`72.94%` H-Flip)** | `r16_stage2_448_mose_champ_sprint_4g` | `vid_vit5_s8_sprint_discmf_128m` (`Stage-2 448×768`) | 75m `4G` (`maxq_4g`) | **72.09%** | 73.69% | 57.73% | 79.27% | 75.36% | 74.39% | 0.0855 | 52.6G | `7.62 c/s` |
| **#3 Overall (`Stage-3 512×896 H-G-H-A`)** | `r16_stage3_512_mose_champ_hgha_4g` | `vid_hgha_discmf_128m` (`Stage-3 512×896`) | 75m `4G` (`maxq_4g`) | **71.55%** | 71.66% | 57.00% | 79.21% | 75.61% | 74.30% | 0.0985 | 42.4G | `4.55 c/s` |
| **ALL-TIME #1 FROM-SCRATCH (FIRST `>71%`!)** | `r17_champ_sprint_memiou_4g` | `vid_vit5_s8_sprint_memiou_128m` (`W17 Full`) | 90m `4G` (`maxq_4g`) | **71.13%** | **72.83%** | **56.34%** | 77.61% | **75.17%** | 73.70% | 0.0917 | 70.9G | **`12.13 c/s`** |
| **ALL-TIME #1 FLICKER (`<0.078`!)** | **`r18_champ_sprint_multimask_selfkd_4g`** | `vid_vit5_s8_sprint_multimask_128m` (`Self-KD+MM`) | 90m `4G` (`maxq_4g`) | 69.87% | 71.71% | 54.65% | 76.84% | 73.46% | 72.71% | **0.0774** | 74.8G | `9.50 c/s` |
| **#1 2G Overall (`Stage-2 + L_dist`)** | `r17_stage2_448_refhw_mose_ldist_ws` | `vid_vit5_s8_mfcorr16_128m` (`448×768 + L_dist`) | 45m `2G` (`ws_2g`) | **68.61%** | **70.66%** | 52.56% | 75.91% | 72.02% | **71.87%** | 0.0904 | 54.9G | `4.52 c/s` |
| **#1 2G MOSE & YTVOS (`Stage-2 Self-KD`)** | **`r18_stage2_448_selfkd_ws`** | `vid_vit5_s8_mfcorr16_128m` (`Self-KD + swa_75`) | 45m `2G` (`ws_2g`) | 68.16% | 69.35% | **52.78%** | **76.07%** | 71.52% | 71.10% | 0.0963 | 57.2G | `3.95 c/s` |
| **#1 45m 2G From-Scratch (FIRST `>67%`!)** | `r17_sprint_memiou_ldist_mose_maxq` | `vid_vit5_s8_sprint_memiou_128m` (`W17 Full`) | 45m `2G` (`maxq_2g`) | **67.08%** | 68.07% | 50.67% | **74.67%** | 71.34% | 70.67% | 0.0910 | 70.9G | `6.57 c/s` |
| **#1 45m 2G From-Scratch `H-G-H-A`** | `r17_hgha_memiou_srv` | `vid_hgha_memiou_128m` (`iou+occ, μP`) | 45m `2G` (`server_2g`) | **66.95%** | 68.02% | 50.72% | 74.36% | 71.15% | 70.50% | 0.0845 | 73.6G | `6.69 c/s` |
| **Fastest/Leanest (`9.37 FPS` 1080p)** | `r11_vit5_wide_iso_ws` | `vid_vit5_hhha_wide_iso_128m` (`D=896 L=12`) | 45m `2G` (`ws_2g`) | 58.84% | 57.73% | 44.81% | 65.88% | 62.01% | 63.75% | 0.1115 | **49.9G** | **`9.49 c/s`** |

---

## 2. Verified Winning Recipe (Ready to Port Directly to 400M+)

### A. Architecture Stack (34 ~128M Architectures Tested — `src/models/` & `ARCHITECTURE_MATRIX.md`)
1. **`DiscMFBankCorr16` + `ObjPtrBank/ObjCrossAttn` + `MemQualityHead` + `UncIterCorr2Pass` (`src/models/temporal_mem_attn.py`)**:
   - **`AnchorCorrS16` + `MFBankCorr16`** (`t_anchor + t_prev + occlusion-frozen t_prev_vis + 7×7 Local4DCorr`) + **`OnlineDiscriminativeMatcher`** (closed-form Diagonal Ridge-LDA + 3-step Hard-Negative MIRAS-Yaad Huber fast weights at `s16`, `388 B/obj`) + `s16→s8` flow-warped `prev_mask` prior + **`ObjPtrBank (M=16) + ObjCrossAttn`** + SAM-2.1 **`MemQualityHead`** (`pred_iou`, `pred_occ`, unit-L2 `disc_s16_feats`, `+43.6K` params, `0B` extra state!) + **`UncIterCorr2Pass`**.
2. **`vid_vit5_s8_sprint_memiou_128m` (`128.90M`) — ALL-TIME #1 OVERALL RAW (`72.55%` 5-ds, `74.04%` D, `58.31%` M, `79.72%` Y, `76.02%` A1, `74.68%` A2, `0.0837` flk) & #1 FROM-SCRATCH (`71.13%`) at `7.27 FPS / 4.81 GB` @ 1080p**:
   - Native `s4+s8` HyenaND skips + 16-block `D=768` **`SPRINT 2H:2G:4A`** (`H_st - G_st - A_asym - A_asym × 4`) with Prompt-Pinned Asymmetric-KV (`-95 MB` bb state) + full 5-slot spatial FIFO.
3. **`vid_hgha_memiou_128m` (`129.85M`, `#1` 2G `H-G-H-A` `66.95%` / `0.0845` flk) & `vid_hgha_discmf_128m` (`129.04M`, `#3` Overall `71.55%`)** + `Spectral-μP`.

### B. Optimizer, Losses, `hexa_swa` & Progressive Resolution Ladder (`src/optim/{muon,ema}.py`, `src/losses/distill_loss.py`, `src/train_distill.py`)
1. **Standard Hybrid GPU Muon + Vectorized `_foreach_` `Cautious-AdamW`** (`muon_include_conv1x1: true`, `muon_precond: none`, `muon_nesterov_alpha: 1.0`); `muon_scale_mode: mup` (`d_ref=768`) on multi-width pyramids, `spectral` on uniform-width `ViT-5`.
2. **Wave-17 Multi-Task VOS Supervision (`<0.5%` DDP overhead, ALL proven positive)**:
   - `--iou-head-weight 0.50 --occ-head-weight 0.25` + **`--distractor-margin-weight 0.20`** (decoupled `run_projectors` keeps `loss_dist > 0` post-teacher-drop!).
3. **2-Stage Progressive Resolution Ladder (`384×640 → 448×768`) with `0.00e+00` `ref_hw` Auto-Preservation, `--source-weights "mose:2.5"`, & `--ema-mode hexa_swa` (`swa_75`!)**:
   - **Stage-1 `384×640` `4G`** (`eff_bs=16`, `clip_len=8`): `mlr=2.2e-3, alr=6.0e-4, wd=0.01`, `stop=0.65`, `wsd_decay_frac=0.35`.
   - **Stage-2 `448×768` Teacher-Anchored Polish** (`bs=2×2`, `static_graph=False`, `SAM-2.1 448×768`, `stop=0.50`, `mose:2.5`, `iou=0.50, occ=0.25, L_dist=0.20`, `ref_hw=(384,640)` auto-preserved, `wsd_decay_frac=0.40`, **`--ema-mode hexa_swa`**): **`mlr=4.5e-4, alr=2.5e-4, wd=0.01`** (**`71.13% → 72.55%` 5/5 Sweep; `swa_75` `+0.37` over `raw`!**).
4. **Zero-Cost Post-Training Stacking**: **4-Way Model Soup** (`src/optim/model_soup.py`, `69.35%` `+0.74` 5-ds FREE at `0%` infer cost!) + **Streaming H-Flip TTA** (`--eval-tta-hflip`, `+0.81–0.85` 5-ds FREE!).

### C. Proven Augmentations & Distillation
- **`SAM-2.1 Large` `features_only=true` aspect-matched (`384×640` S1, `448×768` S2)** + **`--source-weights "mose:2.5"`** (`mose=29.2%`) + `temporal_stride_mix: true` (`{1..4}`) + `tiny_zoom_prob: 0.20` + `empty_max_logit_weight: 0.30` + `scale_jitter_prob: 0.25` + `prompt_part_drop_prob: 0.10`.

---

## 3. Dead-Ends & Trade-Offs to Skip at 400M+

1. **`train_fifo_size=2` Spatial FIFO Truncation** (`-0.94` 5-ds, `+0.0162` flk at identical step count; keep full 5-slot FIFO!), **SAM-2.1 3-Mask WTA From Scratch** (`-0.70` 5-ds), **20-Block `D=640` `SPRINT-Deep`** (`-0.50` vs 16-block `D=768`), **Learned `pred_occ` `HMM-Bayes` Eval** (`-0.22`; keep `eval.hmm_bayes=false`), **Stage-3 `512×896` `bs=1×4` on Isotropic `SPRINT`** (`-0.99` vs `448×768`), **Multi-Scale Eval TTA (`"1.0,1.15"` / `"0.85,1.0"`)** (`-0.42`/`-0.51` D), **`clip_len=12` From-Scratch Stage-1** (`-2.35`), **Native 3D FFT Hyena**, **ConvStem / ResFormer / Multi-Tap FPN**, **Heavy `bnd=0.30 + tiny_boost=2.0`**, **Heavy `synth_occ=0.25`**, **Dual-Teacher DINOv2-L**, **Full-Video Logit KD**, **Early SWA (`0.65`)**, **Decoupled `mwd=0.005/awd=0.05`**, **`Turbo-AOL + MARS-α=0.50`**, **`RMSNorm2D` (keep `GroupNorm`!)**.

---

## 4. Essential Blackwell `sm_120` Systems Fixes

See `OPTIMIZATION_REPORT.md`, `src/train_distill.py`, `src/models/{st_blocks,temporal_mem_attn}.py`, and `src/optim/{ema,muon,eval_utils,model_soup}.py`:
1. **CUDA `13.2` / `13.4` ONLY (NEVER `13.5`)**; **Strictly `RMSNorm(..., use_quack=False)` everywhere**.
2. **Exact `0.00e+00` `ref_hw`/`window_t` Auto-Preservation & Persistence (in BOTH `best.ckpt` AND `last.ckpt`)** across resolution stages & frozen Self-KD champions.
3. **Decoupled `run_projectors` vs `return_features` (`DistillTrainWrapper.forward`)**: Keeps `feat_16` available for `loss_dist` post-`teacher_stop_frac` and under `--teacher none` while zero-touching projectors cleanly for `DDP(static_graph=True)`.
4. **Blackwell `sm_120` Non-Contiguous `bf16` Strided `aten.bmm` cuBLAS Fix**: `.contiguous()` on operands before `bmm`/SDPA/GEMMs — verified `0` cuBLAS faults across all `42/42` compiled `corr16`–`multimask` runs!
5. **Aliased Submodule EMA Reload & Warm-Start Reconcile**: verified exact `0.00e+00` diff across `570–919` pairs on all `92/92` live R12–R18 checkpoints!
6. **Vectorized `_foreach_` `Cautious-AdamW`**, **Regional `.forward_clip` Compile**, **`subq_ops_auto` HyenaND FFT**, **`hexa_swa` (`swa_75` + `power_s010`)**, **OOM-Proof Streaming H-Flip/Multi-Scale TTA (`eval_utils.py`)**, **`_preserve_training_caches(model)`**, **DDP `static_graph=True` ONLY when `grad_accum == 1`**, and **Strictly `/home`-Only Storage & Per-Rank Caches**.

---

## 5. Directory Map

- `src/models/` — All **34** ~128M video-native architectures (`distill_vos_models.py`, `video_backbones.py`, `st_blocks.py`, `temporal_mem_attn.py` incl. `AnchorCorrS16`, `IterCorr2Pass`, `MFBankCorr16`, `DiscMFBankCorr16`, `UncIterCorr2Pass`, `ObjPtrBank`, `ObjCrossAttn`, `MemQualityHead`, & `MultiMask`, `components.py`, `base_vos.py`) + benchmarks (`bench_models*.json`).
- `src/optim/` — Hybrid GPU `Muon` (`muon.py`), `MultiEMA` + `hexa_swa` (`ema.py`), GPU `F.conv2d` evaluator + learned-occ `HMM-Bayes` + `decode_hflip_tta_streaming` / `decode_multiscale_tta_streaming` (`eval_utils.py`), Weight-Space `Model Soup` (`model_soup.py`), stack/Wave-12–18 tests.
- `src/losses/` — Multi-scale `s8+s16` Feature KD + Temporal-Delta + Affinity + Empty-Frame Calibration + Pass-1 Uncertainty Aux Loss + Wave-17 `pred_iou`/`pred_occ`/`L_dist` + Wave-18 Multi-Mask WTA & Frozen-Champion Self-KD + Hard GT VOS loss (`distill_loss.py`).
- `src/teacher/` — Online `SAM-2.1 Large` (`384×640`, `448×768`, `512×896`) & `DINOv2-Large` wrappers.
- `src/data/` — Video clip dataset (`vos_dataset.py` incl. `--source-weights`, `temporal_stride_mix`, `tiny_zoom_prob`, `scale_jitter_prob`, `prompt_part_drop_prob`, `synth_occlusion_prob`), tar reader, AutoLabel pipelines.
- `src/train_distill.py` — Full wall-clock DDP distillation, Born-Again/Cross-Family Self-KD, & Stage-2/Stage-3 progressive high-res Teacher-Anchored warm-start trainer.
- `configs/` — `base_distill.yaml` + all **34** per-architecture configs.
- `orchestrator/` — 6-host/16-GPU slot launcher (`launch_distill.py`), env builder (`env_distill.py`), auto-reporter (`report_distill.py`), and all wave manifests (`wave_r1.yaml` – `wave_r18.yaml`).
- `tests/` — Full GPU architecture & streaming parity suite (`test_models_128m.py`).
- `reports/` — Auto-generated **130-run** leaderboard (`DISTILL_REPORT.md`, 34/34 archs Sec-3) & cumulative R1–R18 research log (`RESEARCH_LOG.md`).
- Top-level technical reports: `ARCHITECTURE_MATRIX.md`, `OPTIMIZATION_REPORT.md`, `TEACHER_REPORT.md`, `AUTOLABEL_DATA.md`.
