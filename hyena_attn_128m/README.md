# ~128M Video-Native HyenaND + Full Attention VOS Distillation (`hyena_attn_128m`)

> **Campaign Status**: **136/136 clean from-scratch, Stage-2 (`448×768`), & Stage-3 (`512×896`) runs** across **19 completed rounds** (`680/680` 5-dataset evaluations, `36` tested ~128M video-native architectures, `0` NaNs, `0` steady-state & Stage-2/3 recompiles):
> - **NEW All-Time #1 Overall RAW (4/5 RECORDS SHATTERED!!)**: **`72.94%` 5-ds RAW / `71.05%` 3-std RAW (FIRST `>71%`!) / `73.79%` DAVIS (`81.0%`T, `F=77.25%`) / `59.26%` MOSE (`75.6%`T, FIRST RAW `>59%`!) / `80.09%` YTVOS (`92.2%`T, FIRST SINGLE-MODEL RAW `>80%`!) / `76.68%` AL-v1 (`87.6%`T) / `74.89%` AL-v2 / `0.0792` flicker** (`r19_stage2_448_ps4_memv3_champ_sprint_4g`, `vid_vit5_s8_sprint_ps4_memv3_128m`, **`7.33 FPS / 4.81 GB` @ 1080p**, `power_s015`, matches R16 H-Flip TTA `72.94%` **RAW WITHOUT TTA**!)
> - **All-Time #1 From-Scratch**: `71.13%` 5-ds / `72.83%` D (`r17_champ_sprint_memiou_4g`) & **NEW `#1` From-Scratch 3-Std (`69.08%`) / MOSE (`57.33%`, FIRST FS `>57%`!) / YTVOS (`78.37%`, `90.2%`T!) / Flicker (`0.0788`, `#3` lowest ever!)** (`r19_champ_sprint_ps4_memv3_4g`, `ps4_gamma=+0.2219` wide open!, `swa_75` `+0.41` over `raw`).
> - **Zero-Train-Cost Post-Processing (FIRST `>73%` 5-ds!!)**: Streaming H-Flip TTA on R18 `#1` (`72.55%`) hit **`73.26%` 5-ds / `71.35%` 3-std (`74.51%` D / `58.95%` M / `80.61%` Y `92.7%`T! / `77.11%` A1 / `75.15%` A2)**; 50/50 Cross-Arch RAW Ensemble (`SPRINT 72.55% + H-G-H-A 71.55%`) hit **`72.78%` 5-ds RAW (`80.01%` Y RAW)**; 5-Way Uniform Model Soup (`r14..r18`, `0%` infer cost) hit **`69.38%` 5-ds / `67.15%` 3-std / `77.01%` YTVOS**!
> **Hardware**: 6-host / 16× NVIDIA RTX PRO 6000 Blackwell (96 GB, `sm_120`) cluster.  
> **Teacher Ceiling (`facebook/sam2.1-hiera-large`, `1024×1024`)**: DAVIS-17 **91.06%** | MOSE-dev **78.38%** | YTVOS-19 **86.90%** | AutoLabel-v1 **87.52%**.

This subfolder shares our full audited **Wave-19 + Round-19 (`136`-Run `72.94%` Single-Model RAW / `59.26%` MOSE RAW / `80.09%` YTVOS RAW Milestone)** codebase, configs, orchestrator, test suites, and verified experimental results (`reports/DISTILL_REPORT.md`, `reports/RESEARCH_LOG.md`) for teams scaling video-native HyenaND + Full Attention + Discriminative Correspondence architectures to **400M+ parameters**.

---

## 1. 60-Second Executive Takeaways (136 Verified Runs — `72.94%` Single-Model RAW & `73.26%` H-Flip TTA!)

From **Round 1 (`37.49%` 5-ds / `35.65%` DAVIS)** → **Round 10 4G (`61.32%`)** → **Round 12 (`66.51%`, `AnchorCorrS16`)** → **Round 14 (`70.21%`)** → **Round 16 (`72.09%`)** → **Round 18 (`72.55%`)** → **Round 19 (`72.94%` 5-ds RAW / `71.05%` 3-std RAW / `59.26%` MOSE RAW / `80.09%` YTVOS RAW / `76.68%` AL-v1 / `74.89%` AL-v2 / `0.0792` flk — `+35.45` pts 5-ds from Round 1!!)**:

**Key Verified Round 18–19 Breakthroughs (ZERO NaNs, ZERO Recompiles)**:
1. **NEW All-Time #1 Single-Model RAW (`r19_stage2_448_ps4_memv3_champ_sprint_4g`, `vid_vit5_s8_sprint_ps4_memv3_128m` `7.33 FPS / 4.81 GB @ 1080p`, 75m 4G Stage-2 `448×768`)**:
   - Exact `0.00e+00` Step-0 warm-start (`init_strict=false, freeze_backbone_frac=0.08`, auto-preserving `ref_hw=[384,640]` & neutralizing negative `mem_qual_gate`) from R18's `72.55%` `#1` into Wave-19's `PS4x-GN + MemQualityV2 + QualityRankedFIFO` pushed **`+0.39` 5-ds (`72.94%`) / `+0.36` 3-std (`71.05%`, FIRST RAW `>71%`!) / `+0.95` MOSE (`59.26%`, FIRST RAW `>59%` — beats R18 H-Flip TTA `58.95%` RAW!) / `+0.38` YTVOS (`80.09%`, FIRST SINGLE-MODEL RAW `>80%`, `92.2%`T!) / `+0.66` AL-v1 (`76.68%`) / `+0.21` AL-v2 (`74.89%`) / `-0.0045` flicker (`0.0792`)** — matching R16 H-Flip TTA **RAW WITHOUT TTA** even while carrying `HFM=0.35`!
2. **`PS4x-GN + MemQualityV2` Cross-Scale Proven Winner (`HFM=0.0`, `ps4_gamma=+0.115` to `+0.222` WIDE OPEN!)**:
   - **45m 2G Clean (`acorn_a`)**: **`67.34%` NEW ALL-TIME `#1` 45m 2G From-Scratch** (`+0.26` pure 1-var vs R17 `67.07%`, `+0.46` M `51.32%`, `+0.80` Y `75.23%`, `-0.0025` flk `0.0847`, `ps4_gamma=+0.1413`); **`cashew_a` (`H-G-H-A`)** hit **NEW `#1 server_2g` DAVIS `68.68%` (`+0.66`, `F=71.26%` [+0.54]!, `ps4_gamma=+0.1152`)**!
   - **90m 4G From-Scratch (`foureyes_4g`, `r19_champ_sprint_ps4_memv3_4g`)**: **`ps4_gamma` blew wide open to `+0.2219`** (matching `corr_q_gamma=0.2294`!), setting **NEW ALL-TIME `#1` From-Scratch 3-Std (`69.08%`, `+0.16`), MOSE (`57.33%`, `+0.99`!), YTVOS (`78.37%`, `+0.76`!), & Flicker (`0.0788`, `-0.0129`!)** with `swa_75` (`+0.41` over `raw`) — priming a massive clean `strict=True`, `HFM=0.0` Stage-2 `448×768` run in Round 20!
3. **Zero-Train-Cost Stacking (`73.26%` H-Flip TTA, `72.78%` Cross-Arch Ensemble, `69.38%` 5-Way Model Soup)**:
   - **Streaming H-Flip TTA (`--eval-tta-hflip`)** on R18 `72.55%`: **FIRST `>73%` 5-ds — `73.26%` 5-ds (`+0.71`, 5/5 UP) / `71.35%` 3-std / `74.51%` D (`81.8%`T) / `58.95%` M (`75.2%`T) / `80.61%` Y (`92.7%`T!) / `77.11%` A1 (`88.1%`T!) / `75.15%` A2**!
   - **50/50 Cross-Arch RAW Ensemble (`src/optim/ensemble_eval.py`)** (`SPRINT 72.55% + H-G-H-A 71.55%`): **`72.78%` 5-ds RAW (`+0.23` vs `#1`, `80.01%` Y RAW)** — proves heterogeneous family ensembling gains even across a `1.00 pp` parent gap!
   - **5-Way Uniform Model Soup (`src/optim/model_soup.py`, `r14..r18`, `0%` infer cost)**: **`69.38%` 5-ds (`+0.77` vs `#1` 2G!) / `67.15%` 3-std / `77.01%` YTVOS**.
4. **Decisive Round 19 Pruning of Online Hard-Frame Mining (`HFM`)**:
   - Pure 1-var `HFM=0.50` (`work_a` `68.14%`) dropped **`-0.46` 5-ds (`-0.86` MOSE)** vs R17 `#1` 2G (`68.61%`), and `HFM=0.35` from scratch (`loki_a` `65.58%`) dropped **`-1.51` 5-ds (`-3.03` D, `-1.80` M)** while suppressing `ps4_gamma` (`+0.0329` vs `+0.1413`) → **keep `hard_frame_mine_alpha=0.0`!**

| Rank / Category | Run ID | Arch | Budget / Tier | **5-ds Mean** | DAVIS-17 | MOSE-dev | YTVOS-19 | AL-v1 | AL-v2 | Flicker | Peak VRAM | Throughput |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **ALL-TIME #1 OVERALL RAW (`>59%`M / `>80%`Y!!)** | **`r19_stage2_448_ps4_memv3_champ_sprint_4g`** | `vid_vit5_s8_sprint_ps4_memv3_128m` (`S2 448×768`) | 75m `4G` (`maxq_4g`) | **72.94%** | 73.79% | **59.26%** | **80.09%** | **76.68%** | **74.89%** | **0.0792** | 54.5G | `7.54 c/s` |
| **ALL-TIME #2 OVERALL (`73.26%` H-Flip TTA!)** | `r18_stage2_448_mose_ldist_sprint_memiou_4g` | `vid_vit5_s8_sprint_memiou_128m` (`S2 448×768`) | 75m `4G` (`maxq_4g`) | **72.55%** | **74.04%** | 58.31% | 79.72% | 76.02% | 74.68% | 0.0837 | 54.0G | `7.63 c/s` |
| **#3 Overall (`Stage-2 448×768`)** | `r16_stage2_448_mose_champ_sprint_4g` | `vid_vit5_s8_sprint_discmf_128m` (`Stage-2 448×768`) | 75m `4G` (`maxq_4g`) | **72.09%** | 73.69% | 57.73% | 79.27% | 75.36% | 74.39% | 0.0855 | 52.6G | `7.62 c/s` |
| **#4 Overall (`Stage-3 512×896 H-G-H-A`)** | `r16_stage3_512_mose_champ_hgha_4g` | `vid_hgha_discmf_128m` (`Stage-3 512×896`) | 75m `4G` (`maxq_4g`) | **71.55%** | 71.66% | 57.00% | 79.21% | 75.61% | 74.30% | 0.0985 | 42.4G | `4.55 c/s` |
| **#1 From-Scratch 5-ds (`80.0%`T D)** | `r17_champ_sprint_memiou_4g` | `vid_vit5_s8_sprint_memiou_128m` (`W17 Full`) | 90m `4G` (`maxq_4g`) | **71.13%** | **72.83%** | 56.34% | 77.61% | **75.17%** | **73.70%** | 0.0917 | 70.9G | **`12.13 c/s`** |
| **NEW #1 From-Scratch 3-Std / M / Y (`ps4=+0.22`)** | **`r19_champ_sprint_ps4_memv3_4g`** | `vid_vit5_s8_sprint_ps4_memv3_128m` (`W19 Full`) | 90m `4G` (`maxq_4g`) | **71.11%** | 71.55% | **57.33%** | **78.37%** | 74.76% | 73.54% | **0.0788** | 73.0G | `11.64 c/s` |
| **ALL-TIME #1 FLICKER (`<0.078`!)** | `r18_champ_sprint_multimask_selfkd_4g` | `vid_vit5_s8_sprint_multimask_128m` (`Self-KD+MM`) | 90m `4G` (`maxq_4g`) | 69.87% | 71.71% | 54.65% | 76.84% | 73.46% | 72.71% | **0.0774** | 74.8G | `9.50 c/s` |
| **#1 2G Overall (`Stage-2 + L_dist`)** | `r17_stage2_448_refhw_mose_ldist_ws` | `vid_vit5_s8_mfcorr16_128m` (`448×768 + L_dist`) | 45m `2G` (`ws_2g`) | **68.61%** | **70.66%** | 52.56% | 75.91% | 72.02% | **71.87%** | 0.0904 | 54.9G | `4.52 c/s` |
| **NEW #1 45m 2G From-Scratch (`server_2g`)** | **`r19_vit5_s8_sprint_ps4_memv3_srv`** | `vid_vit5_s8_sprint_ps4_memv3_128m` (`PS4-MemV3`) | 45m `2G` (`server_2g`) | **67.34%** | 67.32% | **51.32%** | **75.23%** | **71.66%** | **71.15%** | **0.0847** | 72.0G | `7.10 c/s` |
| **NEW #1 `server_2g` DAVIS (`H-G-H-A`)** | **`r19_hgha_ps4_memv3_srv`** | `vid_hgha_ps4_memv3_128m` (`PS4-MemV3, μP`) | 45m `2G` (`server_2g`) | 66.94% | **68.68%** | 50.08% | 73.95% | 71.54% | 70.45% | 0.0870 | 74.5G | `6.63 c/s` |
| **Fastest/Leanest (`9.37 FPS` 1080p)** | `r11_vit5_wide_iso_ws` | `vid_vit5_hhha_wide_iso_128m` (`D=896 L=12`) | 45m `2G` (`ws_2g`) | 58.84% | 57.73% | 44.81% | 65.88% | 62.01% | 63.75% | 0.1115 | **49.9G** | **`9.49 c/s`** |

---

## 2. Verified Winning Recipe (Ready to Port Directly to 400M+)

### A. Architecture Stack (36 ~128M Architectures Tested — `src/models/` & `ARCHITECTURE_MATRIX.md`)
1. **`DiscMFBankCorr16` + `ObjPtrBank/ObjCrossAttn` + `MemQualityV2` + `QualityRankedFIFO` + `PS4x-GN` (`src/models/{temporal_mem_attn,components}.py`)**:
   - **`AnchorCorrS16` + `MFBankCorr16`** (`t_anchor + t_prev + occlusion-frozen t_prev_vis + 7×7 Local4DCorr`) + **`OnlineDiscriminativeMatcher`** (closed-form Diagonal Ridge-LDA + 3-step Hard-Negative MIRAS-Yaad Huber fast weights at `s16`, `388 B/obj`) + `s16→s8` flow-warped `prev_mask` prior + **`ObjPtrBank (M=16) + ObjCrossAttn`** + non-negative **`MemQualityHeadV2`** (`pred_iou`, `pred_occ`, unit-L2 `disc_s16_feats`, leaky-ST non-negative `gate_pos >= 0`) + **`QualityRankedFIFO`** (`+10 B/obj`) + **`PS4x-GN`** Edge-Aware PixelShuffle-4x High-Res `s4→s1` Mask Decoder (`ps4_gamma` learns up to `+0.222`!).
2. **`vid_vit5_s8_sprint_ps4_memv3_128m` (`128.93M`) — ALL-TIME #1 OVERALL RAW (`72.94%` 5-ds, `59.26%` M, `80.09%` Y, `76.68%` A1, `74.89%` A2, `0.0792` flk), #1 FROM-SCRATCH 3-STD (`69.08%`) / M (`57.33%`) / Y (`78.37%`), & #1 45m 2G FS (`67.34%`) at `7.33 FPS / 4.81 GB` @ 1080p**:
   - Native `s4+s8` HyenaND skips + 16-block `D=768` **`SPRINT 2H:2G:4A`** (`H_st - G_st - A_asym - A_asym × 4`) with Prompt-Pinned Asymmetric-KV (`-95 MB` bb state) + full 5-slot `QualityRankedFIFO` + `PS4x-GN`.
3. **`vid_hgha_ps4_memv3_128m` (`129.89M`, `6.80 FPS @ 1080p`, `#1 server_2g` DAVIS `68.68%`) & `vid_hgha_discmf_128m` (`129.04M`, `#4` Overall `71.55%`)** + `Spectral-μP`.

### B. Optimizer, Losses, `hexa_swa` & Progressive Resolution Ladder (`src/optim/{muon,ema}.py`, `src/losses/distill_loss.py`, `src/train_distill.py`)
1. **Standard Hybrid GPU Muon + Vectorized `_foreach_` `Cautious-AdamW`** (`muon_include_conv1x1: true`, `muon_precond: none`, `muon_nesterov_alpha: 1.0`); `muon_scale_mode: mup` (`d_ref=768`) on multi-width pyramids, `spectral` on uniform-width `ViT-5`.
2. **Wave-17 Multi-Task VOS Supervision (`<0.5%` DDP overhead, ALL proven positive; keep `hard_frame_mine_alpha=0.0`!)**:
   - `--iou-head-weight 0.50 --occ-head-weight 0.25` + **`--distractor-margin-weight 0.20`** (decoupled `run_projectors` keeps `loss_dist > 0` post-teacher-drop!).
3. **2-Stage Progressive Resolution Ladder (`384×640 → 448×768`) with `0.00e+00` `ref_hw` Auto-Preservation, `--source-weights "mose:2.5"`, & `--ema-mode hexa_swa`**:
   - **Stage-1 `384×640` `4G`** (`eff_bs=16`, `clip_len=8`): `mlr=2.2e-3, alr=6.0e-4, wd=0.01`, `stop=0.65`, `wsd_decay_frac=0.35`, `hexa_swa` (`swa_75` `+0.41`!).
   - **Stage-2 `448×768` Teacher-Anchored Polish** (`bs=2×2`, `static_graph=False`, `SAM-2.1 448×768`, `stop=0.50`, `mose:2.5`, `iou=0.50, occ=0.25, L_dist=0.20`, `ref_hw=(384,640)` auto-preserved, `wsd_decay_frac=0.40–0.45`, **`--ema-mode hexa_swa`**): **`mlr=3.0e-4–4.5e-4, alr=2.5e-4, wd=0.01`** (**`72.94%` 5-ds / `59.26%` MOSE / `80.09%` YTVOS RAW!**).
4. **Zero-Cost Post-Training Stacking**: **5-Way Model Soup** (`src/optim/model_soup.py`, `69.38%` `+0.77` 5-ds FREE at `0%` infer cost!) + **Cross-Arch Ensemble** (`src/optim/ensemble_eval.py`, `72.78%` RAW) + **Streaming H-Flip TTA** (`--eval-tta-hflip`, `73.26%` 5-ds / `80.61%` YTVOS!).

### C. Proven Augmentations & Distillation
- **`SAM-2.1 Large` `features_only=true` aspect-matched (`384×640` S1, `448×768` S2)** + **`--source-weights "mose:2.5"`** (`mose=29.2%`) + `temporal_stride_mix: true` (`{1..4}`) + `tiny_zoom_prob: 0.20` + `empty_max_logit_weight: 0.30` + `scale_jitter_prob: 0.25` + `prompt_part_drop_prob: 0.10`.

---

## 3. Dead-Ends & Trade-Offs to Skip at 400M+

1. **Online Hard-Frame Mining (`hard_frame_mine_alpha > 0`)** (`-0.46` 5-ds / `-0.86` MOSE Stage-2, `-1.51` 5-ds / `-3.03` D from scratch, suppresses `ps4_gamma`), **`train_fifo_size=2` Spatial FIFO Truncation** (`-0.94` 5-ds, `+0.0162` flk; keep full 5-slot FIFO!), **SAM-2.1 3-Mask WTA From Scratch** (`-0.70` 5-ds), **20-Block `D=640` `SPRINT-Deep`** (`-0.50` vs 16-block `D=768`), **Learned `pred_occ` `HMM-Bayes` Eval** (`-0.22`; keep `eval.hmm_bayes=false`), **Stage-3 `512×896` `bs=1×4` on Isotropic `SPRINT`** (`-0.99` vs `448×768`), **Multi-Scale Eval TTA (`"1.0,1.15"` / `"0.85,1.0"`)** (`-0.42`/`-0.51` D), **`clip_len=12` From-Scratch Stage-1** (`-2.35`), **Native 3D FFT Hyena**, **ConvStem / ResFormer / Multi-Tap FPN**, **Heavy `bnd=0.30 + tiny_boost=2.0`**, **Heavy `synth_occ=0.25`**, **Dual-Teacher DINOv2-L**, **Full-Video Logit KD**, **Early SWA (`0.65`)**, **Decoupled `mwd=0.005/awd=0.05`**, **`Turbo-AOL + MARS-α=0.50`**, **`RMSNorm2D` (keep `GroupNorm`!)**.

---

## 4. Essential Blackwell `sm_120` Systems Fixes

See `OPTIMIZATION_REPORT.md`, `src/train_distill.py`, `src/models/{st_blocks,temporal_mem_attn,components}.py`, and `src/optim/{ema,muon,eval_utils,model_soup,ensemble_eval}.py`:
1. **CUDA `13.2` / `13.4` ONLY (NEVER `13.5`)**; **Strictly `RMSNorm(..., use_quack=False)` everywhere**.
2. **Exact `0.00e+00` `ref_hw`/`window_t` Auto-Preservation & Persistence (in BOTH `best.ckpt` AND `last.ckpt`)** across resolution stages & frozen Dual-Champion Self-KD.
3. **Decoupled `run_projectors` vs `return_features` (`DistillTrainWrapper.forward`)**: Keeps `feat_16` available for `loss_dist` post-`teacher_stop_frac` and under `--teacher none` while zero-touching projectors cleanly for `DDP(static_graph=True)`.
4. **Blackwell `sm_120` Non-Contiguous `bf16` Strided `aten.bmm` cuBLAS Fix**: `.contiguous()` on operands before `bmm`/SDPA/GEMMs — verified `0` cuBLAS faults across all `48/48` compiled `corr16`–`ps4_memv3` runs!
5. **Aliased Submodule EMA Reload & Warm-Start Reconcile**: verified exact `0.00e+00` diff across `570–919` pairs on all `98/98` live R12–R19 checkpoints!
6. **Vectorized `_foreach_` `Cautious-AdamW`**, **Regional `.forward_clip` Compile**, **`subq_ops_auto` HyenaND FFT**, **`hexa_swa`**, **OOM-Proof Streaming H-Flip/Multi-Scale TTA (`eval_utils.py`) & Cross-Arch Ensemble (`ensemble_eval.py`)**, **`_preserve_training_caches(model)`**, **DDP `static_graph=True` ONLY when `grad_accum == 1`**, and **Strictly `/home`-Only Storage & Per-Rank Caches**.

---

## 5. Directory Map

- `src/models/` — All **36** ~128M video-native architectures (`distill_vos_models.py`, `video_backbones.py`, `st_blocks.py`, `temporal_mem_attn.py` incl. `AnchorCorrS16`, `IterCorr2Pass`, `MFBankCorr16`, `DiscMFBankCorr16`, `UncIterCorr2Pass`, `ObjPtrBank`, `ObjCrossAttn`, `MemQualityHead`, `MemQualityHeadV2`, `QualityRankedFIFO`, & `MultiMask`, `components.py` incl. `PS4x-GN`, `base_vos.py`) + benchmarks (`bench_models*.json`).
- `src/optim/` — Hybrid GPU `Muon` (`muon.py`), `MultiEMA` + `hexa_swa` (`ema.py`), GPU `F.conv2d` evaluator + learned-occ `HMM-Bayes` + `decode_hflip_tta_streaming` / `decode_multiscale_tta_streaming` (`eval_utils.py`), Weight-Space `Model Soup` (`model_soup.py`), Cross-Arch Streaming Ensemble (`ensemble_eval.py`), stack/Wave-12–19 tests.
- `src/losses/` — Multi-scale `s8+s16` Feature KD + Temporal-Delta + Affinity + Empty-Frame Calibration + Pass-1 Uncertainty Aux Loss + Wave-17 `pred_iou`/`pred_occ`/`L_dist` + Wave-18 Multi-Mask WTA & Wave-19 Dual-Champion Cross-Arch Ensemble Self-KD / Hard-Frame Mining + Hard GT VOS loss (`distill_loss.py`).
- `src/teacher/` — Online `SAM-2.1 Large` (`384×640`, `448×768`, `512×896`) & `DINOv2-Large` wrappers.
- `src/data/` — Video clip dataset (`vos_dataset.py` incl. `--source-weights`, `temporal_stride_mix`, `tiny_zoom_prob`, `scale_jitter_prob`, `prompt_part_drop_prob`, `synth_occlusion_prob`), tar reader, AutoLabel pipelines.
- `src/train_distill.py` — Full wall-clock DDP distillation, Dual-Champion Cross-Arch Self-KD, & Stage-2/Stage-3 progressive high-res Teacher-Anchored warm-start trainer.
- `configs/` — `base_distill.yaml` + all **36** per-architecture configs.
- `orchestrator/` — 6-host/16-GPU slot launcher (`launch_distill.py`), env builder (`env_distill.py`), auto-reporter (`report_distill.py`), and all wave manifests (`wave_r1.yaml` – `wave_r19.yaml`).
- `tests/` — Full GPU architecture & streaming parity suite (`test_models_128m.py`).
- `reports/` — Auto-generated **136-run** leaderboard (`DISTILL_REPORT.md`, 36/36 archs Sec-3) & cumulative R1–R19 research log (`RESEARCH_LOG.md`).
- Top-level technical reports: `ARCHITECTURE_MATRIX.md`, `OPTIMIZATION_REPORT.md`, `TEACHER_REPORT.md`, `AUTOLABEL_DATA.md`.
