# ~128M Video-Native HyenaND + Full Attention VOS Distillation (`hyena_attn_128m`)

> [!WARNING]
> **DATA-LEAK WARNING (2026-11-30, preliminary): every `MOSE-dev` number through Round 21 is inflated by train/val footage overlap.**
> - A Phase-1 exact frame SHA-256 audit (`leak-guard`) found **at least 79 of the 150 `val_mose_dev` videos share byte-identical JPEG frames with 134 MOSE train videos** (537 matching pairs). MOSE ships overlapping/nested segments of the same source footage under different 8-hex IDs, and our dev split was carved out of MOSE train by video ID, so ID/path/typed-key checks reported `0` overlap while the pixels are shared. There are also 27 duplicate pairs *inside* `val_mose_dev`.
> - **Consequences:** do NOT compare `MOSE-dev` scores from rounds R<=21 to SAM-2.1 (`78.38%`), do NOT treat the "first RAW `>58/59/60%` MOSE" records as valid, and treat MOSE deltas between recipes as unproven until re-scored on the clean never-seen MOSE subset. **All 5-ds means include MOSE at weight `1/5`, so they are affected too** (3-std means likewise).
> - **Not (yet) affected:** DAVIS-17, YTVOS-19, `val_autolabel` and `val_autolabel_v2` showed `0` ID / path / sampled-frame SHA-256 overlap in Phase 1. The full all-frame and perceptual-hash audit is still in progress, so this is not yet a clean bill of health.
> - **For other swarms (B300 / GB300 etc.):** if your MOSE dev/val split was carved out of MOSE train by 8-hex video ID, also check frame-level hashes. We will publish the MOSE duplicate-cluster table and a strict 0-leak train manifest once the perceptual audit finishes.

> **Campaign Status**: **142/142 clean from-scratch, Stage-2 (`448×768`), & Stage-3 (`512×896`) runs** across **20 completed rounds** (`710/710` 5-dataset evaluations, `38` tested ~128M video-native architectures, `0` NaNs, `0` steady-state & Stage-2/3 recompiles):
> - **NEW All-Time #1 Overall RAW (FIRST RAW `>73%` 5-ds & FIRST RAW `>60%` MOSE!!)**: **`73.32%` 5-ds RAW / `71.65%` 3-std RAW / `74.02%` DAVIS (`81.3%`T, `F=77.56%`) / `60.45%` MOSE (`77.1%`T, FIRST RAW `>60%` — beats R19 H-Flip TTA `60.26%` RAW!!) / `80.49%` YTVOS (`92.6%`T RAW!!) / `76.52%` AL-v1 (`87.4%`T) / `75.13%` AL-v2 (FIRST RAW `>75%`!) / `0.0777` flicker (`#2` lowest ever!)** (`r20_stage2_448_s8corr_champ_sprint_4g`, `vid_vit5_s8_sprint_s8corr_128m`, **`7.27 FPS / 4.81 GB` @ 1080p**, `swa_75`, FIRST-EVER POSITIVE `mem_qual_gate=+0.0110`!)
> - **Zero-Train-Cost H-Flip TTA (on R19 `72.94%`)**: **`73.72%` 5-ds / `71.93%` 3-std / `74.54%` D (`flk=0.0752` ALL-TIME LOWEST!) / `60.26%` M / `80.98%` Y (`93.2%`T!) / `77.41%` A1 / `75.44%` A2** (`#550`); 50/50 Cross-Arch RAW Ensemble (`SPRINT+H-G-H-A`): **`72.78%` 5-ds RAW**; 5-Way Uniform Model Soup (`r14..r18`): **`69.38%` 5-ds / `67.15%` 3-std**.
> - **All-Time #1 From-Scratch**: `71.13%` 5-ds / `72.83%` D (`r17_champ_sprint_memiou_4g`) & `#1` From-Scratch 3-Std (`69.08%`) / MOSE (`57.33%`) / YTVOS (`78.37%`) / Flicker (`0.0788`) (`r19_champ_sprint_ps4_memv3_4g`, `ps4_gamma=+0.2219`).
> **Hardware**: 6-host / 16× NVIDIA RTX PRO 6000 Blackwell (96 GB, `sm_120`) cluster.  
> **Teacher Ceiling (`facebook/sam2.1-hiera-large`, `1024×1024`)**: DAVIS-17 **91.06%** | MOSE-dev **78.38%** | YTVOS-19 **86.90%** | AutoLabel-v1 **87.52%**.

This subfolder shares our full audited **Wave-20 + Round-20 (`142`-Run `73.32%` RAW / `60.45%` MOSE RAW / `80.49%` YTVOS RAW Milestone)** codebase, configs, orchestrator, test suites, and verified experimental results (`reports/DISTILL_REPORT.md`, `reports/RESEARCH_LOG.md`) for teams scaling video-native HyenaND + Full Attention + Discriminative Correspondence architectures to **400M+ parameters**.

---

## 1. 60-Second Executive Takeaways (142 Verified Runs — FIRST RAW `>73%` 5-ds & `>60%` MOSE!)

From **Round 1 (`37.49%` 5-ds / `35.65%` DAVIS)** → **Round 10 4G (`61.32%`)** → **Round 12 (`66.51%`, `AnchorCorrS16`)** → **Round 14 (`70.21%`)** → **Round 16 (`72.09%`)** → **Round 18 (`72.55%`)** → **Round 19 (`72.94%`)** → **Round 20 (`73.32%` 5-ds RAW / `71.65%` 3-std RAW / `74.02%` D / `60.45%` M / `80.49%` Y / `76.52%` A1 / `75.13%` A2 / `0.0777` flk — `+35.83` pts 5-ds from Round 1!!)**:

**Key Verified Round 19–20 Breakthroughs (ZERO NaNs, ZERO Recompiles)**:
1. **FIRST Single-Model RAW `>73%` 5-ds & `>60%` MOSE (`r20_stage2_448_s8corr_champ_sprint_4g`, `vid_vit5_s8_sprint_s8corr_128m` `7.27 FPS / 4.81 GB @ 1080p`, 75m 4G Stage-2 `448×768`, `swa_75`)**:
   - Exact `0.00e+00` Step-0 warm-start (`init_strict=false, freeze_backbone_frac=0.08`, auto-preserving `ref_hw=[384,640]`) from R19's `72.94%` `#1` into Wave-20's **`LocalCorrS8` (`O(HW×25)` stride-8 `5×5` 4D correspondence) + `CompMemEnc` (competitor-aware memory)** with clean **`HFM=0.0`** jumped **`+0.38` 5-ds (`73.32%` — beats R18 H-Flip TTA `73.26%` RAW!) / `+0.60` 3-std (`71.65%`) / `+1.18` MOSE (`60.45%`, `77.1%`T — FIRST RAW `>60%`, beats R19 H-Flip TTA `60.26%` RAW!!) / `+0.39` YTVOS (`80.49%`, `92.6%`T RAW!!) / `+0.23` DAVIS (`74.02%`, `F=77.56%`) / `+0.24` AL-v2 (`75.13%`) / `-0.0016` flicker (`0.0777`, `#2` lowest across all 142 runs!)**!
   - Achieved the **FIRST-EVER POSITIVE `mem_qual_gate = +0.0110`** (leaky-ST `MemQualityHeadV2` crossing zero after 17 negative runs!), while `s8_corr_gamma` & `comp_s16_out` (`L2=0.798`) drove `+1.18` M even at Stage-2 `alr=3e-4` (motivating Wave-21 `--new-module-lr-mult`)!
2. **`PS4x-GN + MemQualityV2` Cross-Scale Proven Winner (`R19–R20`, `ps4_gamma=+0.226` WIDE OPEN)**:
   - **45m 2G Clean (`acorn_a` R19)**: **`67.34%` NEW `#1` 45m 2G From-Scratch** (`+0.26`, `+0.46` M, `+0.80` Y, `flk=0.0847`); R20 `acorn_a` (`s8corr`, `d=1 ±16px`) lifted DAVIS `+0.38` (`F=+0.59`), AL-v1 `71.76%` (`#1`), and flicker `0.0820` (`#1 server_2g`) while losing fast YTVOS motion (`-1.21`) → motivating Wave-21 multi-scale `d=1+d=2`!
   - **90m 4G FS (`r19_champ_sprint_ps4_memv3_4g`) → Stage-2 (`r20_stage2_448_ps4_clean_champ_sprint_4g`)**: `71.11% → 72.02%` (`+0.91` 5-ds, `+1.06` M `58.39%`, `+1.20` Y `79.57%`, `best.ckpt` `val2=73.14%` `power_s03` with `ps4_gamma=+0.2263`, 100% soup-compatible with R19 `72.94%`).
3. **Zero-Train-Cost Stacking (`73.72%` H-Flip TTA, `72.78%` Cross-Arch Ensemble, `69.38%` 5-Way Model Soup)**:
   - **Streaming H-Flip TTA (`--eval-tta-hflip`)** on R19 `72.94%`: **`73.72%` 5-ds (`+0.78`) / `71.93%` 3-std / `74.54%` D (`flk=0.0752` ALL-TIME LOWEST!) / `60.26%` M / `80.98%` Y (`93.2%`T!) / `77.41%` A1 / `75.44%` A2** (`#550`)!
   - **50/50 Cross-Arch RAW Ensemble (`src/optim/ensemble_eval.py`)**: **`72.78%` 5-ds RAW** (`80.01%` Y); **5-Way Uniform Model Soup (`src/optim/model_soup.py`)**: **`69.38%` 5-ds / `67.15%` 3-std / `77.01%` YTVOS** (`0%` extra infer cost).
4. **Clean Pruning (`R19–R20`)**: Online Hard-Frame Mining (`HFM=0.35–0.50`: `-0.46 / -1.51`) & Tversky-Dice `beta=0.58` on Stage-2 (`-0.56` all 5/5 down) → keep `hard_frame_mine_alpha=0.0` & `tversky_beta=0.50`!

| Rank / Category | Run ID | Arch | Budget / Tier | **5-ds Mean** | DAVIS-17 | MOSE-dev | YTVOS-19 | AL-v1 | AL-v2 | Flicker | Peak VRAM | Throughput |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **ALL-TIME #1 OVERALL RAW (`>73%` / `>60%`M!!)** | **`r20_stage2_448_s8corr_champ_sprint_4g`** | `vid_vit5_s8_sprint_s8corr_128m` (`S2 448×768`) | 75m `4G` (`maxq_4g`) | **73.32%** | 74.02% | **60.45%** | **80.49%** | 76.52% | **75.13%** | **0.0777** | 55.4G | `7.43 c/s` |
| **ALL-TIME #2 OVERALL (`73.72%` H-Flip TTA!)** | `r19_stage2_448_ps4_memv3_champ_sprint_4g` | `vid_vit5_s8_sprint_ps4_memv3_128m` (`S2 448×768`) | 75m `4G` (`maxq_4g`) | **72.94%** | 73.79% | 59.26% | 80.09% | **76.68%** | 74.89% | 0.0792 | 54.5G | `7.54 c/s` |
| **#3 Overall (`73.26%` H-Flip TTA)** | `r18_stage2_448_mose_ldist_sprint_memiou_4g` | `vid_vit5_s8_sprint_memiou_128m` (`S2 448×768`) | 75m `4G` (`maxq_4g`) | **72.55%** | **74.04%** | 58.31% | 79.72% | 76.02% | 74.68% | 0.0837 | 54.0G | `7.63 c/s` |
| **#4 Overall (`Stage-2 448×768`)** | `r16_stage2_448_mose_champ_sprint_4g` | `vid_vit5_s8_sprint_discmf_128m` (`Stage-2 448×768`) | 75m `4G` (`maxq_4g`) | **72.09%** | 73.69% | 57.73% | 79.27% | 75.36% | 74.39% | 0.0855 | 52.6G | `7.62 c/s` |
| **#5 Overall (`Stage-2 PS4 Clean`)** | **`r20_stage2_448_ps4_clean_champ_sprint_4g`** | `vid_vit5_s8_sprint_ps4_memv3_128m` (`S2 448×768`) | 75m `4G` (`maxq_4g`) | **72.02%** | 72.23% | 58.39% | 79.57% | 75.80% | 74.10% | 0.0843 | 54.6G | `7.37 c/s` |
| **#6 Overall (`Stage-3 512×896 H-G-H-A`)** | `r16_stage3_512_mose_champ_hgha_4g` | `vid_hgha_discmf_128m` (`Stage-3 512×896`) | 75m `4G` (`maxq_4g`) | **71.55%** | 71.66% | 57.00% | 79.21% | 75.61% | 74.30% | 0.0985 | 42.4G | `4.55 c/s` |
| **#1 From-Scratch 5-ds (`80.0%`T D)** | `r17_champ_sprint_memiou_4g` | `vid_vit5_s8_sprint_memiou_128m` (`W17 Full`) | 90m `4G` (`maxq_4g`) | **71.13%** | **72.83%** | 56.34% | 77.61% | **75.17%** | **73.70%** | 0.0917 | 70.9G | **`12.13 c/s`** |
| **#1 From-Scratch 3-Std / M / Y** | `r19_champ_sprint_ps4_memv3_4g` | `vid_vit5_s8_sprint_ps4_memv3_128m` (`W19 Full`) | 90m `4G` (`maxq_4g`) | **71.11%** | 71.55% | **57.33%** | **78.37%** | 74.76% | 73.54% | 0.0788 | 73.0G | `11.64 c/s` |
| **ALL-TIME #1 RAW FLICKER (`<0.078`!)** | `r18_champ_sprint_multimask_selfkd_4g` | `vid_vit5_s8_sprint_multimask_128m` (`Self-KD+MM`) | 90m `4G` (`maxq_4g`) | 69.87% | 71.71% | 54.65% | 76.84% | 73.46% | 72.71% | **0.0774** | 74.8G | `9.50 c/s` |
| **#1 2G Overall (`Stage-2 + L_dist`)** | `r17_stage2_448_refhw_mose_ldist_ws` | `vid_vit5_s8_mfcorr16_128m` (`448×768 + L_dist`) | 45m `2G` (`ws_2g`) | **68.61%** | **70.66%** | 52.56% | 75.91% | 72.02% | **71.87%** | 0.0904 | 54.9G | `4.52 c/s` |
| **#1 45m 2G From-Scratch (`server_2g`)** | `r19_vit5_s8_sprint_ps4_memv3_srv` | `vid_vit5_s8_sprint_ps4_memv3_128m` (`PS4-MemV3`) | 45m `2G` (`server_2g`) | **67.34%** | 67.32% | **51.32%** | **75.23%** | 71.66% | **71.15%** | 0.0847 | 72.0G | `7.10 c/s` |
| **Fastest/Leanest (`9.37 FPS` 1080p)** | `r11_vit5_wide_iso_ws` | `vid_vit5_hhha_wide_iso_128m` (`D=896 L=12`) | 45m `2G` (`ws_2g`) | 58.84% | 57.73% | 44.81% | 65.88% | 62.01% | 63.75% | 0.1115 | **49.9G** | **`9.49 c/s`** |

---

## 2. Verified Winning Recipe (Ready to Port Directly to 400M+)

### A. Architecture Stack (38 ~128M Architectures Tested — `src/models/` & `ARCHITECTURE_MATRIX.md`)
1. **`DiscMFBankCorr16` + `ObjPtrBank/ObjCrossAttn` + `MemQualityV2` + `QualityRankedFIFO` + `PS4x-GN` + `LocalCorrS8` + `CompMemEnc` (`src/models/{temporal_mem_attn,components}.py`)**:
   - **`AnchorCorrS16` + `MFBankCorr16` + `OnlineDiscriminativeMatcher`** (Diagonal Ridge-LDA + MIRAS-Yaad Huber fast weights at `s16`, `388 B/obj`) + **`ObjPtrBank (M=16) + ObjCrossAttn`** + non-negative **`MemQualityHeadV2`** (`pred_iou`, `pred_occ`, unit-L2 `disc_s16_feats`, leaky-ST non-negative `gate_pos >= 0` — FIRST POSITIVE `+0.0110`!) + **`QualityRankedFIFO`** + **`PS4x-GN`** Edge-Aware PixelShuffle-4x Decoder + **`LocalCorrS8`** (`O(HW×25)` stride-8 `5×5` 4D correspondence, `+0.234 MB` shared `s8` state, `+0B`/extra obj) + **`CompMemEnc`** (competitor-aware `other_fg_mask = max_{j != k} p_j` memory encoder, `0B` extra state, `avg_pool2d`/`max_pool2d` Inductor-safe!).
2. **`vid_vit5_s8_sprint_s8corr_128m` (`128.96M`) — ALL-TIME #1 OVERALL RAW (`73.32%` 5-ds, `71.65%` 3-std, `60.45%` M, `80.49%` Y, `74.02%` D, `75.13%` A2, `0.0777` flk) at `7.27 FPS / 4.81 GB` @ 1080p**:
   - Native `s4+s8` HyenaND skips + 16-block `D=768` **`SPRINT 2H:2G:4A`** (`H_st - G_st - A_asym - A_asym × 4`) with Prompt-Pinned Asymmetric-KV (`-95 MB` bb state) + full Wave-20 stack.
3. **`vid_vit5_s8_sprint_ps4_memv3_128m` (`128.93M`, `7.33 FPS @ 1080p`, `#2` RAW `72.94%` / `73.72%` H-Flip TTA / `#1` 45m 2G FS `67.34%`) & `vid_hgha_s8corr_128m` (`129.92M`, `6.76 FPS @ 1080p`)** + `Spectral-μP`.

### B. Optimizer, Losses, `hexa_swa` & Progressive Resolution Ladder (`src/optim/{muon,ema}.py`, `src/losses/distill_loss.py`, `src/train_distill.py`)
1. **Standard Hybrid GPU Muon + Vectorized `_foreach_` `Cautious-AdamW`** (`muon_include_conv1x1: true`, `muon_precond: none`, `muon_nesterov_alpha: 1.0`); `muon_scale_mode: mup` (`d_ref=768`) on multi-width pyramids, `spectral` on uniform-width `ViT-5`.
2. **Wave-17 Multi-Task VOS Supervision (keep `hard_frame_mine_alpha=0.0` & `tversky_beta=0.50`!)**:
   - `--iou-head-weight 0.50 --occ-head-weight 0.25` + **`--distractor-margin-weight 0.20`** (decoupled `run_projectors` keeps `loss_dist > 0` post-teacher-drop!).
3. **2-Stage Progressive Resolution Ladder (`384×640 → 448×768`) with `0.00e+00` `ref_hw` Auto-Preservation, `--source-weights "mose:2.5"`, & `--ema-mode hexa_swa` (`swa_75`!)**:
   - **Stage-1 `384×640` `4G`** (`eff_bs=16`, `clip_len=8`): `mlr=2.2e-3, alr=6.0e-4, wd=0.01`, `stop=0.65`, `wsd_decay_frac=0.35`, `hexa_swa`.
   - **Stage-2 `448×768` Teacher-Anchored Polish** (`bs=2×2`, `static_graph=False`, `SAM-2.1 448×768`, `stop=0.50`, `mose:2.5`, `iou=0.50, occ=0.25, L_dist=0.20`, `ref_hw=(384,640)` auto-preserved, `wsd_decay_frac=0.40–0.45`, **`--ema-mode hexa_swa`**): **`mlr=3.0e-4, alr=3.0e-4, wd=0.01`** (**`73.32%` 5-ds / `60.45%` MOSE / `80.49%` YTVOS RAW!**).
4. **Zero-Cost Post-Training Stacking**: **5-Way Model Soup** (`src/optim/model_soup.py`, `69.38%` FREE at `0%` infer cost!) + **Cross-Arch Ensemble** (`src/optim/ensemble_eval.py`, `72.78%` RAW) + **Streaming H-Flip TTA** (`--eval-tta-hflip`, `73.72%` 5-ds / `60.26%` M / `80.98%` Y / `0.0752` flk!).

### C. Proven Augmentations & Distillation
- **`SAM-2.1 Large` `features_only=true` aspect-matched (`384×640` S1, `448×768` S2)** + **`--source-weights "mose:2.5"`** (`mose=29.2%`) + `temporal_stride_mix: true` (`{1..4}`) + `tiny_zoom_prob: 0.20` + `empty_max_logit_weight: 0.30` + `scale_jitter_prob: 0.25` + `prompt_part_drop_prob: 0.10`.

---

## 3. Dead-Ends & Trade-Offs to Skip at 400M+

1. **Tversky-Dice `beta=0.58` on Stage-2** (`-0.56` 5-ds all 5/5 down; keep `0.50`), **Online Hard-Frame Mining (`hard_frame_mine_alpha > 0`)** (`-0.46` / `-1.51` 5-ds, suppresses `ps4_gamma`), **`train_fifo_size=2` Spatial FIFO Truncation** (`-0.94` 5-ds), **SAM-2.1 3-Mask WTA From Scratch** (`-0.70` 5-ds), **20-Block `D=640` `SPRINT-Deep`** (`-0.50`), **Learned `pred_occ` `HMM-Bayes` Eval** (`-0.22`), **Stage-3 `512×896` `bs=1×4` on Isotropic `SPRINT`** (`-0.99`), **Multi-Scale Eval TTA (`"1.0,1.15"` / `"0.85,1.0"`)** (`-0.42`/`-0.51` D), **`clip_len=12` From-Scratch Stage-1** (`-2.35`), **Native 3D FFT Hyena**, **ConvStem / ResFormer / Multi-Tap FPN**, **Heavy `bnd=0.30 + tiny_boost=2.0`**, **Heavy `synth_occ=0.25`**, **Dual-Teacher DINOv2-L**, **Full-Video Logit KD (from scratch)**, **Early SWA (`0.65`)**, **Decoupled `mwd=0.005/awd=0.05`**, **`Turbo-AOL + MARS-α=0.50`**, **`RMSNorm2D` (keep `GroupNorm`!)**.

---

## 4. Essential Blackwell `sm_120` Systems Fixes

See `OPTIMIZATION_REPORT.md`, `src/train_distill.py`, `src/models/{st_blocks,temporal_mem_attn,components}.py`, and `src/optim/{ema,muon,eval_utils,model_soup,ensemble_eval}.py`:
1. **CUDA `13.2` / `13.4` ONLY (NEVER `13.5`)**; **Strictly `RMSNorm(..., use_quack=False)` everywhere**.
2. **TorchInductor `mode="area"` / `adaptive_max_pool2d` Bogus Stride Fix (`#549`)**: Replace shared `C=1` `F.interpolate(..., mode="area")` + `adaptive_max_pool2d` with exact zero-pad + `avg_pool2d(16,16)`/`max_pool2d(16,16)` — eliminates deterministic `CUDA_ERROR_ILLEGAL_ADDRESS` on compiled MOSE `480×854 K=20`!
3. **Exact `0.00e+00` `ref_hw`/`window_t` Auto-Preservation & Persistence (in BOTH `best.ckpt` AND `last.ckpt`)** across resolution stages & frozen Dual-Champion Self-KD.
4. **Decoupled `run_projectors` vs `return_features` (`DistillTrainWrapper.forward`)**: Keeps `feat_16` available for `loss_dist` post-`teacher_stop_frac` and under `--teacher none` while zero-touching projectors cleanly for `DDP(static_graph=True)`.
5. **Blackwell `sm_120` Non-Contiguous `bf16` Strided `aten.bmm` cuBLAS Fix**: `.contiguous()` on operands before `bmm`/SDPA/GEMMs — verified `0` cuBLAS faults across all `54/54` compiled `corr16`–`s8corr` runs!
6. **Aliased Submodule EMA Reload & Warm-Start Reconcile**: verified exact `0.00e+00` diff across `570–919` pairs on all `104/104` live R12–R20 checkpoints!
7. **Vectorized `_foreach_` `Cautious-AdamW`**, **Regional `.forward_clip` Compile**, **`subq_ops_auto` HyenaND FFT**, **`hexa_swa`**, **OOM-Proof Streaming H-Flip/Multi-Scale TTA (`eval_utils.py`) & Cross-Arch Ensemble (`ensemble_eval.py`)**, **`_preserve_training_caches(model)`**, **DDP `static_graph=True` ONLY when `grad_accum == 1`**, and **Strictly `/home`-Only Storage & Per-Rank Caches**.

---

## 5. Directory Map

- `src/models/` — All **38** ~128M video-native architectures (`distill_vos_models.py`, `video_backbones.py`, `st_blocks.py`, `temporal_mem_attn.py` incl. `AnchorCorrS16`, `IterCorr2Pass`, `MFBankCorr16`, `DiscMFBankCorr16`, `UncIterCorr2Pass`, `ObjPtrBank`, `ObjCrossAttn`, `MemQualityHead`, `MemQualityHeadV2`, `QualityRankedFIFO`, `MultiMask`, `LocalCorrS8`, & `CompAwareMaskValueEncoder`, `components.py` incl. `PS4x-GN` & `PS4xS8Corr`, `base_vos.py`) + benchmarks (`bench_models*.json`).
- `src/optim/` — Hybrid GPU `Muon` (`muon.py`), `MultiEMA` + `hexa_swa` (`ema.py`), GPU `F.conv2d` evaluator + learned-occ `HMM-Bayes` + `decode_hflip_tta_streaming` / `decode_multiscale_tta_streaming` (`eval_utils.py`), Weight-Space `Model Soup` (`model_soup.py`), Cross-Arch Streaming Ensemble (`ensemble_eval.py`), stack/Wave-12–20 tests.
- `src/losses/` — Multi-scale `s8+s16` Feature KD + Temporal-Delta + Affinity + Empty-Frame Calibration + Pass-1 Uncertainty Aux Loss + Wave-17 `pred_iou`/`pred_occ`/`L_dist` + Wave-18 Multi-Mask WTA + Wave-19 Dual-Champion Cross-Arch Ensemble Self-KD / HFM + Wave-20 Cosine Teacher Taper / Tversky-Dice + Hard GT VOS loss (`distill_loss.py`).
- `src/teacher/` — Online `SAM-2.1 Large` (`384×640`, `448×768`, `512×896`) & `DINOv2-Large` wrappers.
- `src/data/` — Video clip dataset (`vos_dataset.py` incl. `--source-weights`, `temporal_stride_mix`, `tiny_zoom_prob`, `scale_jitter_prob`, `prompt_part_drop_prob`, `synth_occlusion_prob`, `lookalike_paste_prob`), tar reader, AutoLabel pipelines.
- `src/train_distill.py` — Full wall-clock DDP distillation, Dual-Champion Cross-Arch Self-KD, & Stage-2/Stage-3 progressive high-res Teacher-Anchored warm-start trainer.
- `configs/` — `base_distill.yaml` + all **38** per-architecture configs.
- `orchestrator/` — 6-host/16-GPU slot launcher (`launch_distill.py`), env builder (`env_distill.py`), auto-reporter (`report_distill.py`), and all wave manifests (`wave_r1.yaml` – `wave_r20.yaml`).
- `tests/` — Full GPU architecture & streaming parity suite (`test_models_128m.py`).
- `reports/` — Auto-generated **142-run** leaderboard (`DISTILL_REPORT.md`, 38/38 archs Sec-3) & cumulative R1–R20 research log (`RESEARCH_LOG.md`).
- Top-level technical reports: `ARCHITECTURE_MATRIX.md`, `OPTIMIZATION_REPORT.md`, `TEACHER_REPORT.md`, `AUTOLABEL_DATA.md`.
