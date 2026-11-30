# ~128M Video-Native HyenaND + Full Attention VOS Distillation (`hyena_attn_128m`)

> [!WARNING]
> **DATA-LEAK WARNING (2026-11-30, FINAL COMPLETE AUDIT — `reports/LEAKAGE_AUDIT_REPORT.md`): R<=21 `MOSE-dev` (`111/150` tainted) and `YTVOS-19-dev` (`37/200` same-video) are affected by train/val footage overlap. Round 22+ is 100% ZERO-LEAK on `train_distill_v3_clean_clips.json`!**
> - **Full 100%-frame forensic audit (`763,764` train × `49,719` eval frames via SHA-256 + perceptual SSIM/L1/p95/grad-NCC + color-histogram + visual verification):**
>   - **`val_mose_dev` (`111 / 150` = `74.0%` tainted; ONLY `39 / 150` strictly unseen [`37` unique sources])**: `104/150` exact byte-identical JPEG frames (`537` pairs across `329` `mose` train videos), `+2/150` perceptual overlaps (`SSIM=0.949–0.995`), `+5/150` same-source cuts, PLUS `20` `autolabel_v2` (`mosev2`) & `3` `autolabel_4k` (`exp4k__mosev2`) cross-dataset train hits (`SSIM=0.996–0.9995`), and `27` intra-val duplicate pairs.
>   - **`val_ytvos19_dev` (`37 / 200` = `18.5%` same-YouTube-video split leak; `0` exact frame overlap; `163 / 200` strictly unseen)**: non-overlapping segments from the same YouTube videos as `53` `ytvos19` train videos.
>   - **`val_autolabel` (`97 / 100` clean)** (`1` cross-dataset `pvsg<->vidor` + `2` SA-V sessions) & **`val_autolabel_v2` (`148 / 150` clean)** (`0` exact/overlapping, `2` SA-V sessions).
>   - **CONFIRMED 100% CLEAN (`0` leaks):** **`val_davis17` (`30 / 30`)** and **`val_select_proxy` (`64 / 64`)**!
> - **Honest R17→R21 Unseen Re-Scoring Verified (`val_mose_dev_unseen.json` [`39`] & `val_ytvos19_dev_unseen.json` [`163`]):** **6/6 strictly monotonic progression** — `MOSE-39`: `64.49% → 65.53% → 65.68% → 66.77% → 67.18%` (`+2.69`, `flk 0.1264 → 0.1115`); `YTVOS-163`: `77.76% → 80.58%` (`+2.83`); `5-ds CLEAN`: `72.79% → 75.09%` (`+2.30`). MOSE-150 overlap inflated R17→R21 apparent MOSE gain by `+1.50 pp` (`+4.19` old vs `+2.69` unseen). Do NOT compare R<=21 `MOSE-dev*` scores to SAM-2.1 (`78.38%`).
> - **Remediation & Peer Sharing (B300 / GB300):** strict 0-leak `train_distill_v3_clean_clips.json` (`29,035` clips = `v2` minus `425` quarantined [`1.44%`], verified `0` exact & `0` perceptual leaks) is live from **Round 22+** (making ALL 5/5 eval sets 100% leak-free!). Full forensic report (`reports/LEAKAGE_AUDIT_REPORT.md`) and complete `2,474`-clip MOSE/MOSEv2 cluster map (`reports/mose_duplicate_clusters.json`, `1,398` unique components) are published in `reports/`.

> **Campaign Status**: **164/164 clean from-scratch, Stage-2 (`448×768`), & Stage-3 (`512×896`) runs** across **24 completed rounds/tracks** (`820/820` 5-dataset evaluations, `41` tested ~128M video-native architectures, `0` NaNs, `0` steady-state & Stage-2/3 recompiles; **Round 22+ = 100% 0-LEAK**):
> - **2h `4G` Peak-LR 0-Leak Scaling Checkpoints (`Track 1` paused cleanly at `7202s` before LR decay!)**:
>   - 🏆 **Distilled (`ripper_4g` `r23_scale12h_distill_s8corr_4g`, `step=5067`, `power_s03`)**: **`72.20%` 0-LEAK 5-ds (`70.15%` 3-std) — `74.24%` DAVIS (`F=77.49%`, `flk=0.0754`) / `57.56%` 0-LEAK MOSE / `78.64%` YTVOS / `76.11%` AL-v1 / `74.43%` AL-v2**!
>   - 🔥 **Pure From-Scratch `--teacher none` (`foureyes_4g` `r23_scale12h_scratch_tnone_s8corr_4g`, `step=5560`, `power_s03`, ZERO teacher!)**: **`69.88%` 0-LEAK 5-ds (`67.74%` 3-std) — `70.98%` DAVIS (`F=73.28%`, `flk=0.0903`) / `55.07%` 0-LEAK MOSE / `77.17%` YTVOS / `73.63%` AL-v1 / `72.54%` AL-v2**! (Within `-2.32` 5-ds of Distilled at 2h with ZERO SAM-2.1 teacher!)
> - **All-Time #1 45m 2G From-Scratch (100% 0-LEAK `v3_clean` + Wave-22 Stability `D1–D4/W22-STAB-1` + `M-QUAL-1`!)**: **`67.95%` 5-ds (`65.48%` 3-std) — `69.31%` DAVIS (`F=71.94%`) / `51.95%` 0-LEAK MOSE / `75.17%` YTVOS / `71.98%` AL-v1 / `71.34%` AL-v2 / `0.0874` flk** (`r22_ctrl_s8corr_server2g`, `vid_vit5_s8_sprint_s8corr_128m`, `raw`, **`+0.95 pp`** above leaked R20 `s8corr`!).
> - **Pure From-Scratch 45m `--teacher none` + `P1+P4` (100% 0-LEAK, ZERO SAM-2.1 Teacher!)**: **`66.66%` 5-ds (`64.12%` 3-std) — `67.45%` D (`+0.93`) / `51.00%` M (`+1.23!!`) / `73.92%` Y / `70.83%` A1 / `70.10%` A2 / `0.0949` flk** at **`7.95 c/s` & `70.05G` VRAM** (`r23_aug_p1p4_teacher_none_2g`, `work_a`) — **`+0.47` 5-ds** over R22 `--teacher none` (`66.19%`)!
> - **All-Time #1 Stage-2 RAW & Zero-Cost TTA/Soup (`R21` on `r21_stage2_448_ms8film_fv_champ_sprint_4g`)**:
>   - **RAW**: **`74.91%` DAVIS (100% CLEAN, `82.3%`T, `F=78.32%`) / `0.0653` ALL-TIME LOWEST FLICKER** (`77.05%` 4-nonM; `67.18%` unseen `MOSE-39` / `80.58%` unseen `YTVOS-163` / `75.09%` CLEAN 5-ds).
>   - **First-Ever In-Run EMA Soup (`swa_75+power_s015+swa_90`, `0%` extra infer cost)**: **`77.08%` 4-nonM** — beat single `power_s010` on **4/5 datasets**.
>   - **R21 H-Flip TTA**: **FIRST-EVER `76.00%` SINGLE-MODEL DAVIS-17 (`F=79.19%`, `flk=0.0670`)** & **`77.98%` 4-nonM** (`81.62%` Y, `78.17%` A1, `76.12%` A2).
> **Hardware**: 6-host / 16× NVIDIA RTX PRO 6000 Blackwell (96 GB, `sm_120`) cluster.  
> **Teacher Ceiling (`facebook/sam2.1-hiera-large`, `1024×1024`)**: DAVIS-17 **91.06%** | MOSE-dev **78.38%** | YTVOS-19 **86.90%** | AutoLabel-v1 **87.52%**.

This subfolder shares our full audited **Wave-22 + Round-22 (`156`-Run, First 100% 0-Leak Round, Audited 1-Var Augmentation Suite, FP32 Stability + `M-QUAL-1` Fixes, & Supply-Chain Hardening)** codebase, configs, lockfiles, orchestrator, test suites, and verified experimental reports (`reports/AUGMENTATION_FINDINGS.md`, `reports/LEAKAGE_AUDIT_REPORT.md`, `reports/mose_duplicate_clusters.json`, `reports/DISTILL_REPORT.md`, `reports/RESEARCH_LOG.md`, `supply_chain/SUPPLY_CHAIN_AUDIT.md`) for peer teams scaling video-native HyenaND + Full Attention + Discriminative Correspondence architectures to **400M+ parameters**.

---

## 1. 60-Second Executive Takeaways (164 Verified Runs — Rounds 22–24B 100% 0-Leak Milestone!)

### Leak-Free 1-Variable Augmentation Findings (Rounds 22–24B, `14` Runs, `reports/AUGMENTATION_FINDINGS.md`)
- **🔥 From-Scratch (`--teacher none`) Winner — `P1 + P4`** (`--camera-affine-prob 0.35 --var-stride-prob 0.35 --prompt-mask-jitter-prob 0.25`): Exact same-host `work_a` (`2,685` stp) jumped **`+0.47` 5-ds / `+0.71` 3-std / `+1.23` MOSE (`51.00%`) / `flkM -0.0075` / `JdecD -2.34`** (`66.19% → 66.66%`, beating R22 distilled `maxq_2g` CTRL on 3-std/D/M!). Adding `C1` (`P1+P4+C1`, `66.40%`) still beat CTRL (`+0.21` 5-ds / `+0.56` MOSE, `AL-v1/v2` up) -> **`P1+P4` is the 45m from-scratch sweet spot**!
- **⚠️ Short-Budget Feature Distillation (`SAM-2.1`, `<3k` Steps) vs Long Scaling (`>=5k` Steps)**:
  - On exact same-host `server_2g` (`~2,350` stp), **R12–R21 core (`StrideMix + TinyZoom 0.20 + ROI-Zoom 0.25 + PromptDrop 0.10 + EmptyCal 0.30`) + `D1–D4/W22-STAB-1` + `M-QUAL-1`** holds **`67.95%` 5-ds (`D=69.31%, M=51.95% 0-leak, flkD=0.0874`, `+0.95 pp` over leaked R20)**; adding heavy extra augs in short 45m KD lowered raw score (`P1+P4 -0.74`, `C1 -0.79` [though `C1` cut decay `JdecD -1.25 / JdecM -0.42` & ranked `#1` same-host on `loki_a` `67.22%`!], solo `var_stride=0.35 -1.37` → **PRUNE**).
  - At **2h `4G` scaling (`5,067–5,560` stp, peak LR before decay)**, `P1+P4` scales cleanly to **`72.20%` 5-ds (`D=74.24%, M=57.56%` 0-leak) Distilled** (`ripper_4g`) and **`69.88%` 5-ds (`D=70.98%, M=55.07%` 0-leak) From-Scratch** (`foureyes_4g`)!
- **Definitively Pruned in 45m**: Solo `var_stride=0.35` (`-1.37` 5-ds / `-3.15` D), P2 `copy_paste=0.30` (`-0.51` 5-ds / `-1.10` M), P3 `video_photo=0.50` (`-0.20` 5-ds / `-1.06` D) & P3-soft `gray=0.05+drift=0.30` (`-0.16` 5-ds / `-0.66` same-host vs C1).
- **Drop-In Recipe by Regime**: **From-Scratch / Long 12h+**: R21 core + `--camera-affine-prob 0.35 --var-stride-prob 0.35 --prompt-mask-jitter-prob 0.25` *(optional `--occluder-sweep-prob 0.25` for `T=16`/decay)* | **Short `<3k`-step KD**: R21 core cleanly. See **`reports/AUGMENTATION_FINDINGS.md`** for full same-host tables, YAML/CLI blocks, and `W22-AUG-1`/`CARBON-5` pitfalls.

### Additional Verified Round 21–22 Breakthroughs & Lessons (ZERO NaNs, ZERO Recompiles)
1. **`M-QUAL-1` Breaks the `17/18` Negative `mem_qual_gate` Trap (`src/models/temporal_mem_attn.py`)**: Replacing `1 + gate_pos * (q - 0.35)` (which amplified noisy predictions `>1.0×` on `85.9%` of object-frames) with pure monotone attenuation `(1 - gate_pos * (1 - q)).clamp_min(0.2)` (no upper clamp at `1.0`) reversed the absorbing negative trap across `7/8` R22 runs and achieved the **first-ever positive `mem_qual_gate = +0.00853` from scratch!**
2. **Complete FP32 Autocast Hardening (`D1–D4` + `W22-STAB-1`)**: Guarded all remaining FP32 `matmul`/`bmm`/GDN2-WY/`DiscMFBankCorr16`/`ObjPtrCrossAttn` ops with `torch.amp.autocast(..., enabled=False)` (`0` FP32→BF16 downcasts, `11/11` `fullgraph=True` `0` graph breaks, `+1.2%` DDP overhead).
3. **Supply-Chain & Zero-Leak Hardening (`src/security.py`, `src/data/leakage_audit.py`, `supply_chain/`)**: `safe_torch_load(weights_only=True)` across all 20 call sites (`40/40` R22 ckpts verified), pinned 40-char HF revision SHAs + `trust_remote_code=False` + `use_safetensors=True` + `TRANSFORMERS_OFFLINE=1` + `PYTHONNOUSERSITE=1`, `13/13` `test_supply_chain_hygiene.py` PASS + `9/9` `test_zero_data_leakage.py` PASS!
4. **Pure From-Scratch `--teacher none` Validated (`66.19%` 0-leak 5-ds @ `7.86 c/s` / `70.2G`)** & **Clean Architecture Prune (`vid_vit5_s8_sprint_mems8_128m` `-1.25` 5-ds vs `s8corr`)** → `vid_vit5_s8_sprint_s8corr_128m` remains our core flagship backbone!

| Rank / Category | Run ID | Arch | Budget / Tier | Data | **5-ds** | DAVIS-17 | MOSE-dev | YTVOS-19 | AL-v1 | AL-v2 | Flicker | VRAM | Throughput |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **#1 45m 2G FS (100% 0-LEAK!!)** | **`r22_ctrl_s8corr_server2g`** | `vid_vit5_s8_sprint_s8corr_128m` (`W22 Stab+M-QUAL-1`) | 45m `2G` (`server_2g`) | **0-LEAK** | **67.95%** | **69.31%** | **51.95%** | **75.17%** | **71.98%** | **71.34%** | **0.0874** | 73.7G | `6.89 c/s` |
| **#1 R22 1-Var Aug (`P4`)** | **`r22_aug_p4_varstride_pjitter_2g`** | `vid_vit5_s8_sprint_s8corr_128m` (`var_stride+pjitter`) | 45m `2G` (`maxq_2g`) | **0-LEAK** | **66.89%** | **67.49%** | 50.82% | 74.04% | **71.30%** | 70.81% | **0.0931** | 73.8G | `6.35 c/s` |
| **#2 R22 1-Var Aug (`P1`, same-host)** | **`r22_aug_p1_cam_affine_2g`** | `vid_vit5_s8_sprint_s8corr_128m` (`cam_affine=0.35`) | 45m `2G` (`maxq_2g`) | **0-LEAK** | **66.85%** | 67.25% | **51.07%** | 73.96% | 71.14% | 70.83% | 0.0941 | 73.7G | `6.10 c/s` |
| **R22 Group A Control** | `r22_aug_ctrl_s8corr_2g` | `vid_vit5_s8_sprint_s8corr_128m` (`W22 augs=0`) | 45m `2G` (`maxq_2g`) | **0-LEAK** | 66.72% | 66.90% | 50.73% | 74.08% | 71.02% | 70.85% | 0.1001 | 73.7G | `5.80 c/s` |
| **R22 `--teacher none` Pilot** | **`r22_pilot_teacher_none_s8corr_2g`** | `vid_vit5_s8_sprint_s8corr_128m` (`teacher=none`) | 45m `2G` (`ws_2g`) | **0-LEAK** | **66.19%** | 66.53% | 49.77% | 73.96% | 70.76% | 69.91% | 0.0966 | **70.2G** | **`7.86 c/s`** |
| **ALL-TIME #1 S2 RAW (D & Flk!)** | **`r21_stage2_448_ms8film_fv_champ_sprint_4g`** | `vid_vit5_s8_sprint_ms8film_128m` (`S2 448×768`) | 75m `4G` (`maxq_4g`) | `v2*` (`M39=67.18%`) | 73.75%\* | **74.91%** | 60.53%\* | **80.53%** | **77.40%** | **75.37%** | **0.0653** | 56.9G | `7.18 c/s` |
| **#2 Stage-2 RAW (`77.45%` 4-nonM TTA)** | `r20_stage2_448_s8corr_champ_sprint_4g` | `vid_vit5_s8_sprint_s8corr_128m` (`S2 448×768`) | 75m `4G` (`maxq_4g`) | `v2*` (`M39=66.77%`) | 73.32%\* | 74.02% | 60.45%\* | 80.49% | 76.52% | 75.13% | 0.0777 | 55.4G | `7.43 c/s` |
| **#3 Stage-2 RAW (`PS4-MemV3`)** | `r19_stage2_448_ps4_memv3_champ_sprint_4g` | `vid_vit5_s8_sprint_ps4_memv3_128m` (`S2 448×768`) | 75m `4G` (`maxq_4g`) | `v2*` (`M39=65.68%`) | 72.94%\* | 73.79% | 59.26%\* | 80.09% | 76.68% | 74.89% | 0.0792 | 54.5G | `7.55 c/s` |
| **#4 Stage-2 RAW (`MemIoU`)** | `r18_stage2_448_mose_ldist_sprint_memiou_4g` | `vid_vit5_s8_sprint_memiou_128m` (`S2 448×768`) | 75m `4G` (`maxq_4g`) | `v2*` (`M39=65.53%`) | 72.55%\* | 74.04% | 58.31%\* | 79.72% | 76.02% | 74.68% | 0.0837 | 54.0G | `7.64 c/s` |
| **#1 90m 4G FS (`80.0%`T D)** | `r17_champ_sprint_memiou_4g` | `vid_vit5_s8_sprint_memiou_128m` (`W17 Full`) | 90m `4G` (`maxq_4g`) | `v2*` (`M39=64.49%`) | 71.13%\* | **72.83%** | 56.34%\* | 77.61% | **75.17%** | **73.70%** | 0.0917 | 70.8G | **`12.14 c/s`** |
| **Fastest/Leanest (`9.37 FPS` 1080p)** | `r11_vit5_wide_iso_ws` | `vid_vit5_hhha_wide_iso_128m` (`D=896 L=12`) | 45m `2G` (`ws_2g`) | `v2*` | 58.84%\* | 57.73% | 44.81%\* | 65.88% | 62.01% | 63.75% | 0.1115 | **49.9G** | **`9.49 c/s`** |

---

## 2. Verified Winning Recipe (Ready to Port Directly to 400M+)

### A. Architecture Stack (41 ~128M Architectures Tested — `src/models/` & `ARCHITECTURE_MATRIX.md`)
1. **Core Flagship — `vid_vit5_s8_sprint_s8corr_128m` (`128.96M`, `7.14–7.27 FPS / 4.81 GB @ 1080p`)**:
   - Native `s4+s8` HyenaND skips + 16-block `D=768` **`SPRINT 2H:2G:4A`** (`H_st - G_st - A_asym - A_asym × 4`) with Prompt-Pinned Asymmetric-KV (`-95 MB` bb state) + **`DiscMFBankCorr16`** + **`ObjPtrBank (M=16) + ObjCrossAttn`** + **`MemQualityV2` (`M-QUAL-1` pure-attenuation fix)** + **`QualityRankedFIFO`** + **`PS4x-GN`** + **`LocalCorrS8`** (`O(HW×25)` stride-8 `5×5` 4D corr) + **`CompMemEnc`** (Inductor-safe `avg_pool2d`/`max_pool2d`) + **`D1–D4` / `W22-STAB-1` FP32 autocast guards**.
   - **Verified `#1` 45m 2G 0-Leak From-Scratch (`67.95%` 5-ds, `69.31%` D, `51.95%` 0-leak M)** — decisively beat Wave-22 `vid_vit5_s8_sprint_mems8_128m` by `+1.25` 5-ds (`+2.60` D, `+1.69` M).

### B. Optimizer, Losses, `hexa_swa` & Progressive Resolution Ladder (`src/optim/{muon,ema}.py`, `src/losses/{distill_loss,consistency}.py`, `src/train_distill.py`)
1. **Standard Hybrid GPU Muon + Vectorized `_foreach_` `Cautious-AdamW`** (`muon_include_conv1x1: true`, `muon_precond: none`, `muon_nesterov_alpha: 1.0`, `wd=0.01/0.01`); `muon_scale_mode: mup` (`d_ref=768`) on multi-width pyramids, `spectral` on uniform-width `ViT-5`.
2. **Wave-17 Multi-Task VOS Supervision (keep `hard_frame_mine_alpha=0.0` & `tversky_beta=0.50`!)**: `--iou-head-weight 0.50 --occ-head-weight 0.25 --distractor-margin-weight 0.20 --empty-max-logit-weight 0.30`.
3. **2-Stage Progressive Resolution Ladder (`384×640 → 448×768`) + `--ema-mode hexa_swa` + `--save-ema-soup-candidates`**:
   - **Stage-1 `384×640` `4G`** (`eff_bs=16`, `clip_len=8`, 0-leak `train_distill_v3_clean_clips.json`): `mlr=2.2e-3, alr=6.0e-4, wd=0.01`, `stop=0.50–0.65`, `wsd_decay_frac=0.35`, `hexa_swa`.
   - **Stage-2 `448×768` Teacher-Anchored Polish** (`bs=2×2`, `static_graph=False`, `SAM-2.1 features_only`, `stop=0.50`, `ref_hw=(384,640)` auto-preserved, `backbone_lr_scale=0.5`, `freeze_backbone_frac=0.0`, `wsd_decay_frac=0.40–0.45`, `hexa_swa` + `ema_soup_candidates`).
4. **Zero-Cost Post-Training Stacking**: **In-Run EMA Soup** (`src/optim/model_soup.py --from-run-dir`, `0%` extra infer cost — NEVER soup independent initializations!) + **Streaming H-Flip TTA** (`--eval-tta-hflip`, **`76.00%` DAVIS / `77.98%` 4-nonM** on R21!).

### C. Proven Zero-Leak Augmentations (`reports/AUGMENTATION_FINDINGS.md`)
- Always train on a **frame-SHA-256 + perceptual deduplicated 0-leak manifest** (`src/data/leakage_audit.py` + `tests/test_zero_data_leakage.py`)!
- **Proven Drop-In Stack**: `temporal_stride_mix=true`, `tiny_zoom_prob=0.20`, `scale_jitter_prob=0.25`, `prompt_part_drop_prob=0.10`, **`camera_affine_prob=0.35` (P1)**, **`var_stride_prob=0.35` + `prompt_mask_jitter_prob=0.25` (P4)** (`0%` Blackwell DDP overhead!).

### D. Wave-23 Model-Agnostic Streaming VOS Evaluator & Chunk-Carry TBPTT (Drop-In for 400M+ / B300 / GB300)
1. **Standalone Model-Agnostic Streaming Evaluator (`src/optim/streaming_vos_eval.py` — ZERO `distill_vos` imports!)**:
   - Plug in any causal VOS model (DAVIS-17 / MOSE-dev / YTVOS-19 / SA-V / LVOS v2) by implementing the 2-method `StreamingVOSModel` protocol (`output_kind` in `{"logits_with_bg", "probs_with_bg", "obj_logits"}`, `init_state(num_objects, height, width)`, `step_frame(rgb, prompt_masks, prompt_slots, state)`) and yielding `NativeVideo` records to `evaluate_streaming_videos(model, videos, name=..., extended=True)` (resolves DAVIS-17 metrics via sibling `vos_metrics.py`, `$VOS_METRICS_PATH`, or custom `metric_fns=MetricFns(...)`).
   - Wraps any logits-returning model with `HFlipTTAStreamingModel(base)` for streaming H-Flip TTA (`0.5 * (softmax(a) + softmax(b'))`), verified at **`0.00e+00` GPU parity** vs the training-time evaluator (`src/optim/test_wave23_distill.py`).
   - Computes standard `J`, `F`, `J&F`, recall/decay, flicker PLUS long-horizon extended metrics: **`JF_reappear@{1,5,10}`** (first `N` frames after every GT absent→present transition), **`absent_fp_rate`**, **`JF_by_age`** (`1-25, 26-50, 51-100, 101-200, 201+`), and **`decay_slope_per_100f`**.
   - **CLI Adapter (`src/optim/streaming_vos_adapters.py`)**:
     ```bash
     python -m src.optim.streaming_vos_adapters \
       --ckpt best.ckpt --all-5ds \
       --datasets mose_dev_unseen ytvos19_dev_unseen mose_unseen_long100 \
       --out-json eval_streaming.json   # add --tta-hflip for H-Flip TTA
     ```
2. **Wave-23 Chunk-Carry TBPTT (`clip_len=16, tbptt_chunk_len=8`) & Long-Horizon Augmentations**:
   - Carries detached recurrent memory across sequential `T=8` chunks (`ChunkCarryState` / `carry_state` / `return_carry` in `src/models/base_vos.py` & `src/models/distill_vos_models.py`, `--tbptt-chunk-len 8` in `src/train_distill.py`) — fits `T=16` (`8+8`) in **`74.6 GB` VRAM** on 96 GB Blackwell (`<82 GB`) with **`0` extra `torch.compile` graphs**!
   - Adds Wave-23 next-gen augmentations (`src/data/vos_dataset.py`, `tests/test_wave23_aug.py`): `occluder_sweep_prob`, `copy_paste_peer_scale_prob`, and `temporal_boomerang_prob`.
   - Adds `--periodic-full-eval-every-sec` (`7200s` in `orchestrator/wave_r23_scale12h.yaml`) for long-horizon 12h+ runs with `0` post-eval recompiles.

---

## 3. Dead-Ends & Trade-Offs to Skip at 400M+

1. **Wave-22 Prunes**: **`vid_vit5_s8_sprint_mems8_128m` from scratch** (`-1.25` 5-ds, `-2.60` D, `-1.69` M, `+0.0222` flk vs `s8corr`), **Cross-Video `copy_paste_prob=0.30` in 45m budgets** (`-0.51` 5-ds, `-1.10` M), **`video_photo_aug_prob=0.50` in 45m budgets** (`-0.20` 5-ds, `-1.06` D; soften for 12h+ runs).
2. **Prior Prunes (R1–R21)**: **Online `SAM-2.1 full_video` Mask-Logit KD @ `448×768` Stage-2** (`-0.44` 5-ds*), **`MultiScaleLocalCorrS8(d=2) + TopDownSkipFiLM`** (flat `-0.15` 4-nonM, closed gates in S2), **Weight Souping Independent Initializations** (`9.40%` collapse), **Tversky-Dice `beta=0.58`** (`-0.56`), **Online Hard-Frame Mining (`HFM > 0`)** (`-0.46 / -1.51`), **`train_fifo_size=2`** (`-0.94`), **3-Mask WTA From Scratch** (`-0.70`), **20-Block `D=640` `SPRINT-Deep`** (`-0.50`), **`HMM-Bayes` Eval** (`-0.22`), **Stage-3 `512×896` `bs=1×4` on `SPRINT`** (`-0.99`), **Multi-Scale Eval TTA**, **`clip_len=12` From Scratch** (`-2.35`), **Native 3D FFT Hyena**, **ConvStem / ResFormer / Multi-Tap FPN**, **Heavy `bnd=0.30 + tiny_boost=2.0`**, **Heavy `synth_occ=0.25`**, **Dual-Teacher DINOv2-L**, **Early SWA (`0.65`)**, **Decoupled `mwd=0.005/awd=0.05`**, **`Turbo-AOL + MARS-α=0.50`**, **`RMSNorm2D` (keep `GroupNorm`!)**.

---

## 4. Essential Blackwell `sm_120` Systems, Stability & Security Fixes

See `OPTIMIZATION_REPORT.md`, `supply_chain/SUPPLY_CHAIN_AUDIT.md`, `src/security.py`, `src/data/leakage_audit.py`, and `src/models/{st_blocks,temporal_mem_attn,components}.py`:
1. **CUDA `13.2` / `13.4` ONLY (NEVER `13.5`)**; **Strictly `RMSNorm(..., use_quack=False)` everywhere**.
2. **`D1–D4` + `W22-STAB-1` FP32 Autocast Guards**: Wrap all FP32 linear-attention / GDN2-WY / `DiscMFBankCorr16` / `ObjPtrCrossAttn` `matmul`/`bmm` calls in `torch.amp.autocast(..., enabled=False)` (`0` BF16 downcasts, `0` graph breaks).
3. **`M-QUAL-1` Pure-Attenuation Memory Gate**: `write_scale = (1.0 - gate_pos * (1.0 - q_score)).clamp_min(0.2)` (NO upper clamp at `1.0`, preserving non-zero subgrad at `gate_pos=0`).
4. **Supply-Chain Hardening (`src/security.py` + `tests/test_supply_chain_hygiene.py`)**: `safe_torch_load(weights_only=True)` on all checkpoint loads, pinned 40-char HF revision SHAs + `trust_remote_code=False` + `use_safetensors=True` + `local_files_only=True`, `np.load(..., allow_pickle=False)`, and `TRANSFORMERS_OFFLINE=1` / `HF_HUB_OFFLINE=1` / `HF_HUB_DISABLE_TELEMETRY=1` / `PYTHONNOUSERSITE=1` in `orchestrator/env_distill.py`.
5. **TorchInductor `mode="area"` / `adaptive_max_pool2d` Fix**, **Exact `0.00e+00` `ref_hw`/`window_t` Persistence**, **Decoupled `run_projectors`**, **Blackwell Non-Contiguous `bf16` `bmm` `.contiguous()`**, **Aliased EMA Reconcile (`0.00e+00` across `570–919` pairs on `118/118` live ckpts)**, **`W22-AUG-1` Antialiased Pre-Resize Affine & `CARBON-5` Disjoint Prompt Jitter**, and **Strictly `/home`-Only Storage & Per-Rank Caches**.

---

## 5. Directory Map

- `src/models/` — All **41** ~128M video-native architectures (`distill_vos_models.py`, `video_backbones.py`, `st_blocks.py`, `temporal_mem_attn.py`, `components.py`, `base_vos.py` with Wave-23 Chunk-Carry TBPTT) + benchmarks (`bench_models*.json` incl. `bench_models_wave22.json`).
- `src/optim/` — Hybrid GPU `Muon` (`muon.py`), `MultiEMA` + `hexa_swa` (`ema.py`), **standalone model-agnostic streaming evaluator (`streaming_vos_eval.py`) & CLI adapters (`streaming_vos_adapters.py`)**, GPU `F.conv2d` evaluator + H-Flip/Multi-Scale TTA (`eval_utils.py`), Weight-Space `Model Soup` (`model_soup.py`), Cross-Arch Ensemble (`ensemble_eval.py`), leak-free selection proxy (`selection_proxy.py`), Wave-12–23 tests (`test_wave22_distill.py`, `test_wave23_distill.py`).
- `src/losses/` — Multi-scale `s8+s16` Feature KD + Temporal-Delta + Affinity + Empty-Frame Calibration + `pred_iou`/`pred_occ`/`L_dist` + Multi-Mask WTA + Hard GT VOS (`distill_loss.py`) + persistent EMA-teacher H-Flip consistency (`consistency.py`).
- `src/teacher/` — Hardened offline `SAM-2.1 Large` (`teacher_wrapper.py`) & `DINOv2-Large` (`dinov2_teacher.py`) wrappers (pinned 40-char SHA, `use_safetensors=True`, `trust_remote_code=False`).
- `src/data/` — Video clip dataset with Wave-22/23 augmentations (`vos_dataset.py`), zero-data-leakage forensic gate (`leakage_audit.py`), hardened manifest builders (`build_trainv2_manifests.py`, `check_autolabel_updates.py`), safe tar reader (`tar_vos_reader.py`).
- `src/security.py` — `safe_torch_load(weights_only=True)`, `resolve_pinned_hf_revision`, and offline-enforcement guards.
- `src/train_distill.py` — Full wall-clock DDP distillation, `--teacher none` pure from-scratch, Wave-23 Chunk-Carry TBPTT (`--tbptt-chunk-len`), `--periodic-full-eval-every-sec`, Differential LR, `--save-ema-soup-candidates`, persistent EMA consistency, & multi-dataset selection proxy trainer.
- `configs/` — `base_distill.yaml` + all **41** per-architecture configs.
- `orchestrator/` — 6-host/16-GPU slot launcher (`launch_distill.py`), hardened env builder (`env_distill.py`), auto-reporter (`report_distill.py`), and all wave manifests (`wave_r1.yaml` – `wave_r22.yaml`, `wave_r23_scale12h.yaml`, `wave_r23_partb.yaml`, `wave_r24_partb.yaml`).
- `supply_chain/` — Full 6-host SBOM audit (`SUPPLY_CHAIN_AUDIT.md`), immutable lockfiles (`requirements-lock.txt`, `requirements-direct.txt`, `requirements-lock-foureyes-extras.txt`, `requirements-local-wheels-hashed.txt`, `hf_models_lock.json`, `pth_allowlist.json`), and offline wheelhouse builder (`scripts/build_wheelhouse_lock.sh`).
- `tests/` — Full GPU architecture & stability suite (`test_models_128m.py`), Wave-22/23 augmentation suites (`test_wave22_aug.py`, `test_wave23_aug.py`), zero-data-leakage gate suite (`test_zero_data_leakage.py`), and supply-chain hygiene suite (`test_supply_chain_hygiene.py`).
- `reports/` — **`AUGMENTATION_FINDINGS.md`** (audited 100% 0-leak R22–R24B 14-run same-host augmentation guide + Track-1 2h curves), **`LEAKAGE_AUDIT_REPORT.md`** + **`mose_duplicate_clusters.json`** (`2,474`-clip MOSE/MOSEv2 cluster map), auto-generated **164-run** leaderboard (`DISTILL_REPORT.md`, 41/41 archs), cumulative R1–R24B research log (`RESEARCH_LOG.md`), and `bench_models_wave22.json`.
- Top-level technical reports: `ARCHITECTURE_MATRIX.md`, `OPTIMIZATION_REPORT.md`, `TEACHER_REPORT.md`, `AUTOLABEL_DATA.md`.
