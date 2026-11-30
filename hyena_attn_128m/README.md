# ~128M Video-Native HyenaND + Full Attention VOS Distillation (`hyena_attn_128m`)

> [!WARNING]
> **DATA-LEAK WARNING (2026-11-30, FINAL COMPLETE AUDIT — `reports/LEAKAGE_AUDIT_REPORT.md`): R<=21 `MOSE-dev` (`111/150` tainted) and `YTVOS-19-dev` (`37/200` same-video) are affected by train/val footage overlap.**
> - **Full 100%-frame forensic audit (`763,764` train × `49,719` eval frames via SHA-256 + perceptual SSIM/L1/p95/grad-NCC + color-histogram + visual verification):**
>   - **`val_mose_dev` (`111 / 150` = `74.0%` tainted; ONLY `39 / 150` strictly unseen [`37` unique sources])**: `104/150` exact byte-identical JPEG frames (`537` pairs across `329` `mose` train videos), `+2/150` perceptual overlaps (`SSIM=0.949–0.995`), `+5/150` same-source cuts, PLUS `20` `autolabel_v2` (`mosev2`) & `3` `autolabel_4k` (`exp4k__mosev2`) cross-dataset train hits (`SSIM=0.996–0.9995`), and `27` intra-val duplicate pairs.
>   - **`val_ytvos19_dev` (`37 / 200` = `18.5%` same-YouTube-video split leak; `0` exact frame overlap; `163 / 200` strictly unseen)**: non-overlapping segments from the same YouTube videos as `53` `ytvos19` train videos.
>   - **`val_autolabel` (`97 / 100` clean)** (`1` cross-dataset `pvsg<->vidor` + `2` SA-V sessions) & **`val_autolabel_v2` (`148 / 150` clean)** (`0` exact/overlapping, `2` SA-V sessions).
>   - **CONFIRMED 100% CLEAN (`0` leaks):** **`val_davis17` (`30 / 30`)** and **`val_select_proxy` (`64 / 64`)**!
> - **Consequences for R<=21:** do NOT compare R<=21 `MOSE-dev` scores to SAM-2.1 (`78.38%`) or treat `>58/59/60%` MOSE records as valid; treat R<=21 `MOSE-dev`, `YTVOS-19-dev`, `5-ds`, and `3-std` numbers as leaked/caveated until re-scored on `val_mose_dev_unseen.json` (`39`) & `val_ytvos19_dev_unseen.json` (`163`). Only `DAVIS-17` is 100% leak-free across R1–R21.
> - **Remediation & Peer Sharing (B300 / GB300):** strict 0-leak `train_distill_v3_clean_clips.json` (`29,035` clips = `v2` minus `425` quarantined [`1.44%`], verified `0` exact & `0` perceptual leaks) is rolled out for Round 22+. Full forensic report (`reports/LEAKAGE_AUDIT_REPORT.md`) and complete `2,474`-clip MOSE/MOSEv2 cluster map (`reports/mose_duplicate_clusters.json`, `1,398` unique components) are published in `reports/`.

> **Campaign Status**: **148/148 clean from-scratch, Stage-2 (`448×768`), & Stage-3 (`512×896`) runs** across **21 completed rounds** (`740/740` 5-dataset evaluations, `40` tested ~128M video-native architectures, `0` NaNs, `0` steady-state & Stage-2/3 recompiles):
> - **NEW All-Time #1 Overall RAW (100%-Clean DAVIS `74.91%` + All-Time Lowest Flicker `0.0653`!)**: **`77.05%` 4-non-MOSE Mean** (`mean(DAVIS, YTVOS, AL-v1, AL-v2)`, `+0.52` vs R20; note YTVOS `37/200` same-video caveat above) — **`74.91%` DAVIS (100% CLEAN, `82.3%`T, `J=71.51% F=78.32%`) / `80.53%` YTVOS / `77.40%` AL-v1 (`88.4%`T) / `75.37%` AL-v2 / `0.0653` flicker (`-0.0123`, ALL-TIME LOWEST across 148 runs — beats R20 H-Flip TTA `0.0724` RAW!)** (`5-ds*=73.75%`, `MOSE*=60.53%`; `r21_stage2_448_ms8film_fv_champ_sprint_4g`, `7.30 FPS / 4.81 GB @ 1080p`, `power_s010`). *(Honest attribution: `ms8film` gates stayed closed `film=+0.0019 / d2=-0.0010` while `mem_qual_gate=+0.0071` stayed positive — gains came from iterated Stage-2 `448×768` compute + `backbone_lr_scale=0.5`/`freeze=0`/WSD, NOT `ms8film` or `full_video` KD.)*
> - **Zero-Train-Cost H-Flip TTA (on R20 `76.54%` 4-Clean)**: **`77.45%` 4-Clean / `75.07%` D (`flk=0.0724`) / `81.55%` Y (`93.8%`T!) / `77.44%` A1 / `75.72%` A2** (`5-ds*=74.19%`, `MOSE*=61.16%`); 50/50 Cross-Arch RAW Ensemble (`SPRINT+H-G-H-A`): `72.78%` 5-ds* RAW (`80.01%` Y); 5-Way Same-Parent Uniform Model Soup (`r14..r18`): `69.38%` 5-ds* (`77.01%` Y, `0%` extra infer cost).
> - **All-Time #1 From-Scratch**: `74.83%` 4-Clean / `72.83%` D / `75.17%` A1 / `73.70%` A2 (`r17_champ_sprint_memiou_4g`, `5-ds*=71.13%`), `78.37%` Y / `0.0788` flk (`r19_champ_sprint_ps4_memv3_4g`, `74.55%` 4-Clean, `ps4_gamma=+0.2219`), and **`#1` 45m `server_2g` 4-Clean `71.38%` / DAVIS `68.93%`** (`r21_ablate_s8heavy_sprint_2g`, `F=71.51%`).
> **Hardware**: 6-host / 16× NVIDIA RTX PRO 6000 Blackwell (96 GB, `sm_120`) cluster.  
> **Teacher Ceiling (`facebook/sam2.1-hiera-large`, `1024×1024`)**: DAVIS-17 **91.06%** | YTVOS-19 **86.90%** | AutoLabel-v1 **87.52%** *(MOSE-dev **78.38%** — do not compare R≤21 `MOSE*` against teacher until clean re-score)*.

This subfolder shares our full audited **Wave-21 + Round-21 (`148`-Run `77.05%` 4-Clean RAW / `74.91%` DAVIS / `80.53%` YTVOS / `0.0653` Flicker Milestone)** codebase, configs, orchestrator, test suites, and verified experimental results (`reports/DISTILL_REPORT.md`, `reports/RESEARCH_LOG.md`) for teams scaling video-native HyenaND + Full Attention + Discriminative Correspondence architectures to **400M+ parameters**.

---

## 1. 60-Second Executive Takeaways (148 Verified Runs — `77.05%` 4-Clean RAW & `0.0653` Flicker!)

*(All `MOSE*` / `5-ds*` / `3-std*` metrics below carry `*` for the R≤21 `111/150` MOSE-dev overlap; `4-Clean` denotes the non-MOSE 4-dataset mean `(DAVIS + YTVOS + AL-v1 + AL-v2) / 4` — note `val_davis17` (`30/30`) is confirmed 100% leak-free while `val_ytvos19_dev` has `37/200` same-YouTube-video split overlap pending re-score on `val_ytvos19_dev_unseen.json`.)*

**Key Verified Round 19–21 Breakthroughs & Lessons (ZERO NaNs, ZERO Recompiles)**:
1. **100%-Clean DAVIS `74.91%` + Non-MOSE 4-Dataset Sweep + All-Time Lowest Flicker `0.0653` RAW (`r21_stage2_448_ms8film_fv_champ_sprint_4g`, 75m 4G Stage-2 `448×768`, `power_s010`)**:
   - Jumped **`+0.52` 4-Clean (`77.05%`)** over R20 `#1` (`76.54%`): **`+0.90` DAVIS (`74.91%`, `82.3%`T, `J=71.51% [+1.04], F=78.32% [+0.75]`), `+0.04` YTVOS (`80.53%`, `92.7%`T), `+0.89` AL-v1 (`77.40%`, `88.4%`T), `+0.24` AL-v2 (`75.37%`), `-0.0123` flicker (`0.0653` — shatters ALL 148 runs & beats R20 H-Flip TTA `0.0724` RAW!)**.
   - **Critical Attribution**: Auditor gate diagnostics proved `film_gamma=+0.0019` and `ms8_d2_gamma=-0.0010` stayed closed despite `5×` new-module LR (`mem_qual_gate=+0.0071` stayed positive for the 2nd straight Stage-2 run!), while Part B proved `ms8film` is flat (`-0.15` 4-Clean) and online `448×768` `full_video` mask-logit KD hurts (`-0.22` 4-Clean). Thus the leap came from **iterated Stage-2 `448×768` compute + `backbone_lr_scale=0.5` / `freeze_backbone_frac=0.0` + `power_s010` + WSD schedule** — directly motivating longer convergence runs in Round 23+!
2. **`s8heavy` Budget-Scaling Contrast (`45m 2G` vs `90m 4G`)**:
   - At 45m 2G (`cashew_a`, exact 1-var vs R20 `s8corr` `71.07%` 4-Clean): `vid_vit5_s8heavy_sprint_128m` set **`#1 server_2g` 4-Clean (`71.38%`, `+0.30`) & DAVIS (`68.93%`, `+1.23`, `F=71.51% [+1.02]`)** + `+0.54` YTVOS (`74.55%`) despite `-5.8%` fewer steps.
   - At 90m 4G from scratch (`foureyes_4g`, exact 1-var vs R19 `ps4_memv3` `74.55%` 4-Clean): `s8heavy` (`3,606` steps, `-8.3%` fewer clips, `80.9G` VRAM) landed **`-0.17` 4-Clean (`74.38%`)** (`+0.24` A1, `+0.01` A2, `-0.34` D, `-0.59` Y, `flk=0.0897`) — heavier `s8` front-end + `LocalCorrS8` does not out-scale standard `SPRINT` (`73G`, `+9%` throughput) in 90m runs.
3. **`PS4x-GN + MemQualityV2` & `LocalCorrS8 + CompMemEnc` (`R19–R20`)**:
   - `PS4x-GN + MemQualityV2` (`ps4_gamma=+0.226` open) drove strong gains across `45m 2G` (`71.34%` 4-Clean), `90m 4G` FS (`74.55%` 4-Clean, `78.37%` Y, `0.0788` flk), and Stage-2 (`76.36%` 4-Clean).
   - `LocalCorrS8 + CompMemEnc` (`vid_vit5_s8_sprint_s8corr_128m`) lifted Stage-2 `448×768` to `76.54%` 4-Clean (`+0.18`), `74.02%` D, `80.49%` Y, `0.0777` flk, and achieved the first positive `mem_qual_gate = +0.0110`.
4. **Zero-Train-Cost Stacking & Sharp Lessons (`R20–R21`)**:
   - **Streaming H-Flip TTA (`--eval-tta-hflip`)** on R20 `#1` (`76.54%` 4-Clean): **`77.45%` 4-Clean (`+0.91`) / `75.07%` D (`flk=0.0724`) / `81.55%` Y (`93.8%`T!) / `77.44%` A1 / `75.72%` A2** (`5-ds*=74.19%`).
   - **Model Soup Rule**: Same-parent 5-Way Uniform Soup (`r14..r18`) adds free accuracy (`69.38%` 5-ds* at `0%` infer cost), whereas souping **separate from-scratch initializations** (`R19` + `R20 foureyes`) collapsed to **`9.40%` 5-ds*** (weight cosine `0.829` crosses a loss barrier) — **only soup checkpoints sharing a parent/trajectory!**
   - **Selection Bias Lesson**: DAVIS-only `best.ckpt` (`r20_foureyes`, step `1354`, `73.15%` D) scored `-0.42` below final on 5-ds*, motivating Wave-22's leak-free multi-dataset selection proxy.

| Rank / Category | Run ID | Arch | Budget / Tier | **4-Clean Mean** | **5-ds\*** | DAVIS-17 | MOSE-dev\* | YTVOS-19 | AL-v1 | AL-v2 | Flicker | VRAM | Throughput |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **ALL-TIME #1 RAW (4/4 Clean + Flk!)** | **`r21_stage2_448_ms8film_fv_champ_sprint_4g`** | `vid_vit5_s8_sprint_ms8film_128m` (`S2 448×768`) | 75m `4G` (`maxq_4g`) | **77.05%** | **73.75%\*** | **74.91%** | 60.53%\* | **80.53%** | **77.40%** | **75.37%** | **0.0653** | 56.9G | `7.18 c/s` |
| **#2 Overall (`77.45%` 4-Clean H-Flip TTA)** | `r20_stage2_448_s8corr_champ_sprint_4g` | `vid_vit5_s8_sprint_s8corr_128m` (`S2 448×768`) | 75m `4G` (`maxq_4g`) | **76.54%** | 73.32%\* | 74.02% | 60.45%\* | 80.49% | 76.52% | 75.13% | 0.0777 | 55.4G | `7.43 c/s` |
| **#3 Overall (`S2 PS4-MemV3`)** | `r19_stage2_448_ps4_memv3_champ_sprint_4g` | `vid_vit5_s8_sprint_ps4_memv3_128m` (`S2 448×768`) | 75m `4G` (`maxq_4g`) | **76.36%** | 72.94%\* | 73.79% | 59.26%\* | 80.09% | 76.68% | 74.89% | 0.0792 | 54.5G | `7.55 c/s` |
| **#4 Overall (`S2 MemIoU`)** | `r18_stage2_448_mose_ldist_sprint_memiou_4g` | `vid_vit5_s8_sprint_memiou_128m` (`S2 448×768`) | 75m `4G` (`maxq_4g`) | **76.11%** | 72.55%\* | 74.04% | 58.31%\* | 79.72% | 76.02% | 74.68% | 0.0837 | 54.0G | `7.64 c/s` |
| **#5 Overall (`Stage-2 448×768`)** | `r16_stage2_448_mose_champ_sprint_4g` | `vid_vit5_s8_sprint_discmf_128m` (`S2 448×768`) | 75m `4G` (`maxq_4g`) | **75.67%** | 72.09%\* | 73.69% | 57.73%\* | 79.27% | 75.36% | 74.39% | 0.0855 | 52.6G | `7.63 c/s` |
| **#6 Overall (`Stage-2 PS4 Clean`)** | `r20_stage2_448_ps4_clean_champ_sprint_4g` | `vid_vit5_s8_sprint_ps4_memv3_128m` (`S2 448×768`) | 75m `4G` (`maxq_4g`) | **75.43%** | 72.02%\* | 72.23% | 58.39%\* | 79.57% | 75.80% | 74.10% | 0.0843 | 54.6G | `7.37 c/s` |
| **#7 Overall (`Stage-3 512×896 H-G-H-A`)** | `r16_stage3_512_mose_champ_hgha_4g` | `vid_hgha_discmf_128m` (`Stage-3 512×896`) | 75m `4G` (`maxq_4g`) | **75.19%** | 71.55%\* | 71.66% | 57.00%\* | 79.21% | 75.61% | 74.30% | 0.0985 | 42.4G | `4.56 c/s` |
| **#1 From-Scratch 4-Clean (`80.0%`T D)** | `r17_champ_sprint_memiou_4g` | `vid_vit5_s8_sprint_memiou_128m` (`W17 Full`) | 90m `4G` (`maxq_4g`) | **74.83%** | 71.13%\* | **72.83%** | 56.34%\* | 77.61% | **75.17%** | **73.70%** | 0.0917 | 70.8G | **`12.14 c/s`** |
| **#1 From-Scratch YTVOS / Flicker** | `r19_champ_sprint_ps4_memv3_4g` | `vid_vit5_s8_sprint_ps4_memv3_128m` (`W19 Full`) | 90m `4G` (`maxq_4g`) | **74.55%** | 71.11%\* | 71.55% | 57.33%\* | **78.37%** | 74.76% | 73.54% | 0.0788 | 73.0G | `11.65 c/s` |
| **R21 From-Scratch `s8heavy`** | `r21_champ_s8heavy_sprint_4g` | `vid_vit5_s8heavy_sprint_128m` (`W21 s8heavy`) | 90m `4G` (`maxq_4g`) | 74.38% | 70.60%\* | 71.21% | 55.48%\* | 77.78% | 74.99% | 73.55% | 0.0897 | 80.9G | `10.68 c/s` |
| **#1 2G Overall (`Stage-2 + L_dist`)** | `r17_stage2_448_refhw_mose_ldist_ws` | `vid_vit5_s8_mfcorr16_128m` (`448×768 + L_dist`) | 45m `2G` (`ws_2g`) | **72.62%** | 68.61%\* | **70.66%** | 52.56%\* | **75.91%** | **72.02%** | **71.87%** | 0.0904 | 54.9G | `4.53 c/s` |
| **#1 45m 2G FS 4-Clean & DAVIS (`server_2g`)** | **`r21_ablate_s8heavy_sprint_2g`** | `vid_vit5_s8heavy_sprint_128m` (`W21 s8heavy`) | 45m `2G` (`server_2g`) | **71.38%** | 67.25%\* | **68.93%** | 50.74%\* | 74.55% | 71.40% | 70.63% | 0.0913 | 79.8G | `6.56 c/s` |
| **#2 45m 2G FS 4-Clean (`server_2g` Y/AL)** | `r19_vit5_s8_sprint_ps4_memv3_srv` | `vid_vit5_s8_sprint_ps4_memv3_128m` (`PS4-MemV3`) | 45m `2G` (`server_2g`) | **71.34%** | 67.34%\* | 67.32% | 51.32%\* | **75.23%** | **71.66%** | **71.15%** | 0.0847 | 72.0G | `7.11 c/s` |
| **Fastest/Leanest (`9.37 FPS` 1080p)** | `r11_vit5_wide_iso_ws` | `vid_vit5_hhha_wide_iso_128m` (`D=896 L=12`) | 45m `2G` (`ws_2g`) | 62.34% | 58.84%\* | 57.73% | 44.81%\* | 65.88% | 62.01% | 63.75% | 0.1115 | **49.9G** | **`9.49 c/s`** |

---

## 2. Verified Winning Recipe (Ready to Port Directly to 400M+)

### A. Architecture Stack (40 ~128M Architectures Tested — `src/models/` & `ARCHITECTURE_MATRIX.md`)
1. **`DiscMFBankCorr16` + `ObjPtrBank/ObjCrossAttn` + `MemQualityV2` + `QualityRankedFIFO` + `PS4x-GN` + `LocalCorrS8` + `CompMemEnc` (`src/models/{temporal_mem_attn,components}.py`)**:
   - **`AnchorCorrS16` + `MFBankCorr16` + `OnlineDiscriminativeMatcher`** (Diagonal Ridge-LDA + MIRAS-Yaad Huber fast weights at `s16`, `388 B/obj`) + **`ObjPtrBank (M=16) + ObjCrossAttn`** + non-negative **`MemQualityHeadV2`** (`pred_iou`, `pred_occ`, unit-L2 `disc_s16_feats`, leaky-ST non-negative `gate_pos >= 0` — positive in Stage-2 R20 `+0.0110` & R21 `+0.0071`!) + **`QualityRankedFIFO`** + **`PS4x-GN`** Edge-Aware PixelShuffle-4x Decoder + **`LocalCorrS8`** (`O(HW×25)` stride-8 `5×5` 4D correspondence, `+0.234 MB` shared `s8` state, `+0B`/extra obj) + **`CompMemEnc`** (competitor-aware `other_fg_mask = max_{j != k} p_j` memory encoder, `0B` extra state, `avg_pool2d`/`max_pool2d` Inductor-safe!).
2. **Core `SPRINT` Backbone (`vid_vit5_s8_sprint_s8corr_128m` `128.96M`, `7.27 FPS / 4.81 GB @ 1080p` & `vid_vit5_s8_sprint_ps4_memv3_128m` `128.93M`, `7.33 FPS @ 1080p`)**:
   - Native `s4+s8` HyenaND skips + 16-block `D=768` **`SPRINT 2H:2G:4A`** (`H_st - G_st - A_asym - A_asym × 4`) with Prompt-Pinned Asymmetric-KV (`-95 MB` bb state).
   - *(Wave-21 arch ablations: `vid_vit5_s8heavy_sprint_128m` `128.58M` won `#1 server_2g` 4-Clean `71.38%` & DAVIS `68.93%` at 45m 2G but trailed `-0.17` 4-Clean at 90m 4G; `vid_vit5_s8_sprint_ms8film_128m` `128.99M` was flat in 1-var & kept gates closed in Stage-2 → skip `ms8film`.)*

### B. Optimizer, Losses, `hexa_swa` & Progressive Resolution Ladder (`src/optim/{muon,ema}.py`, `src/losses/distill_loss.py`, `src/train_distill.py`)
1. **Standard Hybrid GPU Muon + Vectorized `_foreach_` `Cautious-AdamW`** (`muon_include_conv1x1: true`, `muon_precond: none`, `muon_nesterov_alpha: 1.0`); `muon_scale_mode: mup` (`d_ref=768`) on multi-width pyramids, `spectral` on uniform-width `ViT-5`.
2. **Wave-17 Multi-Task VOS Supervision (keep `hard_frame_mine_alpha=0.0` & `tversky_beta=0.50`!)**:
   - `--iou-head-weight 0.50 --occ-head-weight 0.25` + **`--distractor-margin-weight 0.20`** (decoupled `run_projectors` keeps `loss_dist > 0` post-teacher-drop!).
3. **2-Stage Progressive Resolution Ladder (`384×640 → 448×768`) with `0.00e+00` `ref_hw` Auto-Preservation & `--ema-mode hexa_swa`**:
   - **Stage-1 `384×640` `4G`** (`eff_bs=16`, `clip_len=8`): `mlr=2.2e-3, alr=6.0e-4, wd=0.01`, `stop=0.65`, `wsd_decay_frac=0.35`, `hexa_swa`.
   - **Stage-2 `448×768` Teacher-Anchored Polish** (`bs=2×2`, `static_graph=False`, `SAM-2.1 features_only`, `stop=0.50`, `iou=0.50, occ=0.25, L_dist=0.20`, `ref_hw=(384,640)` auto-preserved, `backbone_lr_scale=0.5`, `freeze_backbone_frac=0.0`, `wsd_decay_frac=0.40–0.45`, `--ema-mode hexa_swa` + `ema_soup_candidates`): iterated Stage-2 drove **`77.05%` 4-Clean / `74.91%` DAVIS / `80.53%` YTVOS / `77.40%` AL-v1 / `75.37%` AL-v2 / `0.0653` flicker**!
4. **Zero-Cost Post-Training Stacking**: **Same-Parent Model Soup** (`src/optim/model_soup.py`, `0%` extra infer cost — NEVER soup independent initializations!) + **Cross-Arch Ensemble** (`src/optim/ensemble_eval.py`) + **Streaming H-Flip TTA** (`--eval-tta-hflip`, `+0.91` 4-Clean on R20 `#1` → `77.45%` 4-Clean / `81.55%` Y!).

### C. Proven Augmentations & Distillation
- **`SAM-2.1 Large` `features_only=true` aspect-matched (`384×640` S1, `448×768` S2)** + `temporal_stride_mix: true` (`{1..4}`) + `tiny_zoom_prob: 0.20` + `empty_max_logit_weight: 0.30` + `scale_jitter_prob: 0.25` + `prompt_part_drop_prob: 0.10`. *(Do NOT use `--source-weights "mose:2.5"` without first applying a frame-hash deduplicated zero-leak MOSE train manifest!)*

---

## 3. Dead-Ends & Trade-Offs to Skip at 400M+

1. **Online `SAM-2.1 full_video` Mask-Logit KD @ `448×768` Stage-2** (`-0.22` 4-Clean / `-0.44` 5-ds*, all 5/5 down; running SAM-2.1 at `448×768` instead of native `1024×1024` degrades teacher mask logits!), **`MultiScaleLocalCorrS8(d=2) + TopDownSkipFiLM`** (flat `-0.15` 4-Clean in 1-var, gates stayed closed in Stage-2), **Weight Souping Independent From-Scratch Initializations** (collapsed to `9.40%` 5-ds*; only soup same-parent checkpoints!), **Tversky-Dice `beta=0.58` on Stage-2** (`-0.56` 5-ds* all 5/5 down; keep `0.50`), **Online Hard-Frame Mining (`hard_frame_mine_alpha > 0`)** (`-0.46` / `-1.51` 5-ds*), **`train_fifo_size=2` Spatial FIFO Truncation** (`-0.94` 5-ds*), **SAM-2.1 3-Mask WTA From Scratch** (`-0.70`), **20-Block `D=640` `SPRINT-Deep`** (`-0.50`), **Learned `pred_occ` `HMM-Bayes` Eval** (`-0.22`), **Stage-3 `512×896` `bs=1×4` on Isotropic `SPRINT`** (`-0.99`), **Multi-Scale Eval TTA (`"1.0,1.15"` / `"0.85,1.0"`)** (`-0.42`/`-0.51` D), **`clip_len=12` From-Scratch Stage-1** (`-2.35`), **Native 3D FFT Hyena**, **ConvStem / ResFormer / Multi-Tap FPN**, **Heavy `bnd=0.30 + tiny_boost=2.0`**, **Heavy `synth_occ=0.25`**, **Dual-Teacher DINOv2-L**, **Full-Video Logit KD (from scratch)**, **Early SWA (`0.65`)**, **Decoupled `mwd=0.005/awd=0.05`**, **`Turbo-AOL + MARS-α=0.50`**, **`RMSNorm2D` (keep `GroupNorm`!)**.

---

## 4. Essential Blackwell `sm_120` Systems Fixes

See `OPTIMIZATION_REPORT.md`, `src/train_distill.py`, `src/models/{st_blocks,temporal_mem_attn,components}.py`, and `src/optim/{ema,muon,eval_utils,model_soup,ensemble_eval}.py`:
1. **CUDA `13.2` / `13.4` ONLY (NEVER `13.5`)**; **Strictly `RMSNorm(..., use_quack=False)` everywhere**.
2. **TorchInductor `mode="area"` / `adaptive_max_pool2d` Bogus Stride Fix**: Replace shared `C=1` `F.interpolate(..., mode="area")` + `adaptive_max_pool2d` with exact zero-pad + `avg_pool2d(16,16)`/`max_pool2d(16,16)` — eliminates deterministic `CUDA_ERROR_ILLEGAL_ADDRESS` on compiled MOSE `480×854 K=20`!
3. **Exact `0.00e+00` `ref_hw`/`window_t` Auto-Preservation & Persistence (in `best.ckpt`, `last.ckpt`, & `ema_soup_candidates/*.ckpt`)** across resolution stages & frozen Self-KD.
4. **Decoupled `run_projectors` vs `return_features` (`DistillTrainWrapper.forward`)**: Keeps `feat_16` available for `loss_dist` post-`teacher_stop_frac` and under `--teacher none` while zero-touching projectors cleanly for `DDP(static_graph=True)`.
5. **Blackwell `sm_120` Non-Contiguous `bf16` Strided `aten.bmm` cuBLAS Fix**: `.contiguous()` on operands before `bmm`/SDPA/GEMMs — verified `0` cuBLAS faults across all `60/60` compiled `corr16`–`ms8film`/`s8heavy` runs!
6. **Aliased Submodule EMA Reload & Warm-Start Reconcile**: verified exact `0.00e+00` diff across `570–919` pairs on all `110/110` live R12–R21 checkpoints (plus `18/18` R21 `ema_soup_candidates`)!
7. **Vectorized `_foreach_` `Cautious-AdamW`**, **Regional `.forward_clip` Compile**, **`subq_ops_auto` HyenaND FFT**, **`hexa_swa` + `--save-ema-soup-candidates`**, **OOM-Proof Streaming H-Flip/Multi-Scale TTA (`eval_utils.py`) & Cross-Arch Ensemble (`ensemble_eval.py`)**, **`_preserve_training_caches(model)`**, **DDP `static_graph=True` ONLY when `grad_accum == 1`**, and **Strictly `/home`-Only Storage & Per-Rank Caches**.

---

## 5. Directory Map

- `src/models/` — All **40** ~128M video-native architectures (`distill_vos_models.py`, `video_backbones.py`, `st_blocks.py`, `temporal_mem_attn.py` incl. `AnchorCorrS16`, `IterCorr2Pass`, `MFBankCorr16`, `DiscMFBankCorr16`, `UncIterCorr2Pass`, `ObjPtrBank`, `ObjCrossAttn`, `MemQualityHead`, `MemQualityHeadV2`, `QualityRankedFIFO`, `MultiMask`, `LocalCorrS8`, `MultiScaleLocalCorrS8`, & `CompAwareMaskValueEncoder`, `components.py` incl. `PS4x-GN`, `PS4xS8Corr`, & `TopDownSkipFiLM`, `base_vos.py`) + benchmarks (`bench_models*.json` incl. `bench_models_wave21.json`).
- `src/optim/` — Hybrid GPU `Muon` (`muon.py` incl. `--backbone-lr-scale` / `--new-module-lr-mult`), `MultiEMA` + `hexa_swa` (`ema.py`), GPU `F.conv2d` evaluator + learned-occ `HMM-Bayes` + `decode_hflip_tta_streaming` / `decode_multiscale_tta_streaming` (`eval_utils.py`), Weight-Space `Model Soup` (`model_soup.py` incl. `--from-run-dir`), Cross-Arch Streaming Ensemble (`ensemble_eval.py`), stack/Wave-12–21 tests (`test_wave21_distill.py`).
- `src/losses/` — Multi-scale `s8+s16` Feature KD + Temporal-Delta + Affinity + Empty-Frame Calibration + Pass-1 Uncertainty Aux Loss + Wave-17 `pred_iou`/`pred_occ`/`L_dist` + Wave-18 Multi-Mask WTA + Wave-19 Dual-Champion Cross-Arch Ensemble Self-KD / HFM + Wave-20 Cosine Teacher Taper / Tversky-Dice + Hard GT VOS loss (`distill_loss.py`).
- `src/teacher/` — Online `SAM-2.1 Large` (`384×640`, `448×768`, `512×896`) & `DINOv2-Large` wrappers (`teacher_wrapper.py`).
- `src/data/` — Video clip dataset (`vos_dataset.py` incl. `--source-weights`, `temporal_stride_mix`, `tiny_zoom_prob`, `scale_jitter_prob`, `prompt_part_drop_prob`, `synth_occlusion_prob`, `lookalike_paste_prob`), tar reader, AutoLabel pipelines.
- `src/train_distill.py` — Full wall-clock DDP distillation, Dual-Champion Cross-Arch Self-KD, Differential LR (`--backbone-lr-scale` / `--new-module-lr-mult`), `--save-ema-soup-candidates`, & Stage-2/Stage-3 progressive high-res warm-start trainer.
- `configs/` — `base_distill.yaml` + all **40** per-architecture configs.
- `orchestrator/` — 6-host/16-GPU slot launcher (`launch_distill.py`), env builder (`env_distill.py`), auto-reporter (`report_distill.py`), and all wave manifests (`wave_r1.yaml` – `wave_r21.yaml`).
- `tests/` — Full GPU architecture & streaming parity suite (`test_models_128m.py`).
- `reports/` — Auto-generated **148-run** leaderboard (`DISTILL_REPORT.md`, 40/40 archs Sec-3), cumulative R1–R21 research log (`RESEARCH_LOG.md`), full 100%-frame train/val/test forensic audit (`LEAKAGE_AUDIT_REPORT.md`), and the complete `2,474`-clip MOSE/MOSEv2 duplicate-cluster map (`mose_duplicate_clusters.json`, `1,398` unique components) for B300/GB300 peer deduplication.
- Top-level technical reports: `ARCHITECTURE_MATRIX.md`, `OPTIMIZATION_REPORT.md`, `TEACHER_REPORT.md`, `AUTOLABEL_DATA.md`.
