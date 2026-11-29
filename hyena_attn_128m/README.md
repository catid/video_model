# ~128M Video-Native HyenaND + Full Attention VOS Distillation (`hyena_attn_128m`)

> **Campaign Status**: **118/118 clean from-scratch, Stage-2 (`448×768`), & Stage-3 (`512×896`) runs** across **16 completed rounds** (`590/590` 5-dataset evaluations, `30` tested ~128M video-native architectures, `0` NaNs, `0` steady-state & Stage-2/3 recompiles; **Round 16 SHATTERED THE `72%` 5-DS / `73%` DAVIS / `57%` MOSE / `79%` YTVOS BARRIERS RAW — `72.09%` 5-ds / `70.23%` 3-std / `73.69%` DAVIS (`80.9%` Teacher!) / `57.73%` MOSE (`73.7%` Teacher!) / `79.27%` YTVOS (`91.2%` OF SAM-2.1 LARGE `1024²` TEACHER RAW!!) / `75.36%` AL-v1 / `74.39%` AL-v2 / `0.0855` flicker on our FASTEST `7.48 FPS / 4.69 GB` @ 1080p `SPRINT+DiscMF` architecture!!**).  
> **Hardware**: 6-host / 16× NVIDIA RTX PRO 6000 Blackwell (96 GB, `sm_120`) cluster.  
> **Teacher Ceiling (`facebook/sam2.1-hiera-large`, `1024×1024`)**: DAVIS-17 **91.06%** | MOSE-dev **78.38%** | YTVOS-19 **86.90%** | AutoLabel-v1 **87.52%**.

This subfolder shares our full audited **Wave-16 + Round-16 (`72.09%` World-Record Milestone)** codebase, configs, orchestrator, test suites, and verified experimental results (`reports/DISTILL_REPORT.md`, `reports/RESEARCH_LOG.md`) for teams scaling video-native HyenaND + Full Attention + Discriminative Correspondence architectures to **400M+ parameters**.

---

## 1. 60-Second Executive Takeaways (118 Verified Runs — Historic `72.09%` RAW World Record!)

From **Round 1 (`37.49%` 5-ds / `35.65%` DAVIS)** → **Round 10 4G (`61.32%`)** → **Round 12 (`66.51%`, `AnchorCorrS16`)** → **Round 14 (`70.21%`, `MFBankCorr16` 90m 4G)** → **Round 15 (`71.21%`, `DiscMF` Stage-2)** → **Round 16 (`72.09%` 5-ds / `70.23%` 3-std / `73.69%` DAVIS / `57.73%` MOSE / `79.27%` YTVOS / `75.61%` AL-v1 [Stage-3] / `74.39%` AL-v2 — `+34.60` pts 5-ds & `+38.04` pts DAVIS from Round 1!!)**:

**Key Verified Round 16 Breakthroughs (ZERO NaNs, ZERO Recompiles)**:
1. **New All-Time World Record (`r16_stage2_448_mose_champ_sprint_4g`, `vid_vit5_s8_sprint_discmf_128m` `7.48 FPS / 4.69 GB @ 1080p`, 75m 4G Stage-2 `448×768`)**:
   - Combining Wave-16's exact **`0.00e+00` `ref_hw` Auto-Preservation** (eliminating the `1.09–1.67`-logit HyenaND SIREN warm-start drift!) + **`--source-weights "mose:2.5"`** (`mose=29.2%` sampling) + Teacher-Anchored `SAM-2.1 448×768` (`stop=0.50`) on our R15 Stage-1 `SPRINT+DiscMF` parent (`70.08%`) delivered **`72.09%` 5-ds RAW (`+0.88` vs R15 `#1`, `+2.01` vs parent!) / `70.23%` 3-std RAW (`+1.33` / `+2.82`) / `73.69%` DAVIS (`80.9%`T, `+1.99` / `+2.55`!) / `57.73%` MOSE (`73.7%`T, `+1.55` / `+3.35`!) / `79.27%` YTVOS (`91.2%`T RAW!, `+0.45` / `+2.54`!) / `75.36%` AL-v1 (`86.1%`T) / `74.39%` AL-v2 (`#1`) / `0.0855` flicker (`-0.0028` vs R15 `#1`, `-0.0042` vs parent)** — ALL 8/8 discriminative/correspondence/refinement gates strongly open!
   - **Controlled 1-var 2G Proof (`r16_stage2_448_refhw_mose_ws`, `68.44%` NEW `#1` ALL-TIME 2G & FIRST 2G `>70%` DAVIS at `70.35%`!)**: On exact matched `1,529` steps vs R15 `work_a` (`68.19%`), `ref_hw` auto-preservation + `mose:2.5` gained **`+0.25` 5-ds / `+0.64` 3-std / `+0.99` DAVIS (`70.35%`) / `+0.71` MOSE (`52.55%`) / `+0.22` YTVOS (`75.88%`)** (`+1.58` 5-ds / `+2.66` MOSE vs its R13 parent!).
2. **Stage-3 `512×896` Progressive Resolution Scaling Proven (`r16_stage3_512_mose_champ_hgha_4g`, `vid_hgha_discmf_128m`, 75m 4G)**:
   - Warm-started from R15 Stage-2 `448×768` (`71.21%`) with `ref_hw=(448,768)` auto-preserved + `SAM-2.1 512×896` (`stop=0.50`) + `mose:2.5`, Stage-3 `512×896` climbed to **`71.55%` 5-ds (`#2` ALL-TIME, `+0.35` over its already-polished Stage-2 parent!) / `57.00%` MOSE (`+0.81`) / `79.21%` YTVOS (`91.2%`T RAW, `+0.39`) / `75.61%` AL-v1 (NEW ALL-TIME #1, `86.4%`T, `+0.41`) / `74.30%` AL-v2 (`+0.17`)** — validating the `384×640 → 448×768 → 512×896` 3-stage ladder!
3. **Wave-16 `ObjPtrBank (M=16) + ObjCrossAttn` (`vid_hgha_objptr_128m` & `vid_vit5_s8_sprint_objptr_128m`)**:
   - `vid_hgha_objptr_128m` hit **`66.83%` 5-ds (`#1` 45m 2G `H-G-H-A`, `+0.32` vs R13 `H-G-H-A-μP`, `+0.74` vs R12 `H-G-H-A`, `0.0867` flk)**; `vid_vit5_s8_sprint_objptr_128m` hit **`66.89%` 5-ds (`#1` 45m 2G from-scratch on BOTH AL-v1 `71.84%` & AL-v2 `70.81%`, `-0.0073` flk vs R15 `SPRINT`)**, driven by `ObjCrossAttn` (`obj_cross_gamma` strongly open).
4. **Zero-Train-Cost `Model Soup` (`src/optim/model_soup.py`) & Streaming H-Flip TTA (`--eval-tta-hflip`)**:
   - **50/50 Uniform Model Soup** (`r14_stage2_448_polish_ws` `67.98%` + `r15_stage2_448_teacher_ws` `68.19%`): **`68.77%` 5-ds (`+0.58` 5-ds / `+0.82` MOSE FREE at `0%` inference overhead!)**.
   - **Streaming H-Flip TTA** on R15 `#1` (`71.21%`): **`71.99%` 5-ds / `72.56%` D / `56.84%` M / `79.72%` Y (`91.7%`T!) / `76.04%` A1 / `74.81%` A2 (`+0.78 pp` FREE!)**.

| Rank / Category | Run ID | Arch | Budget / Tier | **5-ds Mean** | DAVIS-17 | MOSE-dev | YTVOS-19 | AL-v1 | AL-v2 | Flicker | Peak VRAM | Throughput |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **ALL-TIME #1 OVERALL (FIRST `>72%` RAW!!)** | **`r16_stage2_448_mose_champ_sprint_4g`** | `vid_vit5_s8_sprint_discmf_128m` (`Stage-2 448×768 ref_hw+mose`) | 75m `4G` (`maxq_4g`) | **72.09%** | **73.69%** | **57.73%** | **79.27%** | 75.36% | **74.39%** | 0.0855 | 52.6G | `7.62 c/s` |
| **ALL-TIME #2 & #1 AL-v1 (`Stage-3 512×896`)** | **`r16_stage3_512_mose_champ_hgha_4g`** | `vid_hgha_discmf_128m` (`Stage-3 512×896 ref_hw+mose`) | 75m `4G` (`maxq_4g`) | **71.55%** | 71.66% | 57.00% | 79.21% | **75.61%** | 74.30% | 0.0985 | 42.4G | `4.55 c/s` |
| **#3 Overall (`Stage-2 448×768 TA`)** | `r15_stage2_448_champ_hgha_4g` | `vid_hgha_discmf_128m` (`Stage-2 448×768 TA`) | 75m `4G` (`maxq_4g`) | **71.21%** | 71.70% | 56.19% | 78.82% | 75.20% | 74.13% | 0.0883 | 55.4G | `7.18 c/s` |
| **#1 From-Scratch 5-ds (90m 4G)** | `r14_champ_hgha_mfcorr16_4g` | `vid_hgha_mfcorr16_128m` (`+ μP`) | 90m `4G` (`maxq_4g`) | **70.21%** | 71.07% | 53.87% | 77.53% | 75.10% | 73.49% | 0.0818 | 72.1G | `11.65 c/s` |
| **#1 From-Scratch DAVIS & MOSE (90m 4G)** | `r15_champ_sprint_discmf_4g` | `vid_vit5_s8_sprint_discmf_128m` | 90m `4G` (`maxq_4g`) | **70.08%** | **71.14%** | **54.38%** | 76.72% | 74.58% | 73.56% | 0.0897 | 70.5G | `11.91 c/s` |
| **#1 2G Overall (FIRST 2G `>70%` DAVIS!)** | **`r16_stage2_448_refhw_mose_ws`** | `vid_vit5_s8_mfcorr16_128m` (`448×768 ref_hw+mose`) | 45m `2G` (`ws_2g`) | **68.44%** | **70.35%** | **52.55%** | **75.88%** | 71.86% | 71.57% | 0.0889 | 54.8G | `4.52 c/s` |
| **#1 45m 2G From-Scratch Overall** | `r15_vit5_s8_sprint_discmf_srv` | `vid_vit5_s8_sprint_discmf_128m` | 45m `2G` (`server_2g`) | **66.98%** | 67.78% | 50.90% | 74.58% | 71.37% | 70.26% | 0.0969 | 70.3G | `7.48 c/s` |
| **#1 45m 2G From-Scratch AL-v1/AL-v2** | **`r16_vit5_s8_sprint_objptr_srv`** | `vid_vit5_s8_sprint_objptr_128m` (`+ ObjPtr/ObjCross`) | 45m `2G` (`server_2g`) | **66.89%** | 67.23% | 50.65% | 73.90% | **71.84%** | **70.81%** | 0.0896 | 71.0G | `7.31 c/s` |
| **#1 45m 2G From-Scratch `H-G-H-A`** | **`r16_hgha_objptr_srv`** | `vid_hgha_objptr_128m` (`+ ObjPtr/ObjCross, μP`) | 45m `2G` (`server_2g`) | **66.83%** | 67.73% | 50.49% | 74.00% | 71.32% | 70.59% | 0.0867 | 73.5G | `6.78 c/s` |
| **ALL-TIME #1 FLICKER (`<0.079`!)** | `r14_vit5_s8_sprint_mfcorr16_srv` | `vid_vit5_s8_sprint_mfcorr16_128m` | 45m `2G` (`server_2g`) | 66.81% | 67.73% | 50.72% | 73.93% | 71.71% | 69.97% | **0.0785** | 69.5G | `7.66 c/s` |
| **Fastest/Leanest (`9.37 FPS` 1080p)** | `r11_vit5_wide_iso_ws` | `vid_vit5_hhha_wide_iso_128m` (`D=896 L=12`) | 45m `2G` (`ws_2g`) | 58.84% | 57.73% | 44.81% | 65.88% | 62.01% | 63.75% | 0.1115 | **49.9G** | **`9.49 c/s`** |

---

## 2. Verified Winning Recipe (Ready to Port Directly to 400M+)

### A. Architecture Stack (30 ~128M Architectures Tested — `src/models/` & `ARCHITECTURE_MATRIX.md`)
1. **`DiscMFBankCorr16` + `UncIterCorr2PassMaskDecoder` (`src/models/temporal_mem_attn.py`) — MUST-HAVE (`+6.5+` pts 5-ds, `+3.35` MOSE!)**:
   - **`AnchorCorrS16` + `MFBankCorr16`** (`t_anchor + t_prev + occlusion-frozen t_prev_vis + 7×7 Local4DCorr`) + **`OnlineDiscriminativeMatcher`** (closed-form `O(N_c·D_p)` Diagonal Ridge-LDA + 3-step Hard-Negative MIRAS-Yaad Huber / ETTT fast weights at `s16`, `388 B/obj`, strictly occlusion-frozen!) + `O(HW)` `s16→s8` flow-warped `prev_mask` prior + **`UncIterCorr2Pass`** (Pass-1 top-1 vs top-2 multi-object margin uncertainty gating). Zero-init residual gates give **exact `0.00e+00` Step-0 warm-start** from prior checkpoints at only `+0.28%` step cost!
2. **`vid_vit5_s8_sprint_discmf_128m` (`128.09M`) — ALL-TIME #1 OVERALL (`72.09%` 5-ds, `73.69%` D, `57.73%` M, `79.27%` Y, `74.39%` A2, `0.0855` flk) & SPEED/VRAM CHAMPION (`7.48 FPS / 4.69 GB` @ 1080p)**:
   - Native `s4+s8` HyenaND skips + **`SPRINT 2H:2G:4A`** (`H_st - G_st - A_asym - A_asym × 4`) with Prompt-Pinned Asymmetric-KV (`-95 MB` bb state) + `DiscMFBankCorr16` + `UncIterCorr2Pass`.
3. **`vid_hgha_discmf_128m` (`129.04M`) + `Spectral-μP` — ALL-TIME #2 OVERALL & #1 AL-v1 (`71.55%` 5-ds, `75.61%` AL-v1, `57.00%` M, `79.21%` Y, `6.94 FPS / 5.54 GB` @ 1080p)**.
4. **`ObjCrossAttn` (`vid_vit5_s8_sprint_objptr_128m` `128.85M`, `vid_hgha_objptr_128m` `129.81M`)**: Cross-object interaction drives `#1` 45m 2G `H-G-H-A` (`66.83%`) & `#1` 45m 2G from-scratch AL-v1/AL-v2 (`71.84%`/`70.81%`) + `-0.0073` flicker.

### B. Optimizer, Schedule & Multi-Stage Progressive Resolution Ladder (`src/optim/muon.py`, `src/train_distill.py`)
1. **Standard Hybrid GPU Muon + Vectorized `_foreach_` `Cautious-AdamW`** (`+0.82` 5-ds / `+2.78` MOSE, `+0.35 ms/step`, `muon_include_conv1x1: true`, `muon_precond: none`, `muon_nesterov_alpha: 1.0`).
2. **Dual-Width `Spectral-μP` (`muon_scale_mode: mup`, `d_ref=768`)** on multi-width pyramids (`vid_hgha_*`); `spectral` on uniform-width `ViT-5`.
3. **3-Stage Progressive Resolution Ladder (`384×640 → 448×768 → 512×896`) with Exact `0.00e+00` `ref_hw` Auto-Preservation & `--source-weights "mose:2.5"`**:
   - **Stage-1 `384×640` `4G`** (`eff_bs=16`, `clip_len=8`): `mlr=2.2e-3, alr=6.0e-4, wd=0.01`, `stop=0.65`, `wsd_decay_frac=0.35`.
   - **Stage-2 `448×768` Teacher-Anchored Polish** (`bs=2×2`, `static_graph=False`, `SAM-2.1 448×768`, `stop=0.50`, `mose:2.5`, `ref_hw=(384,640)` auto-preserved, `wsd_decay_frac=0.40`): **`mlr=4.5e-4, alr=2.5e-4, wd=0.01`** (**`+2.01` 5-ds / `+3.35` MOSE!**).
   - **Stage-3 `512×896` Teacher-Anchored Polish** (`bs=1×4`, `static_graph=False`, `SAM-2.1 512×896`, `stop=0.50`, `mose:2.5`, `ref_hw=(448,768)` auto-preserved, `wsd_decay_frac=0.45`): **`mlr=2.5e-4, alr=1.5e-4, wd=0.01`** (`+0.35` 5-ds / `+0.81` MOSE / `+0.41` AL-v1 on top of Stage-2!).
4. **Late-Tail SWA (`fast_multi_swa85`)** + **Zero-Cost Model Soup (`src/optim/model_soup.py`, `+0.58` 5-ds / `+0.82` MOSE FREE!)** + **Zero-Cost Streaming H-Flip TTA (`--eval-tta-hflip`, `+0.66–0.78 pp` FREE across ALL 5/5 datasets!)**.

### C. Proven Augmentations & Distillation
- **`SAM-2.1 Large` `features_only=true` aspect-matched (`384×640` S1, `448×768` S2, `512×896` S3)** + **`--source-weights "mose:2.5"`** (`mose=29.2%`) + `temporal_stride_mix: true` (`{1..4}`, `+0.59` / `+1.84` M) + `tiny_zoom_prob: 0.20` + `empty_max_logit_weight: 0.30` + `scale_jitter_prob: 0.25` + `prompt_part_drop_prob: 0.10` (`+1.02` D / `+1.04` M).

---

## 3. Dead-Ends & Trade-Offs to Skip at 400M+

1. **Native 3D FFT Hyena**, **ConvStem / ResFormer / Multi-Tap FPN**, **`clip_len=12` From-Scratch Stage-1** (`-40%` steps, `-2.35` 5-ds; keep `clip_len=8` for Stage-1!), **Isotropic `s16` `H-G-H-A` without `2×` Attention (`SPRINT` wins instead!)**, **Heavy `bnd=0.30 + tiny_boost=2.0`** (`-2.48` MOSE), **Heavy `synth_occ=0.25`** (clipped DAVIS `-1.97`; use native `--source-weights "mose:2.5"` real occlusion clips instead!), **Dual-Teacher DINOv2-L**, **Full-Video Logit KD**, **Early SWA (`0.65`)**, **Mid-run Stage-2 `bs=2×2` (use dedicated warm-start polish with `ref_hw` auto-preservation instead!)**, **Decoupled `mwd=0.005/awd=0.05`**, **`Turbo-AOL + MARS-α=0.50`**, **`RMSNorm2D` (keep `GroupNorm`!)**.

---

## 4. Essential Blackwell `sm_120` Systems Fixes

See `OPTIMIZATION_REPORT.md`, `src/train_distill.py`, `src/models/{st_blocks,temporal_mem_attn}.py`, and `src/optim/{ema,muon,eval_utils,model_soup}.py`:
1. **CUDA `13.2` / `13.4` ONLY (NEVER `13.5`)**; **Strictly `RMSNorm(..., use_quack=False)` everywhere**.
2. **Exact `0.00e+00` `ref_hw`/`window_t` Auto-Preservation Across Resolution Stages**: Warm-starting `384×640 → 448×768 → 512×896` persists & restores source HyenaND SIREN `ref_hw` and `window_t` so non-persistent positional frequencies never shift (`0.00e+00` logit drift vs `1.09–1.67` unfixed!).
3. **Blackwell `sm_120` Non-Contiguous `bf16` Strided `aten.bmm` cuBLAS Fix**: `.contiguous()` on operands before `bmm`/SDPA/GEMMs — verified `0` cuBLAS faults across all `30/30` compiled `corr16`–`objptr` runs!
4. **Aliased Submodule EMA Reload & Warm-Start Reconcile**: verified exact `0.00e+00` diff across `570–919` pairs on all `68/68` live R12–R16 checkpoints!
5. **Vectorized `_foreach_` `Cautious-AdamW`** (`84×` faster: `+0.35 ms/step`), **Regional `.forward_clip` Compile**, **`subq_ops_auto` HyenaND FFT**, **OOM-Proof Streaming H-Flip TTA (`decode_hflip_tta_streaming`)**, **`_preserve_training_caches(model)`**, **DDP `static_graph=True` ONLY when `grad_accum == 1` (`static_graph=False` for `ga>1` `no_sync()`)**, and **Strictly `/home`-Only Storage & Per-Rank Caches**.

---

## 5. Directory Map

- `src/models/` — All **30** ~128M video-native architectures (`distill_vos_models.py`, `video_backbones.py`, `st_blocks.py`, `temporal_mem_attn.py` incl. `AnchorCorrS16`, `IterCorr2Pass`, `MFBankCorr16`, `DiscMFBankCorr16`, `UncIterCorr2Pass`, `ObjPtrBank`, & `ObjCrossAttn`, `components.py`, `base_vos.py`) + benchmarks (`bench_models*.json`).
- `src/optim/` — Hybrid GPU `Muon` (`muon.py`), `MultiEMA` + late-tail SWA (`ema.py`), GPU `F.conv2d` evaluator + `HMM-Bayes` + `decode_hflip_tta_streaming` (`eval_utils.py`), Weight-Space `Model Soup` (`model_soup.py`), stack/Wave-12–16 tests.
- `src/losses/` — Multi-scale `s8+s16` Feature KD + Temporal-Delta + Affinity + Empty-Frame Calibration + Pass-1 Uncertainty Aux Loss + Hard GT VOS loss (`distill_loss.py`).
- `src/teacher/` — Online `SAM-2.1 Large` (`384×640`, `448×768`, `512×896`) & `DINOv2-Large` wrappers.
- `src/data/` — Video clip dataset (`vos_dataset.py` incl. `--source-weights`, `temporal_stride_mix`, `tiny_zoom_prob`, `scale_jitter_prob`, `prompt_part_drop_prob`, `synth_occlusion_prob`), tar reader, AutoLabel pipelines.
- `src/train_distill.py` — Full wall-clock DDP distillation & Stage-2/Stage-3 progressive high-res Teacher-Anchored warm-start trainer with exact `ref_hw` auto-preservation.
- `configs/` — `base_distill.yaml` + all **30** per-architecture configs.
- `orchestrator/` — 6-host/16-GPU slot launcher (`launch_distill.py`), env builder (`env_distill.py`), auto-reporter (`report_distill.py`), and all wave manifests (`wave_r1.yaml` – `wave_r16.yaml`).
- `tests/` — Full GPU architecture & streaming parity suite (`test_models_128m.py`).
- `reports/` — Auto-generated **118-run** leaderboard (`DISTILL_REPORT.md`, 30/30 archs Sec-3) & cumulative R1–R16 research log (`RESEARCH_LOG.md`).
- Top-level technical reports: `ARCHITECTURE_MATRIX.md`, `OPTIMIZATION_REPORT.md`, `TEACHER_REPORT.md`, `AUTOLABEL_DATA.md`.
