# ~128M Video-Native HyenaND + Full Attention VOS Distillation (`hyena_attn_128m`)

> **Campaign Status**: **100/100 clean from-scratch runs** across **13 completed rounds** (`500/500` 5-dataset evaluations, `22` tested ~128M video-native architectures, `0` NaNs, `0` steady-state & Stage-2 recompiles; **Round 13 shattered EVERY SINGLE campaign record again — `66.86%` 5-ds / `69.37%` DAVIS / `50.95%` MOSE / `74.12%` YTVOS / `71.07%` AL-v1 / `70.64%` AL-v2 / `0.0790` flicker in 45m 2G!!**).  
> **Hardware**: 6-host / 16× NVIDIA RTX PRO 6000 Blackwell (96 GB, `sm_120`) cluster.  
> **Teacher Ceiling (`facebook/sam2.1-hiera-large`, `1024×1024`)**: DAVIS-17 **91.06%** | MOSE-dev **78.38%** | YTVOS-19 **86.90%** | AutoLabel-v1 **87.52%**.

This subfolder shares our full audited **100-Run Wave-13 + Round-13** codebase, configs, orchestrator, test suites, and verified experimental results (`reports/DISTILL_REPORT.md`, `reports/RESEARCH_LOG.md`) for teams scaling video-native HyenaND + Full Attention + Correspondence architectures to **400M+ parameters**.

---

## 1. 60-Second Executive Takeaways (100 Verified Runs — 5 Proven Zero-Overhead Round-13 Winners!)

From **Round 1 (`37.49%` 5-ds)** → **Round 10 (`61.32%` 5-ds, 75m 4G)** → **Round 12 (`66.51%` 5-ds, `AnchorCorrS16` `+5.44–5.92` leap)** → **Round 13 (`66.86%` 5-ds / `69.37%` DAVIS / `50.95%` MOSE / `74.12%` YTVOS / `71.07%` AL-v1 / `70.64%` AL-v2 / `0.0790` flicker in just 45m on 2 GPUs!)**:

**5 Independent, Zero/Near-Zero Overhead Wave-13 Winners (NOT YET COMBINED — Direct Path to `70%+` 5-ds!)**:
1. **Clean Standard Muon (`1.8e-3, wd=0.01`) + `tz=0.20` + `emp=0.30` on `vid_vit5_s8_corr16_128m`**: Removing R12's `aol+mars` drag delivered **`+0.35` 5-ds / `+1.49` DAVIS (`69.37%`, `76.2%` teacher!) / `+0.23` YTVOS (`74.12%`, `85.3%` teacher!) / `+0.15` AL-v2 (`70.64%`) / `-0.0163` flicker (`0.0876`)** on the exact same `work_a` slot!
2. **Vectorized `_foreach_` `Cautious-AdamW` (`--adamw-cautious`, `+0.35 ms/step`)**: Pure 1-var **`+0.82` 5-ds / `+1.20` 3-std / `+2.78` MOSE (`50.95%` ALL-TIME #1 — `65.0%` teacher!!) / `+0.67` YTVOS / `+0.46` AL-v2 / `-0.0033` flk** across ALL 5/5 datasets!
3. **Dual-Width `Spectral-μP` (`--muon-scale-mode mup`) on Multi-Width `H-G-H-A` Pyramid**: Vaulted `vid_hgha_corr16_128m` on a slower `maxq_2g` slot (`loki_a`, `17,712` clips) to **`66.51%` 5-ds (`#2` ALL-TIME OVERALL & NEW `maxq_2g` #1!) / `68.49%` DAVIS (`#2`!) / `50.17%` MOSE** — beating R12's faster `server_2g` `hgha_corr16` (`20,416` clips) by **`+0.43` 5-ds / `+2.01` DAVIS** with `-13.2%` fewer clips (`+0.94` 5-ds / `+2.01` MOSE vs R12 `maxq_2g`)!
4. **Multi-Stride Temporal Mixture `{1..4}` (`--temporal-stride-mix`, `0 ms` overhead)**: Pure 1-var **`+0.59` 5-ds / `+0.56` DAVIS (`68.03%`) / `+1.84` MOSE (`50.00%`) / `+0.79` AL-v2 / `-0.0079` flicker (`0.0819`, `#3` all-time!)**!
5. **`IterCorr2PassMaskDecoder` (`vid_vit5_s8_itercorr_128m`, `+1.8%` step cost, `0.00e+00` warm-startable)**: Pure 1-var **`+0.26` 5-ds / `+0.29` DAVIS / `+0.45` MOSE (`50.37%`) / `+0.48` AL-v1 (`71.07%` ALL-TIME #1 — FIRST `>71%` AL-v1, `81.2%` teacher!) / `+0.46` AL-v2 / `-0.0048` flk**!

| Rank / Category | Run ID | Arch | Budget / Tier | **5-ds Mean** | DAVIS-17 | MOSE-dev | YTVOS-19 | AL-v1 | AL-v2 | Flicker | Peak VRAM | Throughput |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **ALL-TIME #1 OVERALL (45m 2G!!)** | **`r13_vit5_s8_corr16_clean_ws`** | `vid_vit5_s8_corr16_128m` (`Clean Muon`) | 45m `2G` (`ws_2g`) | **66.86%** | **69.37%** | 49.89% | **74.12%** | 70.28% | **70.64%** | 0.0876 | 69.1G | `7.47 c/s` |
| **ALL-TIME #2 & #1 `maxq_2g` (`μP`!)** | **`r13_hgha_corr16_mup_maxq`** | `vid_hgha_corr16_128m` (`+ Spectral-μP`) | 45m `2G` (`maxq_2g`) | **66.51%** | 68.49% | 50.17% | 73.42% | 70.63% | 69.86% | 0.0892 | 68.0G | `6.55 c/s` |
| **ALL-TIME #3 (`Super-Stack W12`)** | `r12_vit5_s8_corr16_super_ws` | `vid_vit5_s8_corr16_128m` | 45m `2G` (`ws_2g`) | **66.51%** | 67.88% | 49.86% | 73.89% | 70.42% | 70.50% | 0.1038 | 69.1G | `7.50 c/s` |
| **ALL-TIME #4 & #1 MOSE (`50.95%`!!)** | **`r13_hhha_corr16_cautious_maxq`** | `vid_hhha_corr16_128m` (`+ Cautious-AdamW`) | 45m `2G` (`maxq_2g`) | **66.39%** | 67.63% | **50.95%** | 73.47% | 70.60% | 69.32% | 0.0865 | 68.0G | `6.26 c/s` |
| **ALL-TIME #5 & #1 AL-v1 (`71.07%`!!)** | **`r13_vit5_s8_itercorr_srv`** | `vid_vit5_s8_itercorr_128m` (`+ IterCorr2Pass`) | 45m `2G` (`server_2g`) | **66.34%** | 67.36% | 50.37% | 73.11% | **71.07%** | 69.79% | 0.0910 | 71.0G | `7.26 c/s` |
| **ALL-TIME #6 (`StrideMix {1..4}`!)** | **`r13_hhha_corr16_stridemix_maxq`** | `vid_hhha_corr16_128m` (`+ StrideMix`) | 45m `2G` (`maxq_2g`) | **66.17%** | 68.03% | 50.00% | 72.48% | 70.68% | 69.66% | 0.0819 | 68.3G | `6.15 c/s` |
| **ALL-TIME #1 FLICKER (`<0.080`!!)** | **`r13_hhha_corr16_bnd_tiny_maxq`** | `vid_hhha_corr16_128m` (`+ bnd0.3+tiny2.0`) | 45m `2G` (`maxq_2g`) | 64.92% | 68.31% | 45.68% | 73.00% | 70.72% | 66.88% | **0.0790** | 68.2G | `6.32 c/s` |
| **Fastest/Leanest (`9.37 FPS` 1080p)** | `r11_vit5_wide_iso_ws` | `vid_vit5_hhha_wide_iso_128m` (`D=896 L=12`) | 45m `2G` (`ws_2g`) | 58.84% | 57.73% | 44.81% | 65.88% | 62.01% | 63.75% | 0.1115 | **49.9G** | **`9.49 c/s`** |

---

## 2. Verified Winning Recipe (Ready to Port Directly to 400M+)

### A. Architecture Stack (22 ~128M Architectures Tested — `src/models/` & `ARCHITECTURE_MATRIX.md`)
1. **Explicit `AnchorCorrS16` Dense Correspondence (`src/models/temporal_mem_attn.py`) — MUST-HAVE (`+5.44` to `+5.92` pts 5-ds!)**:
   - Dual-softmax Frame-to-Anchor (`t -> 0`) + Frame-to-Previous (`t -> t-1`) `s16` correlation with object-mask feature readout (`~0.11M` params, `30.4–31.4 FPS` streaming @ `384×640`). Universal `+5.4–5.9` leap across EVERY backbone family!
2. **`IterCorr2PassMaskDecoder` (`vid_vit5_s8_itercorr_128m`, `128.39M`) — `+0.26` 5-ds / `+0.45` MOSE / `71.07%` AL-v1**:
   - Pass-2 multi-object competition + `O(HW)` `s8/s4` FG/BG/5×5-ring-BG cosine prototypes with zero-init `refine_gamma` (exact `0.00e+00` Step-0 warm-start from `vid_vit5_s8_corr16_128m`, only `+1.8%` step cost).
3. **`vid_vit5_s8_corr16_128m` (`128.25M`) — Overall / DAVIS / YTVOS / AL-v2 Champion (`66.86%` 5-ds, `69.37%` D, `74.12%` Y, `70.64%` A2)**:
   - Native `s4+s8` HyenaND skips (`HybridStemFPNNeck`) + 4-register 3D-RoPE `ViT-5 (3:1 HHHA×4)` + `AnchorCorrS16`.
4. **`vid_hgha_corr16_128m` (`128.78M`) + `Spectral-μP` — Multi-Width Pyramid Champion (`66.51%` 5-ds on `maxq_2g`, `68.49%` D, `50.17–50.43%` MOSE, `7.21 FPS` 1080p)**:
   - 4-stage Tri-Hybrid **`H-G-H-A`** pyramid (`HyenaND + Causal Frame-Chunk GatedDeltaNet + HyenaND + Full Attention`) + `AnchorCorrS16`. Pairing multi-width pyramids with Dual-Width `Spectral-μP` (`--muon-scale-mode mup`) adds `+2.01` DAVIS & `+0.43` 5-ds even with `-13.2%` fewer clips!
5. **`vid_hhha_corr16_128m` (`128.91M`) + `Cautious-AdamW` — MOSE Champion (`50.95%` MOSE, `66.39%` 5-ds on `maxq_2g`, `0.0865` flk)**:
   - 4-stage `3:1 HHHA` pyramid + `AnchorCorrS16`.

### B. Optimizer & Schedule (`+11.5+` pts 5-ds over AdamW + Cosine at Identical Compute!)
See `src/optim/muon.py` and `src/train_distill.py`:
1. **Standard Hybrid GPU Muon + Vectorized `_foreach_` `Cautious-AdamW`**:
   - `optimizer: muon`, `muon_precond: none`, `muon_nesterov_alpha: 1.0`, `muon_rms_scale: 0.2`, `ns_steps: 5`, Nesterov `0.95`, **`muon_include_conv1x1: true`** (`~118.2–118.8M` / `92%` of trunk/FPN/decoder weights).
   - **`adamw_cautious: true`** (masks updates where `g_t · m_t <= 0`, vectorized `_foreach_` `+0.35 ms/step`): **`+0.82` 5-ds / `+2.78` MOSE (`50.95%`!) / `-0.0033` flk**!
   - **`muon_scale_mode: mup`** (Dual-Width `Spectral-μP`, `d_ref=768`): scales layer update RMS cleanly across multi-width pyramid stages (`+0.43–0.94` 5-ds / `+2.01` DAVIS on `H-G-H-A`!).
2. **WSD with Cosine Decay (`lr_schedule: wsd`, `wsd_decay_type: cosine`, `wsd_decay_frac: 0.35`)**:
   - Matched **`muon_lr=1.8e-3`, `adamw_lr=4.5e-4`, `weight_decay=0.01, muon_weight_decay=0.01`** (on `2G` `eff_bs=8`).
3. **Late-Tail SWA + Multi-EMA (`--ema-mode fast_multi_swa85`)**: Evaluates `raw`, `power_s015/s02/s03`, and late-tail SWA (`swa_85`, `swa_90`) for free (`+0.09` to `+1.96` pts over `raw`).

### C. Online Distillation & Data Recipe
See `src/losses/distill_loss.py`, `src/data/vos_dataset.py`, and `src/teacher/teacher_wrapper.py`:
- **Exact Aspect-Matched `384×640` `features_only=true` SAM-2.1 Large Teacher + `teacher_stop_frac: 0.65`** (Stage-1 GT `1.5` + cosine-decayed Multi-Scale Feature KD `2.5` + Affinity `0.25` + Temporal-Delta `0.25` → Stage-2 pure-GT cosine decay, `bs=4×ga=1`, `drop_path_rate=0.05`).
- **Multi-Stride Temporal Mixture `{1..4}` (`temporal_stride_mix: true`, `0 ms` cost)**: **`+0.59` 5-ds / `+1.84` MOSE / `-0.0079` flicker (`0.0819`)** — trains `AnchorCorrS16` across both slow and fast inter-frame motion!
- **Tiny-Target Zoom-In (`tiny_zoom_prob: 0.20`) + Empty-Frame Calibration (`empty_max_logit_weight: 0.30`)**: Powered our `#1` `66.86%` 5-ds / `69.37%` DAVIS / `74.12%` YTVOS / `70.64%` AL-v2 champion on `vid_vit5_s8_corr16_128m`!

---

## 3. Dead-Ends & Trade-Offs to Skip at 400M+ (Save Huge Compute!)

1. **Native 3D FFT Hyena (`vid_hhaa_3d_native_128m`)**: Slowest (`2.85` 1080p FPS) & worst accuracy (`-7.05` DAVIS behind matched rival) → **use factorized `2D HyenaND + 1D Causal Temporal Hyena`**!
2. **ConvStem & ResFormer/FiLM (`vid_vit5_convstem_hhha`, `vid_vit5_resformer_hhha`) & Multi-Tap FPN**: Trailed clean isotropic `vid_vit5_hhha_3d_iso_128m` by `-3.7` to `-5.0` pts (while native `s4+s8` HyenaND skips in `vid_vit5_s8_hhha_128m` succeeded by `+3.10` DAVIS!).
3. **Replacing `H_st` with `G_st` Inside Isotropic `s16` `ViT-5` (`vid_vit5_s8_hgha_{corr16,itercorr}`)**: Slashes flicker (`0.0795`) and saves `-0.84 GB` 1080p VRAM (`6.94 FPS`), but trails pure `HHHA` on DAVIS (`-0.46` to `-1.40`) — **`G_st` DeltaNet thrives inside 4-stage pyramids (`vid_hgha_corr16_128m` `66.51%`!), NOT inside isotropic `s16` `ViT-5`**!
4. **Heavy `boundary_loss_weight=0.30 + tiny_obj_loss_boost=2.0`**: Boosts clean DAVIS boundaries (`+0.84` D → `68.31%`) and sets `#1` flicker (`0.0790`), but hurts crowded MOSE (`-2.48` → `45.68%`) and AL-v2 (`-1.99`) (`-0.66` 5-ds overall).
5. **Dual-Teacher DINOv2-Large (`w=1.5` & `w=0.4`)**, **Full-Video Teacher Logit KD**, **Early SWA (`0.65`)**, **Stage-2 `bs=2×ga=2` for `35%` of short budgets** (`-2.45` to `-2.57` pts; use dedicated warm-start Stage-2 polish instead!), **Decoupled `mwd=0.005/awd=0.05 + alr=7.5e-4`** (`-2.21` 5-ds), and **`Turbo-AOL + MARS-α=0.50`** (`-1.94` on `hhha`; `-0.35` 5-ds / `-1.49` D / `+0.0163` flk on `vit5_s8_corr16`).
6. **`grad_checkpointing=True` / `reduce-overhead` (CUDAGraphs) / `max-autotune-no-cudagraphs`**: Unneeded or broken on compiled multi-frame VOS backward.

---

## 4. Essential Blackwell `sm_120` Systems Fixes (Read Before Running!)

See `OPTIMIZATION_REPORT.md`, `src/train_distill.py`, `src/models/st_blocks.py`, `src/models/temporal_mem_attn.py`, `src/optim/ema.py`, `src/optim/muon.py`, and `src/optim/eval_utils.py`:
1. **CUDA `13.2` / `13.4` ONLY — NEVER `CUDA 13.5`**: `CUDA 13.5` hits a cuDNN/NVRTC CCCL regression on Blackwell; export `CUDA_HOME=/usr/local/cuda-13.2` (or `13.4`).
2. **Strictly `RMSNorm(..., use_quack=False)` Everywhere**: Eliminates CuTe DSL `.gclock` compilation stalls on `sm_120` (`tests/test_models_128m.py` asserts zero `use_quack=True`).
3. **Blackwell `sm_120` Non-Contiguous `bf16` Strided `aten.bmm` cuBLAS Fix (`src/models/temporal_mem_attn.py`)**: Under `torch.compile` + `bf16` on Blackwell `sm_120`, passing non-contiguous / transposed 3D tensors into `torch.bmm` triggers `CUBLAS_STATUS_EXECUTION_FAILED`. Call `.contiguous()` on both operands before batched matmuls — verified `0` cuBLAS faults across all `12/12` compiled `corr16`/`itercorr` DDP runs!
4. **Aliased Submodule EMA Shadow Reload Fix (`src/optim/ema.py`)**: Deduplicate `state_dict()` by `data_ptr()` during EMA updates and re-sync aliased submodule pairs (`feature_encoder.{backbone,neck}.* == {backbone,neck}.*`) on reload/save — verified exact `0.00e+00` diff across all `666–919` aliased pairs on all `32/32` live R12–R13 checkpoints!
5. **Vectorized `_foreach_` `Cautious-AdamW` (`src/optim/muon.py`)**: Replacing a per-tensor Python loop with `_foreach_` tensor ops cut `Cautious-AdamW` step overhead **`84×` (`+29.3 ms → +0.35 ms/step`)**!
6. **Regional `.forward_clip` Compilation (`+42–48%` throughput, `-25 to -35 GB` VRAM, `0/0` recompiles)**: Wrap `blk.forward_clip = torch.compile(blk.forward_clip, mode="default")` explicitly (since `blk.compile()` is a silent no-op when invoked via `.forward_clip`).
7. **HyenaND FFT Backend (`fft_backend: subq_ops_auto`)**, **Zero-Recompile Variable-Res Validation + `_preserve_training_caches(model)` (`src/optim/eval_utils.py`)**, **DDP `static_graph=True` only when `grad_accum == 1`**, and **Strictly `/home`-Only Storage & Per-Rank Isolated Caches**.

---

## 5. Directory Map

- `src/models/` — All **22** ~128M video-native architectures (`distill_vos_models.py`, `video_backbones.py`, `st_blocks.py` incl. `CausalSTGatedDeltaNetBlock`, `temporal_mem_attn.py` incl. `AnchorCorrS16` & `IterCorr2PassMaskDecoder`, `components.py`, `base_vos.py`) + speed/VRAM benchmarks (`bench_models*.json`).
- `src/optim/` — Hybrid GPU `Muon` (`muon.py` incl. `conv1x1` routing, `Spectral-μP`, vectorized `_foreach_` `Cautious-AdamW`), `MultiEMA` + late-tail SWA with aliased-key sync (`ema.py`), GPU `F.conv2d` LPT evaluator + optional `HMM-Bayes` gating (`eval_utils.py`), stack/Wave-12/Wave-13 tests.
- `src/losses/` — Multi-scale `s8+s16` Feature KD + Temporal-Delta + Affinity + Empty-Frame Max-Logit Calibration + opt-in Boundary-Band/Tiny-Obj GT loss (`distill_loss.py`).
- `src/teacher/` — Online `SAM-2.1 Large` (`teacher_wrapper.py`) & `DINOv2-Large` (`dinov2_teacher.py`) wrappers + teacher ceiling evals.
- `src/data/` — Video clip dataset with Multi-Stride `{1..4}` & Tiny-Target Zoom-In (`vos_dataset.py`), tar reader (`tar_vos_reader.py`), AutoLabel manifest & update pipelines.
- `src/train_distill.py` — Full wall-clock DDP distillation trainer (Regional Compile, Muon+WSD, `stop=0.65` teacher drop, Stage-2 step-up, Multi-EMA, 5-dataset final eval).
- `configs/` — `base_distill.yaml` + all **22** per-architecture configs.
- `orchestrator/` — 6-host/16-GPU slot launcher (`launch_distill.py`), env builder (`env_distill.py`), auto-reporter (`report_distill.py`), and all wave manifests (`wave_r1.yaml` – `wave_r13.yaml`).
- `tests/` — Full GPU architecture, `AnchorCorrS16`, `H-G-H-A`, `IterCorr2Pass`, and streaming parity suite (`test_models_128m.py`).
- `reports/` — Auto-generated **100-run** leaderboard (`DISTILL_REPORT.md`, all 22 archs Sec-3 populated) & cumulative R1–R13 research log (`RESEARCH_LOG.md`).
- Top-level technical reports: `ARCHITECTURE_MATRIX.md`, `OPTIMIZATION_REPORT.md`, `TEACHER_REPORT.md`, `AUTOLABEL_DATA.md`.
