# ~128M Video-Native HyenaND + Full Attention VOS Distillation (`hyena_attn_128m`)

> **Campaign Status**: **92/92 clean from-scratch runs** across **12 completed rounds** (`460/460` 5-dataset evaluations, `19` tested ~128M video-native architectures, `0` NaNs, `0` steady-state & Stage-2 recompiles; **Round 12 `AnchorCorrS16` + `H-G-H-A` swept `#1–#4` all-time in 45m 2G, shattering every prior record by `+4.25` to `+5.19` pts 5-ds!!**).  
> **Hardware**: 6-host / 16× NVIDIA RTX PRO 6000 Blackwell (96 GB, `sm_120`) cluster.  
> **Teacher Ceiling (`facebook/sam2.1-hiera-large`, `1024×1024`)**: DAVIS-17 **91.06%** | MOSE-dev **78.38%** | YTVOS-19 **86.90%** | AutoLabel-v1 **87.52%**.

This subfolder shares our full audited Wave-12 + Round-12 codebase, configs, orchestrator, test suites, and verified experimental results (`reports/DISTILL_REPORT.md`, `reports/RESEARCH_LOG.md`) for teams scaling video-native HyenaND + Full Attention + Correspondence architectures to **400M+ parameters**.

---

## 1. 60-Second Executive Takeaways (92 Verified Runs — Historic Round 12 Breakthrough!)

From **Round 1 (`37.49%` 5-ds)** → **Round 10 (`61.32%` 5-ds, 75m 4G)** → **Round 11 (`63.41%` DAVIS-17, `vid_vit5_s8_hhha_128m`)** → **Round 12 (`66.51%` 5-ds / `67.88%` DAVIS / `50.43%` MOSE / `73.89%` YTVOS / `70.59%` AL-v1 / `70.50%` AL-v2 in just 45m on 2 GPUs!)**:

- **Pure 1-Variable `AnchorCorrS16` Leap**: Adding explicit dual-softmax Frame-to-Anchor + Frame-to-Prev `s16` dense correspondence (`src/models/temporal_mem_attn.py`) delivered **`+5.44` pts 5-ds** on `vid_vit5_s8_hhha_128m` (`60.64% → 66.08%`, `+3.67` D / `+4.63` M / `+5.59` Y / `+7.45` A1 / `+5.85` A2) and **`+5.92` pts 5-ds** on `vid_hhha_st_heavy_128m` (`59.66% → 65.58%`, `+6.48` D / `+3.35` M / `+8.42` A1), crushing our previous 75m 4-GPU champion (`61.32%`, `54,400` clips) by **`+4.25` to `+5.19` pts** using **`2.7–3.4×` fewer clips**!
- **`H-G-H-A` Tri-Hybrid + `AnchorCorrS16` (`vid_hgha_corr16_128m`)**: First model in campaign history to break **`50%` MOSE (`50.43%`, `+3.86` over 75m 4G)** while maintaining ultra-low **`0.0866` flicker** (`-0.0092` smoother than `vid_vit5_s8_corr16_srv`) and **`66.09%` 5-ds (`#2` all-time)**!
- **Immediate Headroom Discovered**: Isolating `Turbo-AOL + MARS-α=0.50` at `mlr=1.5e-3` on `hhha` lost **`-1.94` 5-ds** vs standard Muon `mlr=1.8e-3` — meaning `#1` `r12_vit5_s8_corr16_super_ws` hit **`66.51%` DESPITE `aol+mars` drag**! Dropping back to pure Muon (`mlr=1.8e-3, wd=0.01`) and fusing `vit5_s8 + H-G-H-A + iterative correspondence` opens a direct path to **`70%+` 5-ds**!

| Rank / Category | Run ID | Arch | Budget / Tier | **5-ds Mean** | DAVIS-17 | MOSE-dev | YTVOS-19 | AL-v1 | AL-v2 | Flicker | Peak VRAM | Throughput |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **ALL-TIME #1 OVERALL (45m 2G!!)** | **`r12_vit5_s8_corr16_super_ws`** | `vid_vit5_s8_corr16_128m` | 45m `2G` (`ws_2g`) | **66.51%** | **67.88%** | 49.86% | **73.89%** | 70.42% | **70.50%** | 0.1038 | 69.1G | `7.50 c/s` |
| **ALL-TIME #2 & #1 MOSE (>50%!!)** | **`r12_hgha_corr16_srv`** | `vid_hgha_corr16_128m` | 45m `2G` (`server_2g`) | **66.09%** | 66.47% | **50.43%** | 73.39% | 70.58% | 69.55% | 0.0866 | 68.0G | `7.56 c/s` |
| **ALL-TIME #3 & #1 AL-v1 (`60.1%` @ 15m!)** | **`r12_vit5_s8_corr16_srv`** | `vid_vit5_s8_corr16_128m` | 45m `2G` (`server_2g`) | **66.08%** | 67.07% | 49.93% | 73.50% | **70.59%** | 69.33% | 0.0958 | 69.1G | `7.43 c/s` |
| **ALL-TIME #4 & #1 `maxq_2g` (`+5.92`!)** | **`r12_hhha_corr16_maxq`** | `vid_hhha_corr16_128m` | 45m `2G` (`maxq_2g`) | **65.58%** | 67.47% | 48.16% | 72.80% | 70.58% | 68.86% | 0.0898 | 68.0G | `5.88 c/s` |
| **Best Pre-Corr16 (75m 4G)** | `r10_champ_hhha_4g` | `vid_hhha_st_heavy_128m` | 75m `4G` (`maxq_4g`) | 61.32% | 61.71% | 46.57% | 68.53% | 64.57% | 65.23% | 0.0865 | 65.3G | `12.09 c/s` |
| **#1 Flicker (45m 2G)** | `r8_muon_conv1x1_coswsd_srv` | `vid_hhha_st_heavy_128m` | 45m `2G` (`server_2g`) | 60.34% | 61.85% | 46.29% | 67.64% | 62.42% | 63.51% | **0.0853** | 65.5G | `7.78 c/s` |
| **Fastest/Leanest (`9.37 FPS` 1080p)** | `r11_vit5_wide_iso_ws` | `vid_vit5_hhha_wide_iso_128m` | 45m `2G` (`ws_2g`) | 58.84% | 57.73% | 44.81% | 65.88% | 62.01% | 63.75% | 0.1115 | **49.9G** | **`9.49 c/s`** |

---

## 2. Verified Winning Recipe (Ready to Port Directly to 400M+)

### A. Architecture Stack (19 ~128M Architectures Tested — `src/models/` & `ARCHITECTURE_MATRIX.md`)
1. **Explicit `AnchorCorrS16` Dense Correspondence (`src/models/temporal_mem_attn.py`) — MUST-HAVE (`+5.44` to `+5.92` pts 5-ds!)**:
   - Dual-softmax Frame-to-Anchor (`t -> 0`) + Frame-to-Previous (`t -> t-1`) `s16` correlation with object-mask feature readout (`~0.11M` params, only `~1.8–2.5 GB` VRAM and `~3–5%` training step cost, `30.4–31.4 FPS` streaming @ `384×640`).
   - Works universally across EVERY backbone family (`ViT-5 + s8 skips`, `HHHA` pyramid, and `H-G-H-A` Tri-Hybrid).
2. **`vid_vit5_s8_corr16_128m` (`128.25M`) — Overall & DAVIS/YTVOS/AL-v1/AL-v2 Champion (`66.51%` 5-ds, `67.88%` D, `73.89%` Y, `70.59%` A1, `70.50%` A2)**:
   - Native `s4+s8` HyenaND skips (`HybridStemFPNNeck`) + 4-register 3D-RoPE `ViT-5 (3:1 HHHA×4)` + `AnchorCorrS16`. Adding native `s4+s8` skips eliminated ViT-5's `SimpleFPN` boundary deficit (`+3.10` DAVIS in R11), and adding `AnchorCorrS16` vaulted it another `+5.44` pts in R12 (`60.10%` DAVIS in just 15m!).
3. **`vid_hgha_corr16_128m` (`128.78M`) — MOSE & Flicker Champion (`66.09%` 5-ds, `50.43%` MOSE, `0.0866` flk, `7.21 FPS` 1080p)**:
   - 4-stage Tri-Hybrid **`H-G-H-A`** pyramid (`HyenaND + Causal Frame-Chunk GatedDeltaNet + HyenaND + Full Attention`) + `AnchorCorrS16`. Combines DeltaNet's associative state tracking with explicit `s16` correspondence for the best crowded multi-object tracking (`MOSE > 50%`) and temporal stability (`0.0866` flicker).
4. **`vid_vit5_hhha_wide_iso_128m` (`128.52M`) — Speed/VRAM Pareto Champion (`9.37 FPS` 1080p, `49.9G` VRAM, `9.49 c/s`)**:
   - Wide isotropic `D=896, L=12` (`3× HHHA`, `SimpleFPN`), ideal when training throughput or inference FPS is the primary constraint.

### B. Optimizer & Schedule (`+10.25` pts 5-ds over AdamW + Cosine at Identical Compute!)
See `src/optim/muon.py` and `src/train_distill.py`:
1. **Standard Hybrid GPU Muon + Aux-AdamW** (`optimizer: muon`, `muon_precond: ns`, `muon_nesterov_alpha: 0.0`, `muon_rms_scale: 0.2`, `ns_steps: 5`, Nesterov `0.95`):
   - **Additive decoupling on matched `server_2g`**: AdamW+Cos (`50.87%`) → `+WSD sqrt` (`+2.58` → `53.46%`) → `+Muon 4.5e-4` (`+3.87` → `57.33%`) → `+2× mlr=9.0e-4` (`+2.23` → `59.56%`) → `+conv1x1 + cosWSD` (`+0.78` → `60.34%`) → `+mlr=1.8e-3` (`+0.79` → **`61.13%`**).
2. **Route 1×1 Conv Projections into Muon (`muon_include_conv1x1: true`)**: Captures `~118.2–118.8M` / `89–92%` of trunk/FPN/decoder weights (leaving stems, SIREN kernels, norms, embeddings, and mask heads in Aux-AdamW); jumped 15-min DAVIS-17 by `+8.84` pts and MOSE by `+2.93` pts!
3. **WSD with Cosine Decay (`lr_schedule: wsd`, `wsd_decay_type: cosine`, `wsd_decay_frac: 0.35`)**: Decays cleanly over the final `35%` pure-GT sharpening stage (`0.65 → 1.00`), beating `sqrt` WSD on MOSE (`+2.93`) and flicker (`-0.0117`).
4. **Matched Weight Decay & Learning Rate Sweet Spot**:
   - At `eff_bs=8`: `muon_lr=1.8e-3`, `adamw_lr=4.5e-4`, matched **`weight_decay=0.01, muon_weight_decay=0.01`** (beats `wd=0.05` by `+2.64` 5-ds / `+4.13` MOSE on `maxq_2g`, and beats decoupled `mwd=0.005/awd=0.05/alr=7.5e-4` by `+2.21` 5-ds at exact matched step count!).
   - **Avoid stacking high `mlr (2.2–2.8e-3)` + high `alr (7.5–9.5e-4)` + low `wd=0.01` simultaneously on long/high-step runs** (R10 overshoot lesson).
5. **Late-Tail SWA + Multi-EMA (`--ema-mode fast_multi_swa85`)**: Evaluates `raw`, `power_s015/s02/s03`, and late-tail SWA (`swa_85`, `swa_90` starting during final `15%/10%` of WSD decay) for free (`+0.33` to `+1.96` pts over `raw`).

### C. Online Distillation & Augmentation Recipe
See `src/losses/distill_loss.py`, `src/data/vos_dataset.py`, and `src/teacher/teacher_wrapper.py`:
- **Exact Aspect-Matched `384×640` `features_only=true` SAM-2.1 Large Teacher**: Skips SAM-2.1's slow video memory decoder and eliminates aspect distortion in `(P4, P8, F16)` maps (`+3.76` pts over `512×512`, `~2.7×` more steps than `768×768` full-video).
- **Mid-Budget Teacher Drop (`teacher_stop_frac: 0.65`)**: Confirmed U-curve peak (`0.35 < 0.50 < 0.65 > 0.80 > 1.00`) even under high-LR Muon; runs Stage-1 (`0..65%`) with GT (`1.5`) + cosine-decayed Multi-Scale Feature KD (`2.5`, min `0.20`) + Spatio-Temporal Affinity KD (`0.25`) + Temporal-Delta KD (`0.25`), then drops teacher (`65..100%`) for fast pure-GT sharpening under `DDP(static_graph=True)` (`0` recompiles).
- **No Grad Accumulation (`bs=4 × ga=1`, `drop_path_rate=0.05`)**: Maximizes optimizer steps per fixed wall-clock budget.
- **Tiny-Target Zoom-In (`tiny_zoom_prob`)**: At `0.20`, delivered **`+2.46` DAVIS (`63.46%`)** on `hhha` at exact matched step count (`2,191` vs `2,186`), with `-1.99` MOSE trade-off (crowd context cropped); gentler `0.10` or pairing with `corr16` is the sweet spot.

---

## 3. Dead-Ends & Trade-Offs to Skip at 400M+ (Save Huge Compute!)

1. **Native 3D FFT Hyena (`vid_hhaa_3d_native_128m`)**: Slowest (`2.85` 1080p FPS) & worst accuracy (`-7.05` DAVIS behind matched rival) → **use factorized `2D HyenaND + 1D Causal Temporal Hyena`**!
2. **ConvStem & ResFormer/FiLM (`vid_vit5_convstem_hhha`, `vid_vit5_resformer_hhha`) & Multi-Tap FPN**: Trailed clean isotropic `vid_vit5_hhha_3d_iso_128m` + `SimpleFPN` by `-3.7` to `-5.0` pts (while native `s4+s8` HyenaND skip branches in `vid_vit5_s8_hhha_128m` succeeded by `+3.10` DAVIS!).
3. **Dual-Teacher DINOv2-Large (`w=1.5` & `w=0.4`)**: Trailed single-teacher `SAM-2.1 384×640` under both AdamW (`-1.36`) and Muon (`-2.89`) due to step-count overhead and competing feature gradients.
4. **Full-Video Teacher Logit KD & Bundled 3-Stage MemKD + Cutout Occlusion**: `-4` to `-6` pts worse at fixed wall-clock due to teacher memory-decoder bottleneck and uncalibrated logit gradients.
5. **Early SWA (`start_frac=0.65`) or Slow EMA (`power_s10`/`warmup_998`)**: Averaging high-LR WSD plateau iterates hurts (`-0.84` pts); only start SWA at **`0.85–0.90`**!
6. **Stage-2 `bs=2×ga=2` `448×768`/`T=12` for `35%` of Short Budgets**: Zero-recompile production execution works cleanly (`226–261s`), but spending `35%` of a short 45m budget at `bs=2×ga=2` cuts `-14–17%` steps (`-2.45` to `-2.57` pts); reserve Stage-2 resolution/horizon polish for the final `10–15%` (`stop=0.85`) of longer runs!
7. **Decoupled `mwd=0.005/awd=0.05 + alr=7.5e-4`** (`-2.21` 5-ds at matched steps) & **`Turbo-AOL + MARS-α=0.50` at `mlr=1.5e-3`** (`-1.94` 5-ds vs standard NS Muon `mlr=1.8e-3`).
8. **`grad_checkpointing=True` / `channels_last=True` / `reduce-overhead` (CUDAGraphs) / `max-autotune-no-cudagraphs`**: Grad-ckpt costs `-10–12%` throughput & `2×` compile time; `channels_last` is `-1%` slower; CUDAGraphs crashes on multi-frame VOS backward; `max-autotune` exceeds `>600s` compile time.

---

## 4. Essential Blackwell `sm_120` Systems Fixes (Read Before Running!)

See `OPTIMIZATION_REPORT.md`, `src/train_distill.py`, `src/models/st_blocks.py`, `src/models/temporal_mem_attn.py`, `src/optim/ema.py`, and `src/optim/eval_utils.py`:
1. **CUDA `13.2` / `13.4` ONLY — NEVER `CUDA 13.5`**: `CUDA 13.5` hits a cuDNN/NVRTC CCCL regression on Blackwell; export `CUDA_HOME=/usr/local/cuda-13.2` (or `13.4`).
2. **Strictly `RMSNorm(..., use_quack=False)` Everywhere**: Eliminates CuTe DSL `.gclock` compilation stalls on `sm_120` (`tests/test_models_128m.py` asserts zero `use_quack=True`).
3. **Blackwell `sm_120` Non-Contiguous `bf16` Strided `aten.bmm` cuBLAS Fix (`src/models/temporal_mem_attn.py`)**: Under `torch.compile` + `bf16` on Blackwell `sm_120`, passing non-contiguous / transposed 3D tensors into `torch.bmm` (e.g., `corr` / `val` readouts in `AnchorCorrS16`) triggers a `CUBLAS_STATUS_EXECUTION_FAILED` fault in Inductor-emitted strided `aten.bmm`. Fix: call `.contiguous()` on both `bmm` operands (or use contiguous `matmul` layouts) before every batched matmul — verified `0` cuBLAS faults across all 4 compiled `corr16` DDP runs!
4. **Aliased Submodule EMA Shadow Reload Fix (`src/optim/ema.py`)**: Models that alias submodules (`feature_encoder.{backbone,neck}` aliasing top-level `{backbone,neck}`) cause `state_dict()` to contain duplicate keys referencing the same underlying tensor; `MultiEMA` must deduplicate by `data_ptr()` / parameter identity during EMA updates AND re-sync aliased keys on reload/checkpoint save — verified `0.00e+00` diff across all `746–919` aliased pairs on all `16/16` live Round-12 checkpoints!
5. **Regional `.forward_clip` Compilation (`+42–48%` throughput, `-25 to -35 GB` VRAM, `0/0` recompiles)**:
   - Monolithic `torch.compile(full_model)` times out (`>6 min`).
   - Compiling `blk.compile()` is a **silent no-op** if your backbone invokes `blk.forward_clip(...)` directly — explicitly wrap `blk.forward_clip = torch.compile(blk.forward_clip, mode="default")`!
6. **HyenaND FFT Backend (`fft_backend: subq_ops_auto`)**: Uses `subq_fused` on `<=16×16` grids and `subq_ops` on larger grids; forcing `subq_ops_fused` globally fails with `CUDA error 1` on `>16×16` grids.
7. **Zero-Recompile Variable-Res Validation + Cache Preservation (`src/optim/eval_utils.py`)**:
   - Wrap validation in `torch.compiler.set_stance("force_eager")` + GPU `F.conv2d` contour-F evaluation (eliminates CPU `scipy` bottleneck).
   - **Critical**: Snapshot/restore `SIRENPositionalEmbeddingND._buffers['grid_cache']`, `L_cache_per_axis`, `_BLOCK_CAUSAL_MASK_CACHE`, and `_SPATIAL_ROPE_ANGLES_CACHE` around variable-resolution validation via `_preserve_training_caches(model)` — otherwise post-validation training triggers a `+11.4 GB` VRAM / `-12%` throughput Hyena recompile cliff!
8. **DDP `static_graph=True` vs `no_sync()`**: In PyTorch 2.14, `static_graph=True` + `no_sync()` crashes inside `reducer.cpp`; auto-enable `static_graph=True` ONLY when `grad_accum == 1` (`no_sync` unused).
9. **Strictly `/home`-Only Storage & Per-Rank Isolated Caches**: Never put `TMPDIR`, `TRITON_CACHE_DIR`, or `TORCHINDUCTOR_CACHE_DIR` on `/tmp` (small OS root); isolate per-rank `_r0.._r3` cache dirs under `/home` to prevent Triton/Inductor lock contention in DDP.

---

## 5. Directory Map

- `src/models/` — All **19** ~128M video-native architectures (`distill_vos_models.py`, `video_backbones.py`, `st_blocks.py` incl. `CausalSTGatedDeltaNetBlock`, `temporal_mem_attn.py` incl. `AnchorCorrS16`, `components.py`, `base_vos.py`) + speed/VRAM benchmarks (`bench_models*.json`).
- `src/optim/` — Hybrid GPU `Muon` (`muon.py` incl. `conv1x1` routing, `aol`, `mars`), `MultiEMA` + late-tail SWA with aliased-key sync (`ema.py`), GPU `F.conv2d` LPT evaluator + optional `HMM-Bayes` gating (`eval_utils.py`), systems benchmark & stack tests.
- `src/losses/` — Multi-scale `s8+s16` Feature KD + Temporal-Delta + Affinity + Empty-Frame Max-Logit Calibration + Hard GT VOS loss (`distill_loss.py`).
- `src/teacher/` — Online `SAM-2.1 Large` (`teacher_wrapper.py`) & `DINOv2-Large` (`dinov2_teacher.py`) wrappers + teacher ceiling evals.
- `src/data/` — Video clip dataset with Tiny-Target Zoom-In (`vos_dataset.py`), tar reader (`tar_vos_reader.py`), AutoLabel manifest & update pipelines.
- `src/train_distill.py` — Full wall-clock DDP distillation trainer (Regional Compile, Muon+WSD, `stop=0.65` teacher drop, Stage-2 step-up, Multi-EMA, 5-dataset final eval).
- `configs/` — `base_distill.yaml` + all **19** per-architecture configs.
- `orchestrator/` — 6-host/16-GPU slot launcher (`launch_distill.py`), env builder (`env_distill.py`), auto-reporter (`report_distill.py`), and all wave manifests (`wave_r1.yaml` – `wave_r12.yaml`).
- `tests/` — Full GPU architecture, `AnchorCorrS16`, `H-G-H-A`, and streaming parity suite (`test_models_128m.py`).
- `reports/` — Auto-generated **92-run** leaderboard (`DISTILL_REPORT.md`) & cumulative R1–R12 research log (`RESEARCH_LOG.md`).
- Top-level technical reports: `ARCHITECTURE_MATRIX.md`, `OPTIMIZATION_REPORT.md`, `TEACHER_REPORT.md`, `AUTOLABEL_DATA.md`.
