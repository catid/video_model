# ~128M Video-Native HyenaND + Full Attention VOS Distillation (`hyena_attn_128m`)

> **Campaign Status**: **84/84 clean from-scratch runs** across **11 completed rounds** (`420/420` 5-dataset evaluations, `0` NaNs, `0` steady-state & Stage-2 recompiles; **Wave-12 `AnchorCorrS16` + `H-G-H-A` + `Tiny-Zoom` + `Turbo-AOL`/`MARS-α` + `HMM-Bayes` staged and entering GPU gating**).  
> **Hardware**: 6-host / 16× NVIDIA RTX PRO 6000 Blackwell (96 GB, `sm_120`) cluster.  
> **Teacher Ceiling (`facebook/sam2.1-hiera-large`, `1024×1024`)**: DAVIS-17 **91.06%** | MOSE-dev **78.38%** | YTVOS-19 **86.90%** | AutoLabel-v1 **87.52%**.

This subfolder shares our full codebase, configs, orchestrator, test suites, and verified experimental results (`reports/DISTILL_REPORT.md`, `reports/RESEARCH_LOG.md`) for teams scaling video-native HyenaND + Full Attention architectures to **400M+ parameters**.

---

## 1. 60-Second Executive Takeaways (84 Verified Runs)

From **Round 1 (`37.49%` 5-ds)** to **Round 10 (`61.32%` 5-ds / `46.57%` MOSE / `68.53%` YTVOS / `64.57%` AL-v1 / `65.23%` AL-v2, 75m 4G)** and **Round 11 (`63.41%` DAVIS-17 ALL-TIME #1 in just 45m 2G via `vid_vit5_s8_hhha_128m`, `+3.10` DAVIS / `+0.97` 5-ds over isotropic `vid_vit5_hhha`!)**:

| Rank / Category | Run ID | Arch | Budget / Tier | **5-ds Mean** | DAVIS-17 | MOSE-dev | YTVOS-19 | AL-v1 | AL-v2 | Flicker | Peak VRAM | Throughput |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **All-Time #1 Overall (75m 4G)** | `r10_champ_hhha_4g` | `vid_hhha_st_heavy_128m` | 75m `4G` (`maxq_4g`) | **61.32%** | 61.71% | **46.57%** | **68.53%** | **64.57%** | **65.23%** | 0.0865 | 65.3G | `12.09 c/s` |
| **#1 45m 2G Overall** | `r9_hhha_super18_srv` | `vid_hhha_st_heavy_128m` | 45m `2G` (`server_2g`) | **61.13%** | 62.54% | 45.80% | 68.44% | 64.25% | 64.62% | 0.0874 | 65.5G | `7.78 c/s` |
| **ALL-TIME #1 DAVIS-17 & ViT-5!** | `r11_vit5_s8_hhha_srv` | `vid_vit5_s8_hhha_128m` | 45m `2G` (`server_2g`) | **60.64%** | **63.41%** | 45.29% | 67.91% | 63.14% | 63.48% | 0.0904 | 66.2G | `7.72 c/s` |
| **#4 All-Time (`hhha_v2_rope`)** | `r11_hhha_v2_rope_srv` | `vid_hhha_v2_rope_128m` | 45m `2G` (`server_2g`) | 60.54% | 62.44% | 45.43% | 67.74% | 63.10% | 64.01% | 0.1082 | 68.7G | `7.41 c/s` |
| **#1 Flicker (45m 2G)** | `r8_muon_conv1x1_coswsd_srv` | `vid_hhha_st_heavy_128m` | 45m `2G` (`server_2g`) | 60.34% | 61.85% | 46.29% | 67.64% | 62.42% | 63.51% | **0.0853** | 65.5G | `7.78 c/s` |
| **#1 `ws_2g` (`wd=0.002`)** | `r10_hhha_wd002_alr10_ws` | `vid_hhha_st_heavy_128m` | 45m `2G` (`ws_2g`) | 60.22% | 61.70% | 45.94% | 67.59% | 62.04% | 63.84% | 0.0996 | 65.5G | `7.90 c/s` |
| **Fastest/Leanest (`9.37 FPS` 1080p)** | `r11_vit5_wide_iso_ws` | `vid_vit5_hhha_wide_iso_128m` | 45m `2G` (`ws_2g`) | 58.84% | 57.73% | 44.81% | 65.88% | 62.01% | 63.75% | 0.1115 | **49.9G** | **`9.49 c/s`** |

---

## 2. Verified Winning Recipe (Ready to Port Directly to 400M+)

### A. Optimizer & Schedule (`+10.25` pts 5-ds over AdamW + Cosine at Identical Compute!)
See `src/optim/muon.py` and `src/train_distill.py`:
1. **Hybrid GPU Muon + Aux-AdamW** (`optimizer: muon`, `muon_rms_scale: 0.2`, `ns_steps: 5`, Nesterov `0.95`):
   - **Additive decoupling on matched `server_2g`**: AdamW+Cos (`50.87%`) → `+WSD sqrt` (`+2.58` → `53.46%`) → `+Muon 4.5e-4` (`+3.87` → `57.33%`) → `+2× mlr=9.0e-4` (`+2.23` → `59.56%`) → `+conv1x1 + cosWSD` (`+0.78` → `60.34%`) → `+mlr=1.8e-3` (`+0.79` → **`61.13%`**).
2. **Route 1×1 Conv Projections into Muon (`muon_include_conv1x1: true`)**: Captures `~118.7M` / `89–92%` of trunk/FPN/decoder weights (leaving stems, SIREN kernels, norms, embeddings, and mask heads in Aux-AdamW); jumped 15-min DAVIS-17 by `+8.84` pts and MOSE by `+2.93` pts!
3. **WSD with Cosine Decay (`lr_schedule: wsd`, `wsd_decay_type: cosine`, `wsd_decay_frac: 0.35`)**: Decays cleanly over the final `35%` pure-GT sharpening stage (`0.65 → 1.00`), beating `sqrt` WSD on MOSE (`+2.93`) and flicker (`-0.0117`).
4. **High Peak `muon_lr` + Matched Aux-`adamw_lr` + Light Weight Decay (`0.01`)**:
   - At `eff_bs=8`: `muon_lr` peaks at **`2.0e-3 – 2.4e-3`** (monotonic `4.5e-4 → 9e-4 → 1.4e-3 → 1.8e-3 → 2.4e-3`, slight roll-off at `3.0e-3` with `0` NaNs).
   - **Weight Decay `0.01` (`weight_decay=0.01`, `muon_weight_decay=0.01`)**: Massive **`+2.64` pts 5-ds / `+4.13` pts MOSE** over `wd=0.05` (`wd=0.05` over-damps Muon's unit-RMS spectral updates!).
   - **Raised Aux-AdamW LR (`lr=7.5e-4` vs `4.5e-4`)**: Massive **`+2.44` pts 5-ds / `+5.13` pts MOSE** (`+0.89` 5-ds / `+3.62` MOSE at exact identical step count on `loki_a`!) so stems/SIREN/heads keep pace with high-LR Muon.
   - **Important R10 Caution (Do NOT Stack All 3 Aggressively on Long Runs)**: Stacking higher `mlr (2.2–2.8e-3)` + higher `alr (7.5–9.5e-4)` + lower `wd=0.01` simultaneously on high-step (`server_2g` / `4G 75m`) runs overshot the plateau (`60.13% @ 25m -> 58.36% @ 50m` on `r10_champ_hhha_4g`, `-0.85` to `-1.16` 5-ds on `server_2g`); decouple `muon_wd` vs `adamw_wd` cleanly instead of dropping both at elevated LR!
5. **Late-Tail SWA + Multi-EMA (`--ema-mode fast_multi_swa85`)**: Evaluates `raw`, `power_s015/s02/s03`, and late-tail SWA (`swa_85`, `swa_90` starting during final `15%/10%` of WSD decay) for free (`+0.15` to `+1.96` pts over `raw`).

### B. Online Distillation Recipe
See `src/losses/distill_loss.py` and `src/teacher/teacher_wrapper.py`:
- **Exact Aspect-Matched `384×640` `features_only=true` SAM-2.1 Large Teacher**: Skips SAM-2.1's slow video memory decoder and eliminates aspect distortion in `(P4, P8, F16)` maps (`+3.76` pts over `512×512`, `~2.7×` more steps than `768×768` full-video).
- **Mid-Budget Teacher Drop (`teacher_stop_frac: 0.65`)**: Confirmed U-curve peak (`0.35 < 0.50 < 0.65 > 0.80 > 1.00`) even under high-LR Muon; runs Stage-1 (`0..65%`) with GT (`1.5`) + cosine-decayed Multi-Scale Feature KD (`2.5`, min `0.20`) + Spatio-Temporal Affinity KD (`0.25`) + Temporal-Delta KD (`0.25`), then drops teacher (`65..100%`) for fast pure-GT sharpening under `DDP(static_graph=True)` (`0` recompiles).
- **No Grad Accumulation (`bs=4 × ga=1`, `drop_path_rate=0.05`)**: Maximizes optimizer steps per fixed wall-clock budget.

### C. Top-2 Winning ~128M Architectures (Out of 12 Tested)
See `src/models/` and `ARCHITECTURE_MATRIX.md`:
1. **`vid_hhha_st_heavy_128m` (`128.80M`) — Accuracy Champion (`61.13%` 5-ds)**: 4-stage video pyramid with **3:1 subquadratic-heavy `(H_st - H_st - H_st - A_st)×N`** blocks (`2D HyenaND + 1D Causal Temporal Hyena` + `Causal ST Full Attention` with QK-Norm & 3D RoPE) + `MemAttn-v1`. Beats isotropic ViT-5 by `+1.46` pts at matched `server_2g` compute (`7.28 FPS` @ `1080p`).
2. **`vid_vit5_hhha_3d_iso_128m` (`127.82M`) — Speed/VRAM Pareto Champion (`59.67%` 5-ds)**: Isotropic Video ViT-5 (`p=1×16×16`, `3D RoPE + 4 regs`) using the **3:1 `HHHA×4` ratio** + `SimpleFPN`. **`+18.9%` faster training (`9.25` vs `7.78 c/s`)**, **`-13.0 GB` leaner (`52.5G` vs `65.5G`)**, **`8.57 FPS` @ `1080p`**, and **trivial to scale cleanly to 400M+**!

---

## 3. Dead-Ends to Skip at 400M+ (Save Huge Compute!)

1. **Native 3D FFT Hyena (`vid_hhaa_3d_native_128m`)**: Slowest (`2.85` 1080p FPS) & worst accuracy (`-7.05` DAVIS behind matched rival) → **use factorized `2D HyenaND + 1D Causal Temporal Hyena`**!
2. **ConvStem & ResFormer/FiLM (`vid_vit5_convstem_hhha`, `vid_vit5_resformer_hhha`) & Multi-Tap FPN**: Trailed clean isotropic `vid_vit5_hhha_3d_iso_128m` + `SimpleFPN` by `-3.7` to `-5.0` pts despite early 15m leads (local conv stems shortcut early training away from the global `1/16` trunk).
3. **Dual-Teacher DINOv2-Large (`w=1.5` & `w=0.4`)**: Trailed single-teacher `SAM-2.1 384×640` under both AdamW (`-1.36`) and Muon (`-2.89`) due to step-count overhead and competing feature gradients.
4. **Full-Video Teacher Logit KD & Bundled 3-Stage MemKD + Cutout Occlusion**: `-4` to `-6` pts worse at fixed wall-clock due to teacher memory-decoder bottleneck and uncalibrated logit gradients.
5. **Early SWA (`start_frac=0.65`) or Slow EMA (`power_s10`/`warmup_998`)**: Averaging high-LR WSD plateau iterates hurts (`-0.84` pts); only start SWA at **`0.85–0.90`**!
6. **`grad_checkpointing=True` / `channels_last=True` / `reduce-overhead` (CUDAGraphs) / `max-autotune-no-cudagraphs`**: Grad-ckpt costs `-10–12%` throughput & `2×` compile time (unneeded after Regional Compile saves `25–35 GB` VRAM); `channels_last` is `-1%` slower; CUDAGraphs crashes on multi-frame VOS backward; `max-autotune` exceeds `>600s` compile time.

---

## 4. Essential Blackwell `sm_120` Systems Fixes (Read Before Running!)

See `OPTIMIZATION_REPORT.md`, `src/train_distill.py`, `src/models/st_blocks.py`, and `src/optim/eval_utils.py`:
1. **CUDA `13.2` / `13.4` ONLY — NEVER `CUDA 13.5`**: `CUDA 13.5` hits a cuDNN/NVRTC CCCL regression on Blackwell; export `CUDA_HOME=/usr/local/cuda-13.2` (or `13.4`).
2. **Strictly `RMSNorm(..., use_quack=False)` Everywhere**: Eliminates CuTe DSL `.gclock` compilation stalls on `sm_120` (`tests/test_models_128m.py` asserts zero `use_quack=True`).
3. **Regional `.forward_clip` Compilation (`+42–48%` throughput, `-25 to -35 GB` VRAM, `0/0` recompiles)**:
   - Monolithic `torch.compile(full_model)` times out (`>6 min`).
   - Compiling `blk.compile()` is a **silent no-op** if your backbone invokes `blk.forward_clip(...)` directly — explicitly wrap `blk.forward_clip = torch.compile(blk.forward_clip, mode="default")`!
4. **HyenaND FFT Backend (`fft_backend: subq_ops_auto`)**: Uses `subq_fused` on `<=16×16` grids and `subq_ops` on larger grids; forcing `subq_ops_fused` globally fails with `CUDA error 1` on `>16×16` grids.
5. **Zero-Recompile Variable-Res Validation + Cache Preservation (`src/optim/eval_utils.py`)**:
   - Wrap validation in `torch.compiler.set_stance("force_eager")` + GPU `F.conv2d` contour-F evaluation (eliminates CPU `scipy` bottleneck).
   - **Critical**: Snapshot/restore `SIRENPositionalEmbeddingND._buffers['grid_cache']`, `L_cache_per_axis`, `_BLOCK_CAUSAL_MASK_CACHE`, and `_SPATIAL_ROPE_ANGLES_CACHE` around variable-resolution validation via `_preserve_training_caches(model)` — otherwise post-validation training triggers a `+11.4 GB` VRAM / `-12%` throughput Hyena recompile cliff!
6. **DDP `static_graph=True` vs `no_sync()`**: In PyTorch 2.14, `static_graph=True` + `no_sync()` crashes inside `reducer.cpp`; auto-enable `static_graph=True` ONLY when `grad_accum == 1` (`no_sync` unused).
7. **Strictly `/home`-Only Storage & Per-Rank Isolated Caches**: Never put `TMPDIR`, `TRITON_CACHE_DIR`, or `TORCHINDUCTOR_CACHE_DIR` on `/tmp` (small OS root); isolate per-rank `_r0.._r3` cache dirs under `/home` to prevent Triton/Inductor lock contention in DDP.

---

## 5. Directory Map

- `src/models/` — All 12 ~128M video-native architectures (`distill_vos_models.py`, `video_backbones.py`, `st_blocks.py`, `temporal_mem_attn.py`, `components.py`, `base_vos.py`) + speed/VRAM benchmarks (`bench_models*.json`).
- `src/optim/` — Hybrid GPU `Muon` (`muon.py`), `MultiEMA` + late-tail SWA (`ema.py`), GPU `F.conv2d` LPT evaluator (`eval_utils.py`), systems benchmark & stack tests.
- `src/losses/` — Multi-scale Feature KD + Temporal-Delta + Affinity + Hard GT VOS loss (`distill_loss.py`).
- `src/teacher/` — Online `SAM-2.1 Large` (`teacher_wrapper.py`) & `DINOv2-Large` (`dinov2_teacher.py`) wrappers + teacher ceiling evals.
- `src/data/` — Video clip dataset (`vos_dataset.py`), tar reader (`tar_vos_reader.py`), AutoLabel manifest & update pipelines.
- `src/train_distill.py` — Full wall-clock DDP distillation trainer (Regional Compile, Muon+WSD, `stop=0.65` teacher drop, Multi-EMA, 5-dataset final eval).
- `configs/` — `base_distill.yaml` + all 12 per-architecture configs.
- `orchestrator/` — 6-host/16-GPU slot launcher (`launch_distill.py`), env builder (`env_distill.py`), auto-reporter (`report_distill.py`), and all wave manifests (`wave_r1.yaml` – `wave_r10.yaml`).
- `tests/` — Full GPU architecture & streaming parity suite (`test_models_128m.py`).
- `reports/` — Auto-generated 70-run leaderboard (`DISTILL_REPORT.md`) & cumulative R1–R9 research log (`RESEARCH_LOG.md`).
- Top-level technical reports: `ARCHITECTURE_MATRIX.md`, `OPTIMIZATION_REPORT.md`, `TEACHER_REPORT.md`, `AUTOLABEL_DATA.md`.
