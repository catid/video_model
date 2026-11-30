# Fixed-Budget ~128M Video-Native HyenaND + Full Attention VOS Architecture Matrix

> **Objective**: Design and parameter-match (`128M ± 2%`, achieved **`126.11M – 129.43M`**, `< 2.6%` spread!) **6 genuine video-native spatio-temporal architectures** combining `HyenaND` (`nvSubquadratic`, `arXiv:2607.19378v3`) and `Full Attention` (`Flash/cuDNN SDPA + 3D Factorized Split-Half RoPE`) for fixed-wall-clock distillation from `facebook/sam2.1-hiera-large` (`224.45M`).
> **Video-Native Mandate (#172)**: Every single architecture mixes across **BOTH time `T` AND space `(H, W)` directly inside the backbone blocks** — ZERO frame-independent still-image backbones!
> **Engineering Invariants**: Strictly `RMSNorm(..., use_quack=False)` across 100% of layers, zero unused parameters (`DDP(find_unused_parameters=False)` safe), exact causal streaming parity (`T=6 > window_t=4` verified to `< 5e-4` in IEEE FP32 across all 5 causal models), true `bf16` streaming state, bit-exact eval-mode static FFT filter caching (`enable_static_filter_cache()`), and shared lazy block-causal masks + spatial RoPE tables (zero per-layer mask duplication).

---

## 1. Controlled 6-Architecture Matrix (`128M ± 2%`)

All 6 models share the **exact same**:
- Multi-scale Feature-KD output widths **`(C4, C8, C16) = (128, 256, 256)`** (full top-down FPN fusion `S4 -> F16 -> P8 -> P4` so 100% of backbone stages receive direct Feature-KD gradients!)
- **`SharedMaskValueEncoder` + `SharedHighResMaskDecoder`** (`3.55M` params)
- **`MemoryBankAttentionPropagator`** (`8.98M` params, `M=6` fixed-capacity bank: Slot 0 permanent prompt + 5 FIFO recent frames + `ConvGRUCell2D`, `6.09 MB/obj` `bf16` @ `384×640`)
- Optional training-only **`DistillProjectorHead(student_dims=(128, 256, 256), teacher_dims=(256, 256, 256), mem_student_dim=256, mem_teacher_dim=256)`** (excluded from the `~128M` inference param budget & deployment export!)

| # | Architecture (`DISTILL_ARCH_NAMES`) | Shape / Dims | Stage Composition (`H_st`=2D+1D-T Hyena, `A_st`=Causal 3D-RoPE Full Attn, `H_3d`=Joint 3D Hyena) | Total Params | Backbone | Neck | Head+Prop | Causal Streaming | Scientific Axis Isolated |
|---|---|---|---|---:|---:|---:|---:|:---:|---|
| 1 | **`vid_hhaa_2d1d_pyr_128m`** | 4-stage deep `(128, 256, 512, 1024)`, depths `[2, 2, 18, 4]` | S1–2: `H_st`, S3–4: `A_st` (`kv_s=1`) | **126.91M** | 112.27M | 2.11M | 12.53M | **Yes** (`T=1`) | Baseline stage-split `HHAA` video pyramid |
| 2 | **`vid_ha_interleaved_st_128m`** | 4-stage deep `(128, 256, 512, 1024)`, depths `[2, 2, 16, 4]` | S1: `H_st×2`; S2: `(H_st, A_st*)`; S3: `(H_st, A_st)×8`; S4: `(H_st, A_st)×2` | **129.43M** | 114.79M | 2.11M | 12.53M | **Yes** (`T=1`) | 1:1 interleaved `(HA)` vs stage-split `HHAA` |
| 3 | **`vid_hhha_st_heavy_128m`** | 4-stage deep `(128, 256, 512, 960)`, depths `[2, 4, 16, 4]` | S1: `H_st×2`; S2: `HHHA*`; S3: `(HHHA)×4`; S4: `HHHA` | **128.80M** | 114.17M | 2.11M | 12.53M | **Yes** (`T=1`) | Paper Table 2 3:1 subquadratic-heavy `(HHHA)` |
| 4 | **`vid_hhaa_3d_native_128m`** | 4-stage deep `(128, 256, 512, 1024)`, depths `[2, 2, 18, 4]` | S1–2: **Joint 3D `H_3d`** (`CKConvND(3D)`), S3–4: `A_st` | **126.59M** | 111.95M | 2.11M | 12.53M | Windowed (`T=8`) | Native joint 3D FFT Hyena vs factorized 2D+1D `subq_ops` |
| 5 | **`vid_hhaa_wide_shallow_128m`** | 4-stage wide-shallow `(160, 320, 640, 1280)`, depths `[2, 2, 9, 3]` | S1–2: `H_st`, S3–4: `A_st` (`16` vs `26` blocks) | **126.11M** | 111.35M | 2.23M | 12.53M | **Yes** (`T=1`) | Width vs depth at fixed ~128M & wall-clock |
| 6 | **`vid_vit5_ha_3d_iso_128m`** | Isotropic `p=1×16×16`, `D=768`, `depth=14`, `heads=12`, `4` regs | Alternating `(H_st, A_st)×7` w/ 3D dual-base RoPE + `SimpleFPN` | **126.28M** | 109.18M | 4.58M | 12.53M | **Yes** (`T=1`) | Isotropic Video ViT-5 vs 4-stage hierarchical pyramid |

*\*Note on Stage-2 (`1/8`) `A_st`*: In Architectures #2 and #3, Stage-2 `A_st` applies `2×` depthwise spatial KV pooling (`kv_stride=2`, preserving exact centered `2j+0.5` RoPE coordinates) so every `1/8` query still attends globally across the full frame and all causal past frames at `4×` lower cost and 1080p safety; Stages 3, 4, and Isotropic `p=16` all use pure unpooled `kv_stride=1` Full Attention.

---

## 2. Core Video-Native Spatio-Temporal Mechanisms (`src/models/st_blocks.py`)

1. **`CausalSTHyena2D1DBlock` (`H_st`)**:
   - **Spatial 2D HyenaND**: `QKVSequenceMixer(Hyena(CKConvND(data_dim=2, subq_ops_auto)))` dispatching `subq_ops_fused` (`<=16×16` CUDA), `subq_ops` (`>16` CUDA), and `torch_fft` (CPU/ONNX), wrapped with bit-exact eval-mode `attach_ckconv_static_filter_cache`.
   - **Causal 1D-T Temporal Hyena (`CausalTemporalHyena1D`)**: Factorized `D_t = C/2` gated Hyena across `T` with `k=3` causal short conv + implicit `SIRENKernelND(1D) * GaussianModulationND(1D)` causal long kernel (`window_t = 8`). Auto-dispatches exact causal `F.conv1d` for short clips (`T <= 32` — **156× faster** than cuFFT at `N=61,440, T=8`: `0.79 ms` vs `123.34 ms`, `3.8e-6` exact parity!) and `subq_ops` `causal_fftconv1d_bhl` for `T > 32`. Streaming uses bounded FIFO buffers (`short_buf` len 2, `long_buf` len 7 in `bf16`), guaranteeing exact clip == streaming equivalence even for `T > window_t`.
   - **Strictly Causal Per-Frame GRN**: Reshapes `[B, T, H, W, 4C] -> [B*T, H, W, 4C]` before `GlobalResponseNorm` so L2 normalization never leaks across time `T`.
2. **`CausalSTAttentionBlock` (`A_st`)**:
   - Per-head `RMSNorm(head_dim, use_quack=False)` QK-Norm applied **before** **3D Factorized Split-Half RoPE** (`[T | Y | X]`, e.g., `64 -> (16, 24, 24)` matching `nvSubquadratic` ViT-5 convention, with dual-base `reg_rope_base=100.0` on `2×2` perfect-square registers in Architecture #6).
   - Shared lazy block-causal sliding-window mask (`get_shared_block_causal_window_mask`) across all layers (zero per-block buffer duplication — cut `1080p` streaming VRAM by `9.5×`: `83 GB -> 8.8 GB` and saved `1–5.6 GB` training VRAM!) and shared 2D spatial RoPE tables.
   - Streaming uses a bounded rolling post-RoPE KV cache (`window_t - 1 = 7` frames in `bf16`) with **`attn_mask=None`** (pure Flash/Efficient SDPA).

---

## 3. Uniform Forward & Distillation API (For `@sys-optimizer` & `@teacher-scout`)

```python
from src.models import DISTILL_ARCH_NAMES, DistillProjectorHead, build_distill_vos_model

model = build_distill_vos_model("vid_hhaa_2d1d_pyr_128m", ref_hw=(384, 640), ref_t=8, window_t=8)
# Pluggable training-only projector (excluded from ~128M inference param count!)
projector = DistillProjectorHead(
    student_dims=model.student_feature_dims,   # (128, 256, 256) for ALL 6 models
    teacher_dims=(256, 256, 256),              # SAM-2.1 Hiera-Large FPN (C4, C8, C16)
    mem_student_dim=256, mem_teacher_dim=256,  # Optional mem_feat_16 KD
)

# Video clip forward (Stage-1 / Stage-2 joint distillation):
out = model.forward_clip(
    frames, prompt_masks, has_prompt, valid_objects=valid_obj,
    return_aux=True, return_features=True, return_mem_features=True,
)
# Returns:
#   out["logits"]:       [B, T, K+1, H, W]     (multi-object Bayes soft-aggregated)
#   out["obj_logits"]:   [B, T, K, H, W]       (per-object foreground logits)
#   out["aux_logits_8"]: [B, T, K+1, H/8, W/8] (1/8 deep supervision)
#   out["feat_4"]:       [B, T, 128, H/4, W/4]
#   out["feat_8"]:       [B, T, 256, H/8, W/8]
#   out["feat_16"]:      [B, T, 256, H/16, W/16]
#   out["mem_feat_16"]:  [B, T, K, 256, H/16, W/16] (when return_mem_features=True)

# Fast video backbone+FPN feature-only forward (skipping temporal mask rollout):
feats = model.forward_features_only(frames)  # {feat_4, feat_8, feat_16} on [B, T, 3, H, W]

# Deployment streaming with bit-exact static FFT filter caching:
model.eval()
model.enable_static_filter_cache()
logits = model.predict_video(frames, prompt_masks, has_prompt, valid_objects, window_size=8)
```

---

## 4. Verified Blackwell Server Edition Benchmarks (`acorn` GPU 0, `bf16`, Eager PyTorch)

Measured on **NVIDIA RTX PRO 6000 Blackwell Server Edition (96 GB)** (`PyTorch 2.14.0+cu132`, warmed-up + `torch.cuda.synchronize()`, full `window_t=8` + `M=6` steady state, `K=1` eval, `B=2, T=8, K=3` eager train step; raw JSON in [bench_models_128m.json](file:///home/catid/distill_vos/src/models/bench_models_128m.json)):

| Architecture | Params | Eager Train (`384×640, B2, T8, K3`) | `384×640` Clip `T=8` FPS | `384×640` Stream `T=1` Cached (Uncached, Gain) | `384×640` Stream VRAM / State | `480×854` Clip / Stream FPS (VRAM) | Native `1080p` Stream FPS (VRAM) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`vid_vit5_ha_3d_iso_128m`** | 126.28M | **562 ms (3.56 c/s, 35.1G)** | **98.7** | 44.3 (36.4, `1.22×`) | **1,426 MB / 209 MB** | **61.1** / 41.6 (`1,833 MB`) | **8.10** (`5,645 MB`) |
| **`vid_hhaa_wide_shallow_128m`** | 126.11M | 664 ms (3.01 c/s, 42.1G) | 85.5 | **53.9** (48.9, `1.10×`) | 1,579 MB / 270 MB | 51.9 / **44.0** (`2,115 MB`) | 6.99 (`7,085 MB`) |
| **`vid_ha_interleaved_st_128m`** | 129.43M | 674 ms (2.97 c/s, 45.1G) | 81.1 | 33.2 (27.4, `1.21×`) | 1,585 MB / 247 MB | 49.2 / 31.0 (`2,081 MB`) | 7.33 (`6,816 MB`) |
| **`vid_hhha_st_heavy_128m`** | 128.80M | 707 ms (2.83 c/s, 50.4G) | 81.4 | 31.6 (22.7, **`1.39×`**) | 1,571 MB / 238 MB | 50.4 / 30.3 (`2,052 MB`) | 7.28 (`6,669 MB`) |
| **`vid_hhaa_2d1d_pyr_128m`** | 126.91M | 735 ms (2.72 c/s, 44.4G) | 75.1 | 40.1 (37.2, `1.08×`) | 1,793 MB / 342 MB | 42.8 / 35.9 (`2,471 MB`) | 6.21 (`8,780 MB`) |
| **`vid_hhaa_3d_native_128m`** | 126.59M | 953 ms (2.10 c/s, 51.2G) | 58.9 | Windowed (`T=8`) | 4,565 MB (clip) | 27.9 / N/A (`7,983 MB`) | 2.85 clip (`36,416 MB`) |

### Key Pre-Distillation Observations for `@sys-optimizer`
1. **Huge Eager Speed Spread Under Fixed Wall-Clock**: Before `torch.compile`, `vid_vit5_ha_3d_iso_128m` (`3.56 clips/s`, `35.1 GB`) is **1.70× faster** than `vid_hhaa_3d_native_128m` (`2.10 clips/s`, `51.2 GB`) and **1.31× faster** than `vid_hhaa_2d1d_pyr_128m` (`2.72 clips/s`). `vid_hhaa_wide_shallow_128m` (`3.01 clips/s`, **`53.9 FPS` streaming @ `384×640`**, **`44.0 FPS` @ `480×854`**) is the fastest real-time streaming model!
2. **VRAM Headroom for Batching**: At `B=2, T=8, K=3` without gradient checkpointing, all 6 models use `35–51 GB / 96 GB` (plenty of room for the frozen `224M` SAM-2.1 teacher alongside `B=2`, or `B=4` with `grad_checkpointing=True`!).
3. **Static Filter Cache Verified**: Delivers `1.08×–1.39×` eager streaming speedup (highest on Hyena-heavy `vid_hhha_st_heavy_128m`, `22.7 → 31.6 FPS`) with `< 1e-5` exact numerical parity and automatic `.train()` cache invalidation.

---

## 5. Verification Checklist (Handing Off to `@verifier` & `@sys-optimizer`)

- [x] **Codebase**: [src/models/](file:///home/catid/distill_vos/src/models/) (`base_vos.py`, `components.py`, `temporal_mem_attn.py`, `st_blocks.py`, `video_backbones.py`, `distill_vos_models.py`, `__init__.py`, `bench_models_128m.py`, `bench_models_128m.json`).
- [x] **Unit, Causality, Parity & Gradient Suite**: [test_models_128m.py](file:///home/catid/distill_vos/tests/test_models_128m.py) — **43/43 PASSED** on `acorn` GPU 0 (111s), including Gate-2 regressions (`CausalTemporalHyena1D` `T=40, W_t=8` fast causal `F.conv1d` parity, and `MemoryBankAttentionPropagator.forward_clip_from_features` **0 graph breaks** under `torch._dynamo.explain` + `torch.compile(fullgraph=True)` `<1e-4` IEEE FP32 parity) plus:
  - Exact `128M ± 2%` param match across all 6 models + unified `(128, 256, 256)` feature widths
  - Zero `RMSNorm(use_quack=True)` across all 6 models
  - Genuine temporal mixing across time `T` on `forward_features_only` (proving all 6 are true video-native backbones) + **strict `0.0` future-frame leakage** across all 5 causal models
  - IEEE FP32 causal streaming parity (`< 5e-4`) even **beyond `window_t` wraparound (`T=6 > W_t=4`)** with mid-video entering objects across all 5 causal models
  - Static filter cache exact equivalence (`< 1e-5`) + automatic `.train()` cache clearing across all 6 models
  - True `bfloat16` streaming state preservation (zero fp32 promotion) across all 5 causal models
  - Non-divisible `130×214` `bf16` fwd+bwd + `DistillProjectorHead` (`(256, 256, 256)` + `mem_feat_16`) + `grad_checkpointing=True` + **0 unused parameters** across all 6 models
  - Long-clip `predict_video` (`T=10`, `130×214`, mid-video entry, pre-entry suppression) across all 6 models
- [x] **Clean Sync & Idle GPUs**: Verified `acorn` GPUs 0–1 returned to `0%, 0 MiB` idle; all temp/triton/inductor caches strictly under `/home/catid/distill_vos_env/` and cleaned up.

---

## 6. Wave 6 Architectural Breakthroughs (`WAVE6_DISTILL_ARCH_NAMES`, `128M ± 2%`)

All 6 original baseline architectures remain **100% intact and bit-exact** under `DISTILL_ARCH_NAMES`. Wave 6 adds **4 strictly causal, video-native ~128M (`127.65M–129.47M`) architectures** exposed via `WAVE6_DISTILL_ARCH_NAMES` and `SUPPORTED_DISTILL_ARCH_NAMES` (all exposing identical `(C4, C8, C16) = (128, 256, 256)` Feature-KD dims, `0` `use_quack=True` modules, `0` graph breaks, `0` steady-state regional-compile recompiles, and `87.6%–90.0%` clean Muon partitioning with `0` suspect leaks):

| # | Architecture (`WAVE6_DISTILL_ARCH_NAMES`) | Shape / Dims | Key Architectural Breakthrough | Total Params | Backbone | Neck | Prop | Enc+Dec | `bf16` Mem State (`384×640`) |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| 7 | **`vid_vit5_hhha_3d_iso_128m`** | Isotropic `p=1×16×16`, `D=768`, `depth=16`, `heads=12`, `4` regs, `mlp=3.0` (`2304`) | Marries R5 #1's **3:1 `(H_st-H_st-H_st-A_st)×4`** ratio with R5 #2's fast isotropic `ViT-5` + `SimpleFPN` (`43%` fewer quadratic `A_st` layers!) | **127.82M** | 110.72M | 4.58M | 8.98M | 3.55M | `6.09 MB/obj` |
| 8 | **`vid_vit5_convstem_hhha_128m`** | Early `1/4` (`96ch`, `CausalSTConvBlock`) + `1/8` (`192ch`, `H_st`) + Isotropic `1/16` `HHHA×4` (`D=768`, `mlp=3.083`, `2368`, `4` regs) + `HybridStemFPNNeck` | Fixes `SimpleFPN`'s `p=16` boundary detail deficit via crisp overlapping `3×3 s=2` ConvStem + causal `1/4` & `1/8` skips into top-down FPN while keeping `1/16` trunk ultra-fast! | **127.65M** | 112.98M | 2.14M | 8.98M | 3.55M | `6.09 MB/obj` |
| 9 | **`vid_hhha_memv2_128m`** | Exact R5 #1 `vid_hhha_st_heavy_128m` backbone `(128,256,512,960)` + **`MemoryBankAttentionPropagatorV2` (`MemAttn-v2`)** | Directly attacks **MOSE hard-occlusion (`45.5%` vs `78.4%` teacher)** via: (a) **Multi-Horizon `1+3+3` spatial memory** (permanent prompt + 3 recent FIFO + 3 strided occlusion-protected long-term slots), (b) **16 SAM-2 object pointer tokens** (30+ frame horizon), (c) **Cutie-style persistent bidirectional object-query cross-attention**, & (d) **differentiable occlusion gating**! | **129.47M** | 114.17M | 2.09M | 9.65M | 3.55M | **`7.04 MB/obj`** |
| 10 | **`vid_vit5_resformer_hhha_128m`** *(Bonus)* | `vid_vit5_convstem_hhha_128m` + **ResFormer + FiLM + Hyena QK-Norm** | Adds **Value-Residual (`ResFormer`)** across all `1/16` `A_st` blocks (`0` extra state, exact streaming parity!), **per-frame input-dependent FiLM SIREN filter modulation** (`arXiv:2607.19378v3` Table 2) on pre-attention `H_st` blocks (`2,6,10,14`), and **per-channel Hyena QK-Norm** (`RMSNorm(use_quack=False)`)! | **127.89M** | 113.22M | 2.14M | 8.98M | 3.55M | `6.09 MB/obj` |

### Verified Blackwell Server Edition Benchmarks — Wave 6 vs Round-5 Champions (`acorn` GPU 1, `bf16`)

Measured on **NVIDIA RTX PRO 6000 Blackwell Server Edition (96 GB)** (`PyTorch 2.14.0+cu132`, isolated `torch._dynamo.reset()` per model, `0` steady-state recompiles across all 6; raw JSON in [bench_models_wave6.json](file:///home/catid/distill_vos/src/models/bench_models_wave6.json)):

| Architecture | Params | Regional Train (`384×640, B4, T8, K3`) | Eager Train (`B2, T8, K3`) | `384×640` Clip / Stream (Cache Gain) | `480×854` Clip / Stream (VRAM) | Native `1080p` Stream FPS (VRAM) | MOSE `K=20 @ 480p` FPS (VRAM / Mem State) |
|---|---:|---|---:|---:|---:|---:|---:|
| **`vid_vit5_hhha_3d_iso_128m`** *(W6)* | 127.82M | **728.18 ms (`5.49` 1G / `~21.97 c/s` 4G, `43.29G`, `recomp=0`)** | **558.57 ms** (`37.88G`) | 94.13 / 34.70 (`1.29×`) | **63.97** / 33.05 (`1,812.5 MB`) | **8.57 (`5,474.4 MB`)** | 14.72 (`3.23G` / `205.7 MB`) |
| **`vid_vit5_convstem_hhha_128m`** *(W6)* | 127.65M | **788.42 ms (`5.07` 1G / `~20.29 c/s` 4G, `49.64G`, `recomp=0`)** | 616.09 ms (`42.71G`) | 89.33 / 32.20 (`1.30×`) | 60.47 / 31.21 (`1,911.3 MB`) | **8.22 (`5,948.3 MB`)** | 14.10 (`3.28G` / `205.7 MB`) |
| **`vid_vit5_resformer_hhha_128m`** *(W6)* | 127.89M | **827.34 ms (`4.83` 1G / `~19.34 c/s` 4G, `54.06G`, `recomp=0`)** | 646.77 ms (`45.55G`) | 85.94 / 30.03 (`1.22×`) | 57.21 / 28.93 (`1,876.2 MB`) | 7.98 (`5,761.8 MB`) | 14.13 (`3.24G` / `205.7 MB`) |
| **`vid_hhha_memv2_128m`** *(W6)* | 129.47M | **933.26 ms (`4.29` 1G / `~17.14 c/s` 4G, `56.94G`, `recomp=0`)** | 774.45 ms (`50.96G`) | 74.18 / 30.74 (`1.32×`) | 48.42 / 29.14 (`2,062.4 MB`) | 7.02 (`6,697.0 MB`) | 13.08 (`3.75G` / `237.5 MB`) |
| *R5 Co-Champ: `vid_vit5_ha_3d_iso_128m`* | *126.28M* | *742.52 ms (`5.39` 1G / `~21.55 c/s` 4G, `40.17G`, `recomp=0`)* | *560.09 ms (`35.05G`)* | *95.48 / 42.14 (`1.21×`)* | *61.12 / 40.20 (`1,833.0 MB`)* | *8.10 (`5,644.6 MB`)* | *15.79 (`3.24G` / `205.7 MB`)* |
| *R5 #1 Champ: `vid_hhha_st_heavy_128m`* | *128.80M* | *857.84 ms (`4.66` 1G / `~18.65 c/s` 4G, `55.88G`, `recomp=0`)* | *730.23 ms (`50.41G`)* | *79.91 / 31.03 (`1.32×`)* | *50.52 / 29.72 (`2,052.2 MB`)* | *7.27 (`6,668.9 MB`)* | *13.92 (`3.45G` / `205.7 MB`)* |

### Wave 6 Engineering & Verification Highlights
- **Speed + VRAM Pareto Dominance**: All 3 new `ViT-5 HHHA` variants (`vid_vit5_hhha_3d_iso_128m`, `vid_vit5_convstem_hhha_128m`, `vid_vit5_resformer_hhha_128m`) train **faster and with lower VRAM than Round-5 #1 `vid_hhha_st_heavy_128m`** under regional compilation (`728–827 ms / 43.3–54.1G` vs `857.8 ms / 55.9G`), while `vid_vit5_hhha_3d_iso_128m` sets new records for training throughput (`5.49 c/s 1G`) and native `1080p` streaming (`8.57 FPS`, `5,474 MB`).
- **Pre-Experiment Optimization on `MemAttn-v2`**: Tightening the multi-horizon spatial split from `1+5+3` to `1+3+3` (3 recent FIFO + 3 strided occlusion-protected long-term slots + 16 SAM-2 object pointers) and fusing `norm_kv1` cut `vid_hhha_memv2_128m` regional training step time by **`123.7 ms` (`1057 → 933 ms`, `+13.3%` throughput)** and cut per-object `bf16` memory state from `8.92` to **`7.04 MB/obj`** (`41%` under the `12 MB/obj` ceiling).
- **Backward Compatibility & Muon Hygiene**: `DISTILL_ARCH_NAMES` remains exact 6 (`test_all_six_optimized_arch_configs_resolve_cleanly` PASSED); Muon (`src/optim/muon.py`) partitions `87.6%–90.0%` of params onto Muon with `0` suspect leaks across all 4 Wave-6 models.
- **Full GPU Suite (`tests/test_models_128m.py`)**: **83/83 PASSED** on `acorn` GPU 0 (`1151.9s`, all 10 models: param matching, `0` `use_quack=True`, temporal mixing + `0.0` future leakage, `T>W_t` IEEE FP32 streaming parity `<5e-4`, static filter cache parity + `.train()` invalidation, true `bf16` state, non-divisible `130×214` `bf16` fwd+bwd + `0` unused params, `predict_video` `T=10`, `MemAttn-v1` & `MemAttn-v2` `0` graph breaks + `fullgraph=True` compile parity + 16-frame occlusion retention, ResFormer/FiLM/QK-Norm grad checks, Wave-6 `_apply_regional_compile` `0` steady-state & post-val recompiles, MOSE `K=20 @ 480p` 0-OOM, and `T=500, K=10` exact `0`-byte state drift).

---

## 7. Wave 7 Synthesis Architectures (`WAVE7_DISTILL_ARCH_NAMES`, `128M ± 2%`)

All 6 original baseline architectures (`DISTILL_ARCH_NAMES`) and all 4 Wave-6 architectures (`WAVE6_DISTILL_ARCH_NAMES`) remain **100% intact and backward-compatible**. Wave 7 synthesizes our two Round-6 winners (`vid_vit5_hhha_3d_iso_128m` `+3.08` 5-ds / `+23%` faster / `-13G` VRAM + `vid_hhha_memv2_128m` `+2.05` 5-ds / lowest flicker) into **2 strictly causal, video-native ~128M (`127.72M–128.50M`) synthesis models** exposed via `WAVE7_DISTILL_ARCH_NAMES` and `SUPPORTED_DISTILL_ARCH_NAMES` (`12` total; all exposing unified `(128, 256, 256)` KD dims, `0` `use_quack=True`, `0` graph breaks, `0` steady-state & post-val regional-compile recompiles, and `87.7%–88.2%` clean Muon partitioning with `0` suspect leaks):

| # | Architecture (`WAVE7_DISTILL_ARCH_NAMES`) | Shape / Dims | Key Synthesis Innovation | Total Params | Backbone | Neck | Prop | Enc+Dec | `bf16` Mem State (`384×640`) |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| 11 | **`vid_vit5_hhha_memv2_128m`** | Isotropic `p=1×16×16`, `D=768`, `depth=16`, `heads=12`, `4` regs, `HHHA×4`, `mlp=3.0` (`2304`) + `SimpleFPNNeck` + **`MemAttn-v2`** | Pure synthesis of R6 #1 (`vid_vit5_hhha_3d_iso_128m`) + R6 #2 (`MemAttn-v2`: `1+3+3` multi-horizon spatial memory + `16` SAM-2 object pointers + `S=8` Cutie bidirectional object queries + `occ_head`) | **128.50M** | 110.72M | 4.58M | 9.65M | 3.55M | **`7.04 MB/obj`** |
| 12 | **`vid_vit5_hhha_multitap_memv2_128m`** | Same isotropic `HHHA×4` trunk tapping blocks **`{3, 7, 11, 15}`** (each post-`A_st` cycle end, normalized via `RMSNorm(use_quack=False)`) + **`MultiTapSimpleFPNNeck`** + **`MemAttn-v2`** | Multi-tap deep-supervision FPN: `f16` fuses deep taps `(11, 15)`, `p8` unfolds mid tap `7` + top-down `f16`, `p4` unfolds early tap `3` + top-down `p8` (exact integer `2×` alignment before crop). Deep Feature-KD gradients across all 4 depths with **ZERO ConvStem overhead** (`-0.78M` lighter neck than `SimpleFPN`!) | **127.72M** | 110.72M | **3.80M** | 9.65M | 3.55M | **`7.04 MB/obj`** |

### Verified Blackwell Server Edition Benchmarks — Wave 7 vs Round-5/6 Champions (`acorn` GPU 1, `bf16`)

Measured on **NVIDIA RTX PRO 6000 Blackwell Server Edition (96 GB)** (`PyTorch 2.14.0+cu132`, isolated `torch._dynamo.reset()` per model, `compiled_regions=23`, `0` steady-state recompiles; raw JSON in [bench_models_wave7.json](file:///home/catid/distill_vos/src/models/bench_models_wave7.json), references from same-GPU [bench_models_wave6.json](file:///home/catid/distill_vos/src/models/bench_models_wave6.json)):

| Architecture | Params | Regional Train (`384×640, B4, T8, K3`) | Eager Train (`B2, T8, K3`) | `384×640` Clip / Stream (Cache Gain) | `480×854` Clip / Stream (VRAM) | Native `1080p` Stream FPS (VRAM) | MOSE `K=20 @ 480p` FPS (VRAM / Mem State) |
|---|---:|---|---:|---:|---:|---:|---:|
| **`vid_vit5_hhha_memv2_128m`** *(W7)* | 128.50M | **792.53 ms (`5.05` 1G / `~20.19 c/s` 4G, `44.45G`, `recomp=0`)** | 608.56 ms (`38.44G`) | 91.29 / 34.67 (`1.33×`) | 61.61 / 33.02 (`1,836.7 MB`) | **8.21 (`5,556.8 MB`)** | **14.04 (`3.53G` / `237.54 MB`)** |
| **`vid_vit5_hhha_multitap_memv2_128m`** *(W7)* | 127.72M | **798.27 ms (`5.01` 1G / `~20.04 c/s` 4G, `44.72G`, `recomp=0`)** | **601.96 ms (`37.97G`)** | 90.75 / 34.69 (`1.31×`) | 61.49 / 32.85 (`1,833.7 MB`) | **8.32 (`5,546.2 MB`)** | **14.00 (`3.52G` / `237.54 MB`)** |
| *R6 #1 ref: `vid_vit5_hhha_3d_iso_128m`* | *127.82M* | *728.18 ms (`5.49` 1G / `~21.97 c/s` 4G, `43.29G`, `recomp=0`)* | *558.57 ms (`37.88G`)* | *94.13 / 34.70 (`1.29×`)* | *63.97 / 33.05 (`1,812.5 MB`)* | *8.57 (`5,474.4 MB`)* | *14.72 (`3.23G` / `205.7 MB`)* |
| *R6 #2 ref: `vid_hhha_memv2_128m`* | *129.47M* | *933.26 ms (`4.29` 1G / `~17.14 c/s` 4G, `56.94G`, `recomp=0`)* | *774.45 ms (`50.96G`)* | *74.18 / 30.74 (`1.32×`)* | *48.42 / 29.14 (`2,062.4 MB`)* | *7.02 (`6,697.0 MB`)* | *13.08 (`3.75G` / `237.5 MB`)* |
| *R5 #1 ref: `vid_hhha_st_heavy_128m`* | *128.80M* | *857.84 ms (`4.66` 1G / `~18.65 c/s` 4G, `55.88G`, `recomp=0`)* | *730.23 ms (`50.41G`)* | *79.91 / 31.03 (`1.32×`)* | *50.52 / 29.72 (`2,052.2 MB`)* | *7.27 (`6,668.9 MB`)* | *13.92 (`3.45G` / `205.7 MB`)* |

### Wave 7 Engineering & Verification Highlights
- **Speed + VRAM Leap**: Both Wave-7 `MemAttn-v2` synthesis models train **`-135` to `-141 ms` (`+17%–18%`) faster** and **`-12.2` to `-12.5G` leaner** than R6 #2 `vid_hhha_memv2_128m` (`792.5–798.3 ms / 44.5–44.7G` vs `933.3 ms / 56.9G`), and even beat R5 #1 `vid_hhha_st_heavy_128m` (`857.8 ms / 55.9G`) despite carrying the full `MemAttn-v2` multi-horizon + 16-pointer + Cutie-slot propagator! `MultiTapSimpleFPNNeck` adds effectively zero overhead (`+0.7%` regional, actually **faster & leaner** in eager & `1080p` streaming: `8.32 FPS / 5,546.2 MB`).
- **`MemAttn-v2` Stride Modulo Fix (`#268` nit)**: Gating long-term & pointer cadences on `write_tick = state.step_idx // max(int(mem_update_stride), 1)` in `src/models/temporal_mem_attn.py` preserves 100% bit-exact behavior at default `mem_update_stride=1` while fixing `mem_update_stride=2` (and any even stride) to populate both `long_k/v` and `hist_ptr` cleanly with `0` graph breaks.
- **Full GPU Suite (`tests/test_models_128m.py`)**: **107/107 PASSED** on `acorn` GPU 0 (`24/24` Wave-7 targeted + `83/83` complementary regression across all 12 models, `0` failures), plus independent adversarial non-divisible `130×214`, `T=10 > W_t=4`, mid-video entry + static-cache FP32 checks (`vid_vit5_hhha_memv2_128m`: parity `2.60e-5`, leak `0.00e+00`; `vid_vit5_hhha_multitap_memv2_128m`: parity `2.74e-5`, leak `0.00e+00`).
- **Muon & Backward Compat**: `DISTILL_ARCH_NAMES` (`6`) and `WAVE6_DISTILL_ARCH_NAMES` (`4`) remain 100% unchanged; Muon partitions `87.7%` (`vid_vit5_hhha_memv2_128m`) and `88.2%` (`vid_vit5_hhha_multitap_memv2_128m`) cleanly with `0` suspect leaks.

---

## 8. Wave 11 High-Leverage Structural Upgrades (`WAVE11_DISTILL_ARCH_NAMES`, `128M ± 2%`)

All 12 prior architectures (`DISTILL_ARCH_NAMES` `6`, `WAVE6_DISTILL_ARCH_NAMES` `4`, `WAVE7_DISTILL_ARCH_NAMES` `2`) remain **100% intact and backward-compatible**. Wave 11 adds **3 strictly causal, video-native ~128M (`127.94M–128.52M`) architectures** exposed via `WAVE11_DISTILL_ARCH_NAMES` and `SUPPORTED_DISTILL_ARCH_NAMES` (`15` total; unified `(128, 256, 256)` KD dims, `0` `use_quack=True`, `0` graph breaks, `0` steady-state & post-val regional-compile recompiles, `86.9%–89.9%` base Muon / `89.1%–92.2%` `conv1x1` Muon with `0` suspect leaks):

| # | Architecture (`WAVE11_DISTILL_ARCH_NAMES`) | Shape / Dims | Key Structural Upgrade | Total Params | Backbone | Neck | Prop | Enc+Dec | `bf16` Mem State (`384×640`) |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| 13 | **`vid_hhha_v2_rope_128m`** | 4-stage `3:1 HHHA` pyramid `(128, 256, 640, 768)`, `heads=(4, 8, 10, 12)` (`head_dim=64`), `depths=(2, 4, 16, 4)` + `SharedFPNNeck` | Upgrades #1 champion (`vid_hhha_st_heavy_128m`): shifts `~18–23M` params from coarse `s32` (`960→768`) directly into **`s16` (`512→640`, `+45%` s16 capacity where SAM-2.1 & MemAttn live)**, adds **SwiGLU MLP (`mlp_ratio=2.125`) + 3D RoPE + QK-RMSNorm on BOTH `A_st` & `H_st` blocks** | **127.94M** | 113.34M | 2.08M | 8.98M | 3.55M | `6.09 MB/obj` |
| 14 | **`vid_vit5_s8_hhha_128m`** | Native **`s4` (`2× H_st, 128ch`) + `s8` (`2× H_st, 256ch`)** spatio-temporal HyenaND front-end + fast **`s16` `ViT-5` `HHHA×4` (`D=768, depth=16, heads=12, 4 regs, 3D RoPE, mlp=3.0`)** + `HybridStemFPNNeck` | Upgrades #2 speed king (`vid_vit5_hhha_3d_iso_128m`): replaces `s16` transposed-conv upsampling with **true native `s4/s8` spatio-temporal `HyenaND` skips** feeding crisp `f4`/`f8` directly into FPN/decoder (ideal for `s8+s16` Feature-KD) while preserving the `768ch` 4-reg `ViT-5` core | **128.14M** | 113.44M | 2.16M | 8.98M | 3.55M | `6.09 MB/obj` |
| 15 | **`vid_vit5_hhha_wide_iso_128m`** | Pure isotropic `p=1×16×16` `ViT-5 (HHHA×3)`: **`D=896, depth=12, heads=14` (`head_dim=64`), `4` regs, 3D RoPE, `mlp=2.857` (`2560`)** + `SimpleFPNNeck(896)` | Wider Tensor-Core-saturated isotropic `ViT-5` (`25%` shallower depth, `10×256` hidden, `7×128` width) maximizing Blackwell throughput & Muon matrix conditioning — **new all-time fastest & leanest model across training & 1080p streaming!** | **128.52M** | 110.40M | 5.59M | 8.98M | 3.55M | `6.09 MB/obj` |

### Verified Blackwell Benchmarks — Single-GPU (`bench_models_wave11.json`) & 2-GPU `acorn` DDP (`eff_bs=8`, `Muon+conv1x1`)

Measured on **2× NVIDIA RTX PRO 6000 Blackwell Server Edition (96 GB)** (`PyTorch 2.14.0+cu132`, isolated `torch._dynamo.reset()`, **`recomp=0` on all 5 models**; single-GPU raw JSON in [bench_models_wave11.json](file:///home/catid/distill_vos/src/models/bench_models_wave11.json), R5/R6 single-GPU refs from [bench_models_wave6.json](file:///home/catid/distill_vos/src/models/bench_models_wave6.json)):

| Architecture | Params | **2-GPU `acorn` DDP (`B4×2=8`, `Muon+c1x1`, Reg)** | 1G Reg (`B4,T8`) | Eager `448×768` (`B2,T8`) | `384×640` Clip / Stream (Cache) | `480×854` Clip / Stream | Native `1080p` Stream (VRAM) | MOSE `K=20 @ 480p` (VRAM) |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| **`vid_vit5_hhha_wide_iso_128m`** *(W11)* | 128.52M | **724.87 ms (`11.04 c/s`, `42.04G`, `recomp=0`)** | **691.59 ms (`40.60G`)** | **818.59 ms (`48.70G`)** | **99.35 / 42.48** (`1.28×`) | **70.62 / 40.31** | **9.37 FPS (`4,926.4 MB`)** | **16.01 FPS (`3.13G`)** |
| **`vid_vit5_s8_hhha_128m`** *(W11)* | 128.14M | **924.03 ms (`8.66 c/s`, `58.27G`, `recomp=0`)** | 876.95 ms (`57.16G`) | 1,114.60 ms (`71.82G`) | 80.77 / 30.30 (`1.31×`) | 50.88 / 29.66 | 6.76 FPS (`7,307.4 MB`) | 13.90 FPS (`3.54G`) |
| **`vid_hhha_v2_rope_128m`** *(W11)* | 127.94M | **975.20 ms (`8.20 c/s`, `60.76G`, `recomp=0`)** | 922.06 ms (`58.89G`) | 1,134.99 ms (`74.08G`) | 80.93 / 30.34 (`1.30×`) | 51.01 / 29.24 | 6.86 FPS (`7,236.3 MB`) | 13.78 FPS (`3.55G`) |
| *ref: `vid_vit5_hhha_3d_iso_128m`* | *127.82M* | *753.03 ms (`10.62 c/s`, `44.41G`, `recomp=0`)* | *728.18 ms (`43.29G`)* | *—* | *94.13 / 34.70 (`1.29×`)* | *63.97 / 33.05* | *8.57 FPS (`5,474.4 MB`)* | *14.72 FPS (`3.23G`)* |
| *ref: `vid_hhha_st_heavy_128m`* | *128.80M* | *927.63 ms (`8.62 c/s`, `57.35G`, `recomp=0`)* | *857.84 ms (`55.88G`)* | *—* | *79.91 / 31.03 (`1.32×`)* | *50.52 / 29.72* | *7.27 FPS (`6,668.9 MB`)* | *13.92 FPS (`3.45G`)* |

### Wave 11 Engineering & Verification Highlights
- **New All-Time Speed & Efficiency Record (`vid_vit5_hhha_wide_iso_128m`)**: Sets campaign records in 2-GPU DDP training (**`11.04 c/s`, `42.04G`**, `+4.0%` faster than `vid_vit5_hhha_3d_iso_128m` and `+28.1%` faster than `vid_hhha_st_heavy_128m`), `384×640` clip/stream (`99.35 / 42.48 FPS`), native `1080p` streaming (**`9.37 FPS`, `4.93 GB`**), and MOSE `K=20 @ 480p` (**`16.01 FPS`, `3.13G`**), with `48.70G` eager VRAM at Stage-2 `448×768`.
- **Native `s4/s8` HyenaND + ViT-5 Core (`vid_vit5_s8_hhha_128m`)**: Trains slightly **faster than `vid_hhha_st_heavy_128m`** in 2-GPU DDP (`924.0 ms / 8.66 c/s` vs `927.6 ms / 8.62 c/s`) while feeding native `128ch`/`256ch` spatio-temporal HyenaND skips directly into `HybridStemFPNNeck` and the `768ch` 4-register `ViT-5` trunk (`92.2%` Muon with `conv1x1`).
- **DDP + AOTAutograd Pre-Hook Bug Fix (`src/models/st_blocks.py`)**: Caught and fixed a `GaussianModulationND` double-call in-place version-counter bug (`_clamp_direct_std_param_pre_hook`) under 2-GPU `DDP(static_graph=True)` + Regional Compile by fusing spatial and register tokens into a single `temporal_hyena.forward_clip` call (`100%` token-independent along `N`, halves SIREN/mask evals, 100% bit-exact checkpoint & streaming compatibility across all `ViT-5` models).
- **Full GPU Verification (`acorn` GPUs 0–1)**: `52/52` Wave-11 + champion regression tests PASSED + `47/47` post-`st_blocks.py`-fix re-verification PASSED + `23/23` `test_distill_stack.py` PASSED; Stage-2 `448×768` fwd+bwd (`0` unused params), `T=12 > W_t=8`, `1080p` streaming, MOSE `K=20 @ 480p` 0-OOM, `T=500, K=10` exact `0`-byte drift, and post-fix adversarial `130×214 T=10>W_t=4` static-cache FP32 parity (`2.32e-5–2.79e-5`) & `0.00e+00` future leakage verified on all 3 Wave-11 models.

---

## 9. Wave 12 Explicit `s16` Anchor Correspondence & Causal GDN2 Tri-Hybrid (`WAVE12_DISTILL_ARCH_NAMES`, `128M ± 2%`)

All 15 prior architectures (`DISTILL_ARCH_NAMES` `6`, `WAVE6_DISTILL_ARCH_NAMES` `4`, `WAVE7_DISTILL_ARCH_NAMES` `2`, `WAVE11_DISTILL_ARCH_NAMES` `3`) remain **100% intact and backward-compatible**. Wave 12 adds **4 strictly causal, video-native ~128M (`128.25M–128.91M`) factorial architectures** exposed via `WAVE12_DISTILL_ARCH_NAMES` and `SUPPORTED_DISTILL_ARCH_NAMES` (`19` total; unified `(128, 256, 256)` KD dims, `0` `use_quack=True`, `0` graph breaks, `0` steady-state & post-val regional-compile recompiles, `89.8%–90.1%` base Muon / `92.2%–92.3%` `conv1x1` Muon with `0` suspect leaks):

1. **`AnchorCorrS16` (`MemoryBankAttentionPropagatorCorr16`)**: Strictly `s16` (`nos8`, automatic `N <= 2048` spatial cap for `1080p` safety) 17-channel FP32 Frame-to-Anchor (9ch) + object-agnostic `O(1)`-in-`K` Frame-to-Prev (8ch) dual-softmax dense correspondence with learnable dustbin sinks, division-free dustbin-weighted displacement flow, tiny-object `[area, max]` mask warp, and exact FG-vs-BG margin. Subclasses `MemoryBankAttentionPropagator` directly (`+0.112M` params, `+0.48 MB/obj` `bf16` state -> `6.57 MB/obj << 12 MB/obj`, `0` duplicate `state_dict` keys, 100% `_apply_regional_compile` compatible, and `vid_hhha_corr16_128m` is 100% warm-startable from `vid_hhha_st_heavy_128m` with `strict=False`).
2. **`CausalSTGatedDeltaNetBlock` (`G_st`) + Tri-Hybrid Pyramid (`H-G-H-A`)**: Strictly causal pure-PyTorch Frame-Chunk Gated DeltaNet-2 (`arXiv:2605.22791`, `0` custom `sm_120` CUDA build blockers) with `4D²` bias-free Muon-eligible `wq/wk/wv/wo`, orthogonal 2D spatial RoPE, tiny-object write salience (`tr(G_t)=1 -> 0 <= G_t <= I` strictly contractive), decoupled retention/Householder-erase/write gates + occlusion-freezing frame visibility `v_t`, FP32 WY matrix recurrence, and `<0.1 MB/block` infinite-horizon matrix state `S_t` (cutting total `384×640` `bf16` backbone state by **`-27.15 MB`** from `232.22 MB` to `205.07 MB` while retaining memory beyond `window_t=8`).

| # | Architecture (`WAVE12_DISTILL_ARCH_NAMES`) | Shape / Dims | Key Structural Upgrade | Total Params | Backbone | Neck | Prop | Enc+Dec | Muon (`c1x1=F/T`) | `bf16` State (`bb / mem @ 384p`) |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| 16 | **`vid_hhha_corr16_128m`** | `vid_hhha_st_heavy_128m` `(128, 256, 512, 960)` + `AnchorCorrS16` | Isolates pure `AnchorCorrS16` geometric correspondence on R10 #1 `hhha`; 100% warm-start compatible with `hhha` | **128.91M** | 114.17M | 2.09M | 9.09M | 3.55M | `89.9% / 92.2%` | `232.22 MB / 6.57 MB/obj` |
| 17 | **`vid_vit5_s8_corr16_128m`** | `vid_vit5_s8_hhha_128m` `(128, 256 → 768×16)` + `AnchorCorrS16` | Bolts `AnchorCorrS16` directly onto R11 all-time DAVIS-17 champion (`63.41%`) `vid_vit5_s8_hhha_128m` | **128.25M** | 113.44M | 2.16M | 9.09M | 3.55M | `89.8% / 92.2%` | `262.35 MB / 6.57 MB/obj` |
| 18 | **`vid_hgha_trihybrid_128m`** | 4-stage `H-G-H-A` Tri-Hybrid `(128, 256, 576, 896)`, `heads=(4, 8, 9, 14)` (`head_dim=64`), `mlp=3.75` + `MemAttn-v1` | Isolates pure `G_st` infinite-horizon causal GDN2 backbone gain (`-27.15 MB` state, faster & leaner than `hhha`!) | **128.67M** | 114.04M | 2.09M | 8.98M | 3.55M | `90.1% / 92.3%` | **`205.07 MB / 6.09 MB/obj`** |
| 19 | **`vid_hgha_corr16_128m`** | 4-stage `H-G-H-A` Tri-Hybrid `(128, 256, 576, 896)` + `AnchorCorrS16` | Full ~128M analog of peer B300 #1 `CorrGDN2-v2`: infinite-horizon `G_st` + explicit `s16` `AnchorCorrS16` | **128.78M** | 114.04M | 2.09M | 9.09M | 3.55M | `90.0% / 92.3%` | **`205.07 MB / 6.57 MB/obj`** |

### Verified 2-GPU `acorn` Blackwell DDP & Deployment Inference Benchmarks (`bench_models_wave12.json`)

Measured on **2× NVIDIA RTX PRO 6000 Blackwell Server Edition (96 GB)** (`PyTorch 2.14.0+cu132`, `Muon+conv1x1`, Regional Compile, `DDP(static_graph=True)`, **`recomp=0`, `nan=0`, `unused=0`, `ddp_diff=0.00e+00` on ALL 6 models**; raw JSON in [bench_models_wave12.json](file:///home/catid/distill_vos/src/models/bench_models_wave12.json)):

| Architecture | Params (`Muon c1x1`) | **2G DDP `384×640` (`B4×2=8`)** | **2G DDP `448×768` (`B2×2=4`)** | `384×640` Stream (`K=1`) | `480×854` Stream (`K=1`) | MOSE `K=20 @ 480p` (VRAM) | Native `1080p` Stream (VRAM) |
|---|---:|---|---|---|---|---|---|
| **`vid_hgha_trihybrid_128m`** *(W12)* | 128.67M (`118.74M`) | **914.7 ms (`8.75 c/s`, `60.22G`, `recomp=0`)** | **759.2 ms (`5.27 c/s`, `44.38G`, `recomp=0`)** | 32.00 FPS (`1.72G`) | 30.58 FPS (`2.17G`) | **13.87 FPS (`3.96G`)** | **7.34 FPS (`6.15G`)** |
| **`vid_hgha_corr16_128m`** *(W12)* | 128.78M (`118.82M`) | **948.4 ms (`8.43 c/s`, `62.55G`, `recomp=0`)** | **795.6 ms (`5.03 c/s`, `46.59G`, `recomp=0`)** | 30.52 FPS (`1.73G`) | 29.12 FPS (`2.19G`) | 12.90 FPS (`4.02G`) | **7.21 FPS (`6.15G`)** |
| **`vid_hhha_corr16_128m`** *(W12)* | 128.91M (`118.83M`) | 962.6 ms (`8.31 c/s`, `62.78G`, `recomp=0`) | 803.1 ms (`4.98 c/s`, `46.74G`, `recomp=0`) | 31.37 FPS (`1.80G`) | 29.47 FPS (`2.32G`) | 12.96 FPS (`4.16G`) | 7.16 FPS (`6.83G`) |
| **`vid_vit5_s8_corr16_128m`** *(W12)* | 128.25M (`118.21M`) | 976.5 ms (`8.19 c/s`, `63.74G`, `recomp=0`) | 819.3 ms (`4.88 c/s`, `46.58G`, `recomp=0`) | 30.45 FPS (`1.87G`) | 29.20 FPS (`2.45G`) | 13.13 FPS (`4.25G`) | 6.61 FPS (`7.56G`) |
| *ref: `vid_hhha_st_heavy_128m`* | *128.80M (`118.74M`)* | *926.9 ms (`8.63 c/s`, `60.40G`, `recomp=0`)* | *—* | *32.83 FPS (`1.79G`)* | *30.69 FPS (`2.32G`)* | *13.93 FPS (`4.10G`)* | *7.29 FPS (`6.82G`)* |
| *ref: `vid_vit5_s8_hhha_128m`* | *128.14M (`118.13M`)* | *943.2 ms (`8.48 c/s`, `61.37G`, `recomp=0`)* | *—* | *31.95 FPS (`1.87G`)* | *30.62 FPS (`2.45G`)* | *14.13 FPS (`4.19G`)* | *6.73 FPS (`7.56G`)* |

### Wave 12 Engineering & Verification Highlights
- **Tri-Hybrid `H-G-H-A` Beats `HHHA` on Speed & VRAM**: `vid_hgha_trihybrid_128m` is **faster and leaner than `#1` `vid_hhha_st_heavy_128m`** across BOTH training (`8.75` vs `8.63 c/s`, `60.22G` vs `60.40G`) and `1080p` deployment (`7.34 FPS / 6.15G` vs `7.29 FPS / 6.82G`, `-0.67 GB` VRAM, `-233 MB` state) while adding infinite-horizon causal GDN2 recurrence (`t=0 -> t=13` verified recall, `T=50` contractivity).
- **Minimal `AnchorCorrS16` Overhead**: Explicit 17ch dual-softmax correspondence adds only **`+3.5%–3.8%`** training step time (`+33.3` to `+35.7 ms`), `+2.3–2.4G` training VRAM, and **`+0.00–0.01 GB`** `1080p` VRAM (via the automatic `N <= 2048` spatial cap!).
- **Critical Blackwell cuBLAS Contiguous-Stride Fixes Across All 19 Models (`src/models/video_backbones.py`, `src/models/st_blocks.py`, `src/models/temporal_mem_attn.py`)**: Caught and fixed two 100%-reproducible PyTorch 2.14 Blackwell `cublasGemmStridedBatchedEx` (`CUBLAS_STATUS_INTERNAL_ERROR` / `CUDA_ERROR_ILLEGAL_ADDRESS`) triggers on non-contiguous strided tensors: (1) adding `.contiguous()` to all 6 stem permutes (`VideoHybridPyramidBackbone`, `VideoViT5IsotropicBackbone`, `VideoViT5ConvStemBackbone`), `_mlp_frame_2d`, and `CausalSTConvBlock._spatial_mix`; and (2) adding `.contiguous()` to all permuted/sliced tensors entering `torch.matmul` / `torch.bmm` in `CausalSTGatedDeltaNetBlock` (`forward_clip` & `forward_step`) and `AnchorCorrS16` (`compute_correspondence_maps`), verified with a multi-model `T=50` `bf16` `128×128` streaming regression test (`test_wave12_gdn2_multi_model_bf16_streaming_t50_regression`).
- **Full GPU Verification (`acorn` GPUs 0–1)**: **86/86 PASSED** + post-`#352`-fix re-verification PASSED in `tests/test_models_128m.py` (covering all 19 models' param/quack checks, all 4 Wave-12 models' regional compile `0` steady-state & post-val recompiles, `0` graph breaks on `AnchorCorrS16` & `G_st`, `0` Muon leaks `c1x1=F/T`, `0.0` future leakage, `<5e-4` FP32 streaming parity beyond `window_t` & `B=2,K=3` padded objects, `1px`/empty/full/`1080p`-cap/`stride=2` parity, `G_st` `T=14` infinite-horizon recall + `T=50` contractivity, `448×768`/`T=12`/`1080p`, MOSE `K=20`, `T=500, K=10` exact `0`-byte drift, and multi-model `T=50` `bf16` `128×128` streaming regression) + **6/6** 2-GPU `acorn` DDP `384×640` & **4/4** Stage-2 `448×768` benchmarks (`recomp=0`, `nan=0`, `unused=0`, `ddp_diff=0.00e+00`).

---

## 10. Wave 13 `ViT5-S8` Tri-Hybrid (`H-G-H-A` w/ Register Readout) & `IterCorr2Pass` Refiner (`WAVE13_DISTILL_ARCH_NAMES`, `128M ± 0.3%`)

All 19 prior architectures (`DISTILL_ARCH_NAMES` `6`, `WAVE6` `4`, `WAVE7` `2`, `WAVE11` `3`, `WAVE12` `4`) remain **100% intact and backward-compatible**. Following Round 12's historic breakthrough (`AnchorCorrS16` sweeping `#1–#4` all-time: `vid_vit5_s8_corr16_128m` **`66.51%` 5-ds / `67.88%` DAVIS / `73.89%` YTVOS** and `vid_hgha_corr16_128m` **`66.09%` 5-ds / `50.43%` MOSE #1 / `0.0866` flk**), Wave 13 adds **3 strictly causal, video-native ~128M (`128.11M–128.39M`) architectures** exposed via `WAVE13_DISTILL_ARCH_NAMES` and `SUPPORTED_DISTILL_ARCH_NAMES` (`22` total; unified `(128, 256, 256)` KD dims, `0` `use_quack=True`, `0` graph breaks, `0` steady-state & post-val regional-compile recompiles, `89.7%–89.9%` base Muon / `92.1%–92.3%` `conv1x1` Muon with `0` suspect leaks):

1. **`CausalSTGatedDeltaNetBlock` Register Query-Only Readout (`src/models/st_blocks.py` + `VideoViT5ConvStemBackbone`)**: Extends `G_st` so isotropic `ViT-5` trunks with `num_registers=4` (`vid_vit5_s8_hgha_*`) let register tokens query infinite-horizon associative matrix state `S_t` (`ro_mem = rq @ S_t`) with **0 extra parameters and 0 extra streaming state bytes**, while spatial tokens exclusively write `G_t, U_t` (preserving exact `tr(G_t)==1.0`, strict contractivity `0 <= G_t <= I`, exact `0.0` spatial pollution, bit-for-bit identity when `regs is None`, and **`-36.3 MB`** leaner `384×640` `bf16` backbone state than `vid_vit5_s8`: `226.0 MB` vs `262.3 MB`).
2. **`IterCorr2PassMaskDecoder` (`src/models/components.py` + `MemoryBankAttentionPropagatorCorr16`)**: Subclasses `SharedHighResMaskDecoder` directly (`0` duplicate `state_dict` keys, automatic `_apply_regional_compile` fusion inside `student.mask_decoder`, **`+0.140M` params**, **`0B` extra streaming state**). After Pass-1 coarse `s4` decode, Pass 2 runs multi-object log-space Bayes competition (`p_self`, `p_other`, boundary uncertainty `4*p*(1-p)`, clamped coarse logit) + `O(HW)` NaN-proof FP32 FG / global-BG / **5×5 local-ring BG** cosine prototypes at `s8` (`64d`) and `s4` (`48d`) -> lightweight `s4` boundary refiner (`Conv3x3 + GN + GELU + ResBlock2D(64) + Conv1x1`) gated by zero-init `refine_gamma` (`_no_muon=True, _no_weight_decay=True`, `wd=0.0`; `refine_head` `_no_muon=True`). Guarantees **exact `0.00e+00` Step-0 warm-start parity** from `vid_vit5_s8_corr16_128m` / `vid_vit5_s8_hgha_corr16_128m`, `<1e-6` padded/unseen object invariance, `0` Step-1 `None` grads, and 100% active Step-2 gradients.

| # | Architecture (`WAVE13_DISTILL_ARCH_NAMES`) | Shape / Dims | Key Structural Upgrade | Total Params | Backbone | Neck | Prop | Enc+Dec | Muon (`c1x1=F/T`) | `bf16` State (`bb / mem @ 384p`) |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| 20 | **`vid_vit5_s8_hgha_corr16_128m`** | Native `s4/s8` HyenaND `(128, 256)` + `s16` `ViT-5` **`H-G-H-A×4`** (`D=768, 4 regs, mlp=3.25 / h=2496`) + `AnchorCorrS16` | Marries R12 `#1` DAVIS/5-ds `vit5_s8_corr16` with `#1` MOSE/flk `H-G-H-A` (`G_st` register readout, `-36.3 MB` state, **faster & leaner than BOTH W12 champions!**) | **128.11M** | 113.30M | 2.16M | 9.09M | 3.55M | `89.9% / 92.3%` | **`226.0 MB / 6.57 MB/obj`** |
| 21 | **`vid_vit5_s8_itercorr_128m`** | `vid_vit5_s8_corr16_128m` (`HHHA×4`, `mlp=3.0 / h=2304`) + **`IterCorr2PassMaskDecoder`** | Adds Pass-2 multi-object competition + `s8/s4` FG/BG/5×5-ring-BG prototype boundary refiner (**exact `0.00e+00` warm-start from `vid_vit5_s8_corr16_128m`**) | **128.39M** | 113.44M | 2.16M | 9.09M | 3.69M | `89.7% / 92.1%` | `262.3 MB / 6.57 MB/obj` |
| 22 | **`vid_vit5_s8_hgha_itercorr_128m`** | Native `s4/s8` HyenaND + `s16` `ViT-5` **`H-G-H-A×4`** (`h=2496`) + `AnchorCorrS16` + **`IterCorr2PassMaskDecoder`** | Full Wave-13 synthesis: infinite-horizon `G_st` + `AnchorCorrS16` + `IterCorr2Pass` (**faster than W12 `#1` in training & `1080p`**, exact `0.00e+00` warm-start from `#20`) | **128.25M** | 113.30M | 2.16M | 9.09M | 3.69M | `89.8% / 92.2%` | **`226.0 MB / 6.57 MB/obj`** |

### Verified 2-GPU `acorn` Blackwell DDP & Deployment Inference Benchmarks (`bench_models_wave13.json`)

Measured on **2× NVIDIA RTX PRO 6000 Blackwell Server Edition (96 GB)** (`PyTorch 2.14.0+cu132`, `Muon+conv1x1`, Regional Compile, `DDP(static_graph=True)`, post-`480×854`-val `_preserve_training_caches` verified **`recomp=0`, `nan=0`, `unused=0`, `ddp_diff=0.00e+00` on ALL 8 DDP runs**; inference timed with `enable_static_filter_cache()` & active `refine_gamma=0.25`, `0B` state drift; raw JSON in [bench_models_wave13.json](file:///home/catid/distill_vos/src/models/bench_models_wave13.json)):

| Architecture | Params (`Muon c1x1`) | **2G DDP `384×640` (`B4×2=8`)** | **2G DDP `448×768` (`B2×2=4`)** | `384×640` Stream (`K=1`) | `480×854` Stream (`K=1`) | MOSE `K=20 @ 480p` (VRAM) | Native `1080p` Stream (VRAM) |
|---|---:|---|---|---|---|---|---|
| **`vid_vit5_s8_hgha_corr16_128m`** *(W13)* | 128.11M (`118.21M`) | **948.4 ms (`8.44 c/s`, `63.18G`, `recomp=0`)** | **778.6 ms (`5.14 c/s`, `46.41G`, `recomp=0`)** | 31.32 FPS (`1.22G`) | 29.61 FPS (`1.72G`) | **12.94 FPS (`3.51G`)** | **6.94 FPS (`6.13G`)** |
| **`vid_vit5_s8_hgha_itercorr_128m`** *(W13)* | 128.25M (`118.23M`) | **967.7 ms (`8.27 c/s`, `65.01G`, `recomp=0`)** | **806.1 ms (`4.96 c/s`, `47.76G`, `recomp=0`)** | 29.87 FPS (`1.22G`) | 28.51 FPS (`1.72G`) | 12.19 FPS (`3.71G`) | **6.85 FPS (`6.14G`)** |
| **`vid_vit5_s8_itercorr_128m`** *(W13)* | 128.39M (`118.23M`) | 1003.0 ms (`7.98 c/s`, `66.36G`, `recomp=0`) | 837.7 ms (`4.78 c/s`, `48.75G`, `recomp=0`) | 30.02 FPS (`1.32G`) | 28.77 FPS (`1.91G`) | 12.21 FPS (`3.90G`) | 6.52 FPS (`6.99G`) |
| *ref: `vid_hgha_corr16_128m`* *(W12 #2)* | *128.78M (`118.82M`)* | *953.4 ms (`8.39 c/s`, `63.25G`, `recomp=0`)* | *795.6 ms (`5.03 c/s`, `46.59G`)* | *31.45 FPS (`1.15G`)* | *29.13 FPS (`1.62G`)* | *12.86 FPS (`3.45G`)* | *7.20 FPS (`5.58G`)* |
| *ref: `vid_vit5_s8_corr16_128m`* *(W12 #1)* | *128.25M (`118.21M`)* | *985.6 ms (`8.12 c/s`, `64.53G`, `recomp=0`)* | *819.3 ms (`4.88 c/s`, `46.58G`)* | *31.50 FPS (`1.30G`)* | *29.65 FPS (`1.88G`)* | *12.74 FPS (`3.68G`)* | *6.60 FPS (`6.97G`)* |

### Wave 13 Engineering & Verification Highlights
- **`vid_vit5_s8_hgha_corr16_128m` Beats BOTH R12 Champions on Speed & VRAM**: Trains faster and leaner than BOTH `vid_vit5_s8_corr16_128m` (`948.4` vs `985.6 ms`, **`+3.9%` c/s**, **`-1.35G`** VRAM; `448×768`: `778.6` vs `819.3 ms`, **`+5.3%` c/s**) and `vid_hgha_corr16_128m` (`948.4` vs `953.4 ms`), leads MOSE `480p K=20` (**`12.94 FPS / 3.51G`**), and speeds up `1080p` streaming **`+5.2%`** (`6.94` vs `6.60 FPS`) with **`-0.84 GB` VRAM** (`6.13G` vs `6.97G`) and **`-310.5 MB` state** (`1961.8` vs `2272.3 MB`).
- **Tiny `IterCorr2Pass` Cost (`+1.8%` DDP, `0B` State)**: Pass-2 multi-object competition + `s8/s4` FG/BG/5×5-ring-BG cosine prototypes adds only **`+17.4 ms` (`+1.76%`)** on `vid_vit5_s8_corr16` (`985.6 → 1003.0 ms`) and **`+0.02 GB`** `1080p` VRAM (`6.97 → 6.99G`), so full combo **`vid_vit5_s8_hgha_itercorr_128m`** STILL beats W12 `#1` `vid_vit5_s8_corr16_128m` in BOTH training (`967.7` vs `985.6 ms`, `8.27` vs `8.12 c/s`; `448×768`: `806.1` vs `819.3 ms`) AND `1080p` streaming (`6.85` vs `6.60 FPS`, **`-0.83 GB`** VRAM)!
- **Full Blackwell GPU Verification (`acorn` GPUs 0–1)**:
  - **`41/41` PASSED under `CUDA_LAUNCH_BLOCKING=1`** across all 3 Wave-13 models (`test_models_128m.py`: `0` `use_quack=True`, temporal mixing + `0.0` future leakage, `<5e-4` FP32 clip==stream parity beyond `W_t`, static filter cache parity + `.train()` invalidation, `bf16` state preservation, non-divisible `130×214` fwd+bwd `0` unused params, `predict_video` pre-entry suppression, regional compile `0` steady/post-val recompiles, MOSE `K=20` 0-OOM, MOSE `T=500, K=10` `0B` drift, `448×768`/`T=12`/`1080p`, `G_st` register isolation/`T=14` recall/contiguity/`0` graph breaks, `IterCorr2Pass` `0.00e+00` identity/padded+unseen invariance/edge cases/contiguity/`0` graph breaks, exact `0.00e+00` warm-start parity, 2-step grad audit + `0` Muon leaks `c1x1=F/T`, and consecutive multi-model `T=50 bf16 128×128` cuBLAS stress regression with active `refine_gamma=0.25`).
  - **`13/13` Wave-11/12 & 22-model registry regression PASSED** + **`137/137` baseline/Wave-6–12 functional tests PASSED** + **`8/8` 2-GPU `acorn` DDP benchmarks** (`recomp=0, nan=0, unused=0, ddp_diff=0.00e+00`) + **`5/5` deployment inference suites** (`finite=True, 0B` drift).


---

## 11. Wave 14 Occlusion-Protected `MFBankCorr16` & Prompt-Pinned `SPRINT` `AsymKV` (`WAVE14_DISTILL_ARCH_NAMES`, `128M ± 0.8%`)

All 22 prior architectures (`DISTILL_ARCH_NAMES` `6`, `WAVE6` `4`, `WAVE7` `2`, `WAVE11` `3`, `WAVE12` `4`, `WAVE13` `3`) remain **100% intact and backward-compatible**. Following Round 13 (`100/100` clean runs: `#1 vid_vit5_s8_corr16_128m` **`66.86%` 5-ds / `69.37%` DAVIS / `74.12%` YTVOS / `70.64%` AL-v2**, `#2 vid_hgha_corr16_128m + Spectral-μP` **`66.51%` 5-ds**, `#3 vid_hhha_corr16_128m` **`50.95%` MOSE #1**, `#4 vid_vit5_s8_itercorr_128m` **`+0.26` 5-ds pure `IterCorr2Pass` / `71.07%` AL-v1 #1**; and finding that `G_st` thrives in our 4-stage pyramid while isotropic `s16` favors `HHHA` or `SPRINT`), Wave 14 adds **3 strictly causal, video-native ~128M (`128.02M–128.98M`) architectures** exposed via `WAVE14_DISTILL_ARCH_NAMES` and `SUPPORTED_DISTILL_ARCH_NAMES` (`25` total; unified `(128, 256, 256)` KD dims, original `GroupNorm` preserved — NO `RMSNorm2D`, `0` `use_quack=True`, `0` graph breaks, `0` steady-state & post-val regional-compile recompiles, `89.7%–90.0%` base Muon / `92.1%–92.4%` `conv1x1` Muon with `0` suspect leaks):

1. **`MFBankCorr16` (`MemoryBankAttentionPropagatorMFCorr16`, `src/models/temporal_mem_attn.py`)**: Subclasses `AnchorCorrS16` & `MemoryBankAttentionPropagatorCorr16` directly (`+0.062M` params, `+0.24 MB/obj` `bf16` state -> `6.81 MB/obj << 12 MB/obj`, `0` duplicate `state_dict` keys). Adds **25 zero-gated channels** (`mf_q_gamma`, `mf_out_gamma` initialized at `0.0` with `_no_muon=True, _no_weight_decay=True`) on top of the exact 17ch `AnchorCorrS16` path: (a) **10ch occlusion-frozen `t_prev_vis` bank** (updates ONLY when `has_prompt | (max_p >= 0.35 & area_s16 >= 0.20)`, freezing the last cleanly visible object appearance & mask across multi-frame MOSE occlusions while tracking `prev_vis_age`!), and (b) **15ch `7×7` Local 4D Correlation Volume (`r=3`, `49` offsets)** between `t` and `t-1` with explicit out-of-bounds valid-neighbor masking (`-1e4` so border pixels never attend to zero padding!), sub-pixel local displacement flow, warped local masks, and `1×1` learned 8D correlation embedding (`_no_muon=True`). Guarantees **exact `0.00e+00` Step-0 warm-start parity** from `vid_vit5_s8_corr16_128m`, `vid_vit5_s8_itercorr_128m`, AND `vid_hgha_corr16_128m`.
2. **`CausalSTAsymKVAttentionBlock` (`A_asym`, `src/models/st_blocks.py`) + `SPRINT 2H:2G:4A` (`H_st - G_st - A_asym - A_asym × 4`)**: Prompt-Pinned Asymmetric-KV 3D-RoPE Full Attention (`kv_stride=2`) that keeps **Frame 0 permanently pinned at full `1×` resolution (`H×W + R`)** while `2×2` average-pooling `t >= 1` K/V (`ceil(H/2)×ceil(W/2) + R`) with exact pooled-centroid 3D RoPE (`0.5 * (2i + 0.5)`) and shared `_BLOCK_CAUSAL_MASK_CACHE` (`0` edits to `train_distill.py`!). Cuts attention FLOPs & KV cache **`~2.9×`** and cuts total `384×640` `bf16` backbone state by **`-95.23 MB`** (`167.12` vs `262.35 MB`) and `1080p` streaming state by **`-812 MB`** (`1460.4` vs `2272.8 MB`) while doubling full-attention depth (`4 → 8` layers) inside the same `128.02M` budget!

| # | Architecture (`WAVE14_DISTILL_ARCH_NAMES`) | Shape / Dims | Key Structural Upgrade | Total Params | Backbone | Neck | Prop | Enc+Dec | Muon (`c1x1=F/T`) | `bf16` State (`bb / mem @ 384p`) |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| 23 | **`vid_vit5_s8_mfcorr16_128m`** | Native `s4/s8` HyenaND `(128, 256)` + `s16` `ViT-5` `HHHA×4` (`D=768, 4 regs, mlp=3.0 / h=2304`) + **`MFBankCorr16`** + `IterCorr2Pass` | Cleanest 1-variable Wave-14 upgrade onto R13 `#1` `vit5_s8` (**exact `0.00e+00` warm-start from `vid_vit5_s8_corr16_128m` OR `vid_vit5_s8_itercorr_128m`**) | **128.45M** | 113.44M | 2.16M | 9.15M | 3.69M | `89.7% / 92.1%` | `262.35 MB / 6.81 MB/obj` |
| 24 | **`vid_vit5_s8_sprint_mfcorr16_128m`** | Native `s4/s8` HyenaND `(128, 256)` + `s16` `ViT-5` **`SPRINT 2H:2G:4A`** (`H_st-G_st-A_asym-A_asym×4`, `mlp=3.5 / h=2688`) + **`MFBankCorr16`** + `IterCorr2Pass` | Doubles global attention (`4→8` Prompt-Pinned `AsymKV` layers) + `G_st` + `MFBankCorr16` + `IterCorr2Pass`; **fastest & leanest model across training, `448×768`, MOSE `K=20` & `1080p`!** | **128.02M** | 113.01M | 2.16M | 9.15M | 3.69M | `90.0% / 92.4%` | **`167.12 MB / 6.81 MB/obj`** |
| 25 | **`vid_hgha_mfcorr16_128m`** | 4-stage multi-width `H-G-H-A` pyramid `(128, 256, 576, 896)`, `heads=(4, 8, 9, 14)`, `mlp=3.75` + **`MFBankCorr16`** + `IterCorr2Pass` | Brings `MFBankCorr16` + `IterCorr2Pass` to R13 `#2` multi-width `H-G-H-A` pyramid (**exact `0.00e+00` warm-start from `vid_hgha_corr16_128m`**) | **128.98M** | 114.04M | 2.09M | 9.15M | 3.69M | `89.9% / 92.2%` | `205.07 MB / 6.81 MB/obj` |

### Verified 2-GPU `acorn` Blackwell DDP & Deployment Inference Benchmarks (`bench_models_wave14.json`)

Measured on **2× NVIDIA RTX PRO 6000 Blackwell Server Edition (96 GB)** (`PyTorch 2.14.0+cu132`, `Muon+conv1x1`, Regional Compile, `DDP(static_graph=True)`, active `refine_gamma=mf_q_gamma=mf_out_gamma=0.25`, post-`480×854`-val `_preserve_training_caches` verified **`recomp=0`, `nan=0`, `unused=0`, `ddp_diff=0.00e+00` on ALL 8 DDP runs**; inference timed with `enable_static_filter_cache()`, `0B` state drift, `finite=True` on ALL 20 scenarios; raw JSON in [bench_models_wave14.json](file:///home/catid/distill_vos/src/models/bench_models_wave14.json)):

| Architecture | Params (`Muon c1x1`) | **2G DDP `384×640` (`B4×2=8`)** | **2G DDP `448×768` (`B2×2=4`)** | `384×640` Stream (`K=1`) | `480×854` Stream (`K=1`) | MOSE `K=20 @ 480p` (VRAM) | Native `1080p` Stream (VRAM) |
|---|---:|---|---|---|---|---|---|
| **`vid_vit5_s8_sprint_mfcorr16_128m`** *(W14)* | 128.02M (`118.27M`) | **942.8 ms (`8.49 c/s`, `64.49G`, `recomp=0`)** | **796.7 ms (`5.02 c/s`, `47.42G`, `recomp=0`)** | 27.56 FPS (`1.07G`) | 26.57 FPS (`1.44G`) | **11.40 FPS (`3.42G`)** | **7.65 FPS (`4.68G`)** |
| **`vid_hgha_mfcorr16_128m`** *(W14)* | 128.98M (`118.87M`) | 1015.2 ms (`7.88 c/s`, `66.97G`, `recomp=0`) | 863.3 ms (`4.63 c/s`, `50.24G`, `recomp=0`) | 27.64 FPS (`1.15G`) | 26.39 FPS (`1.61G`) | 11.32 FPS (`3.84G`) | 7.08 FPS (`5.55G`) |
| **`vid_vit5_s8_mfcorr16_128m`** *(W14)* | 128.45M (`118.27M`) | 1040.7 ms (`7.69 c/s`, `67.98G`, `recomp=0`) | 870.5 ms (`4.60 c/s`, `50.13G`, `recomp=0`) | 27.64 FPS (`1.30G`) | 26.48 FPS (`1.88G`) | 11.40 FPS (`3.89G`) | 6.51 FPS (`6.95G`) |
| *ref: `vid_hgha_corr16_128m`* *(W12 / R13 #2)* | *128.78M (`118.82M`)* | *949.0 ms (`8.43 c/s`, `62.87G`, `recomp=0`)* | *795.6 ms (`5.03 c/s`, `46.59G`)* | *30.03 FPS (`1.15G`)* | *28.79 FPS (`1.61G`)* | *12.58 FPS (`3.44G`)* | *7.24 FPS (`5.55G`)* |
| *ref: `vid_vit5_s8_itercorr_128m`* *(W13 #4)* | *128.39M (`118.23M`)* | *1000.5 ms (`8.00 c/s`, `65.84G`, `recomp=0`)* | *837.7 ms (`4.78 c/s`, `48.75G`)* | *29.21 FPS (`1.29G`)* | *27.81 FPS (`1.88G`)* | *11.82 FPS (`3.87G`)* | *6.42 FPS (`6.94G`)* |

### Wave 14 Engineering & Verification Highlights
- **`SPRINT 2H:2G:4A` + `MFBankCorr16` + `IterCorr2Pass` Sweeps Speed & Memory**: `vid_vit5_s8_sprint_mfcorr16_128m` trains **`+6.1%` faster & `-1.35G` leaner** than `vid_vit5_s8_itercorr_128m` (`942.8` vs `1000.5 ms`, `8.49` vs `8.00 c/s`) and even beats `vid_hgha_corr16_128m` (`942.8` vs `949.0 ms`) while packing **double global attention (`8` `A_asym` layers) + `MFBankCorr16` + `IterCorr2Pass`**, runs Stage-2 `448×768` at **`796.7 ms (5.02 c/s, 47.42G)`**, and crushes `1080p` deployment at **`7.65 FPS / 4.68G` (`+19.2%` faster, `-2.26 GB` VRAM, `-812 MB` state vs `vit5_s8_itercorr`)** and MOSE `K=20` at **`3.42 GB`** (lowest VRAM of all 5 models!).
- **Low `MFBankCorr16` Overhead (`+4.0%` DDP, `+0.24 MB/obj`)**: Adding `t_prev_vis` occlusion freeze + `7×7 Local4DCorr` adds only **`+40.2 ms`** on `vid_vit5_s8_itercorr` (`1000.5 → 1040.7 ms`), `+0.01 GB` `1080p` VRAM (`6.94 → 6.95G`), and `+0.24 MB/obj` `bf16` state (`6.57 → 6.81 MB/obj`), with **exact `0.00e+00` Step-0 warm-start parity** from all three R13 champions (`vid_vit5_s8_corr16_128m`, `vid_vit5_s8_itercorr_128m`, `vid_hgha_corr16_128m`).
- **Full Blackwell GPU Verification (`acorn` GPUs 0–1)**:
  - **`45/45` PASSED under `CUDA_LAUNCH_BLOCKING=1`** on `acorn` GPU 0 across all 3 Wave-14 models (`tests/test_models_128m.py`: `0` `use_quack=True`, temporal mixing + `0.0` future leakage, `<5e-4` FP32 clip==stream parity beyond `W_t` with active `0.25` gammas [`2.98e-6–3.46e-6`], static filter cache + `.train()` invalidation, `bf16` state preservation, non-divisible `130×214` fwd+bwd `0` unused params, regional compile `0` steady/post-val recompiles, MOSE `K=20` 0-OOM, MOSE `T=500, K=10` `0B` drift, `448×768`/`T=12`/`1080p`, `A_asym` permanent Frame-0 pinning + mid-past eviction + `5×7` parity + contiguity + `0` GB, `MFBankCorr16` `t_prev_vis` occlusion-freeze/reappearance + `7×7` border masking + `1080p`-cap + contiguity + `0` GB, exact `0.00e+00` warm-start on all 3 paths, 2-step grad audit + `0` Muon leaks `c1x1=F/T` + `wd=0.0` scalar gates, and consecutive multi-model `T=50 bf16 128×128` cuBLAS stress regression across Wave-12, Wave-13, AND Wave-14).
  - **`17/17` PASSED** on `acorn` GPU 1 (all 25 models in `test_all_6_models_parameter_matched_128m` + full Wave-12 & Wave-13 regressions) + **`8/8` 2-GPU `acorn` DDP benchmarks** (`recomp=0, nan=0, unused=0, ddp_diff=0.00e+00`) + **`20/20` deployment inference scenarios** (`finite=True, 0B` drift).

---

## 12. Wave 15 Architectures (`28` Total Models — `WAVE15_DISTILL_ARCH_NAMES`)

Directly targets **MOSE hard-occlusion & lookalike-distractor separation (`53.87%` vs `78.4%` teacher — our #1 remaining gap after Wave 14 broke `>70%` 5-ds at `70.21%` / `70.88%` TTA)** by adding two **zero-gate, exact `0.00e+00` Step-0 warm-startable** components atop all three Round-14 winners (`vid_hgha_mfcorr16_128m`, `vid_vit5_s8_mfcorr16_128m`, `vid_vit5_s8_sprint_mfcorr16_128m`) at **`+0.28%–+2.7%` 2G DDP latency** and **`+0.00 GB` streaming VRAM** overhead:

1. **`DiscMFBankCorr16` (`MemoryBankAttentionPropagatorDiscMFCorr16`, `+0.037M` params, `+0.01 MB/obj` `bf16` state)**:
   - Subclasses Wave-14 `MFBankCorr16` (`0` duplicate keys, zero-init `disc_q_gamma = disc_out_gamma = 0.0`).
   - **Per-object `D_p = 64` Online Discriminative Fast-Weight Matcher (`w_t, b_t, w_0, b_0, inv_var_0`, `388 B/obj`)**:
     - Prompt-frame (`t=0` / re-prompt) **Closed-Form Diagonal Ridge-LDA** (`1/D_p`-scaled ridge, exact `E[z²]-E[z]²` via `bmm` — zero `[B, K, N, D]` 4D VRAM bloat) + **2-step damped norm-bounded hard-negative Huber imprint** (`step_lr=0.60`) + exact hard-BG midpoint bias `b_0 = -0.5(s_fg + s_hbg)` (crushes 93%-cosine lookalike distractors while preserving target foreground!).
     - Online `t >= 1` **MIRAS-Yaad Hard-Negative Pseudo-Huber + ETTT Anchor-Elastic update** (`-lam_el*(w - w_0)`), strictly **frozen during MOSE occlusions (`~is_conf_vis`)**, unit-norm `||w||_2 == 1.0`, `|b| <= 2.0`, and `O(K)` `topk(2)` multi-object leave-one-out competition margins (padded/unseen invariant).
     - Prompt/online path gating (`run_imprint` / `run_online`, forced `True` inside `torch.compiler.is_compiling()`) + `0.0 * (disc_ridge_raw + disc_huber_raw + disc_eta_raw + disc_el_raw)` autograd safety anchor guarantees **0 graph breaks** and **0 unused DDP params** even on 1-frame, all-prompt, or all-prompt-dropped clips.
   - **Single-Kernel `O(HW)` `s16 → s8` Flow-Warped Prior (`_warp_prev_mask_s8`)**: warps fixed-shape `(2*h16, 2*w16)` `prev_prob_s8` using `has_prev`-averaged object-agnostic `u_flow_prev` with exact `align_corners=True` interval-ratio scaling `((h16-1)/h16)*(h8/(h8-1))` (odd `130×214` safe, `0B` state drift).
   - Emits `out["coarse_logits"]` (`[B, T, K+1, H4, W4]`) on `return_aux=True` seamlessly matching `HardVOSLoss --aux-pass1-weight` (`0` unused DDP params whether `aux_pass1_weight == 0.0` or `> 0.0`).
2. **`UncIterCorr2PassMaskDecoder` (`+0.029M` params, `0B` state, original `GroupNorm` intact — ZERO `RMSNorm2D`)**:
   - Subclasses `IterCorr2PassMaskDecoder` directly (`0` duplicate keys, zero-init `unc_refine_gamma = 0.0` → **exact `0.00e+00` Step-0 warm-start** across all 6 Wave-12/13/14→15 upgrade paths!).
   - Feeds Pass-1 Top-1 vs Top-2 multi-object margin uncertainty `u_margin = 1 - (p_top1 - p_top2)`, spatial probability gradient `|dx p| + |dy p|`, and `s8 → s4` flow-warped prior `[warped_prev_s4, warped_diff_4, flow_conf_s4]` into a compact `unc_dim=32` 2-conv GroupNorm refiner with learned sigmoid gate `(0.5 + u_margin) * sigmoid(unc_gate_head(u_feat)) * unc_delta_head(u_feat)`.

| # | Architecture (`WAVE15_DISTILL_ARCH_NAMES`) | Shape / Dims | Key Structural Upgrade | Total Params | Backbone | Neck | Prop | Enc+Dec | Muon (`c1x1=F/T`) | `bf16` State (`bb / mem @ 384p`) |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| 26 | **`vid_vit5_s8_discmf_128m`** | Native `s4/s8` HyenaND + `s16` `ViT-5` `HHHA×4` (`D=768, 4 regs`) + `DiscMFBankCorr16` + `UncIterCorr2Pass` | Adds online Ridge-LDA/Yaad-ETTT fast weights + `O(HW)` flow-warped prior + uncertainty-gated Pass-2 & `coarse_logits` to R14 `#2` `vid_vit5_s8_mfcorr16_128m` (**exact `0.00e+00` warm-start from W12/W13/W14**) | **128.51M** | 113.44M | 2.16M | 9.19M | 3.72M | `89.6% / 92.1%` | `262.35 MB / 6.82 MB/obj` |
| 27 | **`vid_vit5_s8_sprint_discmf_128m`** | Native `s4/s8` HyenaND + `s16` **SPRINT `2H:2G:4A` (`8×A_asym` stride=2)** + `DiscMFBankCorr16` + `UncIterCorr2Pass` | Adds Wave-15 `DiscMFBankCorr16` + `UncIterCorr2Pass` to R14 `#1` from-scratch 2G / `#1` flicker `vid_vit5_s8_sprint_mfcorr16_128m` (**exact `0.00e+00` warm-start**, `-95.2 MB` bb state!) | **128.09M** | 113.01M | 2.16M | 9.19M | 3.72M | `89.9% / 92.4%` | `167.12 MB / 6.82 MB/obj` |
| 28 | **`vid_hgha_discmf_128m`** | 4-Stage Multi-Width Pyramid `(128, 256, 576, 896)` `H-G-H-A` + `DiscMFBankCorr16` + `UncIterCorr2Pass` | Adds Wave-15 `DiscMFBankCorr16` + `UncIterCorr2Pass` to ALL-TIME `#1` R14 `70.21%` / `70.88%` TTA `vid_hgha_mfcorr16_128m` (**exact `0.00e+00` warm-start from `vid_hgha_{corr16,mfcorr16}_128m`**) | **129.04M** | 114.04M | 2.09M | 9.19M | 3.72M | `89.8% / 92.1%` | `205.07 MB / 6.82 MB/obj` |

### Verified 2-GPU `acorn` Blackwell DDP & Deployment Inference Benchmarks (`bench_models_wave15.json`)

Measured on **2× NVIDIA RTX PRO 6000 Blackwell Server Edition (96 GB)** (`PyTorch 2.14.0+cu132`, `Muon+conv1x1`, Regional Compile, `DDP(static_graph=True)`, active `0.25` Wave-15 gammas + `coarse_logits` loss, post-`480×854`-val `_preserve_training_caches` verified **`recomp=0`, `nan=0`, `unused=0`, `ddp_diff=0.00e+00` on ALL 7 DDP runs**; inference timed with `enable_static_filter_cache()`, `0B` state drift, `finite=True` on ALL 20 scenarios; raw JSON in [bench_models_wave15.json](file:///home/catid/distill_vos/src/models/bench_models_wave15.json)):

| Architecture | Params (`Muon c1x1`) | **2G DDP `384×640` (`B4×2=8`)** | **2G DDP `448×768` (`B2×2=4`)** | `384×640` Stream (`K=1`) | `480×854` Stream (`K=1`) | MOSE `K=20 @ 480p` (VRAM) | Native `1080p` Stream (VRAM) |
|---|---:|---|---|---|---|---|---|
| **`vid_vit5_s8_sprint_discmf_128m`** *(W15)* | 128.09M (`118.30M`) | **960.1 ms (`8.33 c/s`, `65.44G`, `recomp=0`)** | **815.6 ms (`4.90 c/s`, `48.05G`, `recomp=0`)** | 25.35 FPS (`1.05G`) | **25.89 FPS (`1.43G`)** | 10.74 FPS (**`3.42G`**) | **7.48 FPS (`4.69G`)** |
| **`vid_hgha_discmf_128m`** *(W15)* | 129.04M (`118.91M`) | 1041.5 ms (`7.68 c/s`, `67.90G`, `recomp=0`) | 884.0 ms (`4.53 c/s`, `50.82G`, `recomp=0`) | 26.15 FPS (`1.15G`) | 25.51 FPS (`1.61G`) | **10.91 FPS (`3.84G`)** | 6.94 FPS (`5.54G`) |
| **`vid_vit5_s8_discmf_128m`** *(W15)* | 128.51M (`118.30M`) | 1069.0 ms (`7.48 c/s`, `68.89G`, `recomp=0`) | 894.6 ms (`4.47 c/s`, `50.75G`, `recomp=0`) | **26.30 FPS (`1.29G`)** | 25.78 FPS (`1.88G`) | 10.75 FPS (`3.89G`) | 6.29 FPS (`6.94G`) |
| *ref: `vid_vit5_s8_sprint_mfcorr16_128m`* *(W14)* | *128.02M (`118.27M`)* | *957.4 ms (`8.36 c/s`, `64.52G`, `recomp=0`)* | *796.7 ms (`5.02 c/s`, `47.42G` — W14)* | *27.99 FPS (`1.06G`)* | *26.87 FPS (`1.43G`)* | *11.41 FPS (`3.42G`)* | *7.60 FPS (`4.69G`)* |
| *ref: `vid_vit5_s8_mfcorr16_128m`* *(W14)* | *128.45M (`118.27M`)* | *1040.7 ms (`7.69 c/s`, `67.98G` — W14)* | *870.5 ms (`4.60 c/s`, `50.13G` — W14)* | *27.54 FPS (`1.29G`)* | *26.45 FPS (`1.88G`)* | *11.34 FPS (`3.88G`)* | *6.46 FPS (`6.95G`)* |

### Wave 15 Engineering & Verification Highlights
- **Near-Zero Overhead After Pre-Experiment Optimization (`+0.28%–+2.7%` DDP, `+0.00 GB` Deploy VRAM)**: Gating `DiscMFBankCorr16.update_fast_weights` (`run_imprint` on prompt frames only, `run_online` on non-prompt frames only, `0` graph breaks) and streamlining `UncIterCorr2PassMaskDecoder` (`unc_dim=32` 2-conv GroupNorm refiner) cut `vid_vit5_s8_discmf_128m` 2G DDP latency from `1215.6 ms → 1069.0 ms` (`-146.6 ms`, only `+28.3 ms / +2.7%` & `+0.91 GB` vs W14 `mfcorr16`). **`vid_vit5_s8_sprint_discmf_128m`** runs **`960.1 ms (8.33 c/s, 65.44G)`** at `384×640` (`+2.7 ms / +0.28%` vs same-run W14 SPRINT `957.4 ms`) and **`815.6 ms (4.90 c/s, 48.05G)`** at `448×768`, while deploying at **`7.48 FPS / 4.69G`** (`1080p`) and **`10.74 FPS / 3.42G`** (MOSE `480p K=20`) with **`+0.01 MB/obj`** state (`6.82 vs 6.81 MB/obj`) and **`+0.00 GB`** deployment VRAM!
- **Full Blackwell GPU Verification (`acorn` GPUs 0–1)**:
  - **`44/44` PASSED under `CUDA_LAUNCH_BLOCKING=1`** on `acorn` GPU 0 across all 3 Wave-15 models (`tests/test_models_128m.py`: `0` `use_quack=True`, temporal mixing + `0.0` future leakage incl. `coarse_logits`, `<5e-4` FP32 clip==stream parity beyond `W_t` with all 6 active `0.25` gammas, static filter cache + `.train()` invalidation, `bf16` state preservation, non-divisible `130×214` fwd+bwd `0` unused params, regional compile `0` steady/post-val recompiles, MOSE `K=20` 0-OOM, MOSE `T=500, K=10` `0B` drift, `448×768`/`T=12`/`1080p`, `DiscMFBankCorr16` lookalike-distractor separation + occlusion freeze + 50-step unit-norm stability + Blackwell contiguity on EVERY `bmm` + `0` GB with `return_coarse=True`, `UncIterCorr2PassMaskDecoder` flow-warp shift sign + margin invariance + `0` GB, exact `0.00e+00` Step-0 warm-start across all 6 paths, 2-step + all-prompt grad audit + `coarse_logits` + `0` Muon leaks `c1x1=F/T` + `wd=0.0` on all 14 scalar gates/hyperparams, and consecutive multi-model `T=50 bf16 128×128` cuBLAS stress regressions across Wave-14 & Wave-15).
  - **`10/10` PASSED** on `acorn` GPU 1 (all 28 models in `test_all_6_models_parameter_matched_128m` + Wave-14 regressions) + **`6/6` live `HardVOSLoss` E2E integration checks** (`aux_pass1_weight=0.0` & `0.25`, `unused=0`) + **`7/7` 2-GPU `acorn` DDP benchmarks** (`recomp=0, nan=0, unused=0, ddp_diff=0.00e+00`) + **`20/20` deployment inference scenarios** (`finite=True, 0B` drift).

---

## 13. Wave 16 Architectures (`30` Total Models — `WAVE16_DISTILL_ARCH_NAMES`)

Directly targets **long-horizon MOSE occlusions (`100+` frames) & crowded multi-instance lookalike ID switches** atop our two Round-15 champions (`r15_stage2_448_champ_hgha_4g` `71.21%` 5-ds / `56.19%` M / `78.82%` Y raw and `r15_champ_sprint_discmf_4g` `70.08%` 5-ds / `71.14%` D / `54.38%` M from scratch) by upgrading `MemoryBankAttentionPropagatorDiscMFCorr16` → **`MemoryBankAttentionPropagatorObjPtr`** (`ObjPtrCrossAttnModule`, **`+0.764M` params**, **`8,796 B/obj = 0.0084 MB/obj << 0.02 MB/obj` `bf16` state**, **`+2.1%–+2.9%` 2G DDP latency**, **`+0.00–+0.02 GB` deployment VRAM**):

1. **SAM-2.1 Hierarchical Long-Horizon Temporal Object-Pointer Bank (`ObjPtrBank`, `M=16`, `0.0084 MB/obj`)**:
   - Stores permanent `t=0` `prompt_ptr` + `6` recent stride-1 pointers + `10` long-horizon stride-8 pointers (`16` historical `256d` pointers + normalized `(y, x)` spatial centroids + `no_obj_ptr` background sink), spanning **`100+` visible frames** across arbitrarily long MOSE occlusions.
   - Strictly **occlusion-frozen (`0.0` drift across 60-frame complete MOSE occlusion)** when `~is_conf_vis`, 100% resolution-independent (`0B` drift at `T=500`), and read via compact `ptr_attn_dim=128` spatial-to-pointer cross-attention gated by zero-init **`ptr_spatial_gamma = 0.0`** (`wd=0.0`, `_no_muon=True`).
2. **Masked `K`-Object Cross-Instance Negotiation (`ObjCrossAttn`)**:
   - Pre-norm multi-head self-attention + FFN across the `K` active object tokens (`[B, K, 256]`) with exact zero-leakage **`(active_i & active_j) | eye_k`** boolean masking (proven **`0.00e+00`** invariance to arbitrary padded/unseen slots, `<1e-5` `K`-object permutation equivariance, and safe `K=1` & all-inactive handling).
   - Feeds negotiated instance tokens back into spatial `readout` via `O(NK)` leave-one-out competitive prototype margin `[s_self, s_other_max, s_self - s_other_max]` + FiLM/additive broadcast gated by zero-init **`obj_cross_gamma = 0.0`** (`wd=0.0`, `_no_muon=True`) → **exact `0.00e+00` Step-0 warm-start** across ALL **5** Wave-12/14/15→16 paths (even with active `0.25` parent gammas!).

| # | Architecture (`WAVE16_DISTILL_ARCH_NAMES`) | Shape / Dims | Key Structural Upgrade | Total Params | Backbone | Neck | Prop | Enc+Dec | Muon (`c1x1=F/T`) | `bf16` State (`bb / mem @ 384p`) |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| 29 | **`vid_vit5_s8_sprint_objptr_128m`** | Native `s4/s8` HyenaND + `s16` **SPRINT `2H:2G:4A` (`8×A_asym` stride=2)** + `DiscMFBankCorr16` + **`ObjPtrBank (M=16) + ObjCrossAttn`** + `UncIterCorr2Pass` | Adds `100+`-frame SAM-2.1 `ObjPtrBank` + masked `K`-object `ObjCrossAttn` to R15 `#1` from-scratch D/M/2G `vid_vit5_s8_sprint_discmf_128m` (**exact `0.00e+00` warm-start from W14/W15**) | **128.85M** | 113.01M | 2.16M | 9.95M | 3.72M | `90.0% / 92.4%` | `167.12 MB / 6.82 MB/obj` |
| 30 | **`vid_hgha_objptr_128m`** | 4-Stage Multi-Width Pyramid `(128, 256, 576, 896)` `H-G-H-A` + `DiscMFBankCorr16` + **`ObjPtrBank (M=16) + ObjCrossAttn`** + `UncIterCorr2Pass` | Adds `100+`-frame SAM-2.1 `ObjPtrBank` + masked `K`-object `ObjCrossAttn` to ALL-TIME `#1` R15 `71.21%` 5/5-sweep `vid_hgha_discmf_128m` (**exact `0.00e+00` warm-start from W12/W14/W15**) | **129.81M** | 114.04M | 2.09M | 9.95M | 3.72M | `89.9% / 92.2%` | `205.07 MB / 6.82 MB/obj` |

### Verified 2-GPU `acorn` Blackwell DDP & Deployment Inference Benchmarks (`bench_models_wave16.json`)

Measured on **2× NVIDIA RTX PRO 6000 Blackwell Server Edition (96 GB)** (`PyTorch 2.14.0+cu132`, `Muon+conv1x1`, Regional Compile, `DDP(static_graph=(ga==1))`, ALL 8 Wave-13..16 gammas active `0.25` + `coarse_logits` loss, post-`480×854`-val `_preserve_training_caches` verified **`recomp=0`, `nan=0`, `unused=0`, `ddp_diff=0.00e+00` on ALL 7 DDP runs** — including native **`512×896 bs=1×4`**; inference timed with `enable_static_filter_cache()`, `0B` state drift, `finite=True` on ALL 16 scenarios; raw JSON in [bench_models_wave16.json](file:///home/catid/distill_vos/src/models/bench_models_wave16.json)):

| Architecture | Params (`Muon c1x1`) | **2G DDP `384×640` (`B4×2=8`)** | **2G DDP `448×768` (`B2×2=4`)** | **2G DDP `512×896` (`B1×4×2=8`)** | `384×640` Stream (`K=1`) | `480×854` Stream (`K=1`) | MOSE `K=20 @ 480p` (VRAM) | Native `1080p` Stream (VRAM) |
|---|---:|---|---|---|---|---|---|---|
| **`vid_vit5_s8_sprint_objptr_128m`** *(W16)* | 128.85M (`119.05M`) | **989.4 ms (`8.09 c/s`, `65.92G`, `recomp=0`)** | **842.9 ms (`4.75 c/s`, `48.37G`, `recomp=0`)** | **2847.4 ms (`2.81 c/s`, `35.20G`, `recomp=0`)** | **23.84 FPS (`1.06G`)** | **22.97 FPS (`1.43G`)** | **10.48 FPS (`3.43G`)** | **7.33 FPS (`4.69G`)** |
| **`vid_hgha_objptr_128m`** *(W16)* | 129.81M (`119.66M`) | 1063.0 ms (`7.53 c/s`, `68.40G`, `recomp=0`) | 919.3 ms (`4.35 c/s`, `51.17G`, `recomp=0`) | 2959.1 ms (`2.70 c/s`, `38.96G`, `recomp=0`) | 23.63 FPS (`1.15G`) | 21.82 FPS (`1.61G`) | 10.45 FPS (`3.84G`) | 6.91 FPS (`5.54G`) |
| *ref: `vid_vit5_s8_sprint_discmf_128m`* *(W15)* | *128.09M (`118.30M`)* | *961.3 ms (`8.32 c/s`, `65.40G`, `recomp=0`)* | *815.6 ms (`4.90 c/s`, `48.05G` — W15)* | *—* | *24.83 FPS (`1.06G`)* | *23.86 FPS (`1.43G`)* | *10.65 FPS (`3.41G`)* | *7.48 FPS (`4.69G`)* |
| *ref: `vid_hgha_discmf_128m`* *(W15)* | *129.04M (`118.91M`)* | *1041.5 ms (`7.68 c/s`, `67.90G` — W15)* | *884.0 ms (`4.53 c/s`, `50.82G` — W15)* | *—* | *24.74 FPS (`1.15G`)* | *24.35 FPS (`1.60G`)* | *10.70 FPS (`3.82G`)* | *6.92 FPS (`5.53G`)* |

### Wave 16 Engineering & Verification Highlights
- **Ultra-Low Overhead (`+2.1%–+2.9%` 2G DDP, `+0.00–+0.02 GB` Deploy VRAM, `0.0084 MB/obj` State)**: `vid_hgha_objptr_128m` adds only **`+21.5 ms (+2.1%)` & `+0.50 GB`** over W15 `vid_hgha_discmf_128m` (`1063.0` vs `1041.5 ms`) and runs native **`512×896 bs=1×4`** at **`2.70 c/s / 38.96G`** (`56 GB` VRAM headroom!). `vid_vit5_s8_sprint_objptr_128m` adds only **`+28.1 ms (+2.9%)` & `+0.52 GB`** (`989.4` vs `961.3 ms`), runs **`512×896 bs=1×4`** at **`2.81 c/s / 35.20G`**, and deploys at **`7.33 FPS / 4.69G`** (`1080p`) and **`10.48 FPS / 3.43G`** (MOSE `480p K=20`)!
- **Full Blackwell GPU Verification (`acorn` GPUs 0–1)**:
  - **`33/33` PASSED under `CUDA_LAUNCH_BLOCKING=1`** on `acorn` GPU 0 across both Wave-16 models (`tests/test_models_128m.py`: `0` `use_quack=True`, `0` `RMSNorm2D`, temporal mixing + `0.0` future leakage incl. `coarse_logits`, `<5e-4` FP32 clip==stream parity beyond `W_t` with all 8 active `0.25` gammas, static filter cache + `.train()` invalidation, true `bf16` state preservation, non-divisible `130×214` fwd+bwd `0` unused params, regional compile `0` steady/post-val recompiles, MOSE `K=20` 0-OOM, MOSE `T=500, K=10` `0B` drift, `448×768`/`T=12`/`1080p`, `ObjPtrBank` `160`-frame horizon + `60`-frame occlusion freeze `exact 0.0` drift + `<0.01 MB/obj`, `ObjCrossAttn` `0.00e+00` padded/unseen invariance + cross-instance interaction + permutation equivariance `<1e-5` + `K=1` safety, runtime `.is_contiguous()` on EVERY `bmm`/`SDPA`/`>=4D F.linear` + `0` graph breaks with `return_coarse=True`, exact `0.00e+00` Step-0 warm-start across all 5 paths, 2-step + all-prompt + `T=2`/`T=1` `HardVOSLoss(aux_p1=0.0 & 0.25)` grad audit + `0` Muon leaks `c1x1=F/T` + `wd=0.0` scalar/emb gates, `T=500` propagator stress `0B` drift, and consecutive multi-model `T=50 bf16 128×128` cuBLAS stress across Wave-15 & Wave-16).
  - **`4/4` PASSED** on `acorn` GPU 1 (all 30 models in `test_all_6_models_parameter_matched_128m`, spread `2.89% < 3.00%` + Wave-15 regressions) + explicit **`512×896` (`23.76G / 25.70G`, `unused=0`, `0B` drift) & `T=16` (`18.37G / 21.10G`, `unused=0`)** GPU verification + **`7/7` 2-GPU `acorn` DDP benchmarks** (`recomp=0, nan=0, unused=0, ddp_diff=0.00e+00`) + **`16/16` deployment inference scenarios** (`finite=True, 0B` drift).


---

## 14. Wave 17 Architectures (`32` Total Models — `WAVE17_DISTILL_ARCH_NAMES`)

Directly attacks **MOSE memory poisoning & distractor-switch error cascades** atop our Round-16 champions (`r16_stage2_448_mose_champ_sprint_4g` `72.09%` 5-ds RAW / `73.69%` DAVIS `80.9%`T / `57.73%` MOSE / `79.27%` YTVOS `91.2%`T, plus `r16_vit5_s8_sprint_objptr_srv` `66.89%` & `r16_hgha_objptr_srv` `66.83%`) by upgrading `MemoryBankAttentionPropagatorObjPtr` → **`MemoryBankAttentionPropagatorMemQuality`** (`MemQualityHead`, **`+0.044M = 43,615` params**, **`0B` extra `bf16` state vs Wave-16**, **`+1.25%–+2.37%` 2G DDP latency at `384p`/`448p`**, **`+0.05–+0.13 GB` training VRAM**):

1. **SAM-2.1 Learned Mask-Quality (`pred_iou`) & Visibility/Presence (`pred_occ`) Head (`MemQualityHead`, `+0.044M`, `0B` state)**:
   - Pools mask-weighted `256d` foreground readout `fg_vec` (strictly contiguous `bmm`) + **`14` geometric, correspondence, discriminative, and permanent-anchor-drift cues** (`[ptr_cos, ptr_l2, max_p, mean_p_fg, log_area, frac_high, ent_fg, grad_fg, anc_fg_cos, anc_dust, prev_dust, disc_prob, disc_margin, disc_agree]`) → `LayerNorm(270) → Linear(270, 128) → GELU → Linear(128, 64) → GELU → (iou_head, occ_head)`.
   - Emits locked Wave-17 aux contract on `return_aux=True`:
     - `out["pred_iou"]` (`[B, T, K]`, probability in `[0, 1]` via `sigmoid`), supervised by `SmoothL1` vs exact frame IoU.
     - `out["pred_occ"]` (`[B, T, K]`, raw visibility/presence logit where `sigmoid(pred_occ) = P(visible)`), supervised by unbiased Focal-BCE and wired into eval `HMM-Bayes`.
     - `out["disc_s16_feats"]` (`[B, T, 64, H16, W16]`, unit-L2 normalized dense `s16` features via `DiscMFBankCorr16.encode_disc_z_with_map` at zero extra compute) for hard-distractor contrastive margin supervision.
2. **Sign-Safe Zero-Init 4-Bank Memory Admission & Modulation Gate (`mem_qual_gate = 0.0`)**:
   - `q_score = pred_iou * sigmoid(pred_occ)`, `gate_s = tanh(mem_qual_gate)` (`d/dx|_0 == 1.0`, `wd=0.0`, `_no_muon=True`), soft write amplitude `write_scale = (1.0 + gate_s * (q_score - 0.5)).clamp(0.1, 1.5)`, and sign-safe hard admission threshold `eff_thresh = (0.35 * gate_s.clamp_min(0.0)).detach()`.
   - Gates **ALL 4 memory banks (`FIFO` spatial bank admission so occluded/corrupted masks never evict clean recent views, `ObjPtrBank`, `t_prev_vis`, and `DiscMF` fast weights)** while guaranteeing **exact `0.00e+00` Step-0 warm-start** across ALL **6** Wave-14/15/16→17 upgrade paths (and safe fallback when `mem_qual_gate <= 0` during early warmup).
   - Non-breaking `@torch.no_grad()` `predict_video(...) -> Tensor` populates detached FP32 `model._last_predict_occ` & `model._last_predict_iou` (`[B, T, K]`, matching `forward_clip` within `<5e-4`; `None` on non-Wave-17 models; never mutated inside `forward_clip`, `0` graph breaks).

| # | Architecture (`WAVE17_DISTILL_ARCH_NAMES`) | Shape / Dims | Key Structural Upgrade | Total Params | Backbone | Neck | Prop | Enc+Dec | Muon (`c1x1=F/T`) | `bf16` State (`bb / mem @ 384p`) |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| 31 | **`vid_vit5_s8_sprint_memiou_128m`** | Native `s4/s8` HyenaND + `s16` **SPRINT `2H:2G:4A` (`8×A_asym` stride=2)** + `DiscMFBankCorr16` + `ObjPtrBank (M=16) + ObjCrossAttn` + **`MemQualityHead`** + `UncIterCorr2Pass` | Adds SAM-2.1 `MemQualityHead` (`pred_iou` + `pred_occ` + 4-bank quality admission gate + `disc_s16_feats`) to R16 `72.09%` / `66.89%` SPRINT family (**exact `0.00e+00` warm-start from W14/W15/W16**) | **128.90M** | 113.01M | 2.16M | 9.99M | 3.72M | `90.0% / 92.4%` | `167.12 MB / 6.82 MB/obj` |
| 32 | **`vid_hgha_memiou_128m`** | 4-Stage Multi-Width Pyramid `(128, 256, 576, 896)` `H-G-H-A` + `DiscMFBankCorr16` + `ObjPtrBank (M=16) + ObjCrossAttn` + **`MemQualityHead`** + `UncIterCorr2Pass` | Adds SAM-2.1 `MemQualityHead` (`pred_iou` + `pred_occ` + 4-bank quality admission gate + `disc_s16_feats`) to R16 `71.55%` / `66.83%` `H-G-H-A` family (**exact `0.00e+00` warm-start from W14/W15/W16**) | **129.85M** | 114.04M | 2.09M | 9.99M | 3.72M | `89.9% / 92.2%` | `205.07 MB / 6.82 MB/obj` |

### Verified 2-GPU `acorn` Blackwell DDP & Deployment Inference Benchmarks (`bench_models_wave17.json`)

Measured on **2× NVIDIA RTX PRO 6000 Blackwell Server Edition (96 GB)** (`PyTorch 2.14.0+cu132`, `Muon+conv1x1`, Regional Compile, `DDP(static_graph=(ga==1))`, ALL 9 Wave-13..17 gates active `0.25` + `coarse_logits`/`pred_iou`/`pred_occ`/`disc_s16_feats` losses, post-`480×854`-val `_preserve_training_caches` verified **`recomp=0`, `nan=0`, `unused=0`, `ddp_diff=0.00e+00` on ALL 6 DDP runs** — including native **`512×896 bs=1×4`**; inference timed with `enable_static_filter_cache()`, `0B` state drift, `finite=True` on ALL 10 scenarios; raw JSON in [bench_models_wave17.json](file:///home/catid/distill_vos/src/models/bench_models_wave17.json)):

| Architecture | Params (`Muon c1x1`) | **2G DDP `384×640` (`B4×2=8`)** | **2G DDP `448×768` (`B2×2=4`)** | **2G DDP `512×896` (`B1×4×2=8`)** | `384×640` Stream (`K=1`) | `480×854` Stream (`K=1`) | `512×896` Stream (`K=1`) | MOSE `K=20 @ 480p` (VRAM) | Native `1080p` Stream (VRAM) |
|---|---:|---|---|---|---|---|---|---|---|
| **`vid_vit5_s8_sprint_memiou_128m`** *(W17)* | 128.90M (`119.10M`) | **1001.8 ms (`7.99 c/s`, `65.99G`, `recomp=0`)** | **859.2 ms (`4.66 c/s`, `48.49G`, `recomp=0`)** | **2991.7 ms (`2.67 c/s`, `35.26G`, `recomp=0`)** | **24.11 FPS (`1.06G`)** | **23.85 FPS (`1.43G`)** | **23.75 FPS (`1.62G`)** | **10.54 FPS (`3.56G`)** | **7.27 FPS (`4.81G`)** |
| **`vid_hgha_memiou_128m`** *(W17)* | 129.85M (`119.70M`) | 1158.3 ms (`6.91 c/s`, `68.53G`, `recomp=0`) | 941.1 ms (`4.25 c/s`, `51.27G`, `recomp=0`) | 3068.4 ms (`2.61 c/s`, `39.01G`, `recomp=0`) | 24.01 FPS (`1.15G`) | 23.34 FPS (`1.61G`) | 23.13 FPS (`1.85G`) | 10.53 FPS (`3.98G`) | 6.89 FPS (`5.70G`) |
| *ref: `vid_vit5_s8_sprint_objptr_128m`* *(W16)* | *128.85M (`119.05M`)* | *989.4 ms (`8.09 c/s`, `65.92G`, `recomp=0`)* | *842.9 ms (`4.75 c/s`, `48.37G`, `recomp=0`)* | *2847.4 ms (`2.81 c/s`, `35.20G`, `recomp=0`)* | *23.84 FPS (`1.06G`)* | *22.97 FPS (`1.43G`)* | *—* | *10.48 FPS (`3.43G`)* | *7.33 FPS (`4.69G`)* |
| *ref: `vid_hgha_objptr_128m`* *(W16)* | *129.81M (`119.66M`)* | *1063.0 ms (`7.53 c/s`, `68.40G`, `recomp=0`)* | *919.3 ms (`4.35 c/s`, `51.17G`, `recomp=0`)* | *2959.1 ms (`2.70 c/s`, `38.96G`, `recomp=0`)* | *23.63 FPS (`1.15G`)* | *21.82 FPS (`1.61G`)* | *—* | *10.45 FPS (`3.84G`)* | *6.91 FPS (`5.54G`)* |

### Wave 17 Engineering & Verification Highlights
- **Near-Zero Overhead (`+1.25%–+2.37%` DDP at `384p`/`448p`, `+0.05–+0.13 GB` Train VRAM, `0B` Extra State)**: `vid_vit5_s8_sprint_memiou_128m` adds only **`+12.4 ms (+1.25%)` & `+0.07 GB`** at `384×640` (`1001.8` vs `989.4 ms`) and **`+16.3 ms (+1.93%)` & `+0.12 GB`** at `448×768` (`859.2` vs `842.9 ms`) while deploying at **`7.27 FPS / 4.81G` (`1080p`)**, **`10.54 FPS / 3.56G` (MOSE `480p K=20`)**, and **`23.75 FPS / 1.62G` (`512×896`)** with **exact `0B` extra state** (`6.82 MB/obj @ 384p`, `12.73 MB/obj @ 512×896`, `ptr=8,796 B/obj`, `0B` drift across all 10 scenarios)!
- **Full Blackwell GPU Verification (`acorn` GPUs 0–1)**:
  - **`28/28` PASSED under `CUDA_LAUNCH_BLOCKING=1`** on `acorn` GPU 0 (`tests/test_models_128m.py`: all 32 models in `test_all_6_models_parameter_matched_128m`, spread **`2.93% < 3.00%`**, `0` `use_quack=True`, `0` `RMSNorm2D`, temporal mixing + `0.0` future leakage incl. `pred_iou`/`pred_occ`/`disc_s16_feats`/`coarse_logits`, `<5e-4` FP32 clip==stream parity beyond `W_t` with all 9 active `0.25` gammas, static filter cache + `.train()` invalidation, true `bf16` state preservation, non-divisible `130×214` fwd+bwd `0` unused params, MOSE `K=20` 0-OOM, MOSE `T=500, K=10` `0B` drift, `448×768`/`T=12`/`1080p`, `MemQualityHead` `0.00e+00` padded/unseen invariance + empty-mask safety + Step-0 identity + negative-gate safety + active 4-bank distractor blocking, runtime `.is_contiguous()` on EVERY `bmm`/`>=4D F.linear` + `0` graph breaks with `return_coarse=True & return_quality=True`, exact `0.00e+00` Step-0 warm-start across all 6 W14/W15/W16→W17 paths, `@torch.no_grad()` `predict_video` `_last_predict_occ`/`_last_predict_iou` hook parity & `None` on non-W17 parents, 2-step + all-prompt + `T=2`/`T=1` `HardVOSLoss` + `pred_iou`/`pred_occ`/`disc_s16_feats` grad audit + `0` Muon leaks `c1x1=F/T` + `wd=0.0` scalar gates, `T=500` propagator `0B` drift stress, and consecutive multi-model `T=50 bf16 128×128` cuBLAS stress across both Wave-17 models).
  - **`4/4` explicit high-res / long-clip fwd+bwd stress PASSED (`CUDA_LAUNCH_BLOCKING=1`, all 9 gates active)** on `acorn` GPU 1 (`512×896 T=8 K=3`: `53.20G / 57.29G`, `unused=0, nonfin=0`; `384×640 T=16 K=3`: `54.75G / 60.30G`, `unused=0, nonfin=0`) + **`6/6` 2-GPU `acorn` DDP benchmarks** (`recomp=0, nan=0, unused=0, ddp_diff=0.00e+00`) + **`10/10` deployment inference scenarios** (`finite=True, 0B` drift).
