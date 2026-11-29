# Open-World Video Segmentation Teacher Report (`facebook/sam2.1-hiera-large`)

> **Owner**: `teacher-scout` | **Hardware Benchmarked**: `work` GPUs 0–1 (`2× NVIDIA RTX PRO 6000 Blackwell Workstation Edition`, `98 GB` VRAM, `torch 2.14.0+cu132`, `transformers 5.24.0`, `CUDA 13.4`)
> **Storage Compliance**: 100% strictly under `/home/catid/distill_vos_env/{cache/hf,cache/torch,cache/triton,cache/inductor,tmp}` (`0` bytes in `/tmp` or `/scratch`).

---

## 1. Open-World Video Segmentation Teacher Survey & Selection

To distill into **~128M video-native HyenaND + Full Attention VOS students**, the teacher MUST satisfy four hard criteria:
1. **True Open-World Video Object Segmentation**: Mask-prompted temporal memory propagation across arbitrary object categories (NOT a closed-set COCO/ADE still-image segmenter).
2. **Large Teacher Capacity (`>= 200M` params)** with multi-scale dense feature maps (`1/4, 1/8, 1/16`) and crisp mask boundaries.
3. **Publicly Downloadable (Non-Gated)** with zero manual token approval and native `transformers 5.24.0` support.
4. **High Zero-Shot Ceiling** well above our prior 65M Edge VOS best (`81.27%` DAVIS-17, `67.78%` MOSE-dev, `81.94%` YTVOS-19-dev).

| Candidate Model (HuggingFace) | Params | Gated? | Weights Size | Video-Native VOS? | Open-World Promptable? | Verdict |
|---|---:|---|---:|---|---|---|
| **`facebook/sam2.1-hiera-large`** | **`224.45M`** | **No (`False`)** | **`857 MB`** (`safetensors`) | **Yes (`Sam2VideoModel`)** | **Yes (SA-1B + SA-V)** | **SELECTED (Best public open-world VOS teacher)** |
| `facebook/sam2-hiera-large` | `224.45M` | No (`False`) | `~857 MB` | Yes | Yes | Superseded by SAM 2.1 (improved occlusion/motion/boundaries) |
| `facebook/sam2.1-hiera-base-plus` | `80.8M` | No (`False`) | `~324 MB` | Yes | Yes | Too small (`< 128M` student size) |
| `facebook/sam3` / `facebook/sam3.1` | `>800M` | **Yes (`manual`)** | `3.5–6.9 GB` | Yes | Yes | **Blocked** (requires manual gated approval/token) |
| `facebook/dinov3-vitl16-pretrain-lvd1689m` | `~304M` | **Yes (`manual`)** | `~1.2 GB` | No (still image) | No (no mask head) | **Blocked & image-only** |
| `facebook/mask2former-swin-large-coco-panoptic` | `216M` | No (`False`) | `866 MB` | No (still image) | No (closed COCO) | **Rejected** (closed-set still-image only) |
| `tue-mps/coco_panoptic_eomt_large_640` | `~307M` | No (`False`) | `~1.2 GB` | No (still image) | No (closed COCO) | **Rejected** (closed-set still-image only) |

### Selected Teacher Breakdown: `facebook/sam2.1-hiera-large` (`224.447M` params)
- **HF Repo & Snapshot**: `facebook/sam2.1-hiera-large` (safetensors, `901` parameter tensors, **`857 MB`** total on disk in `/home/catid/distill_vos_env/cache/hf`).
- **Submodule Parameter Count**:
  - `vision_encoder` (Hiera-Large `[2, 6, 36, 4]` blocks, dims `[144, 288, 576, 1152]`, global attn blocks `[23, 33, 43]`, window sizes `[8, 4, 16, 8]` + 3-level FPN neck): **`212.703M`** (`94.8%`)
  - `memory_attention` (4-layer 2D-RoPE self-attn + temporal memory/pointer cross-attn, `hidden=256`, `mem_dim=64`, `num_maskmem=7`, `max_object_pointers=16`): **`5.922M`** (`2.6%`)
  - `mask_decoder` (2-layer Two-Way Transformer + high-res `s0/s1` skips + dynamic multimask stability + occlusion score head): **`4.215M`** (`1.9%`)
  - `memory_encoder` (stride-16 MaskDownSampler + 2× ConvNeXt MemoryFuser): **`1.385M`** (`0.6%`)
  - `prompt_encoder` + embeddings: **`0.222M`** (`0.1%`)
- **Normalization Parity**: Exact ImageNet mean `(0.485, 0.456, 0.406)` and std `(0.229, 0.224, 0.225)` — **100% identical** to `/home/catid/edge_video/src/data/vos_dataset.py` and `/home/catid/distill_vos/src/data/vos_dataset.py` (zero re-normalization overhead).

### Reproducible Multi-Host Cache Staging Command
Because `foureyes -> acorn` WAN is slow (`~0.9 MB/s`), each host downloads directly from HuggingFace (`~10s`, `857 MB`), with `cashew` optionally synced from `acorn` over `444 MB/s` LAN (already verified `6/6` hosts `HF_HUB_OFFLINE=1` by `@orchestrator-dev`):
```bash
source /home/catid/multidim_env/env.sh
mkdir -p /home/catid/distill_vos_env/{tmp,cache/hf,cache/torch,cache/triton,cache/inductor}
export TMPDIR=/home/catid/distill_vos_env/tmp
export HF_HOME=/home/catid/distill_vos_env/cache/hf
/home/catid/multidim_env/venv/bin/python -c \
  'from transformers import Sam2VideoModel; Sam2VideoModel.from_pretrained("facebook/sam2.1-hiera-large")'
```

---

## 2. Wrapper Architecture & Exact API (`/home/catid/distill_vos/src/teacher/`)

Files owned & verified:
- [teacher_wrapper.py](file:///home/catid/distill_vos/src/teacher/teacher_wrapper.py): `Sam2VideoTeacher`, `build_teacher`, `soft_aggregate_logits`, `TEACHER_FEATURE_DIMS = (256, 256, 256)`.
- [__init__.py](file:///home/catid/distill_vos/src/teacher/__init__.py): Public exports.
- [eval_teacher.py](file:///home/catid/distill_vos/src/teacher/eval_teacher.py): Canonical zero-shot VOS ceiling evaluator (`DAVIS-17`, `MOSE-dev`, `YTVOS-19-dev`, `AutoLabel-val`).
- [bench_teacher.py](file:///home/catid/distill_vos/src/teacher/bench_teacher.py): Latency/throughput/VRAM/compile profiler + online vs precompute cache analysis.
- [test_teacher.py](file:///home/catid/distill_vos/src/teacher/test_teacher.py): **11/11 pytest PASSED** (`29.77s` on `work` GPU 1).
- JSON result artifacts under [src/teacher/results/](file:///home/catid/distill_vos/src/teacher/results/).

### Exact Input/Output Contract

```python
from src.teacher import build_teacher, TEACHER_FEATURE_DIMS  # (256, 256, 256)

teacher = build_teacher(
    model_id="facebook/sam2.1-hiera-large",
    device="cuda:0",
    dtype=torch.bfloat16,
    teacher_hw=(768, 768),        # or (1024, 1024), (512, 512), (384, 640), or None
    non_overlap_masks=True,       # Meta official per-clip non-overlapping constraint (+0.77% DAVIS)
    logit_clamp=30.0,             # Finite KD safety: maps NO_OBJ_SCORE (-1024) -> -30.0 on seen slots
    compile_mode="default",       # Optional torch.compile on vision backbone+FPN (zero recompiles!)
    local_files_only=True,
)

# 1. Full Video Propagation + Multi-Scale Features + Temporal Memory Features
out = teacher(
    images,        # [B, T, 3, H, W] ImageNet-normalized
    prompt_masks,  # [B, T, K, H, W] binary {0, 1}
    has_prompt,    # [B, T, K] bool
    valid_obj,     # [B, K] bool (alias: valid_objects)
)
# Returns (all non-inference tensors, requires_grad=False, 100% safe for student autograd & torch.compile):
#   feat_4:             [B, T, 256, H//4,  W//4 ]  (Hiera-L FPN stride 1/4)
#   feat_8:             [B, T, 256, H//8,  W//8 ]  (Hiera-L FPN stride 1/8)
#   feat_16:            [B, T, 256, H//16, W//16]  (Hiera-L FPN stride 1/16, top-down fused 1/32+1/16)
#   mem_feat_16:        [B, T, K, 256, H//16, W//16] (per-object 4-layer 2D-RoPE MemoryAttention output)
#   scene_mem_feat_16:  [B, T, 256, H//16, W//16]  (active-object mean of mem_feat_16, fallback=feat_16)
#   mask_logits_4:      [B, T, K, H//4, W//4]      (per-object propagated binary logits at 1/4 res)
#   mask_logits:        [B, T, K, H, W]            (per-object propagated binary logits at input res)
#   logits:             [B, T, K+1, H, W]          (exact Bayes soft-aggregated [bg=0, obj_1..K])
#   object_score_logits:[B, T, K]                  (SAM 2.1 visibility/occlusion logits)
#   seen_objects:       [B, T, K] bool             (True on prompt frame and all subsequent frames)
#   supervise_objects:  [B, T, K] bool             (seen_objects & ~has_prompt — zero-leakage KD mask!)

# 2. Fast Batched Vision-Encoder Feature-Only Mode (B*T frames in one shot)
feats = teacher.extract_features(images)  # -> {feat_4, feat_8, feat_16}
```

### Spatial Alignment & Critical Systems Fixes Engineered into `Sam2VideoTeacher`
1. **Exact Pixel-Center Spatial Alignment**: All image, feature, and logit resizes use `F.interpolate(..., mode="bilinear", align_corners=False)` (with `antialias=True` on mask downsampling matching official SAM 2.1), preserving exact center mapping `(i + 0.5) / H_in == (j + 0.5) / H_out` across `1`, `1/4`, `1/8`, and `1/16` (verified to `<= 2.5 px` centroid drift and `> 0.90` IoU across all 4 quadrants).
2. **Zero GT Leakage & Strict Cross-Clip Batch Independence**:
   - `prompt_masks[b, t, k]` is **never read** whenever `~(has_prompt[b, t, k] & valid_obj[b, k])` (verified bit-for-bit `0.0` diff even when poisoning non-prompt mask entries with `NaN` or `1.0`).
   - Non-overlapping mask suppression (`keep_mask = (obj == max_obj) | (max_score <= 0)`) is computed strictly **within each clip `b`**, preventing any cross-batch contamination (verified bit-for-bit `0.0` diff under extreme clip-1 perturbation).
   - Moves tiny boolean control masks (`has_prompt`, `valid_obj`) to CPU once upfront -> **zero GPU->CPU sync stalls** inside the `t = 0 .. T-1` propagation loop; skips memory encoding on the final frame `t = T - 1`.
3. **Blackwell (`sm_120`, `cu132`) cuBLAS BF16 Fix**: HF `transformers 5.24.0`'s `Sam2VideoTwoWayTransformer.forward()` passes a non-contiguous 4D BF16 tensor `[M, 1, HW, C]` to `v_proj`, crashing `cublasGemmStridedBatchedEx` with `CUBLAS_STATUS_INTERNAL_ERROR` for `M >= 3` objects. Fixed via explicit contiguous `[M, 1, HW, C]` layout in both `memory_attention` and `mask_decoder`.
4. **`torch.compile` BF16 Triton `libdevice.isinf` Fix**: `Sam2SinePositionEmbedding.build_sine_position_embedding` triggers `triton.compiler.errors.CompilationError: KeyError: (triton.language.bfloat16)` via `libdevice.isinf(bf16)` under `torch 2.14` Inductor. Fixed by decoupling constant sine positional encodings (`_VisionNeckNoPE`, `_MemoryEncoderNoPE`), computing them once in FP32 and caching per `(fh, fw, device, dtype)` — making `torch.compile(mode="default")` 100% clean and eliminating dead-code matmul/softmax kernels in `Sam2MultiScaleAttention`!
5. **CUDA `gridDim` SDPA Overflow Guard**: At `1024×1024`, Hiera-L stage 0/1 creates `1,024` windows/frame; launching `B=8, T=8` (`64` frames) creates `65,536 > 65,535` window batches, triggering `cudaErrorInvalidValue` in SDPA. `_effective_vision_chunk_size(ht, wt)` automatically caps chunks at `<= 32,768` windows (`32` frames at `1024×1024`), preventing overflow AND reusing the exact `32`-frame compiled graph with zero recompiles!
6. **Offline `HF_HOME` Normalization & Autograd Safety**: Uses `@torch.no_grad()` (NOT `@torch.inference_mode()`) so teacher outputs are normal non-inference tensors compatible with student autograd & AOTAutograd, normalizes `cache_dir=HF_HOME -> <HF_HOME>/hub` for `train_distill.py` offline loading, and overrides `.train()` so the teacher stays permanently frozen in `eval()`.

---

## 3. Zero-Shot Teacher Ceilings (Full 4-Dataset Suite on `work` GPU 1)

Evaluated strictly at **exact native GT resolution** using `/home/catid/edge_video/src/metrics/vos_metrics.py` (`DAVIS-17` official `1:-1`, `YTVOS-19` / `MOSE` / `AutoLabel` `first_t+1:T`), zero GT leakage, `bf16`, `facebook/sam2.1-hiera-large` (`1024×1024`, `non_overlap_masks=True`):

| Benchmark Manifest | Videos | Frames | Objects | Teacher $\mathcal{J}\&\mathcal{F}$ | $\mathcal{J}$-Mean | $\mathcal{F}$-Mean | $\mathcal{J}$-Rec | $\mathcal{F}$-Rec | Flicker Err | Prior Best 65M Student | Headroom | Eval FPS (`work`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`val_davis17.json`** | `30` | `1,999` | `61` | **`91.06%`** | `87.80%` | `94.33%` | `94.98%` | `98.89%` | `0.0354` | `81.27%` | **`+9.79%`** | `28.38 fps` (`70.4s`) |
| **`val_autolabel.json`** | `100` | `1,903` | `1,269` | **`87.52%`** | `83.88%` | `91.16%` | `90.90%` | `93.65%` | `0.0578` | *(new)* | — | `10.60 fps` (`179.5s`) |
| **`val_ytvos19_dev.json`** | `200` | `5,390` | `366` | **`86.90%`** | `84.64%` | `89.15%` | `93.72%` | `94.66%` | `0.0511` | `81.94%` | **`+4.96%`** | `33.78 fps` (`159.6s`) |
| **`val_mose_dev.json`** | `150` | `9,742` | `398` | **`78.38%`** | `75.04%` | `81.72%` | `83.23%` | `86.01%` | `0.1016` | `67.78%` | **`+10.60%`** | `20.40 fps` (`477.5s`) |

### Teacher Resolution & Non-Overlap Ablation on Canonical DAVIS-2017 (`val_davis17.json`)

| Teacher Config | DAVIS-17 $\mathcal{J}\&\mathcal{F}$ | $\mathcal{J}$-Mean | $\mathcal{F}$-Mean | Flicker Err | Eval Time (`30` vids) | Eval FPS | $\Delta$ vs `1024` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`1024×1024` + `non_overlap`** | **`91.06%`** | **`87.80%`** | **`94.33%`** | **`0.0354`** | `70.4s` | `28.4 fps` | `0.00%` |
| `1024×1024` (no non-overlap) | `90.29%` | `87.07%` | `93.52%` | `0.0373` | `71.0s` | `28.2 fps` | `-0.77%` |
| **`768×768` + `non_overlap`** | **`88.44%`** | **`85.27%`** | **`91.60%`** | **`0.0392`** | `47.9s` | `41.7 fps` | **`-2.62%`** |
| **`512×512` + `non_overlap`** | **`85.10%`** | **`82.03%`** | **`88.16%`** | `0.0498` | `35.5s` | `56.3 fps` | `-5.96%` |
| **`384×640` + `non_overlap`** | **`84.87%`** | **`81.90%`** | **`87.84%`** | `0.0470` | `35.8s` | `55.8 fps` | `-6.19%` |

---

## 4. Latency, Throughput & Peak VRAM Profile (`work` GPU 0, Blackwell Workstation)

Measured with isolated warmup + `torch.cuda.synchronize()`, student clip shape **`384×640, T=8, K=3`**, `bf16`, comparing **(a) Feature-Only (`extract_features`)** vs **(b) Full Video Propagation (`forward`: features + `mem_feat_16` + full-res & 1/4-res mask logits)**, eager vs `torch.compile(mode="default")`:

| Teacher Res | Mode | `B` | Feat-Only `ms/clip` | Feat-Only `clips/s` | Full Video `ms/clip` | Full Video `clips/s` | Full Video `1/4`-Logits `ms/clip` | Peak VRAM | Compile Warmup |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `1024×1024` | `eager` | `2` | `122.52` | `8.16` | `203.44` | `4.92` | `204.12` | `4.29 GB` | `2.05s` |
| `1024×1024` | `eager` | `4` | `129.82` | `7.70` | `211.62` | `4.73` | `212.82` | `8.12 GB` | `2.56s` |
| `1024×1024` | `eager` | `8` | `132.80` | `7.53` | `221.58` | `4.51` | `223.33` | `10.01 GB` | `5.33s` |
| **`1024×1024`** | **`compile_default`** | **`2`** | **`102.09`** | **`9.80`** | **`184.11`** | **`5.43`** | `184.80` | **`3.73 GB`** | `20.35s` |
| **`1024×1024`** | **`compile_default`** | **`4`** | **`104.86`** | **`9.54`** | **`186.46`** | **`5.36`** | `187.80` | **`6.99 GB`** | `22.13s` |
| **`1024×1024`** | **`compile_default`** | **`8`** | **`106.27`** | **`9.41`** | **`195.38`** | **`5.12`** | `195.97` | **`9.19 GB`** | `4.67s`* |
| `768×768` | `eager` | `2` | `69.70` | `14.35` | `107.56` | `9.30` | `108.00` | `2.63 GB` | `0.66s` |
| `768×768` | `eager` | `4` | `73.91` | `13.53` | `113.34` | `8.82` | `113.56` | `4.80 GB` | `1.36s` |
| `768×768` | `eager` | `8` | `74.91` | `13.35` | `115.39` | `8.67` | `115.40` | `8.08 GB` | `2.78s` |
| **`768×768`** | **`compile_default`** | **`2`** | **`54.56`** | **`18.33`** | **`90.41`** | **`11.06`** | `92.05` | **`2.30 GB`** | `19.74s` |
| **`768×768`** | **`compile_default`** | **`4`** | **`56.14`** | **`17.81`** | **`94.13`** | **`10.62`** | `94.29` | **`4.14 GB`** | `21.20s` |
| **`768×768`** | **`compile_default`** | **`8`** | **`56.55`** | **`17.68`** | **`96.04`** | **`10.41`** | `96.25` | **`6.93 GB`** | `40.61s` |
| `512×512` | `eager` | `2` | `27.50` | `36.37` | `44.14` | `22.66` | `44.16` | `1.44 GB` | `0.27s` |
| `512×512` | `eager` | `4` | `30.06` | `33.27` | `45.49` | `21.98` | `45.47` | `2.43 GB` | `0.55s` |
| `512×512` | `eager` | `8` | `31.92` | `31.32` | `48.12` | `20.78` | `48.09` | `4.41 GB` | `1.17s` |
| **`512×512`** | **`compile_default`** | **`2`** | **`21.75`** | **`45.97`** | **`38.23`** | **`26.15`** | `38.22` | **`1.31 GB`** | `17.14s` |
| **`512×512`** | **`compile_default`** | **`4`** | **`23.41`** | **`42.72`** | **`38.48`** | **`25.99`** | `38.47` | **`2.15 GB`** | `19.51s` |
| **`512×512`** | **`compile_default`** | **`8`** | **`24.25`** | **`41.25`** | **`40.38`** | **`24.77`** | `40.41` | **`3.83 GB`** | `20.09s` |
| `384×640` | `eager` | `2` | `27.64` | `36.18` | `43.32` | `23.08` | `44.14` | `1.36 GB` | `0.28s` |
| `384×640` | `eager` | `4` | `30.10` | `33.22` | `42.73` | `23.40` | `42.44` | `2.27 GB` | `0.51s` |
| `384×640` | `eager` | `8` | `32.50` | `30.77` | `45.22` | `22.11` | `45.26` | `4.09 GB` | `1.09s` |
| **`384×640`** | **`compile_default`** | **`2`** | **`22.06`** | **`45.33`** | **`38.07`** | **`26.27`** | `37.00` | **`1.23 GB`** | `19.65s` |
| **`384×640`** | **`compile_default`** | **`4`** | **`23.59`** | **`42.39`** | **`36.03`** | **`27.76`** | `36.11` | **`2.00 GB`** | `18.72s` |
| **`384×640`** | **`compile_default`** | **`8`** | **`25.16`** | **`39.74`** | **`37.80`** | **`26.46`** | `38.05` | **`3.54 GB`** | `19.64s` |

*\*At `1024×1024, B=8`, `_effective_vision_chunk_size=32` reuses the exact `32`-frame compiled graph from `B=4` with **0 recompiles** (`4.67s` warmup).*

### Key Profiling Findings & Online vs Precomputed Cache Analysis
1. **`torch.compile(mode="default")` is a free win**: Cuts vision-encoder latency **`1.24×–1.32×`** (`129.8 -> 104.9 ms/clip` @ `1024`, `73.9 -> 56.1 ms/clip` @ `768`, `30.1 -> 23.4 ms/clip` @ `512`) and cuts peak VRAM by **`~14%`** (`8.12 -> 6.99 GB` @ `1024`, `4.80 -> 4.14 GB` @ `768`) with only `~20s` one-time compile warmup.
2. **Full-res vs `1/4`-res logit upsampling costs `< 1 ms/clip`** (`186.46` vs `187.80 ms/clip` @ `1024`, `94.13` vs `94.29 ms/clip` @ `768`), so returning full `(H, W)` `mask_logits` + `logits` alongside `mask_logits_4` is essentially free.
3. **Verdict — Online Teacher Decisively Beats Precomputed Static/Clip Caching**:
   - **Disk & I/O explosion of precomputing**: Storing `(feat_4, feat_8, feat_16)` in `bf16` at `384×640` (`9.844 MB/frame`) for JUST **1 static unaugmented view** across `177,538` 3-dataset train frames requires **`1.667 TB`** (`1.82 TB` including `autolabel_video`'s `16,570` frames — **`8.7×` larger than `foureyes`'s `209 GB` free `/home`!**), and reading `79.45 MB/clip` at `20 clips/s` requires `1.55 GB/s` sustained disk bandwidth across workers. Even `feat_16`-only static caching consumes `81.3 GB` per view and loses `1/4` + `1/8` multi-scale supervision.
   - **Augmentation & Dynamic Prompt Incompatibility**: `VOSTrainClipDataset` applies paired random scale jitter `[1.0, 1.35]`, random FG-biased crop, h-flip, clip/frame photometric jitter, random temporal stride `1..5`, temporal reversal, and dynamic object-slot subsetting. Teacher video-propagated logits & `mem_feat_16` depend directly on the sampled start frame, stride, crop, and object subset — making static precomputation fundamentally incompatible with video-native augmentation!
   - **Low Online Overhead on Blackwell**: Compared against `~280–475 ms/clip` student fwd+bwd (`128M` video models), online compiled SAM 2.1 adds only:
     - **`94.1 ms/clip` (`4.14 GB` VRAM) at `768×768`** (`88.44%` DAVIS ceiling — **recommended default for fixed-wall-clock distillation sweeps!**),
     - **`186.5 ms/clip` (`6.99 GB` VRAM) at `1024×1024`** (`91.06%` DAVIS ceiling — recommended for high-ceiling / longer-budget runs & `teacher_hw` ablation!),
     - **`36.0–38.5 ms/clip` (`2.00–2.15 GB` VRAM) at `384×640` / `512×512`** (`84.9–85.1%` DAVIS ceiling — `<10%` overhead option for ultra-fast throughput ablation!).

---

## 5. Verification Summary (`pytest -v src/teacher/test_teacher.py`)

All **11/11 unit & integrity tests PASSED** (`29.77s` on `work` GPU 1, `HF_HUB_OFFLINE=1`):
1. `test_frozen_hygiene_and_autograd_safety` — frozen params, `.train(True)` override, non-inference outputs verified with student `loss.backward()`.
2. `test_shapes_dtypes_and_finite_outputs` — exact `[B, T, 256, H/s, W/s]` & `[B, T, K(+1), H, W]` shapes, `0` NaN/Inf, exact `bg=0` and `supervise_objects` masking.
3. `test_zero_gt_leakage_on_non_prompt_frames` — injecting `NaN` and `1.0` into all non-prompt entries (incl. mid-video entering objects) produces exact **`0.0` bit-for-bit diff**.
4. `test_spatial_coordinate_alignment` — all 4 shifted quadrants achieve `IoU > 0.90`, centroid error `<= 2.5 px`, and `> 2.5×` inside-vs-opposite feature contrast at strides `1/4, 1/8, 1/16`.
5. `test_batch_independence_and_valid_obj_invariance` — extreme clip-1 perturbation + competing full-frame masks produce exact **`0.0` bit-for-bit diff** on clip 0; `valid_obj=False` padded slots have exact `0.0` diff vs dropping the slot.
6. `test_empty_prompt_and_non_divisible_shapes` — DAVIS `480×854` and prime `371×513` with all-zero prompt fallback (`0` NaNs).
7. `test_extract_features_matches_full_forward` — `extract_features()` (4D & 5D) bit-for-bit identical to `forward()` features.
8. `test_parity_with_official_hf_sam2_video` — `> 99.98%` binary mask agreement vs official HF `Sam2VideoModel` + `Sam2VideoInferenceSession` on `davis17/bike-packing`.
9. `test_compile_parity_and_no_nans` — `torch.compile(mode="default")` matches eager (`cos > 0.999`, `mask_agree > 0.995`, `0` NaNs).
10. `test_sdpa_window_chunk_cap_prevents_griddim_overflow` — verified `B=8, T=8` at `1024×1024` runs cleanly without CUDA `gridDim > 65,535` overflow.
11. `test_cache_dir_hf_home_normalization` — verified passing `HF_HOME` (parent of `hub/`) as `cache_dir` loads cleanly with `HF_HUB_OFFLINE=1`.
