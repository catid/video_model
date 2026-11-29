# Video Object Segmentation (VOS) Repository, Dataset & Infrastructure Audit

**Audited:** `2026-11-26` on `walnut` (`256` CPUs, `2.0 TiB` RAM, `8× NVIDIA B300 SXM6 AC`, `/home` `42 TB` RAID with `31 TB` free)  
**Target Goal:** Find the optimal **model shape (NVIDIA Multi-D Mixer : FlashAttention hybrid, `~400M` params) × optimizer** combination for Video Object Segmentation (VOS) trained on our custom dataset (`autolabel_video`) under a strict **`≤ 600.0 s` (10 min)** 8× B300 active training wall-clock budget, across multiple generations with hourly dataset updates.

---

## 1. Repository Audit: `git@github.com:catid/autolabel_video.git`

### 1.1 Local Copies & Clone Status
- **Fresh Latest Clone (owned by this audit):** [external/autolabel_video](file:///home/catid/second/external/autolabel_video)
  - Cloned via forwarded `tmux` `SSH_AUTH_SOCK` (`GIT_LFS_SKIP_SMUDGE=1` to avoid duplicating `22 GB` of round-2 LFS archives already unpacked on disk).
  - **HEAD:** `66283ec2735a26d39830974378a1fb47205ab59d` (`main` & `origin/round2` synced, `2026-11-26 08:00:18 -0600`, *"Record the active $100 offline-first dataset audit and verified training paths"*).
- **Pre-Existing Local Checkout (read-only, untouched):** [/home/catid/autolabel_video](file:///home/catid/autolabel_video)
  - Older snapshot at `5514a3e` (`round2`, `2026-11-14`, `41 GB` incl. LFS archives). **Use `/home/catid/second/external/autolabel_video` (`66283ec`) for all code, schemas, and split-isolation utilities.**

### 1.2 What the Repository Contains (and Does NOT Contain)
`autolabel_video` is a **VLM + SAM 3 open-vocabulary video auto-labeling, multi-dataset curation, quality audit, and packaging repository**. It contains **no student neural network, no PyTorch training loop, and no VOS segmentation loss function** — our `/home/catid/second` campaign is building the first `~400M` student VOS training & evaluation stack on top of its data pipeline.

| Component | Path in `external/autolabel_video/` | Purpose |
|---|---|---|
| Core Auto-Labeler (`v0.2.0+`) | [src/autolabel_video/](file:///home/catid/second/external/autolabel_video/src/autolabel_video) | Dual-VLM (`gemini-4-carbon` + `gpt-6.1-sol` / `gpt-6.2-sol`) keyframe boxes → tuned logistic merge scorer (`merge_model.json`) → `facebook/sam3` masks (`masks.py`) → `SAM 3` / `SAM 3.1` 6 fps mask tracking (`track.py`, `track_sam31.py`) → COCO/video JSON export (`export.py`) & box-IoU eval (`evaluate.py`). |
| Unified Multi-Layout Reader | [hnet_video/common_reader.py](file:///home/catid/second/external/autolabel_video/hnet_video/common_reader.py) | Thread-safe `os.pread()` + LRU MP4 reader (`PreadDatasetPool`) supporting all 3 packaged release layouts (`ustar_tar`, `scheme_d1_4k`, `mp4_json`) + pure-NumPy `pycocotools`-exact RLE codec & ROI decoder (`>600–749 fps/core`). |
| Quality-Reviewed Training Reader & Split Isolation | [hnet_video/dataset_quality/](file:///home/catid/second/external/autolabel_video/hnet_video/dataset_quality) | `recording_splits.py` (recording-family train/val leakage firewall), `training.py` (`TrainingDataset` applying SHA-authenticated SQLite `tracks.sqlite` & `text.sqlite` overlays), `track_integrity.py`, `text_quality.py`. |
| Unified Public-Dataset Pipeline | [hnet_video/data/](file:///home/catid/second/external/autolabel_video/hnet_video/data) | `unified.py` (`Split` random-access JSONL+`.idx.npy`), `media.py` (PyAV + OpenCV frame loader), `summary.py`, and 25 dataset converters (`sav`, `mosev2`, `lvvis`, `pvsg`, `burst`, `davis2017`, `lvos_v2`, etc.). |
| Scale-Up / 4K / Synthetic / Cleanup Suites | `hnet_video/{scaleup,exp_4k,synth_prototype_100}/`, `cleanup_suite/`, `dataset_explorer/` | Pipelines that built `train_v2`, `exp_4k_v1`, `synth_prototype_100`, and offline `SAM 3.1` missing-label cleanup (`cleanup_patches.jsonl`). |

### 1.3 Standing Data & Foundation-Model Rules from `autolabel_video/AGENTS.md`
1. **No `SAM 2.1` or `DINOv3`:** Do NOT use `/home/catid/video_data/teacher/box2mask_sam21L/` (legacy `SAM 2.1` pseudo-masks). Only human GT masks and `facebook/sam3` / `facebook/sam3.1` (`speck=0`) masks are sanctioned.
2. **Forbidden Sources:** Never ingest `Ego4D`, `EPIC-KITCHENS` (`VOST`, `VISOR`), `AVA`, `HACS`, or unauthorized third-party mirrors (`ImageNet VID`, `YouTube-VIS`, `UVO`, `VIPSeg`, `YouTube-VOS`, `GOT-10k`, `VastTrack`, `SA-Co`, `TAO-Amodal`, `FineVideo`).
3. **Zero Eval Leakage:** Enforce strict video/recording-family disjointness (via `recording_splits.recording()` + `eval_blocklist` rules) between train and validation/test splits.
4. **Zero Unauthorized Paid VLM Spend & Secret Hygiene:** Never call hosted VLM APIs or read/print `/home/catid/video_data/keys.env`.
5. **Multiprocessing & Storage Hygiene:** Never load multi-GB `.jsonl` files wholly into a parent heap before `fork`; use `.idx.npy` + `os.pread` and `mp.get_context("spawn")`. Keep all caches, shards, and scratch under `/home/catid/second/` (never `/tmp` or `/var/tmp`).

---

## 2. Dataset Location, Availability & Verified Scale (`walnut` vs `gemini1`)

### 2.1 Critical Host Finding: Two Distinct Dataset Tiers
Auditing both the latest `autolabel_video@66283ec` docs ([HANDOFF_STATE.md](file:///home/catid/second/external/autolabel_video/HANDOFF_STATE.md), [README.md](file:///home/catid/second/external/autolabel_video/README.md#L29-L40)) and local storage on `walnut` revealed an essential distinction:

| Tier | Releases | Physical Host & Path | Status on `walnut` Right Now | Scale (Masked Video) |
|---|---|---|---|---|
| **Tier 1 (Ready Locally — Immediate Start)** | **Unified Multi-Dataset VOS Corpus** (`SA-V`, `MOSEv2`, `LV-VIS`, `PVSG`, `BURST`, `DAVIS 2017`, `LVOS v2`) | **`walnut` (LOCAL):** `/home/catid/video_data/{unified,extracted}/` (`35 GB` ann + `829 GB` masked media; `3.9 TB` total `/home/catid/video_data`) | **100% ON DISK & VERIFIED** (`0` missing media files across `1,400+` sampled videos) | **Train:** `58,052` videos, `4.80M` labeled frames, `673,777` tracks, **`37.66M` RLE masks**<br>**Val/Test:** `2,107` videos, `178.4K` labeled frames, `10,819` tracks, `542.7K` RLE masks |
| **Tier 2 (Latest Custom Auto-Labeled Releases)** | **`train_v2`**, **`exp_4k_v1`**, **`synth_prototype_100`** + recording-filtered `splits/full-v1/` + SHA SQLite overlays | **`gemini1` (`10.10.69.105`):** `/models/video_scaleup/{train_v2,exp_4k_v1,synth_prototype_100}/` & `/home/catid/hnet/video/scratch/dataset_quality_campaign/` | **NOT ON `walnut` YET** (`/models` absent on `walnut`; `ssh catid@10.10.69.105` timed out — private RFC1918 LAN IP behind NAT) | **`train_v2`:** `25,029` 6fps clips (`23,687` filtered train / `1,223` `val_internal`), `593,769` frames, `705,989` pos tracks, **`16.08M` SAM 3 masks** (`0` modal overlaps, `749 fps/core`)<br>**`exp_4k_v1`:** `633` 4K clips (`570` / `53`), `12.01 GB`<br>**`synth_prototype_100`:** `100` Blender H.264 clips (`91` / `9`), modal + amodal masks |
| **Tier 3 (Small Local Study Runs — Eval/Debug Only)** | `autolabel_runs/tracktool/runs/final3/{clips4x,pilot}`, `clips8x` | **`walnut` (LOCAL):** `/home/catid/video_data/autolabel_runs/` (`5.7 GB`) | **ON DISK**, but **NOT suitable as primary training set** | `final3` has `641` clips (`12,459` 6fps frames, `428,110` SAM 3 masks) — contains `val` clips (`pvsg/val`, `bdd/val`). `clips8x` (`618` clips) has raw VLM boxes only (unmerged) and explicitly contains `sav/val`, `sav/test`, `davis2017/val`, `lvos_v2/val`, `burst/val`. |

> **Actionable Implication:** We do **NOT** need to wait for `gemini1 → walnut` transfer to start Generation 1! `walnut` already holds **58,052 masked training videos (37.66M masks)** and **standard VOS benchmarks (`DAVIS 2017 val`, `SA-V val/test`, `LVOS v2 val`, `PVSG val`, `BURST val`)** locally on its `42 TB` RAID. Simultaneously, our ingestion/manifest scheme (§5) natively supports `train_v2`, `exp_4k_v1`, and `synth_prototype_100` via `common_reader.py` / `TrainingDataset` the moment hourly pushes from `gemini1` arrive on `walnut`!

---

### 2.2 Complete Verified Inventory of Local Masked Datasets on `walnut` (`/home/catid/video_data/unified/`)

Every count below was verified directly from `/home/catid/video_data/unified/*/*.stats.json` and direct sampling of `*.jsonl` + `extracted/` media on `2026-11-26`:

| Dataset | Split | Role | Videos | Labeled Frames | Tracks | Masks | Policy | Media Format (`extracted/` Size) | Top Res (`W×H`) | Med Len / Lab | `len ≥ 8` / `≥ 16` | Starts `f0` |
|---|---|---|---:|---:|---:|---:|---|---|---|---:|---:|---:|
| **SA-V** | `train` | **Train** | `50,583` | `4,217,642` | `642,029` *(30.2% man / 69.8% auto)* | `35,427,720` | `sparse` | MP4 24fps, lab step=4 (`462 GB`) | `1080×1920`, `720×1280` | `311` / `78` | `91.3%` / `82.0%` | mixed |
| **MOSEv2** | `train` | **Train** | `3,666` | `311,843` | `7,631` | `420,283` | `sparse` | JPEG frames (`83 GB`) | `1920×1080`, `1280×720` | `64` / `64` | `89.6%` / `83.3%` | `100.0%` |
| **LV-VIS** | `train` | **Train** | `3,076` | `70,009` | `15,967` | `340,555` | `exhaustive` | JPEG frames (`6.8 GB`) | `1280×720`, `640×360` | `24` / `24` | `95.4%` / `75.9%` | `95.3%` |
| **PVSG** | `train` | **Train** | `338` | `126,879` | `6,314` | `1,277,816` | `exhaustive` | MP4 5fps (`11 GB` w/ val) | `640×360`, `640×480` | `263` / `263` | `91.7%` / `85.6%` | `54.1%` |
| **BURST** | `train` | **Train** | `329` | `68,273` | `1,686` | `183,918` | `federated` | JPEG 6fps (`231 GB` TAO+BURST) | `1280×720`, `640×480` | `1171` / `235` | `97.5%` / `89.9%` | `57.9%` |
| **DAVIS 2017** | `train` | **Train** | `60` | `4,209` | `150` | `10,041` | `sparse` | JPEG 24fps (`3.0 GB` w/ val) | `1920×1080`, `3840×2160` | `71` / `71` | `100.0%` / `99.3%` | `100.0%` |
| **Train Total** | *(6 video)* | **Train** | **`58,052`** | **`4,798,855`** | **`673,777`** | **`37,660,333`** | — | `~797 GB` extracted + `32.4 GB` ann | mixed portrait/landscape | — | — | — |
| **DAVIS 2017** | `val` | **Frozen Val** | `30` | `1,999` | `66` | `4,152` | `sparse` | JPEG 24fps (in `3.0 GB`) | `1920×1080`, `3840×2160` | `67` / `67` | `100.0%` / `100.0%` | `100.0%` |
| **SA-V** | `val` | **Frozen Val** | `155` | `16,117` | `293` *(100% manual)* | `23,425` | `sparse` | JPEG 6fps (in `462 GB`) | `1080×1920`, `720×1280` | `405` / `102` | `100.0%` / `98.6%` | `100.0%` |
| **LVOS v2** | `val` | **Frozen Val** | `140` | `66,056` | `239` | `95,048` | `sparse` | JPEG 6fps (`12 GB`) | `1280×720`, `1920×1080` | `360` / `360` | `99.6%` / `99.6%` | `97.1%` |
| **SA-V** | `test` | **Locked Test** | `150` | `16,057` | `278` *(100% manual)* | `22,663` | `sparse` | JPEG 6fps (in `462 GB`) | `1080×1920`, `720×1280` | `440` / `110` | `100.0%` / `99.3%` | `100.0%` |
| **PVSG** | `val` | Aux Val | `62` | `22,609` | `1,282` | `234,367` | `exhaustive` | MP4 5fps (in `11 GB`) | `640×360`, `640×480` | `314` / `314` | `90.2%` / `83.9%` | `48.7%` |
| **BURST** | `val` / `test` | Aux Val/Test | `655` / `915` | `23,614` / `32,922` | `3,599` / `5,062` | `69,119` / `93,884` | `federated` | JPEG 1fps (in `231 GB`) | `1280×720`, `640×480` | `1171` / `40` | `66.4%` / `50.8%` | `58.6%` |
| **COCO / LVIS** | `train` | Optional Image Pretrain | `118,287` *(100,170 LVIS)* | `118,287` | `859,999` *(1.27M LVIS)* | `859,999` *(1.27M)* | `exh` / `fed` | JPEG (`21 GB`) | `640×480` | `1` / `1` | — | — |

- **Additional Box-Only Tracking Datasets on `walnut` (`0` GT masks, excluded from VOS unless SAM 3 masks are generated):** `vidor` (`7,835` vids), `bdd100k_mot` (`1,600`), `lasot` (`1,400`), `teamtrack` (`183`), `xsvid_v2` (`108`), `ua_detrac` (`100`), `sportsmot` (`90`), `visdrone_vid` (`80`), `dancetrack` (`65`), `animaltrack` (`58`), `mot17` (`7`), `mot20` (`4`).
- **Verified Zero-Leakage Check (2026-11-26):** Programmatically verified **`0` overlapping video IDs** and **`0` overlapping cross-dataset video basenames** across all 14 masked splits (`sav/{train,val,test}`, `mosev2/{train,val_first_frame}`, `lvvis/train`, `pvsg/{train,val}`, `burst/{train,val,test}`, `davis2017/{train,val}`, `lvos_v2/val`). *(Note: `PVSG` shares `289` videos with box-only `VidOR`, and `BURST` draws from `LaSOT`/`BDD`/`ArgoVerse` — all handled explicitly in our `recording_splits` blocklist in §5.)*
- **100% Mask Completeness:** Every sampled track across all 7 masked datasets has `100.0%` non-null COCO compressed RLE masks aligned with `track["frames"]`.

### 2.3 Measured Single-Core Decode & RLE Benchmarks on `walnut` (Crucial for 8× B300!)

| Source | Media Kind | Sample Frame Shape | 8-Frame Decode (`1` Core) | 8× RLE Mask Decode (`pycocotools`) | Implication for 8× B300 |
|---|---|---|---:|---:|---|
| `sav/train` | MP4 (24fps, step=4) | `848×480` – `1920×1080` | `49.5 ms` (`162 fps`) to `296 ms` (`27 fps` @ 1080p) | `3.0–15 ms` | **TOO SLOW on-the-fly** (seeking 1080p MP4 starves 8× B300!) |
| `davis2017/val` | 4K JPEG | `2026×3840` | `311.1 ms` (`25.7 fps`) | `74.9 ms` | **4K RLE decode is slow** — MUST pre-resize val & train! |
| `mosev2/train` | 1080p JPEG | `1080×1920` | `71.0 ms` (`112.6 fps`) | `16.2 ms` | Fast with 16+ workers, faster pre-resized |
| `lvvis/train` | 720p JPEG | `720×1280` | `37.0 ms` (`216.4 fps`) | `6.9 ms` | Fast |
| `sav/val` | 720p/1080p JPEG | `1280×720` | `75.2 ms` (`106.4 fps`) | `13.3 ms` | Fast when pre-resized to model res |
| `train_v2` *(when synced)* | USTAR `.tar` + `os.pread` | `≤1280` long side | **`10.7 ms` (`749.1 fps/core`)** | `~4 ms` | Native fast path! |

> **Pre-Sharding Recommendation (Mandatory for Fair 600s B300 Comparisons):** Before starting Generation 1, run a one-time parallel CPU shard builder (`64` workers of `walnut`'s `256` cores, `spawn`, ~3–5 min) writing pre-resized **`512×512` (aspect-preserving letterbox or square-crop)** clip shards (`USTAR .tar` + `.idx.npy` or packed `uint8` / JPEG Q92 + packed bitmask/RLE at `512×512`) into `/home/catid/second/data/vos_cache/`. A `~60–120 GB` training+val cache fits **100% in `walnut`'s `2.0 TiB` Linux page cache**, eliminating all disk/MP4 jitter and feeding 8× B300 GPUs at **`>30,000 frames/s`** via async pinned-memory prefetching!

---

## 3. Exact VOS Task Formulation, I/O Contract, Losses & Evaluation Metrics

### 3.1 Task Definition: Semi-Supervised Promptable Video Object Segmentation (sVOS)
Both the local unified corpus (`SA-V`, `MOSEv2`, `DAVIS 2017`, `LVOS v2` are class-agnostic sparse masklets; `LV-VIS`, `PVSG`, `BURST` are multi-object masked tracks) and the incoming `autolabel_video` `train_v2` / `exp_4k_v1` / `synth_prototype_100` releases unify cleanly under **Semi-Supervised First-Frame-Prompted Video Object Segmentation (sVOS — SAM 2 / Cutie / XMem style)**:

- **Why sVOS is the exact right formulation:**
  1. Works natively on **100% of masked video tracks** across both class-agnostic (`SA-V`, `MOSEv2`, `DAVIS 2017`, `LVOS v2`) and open-vocabulary (`train_v2`, `exp_4k_v1`, `synth_prototype_100`, `LV-VIS`, `PVSG`, `BURST`) datasets without requiring a closed class taxonomy.
  2. Respects `policy="sparse"` and `train_v2` `tier="ignore"` / `positive_supervision_gaps` natively: only the prompted target object(s) are supervised, so unlabeled objects in sparse datasets never create false-negative background gradients!
  3. Directly tests **long-range 3D spatiotemporal modeling** (appearance matching, occlusion recovery, boundary precision) — the exact regime where **NVIDIA Multi-D Mixer : FlashAttention hybrids** shine!

### 3.2 Exact Tensor I/O Contract (for `~400M` Hybrid `NVIDIA-Mixer + FA` VOS Models)
- **Inputs per Training Clip:**
  - `frames`: `float32/bfloat16` tensor **`(B, T, 3, H, W)`**, ImageNet-normalized RGB.
    - Recommended default training window: **`T = 8` frames** sampled from a track's labeled frames (with random temporal stride `1–4` for motion diversity, ensuring the target object is visible at `t = 0`), spatial resolution **`H = W = 512`** (divisible by `16` & `32`; `32×32` at stride `16`, `8 × 32 × 32 = 8,192` spatiotemporal tokens — sweet spot for B300 Tensor Cores and FlashAttention; also supports `384×384` or `T = 16` ablations).
  - `prompt_mask`: `float32/bfloat16` tensor **`(B, 1, H, W)`** (or **`(B, K, H, W)`** for multi-object `K` slots, default `K = 1` per-object conditioned like SAM 2, which cleanly handles overlapping/nested objects and uniform batching!). Contains the ground-truth binary mask of the target track at `t = 0` (optionally with light morphological jitter/erosion-dilation augmentation during training for robustness).
  - `valid_frame_mask`: `bool` tensor **`(B, T)`** — `True` on frames `t ≥ 1` where the target has valid positive/absent GT supervision, `False` on `train_v2` `positive_supervision_gaps` (where `tier="ignore"` or unknown physical occlusion status per `TRAIN_V2_TRACK_INTEGRITY.md`!).
  - `ignore_pixel_mask` *(optional, for `train_v2` / `exp_4k_v1`)*: `bool` tensor **`(B, T, 1, H, W)`** — masks out `tier="ignore"` regions and `exp_4k_v1` `mask_ignore_rings` from pixel loss.
- **Outputs:**
  - `mask_logits`: **`(B, T, 1, H, W)`** (or `(B, T, K, H, W)`) per-frame dense foreground mask logits (predicted at `H/4 × W/4` or `H × W` with high-res skip fusion, bilinearly upsampled to `H × W` in FP32 for loss).
  - `occ_logits` *(optional)*: **`(B, T, 1)`** object presence probability logit per frame (`1` = target visible, `0` = occluded/absent — critical for `SA-V`, `MOSEv2`, `LVOS v2` where objects vanish and reappear!).

### 3.3 Composite VOS Loss Function (Computed in FP32)
Supervised over valid target frames `t ∈ {1, …, T-1}` (with `valid_frame_mask[b, t] == True` and excluding `ignore_pixel_mask`):
$$\mathcal{L}_{\text{VOS}} = \lambda_{\text{bce}}\,\mathcal{L}_{\text{BCE/Focal}}(\hat{Y}, Y) + \lambda_{\text{dice}}\,\mathcal{L}_{\text{Dice}}(\sigma(\hat{Y}), Y) + \lambda_{\text{occ}}\,\mathcal{L}_{\text{BCE}}(\hat{p}, \mathbb{I}[\sum Y > 0])$$
- Recommended default weights (SAM 2 / Cutie standard): $\lambda_{\text{bce}} = 2.0$ (or Focal $\gamma=2, \alpha=0.25$ at `5.0` + BCE `1.0`), $\lambda_{\text{dice}} = 1.0$, $\lambda_{\text{occ}} = 0.5$ (plus optional `0.1` reconstruction loss on `t = 0` to stabilize prompt encoding).
- For `train_v2` records, multiply per-frame loss by `track["weights"][i]` (`hard_positive = 1.0`, `soft_positive = 0.5`, `ignore = 0.0`) and **always** honor `valid_frame_mask` so `positive_supervision_gaps` are never penalized as false disappearances!

### 3.4 Official VOS Evaluation Metrics (Primary Ranking Criteria)
Evaluated per track across the **frozen validation suite (`val_videos.json`)** using standard non-overlapping/sliding-window or full-clip propagation from the `t = 0` GT prompt mask (binarized at `sigmoid(logit) > 0.5`), reporting **both Raw and Multi-Decay Bias-Corrected Model Weight EMA**:
1. **$\mathcal{J}$ (Region Jaccard / mIoU):** Per-frame IoU averaged over frames `t ≥ 1` of each track, then averaged across tracks (`empty GT & empty pred → 1.0`; `empty GT & non-empty pred → 0.0`).
2. **$\mathcal{F}$ (Boundary F1-Score):** Standard DAVIS contour accuracy (`db_eval_boundary`: morphological boundary pixels matched within disk tolerance `bound_th = 0.008 × diag(H, W)`).
3. **$\mathcal{J}\&\mathcal{F} = \frac{1}{2}(\mathcal{J} + \mathcal{F})$:** **Primary headline metric** used to rank every `(model_shape, optimizer)` pair at strict `≤ 600.0 s` wall-clock!
4. **Secondary Diagnostics:** Per-dataset breakdown (`DAVIS17-val`, `SA-V-val`, `LVOS-v2-val`, and additive `train_v2-val_internal` once synced), **Temporal Decay (`Δ_temporal = J&F(late frames) - J&F(early frames)`)**, **Reappearance Recall**, and **System Metrics** (`wall_s`, `step_ms`, `decomp_ms`, `clips/s`, `VRAM GiB`, `spikes`).

---

## 4. Python Vision & Video Dependencies Audit

### 4.1 Environment Comparison
| Package | `/home/catid/second/.venv` *(Py 3.13.15)* | `~/.cache/uv` *(Offline Wheels Ready!)* | `/home/catid/video_data/env` *(Py 3.13.15)* | Needed for VOS? |
|---|---|---|---|---|
| `torch` | `2.15.0` | cached | `2.15.0` | Core |
| `triton` | `3.9.0` | cached | `3.9.0` | Core (NVIDIA Mixer + fused kernels) |
| `numpy` / `scipy` / `einops` / `pillow` | `2.5.5` / `1.18.1` / `0.8.2` / `13.0.0` | cached | `2.5.4` / — / — / `13.0.0` | Core (boundary $\mathcal{F}$ uses `scipy.ndimage`!) |
| **`torchvision`** | **MISSING** | **`0.29.2` cached** | `0.29.2` | **YES** (transforms, RoI/mask ops, fast JPEG decode) |
| **`opencv-python-headless`** | **MISSING** | **`5.0.0.93` cached** | `5.0.0.93` | **YES** (`cv2.imdecode`, `resize`, morphological ops) |
| **`av` (PyAV)** | **MISSING** | **`19.0.2` cached** | `19.0.2` | **YES** (bundles libav/FFmpeg — **no system `ffmpeg` binary is installed!**) |
| **`pycocotools`** | **MISSING** | **`2.0.11` cached** | `2.0.11` | **YES** (C-accelerated RLE decode/encode — `50×` faster than pure Python!) |
| `timm` | MISSING | `1.0.30` / `1.0.31` cached | MISSING | Optional (vision blocks/init helpers) |
| `transformers` / `safetensors` | MISSING | cached | `5.22.2` / `0.8.0` | Optional (not needed for from-scratch 400M training) |

### 4.2 Exact Offline-Safe Installation Command for `/home/catid/second/.venv`
All four required vision/video wheels (`torchvision`, `opencv-python-headless`, `av`, `pycocotools`) are already present in `~/.cache/uv/wheels-v7/pypi/` for Python `3.13.15` + `torch==2.15.0`:
```bash
uv pip install --offline --python /home/catid/second/.venv/bin/python \
  torchvision==0.29.2 opencv-python-headless==5.0.0.93 av==19.0.2 pycocotools==2.0.11
```
*(Add `timm==1.0.31` if desired; note `torch==2.15.0` will NOT be upgraded or altered.)*

---

## 5. Hourly Dataset Sync & Strictly Versioned, Video-Disjoint Manifest Scheme

To satisfy the user's requirement that the custom video dataset is **periodically updated (~every hour)** without corrupting cross-generation comparability or introducing train/val leakage:

### 5.1 How Hourly Updates Arrive on `walnut`
Because `gemini1` (`10.10.69.105`) sits on a private LAN behind NAT (not directly SSH-pullable from `walnut`), our sync pipeline supports **three arrival channels** through one uniform watcher script (`scripts/sync_vos_dataset.py`):
1. **Repository Metadata Pull (`git pull`):** Periodically pulls `git@github.com:catid/autolabel_video.git` into `/home/catid/second/external/autolabel_video` (`GIT_LFS_SKIP_SMUDGE=1`) via the live `tmux` `SSH_AUTH_SOCK` to pick up updated `recording_splits.py` rules, `eval_blocklist`, and release notes.
2. **Remote Push / Staging Directory (`gemini1 → walnut` or Remote Bucket):** Watches `/home/catid/second/data/incoming/` (plus `/home/catid/video_data/releases/` if the user pushes there via `rsync`/`rclone` from `gemini1:/models/video_scaleup/{train_v2,exp_4k_v1,synth_prototype_100}` and `dataset_quality_campaign/{splits/full-v1,tracks/full-v1,text/full-v2}` or syncs from an S3/R2/HF private bucket).
   - **Atomic Drop Contract:** Incoming pushes write into a staging subdir (or `.part`/`.tmp` files) and finalize with a sentinel `_READY.json` (or atomic rename) so the hourly sync **never** ingests half-transferred `.tar` shards or truncated `.jsonl` files.
3. **Local Autolabeler Output Directory:** Also scans any configured local `autolabel_video` output dir (`tracks/*.jsonl` + `frames/`) if an autolabeler runs locally on `walnut`.

> **Clarification Flag for `@coordinator` / User:** Right now `/home/catid/video_data/unified/` (`58,052` masked train videos) is live on `walnut`, while `train_v2` / `exp_4k_v1` / `synth_prototype_100` live on `gemini1` (`10.10.69.105`). Please confirm the exact path or remote bucket where the user's hourly updater will push new `autolabel_video` shards onto `walnut` (default watch path: `/home/catid/second/data/incoming/`).

### 5.2 Strictly Versioned Manifest Layout (`/home/catid/second/data/manifests/`)
```text
/home/catid/second/data/
├── manifests/
│   ├── val_videos.json              # IMMUTABLE frozen primary validation manifest (SHA-256 locked!)
│   ├── val_videos.sha256            # Verified before EVERY eval run — aborts if modified!
│   ├── test_videos.json             # IMMUTABLE locked test set (SA-V test: 150 vids, 278 tracks — final eval only!)
│   ├── val_blocklist.json           # Canonical recording-family keys for ALL val + test videos (zero-leakage gate)
│   ├── val_custom_autolabel.json    # Optional frozen secondary val (created ONCE when train_v2/val_internal first lands)
│   ├── train_manifest_v0.json       # Gen-0 local unified train corpus (58,052 videos, 673,777 tracks)
│   ├── train_manifest_v1.json       # Hourly sync snapshot #1 (atomic write-tmp + fsync + os.replace)
│   ├── ...
│   ├── train_manifest_vN.json       # Snapshot #N
│   ├── latest_train_manifest.json   # Atomic symlink -> train_manifest_vN.json
│   └── sync_audit.jsonl             # Append-only log: timestamp, version, added_clips, rejected_leak_clips, sha256
├── incoming/                        # Drop zone for hourly rsync / bucket sync / local autolabeler outputs
└── vos_cache/                       # Pre-resized 512×512 fast shards (val_frozen/ + train_v0/ + train_vN_delta/)
```

### 5.3 Hard Guarantees of the Versioned Manifest Scheme
1. **Frozen Validation Anchor (`val_videos.json`):**
   - Built **once** at Generation 0 from strictly video-disjoint, full-mask VOS benchmarks already on `walnut`:
     - **`DAVIS 2017 val`**: `30` videos, `66` tracks (`100%` dense every-frame masks)
     - **`SA-V val`**: `155` videos, `293` manual tracks (`6 fps`, in-the-wild diverse scenes)
     - **`LVOS v2 val` (fixed deterministic 60-video stratified slice for fast 600s loop; full 140-video for champion eval)**: `60` / `140` videos (`~102` / `239` tracks, long-term reappearance)
     - **Total Primary Frozen Val:** `245` videos (`~461` tracks) for fast `~15–25 s` 8-GPU distributed eval (or full `325` videos / `598` tracks), with **`SA-V test` (`150` videos, `278` tracks)** locked in `test_videos.json` for final verification only.
   - Once created, `val_videos.json` is set read-only (`chmod 444`) and its SHA-256 is verified on every training/eval run. Every generation from Gen 1 to Gen ∞ is directly comparable on the exact same held-out videos and `t = 0` prompts!
   - When `train_v2` first arrives on `walnut`, its `1,223` recording-isolated `val_internal` clips are frozen ONCE into a **separate** `val_custom_autolabel.json` (reported as an additive metric column, never altering `val_videos.json`!).
2. **Zero-Leakage Recording-Family Blocklist (`val_blocklist.json`):**
   - Reuses [recording_splits.py](file:///home/catid/second/external/autolabel_video/hnet_video/dataset_quality/recording_splits.py) (`recording(dataset, video)`) to normalize every clip to its upstream recording family (handling multi-camera `DROID`, `TrackingNet`/`SportsMOT`/`OpenVid` YouTube IDs, `XS-VID` flight stems, `BURST ↔ LaSOT/BDD/ArgoVerse` aliases, and `PVSG ↔ VidOR` overlap).
   - Every candidate training clip during an hourly sync MUST satisfy:
     `clip_recording_keys.isdisjoint(val_blocklist_keys)` **and** `clip_basename not in val_basenames` **and** `clip_sha256 not in val_clip_hashes`.
   - Any collision is automatically quarantined and logged in `sync_audit.jsonl` (zero silent leaks).
3. **Within-Generation Pinning & Cross-Generation Data-Jump Accounting:**
   - **Never hot-swap `train_manifest_vN.json` mid-tournament:** All runs within a given generation / head-to-head comparison pin an explicit `--train-manifest train_manifest_vK.json` (recorded along with its `sha256` in every run's `summary.json`).
   - **Hourly sync runs asynchronously in the background** (building `train_manifest_v{K+1}.json` + incremental `vos_cache/train_v{K+1}_delta/` on CPU without touching GPUs). The **next** generation switches cleanly to `v{K+1}` and re-runs the current champion baseline on `v{K+1}` so architecture/optimizer gains are never confounded with dataset growth!

---

## 6. Clean Status Audit of `/home/catid/second/src/second_opt/` (Task #3)

- **Git State:** `/home/catid/second` is on branch `main` with **`No commits yet`** (all files untracked).
- **File-by-File Inspection of `src/second_opt/{model,distributed,data,train}.py`:**
  - `data.py` (`Nov 24 12:53`, `13,405 B`) and `distributed.py` (`Nov 26 04:16`, `20,504 B`): **Untouched** since prior verified `d=4096` campaign.
  - `model.py` (`Nov 26 13:53`, `72,255 B`) and `train.py` (`Nov 26 13:53`, `82,593 B`): Contain **`sys-explore`'s completed, clean, 100% backward-compatible edits** landed 2 minutes before retirement:
    1. `mlp_type: "swiglu" | "relu2"` (default `"swiglu"`), B300 Triton `second_opt::relu2_fwd/bwd` custom ops + `register_fake` + 6-matrix `MATRIX_ROLE_ORDER_RELU2` parameter partitioning.
    2. `logit_softcap: float = 0.0` (default disabled) in both full & chunked linear-CE kernels.
    3. `--lr-schedule {cosine,wsd}` (default `"cosine"`), `--wsd-decay-frac`, `--wsd-decay-type {sqrt,linear,cosine}`.
    4. `--ema-update-every` (default `1`).
  - *(Note: `src/second_opt/optimizers/it_cancels.py` shows active mtime `Nov 26 13:59` from `@opt-explore`, as expected.)*
- **CPU Verification Results (zero GPU usage):**
  - `python -m py_compile src/second_opt/*.py`: **PASS** (`0` syntax errors).
  - `CUDA_VISIBLE_DEVICES="" pytest -q tests/test_model_and_data.py`: **`15 passed, 4 skipped`** (only CUDA-only tests skipped).
  - `CUDA_VISIBLE_DEVICES="" pytest -q tests/test_benchmark_scripts.py tests/test_d4096_scripts.py tests/test_eval_downstream.py`: **`12 passed`**.
  - Explicit CPU smoke test of `mlp_type="relu2"` (12 matrices for `L=2`), `logit_softcap=30.0`, and `lr_schedule="wsd"` (`sqrt`/`linear`/`cosine`): **ALL PASSED** with finite forward/backward gradients.
- **Verdict:** **No restoration or rollback required.** Both `model.py` and `train.py` are completely clean and healthy; WSD LR schedule and `ema_update_every` can be reused directly in the new VOS training harness.

---

## 7. Recommended `~400M` VOS Benchmark Setup for the `600 s` 8× B300 Campaign

1. **Immediate Pre-Flight (CPU-only, ~5 min):**
   - Install `torchvision==0.29.2 opencv-python-headless==5.0.0.93 av==19.0.2 pycocotools==2.0.11` into `/home/catid/second/.venv` offline from `~/.cache/uv`.
   - Build frozen `val_videos.json` (`DAVIS17 val` `30` + `SA-V val` `155` + `LVOS v2 val` `60` fast / `140` full) + `test_videos.json` (`SA-V test` `150`) + `val_blocklist.json`, and `train_manifest_v0.json` (`58,052` videos across `SA-V`, `MOSEv2`, `LV-VIS`, `PVSG`, `BURST`, `DAVIS17` with balanced domain sampling so `SA-V` doesn't drown out heavy-occlusion `MOSEv2` & dense `PVSG`/`LV-VIS`: e.g., `50% SA-V` [favoring manual masklets `2:1` over auto], `20% MOSEv2`, `15% LV-VIS`, `8% PVSG`, `5% BURST`, `2% DAVIS17`, smoothly re-weighting to include `train_v2`/`exp_4k_v1`/`synth_prototype_100` as `v1+` arrives!).
   - Materialize pre-resized **`512×512`** fast USTAR/memmap shards in `/home/catid/second/data/vos_cache/` using `64` CPU `spawn` workers so 8× B300 runs are `100%` compute-bound with zero MP4 seek jitter.
2. **Canonical `600.0 s` Protocol:**
   - **Input Clip:** `(B_micro, T=8, 3, 512, 512)` BF16 RGB + `(B_micro, 1, 512, 512)` `t=0` prompt mask; global batch `B_global ∈ {32, 64, 128}` clips (`256–1,024` frames/step across 8 GPUs) tuned per architecture for peak B300 utilization.
   - **Target Size:** `~400M ± 5%` (`380M–420M` params) hybrid `NVIDIA-Mixer (2607.19378) + FlashAttention` backbones + lightweight skip/FPN mask decoder, evaluated across all optimizers (`AdamW`, `Muon`, `NorMuon`, `OKLS *It Cancels*`, `OKLS CANS`, `Shampoo *It Cancels*`, `K-FAC *It Cancels*`) with per-family LR + `aux_lr` tuning, WSD/Cosine schedule, and bias-corrected multi-decay Model Weight EMA.
   - **Primary Metric:** Frozen-val macro **$\mathcal{J}\&\mathcal{F}$** (Raw & EMA) at strictly **`≤ 600.0 s`** active 8× B300 training wall-clock.
