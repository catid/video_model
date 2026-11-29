# Gen 9 Spec: Leak-Free Long-Stride `SA-V` Data Pack (`v9_mevis_lvis_longsav`) & SymInt-Compiled `B1` GPU Online Augmentation

> **Scope & Status (`#812` Item 1):** Lightweight metadata-only read-only audit + implementation-ready engineering specification (`0` GPU use, `0` heavy decoding, `0` edits to `src/`, `scripts/`, `tests/`, or existing manifests while `gen8b_full` completes on GPUs 0–7).  
> **Strict From-Scratch & Data Compliance (`external/autolabel_video/AGENTS.md`):** **100% from-scratch** — **ZERO** pretrained neural weights (no SAM 2.1, DINO, SigLIP, CLIP, or learned optical flow/inpainting), **ZERO** forbidden sources (`Ego4D`, `EPIC-KITCHENS`/`VISOR`/`VOST`, `AVA`, `HACS`, `PVSG`, `TAO`), and **ZERO** overlap with frozen `val_videos.json` (`4484cfb5`), `custom_val_videos.json` (`239345de`), `test_videos.json` (`8d6c2212`), `val_blocklist.json`, or `unified/sav/{val,test}.jsonl`.

---

## 1. Executive Summary & Root-Cause Horizon Forensics

As exposed by `#811`'s `g8b_4` (`60.19%` Primary TTA+Comp+H) diagnostics, the **exact same weights** already achieve **`76.09%`** on Custom Val `sav` (`n=411`) and **`91.07%`** on Custom Val `lvos_v2` (`n=22`), yet drop to **`50.11%`** raw EMA (`55.28%` TTA+Comp+H) on Primary `SA-V` (`n=293`) and **`50.76%`** (`52.12%` TTA+Comp+H) on Primary `LVOS_v2` (`n=239`).

Direct audit of all `SA-V` shards across all 4 frozen manifests plus `scripts/build_vos_cache.py` pinpoints the **exact single-line data root cause**:

- **`scripts/build_vos_cache.py:576`:** `max_stride = max(1, min(4, (rem_len - 1) // (t_len - 1)))` hardcoded `SA-V` training stride to **`<= 4×` labeled 6 FPS frames (`<= 16` raw 24 FPS frames, `max_span = 112`)** — literally **`0.0%`** of all `25,074` `sav` clips in `train_manifest_v8_clean.json` ever exceed `stride > 20` raw frames!
- In contrast, **`98.0%` of Primary `val_videos.json` `SA-V`** and **`98.6%` of `test_videos.json` `SA-V`** sample `T=8` across the full video (`stride_med = 64.0` raw frames ≈ `2.67 s/step`, `span_med = 444.0` raw frames — **`21×` wider stride** than `train_v8_clean`'s `stride_med = 3.0`!).

| Manifest (`dataset == "sav"`) | Clips | Unique Videos | `is_manual` | `sib >= 2` (Same Window) | `span` `p25 / med / p75 / p90 / max` (raw fr) | `stride_med` `p25 / med / p90 / max` (raw fr) | `% clips stride > 20` |
|---|---:|---:|---:|---:|---|---:|---:|
| **`val_videos.json`** (Primary Val) | `293` | `155` | `293` (`100%`) | `220` (`75.1%`) | `324 / 444 / 532 / 607 / 920` | `48 / 64 / 88 / 132` | **`98.0%`** |
| **`test_videos.json`** (Held-Out Test) | `278` | `150` | `278` (`100%`) | `207` (`74.5%`) | `344 / 440 / 496 / 580 / 864` | `48 / 64 / 84 / 124` | **`98.6%`** |
| **`custom_val_videos.json`** (Custom) | `411` | `368` | `0` (`0%`) | `64` (`15.6%`) | `18 / 18 / 18 / 57 / 89` | `3 / 3 / 8 / 13` | `0.0%` |
| **`train_manifest_v8_clean.json`** | `25,074` | `15,879` | `10,669` (`42.5%`) | `11,853` (`47.3%`) | `18 / 24 / 56 / 84 / 112` | `3 / 3 / 12 / 16` | **`0.0%`!!** |

This spec closes the `SA-V`/`LVOS_v2` horizon cliff via **two strictly complementary, zero-inference-cost levers**:
1. **Immediate Zero-Rebuild Lever (`§4`, Gen 9A/9B Day-1):** **`B1` SymInt-Compiled GPU Online Long-Stride Emulation** (`b1_longstride_prob = 0.50`) folded directly into `src/second_opt/vos/data.py::gpu_vos_augment` with **zero extra `grid_sample`**, **zero CUDA D2H syncs**, **zero Dynamo recompiles** across `256² -> 384² -> 512² [-> 640²]`, and a live `L_dist` pasted-distractor union fix (`data.py:1373, 2926`).
2. **Permanent Post-`gen8b_full` Data Lever (`§2–§3`, Gen 9B/10):** Add **`12,000` leak-free long-stride `SA-V` clips (`dataset="sav_long"`, `stride 16..96` raw, `~98%` sibling `L_dist`, `~90%` manual)** from our already-extracted local authorized `SA-V` training pool (`50,215` exact clean videos!) directly into **`train_manifest_v9_mevis_lvis_longsav.json`** (`92,411` clips, `40` clean datasets, `0% pvsg`) alongside `mevisv2` (`4,800`) + `lvis_pseudo` (`3,000`) + `coco_pseudo` (`1,000`).

---

## 2. Verified On-Disk Audit of Authorized Local `SA-V` Training Data

All counts below were verified directly from local headers, directory scans, and a `2,000`-video stratified `os.pread` probe via `train.idx.npy` (`3.68 s` wall time, `<50 MB` RAM, zero full-file load of the `30.80 GB` JSONL, zero GPU use):

### 2.1 Disk Inventory, Format, & Exact Leakage Audit (All `50,583` Videos Checked)

- **Unified Annotations:** `/home/catid/video_data/unified/sav/train.jsonl` (**`30.80 GB`**, **NEVER load wholly into RAM** — always random-access via `train.idx.npy` `os.pread`!) + `train.stats.json`:
  - **`50,583` videos**, **`642,029` tracks**, `16,802,172` raw frames (`fps = 24.0` on `100%` of videos), `4,217,642` labeled frames (`labeled = {"start": 0, "step": 4, "count": ...}` = exact 6 FPS annotation grid), `100%` pixel COCO RLE masks + boxes.
  - Dominant native resolutions: `1080×1920` (`35.4%`), `720×1280` (`25.7%`), `1280×720` (`10.2%`), `1920×1080` (`9.1%`), plus portrait/square `544×960`..`2160×2160` (`19.6%`).
- **Extracted Raw MP4s:** `/home/catid/video_data/extracted/sav/sav_train/sav_000..sav_055/` — **`56` subdirs, `50,583 / 50,583` (`100.0%`) MP4s ALREADY extracted on disk** (`1,989 / 1,989` media paths verified present; zero tar extraction needed!). Free disk on `/home`: **`28 TB` free** (`42T` total, `30%` used).
- **Exact Zero-Leak Blocklist Verification (Full `50,583`-file filesystem cross-check):**
  - Cross-checked ALL `50,583` `sav_train` video keys against `val_blocklist.json` (`674` `sav` `recording_keys` + `non_numeric_basenames` + `9` `flight_scene_ids`), `val_videos.json` (`155` `sav` vids), `custom_val_videos.json` (`368` `sav` vids), `test_videos.json` (`150` `sav` vids), and `unified/sav/{val,test}.jsonl` (`155 + 150` vids):
    - **`blocked_uval = 0`**, **`blocked_utest = 0`** (`unified/sav/train.jsonl` has **0** overlap with Primary Val `sav_val` or Held-Out Test `sav_test`!).
    - **`blocked_rkeys = 368`**, **`blocked_bnames = 368`**, **`blocked_flight = 9`** (all `9` flight scenes are a strict subset of the `368` `custom_val_videos.json` `sav` clips drawn from `sav_train`!).
    - **EXACT CLEAN AUTHORIZED `SA-V` TRAIN POOL = `50,215` videos (`50,583 - 368`)!**
  - **Massive Untapped Novelty:** Only `15,879 / 50,215` (`31.6%`) clean `SA-V` train videos appear in `train_manifest_v8_clean.json` — **`34,336` clean `SA-V` train videos (`68.4%`) have NEVER been seen once during training!**

### 2.2 Frame-Length, Long-Stride Eligibility, Manual/Auto, Sibling, & Natural-Occlusion Audit

Measured on `1,989` clean videos from the `2,000`-video stratified `os.pread` probe (`11` blocked hits excluded):

- **Raw Frame Length (`num_frames`):** `min=143`, `p10=259`, `p25=275`, **`med=313`**, `p75=373`, `p90=422`, `p95=460`, `max=2,327`.
- **Labeled 6 FPS Frame Count (`step=4`):** `min=36`, `p25=69`, **`med=79`**, `p75=94`, `p90=106`, `max=582` (`labeled_span` raw frames: `min=140`, `p25=272`, **`med=312`**, `p75=372`, `p90=420`, `p95=456`, `max=2,324`).
- **Track & Sibling Richness:** `tracks/vid`: `med = 12.0`, `mean = 12.90` (**`manual_mean = 3.78`**, **`100.0%` of clean videos contain `>= 1` manual track!**, `auto_mean = 9.12`); **`99.6%` (`1,981/1,989`) have `>= 2` simultaneous sibling objects**!

| Target Raw Stride (`lab_step = s/4`) | Required `span` (`7·s`) | Eligible Clean Videos (`est. / 50,215`) | Eligible w/ Manual Tracks | `sib >= 2` Co-Visible at Same `t0` | Manual Natural Absent `t >= 1` | Manual Natural Reappear (`1→0+→1`) | Manual `bbox_a0 < 1%` |
|---:|---:|---:|---:|---:|---:|---:|---:|
| **`stride = 16`** (`4×` 6 FPS) | `112` fr (`4.7 s`) | **`100.0%`** (`~50,215`) | `~50,000` | **`98.9%`** | `21.5%` | `15.5%` | `39.3%` |
| **`stride = 24`** (`6×` 6 FPS) | `168` fr (`7.0 s`) | **`99.9%`** (`~50,190`) | `~49,670` | **`98.9%`** | `27.3%` | `19.1%` | `38.6%` |
| **`stride = 32`** (`8×` 6 FPS) | `224` fr (`9.3 s`) | **`99.9%`** (`~50,190`) | `~49,090` | **`98.8%`** | **`30.7%`** | `21.1%` | `37.1%` |
| **`stride = 48`** (`12×` 6 FPS) | `336` fr (`14.0 s`) | **`40.1%`** (`~20,130`) | `~19,450` | **`98.2%`** | **`33.0%`** | **`25.6%`** | `34.7%` |
| **`stride = 64`** (`16×` 6 FPS) | `448` fr (`18.7 s`) | **`6.1%`** (`~3,060`) | `~2,930` | **`99.2%`** | **`27.8%`** | **`22.4%`** | `34.8%` |

**Key Audit Takeaways:**
1. **Abundant `stride 24..64+` Manual Supply:** Over **`20,130` clean videos** support `stride >= 48` (`span >= 336`) and **`~3,060` clean videos** support `stride >= 64` (`span >= 448` up to `2,324`!) — **more than enough** to pack **`12,000` (or `15,000`) unique long-stride clips** while drawing **`~90%` manual tracks** (`100%` matching Primary `SA-V` val/test manual annotation quality!) and **`~98%` shared-window sibling `L_dist` coverage**!
2. **Exact Natural Occlusion Alignment:** Simply widening `SA-V` stride from `3` → `32..64` naturally raises absent `t>=1` frames to **`27.8–33.0%`** (matching Primary `SA-V` val's **`28.3%`**!) and natural reappearance episodes to **`21.1–25.6%`** — with `100%` `occlusion_supervision_valid=True` real pixel ground truth!
3. **Continuous `linspace` Stride Advantage:** Because `SA-V` train `labeled_span` peaks across `272..456` (`stride = 38..65`), restricting to discrete powers `{16, 24, 32, 48, 64}` under-uses the dense `36..44` and `52..60` middle band. Using **full-video uniform 6 FPS snapping** (`chosen = [lab_frames[round(x)] for x in linspace(s_idx, len(lab_frames)-1, 8)]`) on long videos smoothly spans `stride ∈ [20, 96]` and matches `val_videos.json`'s exact evaluation sampling protocol!

---

## 3. Post-`gen8b_full` `train_manifest_v9_mevis_lvis_longsav.json` Blueprint

Extends our already-verified `docs/gen9_mevis_lvis_ready_plan.md` (`v8_clean` `71,611` + `mevisv2` `4,800` + `lvis_pseudo` `3,000` + `coco_pseudo` `1,000`) by adding **Stage 3b: `sav_long` (`12,000` clips, `40` shards of `300` clips)** inside the same single unified post-freeze build script (`scripts/build_v9_mevis_lvis_manifest.py` with `--sav-long-clips 12000`).

### 3.1 Exact `sav_long` Extraction Protocol (`12,000` Clips, `dataset="sav_long"`)

- **Dedicated Dataset Tag (`dataset = "sav_long"`):** Emit all `12,000` long-stride `SA-V` clips with `meta["dataset"] = "sav_long"` (while keeping `recording_key = f"sav:{vid}"` for exact leak auditing and keeping `val_videos.json`/`custom_val_videos.json`/`test_videos.json` untouched!).
  - **Why `dataset="sav_long"` beats merging into `"sav"`:** Gives exact KKT control over the **`50 : 50` short-vs-long `SA-V` split (`13.5% sav` + `13.5% sav_long` = `27.0%` total `SA-V`)** without either starving `sav_short` (protecting Custom Val `sav` `76.09%`!) or diluting `sav_long` to `32%` inside `37k` combined clips.
- **Video Selection & Priority (`~4,800–5,500` Unique Clean Videos -> `12,000` Clips):**
  1. Filter all `50,583` offsets in `train.idx.npy` through `build_strict_eval_blocklist()` (strictly dropping all `368` `custom_val`/`flight`/`val_blocklist` videos + verifying `0` hits against `val_videos.json`, `test_videos.json`, and `unified/sav/{val,test}.jsonl` -> `50,215` eligible).
  2. **Prioritize unseen videos first** (`34,336` clean videos NOT in `train_manifest_v8_clean.json`) so `sav_long` simultaneously adds **`~4,800+` brand-new visual scenes**!
  3. **Stratified 4-Tier Long-Stride Quota (`100%` `stride >= 16` raw, `>= 75%` `stride >= 28` raw):**
     - **Tier 1 (`15%`, `1,800` clips — Ultra-Long `stride 56..96+`, `span 392..672+`):** Drawn from the `~5,000` longest clean videos (`labeled_span >= 392`) using exact full-video `linspace(s_idx, len(lab_frames)-1, 8)` snapped to `lab_frames` (`0` duplicates, exact `val_videos.json` protocol!).
     - **Tier 2 (`30%`, `3,600` clips — Primary `SA-V`-Matched `stride 40..52`, `span 280..364`):** Drawn from clean videos with `labeled_span >= 280` (`~68%` of pool), uniform 6 FPS grid stride `s_lab ∈ {10, 11, 12, 13}`.
     - **Tier 3 (`30%`, `3,600` clips — Mid-Long `stride 28..36`, `span 196..252`):** Drawn from clean videos with `labeled_span >= 196` (`99.9%` of pool), `s_lab ∈ {7, 8, 9}` (bridges `LVOS_v2` `stride ~ 43` and `DAVIS` fast motion!).
     - **Tier 4 (`25%`, `3,000` clips — Bridge Stride `stride 16..24`, `span 112..168`):** Uniform `s_lab ∈ {4, 5, 6}` (eliminates any gap between `sav_short` `<=16` and `sav_long` `>=28`!).
- **Shared-Window Sibling Packing (`~98%` Zero-Rebuild `L_dist` Coverage) & Manual 3:1 Preference:**
  - For each selected video & long-stride window `chosen = [f_0, ..., f_7]` (`8` distinct 6 FPS frames, `valid = [1]*8`, `occlusion_supervision_valid = True`):
    - Pick a start frame `f_0` where **`>= 2` valid non-crowd tracks** have `area >= 16 px` (scoring candidate starts by `3 * n_manual_vis + 1 * n_auto_vis`, preferring windows where at least 1 track exhibits a genuine `1 -> 0+ -> 1` reappearance episode!).
    - Emit **`2–3` simultaneous sibling tracks** (up to `3` manual tracks first, filling from auto only if `< 2` manual tracks are visible at `f_0`) sharing the **EXACT same `chosen` 8-frame array** and `clip_id = f"sav_long:train:{vid}:w{win_idx:02d}:tr{tid}:f{chosen[0]}:s{chosen[-1]}"`.
    - Because all siblings in the window share identical `(video, frame_indices)` and bit-exact identical decoded `rgb_arr`, `VOSMemmapDataset(load_siblings=True)` automatically builds sibling `distractor_mask` unions with **`~98%` coverage** (`100%` `rgb_exact`, `0%` `IoU > 0.05`!) at **ZERO extra memmap storage**!

### 3.2 Empirically Benchmarked CPU Decode Throughput, Disk Space, & Memory Budget

- **Critical PyAV Benchmark Finding (5 Real `SA-V` MP4s, Single-Core `thread_count=1`):**
  - `SA-V` MP4s (`720p..2160p`) use long H.264 GOPs (`~100–250` frames):
    - **Single-pass sequential decode** (`build_vos_cache.py:245-264`, single initial seek to `first_w`, `to_ndarray(format="rgb24")` ONLY on the `8` target indices): **`2,256 ms/vid`** avg on 1080p–2160p (`~1,200 ms/vid` on 720p; weighted corpus average **`~1,650 ms/vid`**).
    - **Naive per-frame keyframe seek (`8× seek`):** **`4,614 ms/vid`** (`2.05×` SLOWER due to repeated GOP restarts!). **Never use per-frame seeking on `SA-V`!**
  - **Shared-Window 3× Decode Amortization:** Decoding each MP4 **once** and emitting **`2.5–3.0` simultaneous sibling clips** from the shared 8-frame window lowers per-clip decode cost to **`~550–650 ms/clip` per core**!
- **Exact Combined `v9_mevis_lvis_longsav` Resource Budget (`16` `spawn` Workers, `OMP_NUM_THREADS=1`, `cv2.setNumThreads(1)`):**

| Component | New Clips | New Shards | New Disk (`T=8, 512²`) | Est. Wall Time (`16` Cores) | Worker Peak RSS | Sibling `L_dist` Coverage |
|---|---:|---:|---:|---:|---:|---:|
| Base `train_manifest_v8_clean.json` | `71,611` *(in-place)* | `298` *(in-place)* | **`0.0 GB`** | `0.0 min` | — | `62.4%` weighted |
| Classical 4-Feature Firewall (`mevisv2`) | — | — | `<0.01 GB` | `0.6 min` | `<0.4 GB` | — |
| `mevisv2` (`train`, leak-quarantined) | `4,800` | `16` | `30.4 GB` | `~3.0 min` | `<0.3 GB` | `~98–100%` |
| `lvis_pseudo` (`3k`) + `coco_pseudo` (`1k`) | `4,000` | `14` | `25.3 GB` | `~2.5 min` | `<0.3 GB` | `100.0%` |
| **`sav_long` (`stride 16..96`, manual 3:1)** | **`12,000`** | **`40`** | **`75.9 GB`** | **`~7.0–8.5 min`** | `<0.25 GB` | **`~98.0%`** |
| **Total `train_manifest_v9_mevis_lvis_longsav.json`** | **`92,411` clips** (`40` datasets) | **`368` shards** | **`~131.6 GB`** *(on `28 TB` free = `0.47%`!)* | **`~13.5–15.0 min`** *(or `~7.5 min` @ `32` cores)* | `<4.5 GB` total | **`~75%+` weighted** |

*(Optional `15,000`-clip `sav_long` variant: `+19.0 GB` disk, `+1.8 min` on `16` cores -> `95,411` clips; `12,000` is the recommended sweet spot because `reps@100k = 1.12×` already yields ~90% fresh unique clips every `600 s` run!)*

### 3.3 Exact Verified KKT Sampling Preset: `v9_mevis_lvis_longsav_balanced`

Computed directly via `compute_v6_natocc_balanced_weights(...)` (`src/second_opt/vos/data.py:1858`, exact KKT active-set solver, `sum(p) == 1.000000000`, **`0.0% pvsg`**):

```python
V9_LONGSAV_HARD_DOMAINS: frozenset[str] = V8_CLEAN_HARD_DOMAINS | frozenset(
    {"sav_long", "lvis_pseudo", "coco_pseudo"}
)
V9_LONGSAV_DOMAIN_CAPS: dict[str, float] = {
    "sav": 0.135,          # short-stride SA-V (Custom sav 76.1% anchor)
    "sav_long": 0.135,     # long-stride SA-V (Primary SA-V stride 16..96!) -> 27.0% total SA-V
    "lvos_v2": 0.070,      # native long-horizon LVOS v2
    "mosev2": 0.070,       # complex multi-object occlusion
    "lvvis": 0.060,        # open-vocab multi-object
    "mevisv2": 0.050,      # leak-quarantined motion-rich MeViS v2
    "lvis_pseudo": 0.028,  # 1,203-class fine-grained tiny/boundary pseudo-video
    "coco_pseudo": 0.008,  # 80-class multi-object pseudo-video
    "burst": 0.024,        # long-tail crowded tracks
    "davis2017": 0.008,    # crisp boundary anchor
    "mots20": 0.016,       # dense pedestrian siblings
    "vkitti2": 0.014,      # synthetic crisp driving siblings
}
# sav_floor = 0.135, max_repeats = 5.0, small_hard_max_repeats = 6.5 (N < 100)
```

| Domain / Group | `v8_clean` (`71.6k`) | `v8_clean + mevis` (`76.4k`) | **`v9_mevis_lvis_longsav` (`92.4k`)** | `v9` Clips `N` | `reps @ 100k` | Protection Check |
|---|---:|---:|---:|---:|---:|---|
| `sav` (short `stride <= 16`) | `27.00%` | `27.00%` | **`13.50%`** | `25,074` | `0.54×` | Protects Custom `sav` (`76.1%`) |
| **`sav_long` (`stride 16..96`)** | `0.00%` | `0.00%` | **`13.50%`** | `12,000` | `1.12×` | **Exact `50:50` short/long `SA-V` (`27.0%` total!)** |
| `lvos_v2` | `7.00%` | `7.00%` | **`7.00%`** | `3,012` | `2.32×` | **`20.5%` combined real long-stride (`sav_long + lvos_v2`)!** |
| `mosev2` + `lvvis` + `mevisv2` | `14.30%` | `19.80%` | **`18.00%`** | `19,179` | `0.76–1.08×` | Multi-object occlusion & motion |
| `lvis_pseudo` + `coco_pseudo` | `0.00%` | `0.00%` | **`3.60%`** | `4,000` | `0.80–0.93×` | Open-vocab fine-grained boundaries (`<= 4%` safe cap!) |
| `burst` + `davis2017` + `mots20` + `vkitti2` | `6.70%` | `6.70%` | **`6.20%`** | `4,453` | `1.16–3.11×` | Crowds, driving, crisp DAVIS |
| **Other-28 Custom Domains** | `45.00%` | `39.50%` | **`38.20%`** | `28,693` | `<= 6.5×` | **`0.967×` of `v8+mevis`! `1.000×` EXACT on `aot`, `fred`, `animaltrack`, `imageomics_4k_drones`, `ua_detrac`!** |

### 3.4 Exact 1-Command Post-`gen8b_full` Build & Verification Gates

Run strictly **AFTER `gen8b_full` finishes and GPUs 0–7 are idle** (`CUDA_VISIBLE_DEVICES=""`):

```bash
# 1. Dry-run: firewall + exact sav_long blocklist & stride-quota check (~40 s, 0 shards written)
CUDA_VISIBLE_DEVICES="" /home/catid/second/.venv/bin/python \
  /home/catid/second/scripts/build_v9_mevis_lvis_manifest.py \
  --base-manifest /home/catid/second/data/manifests/train_manifest_v8_clean.json \
  --out-memmap-dir /home/catid/video_data/memmap_v9_mevis_lvis_longsav_t8 \
  --out-manifest /home/catid/second/data/manifests/train_manifest_v9_mevis_lvis_longsav.json \
  --mevis-target-clips 4800 --lvis-clips 3000 --coco-clips 1000 --sav-long-clips 12000 \
  --workers 16 --dry-run

# 2. Full 1-command build + automatic VOSMemmapDataset(verify_sha256=True) & leak/sibling audit (~14 min)
CUDA_VISIBLE_DEVICES="" /home/catid/second/.venv/bin/python \
  /home/catid/second/scripts/build_v9_mevis_lvis_manifest.py \
  --base-manifest /home/catid/second/data/manifests/train_manifest_v8_clean.json \
  --out-memmap-dir /home/catid/video_data/memmap_v9_mevis_lvis_longsav_t8 \
  --out-manifest /home/catid/second/data/manifests/train_manifest_v9_mevis_lvis_longsav.json \
  --mevis-target-clips 4800 --lvis-clips 3000 --coco-clips 1000 --sav-long-clips 12000 \
  --workers 16
```

**Mandatory Sign-Off Gates Before Training:** (1) `n_forbidden == 0`, `n_leaks == 0`, `dataset_counts.get("pvsg", 0) == 0`; (2) `sav_long` audit confirms `0` overlap with `val_blocklist` / `{val,custom_val,test}_videos.json` / `unified/sav/{val,test}.jsonl`, `100%` `stride >= 16`, `>= 75%` `stride >= 28`, `>= 95%` sibling `L_dist` (`100% rgb_exact`, `0% IoU > 0.05`); (3) `mevisv2_firewall_report.json` quarantines `6aafe54040d5` & passes `@vos-verifier`; (4) all 9 prior locked manifest SHAs strictly untouched.

---

## 4. Exact `B1` SymInt-Compiled GPU Online Long-Stride Emulation Spec (`data.py::gpu_vos_augment`)

Works **immediately on Day 1** on `train_manifest_v8_clean.json` (zero disk rebuild!) AND composes cleanly with `train_manifest_v9_mevis_lvis_longsav.json`. Designed to fit live `src/second_opt/vos/data.py` (`gpu_vos_augment` `L855–1745`, `_get_or_build_compiled_aug` `L2595–2700`, `AsyncVOSBatchPrefetcher` `L2300–2968`) with **`0` extra `F.grid_sample` passes**, **`0` CUDA D2H syncs**, **`0` Dynamo recompiles** across `256² -> 384² -> 512² [-> 640²]`, and **`<0.08 ms/batch`** overhead on B300.

### 4.1 Master `p = 0.50` Trigger & Already-Long-Stride Skip Guard

- Draw ONE per-clip Bernoulli master gate inside `gpu_vos_augment`:
  ```python
  do_b1 = (torch.rand((bsz,), device=device, generator=generator) < p_b1)
  if b1_skip_mask is not None:
      do_b1 = do_b1 & (~b1_skip_mask)  # (B,) bool: True for sav_long / lvos_v2 on v9!
  ```
- **Default `b1_longstride_prob = 0.50` on `v8_clean`:** Strictly leaves **`50%` of clips untouched** by `B1` spatial jumps (preserving smooth short-stride motion so `Custom Val` `79–81%` and `DAVIS17` never regress!), while turning the other `50%` into exact `stride 24..64` emulations!
- **Mutual Exclusion with `temporal_stride_v2`:** Set **`--temporal-stride-prob 0.0`** permanently (`g8a_1` proved backward jumps hurt `-0.76 pp`; `B1` + `sav_long` provide 100% forward-causal long-stride training!).

### 4.2 Sub-Mechanism A: Single-Pass Composed Per-Frame (`t=1..T-1`) Spatial Jump + Scale + Rotation (`0.00 ms` Extra `grid_sample`!)

Instead of adding a second `F.grid_sample` (which wastes HBM bandwidth and causes double bilinear blur), **compose** `B1`'s per-frame `t=1..T-1` jump directly with clip-level `theta (B, 2, 3)` (`data.py:1252-1258`) BEFORE `_affine_grid_2d`:

1. **Exact Clip-Level Geometry (`t = 0` Strictly Unchanged!):**
   Let clip-level `theta` (`data.py:1252`) have `2×2` linear part $A_0(b)$ and translation $t_0(b)$ (already folding `hflip`, `tiny_zoom`, `tiny_zoom_in`, `scale_jitter`, `affine`, `aniso_ar`). At $t=0$, **always** set `theta_bt[b, 0] = theta[b]` so `m0_warped` and `keep_warp` (`data.py:1261-1264`) are **100% bit-exact identical** to existing `gpu_vos_augment` (`t=0` GT prompt is never shifted away or degraded!).
2. **Per-Frame Centroid Extraction on `t = 0..T-1` (SymInt-Safe, `0` D2H Syncs):**
   Reusing `_get_spatial_coords(device, h, w)`:
   ```python
   m_hw_bt = masks[:, :, 0]                                   # (B, T, H, W)
   area_bt = m_hw_bt.sum(dim=(-2, -1))                        # (B, T)
   has_fg_bt = area_bt > 0.5                                  # (B, T)
   cy_raw = ((m_hw_bt.sum(dim=-1) * ys.view(1, 1, h)).sum(dim=-1) / area_bt.clamp(min=1.0) + 0.5) * (2.0 / h) - 1.0
   cx_raw = ((m_hw_bt.sum(dim=-2) * xs.view(1, 1, w)).sum(dim=-1) / area_bt.clamp(min=1.0) + 0.5) * (2.0 / w) - 1.0
   ```
3. **Per-Frame `t = 1..T-1` Jump Matrix $A_t(b, t)$ & Target-Preserving Inverse Composition:**
   - **Scale:** Sample `log_s_t ~ U(log(s_lo), log(s_hi))` with `(s_lo, s_hi) = (0.55, 1.85)` at `>= 384²` (and **`s_lo = 0.75`** at Stage-1 `256²` via a dynamic tensor guard or `min_px` check — protecting sub-patch tiny objects at `256²`!). For already-tiny targets (`is_small_t0 = (m0_area_px < 256) | (m0_area_frac < 0.005)`, already computed at `data.py:1068`!), clamp **`s_t >= 0.85`** so `<0.5%` objects never vanish!
   - **Mild Rotation:** `ang_t ~ U(-12°, +12°)`. Form $A_t(b, t) = s_t^{-1} R(\text{ang}_t)$ (`A_t[:, 0] = I_2`).
   - **50/50 Correlated-Drift / Global-Teleport Destination Centroid `d_out(b, t) ∈ [-0.72, +0.72]`:**
     - **50% Mode A (Fast Pan / Correlated `stride 24..40` Walk):** `step ~ U(-0.28, +0.28)` per frame (`step[:, 0] = 0`), `d_walk = (c_clip0 + cumsum(step, dim=1)).clamp(-0.72, 0.72)` (`~70–145 px/step` at `512²`).
     - **50% Mode B (Multi-Second Cut / `stride 48..64` Global Teleport):** independent `d_tele ~ U(-0.72, +0.72)` (`~120–320 px` global relocations!).
   - **Exact Single-Pass Composed Affine `theta_bt (B, T, 2, 3)`:**
     $$A_{\text{comp}}(b, t) = A_0(b)\, A_t(b, t), \qquad t_{\text{comp}}(b, t) = c_{\text{raw}}(b, t) - A_{\text{comp}}(b, t)\, d_{\text{out}}(b, t)$$
     *(When `~has_fg_bt[b, t]` — i.e., a naturally absent background frame — substitute plain random shift `t_comp = t_0(b) + U(-0.25, +0.25)` so absent frames pan naturally too!)*  
     Plug $p_{\text{out}} = d_{\text{out}}(b, t)$ into `grid_sample`: $p_{\text{raw}} = A_{\text{comp}} d_{\text{out}} + (c_{\text{raw}} - A_{\text{comp}} d_{\text{out}}) = c_{\text{raw}}(b, t)$ — **mathematically guaranteeing the visible target lands cleanly inside `[-0.72, +0.72]` without accidental crop-out**, while inheriting clip-level `hflip` and `scale_jitter` in **ONE** `F.grid_sample`!
   - **Per-Frame `zoom_out_mean_pad` Upgrade (`data.py:1276`):** Compute `oob` from **`grid_bt` `(B, T, 1, H, W)`** (instead of `grid_base` `(B, 1, 1, H, W)`!) when `b1_longstride_prob > 0.0`, eliminating reflected ghost target copies across all `t=1..T-1` spatial jumps!
   - **Co-Warped Aux Masks:** `masks`, `ignore`, and `distractor` ALL warp with the exact same `grid_bt`, keeping sibling `L_dist` masks 100% pixel-aligned with RGB!
   - **Safety Gate:** Select `theta_final = where(do_b1_t1, theta_comp, theta_clip_expanded)` where `do_b1_t1 = do_b1[:, None] & (t_grid >= 1)` (`keep_warp` extended to `keep_warp | do_b1` when `m0_warped >= min_px_eff`). When `p_b1 == 0.0`, `do_b1` is all-False -> **bit-exact parity** with existing `gpu_vos_augment`!

### 4.3 Sub-Mechanism B: Non-Double-Occluding Interior Reappearance Occlusion (`data.py:1454-1693`)

Reuses the existing branchless `occ_aug_v2` engine (**`0` extra `grid_sample` kernels!**) while fixing two subtle failure modes:

1. **Zero Double-Occlusion & Natural-Occlusion Preservation:**
   - Detect naturally occluded clips first: `already_has_absent = (masks[:, 1:].sum(dim=(2, 3, 4)) < 0.5).any(dim=1)` (`(B,)` bool, zero syncs!).
   - Replace (NEVER stack!) the clip occlusion probability cleanly:
     ```python
     eff_p_occ = torch.where(do_b1, p_b1_occ, p_occ)  # e.g. 0.65 on B1 half, 0.25 on smooth half
     do_occ_clip = (torch.rand((bsz,), device=device, generator=generator) < eff_p_occ) & (~already_has_absent)
     ```
2. **Guaranteed Interior Placement for Reappearance (`t_start + k_run <= T - 1`):**
   - On `do_b1` clips, clamp `max_start_b1 = (t_len - 1 - k_run).clamp(min=1)` (leaving at least frame `t = T - 1` un-occluded!) instead of `t_len - k_run`, ensuring every `B1` occlusion episode produces a genuine **`1 -> 0+ -> 1` reappearance**!
3. **Mode Mix Shift on `B1` Clips (Zero Box Artifacts):**
   - Standard smooth clips keep `occ_aug_v2`'s `40%` Mode 1 (sweeping donor) / `35%` Mode 2 (cutaway/pan) / `25%` Mode 3 (local patch).
   - `B1` clips shift `mode_u` thresholds via `torch.where(do_b1, ...)` to **`40%` Mode 1 (sweeping distinct-clip donor) + `60%` Mode 2 (`50%` full-frame scene cutaway / `50%` out-of-FOV camera pan) + `0%` Mode 3** — matching real `SA-V` full-frame exits and occluder sweeps cleanly!

### 4.4 Sub-Mechanism C: Distinct-Clip `(b+1)%B` Hard-Distractor Paste + Live `L_dist` Union Fix (`0%` Self-Clone!)

- **Strict Anti-Regression Law:** `hard_distractor_prob` (`R5-2` Evil-Twin self-clone, `data.py:1376-1449`) stays **permanently locked at `0.0`** (proved `-1.30 pp` in Gen 5 due to target-identity contradiction!).
- **Unified Single-Pass Distinct-Clip Paste (`data.py:1318-1374`):**
  - Replace `do_cp = u_cp < p_cp` with `eff_p_cp = torch.where(do_b1, p_b1_dist, p_cp)` (`0.55` on `B1` clips vs `0.35` on smooth clips -> **zero double-pasting**!).
  - On `B1` clips, sample per-frame `(tx_cp_bt, ty_cp_bt)` (`(B, T)`) instead of static clip-level `(tx_cp, ty_cp)` AND apply a `50%` **pop-in gate on `t = 0`** (`d_m_t0 = 0` on half of `B1` pasted clips so look-alike distractors suddenly enter at `t >= 1`!), keeping `t=0` target 100% protected via `t0_guard` (`3×3 max_pool2d`).
- **CRITICAL Live Bug/Synergy Fix (`data.py:1372-1373` & `data.py:2926`) — Union Pasted Donors Into `distractor_mask` for `L_dist`!**
  - Currently `data.py:1373` does `distractor = torch.where(cp5, distractor * (1.0 - d_m_clean), distractor)` — *erasing* pasted distractors instead of marking them! And `data.py:2926` drops `dist_out` whenever disk `has_distractor == False`!
  - Fix (controlled by static bool `b1_paste_to_distractor: bool = True`):
    ```python
    # data.py:1372-1374 (distinct-clip donor d_m_clean is 100% non-target foreground!)
    if distractor is not None:
        d_new = (distractor * (1.0 - d_m_clean) + d_m_clean).clamp_(0.0, 1.0) if b1_paste_to_distractor else (distractor * (1.0 - d_m_clean))
        distractor = torch.where(cp5, d_new * (1.0 - masks), distractor)
    # data.py:2926 (keep dist_out whenever EITHER disk siblings OR pasted distractors are active!)
    distractor_out = dist_out if (has_distractor or (self.load_distractors and b1_paste_to_distractor and cp_active)) else None
    ```
  - **Payoff:** Lifts live `L_dist` (`--distractor-loss-weight 0.10`) non-empty distractor coverage from `~62%` → **`~85–90%`** across ALL 40 datasets at **`0.00 ms`** extra cost!

### 4.5 Empirically Verified `B1` Simulation vs Primary `SA-V` & Custom Val (`128` Real `train_v8_clean` `sav` Clips)

| Stream | `adj_IoU` | `t0_IoU` | `\|log(At/A0)\|` | `absent_t1+` | `clips_w_occ` | `reap/clip` | Target Match |
|---|---:|---:|---:|---:|---:|---:|---|
| **Primary Val `SA-V` (`n=293`)** | **`11.4%`** | **`5.9%`** | **`0.92`** | **`28.3%`** | **`73.4%`** | **`0.72`** | Primary Eval Target |
| **Primary Val `LVOS_v2` (`n=239`)** | **`12.7%`** | **`7.7%`** | **`0.85`** | `8.2%` | `29.3%` | `0.24` | Primary Eval Target |
| **Custom Val `sav` (`n=411`)** | **`44.4%`** | **`29.3%`** | **`0.49`** | `1.9%` | `7.8%` | `0.09` | Custom Val Anchor |
| **Our Untouched Smooth Half (`50%`)** | **`43.0%`** | **`27.9%`** | **`0.44`** | `11.9%` | `22.7%` | `0.05` | **Matches Custom `sav`!** |
| **Our `B1`-Activated Half (`50%`)** | **`11.4%`** | **`8.3%`** | **`0.76`** *(+`sj` → `~0.85`)* | **`27.3%`** | **`77.3%`** | **`0.60`** | **Exact Primary `SA-V` match (`12×` reap!)** |
| **Combined Batch (`50/50` Mix)** | `31.3%` | `20.1%` | `0.57` | `22.4%` | `60.2%` | `0.41` | Dual-regime mastery! |

### 4.6 SymInt Compilation Contract (`0` Recompiles) & ProgRes / WSD Cooldown Schedule

1. **Extend `_AUG_PROB_IDX` & Pinned Prob Vector (`19 -> 22` FP32 Slots, `data.py:713, 2421-2429, 2890-2914`):**
   - Keep slots `0..18` **100% unchanged** (`hflip..eff_min_px`).
   - Add 3 tensor-backed slots: **`19: "b1_longstride_prob"`**, **`20: "b1_occ_prob"`**, **`21: "b1_dist_paste_prob"`**.
   - Extend `_get_or_build_compiled_aug` signature (`data.py:2605`) with static bools `("b1_longstride_prob" in ever_on)`, `b1_paste_to_distractor`, and optional `has_b1_skip_mask` (`b1_skip_mask: torch.Tensor | None` shaped `(B,)` passed alongside `valid_g`, zero SymInt dim dependence!).
   - All spatial coordinate math uses `_get_spatial_coords` + `_affine_grid_2d` (NO `F.affine_grid`, NO Python `if` on tensor values, NO `.item()`) -> **1 compiled graph serves `256² -> 384² -> 512² -> 640²` with `0` recompiles!**
2. **Exact ProgRes + WSD Cooldown (`aug_cooldown_frac = 0.25`) Schedule (`train_vos.py:6322-6415`):**
   - **Stage-1 `256²` Tiny-Object Guard:** Keep `b1_longstride_prob` active from Step 1, while gating `tiny_zoom_prob = 0.0` at `< 512²` (existing guard) and keeping static `s_lo = 0.55` inside the compiled graph while clamping `s_t >= 0.85` whenever `is_small_t0 = (m0_area_px < 256) | (m0_area_frac < 0.005)`. Because `is_small_t0` is tensor-valued, it automatically protects sub-patch targets at `256²` with **zero SymInt branching, zero graph breaks, and zero recompiles**!
   - **WSD Cooldown (Final `25%` of `600 s`):**
     - **Immediate `v8_clean` Runs (No `sav_long` Yet):** Peak `b1_longstride_prob = 0.50`, `b1_occ_prob = 0.65`, `b1_dist_paste_prob = 0.55` -> linearly anneal to **non-zero floors `(0.15, 0.20, 0.15)`** (matching `occ_cooldown_floor = 0.15` so `Local4DCorr` never re-overfits short-stride during cooldown!).
     - **Post-Build `v9_mevis_lvis_longsav` Runs (`sav_long 13.5% + lvos_v2 7.0% = 20.5%` Real Long-Stride!):** Enable `b1_skip_datasets = {"sav_long", "lvos_v2"}` (`b1_skip_mask`), lower peak to **`b1_longstride_prob = 0.35`, `b1_occ_prob = 0.55`, `b1_dist_paste_prob = 0.50`**, and cool down cleanly to **`(0.05, 0.15, 0.10)`** so real photographic long-stride `sav_long` + `lvos_v2` carry the final WSD sharpening!

### 4.7 Mandatory Implementation & Unit-Test Verification Checklist (Post-Freeze)

Before any Gen 9 GPU screen uses `B1`, add tests in `tests/test_vos_data.py` asserting:
1. **Bit-Exact Legacy Parity:** With `b1_longstride_prob=0.0` (and `b1_paste_to_distractor=False`), output `(frames, masks, valid, ignore, distractor)` matches pre-`B1` `gpu_vos_augment` bit-for-bit (`max_abs_diff == 0.0`).
2. **`t = 0` Prompt Invariance:** Under `b1_longstride_prob=1.0`, `masks[:, 0]` equals clip-level warped `m0_warped` identically, `occ_frame_mask[:, 0]` is strictly all-False, and `copy_paste` `d_m_clean[:, 0]` has `0` overlap with `masks[:, 0]` (`(d_m_clean[:, 0] * masks[:, 0]).sum() == 0`).
3. **Exact Geometric Alignment & `L_dist` Union:** Under `b1_longstride_prob=1.0, b1_dist_paste_prob=1.0, b1_paste_to_distractor=True`, `(distractor_out & (masks_out > 0.5)).sum() == 0` and pasted donor pixels appear in `distractor_out` even when input disk `has_distractor == False`.
4. **Zero-Recompile SymInt Compile Test (CUDA):** Run `_compiled_aug_core` sequentially through `(256, 256) -> (384, 384) -> (512, 512) -> (640, 640)` while mutating `_probs_gpu[19:22]` (simulating WSD cooldown!) and assert `torch._dynamo.utils.counters["frames"]["total"] == 1` (**`0` recompiles**) and **`0` CUDA D2H syncs** (under `torch.cuda.set_sync_debug_mode("error")`), plus steady latency `< 0.15 ms` at `512²`!
5. **`b1_skip_mask` Exactness:** Clips with `b1_skip_mask[b] == True` (`sav_long`, `lvos_v2`) never receive `B1` per-frame spatial teleport.
