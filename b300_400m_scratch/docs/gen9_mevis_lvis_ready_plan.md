# Gen 9 Ready-to-Execute Plan: Leak-Free `train_manifest_v9_mevis_lvis.json` (`MeViS v2` + `LVIS` + `COCO`)

> **Status:** Lightweight Metadata-Only Read-Only Audit & Post-`gen8b_full` Execution Plan (`0` GPU use, `0` heavy decoding, `0` edits to `src/` / `scripts/` / `tests/`).  
> **Strict Compliance Invariant (`external/autolabel_video/AGENTS.md`):** 100% from-scratch — **ZERO** pretrained neural weights (even for perceptual dedup: strictly **NO** SigLIP, DINO, CLIP, or SAM 2.1!), **ZERO** `Ego4D` / `EPIC-KITCHENS` (`VISOR`, `VOST`) / `AVA` / `HACS` / `PVSG` / `TAO`, and **ZERO** eval leakage against `val_blocklist.json` + `{val,custom_val,test}_videos.json` + `mosev2/val_first_frame` + `mose/valid` + `mevisv2/{valid,valid_u}` + `coco/val2017` + `lvis_val`.

---

## 1. Verified On-Disk Inventory (Paths, Archive Layouts, Counts, & Pitfalls)

Every path and count below was audited directly from disk headers/JSONs (`<3 s`, zero extraction):

| Source | Verified Local Path | Scale & Exact Schema | Verified Format & Build-Time Pitfalls Caught |
|---|---|---|---|
| **Base Manifest (`v8_clean`)** | `/home/catid/second/data/manifests/train_manifest_v8_clean.json` (`SHA 0c18bab4c1898c21...`) | **`71,611` clips**, `298` shards, `36` clean datasets (`T=8, 512²`) | Already **`0` `pvsg`**, `0` forbidden, `0` eval leaks; includes `mots20` (`959`) + `vkitti2` (`1,172`) with `100%` sibling coverage. Referenced **in-place (`0` bytes copied!)**. |
| **`MeViS v2` (`train`)** | `/home/catid/video_data/raw/mevisv2/train/` (`JPEGImages.tar` `15.48 GB`, `meta_expressions_v2.json` `3.7 MB`, `mask_dict.json` `411.0 MB`) | **`1,662` videos**, **`6,719` unique `(vid, obj_id)` tracks** (`80.0%` multi-obj, `mean 4.04` objs/vid, `med=60` fr) | 1. **100% 1-to-1 linkage:** `0 / 6,719` objects have `>1` `anno_id` (`mask_dict[str(anno_id)]` aligns 1:1 with `videos[vid]["frames"]`).<br>2. **Unsorted tar members:** format is `JPEGImages/<vid>/<stem>.jpg` (unsorted inside tar!) -> build 1-pass `(name -> offset, size)` table (`~1.8 s`), then `os.pread` exact frame stems in `spawn` workers (`0` loose disk extraction!).<br>3. **Memory hygiene:** `mask_dict.json` (`411 MB` -> `~1.2 GB` dict) MUST be pre-sliced per shard before `mp.get_context("spawn")` (`<250 MB` worker RSS).<br>4. **Proven eval leak caught (`#792`):** MeViS re-hashes MOSE IDs into 12-char hex (`6aafe54040d5 == custom_val:e53611da`) -> **MANDATORY classical perceptual firewall (§2)!** |
| **`MeViS v2` (`valid` & `valid_u` — EVAL BANK ONLY!)** | `/home/catid/video_data/raw/mevisv2/{valid,valid_u}/` (`JPEGImages.tar` `2.02 GB` + `0.75 GB`) | `140` + `50` videos (`mask_dict.json`: `745` + `206` tracks) | **Strictly excluded from training** and indexed into the classical firewall eval bank to prevent internal MeViS val leaks. |
| **`LVIS v1` (`lvis_train`)** | `/home/catid/video_data/unified/coco/lvis_train.jsonl` (`0.42 GB` + `.idx.npy`) + `/home/catid/video_data/extracted/coco/train2017/` (`118,287` JPGs) | **`100,170` images**, **`1,270,141` pixel masks**, **`1,203` fine-grained classes** (`9.11` clean objs/img, `84.2% >=2` siblings, `57.1%` tiny `<0.5%`) | **`100.0%` (`100,170/100,170`) live in `train2017` (`0` in `val2017`, `0` overlap with `lvis_val.jsonl`!)**. High-precision polygon RLEs (`track["name"]`, `track["flags"]`, `track["masks"][0]`). |
| **`COCO 2017` (`coco_train`)** | `/home/catid/video_data/unified/coco/coco_train.jsonl` (`0.39 GB` + `.idx.npy`) + `/home/catid/video_data/extracted/coco/train2017/` | **`118,287` images**, **`859,999` pixel masks**, `80` classes (`6.14` clean objs/img, `79.6% >=2` siblings) | **Overlap catch:** `100,170` overlap `lvis_train`; **`15,000` of the remaining `18,117` are in `lvis_val.jsonl`** (`lvis_val` = `4,809 val2017 + 15,000 train2017`)! **Safe zero-overlap rule:** sample `coco_pseudo` strictly from `lvis_train` image IDs **unused** by the `lvis_pseudo` draw (or the `3,117` non-`lvis_val` `coco_only` IDs) -> **0 `val2017`, 0 `lvis_val`, 0 duplicate base images!** |
| **Existing Builders (Reusable Helpers)** | `/home/catid/second/scripts/{build_vos_cache,build_v6b_lvos_manifest,build_v7_t16_real_manifest,build_v8_extra_tracks}.py` | Proven `write_vos_shard`, `build_strict_eval_blocklist`, `_plan_shared_multistride_windows`, `verify_manifest_readback` | Import directly into ONE new self-contained builder **`scripts/build_v9_mevis_lvis_manifest.py`** (0 edits to prior scripts/manifests!). |

---

## 2. Architecture of `scripts/build_v9_mevis_lvis_manifest.py` (100% Classical, Zero-Leak, Zero-PVSG)

### Stage 1 — Classical 4-Feature Perceptual Dedup Firewall (`<30 s` on `16` CPU Cores, `0` Pretrained Weights!)
- **Eval Bank (`~20,036` frames, `~65 MB` RAM):** Extract square-resized `(64-bit dHash, 63-bit DCT pHash, 768-D zero-mean unit-L2 16×16 RGB t16, 128-bin 8×4×4 HSV hist)` on:
  - ALL `8` frames of every clip in `val_videos.json` (`4,784`), `custom_val_videos.json` (`10,280`), `test_videos.json` (`2,224`);
  - `unified/mosev2/val_first_frame.jsonl` (`433` frames);
  - `extracted/mose/valid/JPEGImages` (`311 × 5 = 1,555` frames);
  - `raw/mevisv2/{valid,valid_u}/JPEGImages.tar` (`190 × 4 = 760` frames).
- **Query (`raw/mevisv2/train/JPEGImages.tar`):** `os.pread` `K = 8` uniformly spaced frames (`linspace(0, N-1, 8)`) per video (`1,662 × 8 = 13,296` frames) **+ H-flipped copies**.
- **Two-Tier Conservative Quarantine Gate (`100.0%` recall calibrated on live `6aafe54040d5 == custom_val:e53611da`):**
  - **Tier 1 (Single-Frame Hit):** `(cos16 >= 0.86 & hsv >= 0.70)` OR `(dH <= 10 & pH <= 12 & hsv >= 0.65)` OR `(cos16 >= 0.93)`.
  - **Tier 2 (Multi-Frame Same-Video Corroboration):** `>= 2` frames of candidate match the SAME eval video with `(cos16 >= 0.76 & hsv >= 0.75)` OR `(dH <= 14 & hsv >= 0.80)`.
- **Outputs Audit Artifacts:** Writes `/home/catid/video_data/memmap_v9_mevis_lvis_t8/mevisv2_firewall_report.json` (quarantined IDs, matched eval video + scores, AND top-20 borderline surviving videos for `@vos-verifier` sign-off!).
- **MOSE-Train Diversity Tagging (`<10 s`):** Runs the same classical matcher vs `extracted/mose/train/JPEGImages` (`1,507` vids) to tag `mevis_unique` vs `mevis_mose_reann`, prioritizing `mevis_unique` (`4–6` clips/vid) and dense `>=3`-object sibling windows on `mevis_mose_reann` (`1–2` windows/vid).

### Stage 2 — Pack Clean `mevisv2` (`~4,800` Clips, `~30 GB`, `100%` Sibling `L_dist` + Full-Horizon Long-Span!)
- Directly honors `#800`'s `g8b_1/g8b_2` horizon finding (`LVOS early_JF` dropped when `temporal_stride=0` lacked long spans):
  - **`85%` strictly monotonic Multi-Stride `{1, 2, 3, 4}`** (zero tail-clamping duplicates) + **`15%` full-video uniform long-span (`s_long = 5..20`)** + genuine disappear→reappear occlusion episodes (`valid=1`, `occlusion_supervision_valid=True`).
  - Shared temporal windows emit `2–4` simultaneous tracks with `clip_id = f"mevisv2:train:{vid}:w{win_idx:04d}:tr{oid}:f{f0}:s{f7}"` -> **`~98–100%` bit-exact identical-RGB siblings** automatically picked up by `VOSMemmapDataset(load_siblings=True)`!

### Stage 3 — Pack Hole-Free `lvis_pseudo` (`3,000` Clips) + `coco_pseudo` (`1,000` Clips) (`~25 GB`)
- Strictly `train2017` images (`0` `val2017`, `0` `lvis_val`, `0` duplicate base images), dropping `FLAG_CROWD` (`flags & 2`) and filtering `area >= 128 px`, `area_frac ∈ [0.001, 0.45]`, requiring `>= 2` clean non-crowd objects per base image.
- **2-Layer Classical Physics (Zero Holes, Zero Neural Inpainting):**
  1. Continuous Hermite camera trajectory across `t=0..7`: zoom `±20%` (`<=3%/fr`), pan `<=28 px/fr` (inside `Local4DCorr` `r=3`), gentle roll `±6°`, exposure drift `±4%`, emitting **`2` sibling tracks per shared camera window** (`100%` `L_dist` sibling coverage!).
  2. **`60%` Cross-Image Sweeping Occluder (`35%` partial / `25%` full occlusion→reappear on `t=3..4`):** clean non-crowd donor from a distinct `train2017` image, mild luminance match, `3×3` feathered alpha, guaranteed `0` overlap at `t=0`, subtracted cleanly from `masks[1:]` (`valid=1` on all frames!).

### Stage 4 — Merge onto `v8_clean` & Sampling Weights (`v9_mevis_lvis_balanced`)
- Merges `v8_clean` (`298` shards, `71,611` clips, referenced in-place!) + `mevisv2` (`~16` shards, `~4,800` clips) + `lvis_pseudo` (`10` shards, `3,000` clips) + `coco_pseudo` (`4` shards, `1,000` clips) -> **`data/manifests/train_manifest_v9_mevis_lvis.json` + `.sha256`** (**`~80,411` clips**, `~328` shards, `39` clean datasets, `~55 GB` total new disk on `/home` [`28 TB` free!]).
- **6-Line Weight Wiring in `src/second_opt/vos/data.py` (Post-Freeze):** `v8_clean_balanced` (`data.py:2001-2012`) **already** defines `"mevisv2": 0.055`! Add `v9_mevis_lvis_balanced` extending `V8_CLEAN_DOMAIN_CAPS` with `"lvis_pseudo": 0.035, "coco_pseudo": 0.010` (`4.5%` combined pseudo-video, `5.5%` `mevisv2`, `26.5%` `sav`, `7.0%` `mosev2`, `7.0%` `lvos_v2`, `1.8%` `mots20`, `1.5%` `vkitti2`, **`0.0%` `pvsg`**!).

---

## 3. Exact 1-Command Post-`gen8b_full` Execution & Verification Plan

Run strictly **AFTER `gen8b_full` finishes and GPUs 0–7 are idle** (`CUDA_VISIBLE_DEVICES=""`, total wall time **`~6–9 min`** on `16` CPU cores!):

```bash
# 1. Dry-run & classical firewall calibration check (~35 s; 0 shards written, dumps firewall report!)
CUDA_VISIBLE_DEVICES="" /home/catid/second/.venv/bin/python \
  /home/catid/second/scripts/build_v9_mevis_lvis_manifest.py \
  --base-manifest /home/catid/second/data/manifests/train_manifest_v8_clean.json \
  --out-memmap-dir /home/catid/video_data/memmap_v9_mevis_lvis_t8 \
  --out-manifest /home/catid/second/data/manifests/train_manifest_v9_mevis_lvis.json \
  --mevis-target-clips 4800 --lvis-clips 3000 --coco-clips 1000 \
  --workers 16 --dry-run

# 2. Full 1-command build + automatic VOSMemmapDataset(verify_sha256=True) & sibling/leak audit (~6-8 min)
CUDA_VISIBLE_DEVICES="" /home/catid/second/.venv/bin/python \
  /home/catid/second/scripts/build_v9_mevis_lvis_manifest.py \
  --base-manifest /home/catid/second/data/manifests/train_manifest_v8_clean.json \
  --out-memmap-dir /home/catid/video_data/memmap_v9_mevis_lvis_t8 \
  --out-manifest /home/catid/second/data/manifests/train_manifest_v9_mevis_lvis.json \
  --mevis-target-clips 4800 --lvis-clips 3000 --coco-clips 1000 \
  --workers 16
```

### Mandatory Verification Gates Before Any Gen 9 GPU Run
1. **Firewall Sign-Off (`@vos-verifier`):** Inspect `mevisv2_firewall_report.json` confirming `6aafe54040d5` (and every other MOSE eval overlap) is quarantined, `0` false negatives among top-20 borderline survivors, and `0` `val2017`/`lvis_val` IDs in `lvis_pseudo`/`coco_pseudo`.
2. **Manifest Read-Back (`VOSMemmapDataset(verify_sha256=True)`):** Assert `n_forbidden == 0`, `n_leaks == 0`, `dataset_counts.get("pvsg", 0) == 0`, `100%` `rgb_exact` & `0%` `IoU > 0.05` on sampled `mevisv2`/`lvis_pseudo`/`coco_pseudo` sibling pairs, and all **9 previously locked manifest SHAs** (`val`–`v8_clean`) strictly unchanged!
