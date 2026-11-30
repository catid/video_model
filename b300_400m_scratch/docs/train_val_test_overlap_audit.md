# Train / Val / Custom-Val / Test Data Overlap & Leakage Audit

**Auditor:** `data-leak-audit` (strictly CPU-only, `CUDA_VISIBLE_DEVICES=""`, read-only on `src/`, `scripts/`, `tests/`, `data/`, `external/`, `results/`, `results_d4096/`; zero model inference on `test_locked` / `test_videos.json`)  
**Date:** 2026-11-30  
**Scope:** Active Gen 9B/10A/10B manifests (`train_manifest_v8_clean.json`, `train_manifest_v9_mevis_lvis_longsav.json`, `train_manifest_v10_t16_longsav.json`), all legacy manifests (`train_manifest_v0..v7*`), all 3 frozen evaluation splits (`val_videos.json` / `val_frozen`, `custom_val_videos.json` / `custom_val_frozen`, `test_videos.json` / `test_locked`), `val_blocklist.json`, all 1,057 memmap shards on disk, and the full VOS dataloader / B1 paste / study code stack.  
**Machine-Readable Quarantine List:** [leak_quarantine_keys.json](file:///home/catid/second/results_vos/leak_quarantine_keys.json)  
**Reusable CPU-Only Auditor & CI Gate:** [audit_data_overlap.py](file:///home/catid/second/results_vos/audit_data_overlap.py)

---

## 1. Executive Summary & Verdicts

### Headline Verdict

> [!CAUTION]
> **LEAKAGE CONFIRMED IN ACTIVE TRAINING MANIFESTS (PIXEL / GEOMETRIC LEVEL) — PURGE BEFORE GEN 10B GATE:**  
> While **metadata / `recording_key` / SHA-256 locks / dataloader code paths are 100% clean** across `v1..v10`, multi-stage **pixel, perceptual-hash (including horizontal-flip), HSV-128D, and ORB+RANSAC homography deduplication** across all `1,101,608` active+eval frames uncovered **71 confirmed Tier-A exact/same-source-video leaking training `recording_key`s** (cross-dataset aliases and intra-dataset re-ID'd clips that bypassed filename/ID blocklists).  
> - **Primary Val (`val_videos.json`):** **33** train keys → **19** `lvos_v2` val videos (**49 / 239** LVOS val clips = **20.5%**; **8.2%** of all 598 Primary Val clips), including **3 bit-exact `mae = 0.0` `512²` Charades duplicates** and **5 horizontally flipped `mosev2` copies**.
> - **Custom Val (`custom_val_videos.json`):** **38** train keys → **20** custom val videos (**21 / 1,285** clips = **1.6%**), spanning **24** intra-`mosev2` re-ID'd duplicates/slices, **12** intra-`sav` sibling source videos, **1** `lvos_v2 ↔ burst/LaSOT` alias, and **1** intra-`lvvis` duplicate.
> - **Purge cost is tiny (`0.20%–0.24%` of active training clips):** `174` clips in `v8_clean`, `185` in `v9_mevis_lvis_longsav`, and `44` in `v10_t16_longsav`. All 3 frozen eval manifests remain **100% immutable**.

> [!NOTE]
> **Critical Clean Verdicts:**
> - **`test_locked` (`test_videos.json`, 278 clips / 150 `sav` videos): ZERO (`0`) training leaks** across every single metadata, exact-hash, perceptual-hash, cosine, HSV-128D, ORB+RANSAC homography, and rare-resolution check.
> - **`davis2017` (`val_videos.json`, 66 clips): ZERO (`0`) training leaks.**
> - **`mevisv2` (firewalled in `v9`/`v10`), `lvis_pseudo`, `coco_pseudo`, `mots20`, `vkitti2`: ZERO (`0`) training leaks** (all 97 `mevisv2` leaks identified by [mevisv2_firewall_report.json](file:///home/catid/second/docs/mevisv2_firewall_report.json) are confirmed absent).
> - **Dataloader, B1 distractor paste, multi-object paste, and cache code (`data.py`, `vos_aug_triton.py`, `train_vos.py`, `synthetic_t16.py`, `run_vos_study.py`): ZERO (`0`) leakage paths.**

### Summary Matrix by Split & Manifest

| Target / Split | Clips Scanned | Unique Keys | Metadata / Key Overlap | Tier-A Pixel/Video Leaks (Train Keys → Eval Videos / Clips) | Tier-B Same-Rig / Session Keys (Advisory) | Verdict |
|---|---:|---:|---:|---|---|---|
| **`val_videos.json` (`val_frozen`)** | 598 | 325 | `0` (in `v1..v10`) | **33** keys → **19** `lvos_v2` videos (**49/598** clips; `0` DAVIS, `0` SA-V) | `0` | **FAIL (Tier-A purge required)** |
| **`custom_val_videos.json` (`custom_val_frozen`)** | 1,285 | 1,057 | `0` (`v1..v10`); `253` in legacy `v0` | **38** keys → **20** videos (**21/1,285** clips: 7 `mosev2`, 11 `sav`, 1 `burst`, 1 `lvvis`) | `116` recommended (`78` BDD rides, `36` DROID same-day rigs, `2` drone folders) + `49` `physicalai_manip` kitchen | **FAIL (Tier-A purge required)** |
| **`test_videos.json` (`test_locked`)** | 278 | 150 | `0` (all `v0..v10`) | **`0`** | `0` | **PASS (ZERO train leaks)** |
| **`val ↔ custom_val`** | 598 vs 1,285 | 325 vs 1,057 | `0` | **`0`** | `0` | **PASS** |
| **`custom_val ↔ test`** | 1,285 vs 278 | 1,057 vs 150 | `0` | **`0`** | `0` | **PASS** |
| **`val ↔ test`** | 598 vs 278 | 325 vs 150 | `0` | **1** upstream Meta SA-V sibling (`sav_005961 ↔ sav_020515`, `0` train overlap) | `0` | **ADVISORY (upstream official splits, immutable)** |

### Active Training Manifest Purge Impact

| Active Manifest (`data/manifests/`) | Total Clips | Unique Keys | Tier-A Keys Present | Tier-A Clips to Purge (%) | Tier-B Rec. Keys / Clips (%) | Tier-B All (+`kitchen`) Keys / Clips (%) |
|---|---:|---:|---:|---:|---:|---:|
| **`train_manifest_v8_clean.json`** | 71,611 | 32,063 | **67** | **174** (`0.243%`) | 116 / 391 (`0.546%`) | 165 / 527 (`0.736%`) |
| **`train_manifest_v9_mevis_lvis_longsav.json`** | 92,132 | 39,426 | **71** | **185** (`0.201%`) | 116 / 391 (`0.424%`) | 165 / 527 (`0.572%`) |
| **`train_manifest_v10_t16_longsav.json`** | 21,704 | 10,746 | **30** | **44** (`0.203%`) | 80 / 62 (`0.286%`) | 104 / 81 (`0.373%`) |

---

## 2. Layer 1: Manifest, Recording-ID, Path, Shard & SHA-256 Lock Audit

### 2.1 SHA-256 Lock & Disk Shard Integrity

- **SHA-256 Locks:** **15 / 15** `.sha256` lockfiles in [data/manifests/](file:///home/catid/second/data/manifests/) passed `sha256sum -c *.sha256` cleanly:
  - `val_videos.json`: `4484cfb5c484cb173c9b7840796fd00e54279fd64db413846bef38d535ab4f06` (`-r--r--r--`, OK)
  - `custom_val_videos.json`: `239345defbce43048a461b07e83141c478b43c6838807382dae05ae09b93ba37` (`-r--r--r--`, OK)
  - `test_videos.json`: `8d6c22124cd8d2eec57f2c2407b91d99dfceb499047ed469dd42e666b9d915f9` (`-r--r--r--`, OK)
  - `train_manifest_v8_clean.json`: `0c18bab4c1898c21f4b986b28c8337308cf545fd23430a0bc4dc1a343ff4d564` (OK)
  - `train_manifest_v9_mevis_lvis_longsav.json`: `63eb2c93385f3b1ee4591579bf3d870d56fbfcc752d4aff7fab8095d2df1a18c` (OK)
  - `train_manifest_v10_t16_longsav.json`: `73a53311add43f1b928267679dd4c39d27ab1f8ec731f7551970e47a233d721f` (OK)
  - Plus all 9 legacy manifests `train_manifest_v0..v7*.json` (OK).
- **Shard Inventory:** Exactly **1,057** memmap shards exist across `/home/catid/second/data/vos_cache/` and `/home/catid/video_data/memmap*`:
  - `35` eval shards (`12.7 GB`: 16 `val_frozen`, 11 `custom_val_frozen`, 8 `test_locked`),
  - `489` active training shards (`794.2 GB`: 298 in `v8_clean` ⊂ 368 in `v9_mevis_lvis_longsav`, plus 121 `T=16` in `v10_t16_longsav`),
  - `533` legacy-only shards (`798.3 GB`),
  - **`0` unreferenced shards** on disk; 1,057/1,057 have `rgb_layout == "THWC"` and exact matching `rgb.bin` byte lengths.
- **`val_blocklist.json` Coverage:** Contains `3,524` canonical `recording_keys`, `3,617` `exact_pairs`, `2,930` `non_numeric_basenames`, and `50` `flight_scene_ids`. **100%** of `val_videos.json` (325/325), `custom_val_videos.json` (1,057/1,057), and `test_videos.json` (150/150) recording keys are present in `val_blocklist.json`.

### 2.2 All Manifests (`train_manifest_v0..v10*`) Metadata & Shard Overlap Table

Checked across exact `shard_dir`, `clip_id`, `recording_key`, `video`, normalized `basename`, `sav_\d{6}` IDs (catching `sav:sav_003/sav_003815` vs `sav:sav_003815`), YouTube 11-char IDs, `recording_key` body, and `BURST` sub-dataset cross-IDs:

| Manifest | Status | Clips | Shards | Unique RKs | `val_blocklist` Overlap | Exact ID Overlap (`val` / `custom_val` / `test`) | Tier-A Pixel Leak RKs / Clips | Extra RKs Not in Active (`v8+v9+v10`) |
|---|---|---:|---:|---:|---:|---|---:|---:|
| `train_manifest_v0.json` | Legacy (superseded) | 21,391 | 64 | 18,124 | **253** | `0` / **`253`** / `0` | 59 / 95 (+253 `custom_val` key leaks) | 591 (253 `custom_val` + `pvsg`) |
| `train_manifest_v1.json` | Legacy | 47,485 | 205 | 19,097 | 0 | `0` / `0` / `0` | 21 / 76 | 9 (`synth_prototype_100`) |
| `train_manifest_v2.json` | Legacy | 47,539 | 207 | 19,133 | 0 | `0` / `0` / `0` | 21 / 76 | 9 (`synth_prototype_100`) |
| `train_manifest_v3.json` | Legacy | 47,539 | 207 | 19,133 | 0 | `0` / `0` / `0` | 21 / 76 | **0** |
| `train_manifest_v4.json` | Legacy | 47,310 | 206 | 19,086 | 0 | `0` / `0` / `0` | 20 / 72 | **0** |
| `train_manifest_v5.json` (`latest` symlink) | Legacy | 47,310 | 206 | 19,086 | 0 | `0` / `0` / `0` | 20 / 72 | **0** |
| `train_manifest_v6_natocc.json` | Legacy | 67,985 | 270 | 31,968 | 0 | `0` / `0` / `0` | 65 / 164 | 249 (`pvsg` only) |
| `train_manifest_v6b_lvos.json` | Legacy | 70,425 | 279 | 32,293 | 0 | `0` / `0` / `0` | 65 / 168 | 249 (`pvsg` only) |
| `train_manifest_v7_t16_real.json` | Legacy | 12,140 | 60 | 7,998 | 0 | `0` / `0` / `0` | 29 / 41 | **0** |
| **`train_manifest_v8_clean.json`** | **ACTIVE (Gen 9B/10B)** | **71,611** | **298** | **32,063** | **0** | **`0` / `0` / `0`** | **67 / 174** | — |
| **`train_manifest_v9_mevis_lvis_longsav.json`** | **ACTIVE (Gen 9B/10A/10B)** | **92,132** | **368** | **39,426** | **0** | **`0` / `0` / `0`** | **71 / 185** | — |
| **`train_manifest_v10_t16_longsav.json`** | **ACTIVE (Gen 10A/10B T=16)** | **21,704** | **121** | **10,746** | **0** | **`0` / `0` / `0`** | **30 / 44** | — |

- **Legacy `v0` note:** `train_manifest_v0.json` was generated on `2026-11-26T14:24Z` *before* `custom_val_videos.json` was frozen at `2026-11-26T15:50Z`, creating 253 `custom_val` key overlaps. Those were scrubbed in `train_v0_clean` / `v0_nopvsg` and `v1..v10`, and **zero** active specs in [results_vos/specs/](file:///home/catid/second/results_vos/specs/) reference `train_manifest_v0.json`.
- **Coverage proof:** Legacy manifests `v3`, `v4`, `v5`, and `v7` contain **0** recording keys outside active (`v8+v9+v10`); `v6`/`v6b` differ only by `249` `pvsg` keys (already stripped in `v8_clean`). Thus our exhaustive pixel audit of active manifests covers `100%` of active training data and `>99.9%` of non-`pvsg` historical training data.

---

## 3. Layer 2: Cross-Dataset Aliasing & Source-Video Prefix Analysis

### 3.1 Root Cause of All 71 Confirmed Tier-A Leaks

Every single one of the **71** confirmed Tier-A leaks bypassed filename/`recording_key`/`val_blocklist.json` checks via one of **three structural upstream aliasing mechanisms**:

1. **Cross-Dataset Re-Packaging with Opaque IDs (34 train keys):**
   - **LVOS v2** assigns random 8-character alphanumeric video IDs (e.g., `xQZlxhxV`, `P7Ql6wAB`, `yWPaUTDz`) to long videos sourced from **Charades** (also inside **BURST**), **LaSOT** (also inside **BURST**), **DanceTrack**, and **MOSEv2**.
   - **MOSEv2** assigns random 8-character alphanumeric IDs (`bc74c8a2`, `x4nyfg56`) to shorter sub-clips cut from the same long videos (and in **5** confirmed cases, **horizontally flipped** relative to LVOS v2!).
   - Because `build_v9_mevis_lvis_longsav.py` ran a classical 4-feature pixel firewall **only** on `mevisv2` (successfully quarantining 97 leaks -> `0` leaks in `mevisv2`), the earlier ingested `burst`, `mosev2`, `dancetrack`, `lvos_v2`, `lvvis`, and `sav` shards never underwent cross-dataset/intra-dataset pixel deduplication.
2. **Intra-Dataset Multi-ID Slicing in `mosev2` and `lvvis` (25 train keys):**
   - `mosev2` contains multiple independently named 8-char video IDs sliced from the **exact same source video** (e.g., **14** distinct `mosev2` training IDs share the exact same street camera recording as `custom_val:mosev2:e65ntk3s`, with `p8120d2b` and `840l0cnz` matching at `cos512 = 1.000, mae = 0.8`; **4** training IDs match `7981f344` at `cos512 = 0.999`).
   - `lvvis:01122` and `custom_val:lvvis:02633` are different slices/IDs of the exact same red Koenigsegg track video.
3. **Intra-Dataset Sibling Recordings in Meta `SA-V` (12 train keys → `custom_val`, plus 1 upstream `val ↔ test` pair):**
   - Meta's SA-V assigns distinct `sav_XXXXXX` IDs to clips recorded moments apart from the same camera/event (e.g., `sav_036546 ↔ sav_012758`, `sav_030552 ↔ sav_009569`, `sav_040814 ↔ sav_003470`, `sav_003414` + `sav_015197 ↔ sav_004268`). Because `custom_val_videos.json` held out 411 clips from `SA-V train`, 12 training `sav_XXXXXX` recordings in `v8`/`v9`/`v10` are sibling clips of 11 `custom_val` SA-V videos.
   - Notably, **0** training clips overlap `val_videos.json` SA-V (`293` clips) or `test_videos.json` SA-V (`278` clips).

### 3.2 Tier-B Same-Rig / Same-Session / Same-Flight-Folder Analysis (`autolabel_video` → `custom_val`)

All Tier-B overlaps occur strictly between `train` and `custom_val_videos.json` (`0` vs `val_videos.json`, `0` vs `test_videos.json`):

| Tier-B Category | Dataset | Shared Groups | Train RKs | Clips (`v8`/`v9`) | Clips (`v10`) | Custom Val RKs | Visual Verification & Recommendation |
|---|---|---:|---:|---:|---:|---:|---|
| **`drone_flight_folder`** | `imageomics_4k_drones` | 2 | **2** | 5 | 4 | 2 | `thewilds_drones/20250703_parrotanafi_2/VID_003.MP4` vs `VID_002_trimmed.mp4` shows the **exact same herd & pasture** (zoomed in vs out); `KABR` session 4 is same flight. **Strongly recommend purging (only 5 clips).** |
| **`droid_lab_rig_day`** | `droid` | 6 | **36** | 84 | 13 | 7 | Same fixed tabletop robot rig recorded **minutes apart on the exact same day** (up to `cos512 = 0.980, sobel = 0.932`, e.g. `CLVR_236539bc_2023-05-09` `01h-55m` vs `02h-06m`). **Recommend purging (`0.09%` of v9).** *(Across all days on same rig: 40 keys / 92 clips.)* |
| **`bdd100k_ride_prefix`** | `bdd100k_mot` | 31 | **78** | 302 | 45 | 36 | Visually verified **same car hood/dashcam trip** driving on different street segments (`002cd38e-*`, `002d290d-*`, etc.). **Recommend purging (`0.33%` of v9).** |
| **`physicalai_task`** | `physicalai_manip` | 3 | **20** | 54 | 6 | 4 | Different episodes of the same task (`kitchen/open_drawer`, `close_fridge`, `open_fridge`) on the same fixed kitchen rig (out of `162` total `physicalai_manip` clips). **Optional purge** (leaves `108` clips). |
| **`physicalai_scene`** *(superset of task)* | `physicalai_manip` | 1 (`kitchen`) | **49** | 136 | 19 | 4 | All 4 `custom_val` clips are in `kitchen/*` (`cos512 = 0.87–0.96` on static kitchen background). Purging full scene would remove `84%` of `physicalai_manip` train data (`136/162`); **keep or purge task-only unless strictly excluding domain**. |

**Verified CLEAN (Zero Same-Video/Session Overlap):** `aot` UUIDs (`0`), `openvid_hd` YouTube IDs (`0`), `trackingnet`/`trackingnet_b2` YouTube IDs (`0`), `smartspaces` scenes (`0`), `xsvid_v2` source video stems (`0`), `objectron` batch prefixes (visually confirmed unrelated objects/locations), `vidor` numeric folders (independent Flickr video IDs), `bop_industrial` subsets (`handal_dyn`/`handal_stat` are distinct objects).

---

## 4. Layer 3: Multi-Stage Pixel, Perceptual Hash & Geometric Deduplication

### 4.1 Four-Stage CPU Deduplication Pipeline

All `1,101,608` frames across `524` eval+active shards (`17,288` eval frames × 2 orientations = `34,576` eval views; `1,084,320` active train frames) were audited via four stacked detectors:

1. **Pass 1 (Exact + Cosine + Pigeonhole Hash, `audit_data_overlap.py`):**
   - Exact `blake2b-64` hash of raw `512×512×3` bytes (`11` exact frame hits → all `3` Charades `mae = 0.0` leaks),
   - Vectorized `16×16` normalized RGB Pearson cosine `>= 0.92` (+ horizontal flip),
   - Vectorized `16×16` normalized Grayscale Pearson cosine `>= 0.94` (+ horizontal flip),
   - Exact 4-band 16-bit pigeonhole `dHash` (`H <= 3`, orig & hflip) and `aHash` (`H <= 2`, orig & hflip),
   - Full-resolution `512×512` verification on all `5,104` unique `(train_rk, eval_rk)` candidates using **interior-cropped (`[102:410, 102:410]`) `64×64` Sobel edge correlation + `512×512` cosine/MAE** and **active-box letterbox stripping** (which cleanly rejected all `368` black-pillarbox SA-V false positives with `0` genuine letterbox leaks!).
2. **Pass 2 (Deep Lower-Threshold + DCT pHash + Color Histogram Sweep):**
   - Lowered spatial cutoff to `cos16 >= 0.85` paired with `63-bit DCT pHash <= 10` or `dHash <= 10`, plus `64-bin RGB color histogram >= 0.990` with `cos16 >= 0.78` (`620` new candidates → caught **4** additional visually verified leaks: `mosev2:c4f4b2e2`, `sav_009696`, `sav_008029`, `lvvis:01122`).
3. **Pass 3 & Pass 4 (Wide Top-K `HSV-128D` + `cos16` + Geometric `ORB+RANSAC` Homography Sweep):**
   - Evaluated `22,712` additional `(train_rk, eval_rk)` candidates across all `1,532` eval recordings (`val`, `custom_val`, `test`) with both normal and horizontally-flipped `500`-feature ORB + Lowe ratio `< 0.72` + RANSAC homography (`inl >= 18`), catching **9** additional panned/zoomed/temporally-shifted `SA-V` sibling recordings (`inl = 20–128`) plus the **1** upstream `val ↔ test` SA-V wrestling sibling (`sav_005961 ↔ sav_020515`, `inl = 30`).
4. **Pass 5 (Exact Rare-Resolution Cross-Check):**
   - Tested all `1,390` non-standard exact `(orig_h, orig_w)` pairs with multi-frame HSV-128D + ORB+RANSAC (`0` additional leaks found; visual check confirmed `inl = 0` hits are unrelated).

### 4.2 Complete Table of Confirmed Tier-A Leaks — Primary Val (`val_videos.json`)

**33** training `recording_key`s → **19** `lvos_v2` Primary Val videos (**49 / 239** LVOS val clips = **20.5%**; **8.2%** of 598 Primary Val clips):

| # | Train Dataset | Train `recording_key` | Matched `val_videos.json` Key (Clips) | Severity / Flip | Verification Evidence | Active Train Clips (`v8` / `v9` / `v10`) |
|---:|---|---|---|---|---|---:|
| 1 | `burst` | `burst:Charades/9M48H` | `lvos_v2:xQZlxhxV` (2) | **Exact bit-identical** | `ex=1, cos512=1.0000, sob=1.000, mae=0.0` | 5 / 5 / 2 |
| 2 | `burst` | `burst:Charades/7P0JX` | `lvos_v2:fPXVkKyC` (1) | **Exact bit-identical** | `ex=1, cos512=1.0000, sob=1.000, mae=0.0` | 7 / 7 / 2 |
| 3 | `burst` | `burst:Charades/U08M9` | `lvos_v2:cdzAjcuN` (2) | **Exact bit-identical** | `ex=1, cos512=1.0000, sob=1.000, mae=0.0` | 3 / 3 / 2 |
| 4 | `burst` | `burst:Charades/WJ1GN` | `lvos_v2:M1m4Da5P` (1) | Exact same video | `cos512=0.9779, sob=0.954, mae=7.2, dh=2` | 7 / 7 / 2 |
| 5 | `burst` | `burst:Charades/YXQWH` | `lvos_v2:oumJeR9i` (1) | Exact same video | `cos512=0.9388, sob=0.900, mae=9.1, dh=2` | 7 / 7 / 0 |
| 6 | `burst` | `lasot:cup-20` | `lvos_v2:aFytsETk` (1) | Exact same video | `cos512=1.0000, sob=1.000, mae=0.1, dh=0` | 3 / 3 / 2 |
| 7 | `burst` | `lasot:boat-9` | `lvos_v2:rUaDdVmD` (1) | Exact same video | `cos512=1.0000, sob=1.000, mae=0.1, dh=0` | 9 / 9 / 2 |
| 8 | `burst` | `lasot:pool-17` | `lvos_v2:Q3kk9fuH` (1) | Exact same video | `cos512=1.0000, sob=1.000, mae=0.1, dh=0` | 3 / 3 / 2 |
| 9 | `burst` | `lasot:basketball-11` | `lvos_v2:Gy1gwYZD` (1) | Exact same video | `cos512=0.9999, sob=1.000, mae=0.4, dh=0` | 3 / 3 / 2 |
| 10 | `burst` | `lasot:zebra-14` | `lvos_v2:8lxxCA5h` (1) | Exact same video | `cos512=0.9950, sob=0.991, mae=4.2, dh=1` | 3 / 3 / 2 |
| 11 | `burst` | `lasot:bird-11` | `lvos_v2:Erx5Q6Vf` (2) | Exact same video | `cos512=0.8865, sob=0.758`, visually verified | 7 / 7 / 2 |
| 12 | `dancetrack` | `dancetrack:dancetrack0039` | `lvos_v2:nfQY35A1` (1) | Exact same video | `cos512=0.9995, sob=1.000, mae=0.8`, visually verified | 12 / 12 / 1 |
| 13 | `dancetrack` | `dancetrack:dancetrack0072` | `lvos_v2:Q7jVRHO5` (1) | Exact same video | `cos512=0.9227, sob=0.797`, visually verified | 12 / 12 / 0 |
| 14 | `mosev2` | `mosev2:526195de` | `lvos_v2:P7Ql6wAB` (10) | Exact same video | `994×1920, cos512=0.9998, sob=1.000, mae=0.9` | 3 / 3 / 1 |
| 15 | `mosev2` | `mosev2:6d094cd5` | `lvos_v2:P7Ql6wAB` (10) | Exact same video | `994×1920, cos512=0.9998, sob=1.000, mae=0.9` | 1 / 1 / 1 |
| 16 | `mosev2` | `mosev2:bc74c8a2` | `lvos_v2:P7Ql6wAB` (10) | Exact same video | `994×1920, cos512=0.9998, sob=1.000, mae=0.9` | 1 / 1 / 0 |
| 17 | `mosev2` | `mosev2:37af9ac1` | `lvos_v2:P7Ql6wAB` (10) | Exact same video | `994×1920, cos512=0.9982, sob=1.000, mae=2.6` | 4 / 4 / 0 |
| 18 | `mosev2` | `mosev2:e6348d2c` | `lvos_v2:P7Ql6wAB` (10) | Exact same video | `994×1920, cos512=0.9977, sob=1.000, mae=2.8` | 4 / 4 / 0 |
| 19 | `mosev2` | `mosev2:79af6097` | `lvos_v2:P7Ql6wAB` (10) | Same source video | `994×1920, sob=0.837, cos512=0.819` | 1 / 1 / 0 |
| 20 | `mosev2` | `mosev2:99350a74` | `lvos_v2:P7Ql6wAB` (10) | Same source video | `994×1920, sob=0.791`, visually verified | 1 / 1 / 1 |
| 21 | `mosev2` | `mosev2:c4f4b2e2` | `lvos_v2:P7Ql6wAB` (10) | Same source video | `994×1920, ch=0.997, sob=0.704`, visually verified | 1 / 1 / 0 |
| 22 | `mosev2` | `mosev2:6d533759` | `lvos_v2:bxjTooAn` (5) | Exact same video | `1080×1652, cos512=0.9998, sob=1.000, mae=0.3` | 1 / 1 / 0 |
| 23 | `mosev2` | `mosev2:75c34dc5` | `lvos_v2:bxjTooAn` (5) | Exact same video | `1080×1652, cos512=0.9998, sob=1.000, mae=0.4` | 3 / 3 / 1 |
| 24 | `mosev2` | `mosev2:fac3378e` | `lvos_v2:bxjTooAn` (5) | Exact same video | `1080×1652, cos512=0.9992, sob=1.000, mae=1.1` | 3 / 3 / 0 |
| 25 | `mosev2` | `mosev2:16130bd3` | `lvos_v2:9HEh93ef` (5) | Exact same video | `1080×1920, cos512=0.9996, sob=0.999, mae=0.4` | 1 / 1 / 0 |
| 26 | `mosev2` | `mosev2:46d140ea` | `lvos_v2:9HEh93ef` (5) | Exact same video | `1080×1920, cos512=0.9998, sob=1.000, mae=0.4` | 3 / 3 / 1 |
| 27 | `mosev2` | `mosev2:6728528d` | `lvos_v2:9HEh93ef` (5) | Same source video | `1080×1920, cos512=0.9416, sob=0.905, mae=8.6` | 1 / 1 / 0 |
| 28 | `mosev2` | `mosev2:359003f8` | `lvos_v2:UZzAPST3` (4) | Exact same video | `1080×2336, c64in=0.9951, sob=0.990, dh=0` | 3 / 3 / 0 |
| 29 | `mosev2` | `mosev2:x4nyfg56` | `lvos_v2:iq1d8sVh` (6) | **Exact HFLIP** | `1080×1680, fl=1, cos512=0.9744, sob=0.978, dh=0` | 1 / 1 / 0 |
| 30 | `mosev2` | `mosev2:vgasx27o` | `lvos_v2:iq1d8sVh` (6) | **Exact HFLIP** | `1080×1680, fl=1, cos512=0.9464, sob=0.919, dh=2` | 4 / 4 / 0 |
| 31 | `mosev2` | `mosev2:o2p3gnhh` | `lvos_v2:iq1d8sVh` (6) | **Exact HFLIP** | `1080×1680, fl=1, cos512=0.9464, sob=0.919, dh=2` | 2 / 2 / 0 |
| 32 | `mosev2` | `mosev2:oo44ebei` | `lvos_v2:iq1d8sVh` (6) | **Exact HFLIP** | `1080×1680, fl=1, cos512=0.9118, sob=0.909`, visually verified | 1 / 1 / 1 |
| 33 | `mosev2` | `mosev2:08m3jj30` | `lvos_v2:KUiPgpxl` (3) | **Exact HFLIP** | `945×1920, fl=1, c512in=0.9588, sob=0.813`, visually verified | 1 / 1 / 0 |

### 4.3 Complete Table of Confirmed Tier-A Leaks — Custom Val (`custom_val_videos.json`)

**38** training `recording_key`s → **20** `custom_val_videos.json` videos (**21 / 1,285** clips = **1.6%**):

| # | Train Dataset | Train `recording_key` | Matched `custom_val` Key (Clips) | Severity | Verification Evidence | Active Train Clips (`v8` / `v9` / `v10`) |
|---:|---|---|---|---|---|---:|
| 1 | `mosev2` | `mosev2:6a428397` | `mosev2:e89b1501` (1) | Exact re-ID duplicate | `cos512=0.9998, sob=1.000, mae=0.9` | 1 / 1 / 1 |
| 2 | `mosev2` | `mosev2:0d4feda2` | `mosev2:0e7001dd` (1) | Exact re-ID duplicate | `cos512=0.9991, sob=1.000, mae=1.6` | 2 / 2 / 0 |
| 3 | `mosev2` | `mosev2:ldkjqdxo` | `mosev2:8p4phgwd` (1) | Exact re-ID duplicate | `cos512=0.9947, sob=1.000, mae=4.2` | 2 / 2 / 0 |
| 4 | `mosev2` | `mosev2:08ff419c` | `mosev2:db6533a5` (1) | Exact re-ID duplicate | `544×960, c64in=0.9703, sob=0.958, dh=1` | 2 / 2 / 0 |
| 5–6 | `mosev2` | `mosev2:{6042d64a, 2bdb692f}` (2) | `mosev2:a95f0aea` (1) | Exact re-ID duplicates | `cos512=0.9997–0.9998, sob=1.000, mae=0.9` | 2 / 2 / 1 |
| 7–10 | `mosev2` | `mosev2:{2697f864, ca619b7f, ddbdfa32, 780e7a99}` (4) | `mosev2:7981f344` (1) | Exact re-ID duplicates | `cos512=0.9991–0.9992, sob=1.000, mae=1.1–1.2` | 5 / 5 / 2 |
| 11–24 | `mosev2` | `mosev2:{p8120d2b, 840l0cnz}` (exact `cos512=1.000`) + 12 slices `{oua9yz53, 84j2j8fl, evecyhjz, fcilvpft, 5r6uxga7, sidx2gn3, j6haxwft, js2v1tla, 25gehhdf, rur6zq0f, i6lof9ef, dkcfmv1a}` (14 total) | `mosev2:e65ntk3s` (1) | Exact + same fixed camera slices | `p8120d2b/840l0cnz`: `cos512=0.9995, mae=0.8`; 12 slices `sob=0.666–0.915`, visually verified | 19 / 19 / 6 |
| 25 | `lvos_v2` | `lvos_v2:yWPaUTDz` | `lasot:skateboard-1` (1) | Cross-dataset exact | `576×1024, cos512=0.9804, sob=0.782`, visually verified | 6 / 6 / 2 |
| 26 | `lvvis` | `lvvis:01122` | `lvvis:02633` (1) | Intra-LVVIS duplicate | `ch=0.989, sob=0.584`, visually verified red Koenigsegg | 1 / 1 / 0 |
| 27 | `sav` | `sav:sav_036/sav_036546` | `sav:sav_012/sav_012758` (1) | Intra-SA-V duplicate | `c64in=0.9953, sob=0.990, mae=4.0`, visually verified night boat | 1 / 1 / 2 |
| 28 | `sav` | `sav:sav_009/sav_009696` | `sav:sav_003/sav_003653` (1) | Intra-SA-V sibling | `sobin=0.845`, visually verified mall orange motorcycle | 1 / 1 / 0 |
| 29 | `sav` | `sav:sav_008/sav_008029` | `sav:sav_004/sav_004010` (1) | Intra-SA-V sibling | `ch=0.993, sobin=0.536`, visually verified dance class | 2 / 2 / 0 |
| 30 | `sav` | `sav:sav_030/sav_030552` | `sav:sav_009/sav_009569` (1) | Intra-SA-V sibling | `ORB inl=128/128`, visually verified food court pink balloon | 2 / 2 / 0 |
| 31 | `sav_long` | `sav:sav_040/sav_040814` | `sav:sav_003/sav_003470` (1) | Intra-SA-V sibling | `ORB inl=125/132`, visually verified APPEL FLASH sign | 0 / 3 / 2 |
| 32 | `sav_long` | `sav:sav_046/sav_046447` | `sav:sav_012/sav_012452` (1) | Intra-SA-V sibling | `ORB inl=113/121`, visually verified cafe booth/red jacket | 0 / 2 / 1 |
| 33 | `sav` | `sav:sav_003/sav_003414` | `sav:sav_004/sav_004268` (1) | Intra-SA-V sibling | `ORB inl=82/83`, visually verified youth soccer match | 1 / 1 / 0 |
| 34 | `sav_long` | `sav:sav_015/sav_015197` | `sav:sav_004/sav_004268` (1) | Intra-SA-V sibling | `ORB inl=56/57`, visually verified youth soccer match | 0 / 3 / 0 |
| 35 | `sav` | `sav:sav_045/sav_045407` | `sav:sav_011/sav_011916` (1) | Intra-SA-V sibling | `ORB inl=51/52`, visually verified night Tesla crosswalk | 1 / 1 / 0 |
| 36 | `sav` | `sav:sav_001/sav_001941` | `sav:sav_010/sav_010604` (1) | Intra-SA-V sibling | `ORB inl=24/32`, visually verified same car A-pillar/vent | 1 / 1 / 0 |
| 37 | `sav_long` | `sav:sav_010/sav_010256` | `sav:sav_005/sav_005649` (2) | Intra-SA-V sibling | `ORB inl=23/25`, visually verified border parade stands | 0 / 3 / 0 |
| 38 | `sav` | `sav:sav_010/sav_010872` | `sav:sav_001/sav_001452` (1) | Intra-SA-V sibling | `ORB inl=20/22`, visually verified gym red-fan dance | 1 / 1 / 0 |

*(Full per-key JSON with exact clip counts per manifest is in [leak_quarantine_keys.json](file:///home/catid/second/results_vos/leak_quarantine_keys.json).)*

### 4.4 Upstream `eval ↔ eval` Advisory (`val_videos.json` vs `test_videos.json`)

- `val:sav:sav_005961` and `test:sav:sav_020515` (`1080×1920`) are two sibling clips from the same youth wrestling match inside Meta's official upstream `SA-V val` and `SA-V test` splits (`ORB inl = 30/33`, `hsv = 0.961`, visually verified).
- **Zero (`0`) training clips** match either video. Both `val_videos.json` and `test_videos.json` remain strictly frozen and untouched; documented here for scientific transparency.

---

## 5. Layer 4: Dataloader, Cache & B1 Paste Code Audit

Audited line-by-line across [data.py](file:///home/catid/second/src/second_opt/vos/data.py), [vos_aug_triton.py](file:///home/catid/second/src/second_opt/vos/vos_aug_triton.py), [train_vos.py](file:///home/catid/second/src/second_opt/vos/train_vos.py), [synthetic_t16.py](file:///home/catid/second/src/second_opt/vos/synthetic_t16.py), [run_vos_study.py](file:///home/catid/second/scripts/run_vos_study.py), [eval_gen9b_soup_and_ensemble.py](file:///home/catid/second/scripts/eval_gen9b_soup_and_ensemble.py), [eval_v4_ablation.py](file:///home/catid/second/scripts/eval_v4_ablation.py), and all `scripts/build_*.py` / `scripts/sync_vos_dataset.py` builders:

1. **Zero Eval/Test Cache Cross-Reads (`VOSMemmapDataset`, [data.py:507-640](file:///home/catid/second/src/second_opt/vos/data.py#L507-L640)):**
   - Every `VOSMemmapDataset` instance reads strictly the shards listed in its explicit `manifest_path` JSON.
   - Zero-rebuild sibling CSR lookup (`load_siblings=True`, `data.py:582-630`) groups tracks **strictly within the same `VOSMemmapDataset` instance** keyed by `(shard_bucket, ds_name, vid_s, clip_base, fidx_t)`. It can never read from any external shard directory.
   - `compute_v8_clean_balanced_weights` and `compute_v9_sav_long_balanced_v2_weights` ([data.py:2664-2863](file:///home/catid/second/src/second_opt/vos/data.py#L2664-L2863)) are pure arithmetic reweighters over `dataset.dataset_counts()` with zero hardcoded paths.
2. **B1 Distractor Paste, Copy-Paste, Evil-Twin & Multi-Object Paste Pools Are 100% Intra-Batch:**
   - `copy_paste_prob` ([data.py:1883-1942](file:///home/catid/second/src/second_opt/vos/data.py#L1883-L1942)): draws donor strictly from `torch.roll(frames, shifts=-1, dims=0)` (clip `(b + 1) % B` of the same training mini-batch).
   - `hard_distractor_prob` ([data.py:1944-2019](file:///home/catid/second/src/second_opt/vos/data.py#L1944-L2019)): self-clones clip `b` inside the same training mini-batch.
   - `b1_dist_paste_prob` ([data.py:2022-2073](file:///home/catid/second/src/second_opt/vos/data.py#L2022-L2073)): draws donor strictly from `torch.roll(frames, shifts=-1, dims=0)`.
   - `vos_aug_triton.py` (`b1_mo_paste_prob`, `b1_dist_paste_prob`, `copy_paste_prob`, `occ_aug_v2`, [vos_aug_triton.py:1138-1384](file:///home/catid/second/src/second_opt/vos/vos_aug_triton.py#L1138-L1384)): sets `donor_b = tl.where(B > 1, (b + 1) % B, b)`.
   - `SyntheticT16BatchAdapter` ([synthetic_t16.py:1977-2076](file:///home/catid/second/src/second_opt/vos/synthetic_t16.py#L1977-L2076)): draws exclusively from `t8_prefetcher` (bound to `train_ds`) and optional `real_t16_prefetcher` (bound to `--t16-manifest`).
   - **Verdict:** There is **no** external paste pool, negative-clip pool, or shared cache that could ever touch `val_frozen`, `custom_val_frozen`, or `test_locked`.
3. **Strict Split Isolation & SHA-256 Enforcement in Training & Study Runners:**
   - `train_vos.py` defaults `--verify-val-sha256` to `True` ([train_vos.py:5688](file:///home/catid/second/src/second_opt/vos/train_vos.py#L5688)) and verifies both `val_ds` ([train_vos.py:7017](file:///home/catid/second/src/second_opt/vos/train_vos.py#L7017)) and `extra_val_ds` ([train_vos.py:7185](file:///home/catid/second/src/second_opt/vos/train_vos.py#L7185)); `run_vos_study.py` explicitly passes `--verify-val-sha256` ([run_vos_study.py:1179](file:///home/catid/second/scripts/run_vos_study.py#L1179)); `eval_gen9b_soup_and_ensemble.py` and `eval_v4_ablation.py` hardcode `verify_sha256=True`.
   - **Zero** references to `test_locked` or `test_videos.json` exist anywhere in `src/second_opt/`, `scripts/run_vos_study.py`, or `scripts/eval_*.py` (they appear exclusively as read-only blocklist inputs in offline `scripts/build_*.py` manifest builders).
   - **Minor Hardening Gaps Noted (Non-Leaking):**
     1. `train_vos.py` passes `verify_sha256=False` for `train_ds`, `m_t16_ds`, and `t16_ds` ([train_vos.py:6996, 7972, 8057](file:///home/catid/second/src/second_opt/vos/train_vos.py#L6996)); recommend enabling `verify_sha256=True` whenever a `.sha256` lockfile exists alongside the training manifest.
     2. `verify_zero_eval_leakage()` ([synthetic_t16.py:1915-1951](file:///home/catid/second/src/second_opt/vos/synthetic_t16.py#L1915-L1951)) is not invoked at training startup and only checks metadata keys (not `leak_quarantine_keys.json`).
     3. `latest_train_manifest.json` symlink still points to legacy `train_manifest_v5.json` (which contains 20 Tier-A leaks).

---

## 6. Actionable Remediation & Automated Pre-Training CI Gate

### 6.1 Recommended Clean Manifest Rebuild Before Gen 10B Gate

1. **Mandatory Purge (Tier A — 71 keys):** Filter out all `71` recording keys in `tier_a_recording_keys` from [leak_quarantine_keys.json](file:///home/catid/second/results_vos/leak_quarantine_keys.json) when building clean versioned Gen 10B training manifests (e.g., `train_manifest_v8_clean_v2.json`, `train_manifest_v9_mevis_lvis_longsav_v2.json`, `train_manifest_v10_t16_longsav_v2.json` + `.sha256`), removing `174` / `185` / `44` clips (`0.20%–0.24%`).
2. **Recommended Optional Purge (Tier B Recommended — 116 keys):** Also filter `tier_b_recommended_recording_keys` (`2` `imageomics_4k_drones` flight-folder keys + `36` `droid` same-day rig keys + `78` `bdd100k_mot` same-ride prefix keys = `391` clips in `v8`/`v9`, `62` in `v10`, `0.29%–0.55%`). Keep `physicalai_manip` `kitchen/*` or optionally purge only `physicalai_task` (`20` keys / `54` clips) to avoid depleting the `physicalai_manip` domain.
3. **Append to `val_blocklist.json`:** Add all `71` Tier-A `recording_key`s (and chosen Tier-B keys) to a dedicated `pixel_quarantine_keys` field (or future manifest-builder quarantine input) so no future dataset sync or manifest build can re-introduce them. Leave `val_videos.json`, `custom_val_videos.json`, and `test_videos.json` **100% untouched**.
4. **Update [gen10b_full.json](file:///home/catid/second/results_vos/specs/gen10b_full.json):** Point `train_manifest` and `t16_manifest` to the rebuilt clean manifests.

### 6.2 Automated `<3s` Pre-Training CI Gate

Run this zero-GPU, zero-pickle gate before every study launch (exits `0` only if all frozen eval SHA-256 locks match and all training manifests have `0` eval/blocklist/Tier-A leaks):

```bash
CUDA_VISIBLE_DEVICES="" /home/catid/second/.venv/bin/python \
  /home/catid/second/results_vos/audit_data_overlap.py check \
  --manifests \
    /home/catid/second/data/manifests/train_manifest_v8_clean_v2.json \
    /home/catid/second/data/manifests/train_manifest_v9_mevis_lvis_longsav_v2.json \
    /home/catid/second/data/manifests/train_manifest_v10_t16_longsav_v2.json
```

*(Add `--enforce-tier-b` to also fail on any Tier-B key; run `audit_data_overlap.py all --scope active` whenever any brand-new upstream dataset or memmap shard is added.)*


---

## 7. Round-2 Cross-Swarm Addendum (SigLIP 2-Giant + MOSE Transitive Closure + VidOR Flickr Sweep)

Following cross-diff against upstream `video_model` commits `ffb06e3` (`gb300_frontier_archs/data_hygiene/cross_dataset_leak_blocklist.json`, full SigLIP 2-giant + full-window tar scan) and `0d45cfb` (`hyena_attn_128m/reports/mose_duplicate_clusters.json`), plus a local VidOR near-consecutive Flickr-ID sweep (`delta <= 100,000`), every candidate still active in `train_manifest_v{8,9,10_t16}_noleak.json` was **100% independently visually verified on our local `512×512` memmap frames** (strictly CPU-only, read-only):

### 7.1 `+40` Newly Verified Tier-A Leaks (`71 → 111` Total Tier-A Keys)

1. **`+31` from `gb300_frontier_archs` (`ffb06e3`, 31/31 locally visually verified on memmaps):**
   - **9 Primary Val (`val_videos.json`) keys:** `lasot:microphone-13` (`lvos_v2:K3OUeINk`), `dancetrack:dancetrack0016` (`lvos_v2:yIss9B20`), `lvos_v2:26Q5crVV` (`lvos_v2:raql9H7f`), `mosev2:{2f477d05, 8d0d641a, e7b34ab6}` (`lvos_v2:P7Ql6wAB`), `mosev2:494dd91d` (`lvos_v2:9HEh93ef`), `mosev2:85aa3b0e` (`lvos_v2:HYSm91eM`), and **`sav:sav_004/sav_004050` (`sav:sav_018487` — FIRST confirmed SA-V Primary Val leak, exact same orange-white + black-white cats in same weed patch)**.
   - **22 Custom Val (`custom_val_videos.json`) keys:** `lvos_v2:AZCzuD65` (`9fAADSRD`), `lvvis:{00021 → 02340, 01205 → 00692, 00456 & 01175 → 02248}`, `mosev2:{03692b14 & b826d642 → e53611da, c0k0eajg → 7ogb2ntv, leu252hn & ocw3fc39 → enlil56y, cdhyb1sm → ubklxxh0}`, `sav:{sav_004/sav_004307 → sav_004268, sav_008/sav_008680 → sav_001452, sav_009/sav_009551 → sav_006397, sav_005/sav_005208 → sav_000742, sav_007/sav_007554 → sav_005056, sav_003/sav_003946 & sav_001/sav_001453 → sav_008993}`, `ua_detrac:{MVI_40171, MVI_40172 → MVI_40161}` (verified other `MVI_40*` sequences are distinct intersections), `vidor:{0029/5839594215 → 0009/5839525425, 1105/8552604535 → 1015/8552588607}`.
2. **`+7` from `hyena_attn_128m` MOSEv2 Transitive Cluster Closure (`0d45cfb`, 7/7 locally visually verified on memmaps):**
   - **6 Primary Val (`lvos_v2:P7Ql6wAB`) keys:** `mosev2:{22b64500, 6aa0b6f2, 730bc486, 87fc565c}` (cluster `mose_c0046`), `mosev2:{bb7ee856, ee059f99}` (cluster `mose_c0003`).
   - **1 Custom Val (`mosev2:a95f0aea`) key:** `mosev2:68d2b259` (cluster `mose_c0110`).
3. **`+2` from Local VidOR Near-Consecutive Flickr-ID Sweep (`2/2` locally visually verified on memmaps, missed by SigLIP 2-giant):**
   - `vidor:0048/5839619073` (`custom_val` `vidor:0009/5839525425`, `delta=93,648`, 3rd sibling of same mountain-bike trail group alongside `0029/5839594215`).
   - `vidor:0032/11841873773` (`custom_val` `vidor:0020/11841865713`, `delta=8,060`, same newborn baby in identical striped hospital receiving blanket).

### 7.2 `+14` Primary-Val Same-Actor / Same-Venue Tier-B Recommended Keys (`116 → 130` Rec Tier-B)

All `14` keys from `gb300_frontier_archs` `tier_b_same_actor_venue_advisory` were visually confirmed on our local memmaps against **Primary Val (`val_videos.json`)** and promoted into `tier_b_recommended_recording_keys`:
- `burst:Charades/{HSKVH, JMPKP, LHTSI}` → `lvos_v2:cdzAjcuN` (same woman in same green hoodie & stairway/house).
- `burst:Charades/{GL2JW, BI6Y4, PJUM0, 3N1I2}` → `lvos_v2:xQZlxhxV` (same Charades kitchen & actor).
- `burst:Charades/{E8468, O8DER, KPHP5, CYLQ0, Z6HEA, MZ9X7}` → `lvos_v2:fPXVkKyC` (same woman in brown vest & pink room).
- `lasot:microphone-12` → `lvos_v2:K3OUeINk` (same Tony Bennett & Lady Gaga concert & yellow-ray stage).

### 7.3 Updated Schema v2 Totals ([leak_quarantine_keys.json](file:///home/catid/second/results_vos/leak_quarantine_keys.json))

| Metric | Round 1 | Round 2 (`schema_version=2`) | Delta |
|---|---:|---:|---:|
| **Tier-A keys (`val` / `custom_val` / `test`)** | `71` (`33` / `38` / `0`) | **`111`** (`48` / `63` / `0`) | **`+40`** (`+15` / `+25` / `0`) |
| **Primary Val videos / clips affected (Tier A)** | `19` (`49/598 = 8.2%`) | **`24`** (`23` LVOS + `1` SA-V; **`66/598 = 11.0%`**) | **`+5` videos (`+17` clips)** |
| **Custom Val videos / clips affected (Tier A)** | `20` (`21/1,285 = 1.6%`) | **`36`** (**`42/1,285 = 3.3%`**) | **`+16` videos (`+21` clips)** |
| **Recommended Tier-B keys** | `116` | **`130`** (`+14` Primary-Val Charades/LaSOT) | **`+14`** |
| **Combined `exclude_recording_keys` (`tier_a_plus_rec_tier_b`)** | `187` | **`241`** | **`+54`** |
| **`v8_noleak` active clips (`raw=71,611`)** | `71,046` (`-565`) | **`70,804`** (`-807` = `-1.13%`: `318` A + `489` rec B) | `-242` clips |
| **`v9_noleak` active clips (`raw=92,132`)** | `91,556` (`-576`) | **`91,314`** (`-818` = `-0.89%`: `329` A + `489` rec B) | `-242` clips |
| **`v10_t16_noleak` active clips (`raw=21,704`)** | `21,598` (`-106`) | **`21,564`** (`-140` = `-0.65%`: `56` A + `84` rec B) | `-34` clips |
| **`test_locked` / `davis2017` / `mevisv2` leaks** | **`0` / `0` / `0`** | **`0` / `0` / `0`** | `0` |

Option-A `exclude_recording_keys` filtering and `--enforce-rec-tier-b` (auto-enabled on `tier_a_plus_rec_tier_b` / `*noleak*`) are live in [audit_data_overlap.py](file:///home/catid/second/results_vos/audit_data_overlap.py).
