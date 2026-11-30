# Train / Val / Test Zero-Data-Leakage Forensic Audit Report

- **Date (UTC)**: `2026-11-30T14:07:28Z`
- **Execution Mode**: Strictly CPU-only, read-only against all live code, manifests, TARs, and datasets.
- **Coverage**: **100% of all frames** across **`29,460`** unique training clips (`763,764` frames across `train_distill_v2_clips.json`, `train_distill_clips.json`, `train_autolabel.json`, `train_autolabel_v2.json`, `edge train_clips.json`) vs **`1,747`** unique eval/val/proxy clips (`49,719` frames across `val_davis17.json`, `val_mose_dev.json`, `val_ytvos19_dev.json`, `edge val_clips.json`, `val_autolabel.json`, `val_autolabel_v2.json`, `val_autolabel_v2_full.json`, `val_select_proxy.json`). **`0` read errors.**
- **Detection Pipeline (4 Layers)**:
  1. **Metadata / Canonical-ID / Normalized Source-Video / Physical Frame Reference Audit** (`phase1_manifest_audit.py`).
  2. **100% All-Frame Byte SHA-256 Matching** across `763,764 × 49,719` frames (`phase2_extract.py`, `phase2_match.py`).
  3. **Uncapped Perceptual Signature Search** (NO `top-k` cap — 16×16 normalized thumbnail cosine + 240-bit dHash + 63-bit pHash × 4 geometric variants: `full`, `full_hflip`, `center_crop`, `center_crop_hflip`) + **Full-Resolution Pillarbox-Aware SSIM / RGB-L1 / p95-Block-L1 / Gradient-NCC Verification** (`phase2_uncapped.py`, `phase2_verify.py`).
  4. **Pan/Zoom/Time-Shift-Invariant 3D RGB + 2×2 Spatial Hellinger Color-Histogram Deep Audit** + **Eyes-On Visual Verification** via side-by-side RGB contact sheets (`phase2_deep_samevideo.py`, `phase2/contact_sheets/`).

---

## Executive Summary

| Eval Set | Videos | Metadata / ID Leaks | Exact Frame SHA-256 Leaks | Perceptual Overlap Leaks | Same-Source-Video (Non-Overlapping) | **Strictly Clean Unseen** | Severity / Verdict |
|---|---:|---:|---:|---:|---:|---:|---|
| **`val_davis17`** | `30` | `0` | `0` | `0` | `0` | **`30 / 30` (`100.0%`)** | **CLEAN (ZERO LEAK)** |
| **`val_select_proxy`** | `64` | `0` | `0` | `0` | `0` | **`64 / 64` (`100.0%`)** | **CLEAN (ZERO LEAK)** |
| **`val_mose_dev`** | `150` | `0` | **`104`** (`69.3%`) | **`+2`** (`e7ad4717`, `80fb79c6`) | **`+5`** (`08a5c662`, `03c21af7`, `23e046fb`, `2d403c59`, `b20e6781`) | **`39 / 150` (`26.0%`)** *(37 unique sources)* | **P0 CRITICAL LEAK (`111/150` = `74.0%`)** |
| **`val_ytvos19_dev`** | `200` | `0` | `0` | `0` | **`37`** (`18.5%`, eyes-on verified) | **`163 / 200` (`81.5%`)** | **P1 HIGH (Same-YouTube-Video Split Leak)** |
| **`val_autolabel`** | `100` | `0` | `0` | **`1`** (PVSG↔VidOR) | **`2`** (SA-V same contributor session) | **`97 / 100` (`97.0%`)** | **P2 MINOR (Isolated)** |
| **`val_autolabel_v2`** | `150` | `0` | `0` | `0` | **`2`** (SA-V same performance/gate) *(+2 static robot rooms)* | **`148 / 150` (`98.7%`)** | **P2 MINOR (Same-Session / Static-Room)** |
| **`val_autolabel_v2_full`** | `1,267` | `0` | `0` | **`1`** (`exp4k__mosev2__e65ntk3s` ↔ `mosev2__evecyhjz`) | *(same static robot rooms in `droid`/`physicalai`/`bop`)* | — | **P2 MINOR (Superset)** |

> [!CAUTION]
> **Actionable Impact on Round ≤ 21 Benchmarks & Round 22 Launch**:
> 1. **ALL `MOSE-dev` scores through Round 21 are severely inflated** (`111/150 = 74.0%` of `val_mose_dev` videos share exact or same-video footage with `train_distill_v2_clips.json`, including `332` `mose` train videos + `20` `autolabel_v2/mosev2` + `3` `autolabel_4k/mosev2` + `10` same-source-video train clips = **`365`** MOSE/MOSEv2 train clips!). Re-score R17–R21 checkpoints on **`mose_dev_unseen_clean_ids.json`** (`39` strictly unseen videos / `37` deduplicated unique sources).
> 2. **`val_ytvos19_dev` has ZERO byte-identical frame overlap**, so memorization is much weaker than MOSE, **but `37 / 200` (`18.5%`) val videos are non-overlapping temporal segments cut from the exact same YouTube source video as `53` `ytvos19` train videos** (same animals, cameras, backgrounds, and watermarks). We provide **`ytvos19_dev_unseen_clean_ids.json`** (`163/200` strictly unseen videos) for honest re-scoring AND include all `53` train siblings in Tier 2 of **`train_quarantine_ids.json`**.
> 3. **Quarantining ALL confirmed Tier 1 + Tier 2 train clips (`425` clips = `1.44%` of `29,460`)** yields a strictly **0-leak `train_distill_v3_clean_clips.json` (`29,035` clips)** BEFORE Round 22 launches!
> 4. **`val_davis17` (`30/30`) and `val_select_proxy` (`64/64`) are 100.0% ZERO-LEAK.**

---

## Detailed Forensic Findings

### 1. [P0 CRITICAL] `val_mose_dev` — `111 / 150` (`74.0%`) Tainted Across `mose`, `autolabel_v2`, and `autolabel_4k`

- **Root Cause**: The official MOSE dataset distributes overlapping, nested, and multi-cut segments of the same underlying raw footage under **completely different random 8-hex video IDs** (e.g., `4344808d`, `571fb490`, `c2e88575`, `013103f6`, `03012cfd`, `c7fe0584`, `d7058a0d`, `f521e3c5`, `f8916fef` are all cuts of the **same** 500-frame source video!). Because `edge_video` carved `val_mose_dev` (`150` videos) out of MOSE `train` by 8-hex video ID alone, **every ID/path/typed-key/stem check reported `0` overlap while the actual JPEG pixels were shared**.
- **Breakdown of `150` `val_mose_dev` videos**:
  - **`104 / 150` (`69.3%`) — Exact Byte-Identical JPEG Frames**: Share byte-for-byte identical SHA-256 frame files (`537` pairs) with **`329` `mose` train videos** (frame luminance std `40–80`, strictly temporally aligned; e.g., train `mose/013103f6` [195f] is literally the last 195 frames of val `mose/4344808d`, `571fb490`, `c2e88575`).
  - **`+2 / 150` — Perceptual Overlapping Footage (Bypassed SHA-256)**:
    - `mose/e7ad4717` ↔ `mose/96b2a414` (`center_crop SSIM=0.9947, L1=0.77, gncc=0.9909`, re-cropped duplicate, visually verified `sheet_00`).
    - `mose/80fb79c6` ↔ `mose/aaecaa39` (`SSIM=0.9488, L1=4.69`), `mose/fc4c1c67`, `autolabel_v2/mosev2__fc4c1c67__f000000_n19` (zoo tigers — `f98 == f0` shifted by a few pixels, visually verified `sheet_00` & `sheet_06`).
  - **Cross-Ingestion into `autolabel_v2` & `autolabel_4k` (`mosev2` source)**: Even though `build_trainv2_manifests.py` blocked `21` `mosev2` clips whose 8-hex ID directly matched `val_mose_dev`, **`20` `autolabel_v2` (`mosev2`) + `3` `autolabel_4k` (`exp4k__mosev2`) train clips** bypassed the ID blocklist via different 8-hex IDs of the exact same footage (`38` confirmed pairs at `SSIM=0.9958–0.9995, L1=0.58–1.48`, e.g., `exp4k__mosev2__14655f54` ↔ `mose/eeaaa67e`, `exp4k__mosev2__ba538072` ↔ `mose/631b82bd` & `mose/54364322`, `reid__mosev2__c7fe0584` ↔ `mose/4344808d`/`571fb490`/`c2e88575`).
  - **`+5 / 150` — Visually Verified Same-Source-Video Non-Overlapping Segments**: Caught by 3D RGB Hellinger color histograms + eyes-on contact sheets (`deep_mose_00..02`):
    - `mose/08a5c662` ↔ `mose/a6f0d882`, `mose/1e356390`, `autolabel_v2/mosev2__a6f0d882`, `mosev2__94d3403a`, `mosev2__1e356390` (same street & cement-mixer truck).
    - `mose/03c21af7` ↔ `mose/8bb9a221`, `mose/3b19c5c3` (same zebra herd on green field).
    - `mose/23e046fb` & `mose/2d403c59` ↔ `mose/6dc5e55d`, `mose/58264713` (same giraffe + zebras at watering hole).
    - `mose/b20e6781` ↔ `mose/26ed56e6`, `mose/1d64aff3` (same tree-lined street & red-roof buildings).
  - **Intra-Val Duplication**: **`27` exact-frame duplicate pairs** exist *inside* `val_mose_dev` itself (including `2` pairs inside the `39` clean unseen videos: `mose/0558d0ed ↔ mose/f07dd347` and `mose/5968c2d8 ↔ mose/e4f4ddae`).
  - **Clean Unseen Subset (`mose_dev_unseen_clean_ids.json`)**: **`39` videos** (`37` unique clean source videos after deduplicating the 2 intra-val pairs). All `39` were audited through exact SHA-256, uncapped perceptual matching, AND color-histogram deep search down to `bhatt=0.885` with eyes-on check (`0` remaining matches).
  - **Complete MOSE/MOSEv2 Cluster Map (`mose_duplicate_clusters.json`)**: Across all `2,474` MOSE/MOSEv2 clips (`1,507` edge MOSE + `967` autolabel `mosev2`), transitive clustering collapses them into **`1,398`** unique source components (`283` multi-video 8-hex clusters in edge MOSE alone). **Share `mose_duplicate_clusters.json` in `catid/video_model.git` so B300/GB300 peers avoid the exact same MOSE 8-hex trap!**

---

### 2. [P1 HIGH] `val_ytvos19_dev` — `37 / 200` (`18.5%`) Same-YouTube-Video Split Leak (`0` Exact Frame Overlap)

- **Root Cause**: Like MOSE, YouTube-VOS 2019 sliced multiple 3–6 second non-overlapping clips from the same YouTube URL under independent random 10-hex video IDs. Carving `val_ytvos19_dev` (`200` videos) out of `ytvos19/train` by 10-hex ID left **0 byte-identical frames**, but split **37 YouTube source videos** across train and val (`53` `ytvos19` train siblings).
- **Evidence**: Every single one of the `37` val videos (`53` pairs) was **eyes-on verified** on side-by-side contact sheets (`sheet_00..04`, `rem_00`, `deep_yt_00..03`, `deep2_yt_00..02`). High-confidence examples include:
  - `ytvos19/ecae59b782` ↔ `59bf0a149f`, `5352c4a70e`, `8b99a77ac5` (same indoor tennis court tripod & player, `SSIM=0.948–0.961, L1=2.9–3.4`).
  - `ytvos19/28c6b8f86a` ↔ `34efa703df`, `4dfaee19e5` (same lop rabbit in cage with identical `dropcam` watermark, `SSIM=0.874`).
  - `ytvos19/0c11c6bf7b` ↔ `a6f4e0817f` (same deer herd with identical `GENZA 333` watermark).
  - `ytvos19/17c220e4f6` ↔ `b2a9c51e1b`, `6a96c8815d` (same Taipei Zoo panda with identical `20150714 @ Taipei Zoo` timestamp watermark).
  - `ytvos19/e436d0ff1e` ↔ `c44beb7472`, `4e87a639bc`, `4beaea4dbe` (same cheetah mother & cubs in grass).
  - `ytvos19/948f3ae6fb` ↔ `ab45078265` (same snow monkey opening red-and-white Christmas gift box).
  - `ytvos19/7ff84d66dd` ↔ `78aff3ebc0` (same two tomato frogs on white tray), `ytvos19/a61715bb1b` ↔ `a78758d4ce` (same cockatoo by sun clock), `ytvos19/f253b3486d` ↔ `5ef5860ac6`/`a378053b20` (same 2 owls in cage), `ytvos19/68dcb40675` ↔ `34046fe4f2`/`4c7710908f`/`5a841e59ad` (same parrot by log), `ytvos19/4cdfe3c2b2` ↔ `2d183ac8c4`/`e48e8b4263` (same whale shark aquarium), etc.
- **Intra-Val**: `0` duplicate pairs inside `val_ytvos19_dev` (top 8 color-hist pairs eyes-on verified clean in `deep2_ytintra_00.jpg`).
- **Artifacts**: `ytvos19_dev_unseen_clean_ids.json` (`163/200` strictly unseen val videos) + all `53` `ytvos19` train siblings included in Tier 2 of `train_quarantine_ids.json`.

---

### 3. [P2 MINOR] `val_autolabel`, `val_autolabel_v2`, and `val_autolabel_v2_full`

- **`val_autolabel` (`100` videos)**:
  - **1 confirmed cross-dataset same-video leak**: `autolabel_video/al_clips4x_pvsg_0052` (`source_dataset=pvsg`, `source_video=vidor/0054_2971876369`) ↔ `autolabel_v2/vidor__1021__2972753643__f000514_n19` (`source_dataset=vidor`, `source_video=1021/2972753643`). Eyes-on verified (`sheet_04` row 5): exact same living-room home video uploaded under two different VidOR/YFCC100M IDs! Included in Tier 1 quarantine.
  - **2 SA-V same-contributor sessions**: `al_clips4x_sav_0151` ↔ `sav_010861` (same night shopfront) and `al_clips4x_sav_0201` ↔ `sav_011524`, `sav_001134` (same dusk street/shed). Included in Tier 2 quarantine. (Plus 1 dashcam car hood similarity `al_clips4x_sav_0198` across different streets.)
- **`val_autolabel_v2` (`150` videos)**:
  - **`0` exact SHA-256 or overlapping-frame leaks.**
  - **2 SA-V same-venue/performance pairs** (eyes-on verified `deep_va2_00.jpg`): `sav__sav_001__sav_001452` ↔ `sav__sav_008__sav_008680` (same dance performance on basketball court) and `sav__sav_006__sav_006397` ↔ `reid__sav__sav_009__sav_009551` (same supermarket checkout gate). Included in Tier 2 quarantine.
  - **2 static-camera robot-room videos** (domain proximity, **different episodes / tasks**, NOT leaked footage): `physicalai_manip__kitchen__open_drawer_world_camera_episode_000001` (same simulated kitchen room as other train episodes) and `droid__CLVR__CLVR_236539bc_2023-05-09-01h-35m-52s_ext2` (same lab table recorded 16 min after train episode `01h-19m-51s`). Documented transparently in `leakage_audit.json` (`same_static_camera_robot_room_pairs`); NOT classified as frame leakage.
- **`val_autolabel_v2_full` (`1,267` videos)**:
  - **1 confirmed MOSEv2 8-char duplicate** (in `autolabel_4k` superset, NOT in the 150-video `val_autolabel_v2`): `autolabel_4k/exp4k__mosev2__e65ntk3s__f00000_n36` ↔ `autolabel_v2/mosev2__evecyhjz__f000000_n19` (visually verified `sheet_02` row 1: identical black SUV by green dumpster). Included in Tier 1 quarantine.

---

### 4. [CONFIRMED CLEAN] `val_davis17` (`30/30`) & `val_select_proxy` (`64/64`)

- **`val_davis17` (`30` videos)**: **`0`** metadata/ID, **`0`** physical frame, **`0`** exact SHA-256, **`0`** perceptual (`cos>=0.95` all had `dHash240 >= 76`), and **`0`** color-histogram matches (top 12 eyes-on verified completely unrelated in `deep_dav_00.jpg`). All `22` `davis2017` clips inside `autolabel_v2` are strictly DAVIS-17 `train` sequences (`crossing`, `dance-jump`, `dancing`, `drone`, etc.).
- **`val_select_proxy` (`64` videos)**: **`0`** metadata/ID, **`0`** exact SHA-256, and **`0`** perceptual overlaps against ALL `29,460` train clips AND **`0`** overlap with all 5 primary eval sets (`val_davis17`, `val_mose_dev`, `val_ytvos19_dev`, `val_autolabel`, `val_autolabel_v2`).

---

## Codebase Manifest-Builder Loopholes Audited

Audit of `/home/catid/distill_vos/src/data/` and staged `selection_proxy.py` revealed **5 structural loopholes**:
1. **No pixel / frame-SHA256 / perceptual clustering anywhere in manifest builders**: `build_trainv2_manifests.py`, `build_autolabel_manifests.py`, `selection_proxy.py`, and `edge_video` splits rely exclusively on string IDs — completely blind to MOSE 8-hex overlapping sub-clips, YTVOS-19 10-hex multi-clip YouTube videos, and PVSG↔VidOR duplicate uploads.
2. **`build_trainv2_manifests.py:112-120` (`_extract_id_tokens`)**: `c.split("__", 1)[0]` on `clip_id` (e.g. `mosev2__0mpk5bxc__f00000_n36` or `exp4k__mosev2__...`) extracts dataset prefixes (`"mosev2"`, `"exp4k"`) instead of stripping only the trailing `__f\d+_n\d+` window suffix; `_norm_ds` also omits `trackingnet_b2 -> trackingnet`, `sav4k -> sav`, and `pvsg` (`vidor/XXXX_YYYYYYYYYY`) -> `vidor`.
3. **`build_trainv2_manifests.py:485-490`**: Merges `edge_train_tagged` (`train_clips.json`) and `r2_train` (`train_autolabel.json`) straight into `train_distill_v2_clips.json` without running them through any cross-manifest pixel/quarantine firewall.
4. **`selection_proxy.py:98-107` (Wave-22 staged)**: Compares raw `(str(sd), str(sv))` strings without normalizing dataset aliases (`mose` vs `mosev2`, `davis17` vs `davis2017`, `bdd100kmot` vs `bdd100k_mot`, `trackingnet` vs `trackingnet_b2`) or stripping window suffixes.
5. **`check_autolabel_updates.py:1391-1396`**: Automated upstream `origin/datasets` sync runs `build_trainv2_manifests.py --build --sample-verify 16` without invoking a media-level SHA-256 + perceptual leakage gate or checking against `val_select_proxy.json` / `train_quarantine_ids.json`.

---

## Quarantine Summary for Strictly 0-Leak `train_distill_v3_clean_clips.json`

| Quarantine Tier | Clips Dropped | Breakdown by Train Dataset | Rationale |
|---|---:|---|---|
| **Tier 1 (MUST DROP — Exact / Overlapping Footage)** | **`357`** | `{'autolabel_4k': 3, 'autolabel_v2': 22, 'mose': 332}` | `332` `mose` + `20` `autolabel_v2` + `3` `autolabel_4k` in `val_mose_dev` exact/overlap clusters, `+1` PVSG↔VidOR (`vidor__1021__2972753643`), `+1` `mosev2__evecyhjz` (`val_autolabel_v2_full`) |
| **Tier 2 (RECOMMENDED — Same-Source-Video Non-Overlapping)** | **`68`** | `{'autolabel_v2': 8, 'mose': 7, 'ytvos19': 53}` | `10` MOSE same-video clips + `53` YTVOS-19 same-YouTube-video siblings + `5` SA-V same-session clips |
| **Total Combined (`train_quarantine_ids.json`)** | **`425`** (`1.44%`) | `{'autolabel_4k': 3, 'autolabel_v2': 30, 'mose': 339, 'ytvos19': 53}` | Leaves **`29,035`** strictly 0-leak training clips in `train_distill_v3_clean_clips.json` |

---

## Staged Artifacts & Verification

All outputs live strictly under `/home/catid/distill_vos_env/leakage_audit/`:
- `LEAKAGE_AUDIT_REPORT.md` — this report
- `leakage_audit.json` — machine-readable master audit summary & pair tables
- `mose_dev_unseen_clean_ids.json` — `39` strictly unseen `val_mose_dev` UIDs (`37` deduplicated unique sources) for honest R17–R21 re-scoring
- `ytvos19_dev_unseen_clean_ids.json` — `163` strictly unseen `val_ytvos19_dev` UIDs + `37` tainted same-YouTube-video mappings
- `mose_duplicate_clusters.json` — full MOSE/MOSEv2 8-hex-ID duplicate cluster table (ready for `video_model.git` peer sharing)
- `train_quarantine_ids.json` — `425` train UIDs (`357` Tier 1 + `68` Tier 2) to exclude when building `train_distill_v3_clean_clips.json`
- `staged/src/data/leakage_audit.py` — reusable CPU-only leakage-gate CLI & library (metadata + canonical aliases + physical refs + exact SHA-256 + uncapped perceptual cosine/dHash/pHash + full-res pillarbox-aware SSIM verifier + atomic quarantine manifest filter)
- `staged/tests/test_zero_data_leakage.py` — adversarial pytest suite (verifies renamed MOSE 8-hex SHA-256 detection, re-encoded/hflip/center-crop detection, PVSG↔VidOR aliasing, pillarbox FP rejection, quarantine enforcement, and live clean-subset verification)
