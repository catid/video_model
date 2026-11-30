# Train / Val / Test Leakage Audit — sVOS (train_manifest_v4) + FineWeb-10B

Auditor: `leakage-auditor` · 2026-11-30 · 100 % read-only on datasets/manifests (scratch in `/dev/shm/leakage_audit/`).
Code: `audit_train_val_leakage.py` (sub-commands `meta | pixels | tarscan | tarscan-exp4k | tarcompare | viz | blocklist | fineweb`),
`cross_dataset_leak_quarantine.py`, `test_leakage_audit.py` (21 CPU tests), `cross_dataset_leak_blocklist.json`, `contact_sheets/`.

## 0. Verdict

| Campaign | Verdict |
|---|---|
| sVOS metadata / IDs / recording keys / blocklists / forbidden sources | **CLEAN** — 0 overlaps |
| sVOS dataloader / split plumbing | **CLEAN** — loaders are single-manifest, `verify_zero_eval_leakage` guard present |
| sVOS decoded pixels + SigLIP 2-giant (Primary `val_videos.json`) | **LEAK — 18 Primary val videos (17 LVOS-v2 + 1 SA-V) ↔ 25 train videos in `autolabel_video` v72** (Phase-2 pixels caught 13/18; Round-2 SigLIP 2-giant + `fcb2eff` cross-diff caught +5 more, incl. the first SA-V Primary Val leak `sav_018487 ↔ sav_004050`!) |
| sVOS decoded pixels + SigLIP 2-giant (Custom `custom_val_videos.json`) | **LEAK — 21 Custom val videos ↔ 27 train videos in `autolabel_video` v72** (temporally shifted / panned same-video MOSEv2, LVOS-v2, LV-VIS, SA-V, VidOR, UA-DETRAC, BURST/LaSOT overlaps caught by SigLIP 2-giant + `fcb2eff`) |
| Combined `autolabel_video` v72 physical purge (`physical-exclusions.json`) | **52 visually verified train videos → 89 `train_v2/train` windows (`4,736` tracks, 0.38% of windows)** staged & byte-verified (`23,352 → 23,263`, `0` val rows touched) |
| FineWeb-10B shards / loader | **CLEAN** (disjoint by construction; see §3 for natural-duplicate rate) |

Every single confirmed leak bypassed ID-level checks (`recording_key`, `eval_blocklist.json`, `verify_zero_eval_leakage`) via **cross-dataset opaque IDs** (`LVOS-v2` ↔ `MOSEv2`/`BURST-LaSOT`/`BURST-Charades`/`DanceTrack`) or **intra-dataset multi-ID slicing** (`MOSEv2`, `SA-V`, `LVOS-v2`, `LV-VIS`, `VidOR`, `UA-DETRAC`). All 52 entries were **100% visually confirmed** on decoded contact sheets (`contact_sheets/`).

## 1. sVOS metadata audit (`audit_train_val_leakage.py meta`, 1.4 s)

* Train universe = **full 47,310-clip v4** reconstructed from the release the manifest was built from (`dataset-2026.11.26.27`,
  24,044 source windows). All 5 release JSONL sha256 == `release_jsonl_sha256` in the manifest; `val_videos.json` / `custom_val_videos.json`
  match their `.sha256` locks; all 2,750 locally cached train clips map to a release record.
* Checked vs val (598) and custom-val (1,285): exact `dataset:video`, clip_id, canonical `recording_key` (upstream `recording_splits.recording`:
  YouTube-ID, BDD, ArgoVerse UUID, xsvid flight, droid `_extN`, …), cache `recording_key`, normalised stem (suffix-stripped), `sav_NNNNNN`.
  Result: **0** (primary) and **0** (custom; two generic-stem alarms — smartspaces `Camera_0000` of different warehouses, imageomics `VID_002`
  of a different session — are different recordings). val ∩ custom-val recordings = 0. Shard paths disjoint, 0 shared inodes.
* `eval_blocklist.json` (2,093 pairs, 617 stems/UUIDs): **0** train hits. Forbidden sources: 1 string hit (`uco3d visor/18-59294-15671`) =
  uCO3D/LVIS object category “visor”, not EPIC-VISOR → false positive; 0 real forbidden-source clips.
* Loader: `VOSMemmapDataset` ingests exactly one manifest; both runners call `verify_zero_eval_leakage(train, [val, custom_val])` (clip_id,
  `recording_key`, `dataset:video`) and `corrgdn2_128m_moe_runner` only builds the train dataset. Eval (`dual_val.evaluate_dual_val_split`)
  runs in `inference_mode`, eval mode, prompt = GT mask at t=0 only. Caveats (not leaks): (a) the guard is ID-level only; (b) the HMM-Bayes
  occlusion smoother is a non-causal forward-backward over the model's own predictions (offline metric, no GT).
* gemini1 trains on `train_manifest_v4_local_subset.json` (2,750 clips); the other 192 shards exist only on walnut (ssh from gemini1 denied).

## 2. sVOS decoded-pixel audit

Descriptor per frame: SHA-256 of raw 512² RGB, 64-bit dHash (+h-flip), 16×16 RGB+luma mean-centred cosine descriptor (+h-flip).
Candidates: cos ≥ 0.94 **or** dHash Hamming ≤ 6 (flat frames skipped). Refinement on full decoded frames: 128² gray NCC and
**high-pass NCC** (gray − Gaussian σ=3; kills sky/ground-layout look-alikes), max over all 8 val × all train frame pairs, flip-invariant.
Unit tests include positive controls (JPEG q40, ½-res re-scale, h-flip, brightness, 2 % crop, 8 px shift all detected; exact-hash alone misses 5/6)
and negative controls.

| Stage | Scope | Throughput / time |
|---|---|---|
| `pixels` (cache memmaps) | 2,750 local train + 598 val + 1,285 custom-val clips × 8 frames (≈ 37 k frames) | 4.9 s scan, 18 s total (12 workers, spawn) |
| `tarscan` + `tarscan-exp4k` (release JPEG tars, `IMREAD_REDUCED_*`) | **all 23,352 train_v2 + 565 exp_4k_v1 windows = 570,615 frames**; tar idx rows validated against tar member offsets/sizes (USTAR/PAX) | 157 s + 13 s (≈3.5 k frames/s, 16 workers); pilot of 50 windows/4 shards run first |
| `tarcompare` | 570 k train frames × 12.9 k unique val/custom-val frames, flip-invariant, 4,788 candidate (val-clip, train-window) pairs refined | 94 s |

Calibration: JPEG-tar thumbnails vs sVOS-cache thumbnails of the same 4,008 local frames: mean cos **1.0000**, p1 **0.9999** (same orientation/squash).
Coverage: 23,917 / 24,044 release windows; the other 127 are synthetic (`synth_prototype_100_steered` 91, `photoreal_flight` 18, `photoreal_tabletop` 18) — 0 scene
overlap with the 9 synthetic custom-val scenes, plus the local pixel audit covered 148 synthetic clips with 0 hits.

### Result — Tier 1 (identical footage; |diff| ≈ 0, hp-NCC ≥ 0.9989 for 17 pairs) + Tier 1b (same video, ~0.1 s offset, visual review)

| Val video (`val_videos.json`) | Train video(s) (blocked) |
|---|---|
| lvos_v2 `UZzAPST3` | mosev2 `359003f8` *(in the local 2,750-clip subset: 2 clips)* |
| lvos_v2 `P7Ql6wAB` | mosev2 `37af9ac1`, `526195de`, `e6348d2c`, `e7b34ab6` |
| lvos_v2 `9HEh93ef` | mosev2 `46d140ea`, `494dd91d` |
| lvos_v2 `bxjTooAn` | mosev2 `75c34dc5`, `fac3378e` |
| lvos_v2 `iq1d8sVh` | mosev2 `vgasx27o` |
| lvos_v2 `HYSm91eM` | mosev2 `85aa3b0e` |
| lvos_v2 `K3OUeINk` | burst `LaSOT/microphone-13` |
| lvos_v2 `Erx5Q6Vf` | burst `LaSOT/bird-11` |
| lvos_v2 `rUaDdVmD` | burst `LaSOT/boat-9` |
| lvos_v2 `M1m4Da5P` | burst `Charades/WJ1GN` |
| lvos_v2 `xQZlxhxV` | burst `Charades/9M48H` |
| lvos_v2 `oumJeR9i` (tier 1b) | burst `Charades/YXQWH` |
| lvos_v2 `nfQY35A1` | dancetrack `dancetrack0039` |

13 val videos ↔ 18 train videos ↔ 30 `train_v2` windows ↔ ≤ 824 release tracks (≈ 1.7 % upper bound of the 47,310 clips; exact count via the quarantine helper on walnut).
Contact sheets (eval 8 frames / 8 train frames / best pair + |diff|): `contact_sheets/` (one per val video; all 22 in `/dev/shm/leakage_audit/viz_conf/`).

Not leaks (visually reviewed, listed as Tier 2 in the blocklist): 2 droid episodes (same lab/camera, different episode), mosev2 `e65ntk3s`↔`evecyhjz` (same fixed street camera, different footage),
physicalai kitchen sim episodes (same synthetic room), vidor `1130/11393204325`↔lvvis `00856`, lvos `VhwRKgVS`↔sav (cos 0.986 but NCC 0.33). SA-V / DAVIS val: 0 hits; custom-val: 0 identical-footage hits.
SigLIP-2-giant was not needed: the confirmed pairs are pixel-identical (`|diff|` black), so a GPU burst would add nothing.

### Recommended patch (train side only — never touch frozen val)

1. `cross_dataset_leak_blocklist.json`: 18 `(dataset, video)` + upstream `recording_key` entries and 30 release windows to drop from `train_manifest_v4`
   (applies to `train_v2` windows only). Helper: `python cross_dataset_leak_quarantine.py --manifest <train_manifest.json> [--cache-root …] --write-exclusions ids.txt`
   (gemini: `--cache-root /dev/shm/gb300_vos/vos_cache`; walnut: default `cache_root`). Local subset: **2 clips** (`train_v2:mosev2__359003f8__f000000_n25:tr2/tr5`).
   Stop-gap inside a run: `zero_weight_blocked(train_ds, bl)` zeroes their loss weight (they are still sampled; proper fix = drop from sampler/manifest).
2. Atomic fix in the dataset repo (`git@github.com:catid/autolabel_video.git`, branch `datasets`, LFS tag `dataset-2026.11.26.27`, newer `data-update-2026.11.27.*` tags exist and must be re-scanned):
   add the 18 videos to the `eval_blocklist`/`recording_splits` alias table (`mosev2:*`, `burst:Charades/*`, `burst:LaSOT/*`, `dancetrack:dancetrack0039` ≡ `lvos_v2:*` above) and rebuild train_v2 without them;
   add a pixel guard (this tool's `tarscan`/`tarcompare`, ~5 min) to the release gate so future cross-dataset duplicates are caught.
3. Any result already reported on Primary LVOS-v2 val should be treated as optimistic: 13 of the LVOS-v2 val videos (of ~66 + … tracks, 239 val clips) had train twins. Re-evaluate after the purge, or report LVOS-v2 val excluding those 13 videos.
   (Running checkpoints trained on v4 are contaminated for those 13 videos only.)

Limitations: thumbnails are not crop/zoom invariant beyond ~2 %; same-video matches only surface when a train window shares visible content with one of the 8 val frames
(temporal-offset duplicates need tier 1b review: cos ≥ 0.985 / hp ≥ 0.8 review list is saved in `/dev/shm/leakage_audit/tx/tarcompare_all_rows.json` and was fully reviewed); full-47k pixel coverage is via the release JPEG tars, not the walnut memmaps.

## 2b. Round-2 Full SigLIP 2-giant Semantic-Perceptual Sweep & Cross-Diff vs `walnut` (`fcb2eff`)

Exact-timestamp pixel matching (`16×16` / `dHash` / `ORB`) misses clips cut from the **same source recording at non-overlapping timestamps or panned angles** (e.g., MOSEv2 slicing one long video into multiple 8-hex IDs, as flagged in `hyena_attn_128m` commit `afdd8d2`). We therefore ran a **100% coverage `SigLIP 2-giant` (`google/siglip2-giant-opt-patch16-384`, rev `a713301b…cc40`, 1536-d, `local_files_only=True`) sweep** across **ALL 325 Primary val videos** (`4` frames + `2` h-flips), **ALL 1,059 Custom val videos** (`2` frames + cached 4-frame means), and **ALL 23,917 real train windows** (`19,295` precomputed in `/models/video_scaleup/emb/` + `4,622` newly embedded missing `train_v2`/`exp_4k_v1` windows = `13,392` images decoded in `4.4 s` CPU and embedded in `22.2 s` on GB300 under `gpu_lock.sh`; 20-window calibration parity vs cached `emb_gemini1.fp16.npy`: `mean_cos = 0.9767`), followed by **100% high-res visual verification** (rejecting false positives such as `sav_050687 ↔ sav_003731`).

### Cross-Diff vs `b300_400m_scratch/docs/train_val_test_overlap_audit.md` (`fcb2eff`, 71 Tier-A keys)
* **50 / 71** of `walnut`'s keys (`17` Primary + `33` Custom) live exclusively in `walnut`'s non-`autolabel_video` raw shards (`v0`/`v6`/`v8`/`v9`/`sav_long`) and do not exist in `autolabel_video` v72.
* **21 / 71** of `walnut`'s keys ARE in `autolabel_video` v72 (`14` found by both + `7` found by `walnut` and visually verified here on `contact_sheets/viz_walnut_5.jpg`: Primary `burst:Charades/7P0JX → lvos_v2:fPXVkKyC`, `dancetrack:dancetrack0072 → lvos_v2:Q7jVRHO5`; Custom `lvos_v2:yWPaUTDz → burst:LaSOT/skateboard-1`, `mosev2:evecyhjz → mosev2:e65ntk3s`, `sav_009696 → sav_003653`, `sav_003414 → sav_004268`, `sav_001941 → sav_010604`).
* **31 BRAND-NEW v72 leaks caught by us and MISSED by `walnut`'s 71-key audit (`fcb2eff`)** — ALL present in `v4`/`v8`/`v9` and should be forwarded to `walnut`'s `leak_quarantine_keys.json` immediately:
  * **9 Primary Val (`val_videos.json`) train videos missed by `walnut`:**
    * 4 pixel-identical (`Phase-2` full-window scan): `burst:LaSOT/microphone-13` (`K3OUeINk`), `mosev2:85aa3b0e` (`HYSm91eM`), `mosev2:e7b34ab6` (`P7Ql6wAB`), `mosev2:494dd91d` (`9HEh93ef`).
    * 5 temporally shifted (`Round-2` SigLIP 2-giant, `contact_sheets/viz_pri_hires.jpg`): `dancetrack:dancetrack0016` (`lvos_v2:yIss9B20`, `cos=0.989`, exact BTS studio video), `lvos_v2:26Q5crVV` (`lvos_v2:raql9H7f`, `cos=0.937`, exact beach-gazebo drone video), `mosev2:{8d0d641a, 2f477d05}` (`lvos_v2:P7Ql6wAB`, `cos=0.949/0.935`, same geese bowl), and **`sav:sav_004/sav_004050` (`sav:sav_018487`, `cos=0.955` — FIRST SA-V Primary Val leak, exact same orange-white + black-white cats in same weed patch!)**.
  * **22 Custom Val (`custom_val_videos.json`) train videos missed by `walnut`** (`Round-2` SigLIP 2-giant, `contact_sheets/viz_cval_hires.jpg`): `mosev2:{03692b14, b826d642}` (`e53611da`), `mosev2:c0k0eajg` (`7ogb2ntv`), `mosev2:{leu252hn, ocw3fc39}` (`enlil56y`), `mosev2:cdhyb1sm` (`ubklxxh0`), `lvos_v2:AZCzuD65` (`9fAADSRD`), `lvvis:00021` (`02340`), `lvvis:01205` (`00692`), `lvvis:{00456, 01175}` (`02248`), `sav:{sav_004/sav_004307 → sav_004268, sav_008/sav_008680 → sav_001452, sav_009/sav_009551 → sav_006397, sav_005/sav_005208 → sav_000742, sav_007/sav_007554 → sav_005056, sav_003/sav_003946 & sav_001/sav_001453 → sav_008993}`, `vidor:{1105/8552604535 → 1015/8552588607, 0029/5839594215 → 0009/5839525425}`, `ua_detrac:{MVI_40171, MVI_40172 → MVI_40161}`.
* **Tier-B Primary Val same-actor/same-venue advisory (`14` train videos, NOT blocked in Tier-1):** `burst:Charades/{HSKVH,JMPKP,LHTSI}` (`cdzAjcuN`), `burst:Charades/{GL2JW,BI6Y4,PJUM0,3N1I2}` (`xQZlxhxV`), `burst:Charades/{E8468,O8DER,KPHP5,CYLQ0,Z6HEA,MZ9X7}` (`fPXVkKyC`), `burst:LaSOT/microphone-12` (`K3OUeINk`).
* **Intra-eval upstream advisory (frozen val untouched):** Primary `val_videos.json` itself contains consecutive upstream sibling pairs (`sav_037937`/`sav_043156`/`sav_005574` pool slide; `lvos_v2:afoR2rH6`/`beR0WT11` Yakult desk; `sav_023216`/`sav_028375` skatepark), while `val ↔ custom_val` pixel overlap is **0** (`max hp-NCC = 0.578`).

## 2c. Dataset-side fix (staged, not published) — per user directive “fix the dataset directly”

The release pipeline already has a sanctioned train-row exclusion mechanism (`hnet_video/dataset_quality/filter_annotations.py`, decision `physical.train.exclusions.v1`,
precedent: 117 LaSOT-test windows removed in `dataset-2026.11.26.25`, `evidence/lasot_test_overlap/`). `build_purge_decision.py` builds the unified decision for all **52 blocked train videos (`89` `train_v2/train` windows)** and dry-runs that tool.

| | value |
|---|---|
| Parent (latest verified packed annotations, v72) | `release/v72-build/annotations`, manifest sha256 `423b58c2…4440` |
| Unified Decision | `physical-exclusions.json` (**89 `train_v2/train` rows** across **52 videos**, each bound to full row SHA-256; **17** evidence fingerprints = blocklist + 16 `contact_sheets/*.jpg`), sha256 `17ca7bbc…2192` |
| Dry-run output (`/dev/shm/leakage_audit/purge_v2/annotations`, new manifest sha256 `e82af239…67f7`) | `train_v2/train` **23,352 → 23,263** (`-89` windows = `0.38%`); `train_v2/val_internal` 1,223 = 1,223; `exp_4k_v1` 565/53 unchanged; 276 chunks reused byte-identical, 68 rewritten, 0 dropped; **4,736 tracks removed** |
| Independent byte-level verification (full re-read of both packed releases) | exactly the 89 blocklist windows removed, 0 added, all **25,104** survivors byte-identical, `val_internal` identical, **0** rows of the 52 blocked videos remain in any train partition |
| Local `gemini1`/`gemini2` subset quarantine (`cross_dataset_leak_quarantine.py`) | **`4` clips** in `train_manifest_v4_local_subset.json` (`2` `mosev2:359003f8` + `2` `vidor:0029/5839594215`); **`0`** in `val_videos.json` and `custom_val_videos.json` |

Not done (needs a session with publish rights / outside this audit): (1) `release_companions_filter.py build|finalize` (companion packages keyed by these windows: mask-identity, BURST authorship, MOSE masks, …;
two-builder candidate/peer protocol), (2) COCO/VIS exports + taxonomy/label-embedding counts, (3) publishing: from this shell `git ls-remote git@github.com:catid/autolabel_video.git` → `Permission denied (publickey)` (no sanctioned agent),
HANDOFF_STATE.md says the GitHub LFS budget is exhausted (datasets branch still at v71; v72 ships as an offline update) and v73 (MOSE classes) is an isolated in-flight candidate → fold this decision into v73/v74.
Media TARs keep the frames of the excluded windows (as in the LaSOT release); the exclusion is at annotation level.

## 3. FineWeb-10B (`audit_train_val_leakage.py fineweb`)

* Shards: 101 train (100 M tokens each, last 138,241; 10,000,138,241 total) + 1 validation shard of **100,000,001 tokens** (not ~10 M). Headers (magic 20240520, ntok) match file sizes and
  `manifest.json` totals for all 102 shards; train/val names disjoint. Preprocessor: validation = first documents of the stream with `drop_partial_document_remainder=true`, train follows.
* `moe_bench/data.py`: val glob `fineweb_val*_*.bin` matches only `fineweb_validation_000000.bin`; train loader skips `_000000` and takes shards 1..N; windows sampled from the train concatenation only → no shard overlap / index bleed.
* Exact verbatim n-gram scan (order-sensitive 64-bit window hash, 2 GiB bitmap prefilter + sorted-hash lookup, spawn ≤ 16 workers; 47 s index + 181 s scan for all 10 B train tokens; 5.3 k hash hits
  verified token-by-token: **0 false matches**) with a **negative control** (train shard 50 as pseudo-val vs the other 100 train shards):

| | val vs train (101 shards) | control: train-50 vs 100 train shards |
|---|---|---|
| 32-gram windows (in-doc) found in train | **3.22 %** | 2.90 % |
| 64-gram windows found in train | 2.32 % | 2.04 % |
| docs with 100 % of 32-grams in train (len ≥ 256) | 1,167 / 143,468 = 0.81 % (796) | 996 / 143,373 = 0.69 % (676) |
| docs ≥ 90 % / ≥ 50 % contaminated | 1,414 / 2,685 | 1,169 / 2,295 |

  The val/train overlap is only ~11 % above the train-vs-train baseline (and val is compared with 1 more shard) → inherent web/cross-dump duplication of `sample-10BT`, **not a split bug**.
  Practical note: ≈ 0.8 % of val documents (≈ 3 % of val tokens in windows) have a verbatim twin in train, a small uniform bias in val loss for all arms; filter them (`/dev/shm/leakage_audit/fw/val_doc_frac32.npy`)
  if absolute val-loss numbers matter. Arm comparisons are unaffected (identical data for every arm).

## 4. Reproduce
```
PY=/home/catid/exp4k_stage/venv/bin/python; G=/home/catid/hnet/video/safe_run_guarded.sh
$PY audit_train_val_leakage.py meta                               # 1 s
$G --mem-max 64G --mem-high 48G -- $PY audit_train_val_leakage.py pixels --workers 12
$G --mem-max 96G --mem-high 80G -- $PY audit_train_val_leakage.py tarscan --workers 16; $PY audit_train_val_leakage.py tarscan-exp4k
OMP_NUM_THREADS=12 $G ... -- $PY audit_train_val_leakage.py tarcompare --workers 16; $PY audit_train_val_leakage.py viz; $PY audit_train_val_leakage.py blocklist
$G --mem-max 96G --mem-high 80G -- $PY audit_train_val_leakage.py fineweb --tag val; ... fineweb --tag ctl50 --control-shard 50
$PY -m pytest -q test_leakage_audit.py                           # 21 passed
```
