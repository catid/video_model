# AutoLabel Video Dataset Inventory, `edge_vos_v1` Adapter, Zero-Extraction TAR+RLE Engine & Hourly Update Pipeline

> **Source Repository (Strictly Read-Only)**: `git@github.com:catid/autolabel_video.git`
> - **Phase 1 Clone (`main` branch, `foureyes`)**: `/home/catid/distill_vos_env/data/autolabel_video` (`HEAD 1287202`, `git status` clean, 27/27 Git LFS archives SHA256-verified).
> - **Phase 2 Clones (`datasets` branch, `loki` & `acorn`)**: `/home/catid/distill_vos_env/data/autolabel_datasets` (`tag: dataset-2026.11.26.7`, `HEAD 0263a91`, `git status` clean, `media_sha256` + `annotations_sha256` + companions SHA256-verified by `restore.py`).
> - **Storage Compliance**: 100% strictly under `/home/catid/distill_vos_env/` (`TMPDIR=/home/catid/distill_vos_env/tmp`). Zero files written to `/tmp`, `/var/tmp`, or `/scratch`, and zero writes inside any git repository checkout.

---

## 1. Two-Phase Dataset Architecture (Wave 1 Intact + Wave 2 Full-Scale Ready)

Both phases coexist cleanly under `/home/catid/distill_vos_env/data/` and share the exact same `edge_vos_v1` manifest schema and `VOSTrainClipDataset` / `VOSValVideoDataset` interface with **zero changes required** in `src/train_distill.py` or `src/optim/eval_utils.py`:

| Tier | Manifest | Videos | Frames | Objects | Storage Format | Target Use |
|---|---|---:|---:|---:|---|---|
| **Phase 1 Val** | **`val_autolabel.json`** | **`100`** | **`1,903`** | **`1,269`** | Materialized JPEG + PNG (`autolabel_vos/`) | Frozen Wave 1 & Wave 2 held-out benchmark (`K<=16`, `0` void; SAM-2.1 Large zero-shot = `87.52%` J&F) |
| **Phase 1 Train** | **`train_distill_clips.json`** | **`5,581`** | **`194,108`** | **`20,843`** | Loose JPEG + PNG (`edge_video` + `autolabel_vos`) | Wave 1 distillation (DAVIS-17 + MOSE + YTVOS-19 + `autolabel_video` + `autolabel_unified`) |
| **Phase 2 Val (Fast)** | **`val_autolabel_v2.json`** | **`150`** | **`3,618`** | **`1,817`** | Zero-extraction `ustar_tar` + on-the-fly RLE | Stratified held-out `train_v2/val_internal` benchmark (`K<=16`, `0` void) |
| **Phase 2 Val (Full)** | **`val_autolabel_v2_full.json`** | **`1,267`** | **`30,685`** | **`14,692`** | Zero-extraction `ustar_tar` + `scheme_d1_4k` | Full `train_v2` (`1,215`) + `exp_4k_v1` (`52`) internal val suite (`K<=16`, `0` void) |
| **Phase 2 Train (Full)** | **`train_distill_v2_clips.json`** | **`29,577`** | **`767,402`** | **`445,336`** | Hybrid: `files` (Phase 1) + `ustar_tar` (`train_v2` + `exp_4k_v1`) | Wave 2 scale-up (**`5.3×` videos, `4.0×` frames, `21.4×` objects** vs Wave 1!) |

---

## 2. Phase 1: Materialized Round-2 Study & Unified VOS Archives (`main` Branch — PASSED Gate 1 `#188`)

All **27/27 Git LFS archives** (`21.89 GB` compressed, `41 GB` total on `foureyes` incl. `.git/lfs/objects`) passed `sha256sum -c handoff/SHA256SUMS`. Converted by [build_autolabel_manifests.py](file:///home/catid/distill_vos/src/data/build_autolabel_manifests.py) (`993/993` clips, `0` skipped, **`2.7 GB` total** `autolabel_vos/`):

1. **`autolabel_video` (`tracktool/runs/final3`: `641` clips = `621` `clips4x` + `20` `pilot`, `640` unique videos, `12,459` frames, `428,110` COCO RLE masks)**:
   - Covers 8 real-world domains (`sav`, `lvvis`, `pvsg`, `bdd100k_mot`, `sportsmot`, `dancetrack`, `mot17`, `mot20`).
   - Exact 0-frame-shift decoding verified across 450/450 MP4s (`0` rotation, `0` VFR drift) and 80 materialized keyframes vs `home_keyframes_clips4x.tar` (`max_MAE = 1.95/255`).
   - Painter's-order descending-area compositing, `K<=16` val / `K<=32` train, `votes >= 2` consensus, carried-frame void-255 in train only (`0` void in val).
2. **`autolabel_unified` (`352` strictly disjoint human-GT VOS videos, `6,014` frames, `803` tracks)**:
   - Drawn from SA-V val/test, LVOS-v2, MOSEv2-disjoint, and BURST after excluding all DAVIS-17, MOSE train/val overlaps, and `final3` source videos; routed **strictly to training**.
3. **Phase 1 Canonical Manifests (100% Untouched & Bit-Identical Across All 6/6 Hosts, `split_seed=20260401`)**:

| Manifest File | Videos | Frames | Objects | Max K | Void Vids | SHA256 (6/6 Hosts Match) |
|---|---:|---:|---:|---:|---:|---|
| **`val_autolabel.json`** | `100` | `1,903` | `1,269` | `16` | `0` | `f3651f6a0db1a702c2ce0cc99e7b453491b329f3d2616c1ba4542731fc771afe` |
| **`train_autolabel.json`** | `893` | `16,570` | `11,263` | `32` | `342` | `250cea36e3c635e917d16859a32b8a5c129bfb8200bdc151dc6e56be21e36ad5` |
| **`train_distill_clips.json`** | `5,581` | `194,108` | `20,843` | `32` | `343` | `df036214aa86d4ff50ca4e438223e4ebcb901cb5bf6a5cbe0db202744b1d3aec` |

- Phase 1 full pixel decode (`--full-verify`): `18,473 / 18,473` RGB JPEGs + `uint8` PNG masks clean (`0` errors).
- Phase 1 DataLoader speed (`foureyes`, 4 workers, `bs=4, T=8, 384×640`): **`24.0 clips/s` (`192.2 frames/s`)**.

---

## 3. Phase 2: Full-Scale `origin/datasets` Release (`dataset-2026.11.26.7`) & Zero-Extraction TAR+RLE Engine

Restored read-only from `git@github.com:catid/autolabel_video.git` (`datasets` branch, `tag: dataset-2026.11.26.7`, commit `0263a910fff9`, `73.2 GB` content-addressed 128 MiB LFS chunks → **`71.18 GiB`** restored `labeled_video_release/`):
- **Release `.6`/`.7` upstream quality audit**: removes 223 subtle flight-prefix / OpenVid animation-duplicate training rows (`218,781,502` cosine checks against external eval embeddings, max cosine `0.973566 < 0.975`), includes `mose_masks/`, `bdd_visibility/`, `mask_identity/`, `training_evidence/`, and `synthetic_reader/` (`100` synthetic 3D clips kept out of real training splits).
- **Restored storage layout (`71.18 GiB`, zero extraction!)**:
  - `train_v2/` (`59.89 GiB`, 13 USTAR TAR shards + `.jsonl` + `.idx.npy`): `23,469` raw train + `1,223` raw internal-val clips across **34 real-world video domains** (`sav` `7.1K`, `vidor` `4.0K`, `lvvis` `2.4K`, `bdd100k_mot` `2.2K`, `trackingnet` `2.5K`, `mosev2` `895`, `uco3d` `868`, `openvid_hd` `730`, `xsvid_v2`, `burst`, `lvos_v2`, `objectron`, `personpath22`, `uavdt`, `dancetrack`, `smartspaces`, `droid`, `physicalai_manip`, `aot`, `bop_industrial`, `argoverse_hd`, `sportsmot`, `youtube_ugc_4k`, `ua_detrac`, `imageomics_4k_drones`, `davis2017` train-only, `nps_drones`, `fred`, `animaltrack`, `songdo_traffic`, `wikimedia_commons_4k`, `teamtrack`).
  - `exp_4k_v1/` (`11.33 GiB`, 4 Scheme D1 4K context+tile TAR shards + `.jsonl` + `.idx.npy`): `565` raw train + `53` raw internal-val native-4K clips.

### A. Zero-Extraction `os.pread` TAR+RLE Reader ([tar_vos_reader.py](file:///home/catid/distill_vos/src/data/tar_vos_reader.py))
- **`PreadFilePool`**: per-worker lazy read-only file-descriptor cache (`O_RDONLY`, LRU-bounded, PID-scoped so `fork` & `spawn` workers never share or pickle FDs) executing lock-free `os.pread(fd, size, offset)` directly into USTAR TAR shards and `.jsonl` annotation records at `O(1)` byte offsets (`tar_byte_index` / `ctx_byte_index` + `jsonl_offset` / `jsonl_length`).
- **Selective On-the-Fly COCO RLE Decoding**: parses only the requested clip's JSONL record, filters/samples up to `max_objects` tracks (`K<=3` during training, `K<=16` during val), and decodes **only** those selected tracks on the sampled `T` frames (`decode_coco_rle_roi` for fast ROI-cropped / Scheme D1 4K projection).
- **Scheme D1 4K Support (`exp_4k_v1`)**: reads consistent context frames (`ctx_byte_index`) and projects native 4K RLE masks cleanly onto `(ctx_h, ctx_w)` via integer box scaling + nearest-neighbor resize (`0` alignment drift).
- **Mask Hygiene**: painter's-order descending-area compositing (`1..K`); in training, `ignore`-tier observations and ring/uncertain borders mark unclaimed background pixels as **`255` (void)**; in validation (`val_autolabel_v2*.json`), **`0` void pixels**.
- **Seamless Hybrid Integration**: [vos_dataset.py](file:///home/catid/distill_vos/src/data/vos_dataset.py) transparently mixes `storage: "files"` and `storage: "ustar_tar"` clips inside the same `VOSTrainClipDataset` / `VOSValVideoDataset` instance and batch!

### B. Phase 2 Canonical Manifests (`dataset-2026.11.26.7`, Built in `13.2s`, Verified 5/5 Fast Hosts)

Built by [build_trainv2_manifests.py](file:///home/catid/distill_vos/src/data/build_trainv2_manifests.py) (`split_seed=20260401`, atomic writes):

| Manifest File | Videos | Frames | Objects | SHA256 (`dataset-2026.11.26.7`, 5/5 Fast Hosts Match) |
|---|---:|---:|---:|---|
| **`train_autolabel_v2.json`** | **`23,996`** | **`573,294`** | **`424,493`** | `888e136fe4dd98f9c72031997443bef3a77da6e5577eb795423316b31350f86e` |
| **`val_autolabel_v2.json`** | **`150`** | **`3,618`** | **`1,817`** | `484d6c2cde23db88293409a9c686dca07b446b96d92475dd4cf8105b52b20622` |
| **`val_autolabel_v2_full.json`** | **`1,267`** | **`30,685`** | **`14,692`** | `2695b1e8946b911f80f0120c0e59691e02594beb693e8e8885195a1154e5d266` |
| **`train_distill_v2_clips.json`** | **`29,577`** | **`767,402`** | **`445,336`** | `a09b3330e2de90337832fa238780dec4e929e0a32cf9aa3fac0ddb700bbd726b` |
| **`manifest_stats_v2.json`** | — | — | — | `8dff9fdf12e8eaa6e82f074e880c1b5c8fcadf75b76d65178fa743cf5d444e81` |

**Per-Dataset Mix in `train_distill_v2_clips.json`** (`recommended_dataset_weights`, total sampling pool = `38,495`):
- `autolabel_v2`: `23,432 × 1 = 23,432` (`60.9%`)
- `ytvos19`: `3,271 × 2 = 6,542` (`17.0%`)
- `mose`: `1,357 × 4 = 5,428` (`14.1%`)
- `autolabel_4k`: `564 × 2 = 1,128` (`2.9%`)
- `davis17`: `60 × 12 = 720` (`1.9%`)
- `autolabel_unified`: `352 × 2 = 704` (`1.8%`)
- `autolabel_video`: `541 × 1 = 541` (`1.4%`)

### C. Two-Way Zero-Leakage Firewall Audit (Verified 0 Hits Across All 5 Val Sets)
- **Firewall Exclusions Applied Automatically**:
  - Excluded **`21`** `train_v2` train clips overlapping `val_mose_dev.json` + **`2`** overlapping `val_internal`.
  - Excluded **`7`** `val_internal` clips overlapping Phase 1 `train_edge_vos` (`train_clips.json`).
  - Excluded **`15`** train + **`2`** val clips with `< 2` positive mask frames (`no_multiframe_pos_masks`).
- **Independent Forensic Audit (ALL-length `>=3` exact token match AND `>=7` substring scan)**:
  - `train_autolabel_v2` vs `val_davis17.json`: **`0`** hits (`22` `davis2017` clips are strictly DAVIS-17 train)
  - `train_autolabel_v2` vs `val_mose_dev.json`: **`0`** hits
  - `train_autolabel_v2` vs `val_ytvos19_dev.json`: **`0`** hits
  - `train_autolabel_v2` vs `val_autolabel.json`: **`0`** hits
  - `train_autolabel_v2` vs `val_autolabel_v2_full.json`: **`0`** hits
  - `val_autolabel_v2_full` vs Phase 1 `train_distill_clips.json`: **`0`** hits
  - *(Informational: 227 train-only clips overlap between `train_autolabel_v2` and Phase 1 `train_distill_clips`, e.g., DAVIS-17 train & MOSE train clips with richer auto-labels — zero val overlap.)*

### D. Measured Multi-Worker TAR+RLE DataLoader Throughput (`loki`, `train_distill_v2_clips.json`, `bs=4, T=8, 384×640, K=3`)
- **`4 spawn workers`**: **`25.5 clips/s` (`204.3 frames/s`)** (`avg_objs=2.19`, `avg_fg=12.1%`, `avg_void=0.06%`, all 7 datasets mixed in one batch) — **faster than Phase 1 loose files (`24.0 clips/s`)**!
- **`4 fork workers`**: **`24.9 clips/s` (`199.0 frames/s`)**.
- **`8 spawn workers`**: **`46.9 clips/s` (`375.3 frames/s`)** (nearly linear 2× scaling!).

---

## 4. Owned Code & Automated Test Suite (`/home/catid/distill_vos/src/data/`)

- [__init__.py](file:///home/catid/distill_vos/src/data/__init__.py): unified exports (`VOSTrainClipDataset`, `VOSValVideoDataset`, `DEFAULT_DISTILL_DATASET_WEIGHTS`, `build_train_dataloader`, `decode_coco_rle`, `encode_coco_rle`, `decode_coco_rle_roi`, `PreadFilePool`, `load_tar_clip_rgb_and_masks`, `vos_worker_init_fn`).
- [vos_dataset.py](file:///home/catid/distill_vos/src/data/vos_dataset.py): multi-root video-native `VOSTrainClipDataset` (`clip_len >= 2`) & `VOSValVideoDataset`, seamlessly supporting both `storage: "files"` and `storage: "ustar_tar"` (`train_v2` + `exp_4k_v1`), plus tiny-object prompt guard (`copy=True` buffer-safe).
- [tar_vos_reader.py](file:///home/catid/distill_vos/src/data/tar_vos_reader.py): zero-extraction `os.pread` TAR+JSONL+RLE reader & Scheme D1 4K context-mask projector.
- [rle.py](file:///home/catid/distill_vos/src/data/rle.py): zero-dependency exact COCO RLE encoder/decoder + `decode_coco_rle_roi`.
- [build_autolabel_manifests.py](file:///home/catid/distill_vos/src/data/build_autolabel_manifests.py): Phase 1 round-2 converter & full pixel verifier.
- [build_trainv2_manifests.py](file:///home/catid/distill_vos/src/data/build_trainv2_manifests.py): Phase 2 parallel `.jsonl`/`.idx.npy` scanner, two-way leakage firewall, `--sample-verify` decoder, and `--swap-stage` media-preserving atomic release promoter.
- [check_autolabel_updates.py](file:///home/catid/distill_vos/src/data/check_autolabel_updates.py): hourly dual-branch (`main` + `datasets`) read-only update checker & topology-aware cluster syncer.
- [test_autolabel_data.py](file:///home/catid/distill_vos/src/data/test_autolabel_data.py): **100% pytest PASSED across all 5 v2-staged hosts** (`foureyes` `8/8`, `loki`/`work`/`acorn`/`cashew` `7/7` + 1 controller-only skip), covering RLE & ROI parity, painter's compositing, void-255 safety, mid-video entry, zero-extraction TAR+RLE & Scheme D1 4K with `spawn` workers, Phase 1 + Phase 2 production zero-leakage & real TAR decode across all 7 datasets, and offline update-checker resilience.

---

## 5. Multi-Host Staging Matrix (All 6 Cluster Hosts)

| Host | Free `/home` | Phase 1 (`2.7G` + 4 manifests) | Phase 2 (`71.18 GiB` TARs + 5 `*_v2*.json`, `dataset-2026.11.26.7`) | Phase 2 Sync Path & Timing | `pytest` |
|---|---:|---|---|---|---|
| **`foureyes`** | **`92.07 GiB`** *(strictly `>= 75 GiB` floor!)* | **`PASS` (`4/4` SHA256)** | **`READY` (`5/5` SHA256)** | `loki -> foureyes` 10 GbE (`69.1s` initial, `6.7s` `.7` delta) | **`8/8 PASS` (`15.9s`)** |
| **`loki`** | **`8.7 TiB`** | **`PASS` (`4/4` SHA256)** | **`READY` (`5/5` SHA256, primary)** | Direct GitHub LFS pull + `restore.py` (`137G` repo + `72G` restored) | **`7/7 PASS` (`14.4s`)** |
| **`work`** | **`4.2 TiB`** | **`PASS` (`4/4` SHA256)** | **`READY` (`5/5` SHA256)** | `foureyes -> work` 2.5 GbE (`262.3s` initial, `4.9s` `.7` delta) | **`7/7 PASS` (`15.6s`)** |
| **`acorn`** | **`3.0 TiB`** | **`PASS` (`4/4` SHA256)** | **`READY` (`5/5` SHA256)** | Direct GitHub LFS pull + `restore.py` + `-az` manifests (`3.1s` `.7` delta) | **`7/7 PASS` (`18.5s`)** |
| **`cashew`** | **`3.1 TiB`** | **`PASS` (`4/4` SHA256)** | **`READY` (`5/5` SHA256)** | `acorn -> cashew` 444 MB/s–1 GB/s LAN (`72.6s` initial, `7.0s` `.7` delta) | **`7/7 PASS` (`18.4s`)** |
| **`ripper`** | **`1.7 TiB`** | **`PASS` (`4/4` SHA256)** | **Background sync active (`100 Mbps`, ~100 min)** | Detached `systemd --user` `autolabel-v2-ripper-sync.service` (`flock`, manifests pushed LAST + SHA256 check; log: `/home/catid/distill_vos_env/logs/v2_sync_ripper.log`) | Phase 1 `PASS` |

- `orchestrator/launch_distill.py verify --check-autolabel`: **6/6 PASS** (`foureyes`, `loki`, `work`, `ripper`, `acorn`, `cashew`).

---

## 6. Hourly Dual-Branch Read-Only Update Checker (`check_autolabel_updates.py`)

Installed in `catid`'s user crontab on `foureyes` (hourly cadence per `#177`):
```cron
0 * * * * TMPDIR=/home/catid/distill_vos_env/tmp /home/catid/multidim_env/venv/bin/python /home/catid/distill_vos/src/data/check_autolabel_updates.py --once >> /home/catid/distill_vos_env/logs/autolabel_update_cron.log 2>&1
```

Verified live end-to-end (automatically handled both `15:00Z` cron `CODE_ONLY_PULL` on `main` AND live `.6 → .7` `origin/datasets` upgrade across all 5 fast hosts in 21s of cluster sync!):
- **Strictly read-only on all 3 git clones**: refuses to pull if `git status --porcelain` is non-empty; uses `PYTHONDONTWRITEBYTECODE=1 python -B` so zero `__pycache__` ever lands inside a repo.
- **Auto-discovers live tmux `SSH_AUTH_SOCK`**: exits `0` cleanly (`AGENT_OFFLINE`) if laptop agent is offline without touching `/tmp/ssh-*` or `/tmp/tmux-*`.
- **Zero-churn media reuse (`atomic_swap_release`)**: when a new `dataset-YYYY.MM.DD.N` release keeps the same `media_sha256` and identical TAR shard sizes, replaces only annotations/metadata/companions while preserving TAR mtimes — cutting cluster-wide delta propagation from minutes to **~21 seconds**!
- **Disk- & contention-safe**: enforces `>= 75 GiB` free on `foureyes` (`FOUREYES_MIN_FREE_BYTES`), uses non-destructive `rsync -a --delay-updates` (NO `--delete`), and coordinates with `sync_v2_ripper.lock` so background 100 Mbps `ripper` syncs never contend with hourly checks.

### Reproducible Commands
```bash
# Run full 8-test suite (unit + Phase 1 + Phase 2 zero-leakage & real TAR+RLE decode)
TMPDIR=/home/catid/distill_vos_env/tmp PYTHONPATH=/home/catid/distill_vos \
  /home/catid/multidim_env/venv/bin/pytest -v /home/catid/distill_vos/src/data/test_autolabel_data.py

# Run one hourly dual-branch check (dry-run or live)
TMPDIR=/home/catid/distill_vos_env/tmp PYTHONPATH=/home/catid/distill_vos \
  /home/catid/multidim_env/venv/bin/python /home/catid/distill_vos/src/data/check_autolabel_updates.py --once --dry-run

# Check background ripper v2 sync status (100 Mbps)
systemctl --user status autolabel-v2-ripper-sync --no-pager
tail -n 20 /home/catid/distill_vos_env/logs/v2_sync_ripper.log

# Re-verify all 6 cluster hosts via orchestrator
TMPDIR=/home/catid/distill_vos_env/tmp /home/catid/multidim_env/venv/bin/python \
  /home/catid/distill_vos/orchestrator/launch_distill.py verify --check-autolabel
```
