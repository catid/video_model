# Local VOS Data & Runtime Staging Manifest (`gemini1`)

Staged read-only from `walnut.stratabaremetal.com:/home/catid/second/data/` into RAM-backed `tmpfs` (`/dev/shm/gb300_vos`) so Track 1 (`gb300_speedup_lab/`) runs with zero disk writes to `/`, `/home`, or `/models` and zero mutations to `walnut`.

## 1. Runtime Environment & GPU Lock

- **Environment script**: `/home/catid/video_model/gb300_speedup_lab/infra/env.sh`
  - `CUDA_DEVICE_ORDER=PCI_BUS_ID`, `CUDA_VISIBLE_DEVICES=1` (`NVIDIA GB300`, `sm_103`, `256 GB` HBM3e)
  - `NCCL_NVLS_ENABLE=0`
  - `GB300_PYTHON=/home/catid/exp4k_stage/venv/bin/python` (`Python 3.13.15`, `torch 2.15.0+cu132`, `cuDNN 92600`, `triton 3.9.0`, `numpy 2.5.4`, `pytest 9.2.0`)
  - Overlay deps in `/dev/shm/gb300_pydeps` (`344 MiB`): `einops 0.8.2`, `scipy 1.18.1`, `matplotlib 3.11.2` (100% parity with `walnut:/home/catid/second/.venv`; duplicate `numpy`/`PIL` pruned so venv originals stay authoritative)
  - Caches & scratch in `/dev/shm/gb300_cache/{inductor,triton,tmp,xdg}`
  - `GB300_VOS_DATA=/dev/shm/gb300_vos`
  - `GB300_GPU_LOCK=/tmp/gb300_gpu1.lock`
- **Exclusive GPU + OOM wrapper**: `/home/catid/video_model/gb300_speedup_lab/infra/gpu_lock.sh`
  - Acquires `flock /tmp/gb300_gpu1.lock` and executes under `/home/catid/hnet/video/safe_run_guarded.sh` (`MemoryMax=160G`, `MemoryHigh=128G`, `MemorySwapMax=0`, `oom_score_adj=500`).

```bash
source /home/catid/video_model/gb300_speedup_lab/infra/env.sh
/home/catid/video_model/gb300_speedup_lab/infra/gpu_lock.sh "$GB300_PYTHON" -m pytest -q ...
```

## 2. Manifests (`/dev/shm/gb300_vos/manifests/`)

### Untouched Upstream Manifests (Exact `walnut` SHA-256 Match)

Use these with `--cache-root /dev/shm/gb300_vos/vos_cache` (for `val_videos.json` and `custom_val_videos.json`, `--verify-val-sha256` passes against their co-located `.sha256` lockfiles).

| File | SHA-256 | Clips | Shards | Datasets | Local Shards Present |
|---|---|---:|---:|---:|---|
| `train_manifest_v4.json` | `239929c1ee9b16f5e6e4b56e4dacefb3a465f8d4a2271001ac689b1e7dcbed1b` | 47,310 | 206 | 34 | Reference only (14-shard subset staged; see below) |
| `val_videos.json` (+ `.sha256`) | `4484cfb5c484cb173c9b7840796fd00e54279fd64db413846bef38d535ab4f06` | 598 | 16 | 3 (`sav`, `lvos_v2`, `davis2017`) | **100% staged** (`val_frozen/`) |
| `custom_val_videos.json` (+ `.sha256`) | `239345defbce43048a461b07e83141c478b43c6838807382dae05ae09b93ba37` | 1,285 | 11 | 26 (`train_v2_val_internal`) | **100% staged** (`custom_val_frozen/`) |

### Local-Path Manifests (`cache_root = "/dev/shm/gb300_vos/vos_cache"`)

These work out-of-the-box with `VOSMemmapDataset(path)` without overriding `cache_root`.

| File | SHA-256 | Clips | Shards | Datasets | Notes |
|---|---|---:|---:|---:|---|
| `train_manifest_v4_local_subset.json` | `7ec4a598015f595c404bb2f8dfd3c41437a899be4806552458d2e53b643e09dd` | 2,750 | 14 | 21 | Representative subset covering all 5 `train_v4` releases (`exp_4k_v1`, `synth_flight`, `synth_tabletop`, `synth_prototype_100_steered`, `train_v2`) |
| `val_videos_local.json` | `1bb44d67d8b2449586d87d064f74d2ff6e573f7281efc311df2b9b4d4b7770f2` | 598 | 16 | 3 | Local-path copy of frozen `val_videos.json` |
| `custom_val_videos_local.json` | `47d769b73583eeb5182a791d87f788ceeb5f674e7d4ec82378d9e92367609704` | 1,285 | 11 | 26 | Local-path copy of frozen `custom_val_videos.json` |

## 3. Staged Memmap Shards (`/dev/shm/gb300_vos/vos_cache/`)

All shards use format `v1`, `T=8`, `H=512`, `W=512`, `rgb_layout="THWC"`, `mask_bitorder="little"`.

| Subdirectory | Shards | Staged Shard List | Files | Clips | Exact Size (Bytes) | Size (GiB) |
|---|---:|---|---:|---:|---:|---:|
| `val_frozen/` | 16 | `shard_0000..shard_0015` (full) | 96 | 598 | 3,919,357,535 | 3.650 |
| `custom_val_frozen/` | 11 | `shard_0000..shard_0010` (full) | 76 | 1,285 | 8,711,818,187 | 8.114 |
| `train_v2_delta/` | 3 | `shard_0000` (`exp_4k_v1`, 47), `shard_0018` (`synth_flight`, 18), `shard_0019` (`synth_tabletop`, 36) | 19 | 101 | 673,508,811 | 0.627 |
| `train_v3_delta/` | 1 | `shard_0000` (`synth_prototype_100_steered`, 94) | 6 | 94 | 616,101,148 | 0.574 |
| `train_v4_delta/` | 10 | `shard_0000..shard_0009` (`train_v2`, 2,555) | 70 | 2,555 | 17,408,348,719 | 16.213 |
| **Total `vos_cache/`** | **41** | **All 5 train releases + 100% val + 100% custom_val** | **267** | **4,633** | **31,329,134,400** | **29.178** |

- **`/dev/shm` footprint**: `30 GiB / 248 GiB` (`13%` used, `218 GiB` free — includes `29.178 GiB` memmaps + `344 MiB` Python overlay + compiler caches).
- **Volatility note**: `/dev/shm` is RAM-backed `tmpfs` (does not survive host reboot, though `gemini1` has no reboot planned). Full `train_manifest_v4.json` (`298.848 GiB`, 206 shards) remains on `walnut.stratabaremetal.com:/home/catid/second/data/vos_cache`.

## 4. Verified End-to-End Smoke Tests

Passed on `gemini1` GPU 1 (`NVIDIA GB300`, `sm_103`) via `gpu_lock.sh`:
1. Exact SHA-256 verification on `train_manifest_v4.json`, `val_videos.json` (`verify_manifest_sha256`), and `custom_val_videos.json` (`verify_manifest_sha256`).
2. `VOSMemmapDataset` open + random clip mmap read (`(8, 512, 512, 3)` uint8) across all 3 splits (`train_subset_local`, `val_local` & `val_videos.json + cache_root`, `custom_val_local` & `custom_val_videos.json + cache_root`).
3. Real GPU batch (`B=4, T=8, 512x512`, `torch.bfloat16`, CUDA):
   - `DistributedVOSLoader(..., dataset_sampling_weights="v4_balanced_hard") + AsyncVOSBatchPrefetcher(training=True, augment=True)` -> `frames=(4, 8, 3, 512, 512) bf16`, `prompt=(4, 1, 512, 512)`, `target_fg_px=137,439`, `valid=27/32`, `ignore=yes`, all finite.
   - `FixedVOSValidationLoader` on `val_videos_local.json` -> `frames=(4, 8, 3, 512, 512) bf16`, `target_fg_px=618,254`, `valid=32/32`, all finite.
   - `FixedVOSValidationLoader` on `custom_val_videos_local.json` -> `frames=(4, 8, 3, 512, 512) bf16`, `target_fg_px=348,559`, `valid=32/32`, all finite.
