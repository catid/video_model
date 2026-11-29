# 8× NVIDIA B300 (`sm_103`) ~400M 100%-From-Scratch VOS Campaign (`b300_400m_scratch`)

This folder contains the complete, self-contained **100%-from-scratch ~400M Video Object Segmentation (sVOS)** training codebase, Blackwell Triton/MXFP8 kernels, custom second-order & spectral optimizers, unit test suites, research specifications, and lightweight campaign summaries developed on **8× NVIDIA B300 SXM6 AC (`sm_103`, `268.6 GiB` HBM3e, `NCCL_NVLS_ENABLE=0`)**.

> **Compliance Lock:** **100% from-scratch.** Strictly zero external pretrained weights or teachers (no SAM 2.1, no DINOv2/DINOv3, no ImageNet backbones) and strictly video-disjoint frozen validation splits (`val_videos.json` = 598 clips across DAVIS17 / SA-V / LVOS_v2; `custom_val_videos.json` = 1,285 clips across 26 domains).

## Headline Campaign Progression (`<= 600.0 s` Active Training Wall-Clock, 8× B300)

| Generation | Champion Config | Primary EMA `J&F` | `Occ@0.50` | `BestOcc / HMM-Bayes` | Custom Macro (`Micro`) | Key Leap |
|---|---|---:|---:|---:|---:|---|
| Gen 1 | `iso_bal_1408_1to3_fnone` + `normuon` | `40.06%` | — | — | — | First 8-GPU 400M HyenaND+FA3D baseline |
| Gen 3C | `delta_g16_v15` / `iso_1792` + `hyb_norokls_normuon` | `46.84%` | `47.50%` | — | — | `VOSLoss v2` (OHEM+Lovasz+Tversky), WSD `sqrt`, `HybOpt` |
| Gen 4C | `corr4d_1792_l12_1to3_2d1d` + `hyb_norokls_normuon_v2` | `50.25%` | `51.02%` | — | `72.8%` | `CorrHyena-4D` dense correlation + `MXFP8` + `ProgRes 384→512` |
| Gen 5C | `corr4d_v2_2048_l8_1to3` (`nos8`) + `hyb_norokls_normuon_v2` | `52.41%` | `52.80%` | `54.03%@0.85` | `75.46%` (`77.40%` µ) | Wide `d=2048×8`, `R5**` (`bd_tversky`, `corr_aux`, `occ_aug_v2`), BF16 Sobel |
| **Gen 6C (Live)** | **`corrgdn2_v2_2048_l8` (`2H:2G:4A`) + `hyb_norokls_normuon_v2`** | **`52.46%`** | **`53.03%`** | **`54.06%` (`HMM-Bayes@0.75`)** | `75.22%` (`76.90%` µ; `78.42%` µ peak) | Linear-time `FrameChunkGatedDeltaNet2` + `R6*` + Forward-Backward `HMM-Bayes` (`-0.24 pp` Custom tax!) |

See [`TRANSFER_BRIEF.md`](TRANSFER_BRIEF.md) for a curated transfer guide of every drop-in kernel, optimizer, architecture, recipe, and inference breakthrough.

## Directory Layout

- `src/second_opt/vos/`: Core VOS architectures (`models.py`), Blackwell Triton kernels (`corr_kernels.py`, `gdn2.py`, `hyena_nd.py`, `attention_3d.py`, `fp8_linear.py`), data pipeline (`data.py`), losses & evaluators (`metrics.py`), and 8-GPU DDP harness (`train_vos.py`).
- `src/second_opt/optimizers/`: Spectral & second-order optimizers (`okls.py`, `muon.py`, `common.py`, `__init__.py`) including `hyb_norokls_normuon_v2/v3`, `normuon_v3` (`Turbo-AOL PE-6`), `SuperBkt+CG`, zero-buffer `MARS-α`, and dual-width `mup_okls_anchored`.
- `scripts/`: Study runner with two-stage `384²→512²` iso-time calibration (`run_vos_study.py`), plotting/leaderboard generator (`plot_vos_results.py`), and leak-checked dataset sync (`sync_vos_dataset.py`).
- `tests/`: Comprehensive CPU & GPU unit tests (`603+` tests across models, kernels, optimizers, data/metrics, recipe, and study harness).
- `docs/`: Full engineering specs, kernel/optimizer derivations, Gen 6C speedup analyses, and Gen 7 blueprints (`docs/gen7_implementation_blueprint.md`).
- `results_vos/`: Master leaderboard (`vos_leaderboard.md`), experiment specs (`specs/*.json`), lightweight generation summaries (`*_summary.json`), and campaign figures (`figures/*.png`).

## Quick Reproduction (8× B300)

```bash
# 1. Install environment with uv
uv sync

# 2. Run CPU-only unit tests (recipe, metrics, data, scripts)
CUDA_VISIBLE_DEVICES="" uv run pytest -q tests/test_vos_recipe.py tests/test_vos_data_and_metrics.py tests/test_vos_scripts.py

# 3. Launch a 600s 8-GPU study from any spec in results_vos/specs/
NCCL_NVLS_ENABLE=0 uv run python scripts/run_vos_study.py \
  --phase custom \
  --spec-file results_vos/specs/gen6c_full_wave1.json \
  --manifest /path/to/train_manifest_v4.json \
  --val-manifest /path/to/val_videos.json \
  --output-dir results_vos/gen6c_full \
  --nproc 8
```

> **B300 Note:** Always set `NCCL_NVLS_ENABLE=0` on 8× B300 (`sm_103`) to prevent NVLS multicast stalls during DDP all-reduce.
