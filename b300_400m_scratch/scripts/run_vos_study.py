#!/usr/bin/env python3
"""8-GPU B300 orchestrator for the ~400M Hybrid HyenaND+FA VOS architecture x optimizer campaign.

All outputs are strictly isolated under `/home/catid/second/results_vos/` (never touching
`results/` or `results_d4096/`). Aligns 1:1 with `second_opt.vos.train_vos` CLI flags and
enforces pinned versioned train manifests (`train_manifest_vN.json`) + immutable SHA-256
verified frozen validation (`val_videos.json`).

Phases:
  - `--phase bench_shapes`:
      Profile micro-batch sizes & `--compile` per ~400M shape -> `results_vos/shape_perf_profiles.json`.
  - `--phase gen1_arch`:
      `120 s` step-calibrated screen across all 4 VOS families (`IsoHyena-FPN`, `PyraHyena-UNETR`,
      `StreamHyena-Mem`, `HyenaEoMT`), HyenaND:FA ratio & placement ladder, width/depth, and
      SwiGLU vs ReLU² -> `results_vos/gen1_arch_summary.json`.
  - `--phase gen2_tune`:
      `90–120 s` per-shape LR / `aux_lr` / WD / secondary knob sweeps across all 7 optimizers
      (`adamw`, `muon`, `normuon`, `okls_fast`, `okls_cans`, `shampoo_fast`, `kfac_fast`)
      -> `results_vos/tuned_hparams.json`.
  - `--phase gen2_full`:
      Strict `<= 600.0 s` step-calibrated full showdown (Raw + Multi-Decay EMA frozen-val J&F)
      -> `results_vos/gen2_full_summary.json`.
  - `--phase custom --spec-file <json>`:
      Arbitrary Gen 3+ continuous experiment specifications with automatic calibration & resume.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import resource
import shlex
import signal
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from second_opt.vos.data import compute_file_sha256, verify_manifest_sha256  # noqa: E402

DEFAULT_TORCHRUN = Path(sys.executable).parent / "torchrun"
DEFAULT_RESULTS_DIR = REPO_ROOT / "results_vos"
DEFAULT_TRAIN_MANIFEST = REPO_ROOT / "data" / "manifests" / "latest_train_manifest.json"
DEFAULT_VAL_MANIFEST = REPO_ROOT / "data" / "manifests" / "val_videos.json"

DEFAULT_FULL_BUDGET_S = 600.0
DEFAULT_GEN1_BUDGET_S = 120.0
DEFAULT_TUNE_BUDGET_S = 105.0
DEFAULT_EMA_DECAYS_SCREEN = "0.97,0.985,0.99,0.995"
DEFAULT_EMA_DECAYS_FULL = "0.98,0.99,0.995,0.997"
CALIB_PROBE_STEPS = 25
CALIB_STAGE1_PROBE_STEPS = 12
CALIB_STAGE1_WARMUP_TIMING_STEPS = 4
PROG_RES_SWITCH_OVERHEAD_S = 2.5
BENCH_PROBE_STEPS = 25
DEFAULT_SAFETY_MARGIN = 1.015  # Guards against +1-1.5% thermal steady-state drift over 600s!
MAX_EAGER_WARMUP_OVERHEAD_S = 12.0  # Caps one-time cold Triton JIT spikes on short `--no-compile` screens
MAX_EAGER_WARMUP_OVERHEAD_FULL_S = 70.0  # Full 600s runs deduct cold s1..10 JIT+CG capture so wall <= 600.0s!
COLD_JIT_PROG_RES_EXTRA_OVERHEAD_S = 3.0  # Extra 384->512 second-stage JIT cushion on full-budget cold runs
MAX_COMPILE_WARMUP_OVERHEAD_S = 45.0  # Caps warmup overhead on `--compile` probes

ALL_OPTIMIZERS: tuple[str, ...] = (
    "adamw",
    "muon",
    "normuon",
    "okls_fast",
    "okls_cans",
    "shampoo_fast",
    "kfac_fast",
)

# 6 new Gen 3 optimizers from `#314` (registered in `second_opt.optimizers`)
GEN3_OPTIMIZERS: tuple[str, ...] = (
    "nor_okls",
    "hyb_norokls_normuon",
    "normuon_v2",
    "nor_shampoo",
    "sqrt_kfac",
    "nor_sqrt_kfac",
)

# 3 new Gen 4 optimizers from `#365` / `#367` (registered in `second_opt.optimizers`)
GEN4_OPTIMIZERS: tuple[str, ...] = (
    "normuon_v25",
    "hyb_norokls_normuon_v2",
    "psgd_kron",
)

# 3 new Gen 6 optimizers from `#482` / `#496` (registered in `second_opt.optimizers`)
GEN6_OPTIMIZERS: tuple[str, ...] = (
    "hyb_norokls_normuon_v3",
    "hyb_norokls_v3_1s",
    "normuon_v3",
)

ALL_SUPPORTED_OPTIMIZERS: tuple[str, ...] = (
    ALL_OPTIMIZERS + GEN3_OPTIMIZERS + GEN4_OPTIMIZERS + GEN6_OPTIMIZERS
)

# All 14 Gen 1 ~400M presets aligned 1:1 with `src/second_opt/vos/models.py::VOS_PRESETS`
GEN1_ARCH_PRESETS: list[dict[str, Any]] = [
    {"preset": "iso_bal_1408_3to1", "family": "iso_fpn", "tag": "iso_3to1", "default_bs": 4},
    {"preset": "pyra_hhaa", "family": "pyra_unetr", "tag": "pyra_hhaa", "default_bs": 4},
    {"preset": "pyra_12h4a", "family": "pyra_unetr", "tag": "pyra_12h4a", "default_bs": 4},
    {"preset": "stream_mem", "family": "stream_mem", "tag": "stream_mem", "default_bs": 4},
    {"preset": "hyena_eomt", "family": "hyena_eomt", "tag": "hyena_eomt", "default_bs": 4},
    {"preset": "iso_bal_1408_1to1", "family": "iso_fpn", "tag": "iso_1to1", "default_bs": 4},
    {"preset": "iso_bal_1408_7to1", "family": "iso_fpn", "tag": "iso_7to1", "default_bs": 4},
    {"preset": "iso_bal_1408_5to1", "family": "iso_fpn", "tag": "iso_5to1", "default_bs": 4},
    {"preset": "iso_bal_1408_hhaa", "family": "iso_fpn", "tag": "iso_hhaa", "default_bs": 4},
    {"preset": "iso_bal_1408_all_hyena", "family": "iso_fpn", "tag": "iso_all_hyena", "default_bs": 4},
    {"preset": "iso_bal_1408_all_fa", "family": "iso_fpn", "tag": "iso_all_fa", "default_bs": 4},
    {"preset": "iso_nd_1024_l24", "family": "iso_fpn", "tag": "iso_nd_1024", "default_bs": 4},
    {"preset": "iso_ws_2048_l8", "family": "iso_fpn", "tag": "iso_ws_2048", "default_bs": 4},
    {"preset": "iso_bal_1408_relu2", "family": "iso_fpn", "tag": "iso_relu2", "default_bs": 4},
]

# 9 Gen 1B ("Compose the Winners") ~400M presets aligned 1:1 with `src/second_opt/vos/models.py::VOS_PRESETS`
GEN1B_COMPOSE_PRESETS: list[dict[str, Any]] = [
    {"preset": "iso_bal_1408_1to1_fnone", "family": "iso_fpn", "tag": "iso_1to1_fnone", "default_bs": 4},
    {"preset": "iso_bal_1408_1to1_relu2_fnone", "family": "iso_fpn", "tag": "iso_1to1_relu2_fnone", "default_bs": 4},
    {"preset": "iso_bal_1408_1to3_fnone", "family": "iso_fpn", "tag": "iso_1to3_fnone", "default_bs": 4},
    {"preset": "iso_ws_2048_1to1_fnone", "family": "iso_fpn", "tag": "iso_ws2048_1to1_fnone", "default_bs": 4},
    {"preset": "iso_ws_2048_1to1_swiglu_fnone", "family": "iso_fpn", "tag": "iso_ws2048_1to1_swiglu", "default_bs": 4},
    {"preset": "iso_mid_1792_l12_1to1_fnone", "family": "iso_fpn", "tag": "iso_mid1792_1to1", "default_bs": 4},
    {"preset": "iso_ws_2048_1to3_fnone", "family": "iso_fpn", "tag": "iso_ws2048_1to3_fnone", "default_bs": 4},
    {"preset": "iso_mid_1792_l12_1to3_fnone", "family": "iso_fpn", "tag": "iso_mid1792_1to3_fnone", "default_bs": 4},
    {"preset": "pyra_1to1_interleaved", "family": "pyra_unetr", "tag": "pyra_1to1", "default_bs": 4},
]

# 22 Gen 3 ~400M presets (6 Factorized 2D+1D/NoPE/S4-ConvUp IsoHyena + 9 DeltaGridHyena v1 + 7 DeltaGridHyena v1.5)
GEN3_ARCH_PRESETS: list[dict[str, Any]] = [
    {"preset": "iso_mid_1792_l12_1to3_nope_fnone", "family": "iso_fpn", "tag": "iso_1to3_nope", "default_bs": 4},
    {"preset": "iso_mid_1792_l12_1to3_tnope_fnone", "family": "iso_fpn", "tag": "iso_1to3_tnope", "default_bs": 4},
    {"preset": "iso_mid_1792_l12_1to3_2d1d_fnone", "family": "iso_fpn", "tag": "iso_1to3_2d1d", "default_bs": 4},
    {"preset": "iso_mid_1792_l12_3to1_2d1d_nope_fnone", "family": "iso_fpn", "tag": "iso_3to1_2d1d_nope", "default_bs": 4},
    {"preset": "iso_mid_1792_l12_1to1_2d1d_tnope_fnone", "family": "iso_fpn", "tag": "iso_1to1_2d1d_tnope", "default_bs": 4},
    {"preset": "iso_mid_1792_l12_1to3_2d1d_s4convup_fnone", "family": "iso_fpn", "tag": "iso_1to3_2d1d_s4convup", "default_bs": 4},
    {"preset": "delta_g16_1792_1to3_fnone", "family": "delta_grid", "tag": "delta_g16_1to3", "default_bs": 4},
    {"preset": "delta_g16_1792_1to3_gated_fnone", "family": "delta_grid", "tag": "delta_g16_1to3_gated", "default_bs": 4},
    {"preset": "delta_g16_1792_1to3_nope_fnone", "family": "delta_grid", "tag": "delta_g16_1to3_nope", "default_bs": 4},
    {"preset": "delta_g16_1792_3to1_fnone", "family": "delta_grid", "tag": "delta_g16_3to1", "default_bs": 4},
    {"preset": "delta_g16_1792_3to1_2d1d_nope_fnone", "family": "delta_grid", "tag": "delta_g16_3to1_2d1d_nope", "default_bs": 4},
    {"preset": "delta_g16_1792_1to1_fnone", "family": "delta_grid", "tag": "delta_g16_1to1", "default_bs": 4},
    {"preset": "delta_g16_2048_1to3_fnone", "family": "delta_grid", "tag": "delta_g16_2048_1to3", "default_bs": 4},
    {"preset": "delta_g8_1792_1to3_fnone", "family": "delta_grid", "tag": "delta_g8_1to3", "default_bs": 4},
    {"preset": "delta_g8_1792_3to1_fnone", "family": "delta_grid", "tag": "delta_g8_3to1", "default_bs": 4},
    {"preset": "delta_g16_v15_1792_1to1_2d1d", "family": "delta_grid", "tag": "delta_g16_v15_1to1", "default_bs": 4},
    {"preset": "delta_g16_v15_1792_1to1_cumsum", "family": "delta_grid", "tag": "delta_g16_v15_1to1_cumsum", "default_bs": 4},
    {"preset": "delta_g16_v15_1792_1to1_nocarry", "family": "delta_grid", "tag": "delta_g16_v15_1to1_nocarry", "default_bs": 4},
    {"preset": "delta_g16_v15_1792_3to1_2d1d", "family": "delta_grid", "tag": "delta_g16_v15_3to1", "default_bs": 4},
    {"preset": "delta_g16_v15_1792_1to3_2d1d", "family": "delta_grid", "tag": "delta_g16_v15_1to3", "default_bs": 4},
    {"preset": "delta_g16_v15_2048_1to1_2d1d", "family": "delta_grid", "tag": "delta_g16_v15_2048_1to1", "default_bs": 4},
    {"preset": "delta_g8_v15_1792_1to1_2d1d", "family": "delta_grid", "tag": "delta_g8_v15_1to1", "default_bs": 4},
]

# 8 Gen 4 ~400M presets (`#342` / `#362`: HymbaVOS-Parallel, DualScale-HyenaFA, CorrHyena-4D, DeltaGrid v2)
GEN4_ARCH_PRESETS: list[dict[str, Any]] = [
    {"preset": "hymba_1792_l12_cla2_tnope", "family": "hymba_parallel", "tag": "hymba_1792_l12", "default_bs": 4},
    {"preset": "hymba_ws_2048_l8_cla2_tnope", "family": "hymba_parallel", "tag": "hymba_ws_2048_l8", "default_bs": 4},
    {"preset": "dualscale_64h512_16a1792_l12", "family": "dual_scale", "tag": "dualscale_1792_l12", "default_bs": 4},
    {"preset": "dualscale_64h512_16a2048_l8", "family": "dual_scale", "tag": "dualscale_2048_l8", "default_bs": 4},
    {"preset": "corr4d_1792_l12_1to3_2d1d", "family": "corr_4d", "tag": "corr4d_1792_1to3", "default_bs": 4},
    {"preset": "corr4d_1792_l12_1to1_2d1d", "family": "corr_4d", "tag": "corr4d_1792_1to1", "default_bs": 4},
    {"preset": "delta_v2_g16_1792_l12_1to3", "family": "delta_grid_v2", "tag": "delta_v2_1792_l12", "default_bs": 4},
    {"preset": "delta_v2_g16_2048_l8_1to3", "family": "delta_grid_v2", "tag": "delta_v2_2048_l8", "default_bs": 4},
]

# 6 Gen 5 ~400M presets (`#411` / `#430` / `#431`: CorrHyena-4D v2, CorrHymba-4D, CorrDeltaGrid v3)
GEN5_ARCH_PRESETS: list[dict[str, Any]] = [
    {"preset": "corr4d_v2_1792_l12_1to3", "family": "corr_4d_v2", "tag": "corr4d_v2_1792_1to3", "default_bs": 4},
    {"preset": "corr4d_v2_2048_l8_1to3", "family": "corr_4d_v2", "tag": "corr4d_v2_2048_1to3", "default_bs": 4},
    {"preset": "corr4d_v2_2048_l8_1to1", "family": "corr_4d_v2", "tag": "corr4d_v2_2048_1to1", "default_bs": 4},
    {"preset": "corr4d_v2_2048_l8_1to3_mhc2", "family": "corr_4d_v2", "tag": "corr4d_v2_2048_mhc2", "default_bs": 4},
    {"preset": "corrhymba_2048_l8_cla2", "family": "corr_hymba_4d", "tag": "corrhymba_2048_l8", "default_bs": 4},
    {"preset": "corrdelta_v3_2048_l8_1to3", "family": "corr_delta_v3", "tag": "corrdelta_v3_2048_l8", "default_bs": 4},
]

# 17 Gen 6/6E ~400M presets (`#481`..`#651`: CorrHyena-4D v3, CorrGDN2 v2/v3, 3:1 GDN2:FA, AsymKV+MFBank, GDN2-M3, 2-Tap, CorrDeltaGrid v4)
GEN6_ARCH_PRESETS: list[dict[str, Any]] = [
    {"preset": "corr4d_v3_2048_l8_1to3", "family": "corr_4d_v3", "tag": "corr4d_v3_2048_1to3", "default_bs": 4},
    {"preset": "corr4d_v3_2048_l8_roi", "family": "corr_4d_v3", "tag": "corr4d_v3_2048_roi", "default_bs": 4},
    {"preset": "corrgdn2_v2_2048_l8", "family": "corr_4d_v2", "tag": "corrgdn2_v2_2048_l8", "default_bs": 4},
    {"preset": "corrgdn2_v3_2048_l8", "family": "corr_gdn2_v3", "tag": "corrgdn2_v3_2048_l8", "default_bs": 4},
    {"preset": "corrdelta_v4_2048_l8_1to3", "family": "corr_delta_v4", "tag": "corrdelta_v4_2048_l8", "default_bs": 4},
    {"preset": "corrgdn2_3to1_v2_2048_l8", "family": "corr_4d_v2", "tag": "corrgdn2_3to1_v2", "default_bs": 4},
    {"preset": "corrgdn2_3to1_asym_v2_2048_l8", "family": "corr_4d_v2", "tag": "corrgdn2_3to1_asym", "default_bs": 4},
    {"preset": "corrgdn2_3to1_mfbank_2048_l8", "family": "corr_gdn2_v3", "tag": "corrgdn2_3to1_mfbank", "default_bs": 4},
    {"preset": "corrgdn2_3to1_mfbank_gn_2048_l8", "family": "corr_gdn2_v3", "tag": "corrgdn2_3to1_mfbank_gn", "default_bs": 4},
    {"preset": "corrgdn2_3to1_asym_gn_2048_l8", "family": "corr_4d_v2", "tag": "corrgdn2_3to1_asym_gn", "default_bs": 4},
    {"preset": "corrgdn2_m3_3to1_v2_2048_l8", "family": "corr_4d_v2", "tag": "corrgdn2_m3_3to1_v2", "default_bs": 4},
    {"preset": "corrgdn2_m3_3to1_mfbank_gn_2048_l8", "family": "corr_gdn2_v3", "tag": "corrgdn2_m3_3to1_mfbank", "default_bs": 4},
    {"preset": "corrgdn2_3to1_mfbank_2tap_2048_l8", "family": "corr_gdn2_v3", "tag": "corrgdn2_3to1_mfbank_2tap", "default_bs": 4},
    # Gen 6E 600s Mega-Showdown Super-Presets (`#651`)
    {"preset": "corrgdn2_3to1_asym_mfbank_gn_2048_l8", "family": "corr_gdn2_v3", "tag": "corrgdn2_3to1_asym_mfbank", "default_bs": 4},
    {"preset": "corrgdn2_m3_3to1_asym_mfbank_gn_2048_l8", "family": "corr_gdn2_v3", "tag": "corrgdn2_m3_3to1_asym_mfb", "default_bs": 4},
    {"preset": "corrgdn2_3to1_asym_mfbank_2tap_2048_l8", "family": "corr_gdn2_v3", "tag": "corrgdn2_3to1_asym_mfb_2t", "default_bs": 4},
    {"preset": "corrgdn2_m3_3to1_asym_2tap_2048_l8", "family": "corr_4d_v2", "tag": "corrgdn2_m3_3to1_asym_2t", "default_bs": 4},
]

# 7 Gen 7/7B ~400M presets (`#676`/`#700`: SPRINT-VOS, Decoder IterCorr-2Pass + DeVOS, PixelShuffle4x orig GN, PS4x+IC2, 2H:2G:4A PS4x)
GEN7_ARCH_PRESETS: list[dict[str, Any]] = [
    {"preset": "corrgdn2_sprint_3to1_mfbank_2tap_2048_l8", "family": "corr_gdn2_v3", "tag": "g7_sprint_3to1_2tap", "default_bs": 4},
    {"preset": "corrgdn2_sprint_2h2g4a_mfbank_2tap_2048_l8", "family": "corr_gdn2_v3", "tag": "g7_sprint_2h2g4a_2tap", "default_bs": 4},
    {"preset": "corrgdn2_3to1_asym_mfbank_2tap_ic2_2048_l8", "family": "corr_gdn2_v3", "tag": "g7_asym_2tap_ic2", "default_bs": 4},
    {"preset": "corrgdn2_sprint_3to1_mfbank_2tap_ic2_2048_l8", "family": "corr_gdn2_v3", "tag": "g7_sprint_2tap_ic2", "default_bs": 4},
    {"preset": "corrgdn2_3to1_asym_mfbank_ps4x_2048_l8", "family": "corr_gdn2_v3", "tag": "g7_asym_ps4x_gn", "default_bs": 4},
    {"preset": "corrgdn2_3to1_asym_mfbank_ps4x_ic2_2048_l8", "family": "corr_gdn2_v3", "tag": "g7b_asym_ps4x_ic2", "default_bs": 4},
    {"preset": "corrgdn2_2h2g4a_asym_mfbank_ps4x_2048_l8", "family": "corr_gdn2_v3", "tag": "g7b_2h2g4a_ps4x", "default_bs": 4},
]

# 7 Gen 8/8B ~400M presets (`#733`/`#771`: 2H:2G:4A PS4x+IC2, PtrBank, 2H:0G:6A, Y-128 CorrYaad-ETTT, L=12 D=1536, 2H:2G:4A 2-Tap, 2H:2G:4A 2-Tap+IC2)
GEN8_ARCH_PRESETS: list[dict[str, Any]] = [
    {"preset": "corrgdn2_2h2g4a_asym_mfbank_ps4x_ic2_2048_l8", "family": "corr_gdn2_v3", "tag": "g8_2h2g4a_ps4x_ic2", "default_bs": 4},
    {"preset": "corrgdn2_2h2g4a_asym_ptrbank_ps4x_2048_l8", "family": "corr_gdn2_v3", "tag": "g8_2h2g4a_ptrbank_ps4x", "default_bs": 4},
    {"preset": "corrgdn2_2h0g6a_asym_mfbank_ps4x_2048_l8", "family": "corr_gdn2_v3", "tag": "g8_2h0g6a_ps4x", "default_bs": 4},
    {"preset": "corryaad_2h2y4a_asym_mfbank_ps4x_2048_l8", "family": "corr_gdn2_v3", "tag": "g8_yaad_2h2y4a_ps4x", "default_bs": 4},
    {"preset": "corrgdn2_l12_1536_asym_mfbank_ps4x_2048", "family": "corr_gdn2_v3", "tag": "g8_l12_1536_ps4x", "default_bs": 4},
    {"preset": "corrgdn2_2h2g4a_asym_mfbank_2tap_2048_l8", "family": "corr_gdn2_v3", "tag": "g8_2h2g4a_2tap", "default_bs": 4},
    {"preset": "corrgdn2_2h2g4a_asym_mfbank_2tap_ic2_2048_l8", "family": "corr_gdn2_v3", "tag": "g8b_2h2g4a_2tap_ic2", "default_bs": 4},
]

# Gen 9A/9B official ~400M presets (Fast2Tap-v2, SlimB, Fast2Tap-IC2, HR64+AsymTopK, GDN2-OccFreeze+TritonQ8, S8Win2+RingProto, Chimera, IC2+S8Win2, Gen9B Apex)
GEN9_ARCH_PRESETS: list[dict[str, Any]] = [
    {"preset": "corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_2048_l8", "family": "corr_gdn2_v3", "tag": "g9_fast2tap_v2", "default_bs": 4},
    {"preset": "corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_slimb_2048_l8", "family": "corr_gdn2_v3", "tag": "g9_fast2tap_v2_slimb", "default_bs": 4},
    {"preset": "corrgdn2_2h2g4a_asym_mfbank_fast2tap_ic2_2048_l8", "family": "corr_gdn2_v3", "tag": "g9_fast2tap_ic2", "default_bs": 4},
    {"preset": "corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_hr64_asymtopk_2048_l8", "family": "corr_gdn2_v3", "tag": "g9_hr64_asymtopk", "default_bs": 4},
    {"preset": "corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_gdnfreeze_q8_2048_l8", "family": "corr_gdn2_v3", "tag": "g9_gdnfreeze_q8", "default_bs": 4},
    {"preset": "corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_s8win2_2048_l8", "family": "corr_gdn2_v3", "tag": "g9_s8win2", "default_bs": 4},
    {"preset": "corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_chimera_2048_l8", "family": "corr_gdn2_v3", "tag": "g9_chimera", "default_bs": 4},
    {"preset": "corrgdn2_2h2g4a_asym_mfbank_fast2tap_ic2_s8win2_2048_l8", "family": "corr_gdn2_v3", "tag": "g9b_ic2_s8win2", "default_bs": 4},
    {"preset": "corrgdn2_2h2g4a_asym_mfbank_fast2tap_ic2_q8_s8win2_2048_l8", "family": "corr_gdn2_v3", "tag": "g9b_apex_ic2_q8_s8win2", "default_bs": 4},
]

# 7 Gen 10A official ~400M presets (`#894`/`#901`: Multi-Obj K=3 Shared-Trunk, DiscMF+ObjPtr+MemQual, S8-RecMem, Closed-Loop+v0-Fixed AsymKV+Recycled-Top2, SlimB+Gluon-NVFP4+FP8 h_pre, & Gen 10A Apex K=3)
GEN10_ARCH_PRESETS: list[dict[str, Any]] = [
    {"preset": "corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_mo_idbank_k3_2048_l8", "family": "corr_gdn2_v3", "tag": "g10a_mo_idbank_k3", "default_bs": 4},
    {"preset": "corrgdn2_2h2g4a_asym_mfbank_fast2tap_ic2_mo_idbank_k3_2048_l8", "family": "corr_gdn2_v3", "tag": "g10a_ic2_mo_idbank_k3", "default_bs": 4},
    {"preset": "corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_discmf_ptr_mq_2048_l8", "family": "corr_gdn2_v3", "tag": "g10a_discmf_ptr_mq", "default_bs": 4},
    {"preset": "corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_s8recmem_2048_l8", "family": "corr_gdn2_v3", "tag": "g10a_s8recmem", "default_bs": 4},
    {"preset": "corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_closedloop_fgkv_2048_l8", "family": "corr_gdn2_v3", "tag": "g10a_closedloop_fgkv", "default_bs": 4},
    {"preset": "corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_slimb_hprefp8_2048_l8", "family": "corr_gdn2_v3", "tag": "g10a_slimb_hprefp8", "default_bs": 4},
    {"preset": "corrgdn2_2h2g4a_asym_mfbank_g10_apex_k3_2048_l8", "family": "corr_gdn2_v3", "tag": "g10a_apex_k3", "default_bs": 4},
]

# 5 Gen 10B official ~400M presets (`#957` item 6 + `#1036` CARBON P2-1): Gen 10A SlimB winner (`g10a_7`) + 1 feature bundle each
# (see `models.py::_GEN10B_SLIMB_ARMS` for the exact bundles; diffs vs SlimB are asserted in `tests/test_gen10b_presets.py`)
GEN10B_ARCH_PRESETS: list[dict[str, Any]] = [
    {"preset": "corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_slimb_hprefp8_ic2_2048_l8", "family": "corr_gdn2_v3", "tag": "g10b_slimb_ic2", "default_bs": 4},
    {"preset": "corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_slimb_hprefp8_s8win2_2048_l8", "family": "corr_gdn2_v3", "tag": "g10b_slimb_s8win2_ring", "default_bs": 4},
    {"preset": "corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_slimb_hprefp8_closedloop_fgkv_2048_l8", "family": "corr_gdn2_v3", "tag": "g10b_slimb_closedloop", "default_bs": 4},
    {"preset": "corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_slimb_hprefp8_discmf_ptr_mq_2048_l8", "family": "corr_gdn2_v3", "tag": "g10b_slimb_discmf_ptr_mq", "default_bs": 4},
    {"preset": "corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_slimb_hprefp8_mo_idbank_k3_2048_l8", "family": "corr_gdn2_v3", "tag": "slimb_hprefp8_mo_idbank_k3", "default_bs": 4},
]

# 5 Gen 11 Attention Residuals (`AttnRes`, arXiv:2603.15031) official ~400M presets (`#1087` / `#1097`)
# (see `models.py::_GEN11_ATTNRES_ARMS` / `GEN11_ATTNRES_PRESETS`; keeps `GEN10B_ARCH_PRESETS` strictly at 5)
GEN11_ATTNRES_PRESETS: list[dict[str, Any]] = [
    {"preset": "corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_slimb_hprefp8_attnres_n4_2048_l8", "family": "corr_gdn2_v3", "tag": "g11_slimb_attnres_n4", "default_bs": 4},
    {"preset": "corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_slimb_hprefp8_attnres_blk_2048_l8", "family": "corr_gdn2_v3", "tag": "g11_slimb_attnres_blk", "default_bs": 4},
    {"preset": "corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_slimb_hprefp8_attnres_full_dualtap_2048_l8", "family": "corr_gdn2_v3", "tag": "g11_slimb_attnres_full_dualtap", "default_bs": 4},
    {"preset": "corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_slimb_hprefp8_s8win2_attnres_full_dualtap_2048_l8", "family": "corr_gdn2_v3", "tag": "g11_slimb_s8win2_attnres_full_dualtap", "default_bs": 4},
    {"preset": "corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_slimb_hprefp8_ic2_attnres_full_dualtap_2048_l8", "family": "corr_gdn2_v3", "tag": "g11_slimb_ic2_attnres_full_dualtap", "default_bs": 4},
]

# 2 Gen 12 GMoE-G4 (`1.531B / 398.8M active` & `2.741B / 400.9M active`) official presets (`#1182` / `#1185`)
GEN12_GMOE_PRESETS: list[dict[str, Any]] = [
    {"preset": "corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_slimb_hprefp8_ic2_gmoe_a_2048_l8", "family": "corr_gdn2_v3", "tag": "g12_slimb_ic2_gmoe_a", "default_bs": 4},
    {"preset": "corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_slimb_hprefp8_ic2_gmoe_b_2048_l8", "family": "corr_gdn2_v3", "tag": "g12_slimb_ic2_gmoe_b", "default_bs": 4},
]

# All 118 official ~400M (active) presets aligned 1:1 with `src/second_opt/vos/models.py::VOS_PRESETS`
ALL_OFFICIAL_PRESETS: list[dict[str, Any]] = (
    GEN1_ARCH_PRESETS
    + GEN1B_COMPOSE_PRESETS
    + GEN3_ARCH_PRESETS
    + GEN4_ARCH_PRESETS
    + GEN5_ARCH_PRESETS
    + GEN6_ARCH_PRESETS
    + GEN7_ARCH_PRESETS
    + GEN8_ARCH_PRESETS
    + GEN9_ARCH_PRESETS
    + GEN10_ARCH_PRESETS
    + GEN10B_ARCH_PRESETS
    + GEN11_ATTNRES_PRESETS
    + GEN12_GMOE_PRESETS
)

# Default B300-optimized VOS optimizer kwargs (`#250` + `#314`/`#319` Gen 3 optimizers)
DEFAULT_OPT_KWARGS: dict[str, dict[str, Any]] = {
    "adamw": {},
    "muon": {"ns_steps": 5, "ns_mode": "jordan"},
    "normuon": {"ns_steps": 5, "beta2": 0.95},
    "okls_fast": {
        "refresh_freq": 25,
        "sketch_rank": 8,
        "q_poles": 4,
        "exact_cov_tracking": True,
        "sketch_mode": "ortho",
        "use_bf16_apply": True,
    },
    "okls_cans": {"update_freq": 1},
    "shampoo_fast": {
        "refresh_freq": 25,
        "sketch_rank": 8,
        "q_poles": 4,
        "exact_cov_tracking": True,
        "sketch_mode": "ortho",
        "use_bf16_apply": True,
    },
    "kfac_fast": {
        "refresh_freq": 25,
        "sketch_rank": 4,
        "subblock_size": 1024,
        "damping_mode": "relative",
        "rel_damping": 0.5,
        "eps_damp": 1e-10,
        "kl_clip": 3e-2,
        "kl_clip_schedule": "cosine",
    },
    "nor_okls": {
        "refresh_freq": 25,
        "sketch_rank": 8,
        "q_poles": 6,
        "exact_cov_tracking": True,
        "sketch_mode": "ortho",
        "use_bf16_apply": True,
        "max_precond_dim": 1792,
        "cautious_wd": True,
    },
    "hyb_norokls_normuon": {
        "refresh_freq": 25,
        "sketch_rank": 8,
        "q_poles": 6,
        "exact_cov_tracking": True,
        "sketch_mode": "ortho",
        "use_bf16_apply": True,
        "max_precond_dim": 1792,
        "cautious_wd": True,
    },
    "normuon_v2": {
        "ns_steps": 5,
        "beta2": 0.95,
        "adamc_wd": True,
        "cautious_wd": True,
        "scale_mode": "mup_okls",
    },
    "nor_shampoo": {
        "refresh_freq": 25,
        "sketch_rank": 8,
        "q_poles": 4,
        "exact_cov_tracking": True,
        "sketch_mode": "ortho",
        "use_bf16_apply": True,
        "cautious_wd": True,
    },
    "sqrt_kfac": {
        "power": -0.5,
        "q_poles": 4,
        "exact_cov_tracking": True,
        "subblock_size": 1024,
        "sketch_rank": 8,
        "sketch_mode": "ortho",
        "refresh_freq": 25,
        "cautious": True,
        "cautious_wd": True,
    },
    "nor_sqrt_kfac": {
        "power": -0.5,
        "q_poles": 4,
        "exact_cov_tracking": True,
        "subblock_size": 1024,
        "sketch_rank": 8,
        "sketch_mode": "ortho",
        "refresh_freq": 25,
        "cautious": True,
        "cautious_wd": True,
    },
    "normuon_v25": {
        "ns_steps": 5,
        "ns_mode": "jordan",
        "beta2": 0.95,
        "adamc_wd": True,
        "cautious_wd": True,
        "scale_mode": "mup_okls",
        "mup_gamma": 0.5,
        "aux_opt_mode": "cautious_adamw",
    },
    "hyb_norokls_normuon_v2": {
        "refresh_freq": 25,
        "sketch_rank": 8,
        "q_poles": 4,
        "exact_cov_tracking": True,
        "sketch_mode": "ortho",
        "use_bf16_apply": True,
        "max_precond_dim": 1792,
        "cautious_wd": True,
        "mlp_lr": 1.35e-3,
        "mlp_wd": 0.06,
        "mup_gamma": 0.5,
        "aux_opt_mode": "cautious_adamw",
    },
    "psgd_kron": {
        "max_size_triangular": 2048,
        "precond_lr": 0.20,
        "adamc_wd": True,
        "cautious_wd": True,
        "aux_opt_mode": "cautious_adamw",
    },
    "hyb_norokls_normuon_v3": {
        "refresh_freq": 15,
        "sketch_rank": 8,
        "q_poles": 4,
        "exact_cov_tracking": True,
        "sketch_mode": "ortho",
        "use_bf16_apply": True,
        "max_precond_dim": 2048,
        "cautious_wd": True,
        "mlp_lr": 1.35e-3,
        "mlp_wd": 0.048,
        "mup_gamma": 0.5,
        "mlp_ns_mode": "polar_express",
        "ns_steps": 6,
        "mlp_ns_precond": "specnorm",
        "aux_opt_mode": "cautious_adamw",
        "aux_conv_normuon": True,
        "aux_conv_lr": 1.0e-3,
        "aux_conv_wd": 0.033,
        "aux_conv_ns_mode": "polar_express",
        "aux_conv_ns_steps": 6,
        "aux_corr_lr_scale": 1.5,
    },
    "hyb_norokls_v3_1s": {
        "refresh_freq": 15,
        "sketch_rank": 8,
        "q_poles": 4,
        "exact_cov_tracking": True,
        "sketch_mode": "ortho",
        "use_bf16_apply": True,
        "max_precond_dim": 2048,
        "one_sided_dim_threshold": 2048,
        "cautious_wd": True,
        "mlp_lr": 0.024,
        "mlp_wd": 0.022,
        "mup_gamma": 0.5,
        "aux_opt_mode": "cautious_adamw",
        "aux_conv_normuon": True,
        "aux_conv_lr": 1.0e-3,
        "aux_conv_wd": 0.033,
        "aux_conv_ns_mode": "polar_express",
        "aux_conv_ns_steps": 6,
        "aux_corr_lr_scale": 1.5,
    },
    "normuon_v3": {
        "ns_steps": 6,
        "ns_mode": "polar_express",
        "ns_precond": "aol",
        "beta2": 0.95,
        "adamc_wd": True,
        "cautious_wd": True,
        "scale_mode": "mup_okls",
        "mup_gamma": 0.5,
        "aux_opt_mode": "cautious_adamw",
        "aux_conv_normuon": True,
        "aux_conv_lr": 1.0e-3,
        "aux_conv_wd": 0.033,
        "aux_conv_ns_mode": "polar_express",
        "aux_conv_ns_steps": 6,
        "aux_corr_lr_scale": 1.5,
    },
}

# Per-optimizer base weight decay (`#250` + `#281`/`#282` Wave 1 + `#314`/`#319` Gen 3 + `#365` Gen 4 + `#482` Gen 6)
DEFAULT_BASE_WDS: dict[str, float] = {
    "adamw": 0.10,
    "muon": 0.02,
    "normuon": 0.02,
    "okls_fast": 0.0303,
    "okls_cans": 0.0303,
    "shampoo_fast": 0.05,
    "kfac_fast": 0.01,
    "nor_okls": 0.0303,
    "hyb_norokls_normuon": 0.0303,
    "normuon_v2": 0.20,
    "nor_shampoo": 0.05,
    "sqrt_kfac": 0.01,
    "nor_sqrt_kfac": 0.01,
    "normuon_v25": 0.06,
    "hyb_norokls_normuon_v2": 0.02,
    "psgd_kron": 0.06,
    "hyb_norokls_normuon_v3": 0.017,
    "hyb_norokls_v3_1s": 0.017,
    "normuon_v3": 0.040,
}

# Secondary knob sweep variants per optimizer (run at each (shape, opt)'s winning LR in `gen2_tune`,
# centered on `#281`/`#282` Wave 1 + `#314` Gen 3 findings so Waves 2–4 avoid boundary misses)
SECONDARY_KNOB_SWEEPS: dict[str, list[tuple[str, dict[str, Any]]]] = {
    "adamw": [
        ("wd005", {"weight_decay": 0.05}),
        ("b2_098", {"beta2": 0.98}),
    ],
    "muon": [
        ("caut", {"optimizer_kwargs": {"cautious": True}}),
        ("wd005", {"weight_decay": 0.05}),
        ("aux1p5x", {"aux_lr_mult": 1.5}),
    ],
    "normuon": [
        ("caut", {"optimizer_kwargs": {"cautious": True}}),
        ("wd005", {"weight_decay": 0.05}),
        ("aux1p5x", {"aux_lr_mult": 1.5}),
    ],
    "okls_fast": [
        ("q6", {"optimizer_kwargs": {"q_poles": 6}}),
        ("caut", {"optimizer_kwargs": {"cautious": True}}),
        ("aux0p67x", {"aux_lr_mult": 2.0 / 3.0}),
    ],
    "okls_cans": [
        ("caut", {"optimizer_kwargs": {"cautious": True}}),
        ("wd0015", {"weight_decay": 0.015}),
    ],
    "shampoo_fast": [
        ("caut", {"optimizer_kwargs": {"cautious": True}}),
        ("wd002", {"weight_decay": 0.02}),
        ("aux1p5x", {"aux_lr_mult": 1.5}),
    ],
    "kfac_fast": [
        ("reld1p5", {"optimizer_kwargs": {"rel_damping": 1.5}}),
        ("reld015", {"optimizer_kwargs": {"rel_damping": 0.15}}),
        ("aux1p5x", {"aux_lr_mult": 1.5}),
    ],
    "nor_okls": [
        ("nocwd", {"optimizer_kwargs": {"cautious_wd": False}}),
        ("unblk", {"optimizer_kwargs": {"max_precond_dim": 0}}),
        ("aux0p67x", {"aux_lr_mult": 2.0 / 3.0}),
    ],
    "hyb_norokls_normuon": [
        ("nocwd", {"optimizer_kwargs": {"cautious_wd": False}}),
        ("aux0p67x", {"aux_lr_mult": 2.0 / 3.0}),
    ],
    "normuon_v2": [
        ("wd010", {"weight_decay": 0.10}),
        ("caut", {"optimizer_kwargs": {"cautious": True}}),
        ("aux1p5x", {"aux_lr_mult": 1.5}),
    ],
    "nor_shampoo": [
        ("caut", {"optimizer_kwargs": {"cautious": True}}),
        ("wd002", {"weight_decay": 0.02}),
        ("aux1p5x", {"aux_lr_mult": 1.5}),
    ],
    "sqrt_kfac": [
        ("nocwd", {"optimizer_kwargs": {"cautious_wd": False}}),
        ("aux1p5x", {"aux_lr_mult": 1.5}),
    ],
    "nor_sqrt_kfac": [
        ("nocwd", {"optimizer_kwargs": {"cautious_wd": False}}),
        ("aux1p5x", {"aux_lr_mult": 1.5}),
    ],
    "normuon_v25": [
        ("wd004", {"weight_decay": 0.04}),
        ("wd008", {"weight_decay": 0.08}),
        ("polex", {"optimizer_kwargs": {"ns_mode": "polar_express"}}),
        ("convnm", {"optimizer_kwargs": {"aux_conv_normuon": True}}),
    ],
    "hyb_norokls_normuon_v2": [
        ("q6", {"optimizer_kwargs": {"q_poles": 6}}),
        ("convnm", {"optimizer_kwargs": {"aux_conv_normuon": True}}),
        ("mlp_wd004", {"optimizer_kwargs": {"mlp_wd": 0.04}}),
    ],
    "psgd_kron": [
        ("plr015", {"optimizer_kwargs": {"precond_lr": 0.15}}),
        ("wd004", {"weight_decay": 0.04}),
        ("convnm", {"optimizer_kwargs": {"aux_conv_normuon": True}}),
    ],
    "hyb_norokls_normuon_v3": [
        ("aol", {"optimizer_kwargs": {"mlp_ns_precond": "aol"}}),
        ("ref25", {"optimizer_kwargs": {"refresh_freq": 25}}),
        ("corr10", {"optimizer_kwargs": {"aux_corr_lr_scale": 1.0}}),
    ],
    "hyb_norokls_v3_1s": [
        ("mlp030", {"optimizer_kwargs": {"mlp_lr": 0.030, "mlp_wd": 0.018}}),
        ("ref25", {"optimizer_kwargs": {"refresh_freq": 25}}),
    ],
    "normuon_v3": [
        ("specnorm", {"optimizer_kwargs": {"ns_precond": "specnorm"}}),
        ("wd0033", {"weight_decay": 0.033}),
    ],
}

# Sharp 3-point LR grids centered on Wave 1 (`#281`/`#282`), Gen 3 (`#314`), Gen 4 (`#365`), & Gen 6 (`#482`)
DEFAULT_TUNE_LR_GRIDS: dict[str, list[float]] = {
    "adamw": [7.0e-5, 1.5e-4, 3.0e-4],
    "muon": [1.2e-3, 2.5e-3, 5.0e-3],
    "normuon": [1.0e-3, 2.0e-3, 4.0e-3],
    "okls_fast": [1.5e-2, 3.5e-2, 7.5e-2],
    "okls_cans": [1.5e-2, 3.5e-2, 7.5e-2],
    "shampoo_fast": [7.5e-5, 1.5e-4, 3.0e-4],
    "kfac_fast": [7.5e-5, 1.5e-4, 3.0e-4],
    "nor_okls": [1.5e-2, 3.5e-2, 7.0e-2],
    "hyb_norokls_normuon": [1.5e-2, 3.5e-2, 7.0e-2],
    "normuon_v2": [8.0e-4, 1.2e-3, 2.0e-3],
    "nor_shampoo": [7.5e-5, 1.5e-4, 3.0e-4],
    "sqrt_kfac": [7.5e-4, 1.5e-3, 3.0e-3],
    "nor_sqrt_kfac": [7.5e-4, 1.5e-3, 3.0e-3],
    "normuon_v25": [1.2e-3, 1.35e-3, 1.5e-3],
    "hyb_norokls_normuon_v2": [2.2e-2, 2.8e-2, 3.5e-2],
    "psgd_kron": [1.0e-3, 1.35e-3, 1.8e-3],
    "hyb_norokls_normuon_v3": [2.5e-2, 3.0e-2, 3.6e-2],
    "hyb_norokls_v3_1s": [2.4e-2, 3.0e-2, 3.6e-2],
    "normuon_v3": [1.2e-3, 1.45e-3, 1.75e-3],
}

DEFAULT_BASE_LRS: dict[str, float] = {
    "adamw": 1.5e-4,
    "muon": 2.5e-3,
    "normuon": 2.0e-3,
    "okls_fast": 3.5e-2,
    "okls_cans": 3.5e-2,
    "shampoo_fast": 1.5e-4,
    "kfac_fast": 1.5e-4,
    "nor_okls": 3.5e-2,
    "hyb_norokls_normuon": 3.5e-2,
    "normuon_v2": 1.2e-3,
    "nor_shampoo": 1.5e-4,
    "sqrt_kfac": 1.5e-3,
    "nor_sqrt_kfac": 1.5e-3,
    "normuon_v25": 1.35e-3,
    "hyb_norokls_normuon_v2": 2.8e-2,
    "psgd_kron": 1.35e-3,
    "hyb_norokls_normuon_v3": 3.0e-2,
    "hyb_norokls_v3_1s": 3.0e-2,
    "normuon_v3": 1.45e-3,
}


@dataclass
class VOSRunSpec:
    run_name: str
    phase: str
    model_preset: str
    optimizer: str
    lr: float
    aux_lr: float | None = None
    weight_decay: float = 0.05
    beta2: float | None = None
    lr_schedule: str = "cosine"
    min_lr_ratio: float | None = None
    wsd_decay_frac: float = 0.2
    wsd_decay_type: str = "sqrt"
    micro_batch_size: int = 4
    grad_accum: int = 1
    compile_model: bool = False
    compile_mode: str = "default"
    channels_last_2d: bool = False
    compile_conv_heads: bool = False
    film_mode: str | None = None
    hyena_backend: str | None = None
    dataset_weights: str = "natural"
    extra_val_manifest: str | None = None
    budget_seconds: float = DEFAULT_FULL_BUDGET_S
    steps: int | None = None
    warmup_frac: float = 0.08
    eval_every: int = 0
    skip_final_eval: bool = False
    ema_mode: str = "fixed"
    ema_decays: str = DEFAULT_EMA_DECAYS_SCREEN
    ema_power_sigmas: str = "0.015,0.050,0.110"
    ema_warmup_mode: str = "short"
    ema_update_every: int | None = None
    # Gen 3+ recipe & systems flags (promoted v2 loss default matches train_vos.py q4_gen20d!)
    zclip: bool = False
    zclip_zmax: float | None = None
    zclip_alpha: float | None = None
    zclip_max_norm: float | None = None
    grad_clip: float | None = None
    drop_path: float = 0.0
    loss_version: str = "v2"
    loss_kwargs: dict[str, Any] = field(default_factory=dict)
    aux_loss_weight: float | None = None
    aux_loss_min_weight: float | None = None
    occ_gate_thresh: float = 0.0
    prog_res_frac: float = 0.0
    prog_res_size: int = 384
    occ_aug_prob: float = 0.0
    copy_paste_prob: float = 0.0
    tiny_zoom_prob: float = 0.0
    anchor_swap_prob: float = 0.0
    temporal_stride_prob: float = 0.0
    prompt_jitter_prob: float = 0.0
    prompt_jitter_radius: int = 2
    # Gen 4 recipe & Blackwell FP8 flags (`#343` / `#358` / `#362`; all off/None default -> 100% backward-compatible!)
    fp8_linear: bool = False
    fp8_recipe: str = "rowwise"
    fp8_min_m: int | None = None
    fp8_min_features: int | None = None
    fp8_grad_dtype: str | None = None
    fp8_bf16_cooldown_frac: float | None = None
    aug_cooldown_frac: float = 0.0
    occ_cooldown_floor: float | None = None
    empty_logit_cooldown_floor: float | None = None
    ohem_anneal_start: float | None = None
    ohem_anneal_end: float | None = None
    lovasz_weight: float | None = None
    # Gen 5 (`R5`, `#409` / `#430`) data, loss & eval flags (all off/None default -> 100% backward-compatible!)
    occ_aug_v2: bool = False
    occ_max_frames: int | None = None
    hard_distractor_prob: float = 0.0
    boundary_tversky_weight: float | None = None
    corr_aux_weight: float | None = None
    corr_aux_weight_end: float | None = None
    frame_photo_drift_prob: float = 0.0
    frame_blur_prob: float = 0.0
    occ_gate_sweep: str | None = None
    # Gen 6 (`R6`, `#480` / `#481` / `#482` / `#497`) recipe, PointRend, eval & cooldown flags (all off/None default!)
    occ_joint_gamma_sweep: str | None = None
    occ_focal_gamma: float | None = None
    occ_pos_weight: float | None = None
    joint_empty_weight: float | None = None
    empty_max_logit_weight: float | None = None
    occ_detach_trunk: bool = False
    prompt_part_drop_prob: float = 0.0
    tiny_zoom_in_prob: float = 0.0
    aniso_ar_prob: float = 0.0
    anchor_swap_monotonic: bool | None = None
    temporal_stride_v2: bool = False
    pointrend_weight: float | None = None
    eval_viterbi: bool = False
    eval_hmm_bayes: bool | None = None
    hmm_bayes_stay: float | None = None
    hmm_bayes_gamma_sweep: str | None = None
    eval_sam2long: bool = False
    eval_sam2long_best_only: bool = False
    eval_roi_zoom: bool = False
    roi_zoom_mode: str | None = None
    roi_zoom_area_thresh: float | None = None
    # Gen 8 (`#722`/`#724`/`#733`) Composed S2L+RZ-v2+HMM & Same-Video Sibling Distractor Loss flags (all off/None default!)
    eval_composed_s2l_rz: bool = False
    composed_rz_area_thresh: float | None = None
    composed_rz_ultra_thresh: float | None = None
    composed_s2l_min_area: float | None = None
    # Gen 8B (`#763`/`#769`/`#771`) Causal Scale-Jitter, Training-Free H-Flip TTA, & S14 NVFP4-QKV/L2 flags (all off/None default!)
    scale_jitter_prob: float = 0.0
    scale_jitter_range: str | None = None
    zoom_out_mean_pad: bool | None = None
    eval_tta_hflip: bool = False
    eval_tta_hflip_best_only: bool | None = None
    eval_tta_hflip_mode: str | None = None
    distractor_loss_weight: float = 0.0
    distractor_margin: float | None = None
    distractor_gamma: float | None = None
    distractor_guard_radius: int | None = None
    distractor_cooldown_floor: float | None = None
    overlap_trunk_opt: bool = False
    # Gen 7/7B (`#676`/`#700`) IterCorr+L_unc, SPRINT-VOS, S9/NVFP4/FP8-SDPA, & Stage-4 T=16 flags (all off/None default!)
    unc_weight: float | None = None
    pass1_aux_weight: float | None = None
    fused_gn_gelu: bool | None = None
    nvfp4_mlp: bool = False
    nvfp4_min_m: int | None = None
    nvfp4_skip_last_n: int | None = None
    nvfp4_qkv: bool = False
    nvfp4_qkv_min_m: int | None = None
    nvfp4_qkv_skip_first_n: int | None = None
    nvfp4_qkv_skip_last_n: int | None = None
    crossblock_l2: bool | None = None
    fp8_sdpa: bool = False
    fp8_sdpa_allow_asym_t8: bool | None = None
    fp8_cd_flush_okls: str | None = None
    sprint_dense_cooldown_frac: float | None = None
    sprint_keep_ratio: float | None = None
    t16_manifest: str | None = None
    t16_real_mix_prob: float | None = None
    synthetic_t16_mode: str | None = None
    t16_occ_aug_prob: float | None = None
    t16_t8_interleave_prob: float | None = None
    ema_prox_gamma: float = 0.0
    bucket_cap_mb: int | None = None
    val_batch_size: int | None = None
    # Post-Gen-6C Speedup + Transfer Sprint flags (`#591` / `#595`; all off/None default -> 100% backward-compatible!)
    train_manifest: str | None = None
    prog_res_stages: str | None = None
    prog_res_mbs: str | None = None
    prog_res_lr_mults: str | None = None
    occluder_sweep_prob: float = 0.0
    camera_affine_prob: float = 0.0
    aug_downscale_aa: bool | None = None
    self_calibrate_budget: float = 0.0
    swa_tail_fracs: str | None = None
    sharded_ema: bool | None = None
    fused_zclip: bool | None = None
    fused_vos_loss: bool | None = None
    val_cache: bool | None = None
    hmm_bayes_stay_vis: float | None = None
    hmm_bayes_stay_abs: float | None = None
    hmm_bayes_tau_vis: float | None = None
    prefetch_slots: int | None = None
    # Gen 12 GMoE-G4 (`#1182`) routing, Z-loss, router/expert opt & Gluon TMA flags (all None default -> 100% backward-compatible!)
    gmoe_routed_scale: float | None = None
    gmoe_w2_mult: float | None = None
    gmoe_router_z_loss_coef: float | None = None
    gmoe_router_lr: float | None = None
    gmoe_expert_wd: float | None = None
    gmoe_expert_lr: float | None = None
    gmoe_aux_coef: float | None = None
    gmoe_norm_affine: bool | None = None
    gmoe_router_init_std: float | None = None
    gmoe_bias_rate: float | None = None
    gmoe_use_gluon_fc2_combine_tma: bool | None = None
    sm103_loss_corr_pack: bool | None = None
    sm103_trunk_pack: bool | None = None
    g1_seam_fusions: bool | None = None
    gmoe_bf16_bwd_dw: str | None = None
    g5_elem_fusions: bool | None = None
    g8_gmoe_opt: bool | None = None
    g8_rmsnorm: bool | None = None
    g8_gn: bool | None = None
    g8_trunk_bw: bool | None = None
    walnut_fast_stack_v1: bool | None = None
    long_window_prob: float | None = None
    long_window_mode: str | None = None
    long_window_min_frames: int | None = None
    long_window_endpoint_only: bool | None = None
    long_window_stage_hw: int | None = None
    long_window_manifest: str | None = None
    without_replacement_domain_queues: bool | None = None
    chronology_cooldown: bool | None = None
    chronology_cooldown_start_frac: float | None = None
    chronology_cooldown_end_frac: float | None = None
    alf_slim_lstart: int | None = None
    alf_start_frac: float | None = None
    alf_frontier_lr_mult: float | None = None
    query_mask_k2: bool | None = None
    qm_cudagraphs: bool | None = None
    qm_coarse_weight: float | None = None
    qm_iter1_weight: float | None = None
    qm_out_gate_lr_mult: float | None = None
    rgb_norm: str | None = None
    # Stage-0 / Gen 23 EMA, loss, MFBank, and GMoE controller overrides (None = use train_vos.py defaults)
    gmoe_bias_freeze_frac: float | str | None = None
    gmoe_bias_clip: float | None = None
    # Phase-6 (G18-A / G19-B / G20-A) overrides
    decoupled_zclip: bool | None = None
    zclip_scalar_clip: float | None = None
    total_budget_clips: int | float | None = None
    domain_repeat_limit: float | None = None
    vis_pre_head: bool | None = None
    vis_pre_occ_weight: float | None = None
    vis_pre_focal_gamma: float | None = None
    mfbank_causal_best: bool | None = None
    mfbank_inward_logit_scale: bool | None = None
    vos_scale_aux_empty_topk: bool | None = None
    vos_occ_mode: str | None = None
    vos_occ_vfl_floor: float | None = None
    vos_empty_softcap_tau: float | None = None
    vos_l4_boundary_tversky: bool | None = None
    edm2_tail_archive: bool | None = None
    edm2_archive_fracs: str | None = None
    edm2_synth_pairs: str | None = None
    ema_keep_live_route_bias: bool | None = None
    export_select_metric: str | None = None
    optimizer_kwargs: dict[str, Any] = field(default_factory=dict)
    model_kwargs: dict[str, Any] = field(default_factory=dict)
    extra_args: list[str] = field(default_factory=list)
    seed: int = 42
    aux_lr_custom: bool = False


# ---------------------------------------------------------------------------
# Pure Utility & Audit Functions (Unit-Tested on CPU)
# ---------------------------------------------------------------------------


def cap_warmup_overhead_s(
    raw_warmup_s: float,
    *,
    compile_model: bool = False,
    budget_seconds: float | None = None,
) -> float:
    """Cap probe warmup overhead to avoid starving short screens while keeping 600s runs <= 600.0s.

    Full-budget (`>= 300 s`) eager runs use `MAX_EAGER_WARMUP_OVERHEAD_FULL_S` (`36.0 s`) so
    measured cold Step-1 Triton/NCCL JIT (`~23–36 s` on 8× B300) is properly deducted instead
    of causing `+5–30 s` wall-clock overruns; short screens (`< 300 s`) keep `12.0 s`.
    """
    if compile_model:
        cap = MAX_COMPILE_WARMUP_OVERHEAD_S
    elif budget_seconds is not None and float(budget_seconds) >= 300.0:
        cap = MAX_EAGER_WARMUP_OVERHEAD_FULL_S
    else:
        cap = MAX_EAGER_WARMUP_OVERHEAD_S
    return min(max(0.0, float(raw_warmup_s)), float(cap))


def compute_calibrated_steps(
    target_budget_s: float,
    steady_step_ms: float,
    warmup_overhead_s: float = 0.0,
    *,
    safety_margin: float = DEFAULT_SAFETY_MARGIN,
    min_steps: int = 20,
    max_steps: int = 50_000,
) -> int:
    """Compute exact step count so 100% of LR schedule completes strictly <= `target_budget_s`."""
    if target_budget_s <= 0.0:
        raise ValueError(f"target_budget_s must be positive, got {target_budget_s}")
    if steady_step_ms <= 0.0:
        raise ValueError(f"steady_step_ms must be positive, got {steady_step_ms}")
    if safety_margin < 1.0:
        raise ValueError(f"safety_margin must be >= 1.0, got {safety_margin}")

    eff_step_s = (float(steady_step_ms) / 1000.0) * float(safety_margin)
    avail_s = max(eff_step_s, float(target_budget_s) - max(0.0, float(warmup_overhead_s)))
    steps = int(math.floor(avail_s / eff_step_s))
    return max(int(min_steps), min(int(max_steps), steps))


def compute_warmup_steps(total_steps: int, warmup_frac: float = 0.08) -> int:
    return max(5, min(int(total_steps // 4), int(round(total_steps * warmup_frac))))


def _resolve_best_swa_frac(res: dict[str, Any]) -> float | None:
    """Resolve `best_swa_frac` from `results` (with backward-compatible fallback from `best_swa_key`, e.g. 'swa_90' -> 0.90)."""
    direct = res.get("best_swa_frac")
    if direct is not None:
        try:
            return float(direct)
        except (TypeError, ValueError):
            pass
    key = res.get("best_swa_key")
    if isinstance(key, str) and key.startswith("swa_"):
        suffix = key[4:].strip()
        try:
            val = float(suffix)
            if val > 1.0:
                val = val / 100.0
            return round(val, 6)
        except ValueError:
            return None
    return None


def _extract_multi_clip_macro_jf(res: dict[str, Any]) -> float | None:
    """Extract or compute Custom Val M24 macro J&F across all multi-clip domains (`n_clips > 1`, excl. 1-clip fred/aot)."""
    direct = res.get("extra_val_ema_m24_jf")
    if direct is not None:
        try:
            return float(direct)
        except (TypeError, ValueError):
            pass
    ee = res.get("extra_val_ema")
    if not isinstance(ee, dict):
        return None
    pds = ee.get("per_dataset")
    if not isinstance(pds, dict) or not pds:
        return None
    vals: list[float] = []
    for info in pds.values():
        if isinstance(info, dict) and int(info.get("n_clips", 0)) > 1 and info.get("JF") is not None:
            vals.append(float(info["JF"]))
    if not vals:
        return None
    return round(sum(vals) / float(len(vals)), 6)


def extract_run_metrics(summary: dict[str, Any]) -> dict[str, Any]:
    """Extract canonical VOS metrics, true harmonic throughput, and hook-accounting ratio."""
    tc = summary.get("training_config", {})
    res = summary.get("results", {})
    ts = summary.get("timing_summary", {})
    ds = summary.get("dataset", {})
    mp = summary.get("model_params", {})

    def _mean(k: str) -> float:
        entry = ts.get(k)
        if isinstance(entry, dict):
            return float(entry.get("mean", 0.0))
        return float(entry or 0.0)

    step_ms = _mean("step_total_ms")
    clips_per_step = int(tc.get("clips_per_step", 0))
    frames_per_step = int(tc.get("frames_per_step", 0))

    # Strict harmonic mean throughput (avoids Jensen inflation from periodic optimizer refresh!)
    if step_ms > 1e-6 and clips_per_step > 0:
        harmonic_clips_s = clips_per_step / (step_ms / 1000.0)
        harmonic_frames_s = frames_per_step / (step_ms / 1000.0)
    else:
        harmonic_clips_s = _mean("clips_per_sec")
        harmonic_frames_s = _mean("frames_per_sec")

    # Step breakdown sum_ratio integrity check (must be <= 1.05 -> zero hook double-counting!)
    data_ms = _mean("data_ms")
    fwd_ms = _mean("fwd_ms")
    bwd_ms = _mean("bwd_allreduce_ms")
    opt_ms = _mean("opt_total_ms")
    ema_ms = _mean("t_ema_ms")
    parts_sum = data_ms + fwd_ms + bwd_ms + opt_ms + ema_ms
    sum_ratio = (parts_sum / step_ms) if step_ms > 1e-6 else 1.0

    raw_val = res.get("final_val_raw") or {}
    ema_val = res.get("final_val_ema") or {}
    raw_jf = res.get("final_val_jf", raw_val.get("J_and_F", raw_val.get("macro_JF")))
    ema_jf = res.get("final_ema_val_jf", ema_val.get("J_and_F", ema_val.get("macro_JF")))
    best_jf = ema_jf if ema_jf is not None else raw_jf
    jf_vals = [float(v) for v in (raw_jf, ema_jf) if v is not None]
    max_jf = max(jf_vals) if jf_vals else None

    best_dict = ema_val if ema_val else raw_val
    per_ds = best_dict.get("per_dataset") or {}

    def _ds_jf(pretty_key: str, raw_key: str) -> float | None:
        if pretty_key in best_dict and best_dict[pretty_key] is not None:
            return float(best_dict[pretty_key])
        if raw_key in per_ds and isinstance(per_ds[raw_key], dict):
            val = per_ds[raw_key].get("JF")
            return float(val) if val is not None else None
        return None

    def _opt_float(primary_val: Any, fallback_dict: Any = None, fallback_key: str | None = None) -> float | None:
        if primary_val is not None:
            return float(primary_val)
        if fallback_key is not None and isinstance(fallback_dict, dict) and fallback_dict.get(fallback_key) is not None:
            return float(fallback_dict[fallback_key])
        return None

    extra_ema_dict = res.get("extra_val_ema") if isinstance(res.get("extra_val_ema"), dict) else {}

    cal = res.get("iso_time_calibration") or {}
    warmup_overhead_s = float(cal.get("warmup_overhead_s", 0.0))
    projected_budget_clips = int(cal.get("projected_clips", 0))
    if projected_budget_clips <= 0 and step_ms > 1e-6 and clips_per_step > 0:
        est_steps = compute_calibrated_steps(DEFAULT_FULL_BUDGET_S, step_ms, warmup_overhead_s)
        projected_budget_clips = est_steps * clips_per_step

    return {
        "status": "ok",
        "run_name": summary.get("run_name"),
        "model_preset": summary.get("model_preset"),
        "model_family": summary.get("model_family"),
        "optimizer": summary.get("optimizer"),
        "optimizer_kwargs": dict(summary.get("optimizer_kwargs") or {}),
        "compile": bool(summary.get("compile", False)),
        "film_mode": str(summary.get("film_mode") or summary.get("model_config", {}).get("film_mode") or "auto"),
        "micro_batch_size": int(tc.get("micro_batch_size", 4)),
        "grad_accum": int(tc.get("grad_accum", 1)),
        "lr": float(tc.get("lr", 0.0)),
        "aux_lr": float(tc["aux_lr"]) if tc.get("aux_lr") is not None else None,
        "weight_decay": float(tc.get("weight_decay", 0.05)),
        "beta2": float(tc["betas"][1]) if isinstance(tc.get("betas"), (list, tuple)) and len(tc["betas"]) >= 2 else None,
        "dataset_version": ds.get("dataset_version", "unknown"),
        "train_manifest_sha256": ds.get("train_manifest_sha256"),
        "val_manifest_sha256": ds.get("val_manifest_sha256"),
        "params_m": round(float(mp.get("total", 0)) / 1e6, 2),
        "completed_steps": int(res.get("completed_steps", tc.get("completed_steps", 0))),
        "total_clips_seen": int(tc.get("total_clips_seen", 0)),
        "train_wall_clock_s": float(res.get("train_wall_clock_s", 0.0)),
        "warmup_overhead_s": round(warmup_overhead_s, 3),
        "projected_budget_clips": projected_budget_clips,
        "step_total_ms": round(step_ms, 3),
        "opt_decomp_ms": round(_mean("opt_decomp_ms"), 3),
        "sum_ratio": round(sum_ratio, 4),
        "sum_ratio_ok": bool(sum_ratio <= 1.05),
        "harmonic_clips_per_s": round(harmonic_clips_s, 3),
        "harmonic_frames_per_s": round(harmonic_frames_s, 1),
        "peak_vram_gb": float(res.get("peak_vram_allocated_gb", 0.0)),
        "loss_spike_count": int(res.get("loss_spike_count", 0)),
        "raw_jf": float(raw_jf) if raw_jf is not None else None,
        "ema_jf": float(ema_jf) if ema_jf is not None else None,
        "occ_gated_raw_jf": float(res["final_val_occ_gated_jf"])
        if res.get("final_val_occ_gated_jf") is not None
        else (float(raw_val["occ_gated_jf"]) if raw_val.get("occ_gated_jf") is not None else None),
        "occ_gated_ema_jf": float(res["final_ema_occ_gated_jf"])
        if res.get("final_ema_occ_gated_jf") is not None
        else (float(ema_val["occ_gated_jf"]) if ema_val.get("occ_gated_jf") is not None else None),
        "best_jf": float(best_jf) if best_jf is not None else None,
        "max_jf": float(max_jf) if max_jf is not None else None,
        "best_j": float(best_dict.get("J", res.get("final_ema_val_j", res.get("final_val_j", 0.0))))
        if best_dict or res.get("final_val_j") is not None
        else None,
        "best_f": float(best_dict.get("F", res.get("final_ema_val_f", res.get("final_val_f", 0.0))))
        if best_dict or res.get("final_val_f") is not None
        else None,
        "davis17_jf": _ds_jf("DAVIS17", "davis2017"),
        "sav_jf": _ds_jf("SA-V", "sav"),
        "lvos_v2_jf": _ds_jf("LVOS_v2", "lvos_v2"),
        "occ_f1": float(best_dict["occ_f1"]) if "occ_f1" in best_dict and best_dict["occ_f1"] is not None else None,
        "occ_acc": float(best_dict["occ_acc"]) if "occ_acc" in best_dict and best_dict["occ_acc"] is not None else None,
        "best_ema_decay": res.get("best_ema_decay"),
        "extra_val_manifest": res.get("extra_val_manifest", ds.get("extra_val_manifest")),
        "extra_val_sha256": res.get("extra_val_sha256", ds.get("extra_val_sha256")),
        "extra_val_raw_jf": float(res["extra_val_raw_jf"])
        if res.get("extra_val_raw_jf") is not None
        else (
            float((res.get("extra_val_raw") or {})["J_and_F"])
            if isinstance(res.get("extra_val_raw"), dict) and (res["extra_val_raw"].get("J_and_F") is not None)
            else None
        ),
        "extra_val_ema_jf": float(res["extra_val_ema_jf"])
        if res.get("extra_val_ema_jf") is not None
        else (
            float((res.get("extra_val_ema") or {})["J_and_F"])
            if isinstance(res.get("extra_val_ema"), dict) and (res["extra_val_ema"].get("J_and_F") is not None)
            else None
        ),
        "best_swa_jf": float(res["best_swa_jf"]) if res.get("best_swa_jf") is not None else None,
        "best_swa_key": res.get("best_swa_key"),
        "best_swa_frac": _resolve_best_swa_frac(res),
        "sam2long_hmm_bayes_jf": float(best_dict["sam2long_hmm_bayes_jf"])
        if isinstance(best_dict, dict) and best_dict.get("sam2long_hmm_bayes_jf") is not None
        else None,
        "roi_zoom_jf": float(best_dict["roi_zoom_jf"])
        if isinstance(best_dict, dict) and best_dict.get("roi_zoom_jf") is not None
        else None,
        "roi_zoom_hmm_bayes_jf": float(best_dict["roi_zoom_hmm_bayes_jf"])
        if isinstance(best_dict, dict) and best_dict.get("roi_zoom_hmm_bayes_jf") is not None
        else None,
        "composed_s2l_rz_jf": float(best_dict["composed_s2l_rz_jf"])
        if isinstance(best_dict, dict) and best_dict.get("composed_s2l_rz_jf") is not None
        else None,
        "composed_s2l_rz_hmm_bayes_jf": float(best_dict["composed_s2l_rz_hmm_bayes_jf"])
        if isinstance(best_dict, dict) and best_dict.get("composed_s2l_rz_hmm_bayes_jf") is not None
        else None,
        "tta_hflip_jf": float(best_dict["tta_hflip_jf"])
        if isinstance(best_dict, dict) and best_dict.get("tta_hflip_jf") is not None
        else None,
        "tta_hflip_hmm_bayes_jf": float(best_dict["tta_hflip_hmm_bayes_jf"])
        if isinstance(best_dict, dict) and best_dict.get("tta_hflip_hmm_bayes_jf") is not None
        else None,
        "tta_hflip_composed_s2l_rz_jf": float(best_dict["tta_hflip_composed_s2l_rz_jf"])
        if isinstance(best_dict, dict) and best_dict.get("tta_hflip_composed_s2l_rz_jf") is not None
        else None,
        "tta_hflip_composed_s2l_rz_hmm_bayes_jf": float(best_dict["tta_hflip_composed_s2l_rz_hmm_bayes_jf"])
        if isinstance(best_dict, dict) and best_dict.get("tta_hflip_composed_s2l_rz_hmm_bayes_jf") is not None
        else None,
        "extra_val_ema_micro_jf": float((res.get("extra_val_ema") or {})["micro_JF"])
        if isinstance(res.get("extra_val_ema"), dict) and (res["extra_val_ema"].get("micro_JF") is not None)
        else None,
        "extra_val_ema_m24_jf": _extract_multi_clip_macro_jf(res),
        "extra_val_ema_composed_s2l_rz_hmm_bayes_jf": float(res["extra_val_ema_composed_s2l_rz_hmm_bayes_jf"])
        if res.get("extra_val_ema_composed_s2l_rz_hmm_bayes_jf") is not None
        else (
            float((res.get("extra_val_ema") or {})["composed_s2l_rz_hmm_bayes_jf"])
            if isinstance(res.get("extra_val_ema"), dict)
            and (res["extra_val_ema"].get("composed_s2l_rz_hmm_bayes_jf") is not None)
            else None
        ),
        "extra_val_ema_tta_hflip_jf": float(res["extra_val_ema_tta_hflip_jf"])
        if res.get("extra_val_ema_tta_hflip_jf") is not None
        else (
            float((res.get("extra_val_ema") or {})["tta_hflip_jf"])
            if isinstance(res.get("extra_val_ema"), dict) and (res["extra_val_ema"].get("tta_hflip_jf") is not None)
            else None
        ),
        "extra_val_ema_tta_hflip_hmm_bayes_jf": float(res["extra_val_ema_tta_hflip_hmm_bayes_jf"])
        if res.get("extra_val_ema_tta_hflip_hmm_bayes_jf") is not None
        else (
            float((res.get("extra_val_ema") or {})["tta_hflip_hmm_bayes_jf"])
            if isinstance(res.get("extra_val_ema"), dict)
            and (res["extra_val_ema"].get("tta_hflip_hmm_bayes_jf") is not None)
            else None
        ),
        "extra_val_ema_tta_hflip_composed_s2l_rz_hmm_bayes_jf": float(
            res["extra_val_ema_tta_hflip_composed_s2l_rz_hmm_bayes_jf"]
        )
        if res.get("extra_val_ema_tta_hflip_composed_s2l_rz_hmm_bayes_jf") is not None
        else (
            float((res.get("extra_val_ema") or {})["tta_hflip_composed_s2l_rz_hmm_bayes_jf"])
            if isinstance(res.get("extra_val_ema"), dict)
            and (res["extra_val_ema"].get("tta_hflip_composed_s2l_rz_hmm_bayes_jf") is not None)
            else None
        ),
        # Gen 9/10 Eval-v3, MS-640 & Shadow-Soup headline keys (`[CARBON P3-2]`)
        "final_ema_eval_v3_hmm_v2_jf": _opt_float(res.get("final_ema_eval_v3_hmm_v2_jf"), best_dict, "eval_v3_hmm_v2_jf"),
        "final_ema_eval_v3_roi_v3_jf": _opt_float(res.get("final_ema_eval_v3_roi_v3_jf"), best_dict, "eval_v3_roi_v3_jf"),
        "final_ema_eval_v3_composed_jf": _opt_float(res.get("final_ema_eval_v3_composed_jf"), best_dict, "eval_v3_composed_jf"),
        "final_ema_eval_v3_tta_jf": _opt_float(res.get("final_ema_eval_v3_tta_jf"), best_dict, "eval_v3_tta_jf"),
        "final_ema_eval_v3_tta_hmm_v2_jf": _opt_float(res.get("final_ema_eval_v3_tta_hmm_v2_jf"), best_dict, "eval_v3_tta_hmm_v2_jf"),
        "final_ema_eval_v3_tta_composed_jf": _opt_float(res.get("final_ema_eval_v3_tta_composed_jf"), best_dict, "eval_v3_tta_composed_jf"),
        "final_ema_eval_v3_ms640_hmm_v2_jf": _opt_float(res.get("final_ema_eval_v3_ms640_hmm_v2_jf"), best_dict, "eval_v3_ms640_hmm_v2_jf"),
        "final_ema_eval_v3_ms640_std_hmm_jf": _opt_float(res.get("final_ema_eval_v3_ms640_std_hmm_jf"), best_dict, "eval_v3_ms640_std_hmm_jf"),
        "final_ema_ms640_tta_jf": _opt_float(res.get("final_ema_ms640_tta_jf"), best_dict, "ms640_tta_jf"),
        "final_ema_ms640_tta_composed_jf": _opt_float(res.get("final_ema_ms640_tta_composed_jf"), best_dict, "ms640_tta_composed_jf"),
        "final_ema_ms640_tta_composed_s2l_rz_hmm_best": _opt_float(
            res.get("final_ema_ms640_tta_composed_s2l_rz_hmm_best"),
            best_dict,
            "ms640_tta_composed_s2l_rz_hmm_best",
        ),
        "shadow_soup_best_jf": _opt_float(res.get("shadow_soup_best_jf")),
        "shadow_soup_best_name": res.get("shadow_soup_best_name"),
        "extra_val_ema_eval_v3_composed_jf": _opt_float(res.get("extra_val_ema_eval_v3_composed_jf"), extra_ema_dict, "eval_v3_composed_jf"),
        "extra_val_ema_eval_v3_tta_composed_jf": _opt_float(res.get("extra_val_ema_eval_v3_tta_composed_jf"), extra_ema_dict, "eval_v3_tta_composed_jf"),
        "extra_val_ema_eval_v3_ms640_hmm_v2_jf": _opt_float(res.get("extra_val_ema_eval_v3_ms640_hmm_v2_jf"), extra_ema_dict, "eval_v3_ms640_hmm_v2_jf"),
        "extra_val_ema_eval_v3_ms640_std_hmm_jf": _opt_float(res.get("extra_val_ema_eval_v3_ms640_std_hmm_jf"), extra_ema_dict, "eval_v3_ms640_std_hmm_jf"),
        "extra_val_ema_ms640_tta_jf": _opt_float(res.get("extra_val_ema_ms640_tta_jf"), extra_ema_dict, "ms640_tta_jf"),
        "extra_val_ema_ms640_tta_composed_jf": _opt_float(res.get("extra_val_ema_ms640_tta_composed_jf"), extra_ema_dict, "ms640_tta_composed_jf"),
        "extra_val_ema_ms640_tta_composed_s2l_rz_hmm_best": _opt_float(
            res.get("extra_val_ema_ms640_tta_composed_s2l_rz_hmm_best"),
            extra_ema_dict,
            "ms640_tta_composed_s2l_rz_hmm_best",
        ),
        "extra_val_shadow_soup_best_jf": _opt_float(res.get("extra_val_shadow_soup_best_jf")),
        "gmoe_telemetry": dict(res["gmoe_telemetry"]) if isinstance(res.get("gmoe_telemetry"), dict) else None,
    }


def resolve_pinned_manifests(
    train_manifest: Path,
    val_manifest: Path,
    *,
    verify_val_sha: bool = True,
) -> dict[str, Any]:
    """Resolve symlinks to concrete versioned manifests and compute/verify SHA-256 digests."""
    resolved_train = train_manifest.resolve()
    resolved_val = val_manifest.resolve()
    if not resolved_train.is_file():
        raise FileNotFoundError(f"Train manifest not found: {resolved_train}")
    if not resolved_val.is_file():
        raise FileNotFoundError(f"Val manifest not found: {resolved_val}")

    val_sha = verify_manifest_sha256(resolved_val) if verify_val_sha else compute_file_sha256(resolved_val)
    train_sha = compute_file_sha256(resolved_train)
    train_meta = json.loads(resolved_train.read_text())
    val_meta = json.loads(resolved_val.read_text())

    return {
        "train_manifest": str(resolved_train),
        "train_manifest_sha256": train_sha,
        "dataset_version": str(train_meta.get("version", resolved_train.stem)),
        "train_clips": int(train_meta.get("num_clips", 0)),
        "val_manifest": str(resolved_val),
        "val_manifest_sha256": val_sha,
        "val_clips": int(val_meta.get("num_clips", 0)),
    }


def _norm_opt_str(val: Any) -> str | None:
    if val is None:
        return None
    s = str(val).strip()
    return s if s else None


def _resolve_opt_manifest_sig(path_str: Any) -> tuple[str | None, str | None]:
    """Return `(resolved_path_or_raw, sha256_or_none)` for an optional manifest path."""
    s = _norm_opt_str(path_str)
    if s is None:
        return None, None
    p = Path(s).expanduser()
    if p.is_file():
        rp = p.resolve()
        return str(rp), compute_file_sha256(rp)
    return str(p), None


def _normalize_swa_tail_fracs(val: Any) -> list[float]:
    """Normalize `swa_tail_fracs` from string (`''`, `'0.04,0.07,0.095'`), list, or None to sorted-order floats."""
    if val is None:
        return [0.04, 0.07, 0.095]
    if isinstance(val, (list, tuple)):
        return [round(float(x), 6) for x in val if float(x) > 0.0]
    s = str(val).strip().lower()
    if not s or s in ("none", "off", "0"):
        return []
    out: list[float] = []
    for tok in s.split(","):
        t = tok.strip()
        if not t:
            continue
        fv = float(t)
        if fv > 0.0:
            out.append(round(fv, 6))
    return out


def _resolve_expected_swa_tail_fracs(spec: VOSRunSpec) -> list[float]:
    """Mirror `train_vos.py` resolution of `swa_tail_fracs` (preserving explicit empty `''` -> `[]`)."""
    if spec.swa_tail_fracs is not None:
        return _normalize_swa_tail_fracs(spec.swa_tail_fracs)
    if spec.sharded_ema is False:
        return []
    return [0.04, 0.07, 0.095]


def _parse_positive_float_csv(raw: Any) -> list[float]:
    """Parse positive unique floats from CSV string or sequence (`''`/`'none'`/`'off'`/`'0'` -> `[]`)."""
    if raw is None:
        return []
    if isinstance(raw, (list, tuple)):
        out: list[float] = []
        for x in raw:
            v = float(x)
            if v > 0.0 and v not in out:
                out.append(v)
        return out
    s = str(raw).strip()
    if not s or s.lower() in ("none", "off", "0"):
        return []
    out = []
    for tok in s.split(","):
        t = tok.strip()
        if not t or t.lower() in ("none", "off"):
            continue
        v = float(t)
        if v > 0.0 and v not in out:
            out.append(v)
    return out


def _json_values_match(a: Any, b: Any) -> bool:
    """Compare JSON-serializable nested values with numeric float tolerance."""
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(float(a) - float(b)) <= max(1e-9, 1e-6 * abs(float(b)))
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_json_values_match(x, y) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return set(a.keys()) == set(b.keys()) and all(_json_values_match(a[k], b[k]) for k in a)
    return bool(a == b)


def _extract_last_float_flag(extra_args: Sequence[str] | None, flag: str) -> float | None:
    """Extract last `--flag VALUE` or `--flag=VALUE` float override from `extra_args` (argparse last-wins)."""
    if not extra_args:
        return None
    val: float | None = None
    tokens = list(extra_args)
    i = 0
    prefix = f"{flag}="
    while i < len(tokens):
        tok = str(tokens[i]).strip()
        if tok == flag and (i + 1) < len(tokens):
            try:
                val = float(tokens[i + 1])
            except (TypeError, ValueError):
                pass
            i += 2
            continue
        if tok.startswith(prefix):
            try:
                val = float(tok[len(prefix) :])
            except (TypeError, ValueError):
                pass
        i += 1
    return val


def _extract_last_bool_flag(extra_args: Sequence[str] | None, flag_body: str) -> bool | None:
    """Extract last `--<flag_body>` / `--no-<flag_body>` BooleanOptionalAction override from `extra_args`."""
    if not extra_args:
        return None
    pos = f"--{flag_body}"
    neg = f"--no-{flag_body}"
    val: bool | None = None
    for tok in extra_args:
        s = str(tok).strip()
        if s == pos:
            val = True
        elif s == neg:
            val = False
    return val


def _resolve_expected_betas(spec: VOSRunSpec) -> tuple[float, float]:
    """Resolve effective `(beta1, beta2)` including last-wins `--beta1` / `--beta2` overrides in `spec.extra_args`."""
    b1_extra = _extract_last_float_flag(spec.extra_args, "--beta1")
    b2_extra = _extract_last_float_flag(spec.extra_args, "--beta2")
    eff_b1 = float(b1_extra) if b1_extra is not None else 0.9
    eff_b2 = (
        float(b2_extra)
        if b2_extra is not None
        else (float(spec.beta2) if spec.beta2 is not None else 0.95)
    )
    return eff_b1, eff_b2


def _resolve_expected_edm2_tail_archive(
    spec: VOSRunSpec,
    *,
    saved_steps: Any = None,
    saved_time_budget_s: Any = None,
) -> bool:
    """Mirror `train_vos.py` resolution of `edm2_tail_archive` for short vs long power-EMA runs."""
    if str(spec.ema_mode or "fixed").strip().lower() != "power":
        return False
    if not _parse_positive_float_csv(spec.ema_power_sigmas):
        return False
    af_raw = (
        spec.edm2_archive_fracs
        if spec.edm2_archive_fracs is not None
        else "0.75,0.80,0.85,0.90,0.94,0.97,1.00"
    )
    if not _parse_positive_float_csv(af_raw):
        return False
    if spec.edm2_tail_archive is not None:
        return bool(spec.edm2_tail_archive)
    eff_steps = (
        int(spec.steps)
        if spec.steps is not None
        else (int(saved_steps) if saved_steps is not None else None)
    )
    eff_scb = float(spec.self_calibrate_budget or 0.0)
    eff_tb = float(saved_time_budget_s or 0.0)
    if eff_steps is not None:
        return bool(eff_steps >= 200 or eff_scb > 0.0 or eff_tb >= 60.0)
    return bool(eff_scb > 0.0 or eff_tb >= 60.0 or float(spec.budget_seconds or 0.0) >= 60.0)


def _build_spec_recipe_fingerprint_payload(
    spec: VOSRunSpec,
    *,
    train_manifest_sha256: str | None = None,
    val_manifest_sha256: str | None = None,
    nproc: int | None = None,
) -> dict[str, Any]:
    """Build canonical v2 recipe fingerprint payload dict for `spec`."""
    d = asdict(spec)
    # Remove run-identity / non-recipe metadata fields
    for drop_k in ("run_name", "phase", "aux_lr_custom", "train_manifest"):
        d.pop(drop_k, None)
    # Canonicalize opt-in walnut_fast_stack_v1: omit when off (None or False) so historical Gen 24A
    # v2 fingerprints remain bit-identical; retain explicit True so fast-stack runs stay distinct.
    if not bool(spec.walnut_fast_stack_v1):
        d.pop("walnut_fast_stack_v1", None)
    else:
        d["walnut_fast_stack_v1"] = True
    # Canonicalize opt-in Phase-6 fields so historical Gen 24A/24B v2 fingerprints stay bit-identical when off
    if isinstance(d.get("gmoe_bias_freeze_frac"), str):
        d["gmoe_bias_freeze_frac"] = d["gmoe_bias_freeze_frac"].strip().lower()
    for _p6_bk in ("decoupled_zclip", "vis_pre_head"):
        if not bool(getattr(spec, _p6_bk, False)):
            d.pop(_p6_bk, None)
        else:
            d[_p6_bk] = True
    for _p6_fk in ("zclip_scalar_clip", "total_budget_clips", "domain_repeat_limit", "vis_pre_occ_weight", "vis_pre_focal_gamma"):
        if getattr(spec, _p6_fk, None) is None:
            d.pop(_p6_fk, None)
    # Resolve None fields to effective trainer defaults so omitted vs explicit defaults match cleanly
    d["loss_version"] = str(spec.loss_version or "v2").strip().lower()
    d["rgb_norm"] = str(spec.rgb_norm if spec.rgb_norm is not None else "minus1_1").strip().lower()
    d["ema_mode"] = str(spec.ema_mode or "fixed").strip().lower()
    d["ema_update_every"] = int(spec.ema_update_every) if spec.ema_update_every is not None else 4
    d["swa_tail_fracs"] = _resolve_expected_swa_tail_fracs(spec)
    d["edm2_tail_archive"] = _resolve_expected_edm2_tail_archive(spec)
    d["edm2_archive_fracs"] = (
        str(spec.edm2_archive_fracs).strip()
        if spec.edm2_archive_fracs is not None
        else "0.75,0.80,0.85,0.90,0.94,0.97,1.00"
    )
    d["ema_keep_live_route_bias"] = (
        bool(spec.ema_keep_live_route_bias) if spec.ema_keep_live_route_bias is not None else True
    )
    d["export_select_metric"] = (
        str(spec.export_select_metric).strip().lower()
        if spec.export_select_metric is not None
        else "occ_gated_jf"
    )
    d["vos_occ_mode"] = (
        str(spec.vos_occ_mode).strip().lower() if spec.vos_occ_mode is not None else "vfl"
    )
    d["vos_occ_vfl_floor"] = (
        float(spec.vos_occ_vfl_floor) if spec.vos_occ_vfl_floor is not None else 0.80
    )
    d["vos_empty_softcap_tau"] = (
        float(spec.vos_empty_softcap_tau) if spec.vos_empty_softcap_tau is not None else 4.5
    )
    d["empty_max_logit_weight"] = (
        float(spec.empty_max_logit_weight) if spec.empty_max_logit_weight is not None else 0.30
    )
    d["vos_l4_boundary_tversky"] = (
        bool(spec.vos_l4_boundary_tversky) if spec.vos_l4_boundary_tversky is not None else True
    )
    d["long_window_prob"] = float(spec.long_window_prob or 0.0)
    d["long_window_mode"] = str(spec.long_window_mode or "contiguous").strip().lower()
    d["long_window_min_frames"] = (
        int(spec.long_window_min_frames) if spec.long_window_min_frames is not None else 32
    )
    d["long_window_stage_hw"] = (
        int(spec.long_window_stage_hw) if spec.long_window_stage_hw is not None else 512
    )
    d["long_window_endpoint_only"] = bool(spec.long_window_endpoint_only or False)
    lw_p, lw_sha = _resolve_opt_manifest_sig(spec.long_window_manifest)
    d["long_window_manifest"] = lw_p
    d["long_window_manifest_sha256"] = lw_sha
    ev_p, ev_sha = _resolve_opt_manifest_sig(spec.extra_val_manifest)
    d["extra_val_manifest"] = ev_p
    d["extra_val_manifest_sha256"] = ev_sha
    t16_p, t16_sha = _resolve_opt_manifest_sig(spec.t16_manifest)
    d["t16_manifest"] = t16_p
    d["t16_manifest_sha256"] = t16_sha
    for _smk in (
        "sm103_loss_corr_pack",
        "sm103_trunk_pack",
        "g1_seam_fusions",
        "g5_elem_fusions",
        "g8_gmoe_opt",
    ):
        d[_smk] = bool(d[_smk]) if d.get(_smk) is not None else True
    d["gmoe_bf16_bwd_dw"] = str(spec.gmoe_bf16_bwd_dw) if spec.gmoe_bf16_bwd_dw is not None else "exact"
    d["train_manifest_sha256"] = _norm_opt_str(train_manifest_sha256)
    d["val_manifest_sha256"] = _norm_opt_str(val_manifest_sha256)
    d["nproc"] = int(nproc) if nproc is not None else None
    d["fingerprint_version"] = 2
    return d


def compute_spec_recipe_fingerprint(
    spec: VOSRunSpec,
    *,
    train_manifest_sha256: str | None = None,
    val_manifest_sha256: str | None = None,
    nproc: int | None = None,
) -> str:
    """Compute a deterministic SHA-256 fingerprint of the full resolved run recipe, nproc & manifest SHAs."""
    d = _build_spec_recipe_fingerprint_payload(
        spec,
        train_manifest_sha256=train_manifest_sha256,
        val_manifest_sha256=val_manifest_sha256,
        nproc=nproc,
    )
    raw = json.dumps(d, sort_keys=True, default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:32]


def _compatible_v2_recipe_fingerprints(
    spec: VOSRunSpec,
    *,
    train_manifest_sha256: str | None = None,
    val_manifest_sha256: str | None = None,
    nproc: int | None = None,
) -> set[str]:
    """Return canonical v2 fingerprint plus the Pass-5 `resolved_betas` v2 alias for identical specs (`Astra Pass-6 #10b`)."""
    d = _build_spec_recipe_fingerprint_payload(
        spec,
        train_manifest_sha256=train_manifest_sha256,
        val_manifest_sha256=val_manifest_sha256,
        nproc=nproc,
    )
    fp_canon = hashlib.sha256(json.dumps(d, sort_keys=True, default=str).encode("utf-8")).hexdigest()[:32]
    d_p5 = dict(d)
    b1, b2 = _resolve_expected_betas(spec)
    d_p5["resolved_betas"] = [round(b1, 6), round(b2, 6)]
    fp_p5 = hashlib.sha256(json.dumps(d_p5, sort_keys=True, default=str).encode("utf-8")).hexdigest()[:32]
    return {fp_canon, fp_p5}


def is_valid_completed_run(
    run_dir: Path,
    *,
    expected_train_sha: str | None = None,
    expected_val_sha: str | None = None,
    require_eval: bool = True,
    expected_spec: VOSRunSpec | None = None,
    expected_nproc: int | None = None,
    require_fingerprint: bool = False,
) -> tuple[bool, dict[str, Any] | None]:
    """Check whether `run_dir/summary.json` is complete and matches pinned manifest SHAs, nproc, and run spec."""
    sp = run_dir / "summary.json"
    if not sp.is_file():
        return False, None
    try:
        summary = json.loads(sp.read_text())
    except Exception:
        return False, None
    res = summary.get("results", {})
    if int(res.get("completed_steps", 0)) <= 0:
        return False, None
    if require_eval and res.get("final_val_jf") is None and res.get("final_ema_val_jf") is None:
        return False, None
    ds = summary.get("dataset") if isinstance(summary.get("dataset"), dict) else {}
    # Strictly require pinned manifest hashes whenever expected SHAs are provided (missing SHA -> miss!)
    if expected_train_sha and ds.get("train_manifest_sha256") != expected_train_sha:
        return False, None
    if expected_val_sha and ds.get("val_manifest_sha256") != expected_val_sha:
        return False, None
    if expected_nproc is not None:
        tc_ws = summary.get("training_config") if isinstance(summary.get("training_config"), dict) else {}
        env_ws = summary.get("env") if isinstance(summary.get("env"), dict) else {}
        saved_ws = env_ws.get("world_size")
        if saved_ws is not None:
            if int(saved_ws) != int(expected_nproc):
                return False, None
        elif (
            "clips_per_step" in tc_ws
            and "micro_batch_size" in tc_ws
            and "grad_accum" in tc_ws
            and int(tc_ws["micro_batch_size"] or 0) > 0
            and int(tc_ws["grad_accum"] or 0) > 0
        ):
            inferred_ws = int(tc_ws["clips_per_step"]) // (
                int(tc_ws["micro_batch_size"]) * int(tc_ws["grad_accum"])
            )
            if inferred_ws != int(expected_nproc):
                return False, None
    if expected_spec is not None:
        # Check persisted resolved recipe fingerprint (written by VOSStudyRunner on completion)
        saved_fp = _norm_opt_str(summary.get("study_recipe_fingerprint"))
        fp_file = run_dir / "study_recipe_fingerprint.json"
        fp_obj: dict[str, Any] | None = None
        if fp_file.is_file():
            try:
                loaded_fp = json.loads(fp_file.read_text(encoding="utf-8"))
                if isinstance(loaded_fp, dict):
                    fp_obj = loaded_fp
                    if saved_fp is None:
                        saved_fp = _norm_opt_str(fp_obj.get("recipe_fingerprint"))
            except Exception:
                return False, None
        if saved_fp is not None:
            fp_nproc = (
                int(expected_nproc)
                if expected_nproc is not None
                else (
                    int(fp_obj["nproc"])
                    if (fp_obj is not None and fp_obj.get("nproc") is not None)
                    else None
                )
            )
            exp_fps = _compatible_v2_recipe_fingerprints(
                expected_spec,
                train_manifest_sha256=expected_train_sha,
                val_manifest_sha256=expected_val_sha,
                nproc=fp_nproc,
            )
            if saved_fp not in exp_fps:
                return False, None
        elif require_fingerprint:
            return False, None

        if summary.get("model_preset") and str(summary["model_preset"]) != str(expected_spec.model_preset):
            return False, None
        if summary.get("optimizer") and str(summary["optimizer"]) != str(expected_spec.optimizer):
            return False, None
        if "seed" in summary and summary["seed"] is not None:
            if int(summary["seed"]) != int(expected_spec.seed):
                return False, None
        tc = summary.get("training_config")
        tc = tc if isinstance(tc, dict) else {}

        # Core optimizer / batch / schedule identity (enforced even when no fingerprint sidecar exists!)
        if "lr" in tc and tc["lr"] is not None:
            if abs(float(tc["lr"]) - float(expected_spec.lr)) > max(1e-9, 1e-6 * abs(float(expected_spec.lr))):
                return False, None
        if "weight_decay" in tc and tc["weight_decay"] is not None:
            if abs(float(tc["weight_decay"]) - float(expected_spec.weight_decay)) > 1e-7:
                return False, None
        if expected_spec.aux_lr is not None and "aux_lr" in tc and tc["aux_lr"] is not None:
            if abs(float(tc["aux_lr"]) - float(expected_spec.aux_lr)) > max(
                1e-9, 1e-6 * abs(float(expected_spec.aux_lr))
            ):
                return False, None
        if "lr_schedule" in tc and tc["lr_schedule"] is not None:
            if str(tc["lr_schedule"]).strip().lower() != str(expected_spec.lr_schedule).strip().lower():
                return False, None
        if "micro_batch_size" in tc and tc["micro_batch_size"] is not None:
            if int(tc["micro_batch_size"]) != int(expected_spec.micro_batch_size):
                return False, None
        if "grad_accum" in tc and tc["grad_accum"] is not None:
            if int(tc["grad_accum"]) != int(expected_spec.grad_accum):
                return False, None
        if (
            expected_spec.steps is not None
            and float(expected_spec.self_calibrate_budget or 0.0) <= 0.0
            and "steps" in tc
            and tc["steps"] is not None
        ):
            if int(tc["steps"]) != int(expected_spec.steps):
                return False, None

        # [P2-P1-1] Verify budget_seconds / self_calibrate_budget so a 120s Gate summary never satisfies a 600s Full run!
        exp_budget = float(expected_spec.self_calibrate_budget or 0.0)
        if exp_budget <= 0.0:
            exp_budget = float(expected_spec.budget_seconds or 0.0)
        saved_budget = tc.get("self_calibrate_budget")
        if saved_budget is None or float(saved_budget or 0.0) <= 0.0:
            saved_budget = tc.get("time_budget_s")
        if exp_budget > 0.0:
            if saved_budget is not None and float(saved_budget or 0.0) > 0.0:
                sb_f = float(saved_budget)
                if abs(sb_f - exp_budget) > max(5.0, 0.05 * exp_budget):
                    return False, None
            elif expected_spec.steps is not None:
                if tc.get("steps") is not None and int(tc["steps"]) != int(expected_spec.steps):
                    return False, None
            else:
                wall_s = res.get("train_wall_clock_s")
                if wall_s is not None and float(wall_s) > 0.0:
                    w_f = float(wall_s)
                    if w_f < 0.50 * exp_budget or w_f > 2.0 * exp_budget:
                        return False, None

        # [P2-P1-1] Verify key recipe fields (prog_res_mbs, copy_paste_prob, occluder_sweep_prob, camera_affine_prob, aug_downscale_aa)
        exp_mbs = _norm_opt_str(expected_spec.prog_res_mbs)
        if "prog_res_mbs" in tc or exp_mbs is not None:
            if _norm_opt_str(tc.get("prog_res_mbs")) != exp_mbs:
                return False, None
        if "copy_paste_prob" in tc:
            if abs(float(tc.get("copy_paste_prob") or 0.0) - float(expected_spec.copy_paste_prob or 0.0)) > 1e-6:
                return False, None
        exp_occ_sw = float(expected_spec.occluder_sweep_prob or 0.0)
        if "occluder_sweep_prob" in tc or exp_occ_sw > 0.0:
            if abs(float(tc.get("occluder_sweep_prob") or 0.0) - exp_occ_sw) > 1e-6:
                return False, None
        exp_cam_aff = float(expected_spec.camera_affine_prob or 0.0)
        if "camera_affine_prob" in tc or exp_cam_aff > 0.0:
            if abs(float(tc.get("camera_affine_prob") or 0.0) - exp_cam_aff) > 1e-6:
                return False, None
        exp_aa = bool(expected_spec.aug_downscale_aa) if expected_spec.aug_downscale_aa is not None else False
        if "aug_downscale_aa" in tc or expected_spec.aug_downscale_aa is not None:
            if bool(tc.get("aug_downscale_aa", False)) != exp_aa:
                return False, None
        # Gen 12 GMoE-G4 (`#1182`): verify all 7 GMoE knobs so mismatched routing/z-loss/WD/Gluon runs never collide!
        for _gk in (
            "gmoe_routed_scale",
            "gmoe_w2_mult",
            "gmoe_router_z_loss_coef",
            "gmoe_router_lr",
            "gmoe_expert_wd",
            "gmoe_expert_lr",
            "gmoe_aux_coef",
            "gmoe_router_init_std",
            "gmoe_bias_rate",
            "gmoe_yg_softcap_c",
        ):
            _exp_gv = getattr(expected_spec, _gk, None)
            if _gk == "gmoe_yg_softcap_c":
                _ext_ygc = _extract_last_float_flag(expected_spec.extra_args, "--gmoe-yg-softcap-c")
                if _ext_ygc is not None:
                    _exp_gv = _ext_ygc
            _saved_gv = tc.get(_gk)
            if _exp_gv is not None or _saved_gv is not None:
                if _exp_gv is None or _saved_gv is None:
                    return False, None
                if abs(float(_saved_gv) - float(_exp_gv)) > 1e-7:
                    return False, None
        for _gbk in (
            "gmoe_use_gluon_fc2_combine_tma",
            "gmoe_norm_affine",
            "gmoe_stabilize_v2",
            "query_mask_k2",
        ):
            _exp_gb = getattr(expected_spec, _gbk, None)
            if _gbk == "gmoe_stabilize_v2":
                _ext_sv2 = _extract_last_bool_flag(expected_spec.extra_args, "gmoe-stabilize-v2")
                if _ext_sv2 is not None:
                    _exp_gb = _ext_sv2
            _saved_gb = tc.get(_gbk)
            if _exp_gb is not None or _saved_gb is not None:
                if bool(_saved_gb) != bool(_exp_gb):
                    return False, None
        # Promoted Stage-0 SM103 fast-stack flags default to True in train_vos.py:
        # compare against `*_requested` (when present) and default expected=True when spec leaves None,
        # while still permitting synthetic/legacy summaries where the key is completely absent.
        for _smk in (
            "sm103_loss_corr_pack",
            "sm103_trunk_pack",
            "g1_seam_fusions",
            "g5_elem_fusions",
            "g8_gmoe_opt",
        ):
            _exp_sm = getattr(expected_spec, _smk, None)
            _saved_sm = tc.get(f"{_smk}_requested") if f"{_smk}_requested" in tc else tc.get(_smk)
            if _exp_sm is not None or _saved_sm is not None:
                _eff_exp_sm = bool(_exp_sm) if _exp_sm is not None else True
                if _saved_sm is None or bool(_saved_sm) != _eff_exp_sm:
                    return False, None
        if expected_spec.alf_slim_lstart is not None or tc.get("alf_slim_lstart") is not None:
            if tc.get("alf_slim_lstart") != expected_spec.alf_slim_lstart:
                return False, None
            if expected_spec.alf_start_frac is not None and tc.get("alf_start_frac") is not None:
                if abs(float(tc["alf_start_frac"]) - float(expected_spec.alf_start_frac)) > 1e-6:
                    return False, None
        _saved_g4 = (
            tc.get("gmoe_bf16_bwd_dw_requested")
            if "gmoe_bf16_bwd_dw_requested" in tc
            else tc.get("gmoe_bf16_bwd_dw")
        )
        if expected_spec.gmoe_bf16_bwd_dw is not None or _saved_g4 is not None:
            _eff_exp_g4 = (
                str(expected_spec.gmoe_bf16_bwd_dw)
                if expected_spec.gmoe_bf16_bwd_dw is not None
                else "exact"
            )
            if str(_saved_g4 or "off") != _eff_exp_g4:
                return False, None

        # Real trainer summaries always stamp loss_version / ema_mode / loss_weights / rgb_norm;
        # an unstamped legacy trainer summary used 'imagenet' and must NOT satisfy a 'minus1_1' spec!
        _is_trainer_tc = any(k in tc for k in ("rgb_norm", "loss_version", "ema_mode", "loss_weights"))
        if expected_spec.rgb_norm is not None or _is_trainer_tc:
            _eff_exp_rgb = (
                str(expected_spec.rgb_norm).strip().lower()
                if expected_spec.rgb_norm is not None
                else "minus1_1"
            )
            if str(tc.get("rgb_norm") or "imagenet").strip().lower() != _eff_exp_rgb:
                return False, None
        if "loss_version" in tc:
            if str(tc.get("loss_version") or "v1").strip().lower() != str(expected_spec.loss_version).strip().lower():
                return False, None
        if float(expected_spec.self_calibrate_budget or 0.0) > 0.0:
            if "warmup_frac" in tc:
                if abs(float(tc["warmup_frac"]) - float(expected_spec.warmup_frac)) > 1e-6:
                    return False, None
        else:
            # Fixed-step runs pass `--warmup-steps compute_warmup_steps(steps, warmup_frac)` (not `--warmup-frac`),
            # so trainer records `warmup_frac=0.0` and exact `warmup_steps`. Validate `warmup_steps` directly!
            saved_ws_warm = tc.get("warmup_steps", tc.get("warmup_steps_requested"))
            ref_steps_warm = expected_spec.steps if expected_spec.steps is not None else tc.get("steps")
            if saved_ws_warm is not None and ref_steps_warm is not None and int(ref_steps_warm) > 0:
                exp_warm = compute_warmup_steps(int(ref_steps_warm), expected_spec.warmup_frac)
                if int(saved_ws_warm) != int(exp_warm):
                    return False, None
        if "ema_mode" in tc:
            if str(tc["ema_mode"]).strip().lower() != str(expected_spec.ema_mode).strip().lower():
                return False, None
        if str(expected_spec.ema_mode).strip().lower() == "power" and "ema_power_sigmas" in tc:
            _exp_psig = [round(x, 6) for x in _parse_positive_float_csv(expected_spec.ema_power_sigmas)]
            _saved_psig = [round(x, 6) for x in _parse_positive_float_csv(tc.get("ema_power_sigmas"))]
            if _saved_psig != _exp_psig:
                return False, None
        if str(expected_spec.ema_mode).strip().lower() == "fixed" and "ema_decays" in tc:
            _exp_edec = [round(x, 6) for x in _parse_positive_float_csv(expected_spec.ema_decays)]
            _saved_edec = [round(x, 6) for x in _parse_positive_float_csv(tc.get("ema_decays"))]
            if _saved_edec != _exp_edec:
                return False, None
        _explicit_betas = (
            expected_spec.beta2 is not None
            or _extract_last_float_flag(expected_spec.extra_args, "--beta1") is not None
            or _extract_last_float_flag(expected_spec.extra_args, "--beta2") is not None
        )
        if "betas" in tc or _explicit_betas:
            _saved_betas = tc.get("betas")
            _exp_beta1, _exp_beta2 = _resolve_expected_betas(expected_spec)
            if not (isinstance(_saved_betas, (list, tuple)) and len(_saved_betas) >= 2):
                if _explicit_betas:
                    return False, None
            else:
                if (
                    abs(float(_saved_betas[0]) - _exp_beta1) > 1e-6
                    or abs(float(_saved_betas[1]) - _exp_beta2) > 1e-6
                ):
                    return False, None
        _saved_okw_raw = summary.get("optimizer_kwargs")
        _exp_okw_spec = dict(expected_spec.optimizer_kwargs or {})
        if isinstance(_saved_okw_raw, dict):
            _exp_okw = dict(_exp_okw_spec)
            if expected_spec.gmoe_router_lr is not None:
                _exp_okw["router_lr"] = float(expected_spec.gmoe_router_lr)
            if expected_spec.gmoe_expert_wd is not None:
                _exp_okw["expert_wd"] = float(expected_spec.gmoe_expert_wd)
            if expected_spec.gmoe_expert_lr is not None:
                _exp_okw["expert_lr"] = float(expected_spec.gmoe_expert_lr)
            _saved_okw = dict(_saved_okw_raw)
            _opt_l = str(expected_spec.optimizer or "").lower()
            if "kfac" in _opt_l:
                if "grad_accum" not in _exp_okw and _saved_okw.get("grad_accum") == int(expected_spec.grad_accum):
                    _saved_okw.pop("grad_accum", None)
                if "seed" not in _exp_okw and _saved_okw.get("seed") == int(expected_spec.seed):
                    _saved_okw.pop("seed", None)
            elif "shampoo" in _opt_l:
                if "seed" not in _exp_okw and _saved_okw.get("seed") == int(expected_spec.seed):
                    _saved_okw.pop("seed", None)
            elif "okls" in _opt_l:
                if "sketch_seed" not in _exp_okw and _saved_okw.get("sketch_seed") == int(expected_spec.seed):
                    _saved_okw.pop("sketch_seed", None)
            if not _json_values_match(_saved_okw, _exp_okw):
                return False, None
        elif _exp_okw_spec:
            return False, None
        if "ema_update_every" in tc:
            _eff_exp_ema_upd = (
                int(expected_spec.ema_update_every)
                if expected_spec.ema_update_every is not None
                else 4
            )
            if int(tc["ema_update_every"]) != _eff_exp_ema_upd:
                return False, None

        # Verify ALL long-window parameters (prob, mode, min_frames, stage_hw, endpoint_only, manifest SHA)
        _exp_lw_prob = float(expected_spec.long_window_prob or 0.0)
        if expected_spec.long_window_prob is not None or "long_window_prob" in tc:
            if "long_window_prob" not in tc:
                return False, None
            if abs(float(tc.get("long_window_prob") or 0.0) - _exp_lw_prob) > 1e-6:
                return False, None
        _exp_lw_ep = bool(expected_spec.long_window_endpoint_only or False)
        if expected_spec.long_window_endpoint_only is not None or "long_window_endpoint_only" in tc:
            if "long_window_endpoint_only" not in tc:
                return False, None
            if bool(tc.get("long_window_endpoint_only", False)) != _exp_lw_ep:
                return False, None
        _lw_active = (
            _exp_lw_prob > 0.0
            or _exp_lw_ep
            or float(tc.get("long_window_prob") or 0.0) > 0.0
            or bool(tc.get("long_window_endpoint_only", False))
        )
        if expected_spec.long_window_mode is not None or (_lw_active and "long_window_mode" in tc):
            if "long_window_mode" not in tc:
                return False, None
            if str(tc["long_window_mode"]).strip().lower() != str(expected_spec.long_window_mode or "contiguous").strip().lower():
                return False, None
        if expected_spec.long_window_min_frames is not None or (_lw_active and "long_window_min_frames" in tc):
            if "long_window_min_frames" not in tc:
                return False, None
            _eff_lw_min = int(expected_spec.long_window_min_frames) if expected_spec.long_window_min_frames is not None else 32
            if int(tc["long_window_min_frames"]) != _eff_lw_min:
                return False, None
        if expected_spec.long_window_stage_hw is not None or (_lw_active and "long_window_stage_hw" in tc):
            if "long_window_stage_hw" not in tc:
                return False, None
            _eff_lw_hw = int(expected_spec.long_window_stage_hw) if expected_spec.long_window_stage_hw is not None else 512
            if int(tc["long_window_stage_hw"]) != _eff_lw_hw:
                return False, None
        _exp_lw_m_path, _exp_lw_m_sha = _resolve_opt_manifest_sig(expected_spec.long_window_manifest)
        _saved_lw_m_path = _norm_opt_str(tc.get("long_window_manifest"))
        _saved_lw_m_sha = _norm_opt_str(tc.get("long_window_manifest_sha256"))
        if _exp_lw_m_path is not None or _saved_lw_m_path is not None or _saved_lw_m_sha is not None:
            if _exp_lw_m_path is None:
                return False, None
            if _exp_lw_m_sha is not None:
                if _saved_lw_m_sha != _exp_lw_m_sha:
                    return False, None
            elif _saved_lw_m_path != _exp_lw_m_path:
                return False, None

        # Verify EDM2 / SWA / export settings whenever explicitly set or recorded in summary
        if expected_spec.edm2_tail_archive is not None or (
            str(expected_spec.ema_mode).lower() == "power" and "edm2_tail_archive" in tc
        ):
            _eff_edm2 = _resolve_expected_edm2_tail_archive(
                expected_spec,
                saved_steps=tc.get("steps"),
                saved_time_budget_s=tc.get("time_budget_s"),
            )
            if "edm2_tail_archive" not in tc or bool(tc["edm2_tail_archive"]) != _eff_edm2:
                return False, None
        if expected_spec.swa_tail_fracs is not None or "swa_tail_fracs" in tc:
            if "swa_tail_fracs" not in tc:
                return False, None
            if _normalize_swa_tail_fracs(tc["swa_tail_fracs"]) != _resolve_expected_swa_tail_fracs(expected_spec):
                return False, None
        for _ek, _edef in (
            ("edm2_archive_fracs", "0.75,0.80,0.85,0.90,0.94,0.97,1.00"),
            ("export_select_metric", "occ_gated_jf"),
        ):
            _ev_e = getattr(expected_spec, _ek, None)
            if _ev_e is not None or _ek in tc:
                if _ek not in tc:
                    return False, None
                _eff_e = str(_ev_e).strip() if _ev_e is not None else _edef
                if str(tc[_ek]).strip().lower() != _eff_e.lower():
                    return False, None
        if expected_spec.edm2_synth_pairs is not None:
            if _norm_opt_str(tc.get("edm2_synth_pairs")) != _norm_opt_str(expected_spec.edm2_synth_pairs):
                return False, None

        def _f_match(sv_raw: Any, ev_raw: Any, *, strict_zero: bool = False, tol: float = 1e-6) -> bool:
            from fractions import Fraction

            if sv_raw is None or isinstance(sv_raw, bool) or ev_raw is None or isinstance(ev_raw, bool):
                return False
            if float(tol) == 0.0:
                # Exact rational equality at zero tolerance preserves large-integer identity (`10**17 + 1 != 10**17`,
                # `10**400 != 5.0`, `nextafter(100, 0) != 100`) without IEEE-754 float collapse (`Astra Pass-7 P1 #21`).
                def _to_exact_frac(val: Any) -> Fraction | None:
                    if isinstance(val, bool) or val is None:
                        return None
                    if isinstance(val, int):
                        return Fraction(val)
                    if isinstance(val, Fraction):
                        return val
                    try:
                        fv = float(val)
                    except (TypeError, ValueError, OverflowError):
                        return None
                    if not math.isfinite(fv):
                        return None
                    return Fraction(fv)

                sf = _to_exact_frac(sv_raw)
                ef = _to_exact_frac(ev_raw)
                if sf is None or ef is None:
                    return False
                if strict_zero and ((sf > 0) != (ef > 0)):
                    return False
                return sf == ef
            try:
                sv_f = float(sv_raw)
                ev_f = float(ev_raw)
            except (TypeError, ValueError, OverflowError):
                return False
            if not (math.isfinite(sv_f) and math.isfinite(ev_f)):
                return False
            if strict_zero and ((sv_f > 0.0) != (ev_f > 0.0)):
                return False
            return abs(sv_f - ev_f) <= float(tol)

        if expected_spec.gmoe_bias_freeze_frac is not None or "gmoe_bias_freeze_frac" in tc:
            _sv_bff = tc.get("gmoe_bias_freeze_frac")
            if _sv_bff is None:
                return False, None
            from second_opt.vos.phase6_hygiene import resolve_gmoe_bias_freeze_frac

            _bff_spec: float | str = (
                expected_spec.gmoe_bias_freeze_frac
                if expected_spec.gmoe_bias_freeze_frac is not None
                else (
                    "auto"
                    if (bool(expected_spec.fp8_linear) and float(expected_spec.fp8_bf16_cooldown_frac or 0.0) > 0.0)
                    else "legacy"
                )
            )
            _exp_bff = resolve_gmoe_bias_freeze_frac(
                _bff_spec,
                expected_spec.fp8_bf16_cooldown_frac,
                fp8_enabled=bool(expected_spec.fp8_linear),
                warn=False,
            )
            if not _f_match(_sv_bff, float(_exp_bff)):
                return False, None
        for _fk in (
            "gmoe_bias_clip",
            "vos_occ_vfl_floor",
            "vos_empty_softcap_tau",
            "chronology_cooldown_start_frac",
            "chronology_cooldown_end_frac",
        ):
            _ev_f = getattr(expected_spec, _fk, None)
            if _ev_f is not None:
                if not _f_match(tc.get(_fk), float(_ev_f)):
                    return False, None
        # Phase-6 opt-in numeric/bool fields: reject unexpected active runs when omitted, check effective
        # trainer defaults even when expected_spec leaves a companion knob as None, and reject NaN/Inf.
        _exp_tb = expected_spec.total_budget_clips
        _sv_tb = tc.get("total_budget_clips")
        if _exp_tb is None:
            if _sv_tb is not None:
                return False, None
        else:
            if not _f_match(_sv_tb, _exp_tb, tol=0.0):
                return False, None
            _exp_drl = expected_spec.domain_repeat_limit if expected_spec.domain_repeat_limit is not None else 5.0
            if not _f_match(tc.get("domain_repeat_limit"), _exp_drl, tol=0.0):
                return False, None
        if expected_spec.domain_repeat_limit is not None and _exp_tb is None:
            if "domain_repeat_limit" in tc and not _f_match(tc.get("domain_repeat_limit"), expected_spec.domain_repeat_limit, tol=0.0):
                return False, None
        _exp_vpw = float(expected_spec.vis_pre_occ_weight or 0.0)
        _sv_vpw_raw = tc.get("vis_pre_occ_weight", 0.0)
        if not _f_match(0.0 if _sv_vpw_raw is None else _sv_vpw_raw, _exp_vpw, strict_zero=True):
            return False, None
        for _p6_bk in ("decoupled_zclip", "vis_pre_head"):
            _exp_p6b = bool(getattr(expected_spec, _p6_bk, False) or False)
            _sv_p6b = bool(tc.get(_p6_bk, False) or False)
            if _sv_p6b != _exp_p6b:
                return False, None
        if bool(expected_spec.decoupled_zclip):
            _exp_zsc = float(expected_spec.zclip_scalar_clip) if expected_spec.zclip_scalar_clip is not None else 2.0
            if not _f_match(tc.get("zclip_scalar_clip"), _exp_zsc):
                return False, None
        elif expected_spec.zclip_scalar_clip is not None and "zclip_scalar_clip" in tc:
            if not _f_match(tc.get("zclip_scalar_clip"), float(expected_spec.zclip_scalar_clip)):
                return False, None
        if bool(expected_spec.vis_pre_head) or _exp_vpw > 0.0:
            _exp_vfg = float(expected_spec.vis_pre_focal_gamma) if expected_spec.vis_pre_focal_gamma is not None else 0.0
            if not _f_match(tc.get("vis_pre_focal_gamma", 0.0), _exp_vfg, strict_zero=True):
                return False, None
        elif expected_spec.vis_pre_focal_gamma is not None and "vis_pre_focal_gamma" in tc:
            if not _f_match(tc.get("vis_pre_focal_gamma"), float(expected_spec.vis_pre_focal_gamma), strict_zero=True):
                return False, None
        for _bk in (
            "mfbank_causal_best",
            "mfbank_inward_logit_scale",
            "vos_scale_aux_empty_topk",
            "vos_l4_boundary_tversky",
            "ema_keep_live_route_bias",
            "g8_rmsnorm",
            "g8_gn",
            "g8_trunk_bw",
            "without_replacement_domain_queues",
            "chronology_cooldown",
        ):
            _ev_b = getattr(expected_spec, _bk, None)
            if _ev_b is not None:
                _sv_b = tc.get(f"{_bk}_requested") if f"{_bk}_requested" in tc else tc.get(_bk)
                if _sv_b is None or bool(_sv_b) != bool(_ev_b):
                    return False, None
        _exp_wfs = bool(expected_spec.walnut_fast_stack_v1 or False)
        _saved_wfs = (
            tc.get("walnut_fast_stack_v1_requested")
            if "walnut_fast_stack_v1_requested" in tc
            else tc.get("walnut_fast_stack_v1")
        )
        # Legacy summaries written before --walnut-fast-stack-v1 existed omit the key (equivalent to False).
        if bool(_saved_wfs or False) != _exp_wfs:
            return False, None
        if expected_spec.vos_occ_mode is not None:
            _sv_occ = tc.get("vos_occ_mode")
            if _sv_occ is None or str(_sv_occ) != str(expected_spec.vos_occ_mode):
                return False, None
        if expected_spec.empty_max_logit_weight is not None:
            _lw = tc.get("loss_weights") if isinstance(tc.get("loss_weights"), dict) else {}
            _saved_emp = _lw.get("empty_max_logit")
            if _saved_emp is None or abs(float(_saved_emp) - float(expected_spec.empty_max_logit_weight)) > 1e-6:
                return False, None
        if expected_spec.loss_kwargs or tc.get("loss_kwargs"):
            if (tc.get("loss_kwargs") or {}) != (expected_spec.loss_kwargs or {}):
                return False, None
        if expected_spec.model_kwargs:
            _saved_mc = summary.get("model_config") if isinstance(summary.get("model_config"), dict) else {}
            for _mk, _mv in expected_spec.model_kwargs.items():
                if _mk in _saved_mc:
                    _sv = _saved_mc[_mk]
                    if isinstance(_mv, (list, tuple)) and isinstance(_sv, (list, tuple)):
                        if list(_sv) != list(_mv):
                            return False, None
                    elif isinstance(_mv, float) and isinstance(_sv, (int, float)):
                        if abs(float(_sv) - float(_mv)) > 1e-7:
                            return False, None
                    elif _sv != _mv:
                        return False, None
    return True, summary


def build_torchrun_command(
    spec: VOSRunSpec,
    *,
    output_dir: Path,
    train_manifest: str,
    val_manifest: str,
    nproc: int = 8,
    master_port: int = 29540,
    torchrun_bin: Path = DEFAULT_TORCHRUN,
    calibrate_budget_s: float = 0.0,
) -> list[str]:
    """Build exact `torchrun --standalone --nproc_per_node=N -m second_opt.vos.train_vos` CLI."""
    steps = int(spec.steps) if spec.steps is not None else 1000
    warmup_steps = compute_warmup_steps(steps, spec.warmup_frac)

    cmd = [
        str(torchrun_bin),
        "--standalone",
        f"--nproc_per_node={int(nproc)}",
        f"--master_port={int(master_port)}",
        "-m",
        "second_opt.vos.train_vos",
        "--run-name",
        spec.run_name,
        "--output-dir",
        str(output_dir),
        "--train-manifest",
        str(train_manifest),
        "--val-manifest",
        str(val_manifest),
        "--verify-val-sha256",
        "--model-preset",
        spec.model_preset,
        "--optimizer",
        spec.optimizer,
        "--lr",
        f"{spec.lr:.8g}",
        "--weight-decay",
        f"{spec.weight_decay:.6g}",
        "--lr-schedule",
        spec.lr_schedule,
        "--micro-batch-size",
        str(int(spec.micro_batch_size)),
        "--grad-accum",
        str(int(spec.grad_accum)),
        "--steps",
        str(steps),
        "--warmup-steps",
        str(warmup_steps),
        "--ema-decays",
        spec.ema_decays,
        "--ema-warmup",
        "--ema-warmup-mode",
        spec.ema_warmup_mode,
        "--dtype",
        "bf16",
        "--seed",
        str(int(spec.seed)),
        "--compile" if spec.compile_model else "--no-compile",
    ]
    if spec.ema_update_every is not None:
        cmd.extend(["--ema-update-every", str(int(spec.ema_update_every))])
    if spec.compile_model:
        cmd.extend(["--compile-mode", spec.compile_mode])
    if spec.channels_last_2d:
        cmd.append("--channels-last-2d")
    if spec.compile_conv_heads:
        cmd.append("--compile-conv-heads")
    if spec.film_mode is not None:
        cmd.extend(["--film-mode", str(spec.film_mode)])
    if spec.hyena_backend is not None:
        cmd.extend(["--hyena-backend", str(spec.hyena_backend)])
    if spec.dataset_weights:
        cmd.extend(["--dataset-weights", str(spec.dataset_weights)])
    if spec.extra_val_manifest:
        cmd.extend(["--extra-val-manifest", str(spec.extra_val_manifest)])
    if spec.aux_lr is not None:
        cmd.extend(["--aux-lr", f"{spec.aux_lr:.8g}"])
    if spec.beta2 is not None:
        cmd.extend(["--beta2", f"{spec.beta2:.6g}"])
    if spec.min_lr_ratio is not None:
        cmd.extend(["--min-lr-ratio", f"{spec.min_lr_ratio:.6g}"])
    if spec.lr_schedule == "wsd":
        cmd.extend(["--wsd-decay-frac", f"{spec.wsd_decay_frac:.4g}", "--wsd-decay-type", spec.wsd_decay_type])
    if str(spec.ema_mode).lower() != "fixed":
        cmd.extend(["--ema-mode", str(spec.ema_mode), "--ema-power-sigmas", str(spec.ema_power_sigmas)])
    if spec.zclip:
        cmd.append("--zclip")
        if spec.zclip_zmax is not None:
            cmd.extend(["--zclip-zmax", f"{spec.zclip_zmax:.6g}"])
        if spec.zclip_alpha is not None:
            cmd.extend(["--zclip-alpha", f"{spec.zclip_alpha:.6g}"])
        if spec.zclip_max_norm is not None:
            cmd.extend(["--zclip-max-norm", f"{spec.zclip_max_norm:.6g}"])
    if spec.grad_clip is not None:
        cmd.extend(["--grad-clip", f"{spec.grad_clip:.6g}"])
    if spec.drop_path > 0.0:
        cmd.extend(["--drop-path", f"{spec.drop_path:.6g}"])
    cmd.extend(["--loss-version", str(spec.loss_version)])
    if spec.loss_kwargs:
        cmd.extend(["--loss-kwargs", json.dumps(spec.loss_kwargs, sort_keys=True)])
    if spec.aux_loss_weight is not None:
        cmd.extend(["--aux-loss-weight", f"{spec.aux_loss_weight:.6g}"])
    if spec.aux_loss_min_weight is not None:
        cmd.extend(["--aux-loss-min-weight", f"{spec.aux_loss_min_weight:.6g}"])
    if spec.occ_gate_thresh > 0.0:
        cmd.extend(["--occ-gate-thresh", f"{spec.occ_gate_thresh:.6g}"])
    if spec.prog_res_frac > 0.0:
        cmd.extend(["--prog-res-frac", f"{spec.prog_res_frac:.6g}", "--prog-res-size", str(int(spec.prog_res_size))])
    if spec.occ_aug_prob > 0.0:
        cmd.extend(["--occ-aug-prob", f"{spec.occ_aug_prob:.6g}"])
    if spec.copy_paste_prob > 0.0:
        cmd.extend(["--copy-paste-prob", f"{spec.copy_paste_prob:.6g}"])
    if spec.tiny_zoom_prob > 0.0:
        cmd.extend(["--tiny-zoom-prob", f"{spec.tiny_zoom_prob:.6g}"])
    if spec.anchor_swap_prob > 0.0:
        cmd.extend(["--anchor-swap-prob", f"{spec.anchor_swap_prob:.6g}"])
    if spec.temporal_stride_prob > 0.0:
        cmd.extend(["--temporal-stride-prob", f"{spec.temporal_stride_prob:.6g}"])
    if spec.prompt_jitter_prob > 0.0:
        cmd.extend(
            [
                "--prompt-jitter-prob",
                f"{spec.prompt_jitter_prob:.6g}",
                "--prompt-jitter-radius",
                str(int(spec.prompt_jitter_radius)),
            ]
        )
    if spec.fp8_linear:
        cmd.extend(["--fp8-linear", "--fp8-recipe", str(spec.fp8_recipe)])
        if spec.fp8_min_m is not None:
            cmd.extend(["--fp8-min-m", str(int(spec.fp8_min_m))])
        if spec.fp8_min_features is not None and int(spec.fp8_min_features) > 0:
            cmd.extend(["--fp8-min-features", str(int(spec.fp8_min_features))])
        if spec.fp8_grad_dtype is not None:
            cmd.extend(["--fp8-grad-dtype", str(spec.fp8_grad_dtype)])
        if spec.fp8_bf16_cooldown_frac is not None:
            cmd.extend(["--fp8-bf16-cooldown-frac", f"{spec.fp8_bf16_cooldown_frac:.6g}"])
    if spec.aug_cooldown_frac > 0.0:
        cmd.extend(["--aug-cooldown-frac", f"{spec.aug_cooldown_frac:.6g}"])
    if spec.occ_cooldown_floor is not None:
        cmd.extend(["--occ-cooldown-floor", f"{spec.occ_cooldown_floor:.6g}"])
    if spec.empty_logit_cooldown_floor is not None:
        cmd.extend(["--empty-logit-cooldown-floor", f"{spec.empty_logit_cooldown_floor:.6g}"])
    if spec.ohem_anneal_start is not None:
        cmd.extend(["--ohem-anneal-start", f"{spec.ohem_anneal_start:.6g}"])
    if spec.ohem_anneal_end is not None:
        cmd.extend(["--ohem-anneal-end", f"{spec.ohem_anneal_end:.6g}"])
    if spec.lovasz_weight is not None:
        cmd.extend(["--lovasz-weight", f"{spec.lovasz_weight:.6g}"])
    if spec.occ_aug_v2:
        cmd.append("--occ-aug-v2")
    if spec.occ_max_frames is not None:
        cmd.extend(["--occ-max-frames", str(int(spec.occ_max_frames))])
    if spec.hard_distractor_prob > 0.0:
        cmd.extend(["--hard-distractor-prob", f"{spec.hard_distractor_prob:.6g}"])
    if spec.boundary_tversky_weight is not None:
        cmd.extend(["--boundary-tversky-weight", f"{spec.boundary_tversky_weight:.6g}"])
    if spec.corr_aux_weight is not None:
        cmd.extend(["--corr-aux-weight", f"{spec.corr_aux_weight:.6g}"])
    if spec.corr_aux_weight_end is not None:
        cmd.extend(["--corr-aux-weight-end", f"{spec.corr_aux_weight_end:.6g}"])
    if spec.frame_photo_drift_prob > 0.0:
        cmd.extend(["--frame-photo-drift-prob", f"{spec.frame_photo_drift_prob:.6g}"])
    if spec.frame_blur_prob > 0.0:
        cmd.extend(["--frame-blur-prob", f"{spec.frame_blur_prob:.6g}"])
    if spec.occ_gate_sweep:
        cmd.extend(["--occ-gate-sweep", str(spec.occ_gate_sweep)])
    if spec.occ_joint_gamma_sweep:
        cmd.extend(["--occ-joint-gamma-sweep", str(spec.occ_joint_gamma_sweep)])
    if spec.occ_focal_gamma is not None:
        cmd.extend(["--occ-focal-gamma", f"{spec.occ_focal_gamma:.6g}"])
    if spec.occ_pos_weight is not None:
        cmd.extend(["--occ-pos-weight", f"{spec.occ_pos_weight:.6g}"])
    if spec.joint_empty_weight is not None:
        cmd.extend(["--joint-empty-weight", f"{spec.joint_empty_weight:.6g}"])
    if spec.empty_max_logit_weight is not None:
        cmd.extend(["--empty-max-logit-weight", f"{spec.empty_max_logit_weight:.6g}"])
    if spec.occ_detach_trunk:
        cmd.append("--occ-detach-trunk")
    if spec.prompt_part_drop_prob > 0.0:
        cmd.extend(["--prompt-part-drop-prob", f"{spec.prompt_part_drop_prob:.6g}"])
    if spec.tiny_zoom_in_prob > 0.0:
        cmd.extend(["--tiny-zoom-in-prob", f"{spec.tiny_zoom_in_prob:.6g}"])
    if spec.scale_jitter_prob > 0.0:
        cmd.extend(["--scale-jitter-prob", f"{spec.scale_jitter_prob:.6g}"])
    if spec.scale_jitter_range:
        cmd.extend(["--scale-jitter-range", str(spec.scale_jitter_range)])
    if spec.zoom_out_mean_pad is True:
        cmd.append("--zoom-out-mean-pad")
    elif spec.zoom_out_mean_pad is False:
        cmd.append("--no-zoom-out-mean-pad")
    if spec.aniso_ar_prob > 0.0:
        cmd.extend(["--aniso-ar-prob", f"{spec.aniso_ar_prob:.6g}"])
    if spec.anchor_swap_monotonic is True:
        cmd.append("--anchor-swap-monotonic")
    elif spec.anchor_swap_monotonic is False:
        cmd.append("--no-anchor-swap-monotonic")
    if spec.temporal_stride_v2:
        cmd.append("--temporal-stride-v2")
    if spec.pointrend_weight is not None:
        cmd.extend(["--pointrend-weight", f"{spec.pointrend_weight:.6g}"])
    if spec.eval_viterbi:
        cmd.append("--eval-viterbi")
    if spec.eval_hmm_bayes is True:
        cmd.append("--eval-hmm-bayes")
    elif spec.eval_hmm_bayes is False:
        cmd.append("--no-eval-hmm-bayes")
    if spec.hmm_bayes_stay is not None:
        cmd.extend(["--hmm-bayes-stay", f"{spec.hmm_bayes_stay:.6g}"])
    if spec.hmm_bayes_gamma_sweep:
        cmd.extend(["--hmm-bayes-gamma-sweep", str(spec.hmm_bayes_gamma_sweep)])
    if spec.eval_sam2long:
        cmd.append("--eval-sam2long")
    if spec.eval_sam2long_best_only:
        cmd.append("--eval-sam2long-best-only")
    if spec.eval_roi_zoom:
        cmd.append("--eval-roi-zoom")
    if spec.roi_zoom_mode:
        cmd.extend(["--roi-zoom-mode", str(spec.roi_zoom_mode)])
    if spec.roi_zoom_area_thresh is not None:
        cmd.extend(["--roi-zoom-area-thresh", f"{spec.roi_zoom_area_thresh:.6g}"])
    if spec.eval_composed_s2l_rz:
        cmd.append("--eval-composed-s2l-rz")
    if spec.composed_rz_area_thresh is not None:
        cmd.extend(["--composed-rz-area-thresh", f"{spec.composed_rz_area_thresh:.6g}"])
    if spec.composed_rz_ultra_thresh is not None:
        cmd.extend(["--composed-rz-ultra-thresh", f"{spec.composed_rz_ultra_thresh:.6g}"])
    if spec.composed_s2l_min_area is not None:
        cmd.extend(["--composed-s2l-min-area", f"{spec.composed_s2l_min_area:.6g}"])
    if spec.eval_tta_hflip:
        cmd.append("--eval-tta-hflip")
    if spec.eval_tta_hflip_best_only is True:
        cmd.append("--eval-tta-hflip-best-only")
    elif spec.eval_tta_hflip_best_only is False:
        cmd.append("--no-eval-tta-hflip-best-only")
    if spec.eval_tta_hflip_mode:
        cmd.extend(["--eval-tta-hflip-mode", str(spec.eval_tta_hflip_mode)])
    if spec.distractor_loss_weight > 0.0:
        cmd.extend(["--distractor-loss-weight", f"{spec.distractor_loss_weight:.6g}"])
    if spec.distractor_margin is not None:
        cmd.extend(["--distractor-margin", f"{spec.distractor_margin:.6g}"])
    if spec.distractor_gamma is not None:
        cmd.extend(["--distractor-gamma", f"{spec.distractor_gamma:.6g}"])
    if spec.distractor_guard_radius is not None:
        cmd.extend(["--distractor-guard-radius", str(int(spec.distractor_guard_radius))])
    if spec.distractor_cooldown_floor is not None:
        cmd.extend(["--distractor-cooldown-floor", f"{spec.distractor_cooldown_floor:.6g}"])
    if spec.overlap_trunk_opt:
        cmd.append("--overlap-trunk-opt")
    if spec.unc_weight is not None:
        cmd.extend(["--unc-weight", f"{spec.unc_weight:.6g}"])
    if spec.pass1_aux_weight is not None:
        cmd.extend(["--pass1-aux-weight", f"{spec.pass1_aux_weight:.6g}"])
    if spec.fused_gn_gelu is True:
        cmd.append("--fused-gn-gelu")
    elif spec.fused_gn_gelu is False:
        cmd.append("--no-fused-gn-gelu")
    if spec.nvfp4_mlp:
        cmd.append("--nvfp4-mlp")
    if spec.nvfp4_min_m is not None:
        cmd.extend(["--nvfp4-min-m", str(int(spec.nvfp4_min_m))])
    if spec.nvfp4_skip_last_n is not None:
        cmd.extend(["--nvfp4-skip-last-n", str(int(spec.nvfp4_skip_last_n))])
    if spec.nvfp4_qkv:
        cmd.append("--nvfp4-qkv")
    if spec.nvfp4_qkv_min_m is not None:
        cmd.extend(["--nvfp4-qkv-min-m", str(int(spec.nvfp4_qkv_min_m))])
    if spec.nvfp4_qkv_skip_first_n is not None:
        cmd.extend(["--nvfp4-qkv-skip-first-n", str(int(spec.nvfp4_qkv_skip_first_n))])
    if spec.nvfp4_qkv_skip_last_n is not None:
        cmd.extend(["--nvfp4-qkv-skip-last-n", str(int(spec.nvfp4_qkv_skip_last_n))])
    if spec.crossblock_l2 is True:
        cmd.append("--crossblock-l2")
    elif spec.crossblock_l2 is False:
        cmd.append("--no-crossblock-l2")
    if spec.fp8_sdpa:
        cmd.append("--fp8-sdpa")
    if spec.fp8_sdpa_allow_asym_t8 is True:
        cmd.append("--fp8-sdpa-allow-asym-t8")
    elif spec.fp8_sdpa_allow_asym_t8 is False:
        cmd.append("--no-fp8-sdpa-allow-asym-t8")
    if spec.fp8_cd_flush_okls:
        cmd.extend(["--fp8-cd-flush-okls", str(spec.fp8_cd_flush_okls)])
    if spec.sprint_dense_cooldown_frac is not None:
        cmd.extend(["--sprint-dense-cooldown-frac", f"{spec.sprint_dense_cooldown_frac:.6g}"])
    if spec.sprint_keep_ratio is not None:
        cmd.extend(["--sprint-keep-ratio", f"{spec.sprint_keep_ratio:.6g}"])
    if spec.t16_manifest:
        cmd.extend(["--t16-manifest", str(spec.t16_manifest)])
    if spec.t16_real_mix_prob is not None:
        cmd.extend(["--t16-real-mix-prob", f"{spec.t16_real_mix_prob:.6g}"])
    if spec.synthetic_t16_mode:
        cmd.extend(["--synthetic-t16-mode", str(spec.synthetic_t16_mode)])
    if spec.t16_occ_aug_prob is not None:
        cmd.extend(["--t16-occ-aug-prob", f"{spec.t16_occ_aug_prob:.6g}"])
    if spec.t16_t8_interleave_prob is not None:
        cmd.extend(["--t16-t8-interleave-prob", f"{spec.t16_t8_interleave_prob:.6g}"])
    if spec.ema_prox_gamma > 0.0:
        cmd.extend(["--ema-prox-gamma", f"{spec.ema_prox_gamma:.6g}"])
    if spec.bucket_cap_mb is not None:
        cmd.extend(["--bucket-cap-mb", str(int(spec.bucket_cap_mb))])
    if spec.val_batch_size is not None:
        cmd.extend(["--val-batch-size", str(int(spec.val_batch_size))])
    if spec.prog_res_stages:
        cmd.extend(["--prog-res-stages", str(spec.prog_res_stages)])
    if spec.prog_res_mbs:
        cmd.extend(["--prog-res-mbs", str(spec.prog_res_mbs)])
    if spec.prog_res_lr_mults:
        cmd.extend(["--prog-res-lr-mults", str(spec.prog_res_lr_mults)])
    if spec.occluder_sweep_prob > 0.0:
        cmd.extend(["--occluder-sweep-prob", f"{spec.occluder_sweep_prob:.6g}"])
    if spec.camera_affine_prob > 0.0:
        cmd.extend(["--camera-affine-prob", f"{spec.camera_affine_prob:.6g}"])
    if spec.aug_downscale_aa is True:
        cmd.append("--aug-downscale-aa")
    elif spec.aug_downscale_aa is False:
        cmd.append("--no-aug-downscale-aa")
    if spec.self_calibrate_budget > 0.0:
        cmd.extend(["--self-calibrate-budget", f"{spec.self_calibrate_budget:.6g}"])
    if spec.swa_tail_fracs is not None:
        cmd.extend(["--swa-tail-fracs", str(spec.swa_tail_fracs)])
    if spec.sharded_ema is True:
        cmd.append("--sharded-ema")
    elif spec.sharded_ema is False:
        cmd.append("--no-sharded-ema")
    if spec.fused_zclip is True:
        cmd.append("--fused-zclip")
    elif spec.fused_zclip is False:
        cmd.append("--no-fused-zclip")
    if spec.fused_vos_loss is True:
        cmd.append("--fused-vos-loss")
    elif spec.fused_vos_loss is False:
        cmd.append("--no-fused-vos-loss")
    if spec.val_cache is True:
        cmd.append("--val-cache")
    elif spec.val_cache is False:
        cmd.append("--no-val-cache")
    if spec.hmm_bayes_stay_vis is not None:
        cmd.extend(["--hmm-bayes-stay-vis", f"{spec.hmm_bayes_stay_vis:.6g}"])
    if spec.hmm_bayes_stay_abs is not None:
        cmd.extend(["--hmm-bayes-stay-abs", f"{spec.hmm_bayes_stay_abs:.6g}"])
    if spec.hmm_bayes_tau_vis is not None:
        cmd.extend(["--hmm-bayes-tau-vis", f"{spec.hmm_bayes_tau_vis:.6g}"])
    if spec.prefetch_slots is not None:
        cmd.extend(["--prefetch-slots", str(int(spec.prefetch_slots))])
    if spec.gmoe_routed_scale is not None:
        cmd.extend(["--gmoe-routed-scale", f"{spec.gmoe_routed_scale:.6g}"])
    if spec.gmoe_w2_mult is not None:
        cmd.extend(["--gmoe-w2-mult", f"{spec.gmoe_w2_mult:.6g}"])
    if spec.gmoe_router_z_loss_coef is not None:
        cmd.extend(["--gmoe-router-z-loss-coef", f"{spec.gmoe_router_z_loss_coef:.6g}"])
    if spec.gmoe_router_lr is not None:
        cmd.extend(["--gmoe-router-lr", f"{spec.gmoe_router_lr:.8g}"])
    if spec.gmoe_expert_wd is not None:
        cmd.extend(["--gmoe-expert-wd", f"{spec.gmoe_expert_wd:.6g}"])
    if spec.gmoe_expert_lr is not None:
        cmd.extend(["--gmoe-expert-lr", f"{spec.gmoe_expert_lr:.8g}"])
    if spec.gmoe_aux_coef is not None:
        cmd.extend(["--gmoe-aux-coef", f"{spec.gmoe_aux_coef:.6g}"])
    if spec.gmoe_norm_affine is True:
        cmd.append("--gmoe-norm-affine")
    elif spec.gmoe_norm_affine is False:
        cmd.append("--no-gmoe-norm-affine")
    if spec.gmoe_router_init_std is not None:
        cmd.extend(["--gmoe-router-init-std", f"{spec.gmoe_router_init_std:.6g}"])
    if spec.gmoe_bias_rate is not None:
        cmd.extend(["--gmoe-bias-rate", f"{spec.gmoe_bias_rate:.6g}"])
    if spec.gmoe_use_gluon_fc2_combine_tma is True:
        cmd.append("--gmoe-use-gluon-fc2-combine-tma")
    elif spec.gmoe_use_gluon_fc2_combine_tma is False:
        cmd.append("--no-gmoe-use-gluon-fc2-combine-tma")
    if spec.sm103_loss_corr_pack is True:
        cmd.append("--sm103-loss-corr-pack")
    elif spec.sm103_loss_corr_pack is False:
        cmd.append("--no-sm103-loss-corr-pack")
    if spec.sm103_trunk_pack is True:
        cmd.append("--sm103-trunk-pack")
    elif spec.sm103_trunk_pack is False:
        cmd.append("--no-sm103-trunk-pack")
    if spec.g1_seam_fusions is True:
        cmd.append("--g1-seam-fusions")
    elif spec.g1_seam_fusions is False:
        cmd.append("--no-g1-seam-fusions")
    if spec.gmoe_bf16_bwd_dw is not None:
        cmd.extend(["--gmoe-bf16-bwd-dw", str(spec.gmoe_bf16_bwd_dw)])
    if spec.g5_elem_fusions is True:
        cmd.append("--g5-elem-fusions")
    elif spec.g5_elem_fusions is False:
        cmd.append("--no-g5-elem-fusions")
    if spec.g8_gmoe_opt is True:
        cmd.append("--g8-gmoe-opt")
    elif spec.g8_gmoe_opt is False:
        cmd.append("--no-g8-gmoe-opt")
    if spec.g8_rmsnorm is True:
        cmd.append("--g8-rmsnorm")
    elif spec.g8_rmsnorm is False:
        cmd.append("--no-g8-rmsnorm")
    if spec.g8_gn is True:
        cmd.append("--g8-gn")
    elif spec.g8_gn is False:
        cmd.append("--no-g8-gn")
    if spec.g8_trunk_bw is True:
        cmd.append("--g8-trunk-bw")
    elif spec.g8_trunk_bw is False:
        cmd.append("--no-g8-trunk-bw")
    if spec.walnut_fast_stack_v1 is True:
        cmd.append("--walnut-fast-stack-v1")
    elif spec.walnut_fast_stack_v1 is False:
        cmd.append("--no-walnut-fast-stack-v1")
    if spec.long_window_prob is not None:
        cmd.extend(["--long-window-prob", f"{float(spec.long_window_prob):.6g}"])
    if spec.long_window_mode is not None:
        cmd.extend(["--long-window-mode", str(spec.long_window_mode)])
    if spec.long_window_min_frames is not None:
        cmd.extend(["--long-window-min-frames", str(int(spec.long_window_min_frames))])
    if spec.long_window_endpoint_only is True:
        cmd.append("--long-window-endpoint-only")
    elif spec.long_window_endpoint_only is False:
        cmd.append("--no-long-window-endpoint-only")
    if spec.long_window_stage_hw is not None:
        cmd.extend(["--long-window-stage-hw", str(int(spec.long_window_stage_hw))])
    if spec.long_window_manifest is not None:
        cmd.extend(["--long-window-manifest", str(spec.long_window_manifest)])
    if spec.without_replacement_domain_queues is True:
        cmd.append("--without-replacement-domain-queues")
    elif spec.without_replacement_domain_queues is False:
        cmd.append("--no-without-replacement-domain-queues")
    if spec.chronology_cooldown is True:
        cmd.append("--chronology-cooldown")
    elif spec.chronology_cooldown is False:
        cmd.append("--no-chronology-cooldown")
    if spec.chronology_cooldown_start_frac is not None:
        cmd.extend(["--chronology-cooldown-start-frac", f"{float(spec.chronology_cooldown_start_frac):.6g}"])
    if spec.chronology_cooldown_end_frac is not None:
        cmd.extend(["--chronology-cooldown-end-frac", f"{float(spec.chronology_cooldown_end_frac):.6g}"])
    if spec.alf_slim_lstart is not None:
        cmd.extend(["--alf-slim-lstart", str(int(spec.alf_slim_lstart))])
    if spec.alf_start_frac is not None:
        cmd.extend(["--alf-start-frac", str(float(spec.alf_start_frac))])
    if spec.alf_frontier_lr_mult is not None:
        cmd.extend(["--alf-frontier-lr-mult", str(float(spec.alf_frontier_lr_mult))])
    if spec.query_mask_k2 is True:
        cmd.append("--query-mask-k2")
    elif spec.query_mask_k2 is False:
        cmd.append("--no-query-mask-k2")
    if spec.qm_cudagraphs is True:
        cmd.append("--qm-cudagraphs")
    elif spec.qm_cudagraphs is False:
        cmd.append("--no-qm-cudagraphs")
    if spec.qm_coarse_weight is not None:
        cmd.extend(["--qm-coarse-weight", str(float(spec.qm_coarse_weight))])
    if spec.qm_iter1_weight is not None:
        cmd.extend(["--qm-iter1-weight", str(float(spec.qm_iter1_weight))])
    if spec.qm_out_gate_lr_mult is not None:
        cmd.extend(["--qm-out-gate-lr-mult", str(float(spec.qm_out_gate_lr_mult))])
    if spec.rgb_norm is not None:
        cmd.extend(["--rgb-norm", str(spec.rgb_norm)])
    if (
        spec.self_calibrate_budget > 0.0
        and spec.warmup_frac > 0.0
        and "--warmup-frac" not in spec.extra_args
    ):
        cmd.extend(["--warmup-frac", f"{float(spec.warmup_frac):.6g}"])
    if spec.gmoe_bias_freeze_frac is not None:
        if isinstance(spec.gmoe_bias_freeze_frac, str):
            cmd.extend(["--gmoe-bias-freeze-frac", spec.gmoe_bias_freeze_frac.strip().lower()])
        else:
            cmd.extend(["--gmoe-bias-freeze-frac", repr(float(spec.gmoe_bias_freeze_frac))])
    if spec.gmoe_bias_clip is not None:
        cmd.extend(["--gmoe-bias-clip", f"{float(spec.gmoe_bias_clip):.6g}"])
    if spec.decoupled_zclip is True:
        cmd.append("--decoupled-zclip")
    elif spec.decoupled_zclip is False:
        cmd.append("--no-decoupled-zclip")
    if spec.zclip_scalar_clip is not None:
        cmd.extend(["--zclip-scalar-clip", repr(float(spec.zclip_scalar_clip))])
    if spec.total_budget_clips is not None:
        _tb_arg = (
            str(spec.total_budget_clips)
            if isinstance(spec.total_budget_clips, int) and not isinstance(spec.total_budget_clips, bool)
            else repr(float(spec.total_budget_clips))
        )
        cmd.extend(["--total-budget-clips", _tb_arg])
    if spec.domain_repeat_limit is not None:
        cmd.extend(["--domain-repeat-limit", repr(float(spec.domain_repeat_limit))])
    if spec.vis_pre_head is True:
        cmd.append("--vis-pre-head")
    elif spec.vis_pre_head is False:
        cmd.append("--no-vis-pre-head")
    if spec.vis_pre_occ_weight is not None:
        cmd.extend(["--vis-pre-occ-weight", repr(float(spec.vis_pre_occ_weight))])
    if spec.vis_pre_focal_gamma is not None:
        cmd.extend(["--vis-pre-focal-gamma", repr(float(spec.vis_pre_focal_gamma))])
    if spec.mfbank_causal_best is True:
        cmd.append("--mfbank-causal-best")
    elif spec.mfbank_causal_best is False:
        cmd.append("--no-mfbank-causal-best")
    if spec.mfbank_inward_logit_scale is True:
        cmd.append("--mfbank-inward-logit-scale")
    elif spec.mfbank_inward_logit_scale is False:
        cmd.append("--no-mfbank-inward-logit-scale")
    if spec.vos_scale_aux_empty_topk is True:
        cmd.append("--vos-scale-aux-empty-topk")
    elif spec.vos_scale_aux_empty_topk is False:
        cmd.append("--no-vos-scale-aux-empty-topk")
    if spec.vos_occ_mode is not None:
        cmd.extend(["--vos-occ-mode", str(spec.vos_occ_mode)])
    if spec.vos_occ_vfl_floor is not None:
        cmd.extend(["--vos-occ-vfl-floor", f"{float(spec.vos_occ_vfl_floor):.6g}"])
    if spec.vos_empty_softcap_tau is not None:
        cmd.extend(["--vos-empty-softcap-tau", f"{float(spec.vos_empty_softcap_tau):.6g}"])
    if spec.vos_l4_boundary_tversky is True:
        cmd.append("--vos-l4-boundary-tversky")
    elif spec.vos_l4_boundary_tversky is False:
        cmd.append("--no-vos-l4-boundary-tversky")
    if spec.edm2_tail_archive is True:
        cmd.append("--edm2-tail-archive")
    elif spec.edm2_tail_archive is False:
        cmd.append("--no-edm2-tail-archive")
    if spec.edm2_archive_fracs is not None:
        cmd.extend(["--edm2-archive-fracs", str(spec.edm2_archive_fracs)])
    if spec.edm2_synth_pairs is not None:
        cmd.extend(["--edm2-synth-pairs", str(spec.edm2_synth_pairs)])
    if spec.ema_keep_live_route_bias is True:
        cmd.append("--ema-keep-live-route-bias")
    elif spec.ema_keep_live_route_bias is False:
        cmd.append("--no-ema-keep-live-route-bias")
    if spec.export_select_metric is not None:
        cmd.extend(["--export-select-metric", str(spec.export_select_metric)])
    if spec.optimizer_kwargs:
        cmd.extend(["--optimizer-kwargs", json.dumps(spec.optimizer_kwargs, sort_keys=True)])
    if spec.model_kwargs:
        cmd.extend(["--model-kwargs", json.dumps(spec.model_kwargs, sort_keys=True)])
    if spec.eval_every > 0:
        cmd.extend(["--eval-every", str(int(spec.eval_every))])
    if spec.skip_final_eval:
        cmd.append("--skip-final-eval")
    if calibrate_budget_s > 0.0:
        cmd.extend(["--calibrate-steps-for-budget", f"{calibrate_budget_s:.2f}"])
    if spec.extra_args:
        cmd.extend(spec.extra_args)
    return cmd


# Scalar LR/WD/alpha/seed optimizer kwargs that never change step timing (`#591` clean_calib_cache_key).
# NOTE: Intentionally keeps `aux_corr_lr_scale` in the timing key (`#591` Item 2) because `!= 1.0` can
# create an extra param group until `unified_aux_conv_normuon` is unconditionally active!
_CALIB_IGNORED_OPT_KWARGS: frozenset[str] = frozenset(
    {
        "lr",
        "aux_lr",
        "mlp_lr",
        "mlp_wd",
        "weight_decay",
        "wd",
        "embed_weight_decay",
        "aux_conv_lr",
        "aux_conv_wd",
        "nesterov_alpha",
        "mup_gamma",
        "sketch_seed",
        "seed",
        "beta1",
        "beta2",
        "betas",
        "eps",
        "momentum",
        "mars_gamma",
        "damping",
        "clip_norm",
        "warmup_steps",
        "min_lr_ratio",
        "wsd_decay_frac",
        "lr_scale",
        "router_lr",
        "gmoe_router_lr",
        "expert_wd",
        "gmoe_expert_wd",
    }
)


def clean_opt_kwargs_for_calib(opt_kwargs: dict[str, Any] | None) -> dict[str, Any]:
    """Strip scalar LR/WD/alpha/seed optimizer kwargs from calibration cache keys (`#591`)."""
    if not opt_kwargs:
        return {}
    return {k: v for k, v in opt_kwargs.items() if k not in _CALIB_IGNORED_OPT_KWARGS}


def _parse_prog_res_stages_3d_spec(
    stages_str: str,
    *,
    default_t_len: int = 8,
) -> list[tuple[int, int, float]]:
    """Parse `--prog-res-stages` (`SIZE:FRAC` or `SIZE:T:FRAC`) into normalized `(hw, t_len, stage_frac)` tuples (`[GB-P1-6]`)."""
    raw: list[tuple[int, int, float]] = []
    base_t = max(1, int(default_t_len))
    for tok in str(stages_str).split(","):
        tok = tok.strip()
        if not tok:
            continue
        parts = [p.strip() for p in tok.split(":")]
        if len(parts) == 2:
            sz, t_st, fr = int(parts[0]), base_t, float(parts[1])
        elif len(parts) == 3:
            sz, t_st, fr = int(parts[0]), int(parts[1]), float(parts[2])
        else:
            raise ValueError(f"Expected 'SIZE:FRAC' or 'SIZE:T:FRAC' in prog_res_stages, got {tok!r}")
        if sz <= 0 or t_st <= 0 or fr <= 0.0:
            continue
        raw.append((sz, t_st, fr))
    if not raw:
        return [(512, base_t, 1.0)]
    total = sum(fr for _, _, fr in raw)
    return [(sz, t_st, fr / total) for sz, t_st, fr in raw]


def _parse_prog_res_stages_spec(stages_str: str) -> list[tuple[int, float]]:
    """Parse `--prog-res-stages` (e.g. `256:0.20,384:0.40,512:0.40` or `512:16:0.25`) into `(hw, stage_frac)` tuples."""
    return [(sz, fr) for sz, _, fr in _parse_prog_res_stages_3d_spec(stages_str)]


def _parse_prog_res_mbs_for_calib(mbs_spec: str | None, n_stages: int, base_mbs: int) -> list[int]:
    """Parse per-stage `--prog-res-mbs` matching `train_vos.parse_prog_res_mbs` (`[GB-P1-6]`)."""
    base = max(1, int(base_mbs))
    n_st = max(1, int(n_stages))
    spec = str(mbs_spec or "").strip()
    if not spec:
        return [base] * n_st
    tokens = [tok.strip() for tok in spec.split(",") if tok.strip()]
    if not tokens:
        return [base] * n_st
    vals = [int(tok) for tok in tokens]
    for v in vals:
        if v < base or (v % base) != 0:
            raise ValueError(
                f"prog_res_mbs entry {v} must be >= base micro_batch_size={base} and a multiple of {base}"
            )
    if len(vals) == 1 and n_st > 1:
        return [vals[0]] * n_st
    if len(vals) != n_st:
        raise ValueError(f"prog_res_mbs={mbs_spec!r} has {len(vals)} entries, expected {n_st}")
    return vals


def _calib_cache_key(
    spec: VOSRunSpec,
    nproc: int,
    *,
    stage1_size: int | None = None,
    stage_t_len: int | None = None,
    stage_mbs: int | None = None,
) -> str:
    payload: dict[str, Any] = {
        "calib_cache_version": 3,
        "preset": spec.model_preset,
        "opt": spec.optimizer,
        "bs": spec.micro_batch_size,
        "ga": spec.grad_accum,
        "compile": spec.compile_model,
        "compile_mode": spec.compile_mode if spec.compile_model else None,
        "film_mode": spec.film_mode,
        "opt_kw": clean_opt_kwargs_for_calib(spec.optimizer_kwargs),
        "mod_kw": spec.model_kwargs,
        "nproc": nproc,
        "extra": spec.extra_args,
    }
    eff_ema_upd = int(spec.ema_update_every) if spec.ema_update_every is not None else 4
    eff_lw_prob = float(spec.long_window_prob or 0.0)
    eff_lw_ep = bool(spec.long_window_endpoint_only or False)
    eff_lw_active = eff_lw_prob > 0.0 or eff_lw_ep
    gen3_extras = {
        "channels_last_2d": spec.channels_last_2d or None,
        "compile_conv_heads": spec.compile_conv_heads or None,
        "hyena_backend": spec.hyena_backend,
        "ema_mode": spec.ema_mode if str(spec.ema_mode).lower() != "fixed" else None,
        "ema_power_sigmas": spec.ema_power_sigmas if str(spec.ema_mode).lower() != "fixed" else None,
        "ema_update_every": eff_ema_upd if eff_ema_upd != 4 else None,
        "sharded_ema": bool(spec.sharded_ema) if spec.sharded_ema is not None else None,
        "fused_zclip": bool(spec.fused_zclip) if spec.fused_zclip is not None else None,
        "fused_vos_loss": bool(spec.fused_vos_loss) if spec.fused_vos_loss is not None else None,
        "loss_version": str(spec.loss_version).lower(),
        "loss_kwargs": spec.loss_kwargs or None,
        "aux_loss_weight": spec.aux_loss_weight,
        "drop_path": spec.drop_path if spec.drop_path > 0.0 else None,
        "prog_res_stage1_size": int(stage1_size) if stage1_size is not None else None,
        "occ_aug_prob": spec.occ_aug_prob if spec.occ_aug_prob > 0.0 else None,
        "copy_paste_prob": spec.copy_paste_prob if spec.copy_paste_prob > 0.0 else None,
        "tiny_zoom_prob": spec.tiny_zoom_prob if spec.tiny_zoom_prob > 0.0 else None,
        "anchor_swap_prob": spec.anchor_swap_prob if spec.anchor_swap_prob > 0.0 else None,
        "temporal_stride_prob": spec.temporal_stride_prob if spec.temporal_stride_prob > 0.0 else None,
        "long_window_prob": round(eff_lw_prob, 6) if eff_lw_active else None,
        "long_window_mode": (
            str(spec.long_window_mode or "contiguous").strip().lower() if eff_lw_active else None
        ),
        "long_window_min_frames": (
            int(spec.long_window_min_frames if spec.long_window_min_frames is not None else 32)
            if eff_lw_active
            else None
        ),
        "long_window_stage_hw": (
            int(spec.long_window_stage_hw if spec.long_window_stage_hw is not None else 512)
            if eff_lw_active
            else None
        ),
        "long_window_endpoint_only": eff_lw_ep if eff_lw_active else None,
        "long_window_manifest": (
            _resolve_opt_manifest_sig(spec.long_window_manifest)[0] if eff_lw_active else None
        ),
        "long_window_manifest_sha256": (
            _resolve_opt_manifest_sig(spec.long_window_manifest)[1] if eff_lw_active else None
        ),
        # Exclude <0.2 ms data/loss/eval flags (occ_aug_v2, occ_max_frames, hard_distractor_prob,
        # boundary_tversky_weight, frame_photo_drift_prob, frame_blur_prob, occ_gate_sweep) from
        # calibration cache key; keep corr_aux_weight > 0 (and mod_kw above) since they affect step time!
        "corr_aux_active": True
        if (spec.corr_aux_weight is not None and spec.corr_aux_weight > 0.0)
        else None,
        "fp8_linear": True if spec.fp8_linear else None,
        "fp8_recipe": str(spec.fp8_recipe) if spec.fp8_linear else None,
        "fp8_min_m": int(spec.fp8_min_m) if (spec.fp8_linear and spec.fp8_min_m is not None) else None,
        "fp8_min_features": (
            int(spec.fp8_min_features)
            if (spec.fp8_linear and spec.fp8_min_features is not None and int(spec.fp8_min_features) > 0)
            else None
        ),
        "fp8_grad_dtype": str(spec.fp8_grad_dtype) if (spec.fp8_linear and spec.fp8_grad_dtype is not None) else None,
        "bucket_cap_mb": spec.bucket_cap_mb,
        "overlap_trunk_opt": True if spec.overlap_trunk_opt else None,
        "fused_gn_gelu": bool(spec.fused_gn_gelu) if spec.fused_gn_gelu is not None else None,
        "nvfp4_mlp": True if spec.nvfp4_mlp else None,
        "nvfp4_min_m": int(spec.nvfp4_min_m) if (spec.nvfp4_mlp and spec.nvfp4_min_m is not None) else None,
        "nvfp4_skip_last_n": int(spec.nvfp4_skip_last_n) if (spec.nvfp4_mlp and spec.nvfp4_skip_last_n is not None) else None,
        "nvfp4_qkv": True if spec.nvfp4_qkv else None,
        "nvfp4_qkv_min_m": int(spec.nvfp4_qkv_min_m) if (spec.nvfp4_qkv and spec.nvfp4_qkv_min_m is not None) else None,
        "nvfp4_qkv_skip_first_n": int(spec.nvfp4_qkv_skip_first_n) if (spec.nvfp4_qkv and spec.nvfp4_qkv_skip_first_n is not None) else None,
        "nvfp4_qkv_skip_last_n": int(spec.nvfp4_qkv_skip_last_n) if (spec.nvfp4_qkv and spec.nvfp4_qkv_skip_last_n is not None) else None,
        "crossblock_l2": bool(spec.crossblock_l2) if spec.crossblock_l2 is not None else None,
        "fp8_sdpa": True if spec.fp8_sdpa else None,
        "decoupled_zclip": True if spec.decoupled_zclip else None,
        "vis_pre_head": True if spec.vis_pre_head else None,
        "vis_pre_occ_active": True if (spec.vis_pre_occ_weight is not None and float(spec.vis_pre_occ_weight) > 0.0) else None,
        "vis_pre_focal_active": (
            True
            if (
                spec.vis_pre_occ_weight is not None
                and float(spec.vis_pre_occ_weight) > 0.0
                and spec.vis_pre_focal_gamma is not None
                and float(spec.vis_pre_focal_gamma) > 0.0
            )
            else None
        ),
        "fp8_sdpa_allow_asym_t8": bool(spec.fp8_sdpa_allow_asym_t8) if (spec.fp8_sdpa and spec.fp8_sdpa_allow_asym_t8 is not None) else None,
        "sprint_keep_ratio": float(spec.sprint_keep_ratio) if spec.sprint_keep_ratio is not None else None,
        "prog_res_mbs": (
            str(int(stage_mbs))
            if stage_mbs is not None
            else (str(spec.prog_res_mbs) if spec.prog_res_mbs else None)
        ),
        "probe_t_len": int(stage_t_len) if (stage_t_len is not None and int(stage_t_len) != 8) else None,
        "gmoe_use_gluon_fc2_combine_tma": (
            bool(spec.gmoe_use_gluon_fc2_combine_tma)
            if spec.gmoe_use_gluon_fc2_combine_tma is not None
            else None
        ),
        "sm103_loss_corr_pack": (
            bool(spec.sm103_loss_corr_pack) if spec.sm103_loss_corr_pack is not None else None
        ),
        "sm103_trunk_pack": (
            bool(spec.sm103_trunk_pack) if spec.sm103_trunk_pack is not None else None
        ),
        "g1_seam_fusions": (
            bool(spec.g1_seam_fusions) if spec.g1_seam_fusions is not None else None
        ),
        "gmoe_bf16_bwd_dw": (
            str(spec.gmoe_bf16_bwd_dw) if spec.gmoe_bf16_bwd_dw is not None else None
        ),
        "g5_elem_fusions": (
            bool(spec.g5_elem_fusions) if spec.g5_elem_fusions is not None else None
        ),
        "g8_gmoe_opt": (
            bool(spec.g8_gmoe_opt) if spec.g8_gmoe_opt is not None else None
        ),
        "g8_rmsnorm": (
            bool(spec.g8_rmsnorm) if spec.g8_rmsnorm is not None else None
        ),
        "g8_gn": (
            bool(spec.g8_gn) if spec.g8_gn is not None else None
        ),
        "g8_trunk_bw": (
            bool(spec.g8_trunk_bw) if spec.g8_trunk_bw is not None else None
        ),
        "walnut_fast_stack_v1": (
            True if bool(spec.walnut_fast_stack_v1) else None
        ),
        "alf_slim_lstart": (
            int(spec.alf_slim_lstart) if spec.alf_slim_lstart is not None else None
        ),
        "query_mask_k2": (
            bool(spec.query_mask_k2) if spec.query_mask_k2 is not None else None
        ),
        "qm_cudagraphs": (
            bool(spec.qm_cudagraphs) if (spec.query_mask_k2 and spec.qm_cudagraphs is not None) else None
        ),
    }
    for gk, gv in gen3_extras.items():
        if gv is not None:
            payload[gk] = gv
    raw = json.dumps(payload, sort_keys=True)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def _run_subprocess_guarded(cmd: list[str], *, log_path: Path, env: dict[str, str]) -> int:
    """Run a torchrun command inside its own process group with guaranteed `os.killpg` cleanup."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.Popen(
        cmd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
    )
    try:
        with open(log_path, "w", encoding="utf-8") as log_fh:
            assert proc.stdout is not None
            for line in proc.stdout:
                log_fh.write(line)
                log_fh.flush()
                sys.stdout.write(line)
                sys.stdout.flush()
        return proc.wait()
    except BaseException:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            proc.wait(timeout=10.0)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except ProcessLookupError:
                pass
        raise


def _make_ddp_env() -> dict[str, str]:
    env = dict(os.environ)
    env["NCCL_NVLS_ENABLE"] = "0"
    # Supply-chain hardening (#1016 Sec 6.5): enforce air-gapped runtime & strip empty/relative LD_LIBRARY_PATH segments
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    env["HF_HUB_DISABLE_TELEMETRY"] = "1"
    env["PYTHONNOUSERSITE"] = "1"
    env["UV_OFFLINE"] = "1"
    if env.get("LD_LIBRARY_PATH"):
        clean_ld = ":".join(p for p in env["LD_LIBRARY_PATH"].split(":") if p and p.startswith("/"))
        if clean_ld:
            env["LD_LIBRARY_PATH"] = clean_ld
        else:
            env.pop("LD_LIBRARY_PATH", None)
    env.setdefault("OMP_NUM_THREADS", "4")
    env.setdefault("TORCH_INDUCTOR_COMPILE_THREADS", "4")
    env.setdefault("TRITON_DEFAULT_FP_FUSION", "1")
    env.setdefault("TORCHINDUCTOR_FX_GRAPH_CACHE", "1")
    env.setdefault("TORCHINDUCTOR_AUTOGRAD_CACHE", "1")
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    return env


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# Phase Execution Engine
# ---------------------------------------------------------------------------


class VOSStudyRunner:
    def __init__(
        self,
        *,
        output_dir: Path,
        pinned: dict[str, Any],
        nproc: int,
        master_port: int,
        resume: bool,
        dry_run: bool,
        filter_pat: str | None,
        safety_margin: float,
        torchrun_bin: Path,
    ) -> None:
        self.output_dir = output_dir
        self.pinned = pinned
        self.nproc = int(nproc)
        self.master_port = int(master_port)
        self.resume = bool(resume)
        self.dry_run = bool(dry_run)
        self.filter_re = re.compile(filter_pat) if filter_pat else None
        self.safety_margin = float(safety_margin)
        self.torchrun_bin = torchrun_bin

        self.calib_path = self.output_dir / "calibration_cache.json"
        self.calib_cache: dict[str, Any] = (
            json.loads(self.calib_path.read_text()) if self.calib_path.is_file() else {}
        )
        self._port_offset = 0

    def _next_port(self) -> int:
        p = self.master_port + (self._port_offset % 40)
        self._port_offset += 1
        return p

    def _matches_filter(self, run_name: str) -> bool:
        if self.filter_re is None:
            return True
        return bool(self.filter_re.search(run_name))

    def _probe_or_load_stage_timing(
        self,
        spec: VOSRunSpec,
        *,
        stage1_size: int | None = None,
        stage_t_len: int | None = None,
        stage_mbs: int | None = None,
    ) -> tuple[str, dict[str, Any]]:
        """Return `(source, entry)` with `steady_step_ms` & warmup overhead for Stage `(hw, T, mbs)` (`[GB-P1-6]`)."""
        has_compile = bool(spec.compile_model or spec.compile_conv_heads)
        eff_t = int(stage_t_len) if (stage_t_len is not None and int(stage_t_len) > 0) else 8
        eff_mbs = int(stage_mbs) if (stage_mbs is not None and int(stage_mbs) > 0) else int(spec.micro_batch_size)
        key = _calib_cache_key(
            spec,
            self.nproc,
            stage1_size=stage1_size,
            stage_t_len=(eff_t if eff_t != 8 else None),
            stage_mbs=(eff_mbs if (stage_mbs is not None or spec.prog_res_mbs) else None),
        )
        cached = self.calib_cache.get(key)
        if cached is not None:
            raw_warmup_s = float(cached.get("raw_warmup_s", cached.get("warmup_overhead_s", 0.0)))
            effective_warmup_s = cap_warmup_overhead_s(
                raw_warmup_s,
                compile_model=has_compile,
                budget_seconds=spec.budget_seconds,
            )
            return "cache", {
                "key": key,
                **cached,
                "steady_step_ms": float(cached["steady_step_ms"]),
                "raw_warmup_s": raw_warmup_s,
                "effective_warmup_s": effective_warmup_s,
                "warmup_overhead_s": effective_warmup_s,
            }

        is_s1 = stage1_size is not None
        probe_steps = CALIB_STAGE1_PROBE_STEPS if is_s1 else CALIB_PROBE_STEPS
        probe_extra = list(spec.extra_args)
        if is_s1 and "--warmup-timing-steps" not in probe_extra:
            probe_extra.extend(["--warmup-timing-steps", str(CALIB_STAGE1_WARMUP_TIMING_STEPS)])
        tag_s1 = f"_s1r{int(stage1_size)}" if is_s1 else ""
        tag_t = f"_t{eff_t}" if eff_t != 8 else ""
        tag_mbs = f"_mbs{eff_mbs}" if eff_mbs != int(spec.micro_batch_size) else ""
        eff_hw = int(stage1_size) if is_s1 else 512
        probe_stages = f"{eff_hw}:{eff_t}:1.0" if eff_t != 8 else None
        probe_mbs_str = str(eff_mbs) if eff_mbs != int(spec.micro_batch_size) else None
        probe_spec = VOSRunSpec(
            **{
                **asdict(spec),
                "run_name": f"_calib_{spec.model_preset}_{spec.optimizer}_bs{spec.micro_batch_size}{tag_s1}{tag_t}{tag_mbs}_{key[:6]}",
                "phase": "calib",
                "extra_val_manifest": None,
                "occ_gate_sweep": None,
                "occ_joint_gamma_sweep": None,
                "eval_viterbi": False,
                "eval_hmm_bayes": False,
                "hmm_bayes_stay": None,
                "hmm_bayes_stay_vis": None,
                "hmm_bayes_stay_abs": None,
                "hmm_bayes_tau_vis": None,
                "hmm_bayes_gamma_sweep": None,
                "eval_sam2long": False,
                "eval_sam2long_best_only": False,
                "eval_roi_zoom": False,
                "roi_zoom_mode": None,
                "roi_zoom_area_thresh": None,
                "eval_composed_s2l_rz": False,
                "composed_rz_area_thresh": None,
                "composed_rz_ultra_thresh": None,
                "composed_s2l_min_area": None,
                "eval_tta_hflip": False,
                "eval_tta_hflip_best_only": None,
                "eval_tta_hflip_mode": None,
                "t16_manifest": spec.t16_manifest if eff_t > 8 else None,
                "t16_real_mix_prob": spec.t16_real_mix_prob if eff_t > 8 else None,
                "t16_t8_interleave_prob": spec.t16_t8_interleave_prob if eff_t > 8 else None,
                "ema_prox_gamma": 0.0,
                "swa_tail_fracs": None,
                "self_calibrate_budget": 0.0,
                "val_cache": None,
                "prog_res_stages": probe_stages,
                "prog_res_mbs": probe_mbs_str,
                "prog_res_lr_mults": None,
                "steps": probe_steps,
                "warmup_frac": 0.2,
                "eval_every": 0,
                "skip_final_eval": True,
                "prog_res_frac": (1.0 if (is_s1 and probe_stages is None) else 0.0),
                "prog_res_size": int(stage1_size) if is_s1 else int(spec.prog_res_size),
                "aug_cooldown_frac": 0.0,
                "fp8_bf16_cooldown_frac": 0.0 if spec.fp8_linear else None,
                "extra_args": probe_extra,
            }
        )
        cmd = build_torchrun_command(
            probe_spec,
            output_dir=self.output_dir,
            train_manifest=self.pinned["train_manifest"],
            val_manifest=self.pinned["val_manifest"],
            nproc=self.nproc,
            master_port=self._next_port(),
            torchrun_bin=self.torchrun_bin,
            calibrate_budget_s=spec.budget_seconds,
        )
        if self.dry_run:
            mbs_scale = float(eff_mbs) / float(max(1, int(spec.micro_batch_size)))
            t_scale = float(eff_t) / 8.0
            est_ms = 130.0 * (((float(eff_hw) / 512.0) ** 1.5) * (0.5 + 0.5 * mbs_scale) * t_scale)
            lbl = "dry-run calib stage1" if is_s1 else "dry-run calib"
            print(f"[{lbl}] {probe_spec.run_name}: {shlex.join(cmd)}", flush=True)
            return "dry_run_estimate", {
                "key": key,
                "steady_step_ms": est_ms,
                "raw_warmup_s": 6.0,
                "effective_warmup_s": 6.0,
                "warmup_overhead_s": 6.0,
            }

        rc = _run_subprocess_guarded(
            cmd,
            log_path=self.output_dir / probe_spec.run_name / "stdout.log",
            env=_make_ddp_env(),
        )
        if rc != 0:
            raise RuntimeError(f"Calibration probe failed (rc={rc}): {probe_spec.run_name}")
        summary = json.loads((self.output_dir / probe_spec.run_name / "summary.json").read_text())
        cal = summary["results"].get("iso_time_calibration") or {}
        steady_ms = float(cal.get("steady_step_ms") or summary["timing_summary"]["step_total_ms"]["mean"])
        raw_warmup_s = float(cal.get("warmup_overhead_s", 0.0))
        effective_warmup_s = cap_warmup_overhead_s(
            raw_warmup_s,
            compile_model=has_compile,
            budget_seconds=spec.budget_seconds,
        )
        entry = {
            "steady_step_ms": steady_ms,
            "raw_warmup_s": raw_warmup_s,
            "effective_warmup_s": effective_warmup_s,
            "warmup_overhead_s": effective_warmup_s,
            "compile": bool(spec.compile_model),
            "stage1_size": int(stage1_size) if is_s1 else None,
            "peak_vram_gb": float(summary["results"].get("peak_vram_allocated_gb", 0.0)),
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        }
        self.calib_cache[key] = entry
        _atomic_write_json(self.calib_path, self.calib_cache)
        return "probed", {"key": key, **entry}

    def ensure_calibrated_steps(self, spec: VOSRunSpec) -> tuple[int, dict[str, Any]]:
        """Probe steady step_ms & warmup overhead (or reuse calibration_cache.json) to lock steps.

        When `spec.prog_res_frac > 0`, probes BOTH Stage-2 (`512^2`, `ms_s2`) and Stage-1
        (`--prog-res-frac 1.0 --prog-res-size <size>`, `12` steps -> `ms_s1`), blending
        `blended_ms = frac * ms_s1 + (1 - frac) * ms_s2` and deducting switch + cold-JIT
        warmup overhead so full `600.0 s` runs finish comfortably `<= 600.0 s`!
        """
        if spec.steps is not None:
            return int(spec.steps), {"source": "explicit_steps", "steps": int(spec.steps)}

        if float(spec.self_calibrate_budget) > 0.0:
            # In-loop `SelfCalibratingStepBudget` eliminates separate calibration probe launches!
            # Estimate realistic initial steps (~155 ms/step on B300) so `warmup_steps = round(init_steps * warmup_frac)`
            # scales cleanly for both 120s (~774 steps -> 62 warmup) and 600s (~3871 steps -> 310 warmup) runs.
            init_steps = max(200, int(round(float(spec.self_calibrate_budget) / 0.155)))
            return init_steps, {
                "source": "self_calibrate",
                "target_budget_s": float(spec.self_calibrate_budget),
                "calibrated_steps": init_steps,
            }

        has_compile = bool(spec.compile_model or spec.compile_conv_heads)
        if spec.prog_res_stages:
            stages_3d = _parse_prog_res_stages_3d_spec(spec.prog_res_stages)
            stage_mbs_list = _parse_prog_res_mbs_for_calib(
                spec.prog_res_mbs, len(stages_3d), int(spec.micro_batch_size)
            )
            blended_ms = 0.0
            raw_warmup_s = 0.0
            stage_sources: list[str] = []
            stage_timings: dict[str, float] = {}
            last_info: dict[str, Any] = {}
            for (hw, t_st, frac), st_mbs in zip(stages_3d, stage_mbs_list):
                s_src, s_info = self._probe_or_load_stage_timing(
                    spec,
                    stage1_size=(None if int(hw) >= 512 else int(hw)),
                    stage_t_len=(int(t_st) if int(t_st) != 8 else None),
                    stage_mbs=(int(st_mbs) if spec.prog_res_mbs else None),
                )
                s_ms = float(s_info["steady_step_ms"])
                blended_ms += float(frac) * s_ms
                raw_warmup_s = max(raw_warmup_s, float(s_info["raw_warmup_s"]))
                stage_sources.append(s_src)
                st_key = f"hw_{int(hw)}_t{int(t_st)}_mbs{int(st_mbs)}_ms" if (int(t_st) != 8 or spec.prog_res_mbs) else f"hw_{int(hw)}_ms"
                stage_timings[st_key] = s_ms
                last_info = s_info
            effective_warmup_s = cap_warmup_overhead_s(
                raw_warmup_s,
                compile_model=has_compile,
                budget_seconds=spec.budget_seconds,
            )
            n_switches = max(0, len(stages_3d) - 1)
            cold_extra_s = (
                COLD_JIT_PROG_RES_EXTRA_OVERHEAD_S * n_switches
                if (float(spec.budget_seconds) >= 300.0 and raw_warmup_s > MAX_EAGER_WARMUP_OVERHEAD_S)
                else 0.0
            )
            switch_overhead_s = PROG_RES_SWITCH_OVERHEAD_S * n_switches + cold_extra_s
            total_warmup_s = effective_warmup_s + switch_overhead_s
            steps = compute_calibrated_steps(
                spec.budget_seconds,
                blended_ms,
                total_warmup_s,
                safety_margin=self.safety_margin,
            )
            source = (
                "dry_run_estimate"
                if "dry_run_estimate" in stage_sources
                else ("cache" if all(s == "cache" for s in stage_sources) else "probed")
            )
            return steps, {
                "source": source,
                **last_info,
                "prog_res_stages": spec.prog_res_stages,
                "stage_timings": stage_timings,
                "switch_overhead_s": switch_overhead_s,
                "blended_step_ms": blended_ms,
                "steady_step_ms": blended_ms,
                "raw_warmup_s": raw_warmup_s,
                "effective_warmup_s": effective_warmup_s,
                "warmup_overhead_s": total_warmup_s,
                "calibrated_steps": steps,
            }

        src_s2, info_s2 = self._probe_or_load_stage_timing(spec, stage1_size=None)
        ms_s2 = float(info_s2["steady_step_ms"])
        raw_warmup_s = float(info_s2["raw_warmup_s"])
        effective_warmup_s = float(info_s2["effective_warmup_s"])

        prog_frac = float(spec.prog_res_frac)
        if prog_frac > 0.0 and int(spec.prog_res_size) > 0:
            frac = max(0.0, min(1.0, prog_frac))
            src_s1, info_s1 = self._probe_or_load_stage_timing(spec, stage1_size=int(spec.prog_res_size))
            ms_s1 = float(info_s1["steady_step_ms"])
            raw_warmup_s = max(raw_warmup_s, float(info_s1["raw_warmup_s"]))
            effective_warmup_s = cap_warmup_overhead_s(
                raw_warmup_s,
                compile_model=has_compile,
                budget_seconds=spec.budget_seconds,
            )
            blended_ms = frac * ms_s1 + (1.0 - frac) * ms_s2
            cold_extra_s = (
                COLD_JIT_PROG_RES_EXTRA_OVERHEAD_S
                if (float(spec.budget_seconds) >= 300.0 and raw_warmup_s > MAX_EAGER_WARMUP_OVERHEAD_S)
                else 0.0
            )
            switch_overhead_s = PROG_RES_SWITCH_OVERHEAD_S + cold_extra_s
            total_warmup_s = effective_warmup_s + switch_overhead_s
            steps = compute_calibrated_steps(
                spec.budget_seconds,
                blended_ms,
                total_warmup_s,
                safety_margin=self.safety_margin,
            )
            source = (
                "dry_run_estimate"
                if ("dry_run_estimate" in (src_s1, src_s2))
                else ("cache" if (src_s1 == "cache" and src_s2 == "cache") else "probed")
            )
            if not self.dry_run:
                print(
                    f"[calib {source} prog_res] {spec.run_name}: "
                    f"s1({int(spec.prog_res_size)})={ms_s1:.1f}ms s2(512)={ms_s2:.1f}ms "
                    f"frac={frac:.2f} -> blended={blended_ms:.1f}ms "
                    f"warmup={effective_warmup_s:.2f}s+switch={switch_overhead_s:.2f}s "
                    f"-> steps={steps} (budget={spec.budget_seconds:.1f}s)",
                    flush=True,
                )
            return steps, {
                "source": source,
                **info_s2,
                "stage1_key": info_s1["key"],
                "stage1_step_ms": ms_s1,
                "stage2_step_ms": ms_s2,
                "prog_res_frac": frac,
                "prog_res_size": int(spec.prog_res_size),
                "switch_overhead_s": switch_overhead_s,
                "blended_step_ms": blended_ms,
                "steady_step_ms": blended_ms,
                "raw_warmup_s": raw_warmup_s,
                "effective_warmup_s": effective_warmup_s,
                "warmup_overhead_s": total_warmup_s,
                "calibrated_steps": steps,
            }

        steps = compute_calibrated_steps(
            spec.budget_seconds,
            ms_s2,
            effective_warmup_s,
            safety_margin=self.safety_margin,
        )
        if not self.dry_run:
            lbl = "calib cache" if src_s2 == "cache" else "calib probe"
            print(
                f"[{lbl}] {spec.run_name}: steady={ms_s2:.1f}ms "
                f"raw_warmup_s={raw_warmup_s:.2f}s effective_warmup_s={effective_warmup_s:.2f}s "
                f"-> steps={steps} (budget={spec.budget_seconds:.1f}s)",
                flush=True,
            )
        return steps, {
            "source": src_s2,
            **info_s2,
            "calibrated_steps": steps,
        }

    def execute_run(
        self,
        spec: VOSRunSpec,
        *,
        calibrate_budget_s: float = 0.0,
        allow_failure: bool = False,
    ) -> dict[str, Any] | None:
        if not self._matches_filter(spec.run_name):
            return None

        run_train_manifest = (
            str(Path(spec.train_manifest).resolve())
            if spec.train_manifest
            else self.pinned["train_manifest"]
        )
        run_train_sha = (
            compute_file_sha256(Path(run_train_manifest))
            if (spec.train_manifest and Path(run_train_manifest).is_file())
            else self.pinned["train_manifest_sha256"]
        )

        run_dir = self.output_dir / spec.run_name
        if self.resume and not self.dry_run:
            ok, existing = is_valid_completed_run(
                run_dir,
                expected_train_sha=run_train_sha,
                expected_val_sha=self.pinned["val_manifest_sha256"],
                require_eval=not spec.skip_final_eval,
                expected_spec=spec,
                expected_nproc=self.nproc,
                require_fingerprint=True,
            )
            if ok and existing is not None:
                m = extract_run_metrics(existing)
                m["phase"] = spec.phase
                m["aux_lr_custom"] = bool(spec.aux_lr_custom)
                print(
                    f"[resume] skipping completed {spec.run_name}: "
                    f"EMA J&F={m['ema_jf']} wall={m['train_wall_clock_s']:.1f}s",
                    flush=True,
                )
                return m

        steps, cal_info = self.ensure_calibrated_steps(spec)
        eff_spec = VOSRunSpec(**{**asdict(spec), "steps": steps})
        cmd = build_torchrun_command(
            eff_spec,
            output_dir=self.output_dir,
            train_manifest=run_train_manifest,
            val_manifest=self.pinned["val_manifest"],
            nproc=self.nproc,
            master_port=self._next_port(),
            torchrun_bin=self.torchrun_bin,
            calibrate_budget_s=calibrate_budget_s,
        )
        if self.dry_run:
            print(
                f"[dry-run {spec.phase}] {spec.run_name} ({spec.model_preset} / {spec.optimizer}, "
                f"mbs={spec.micro_batch_size}, ga={spec.grad_accum}, compile={spec.compile_model}, "
                f"film={spec.film_mode or 'auto'}, steps={steps}, budget={spec.budget_seconds:.1f}s): "
                f"{shlex.join(cmd)}",
                flush=True,
            )
            return {
                "status": "dry_run",
                "run_name": spec.run_name,
                "phase": spec.phase,
                "model_preset": spec.model_preset,
                "optimizer": spec.optimizer,
                "micro_batch_size": spec.micro_batch_size,
                "grad_accum": spec.grad_accum,
                "compile": spec.compile_model,
                "film_mode": spec.film_mode or "auto",
                "steps": steps,
                "budget_seconds": spec.budget_seconds,
                "dry_run": True,
                "cmd": cmd,
                "calibration": cal_info,
            }

        log_path = run_dir / "stdout.log"
        rc = _run_subprocess_guarded(
            cmd,
            log_path=log_path,
            env=_make_ddp_env(),
        )
        if rc != 0:
            if allow_failure:
                log_tail = ""
                if log_path.is_file():
                    log_tail = log_path.read_text(encoding="utf-8", errors="replace")[-4000:]
                is_oom = ("OutOfMemoryError" in log_tail) or ("CUDA out of memory" in log_tail)
                status = "oom" if is_oom else "failed"
                print(
                    f"[{spec.phase}] {status.upper()} on {spec.run_name} "
                    f"(mbs={spec.micro_batch_size}, ga={spec.grad_accum}, rc={rc}) — skipping",
                    flush=True,
                )
                return {
                    "status": status,
                    "returncode": rc,
                    "run_name": spec.run_name,
                    "phase": spec.phase,
                    "model_preset": spec.model_preset,
                    "optimizer": spec.optimizer,
                    "micro_batch_size": spec.micro_batch_size,
                    "grad_accum": spec.grad_accum,
                    "compile": spec.compile_model,
                    "film_mode": spec.film_mode or "auto",
                    "harmonic_clips_per_s": 0.0,
                    "projected_budget_clips": 0,
                    "step_total_ms": 0.0,
                    "peak_vram_gb": 0.0,
                }
            raise RuntimeError(f"Run failed (rc={rc}): {spec.run_name}")
        summary = json.loads((run_dir / "summary.json").read_text())
        try:
            fp_val = compute_spec_recipe_fingerprint(
                spec,
                train_manifest_sha256=run_train_sha,
                val_manifest_sha256=self.pinned["val_manifest_sha256"],
                nproc=self.nproc,
            )
            _, lw_sha_done = _resolve_opt_manifest_sig(spec.long_window_manifest)
            (run_dir / "study_recipe_fingerprint.json").write_text(
                json.dumps(
                    {
                        "fingerprint_version": 2,
                        "recipe_fingerprint": fp_val,
                        "nproc": int(self.nproc),
                        "train_manifest_sha256": run_train_sha,
                        "val_manifest_sha256": self.pinned["val_manifest_sha256"],
                        "long_window_manifest_sha256": lw_sha_done,
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
        except Exception:
            pass
        m = extract_run_metrics(summary)
        m["phase"] = spec.phase
        m["aux_lr_custom"] = bool(spec.aux_lr_custom)
        if not m["sum_ratio_ok"]:
            print(
                f"[WARN] Hook/timing sum_ratio={m['sum_ratio']:.4f} > 1.05 on {spec.run_name}!",
                flush=True,
            )
        return m


# ---------------------------------------------------------------------------
# Phase Plan Builders (Cleanly Testable on CPU!)
# ---------------------------------------------------------------------------


def load_shape_profiles(output_dir: Path) -> dict[str, dict[str, Any]]:
    p = output_dir / "shape_perf_profiles.json"
    if not p.is_file():
        return {}
    return json.loads(p.read_text()).get("best_by_preset", {})


def load_tuned_hparams(output_dir: Path) -> dict[str, Any]:
    p = output_dir / "tuned_hparams.json"
    return json.loads(p.read_text()) if p.is_file() else {}


def load_gen2_full_summary(output_dir: Path) -> dict[str, Any]:
    p = output_dir / "gen2_full_summary.json"
    return json.loads(p.read_text()) if p.is_file() else {}


def load_custom_summary(output_dir: Path, gen_name: str) -> dict[str, Any]:
    p = output_dir / f"{gen_name}_summary.json"
    return json.loads(p.read_text()) if p.is_file() else {}


def merge_runs_by_name(
    existing_runs: Sequence[dict[str, Any]],
    new_runs: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Wave-safe merge of run records keyed by `run_name` (updates re-runs, preserves prior shapes)."""
    merged: dict[str, dict[str, Any]] = {}
    order: list[str] = []
    for r in existing_runs:
        rn = str(r.get("run_name") or "")
        if not rn:
            continue
        if rn not in merged:
            order.append(rn)
        merged[rn] = dict(r)
    for r in new_runs:
        rn = str(r.get("run_name") or "")
        if not rn:
            continue
        if rn not in merged:
            order.append(rn)
        merged[rn] = dict(r)
    return [merged[rn] for rn in order]


def build_bench_shapes_specs(
    presets: Sequence[str],
    *,
    bs_grid: Sequence[int] = (4, 8, 12, 16),
    compile_grid: Sequence[bool] = (False, True),
    film_modes: Sequence[str] = ("auto",),
    matched_effective_mbs: int = 16,
    budget_seconds: float = DEFAULT_FULL_BUDGET_S,
    optimizer: str = "normuon",
) -> list[VOSRunSpec]:
    """Build B300 HBM3e utilization sweep across `mbs`, `grad_accum` matched batches, `compile`, and `film_mode`."""
    specs: list[VOSRunSpec] = []
    seen: set[tuple[str, int, int, bool, str]] = set()

    def _add(preset: str, bs: int, ga: int, comp: bool, fm: str) -> None:
        key = (preset, int(bs), int(ga), bool(comp), str(fm))
        if key in seen:
            return
        seen.add(key)
        ctag = "c1" if comp else "c0"
        gatag = f"_ga{ga}" if ga > 1 else ""
        fmtag = f"_f{fm}" if fm != "auto" else ""
        specs.append(
            VOSRunSpec(
                run_name=f"bench_{preset}_bs{bs}{gatag}_{ctag}{fmtag}",
                phase="bench_shapes",
                model_preset=preset,
                optimizer=optimizer,
                lr=DEFAULT_BASE_LRS.get(optimizer, 1.5e-2),
                aux_lr=1.0e-3 if optimizer != "adamw" else None,
                micro_batch_size=int(bs),
                grad_accum=int(ga),
                compile_model=bool(comp),
                film_mode=None if fm == "auto" else str(fm),
                budget_seconds=float(budget_seconds),
                steps=BENCH_PROBE_STEPS,
                skip_final_eval=True,
                optimizer_kwargs=dict(DEFAULT_OPT_KWARGS.get(optimizer, {})),
            )
        )

    for preset in presets:
        for fm in film_modes:
            # 1. Peak raw throughput sweep at grad_accum=1 across mbs_grid x compile_grid
            for bs in bs_grid:
                for comp in compile_grid:
                    _add(preset, int(bs), 1, bool(comp), str(fm))
            # 2. Matched effective batch comparison (e.g., mbs=4,ga=4 and mbs=8,ga=2 vs mbs=16,ga=1)
            if matched_effective_mbs > 0:
                for bs in bs_grid:
                    bs_i = int(bs)
                    if bs_i > 0 and matched_effective_mbs > bs_i and matched_effective_mbs % bs_i == 0:
                        ga = matched_effective_mbs // bs_i
                        _add(preset, bs_i, ga, False, str(fm))
    return specs


def summarize_bench_shapes(
    runs: Sequence[dict[str, Any]],
    *,
    pinned: dict[str, Any],
    budget_seconds: float = DEFAULT_FULL_BUDGET_S,
) -> dict[str, Any]:
    """Select peak iso-time B300 config per preset (handling OOM gracefully)."""
    best_by_preset: dict[str, dict[str, Any]] = {}
    best_ga1_by_preset: dict[str, dict[str, Any]] = {}
    oom_configs: list[dict[str, Any]] = []

    def _score(r: dict[str, Any]) -> tuple[int, float]:
        # Maximize projected clips within budget_seconds (accounts for compile warmup overhead!),
        # breaking ties by steady-state harmonic clips/s.
        return (int(r.get("projected_budget_clips", 0)), float(r.get("harmonic_clips_per_s", 0.0)))

    def _entry(r: dict[str, Any]) -> dict[str, Any]:
        return {
            "run_name": r.get("run_name"),
            "micro_batch_size": int(r.get("micro_batch_size", 4)),
            "grad_accum": int(r.get("grad_accum", 1)),
            "compile": bool(r.get("compile", False)),
            "film_mode": str(r.get("film_mode", "auto")),
            "projected_budget_clips": int(r.get("projected_budget_clips", 0)),
            "harmonic_clips_per_s": float(r.get("harmonic_clips_per_s", 0.0)),
            "step_total_ms": float(r.get("step_total_ms", 0.0)),
            "warmup_overhead_s": float(r.get("warmup_overhead_s", 0.0)),
            "peak_vram_gb": float(r.get("peak_vram_gb", 0.0)),
        }

    for r in runs:
        if r.get("status", "ok") != "ok":
            oom_configs.append(
                {
                    "run_name": r.get("run_name"),
                    "model_preset": r.get("model_preset"),
                    "micro_batch_size": r.get("micro_batch_size"),
                    "grad_accum": r.get("grad_accum"),
                    "compile": r.get("compile"),
                    "film_mode": r.get("film_mode", "auto"),
                    "status": r.get("status"),
                }
            )
            continue
        pr = str(r["model_preset"])
        cur = best_by_preset.get(pr)
        if cur is None or _score(r) > (int(cur["projected_budget_clips"]), float(cur["harmonic_clips_per_s"])):
            best_by_preset[pr] = _entry(r)
        if int(r.get("grad_accum", 1)) == 1:
            cur1 = best_ga1_by_preset.get(pr)
            if cur1 is None or _score(r) > (int(cur1["projected_budget_clips"]), float(cur1["harmonic_clips_per_s"])):
                best_ga1_by_preset[pr] = _entry(r)

    return {
        "pinned": pinned,
        "budget_seconds": float(budget_seconds),
        "best_by_preset": best_by_preset,
        "best_ga1_by_preset": best_ga1_by_preset,
        "oom_configs": oom_configs,
        "runs": list(runs),
    }


def parse_preset_mbs_overrides(raw: str) -> dict[str, int]:
    """Parse `--preset-mbs-overrides` like `'stream_mem=8,hyena_eomt=8'`."""
    out: dict[str, int] = {}
    if not raw or not raw.strip():
        return out
    for part in raw.split(","):
        tok = part.strip()
        if not tok:
            continue
        if "=" not in tok:
            raise ValueError(f"Invalid --preset-mbs-overrides item {tok!r}; expected 'preset=mbs'")
        k, v = tok.split("=", 1)
        mbs = int(v.strip())
        if mbs <= 0:
            raise ValueError(f"micro_batch_size override for {k!r} must be positive, got {mbs}")
        out[k.strip()] = mbs
    return out


def parse_extra_gen1_variants(raw: str) -> list[dict[str, Any]]:
    """Parse `--extra-gen1-variants` like `'iso_bal_1408_3to1:film=none,pyra_hhaa:film=none'`."""
    variants: list[dict[str, Any]] = []
    if not raw or not raw.strip():
        return variants
    for part in raw.split(","):
        tok = part.strip()
        if not tok:
            continue
        if ":" not in tok:
            raise ValueError(
                f"Invalid --extra-gen1-variants entry {tok!r}; expected 'preset:k=v' (e.g. 'pyra_hhaa:film=none')"
            )
        preset, kv_str = tok.split(":", 1)
        entry: dict[str, Any] = {"preset": preset.strip()}
        for kv in kv_str.split(";"):
            kv = kv.strip()
            if not kv:
                continue
            if "=" not in kv:
                raise ValueError(f"Invalid variant option {kv!r} in {tok!r}; expected key=value")
            k, v = kv.split("=", 1)
            k_low = k.strip().lower()
            v_str = v.strip()
            if k_low in ("film", "film_mode"):
                entry["film_mode"] = v_str
            elif k_low in ("mbs", "bs", "micro_batch_size"):
                entry["micro_batch_size"] = int(v_str)
            elif k_low in ("ga", "grad_accum"):
                entry["grad_accum"] = int(v_str)
            elif k_low in ("compile", "c"):
                entry["compile"] = v_str.lower() in ("1", "true", "yes")
            elif k_low in ("opt", "optimizer"):
                entry["optimizer"] = v_str
            elif k_low == "lr":
                entry["lr"] = float(v_str)
            else:
                raise ValueError(f"Unknown --extra-gen1-variants option {k!r} in {tok!r}")
        variants.append(entry)
    return variants


def apply_runtime_overrides(
    specs: Sequence[VOSRunSpec],
    *,
    force_mbs: int = 0,
    force_no_compile: bool = False,
    preset_mbs_overrides: dict[str, int] | None = None,
) -> list[VOSRunSpec]:
    """Apply explicit CLI batch-size and compile overrides cleanly across specs."""
    pmap = preset_mbs_overrides or {}
    out: list[VOSRunSpec] = []
    for s in specs:
        d = asdict(s)
        if force_mbs and int(force_mbs) > 0:
            d["micro_batch_size"] = int(force_mbs)
            d["grad_accum"] = 1
        if s.model_preset in pmap:
            d["micro_batch_size"] = int(pmap[s.model_preset])
            d["grad_accum"] = 1
        if force_no_compile:
            d["compile_model"] = False
        out.append(VOSRunSpec(**d))
    return out


def build_gen1_arch_specs(
    presets: Sequence[str] | None,
    *,
    budget_seconds: float = DEFAULT_GEN1_BUDGET_S,
    optimizer: str = "normuon",
    shape_profiles: dict[str, dict[str, Any]] | None = None,
    dataset_weights: str = "natural",
    extra_val_manifest: str | None = None,
    extra_variants: Sequence[dict[str, Any]] | None = None,
) -> list[VOSRunSpec]:
    profiles = shape_profiles or {}
    preset_list = list(presets) if presets else [p["preset"] for p in GEN1_ARCH_PRESETS]
    specs: list[VOSRunSpec] = []
    for preset in preset_list:
        prof = profiles.get(preset, {})
        bs = int(prof.get("micro_batch_size", 4))
        ga = int(prof.get("grad_accum", 1))
        comp = bool(prof.get("compile", False))
        fm = prof.get("film_mode")
        fm_opt = None if (not fm or fm == "auto") else str(fm)
        specs.append(
            VOSRunSpec(
                run_name=f"gen1_{preset}_{optimizer}",
                phase="gen1_arch",
                model_preset=preset,
                optimizer=optimizer,
                lr=DEFAULT_BASE_LRS.get(optimizer, 1.5e-2),
                aux_lr=1.0e-3 if optimizer != "adamw" else None,
                micro_batch_size=bs,
                grad_accum=ga,
                compile_model=comp,
                film_mode=fm_opt,
                dataset_weights=dataset_weights,
                extra_val_manifest=extra_val_manifest,
                budget_seconds=budget_seconds,
                optimizer_kwargs=dict(DEFAULT_OPT_KWARGS.get(optimizer, {})),
            )
        )
    for var in (extra_variants or ()):
        preset = str(var["preset"])
        prof = profiles.get(preset, {})
        opt = str(var.get("optimizer", optimizer))
        bs = int(var.get("micro_batch_size", prof.get("micro_batch_size", 4)))
        ga = int(var.get("grad_accum", prof.get("grad_accum", 1)))
        comp = bool(var.get("compile", prof.get("compile", False)))
        fm = var.get("film_mode", prof.get("film_mode"))
        fm_opt = None if (not fm or fm == "auto") else str(fm)
        tags: list[str] = []
        if "film_mode" in var:
            tags.append(f"f{var['film_mode']}")
        if "micro_batch_size" in var:
            tags.append(f"bs{bs}")
        if "compile" in var:
            tags.append("c1" if comp else "c0")
        tag_s = ("_" + "_".join(tags)) if tags else "_var"
        specs.append(
            VOSRunSpec(
                run_name=f"gen1_{preset}{tag_s}_{opt}",
                phase="gen1_arch",
                model_preset=preset,
                optimizer=opt,
                lr=float(var.get("lr", DEFAULT_BASE_LRS.get(opt, 1.5e-2))),
                aux_lr=1.0e-3 if opt != "adamw" else None,
                micro_batch_size=bs,
                grad_accum=ga,
                compile_model=comp,
                film_mode=fm_opt,
                dataset_weights=dataset_weights,
                extra_val_manifest=extra_val_manifest,
                budget_seconds=budget_seconds,
                optimizer_kwargs=dict(DEFAULT_OPT_KWARGS.get(opt, {})),
            )
        )
    return specs


def format_lr_tag(lr: float) -> str:
    """Collision-free filesystem tag for LR values (e.g. 1.2e-2 -> '0p012', 4e-4 -> '0p0004')."""
    return f"{float(lr):.2g}".replace("+", "").replace("-0", "-").replace(".", "p")


def clamp_shape_aux_lr(best_adamw_lr: float | None, *, default: float = 9.0e-4) -> float:
    """Derive per-shape aux AdamW LR from best AdamW LR, clamped to [9e-4, 1.6e-3].

    Floor at 9e-4 (`#266`/`#267`): trunk-limited full-model AdamW (lr <= 4e-4) under-trains
    the ConvNeXt stem / FPN pixel decoder / HyenaND SIREN kernels when matrix optimizers
    stabilize the trunk (`aux_lr=9e-4` beat `6e-4` by +1.81 J&F pts).
    """
    if best_adamw_lr is None or not math.isfinite(float(best_adamw_lr)) or float(best_adamw_lr) <= 0.0:
        return float(default)
    return float(max(9.0e-4, min(1.6e-3, float(best_adamw_lr))))


def tune_rank_key(r: dict[str, Any]) -> tuple[int, int, float]:
    """Rank gen2_tune candidates: strictly prefer 0 loss spikes, then highest max(Raw, EMA) J&F."""
    spikes = int(r.get("loss_spike_count", 0))
    score = float(r.get("max_jf") if r.get("max_jf") is not None else (r.get("best_jf") or -1.0))
    return (1 if spikes == 0 else 0, -spikes, score)


def build_gen2_tune_lr_specs(
    preset: str,
    opt: str,
    *,
    budget_seconds: float = DEFAULT_TUNE_BUDGET_S,
    shape_profiles: dict[str, dict[str, Any]] | None = None,
    aux_lr: float = 9.0e-4,
    dataset_weights: str = "natural",
    extra_val_manifest: str | None = None,
) -> list[VOSRunSpec]:
    prof = (shape_profiles or {}).get(preset, {})
    bs = int(prof.get("micro_batch_size", 4))
    ga = int(prof.get("grad_accum", 1))
    comp = bool(prof.get("compile", False))
    fm = prof.get("film_mode")
    fm_opt = None if (not fm or fm == "auto") else str(fm)
    base_wd = float(DEFAULT_BASE_WDS.get(opt, 0.05))
    specs: list[VOSRunSpec] = []
    for lr in DEFAULT_TUNE_LR_GRIDS.get(opt, [DEFAULT_BASE_LRS.get(opt, 1e-3)]):
        lr_tag = format_lr_tag(lr)
        specs.append(
            VOSRunSpec(
                run_name=f"tune_{preset}_{opt}_lr{lr_tag}",
                phase="gen2_tune",
                model_preset=preset,
                optimizer=opt,
                lr=float(lr),
                aux_lr=None if opt == "adamw" else float(aux_lr),
                weight_decay=base_wd,
                micro_batch_size=bs,
                grad_accum=ga,
                compile_model=comp,
                film_mode=fm_opt,
                dataset_weights=dataset_weights,
                extra_val_manifest=extra_val_manifest,
                budget_seconds=budget_seconds,
                ema_decays=DEFAULT_EMA_DECAYS_SCREEN,
                optimizer_kwargs=dict(DEFAULT_OPT_KWARGS.get(opt, {})),
                aux_lr_custom=False,
            )
        )
    return specs


def build_gen2_tune_secondary_specs(
    preset: str,
    opt: str,
    *,
    winning_lr: float,
    budget_seconds: float = DEFAULT_TUNE_BUDGET_S,
    shape_profiles: dict[str, dict[str, Any]] | None = None,
    aux_lr: float = 9.0e-4,
    dataset_weights: str = "natural",
    extra_val_manifest: str | None = None,
) -> list[VOSRunSpec]:
    prof = (shape_profiles or {}).get(preset, {})
    bs = int(prof.get("micro_batch_size", 4))
    ga = int(prof.get("grad_accum", 1))
    comp = bool(prof.get("compile", False))
    fm = prof.get("film_mode")
    fm_opt = None if (not fm or fm == "auto") else str(fm)
    base_wd = float(DEFAULT_BASE_WDS.get(opt, 0.05))
    specs: list[VOSRunSpec] = []
    for ktag, ov in SECONDARY_KNOB_SWEEPS.get(opt, []):
        okw = dict(DEFAULT_OPT_KWARGS.get(opt, {}))
        okw.update(ov.get("optimizer_kwargs", {}))
        aux_mult = float(ov.get("aux_lr_mult", 1.0))
        eff_aux = None if opt == "adamw" else float(aux_lr) * aux_mult
        specs.append(
            VOSRunSpec(
                run_name=f"tune_{preset}_{opt}_{ktag}",
                phase="gen2_tune",
                model_preset=preset,
                optimizer=opt,
                lr=float(ov.get("lr", winning_lr)),
                aux_lr=eff_aux,
                weight_decay=float(ov.get("weight_decay", base_wd)),
                beta2=float(ov["beta2"]) if ov.get("beta2") is not None else None,
                micro_batch_size=bs,
                grad_accum=ga,
                compile_model=comp,
                film_mode=fm_opt,
                dataset_weights=dataset_weights,
                extra_val_manifest=extra_val_manifest,
                budget_seconds=budget_seconds,
                ema_decays=DEFAULT_EMA_DECAYS_SCREEN,
                optimizer_kwargs=okw,
                aux_lr_custom=(opt != "adamw" and abs(aux_mult - 1.0) > 1e-6),
            )
        )
    return specs


def build_gen2_tune_specs(
    shapes: Sequence[str],
    optimizers: Sequence[str],
    *,
    budget_seconds: float = DEFAULT_TUNE_BUDGET_S,
    shape_profiles: dict[str, dict[str, Any]] | None = None,
    aux_lr: float = 9.0e-4,
    include_secondary_knobs: bool = False,
    dataset_weights: str = "natural",
    extra_val_manifest: str | None = None,
) -> list[VOSRunSpec]:
    specs: list[VOSRunSpec] = []
    # Always put adamw first so per-shape aux_lr calibration runs first
    ordered_opts = (["adamw"] if "adamw" in optimizers else []) + [o for o in optimizers if o != "adamw"]
    for preset in shapes:
        for opt in ordered_opts:
            specs.extend(
                build_gen2_tune_lr_specs(
                    preset,
                    opt,
                    budget_seconds=budget_seconds,
                    shape_profiles=shape_profiles,
                    aux_lr=aux_lr,
                    dataset_weights=dataset_weights,
                    extra_val_manifest=extra_val_manifest,
                )
            )
            if include_secondary_knobs:
                specs.extend(
                    build_gen2_tune_secondary_specs(
                        preset,
                        opt,
                        winning_lr=DEFAULT_BASE_LRS.get(opt, 1e-3),
                        budget_seconds=budget_seconds,
                        shape_profiles=shape_profiles,
                        aux_lr=aux_lr,
                        dataset_weights=dataset_weights,
                        extra_val_manifest=extra_val_manifest,
                    )
                )
    return specs


def build_gen2_full_specs(
    shapes: Sequence[str],
    optimizers: Sequence[str],
    *,
    budget_seconds: float = DEFAULT_FULL_BUDGET_S,
    shape_profiles: dict[str, dict[str, Any]] | None = None,
    tuned_hparams: dict[str, Any] | None = None,
    eval_every: int = 0,
    dataset_weights: str = "natural",
    extra_val_manifest: str | None = None,
) -> list[VOSRunSpec]:
    profiles = shape_profiles or {}
    tuned_map = (tuned_hparams or {}).get("best_by_shape_and_optimizer", {})
    aux_by_shape = (tuned_hparams or {}).get("aux_lr_by_shape", {})

    specs: list[VOSRunSpec] = []
    for preset in shapes:
        prof = profiles.get(preset, {})
        bs = int(prof.get("micro_batch_size", 4))
        ga = int(prof.get("grad_accum", 1))
        comp = bool(prof.get("compile", False))
        fm = prof.get("film_mode")
        fm_opt = None if (not fm or fm == "auto") else str(fm)
        for opt in optimizers:
            hp = tuned_map.get(f"{preset}::{opt}", {})
            lr = float(hp.get("lr", DEFAULT_BASE_LRS.get(opt, 1e-3)))
            if opt == "adamw":
                aux_lr = None
            elif hp.get("aux_lr_custom") and hp.get("aux_lr") is not None:
                aux_lr = float(hp["aux_lr"])
            elif preset in aux_by_shape:
                aux_lr = clamp_shape_aux_lr(float(aux_by_shape[preset]))
            elif hp.get("aux_lr") is not None:
                aux_lr = float(hp["aux_lr"])
            else:
                aux_lr = 9.0e-4
            wd = float(hp.get("weight_decay", DEFAULT_BASE_WDS.get(opt, 0.05)))
            beta2 = float(hp["beta2"]) if hp.get("beta2") is not None else None
            opt_kw = dict(DEFAULT_OPT_KWARGS.get(opt, {}))
            opt_kw.update(hp.get("optimizer_kwargs", {}))
            specs.append(
                VOSRunSpec(
                    run_name=f"full_{preset}_{opt}",
                    phase="gen2_full",
                    model_preset=preset,
                    optimizer=opt,
                    lr=lr,
                    aux_lr=aux_lr,
                    weight_decay=wd,
                    beta2=beta2,
                    micro_batch_size=bs,
                    grad_accum=ga,
                    compile_model=comp,
                    film_mode=fm_opt,
                    dataset_weights=dataset_weights,
                    extra_val_manifest=extra_val_manifest,
                    budget_seconds=budget_seconds,
                    eval_every=eval_every,
                    ema_decays=DEFAULT_EMA_DECAYS_FULL,
                    optimizer_kwargs=opt_kw,
                )
            )
    return specs


def load_custom_spec_file(
    spec_file: Path,
    default_budget_s: float,
    *,
    default_dataset_weights: str = "natural",
    default_extra_val_manifest: str | None = None,
) -> tuple[str, list[VOSRunSpec]]:
    data = json.loads(spec_file.read_text())
    gen_name = str(data.get("generation", spec_file.stem))
    base_defaults: dict[str, Any] = dict(data.get("defaults") or {})
    # Allow Gen 3 defaults either at top-level or inside `defaults: {...}`
    for k, v in data.items():
        if k not in ("generation", "runs", "defaults") and k not in base_defaults:
            base_defaults[k] = v

    def _get(item: dict[str, Any], key: str, fallback: Any = None) -> Any:
        if key in item and item[key] is not None:
            return item[key]
        if key in base_defaults and base_defaults[key] is not None:
            return base_defaults[key]
        return fallback

    base_budget = float(base_defaults.get("budget_seconds", default_budget_s))
    base_dw = str(base_defaults.get("dataset_weights", default_dataset_weights))
    base_evm = base_defaults.get("extra_val_manifest", default_extra_val_manifest)
    base_extra_args = list(base_defaults.get("extra_args") or [])

    specs: list[VOSRunSpec] = []
    for item in data["runs"]:
        evm = item.get("extra_val_manifest", base_evm)
        opt_name = str(item["optimizer"])
        run_budget = float(_get(item, "budget_seconds", base_budget))
        inherit_opt_kw = bool(_get(item, "inherit_default_opt_kwargs", False))
        opt_kw: dict[str, Any] = dict(DEFAULT_OPT_KWARGS.get(opt_name, {})) if inherit_opt_kw else {}
        opt_kw.update(dict(base_defaults.get("optimizer_kwargs") or {}))
        opt_kw.update(dict(item.get("optimizer_kwargs") or {}))
        # Fold ergonomic Gen 4 optimizer shorthand keys cleanly into `--optimizer-kwargs` JSON
        for src_k, dst_k, caster in (
            ("mup_gamma", "mup_gamma", float),
            ("ns_mode", "ns_mode", str),
            ("conv_normuon", "aux_conv_normuon", bool),
            ("aux_conv_normuon", "aux_conv_normuon", bool),
            ("aux_opt_mode", "aux_opt_mode", str),
            ("mlp_lr", "mlp_lr", float),
            ("mlp_wd", "mlp_wd", float),
            ("q_poles", "q_poles", int),
            ("precond_lr", "precond_lr", float),
            ("max_size_triangular", "max_size_triangular", int),
        ):
            val = _get(item, src_k, None)
            if val is not None:
                opt_kw[dst_k] = caster(val)
        aux_caut_val = _get(item, "aux_cautious", None)
        if aux_caut_val is not None and _get(item, "aux_opt_mode", None) is None:
            opt_kw["aux_opt_mode"] = "cautious_adamw" if bool(aux_caut_val) else "adamw"

        loss_kw: dict[str, Any] = dict(base_defaults.get("loss_kwargs") or {})
        loss_kw.update(dict(item.get("loss_kwargs") or {}))

        mod_kw: dict[str, Any] = dict(base_defaults.get("model_overrides") or {})
        mod_kw.update(dict(base_defaults.get("model_kwargs") or {}))
        mod_kw.update(dict(item.get("model_overrides") or {}))
        mod_kw.update(dict(item.get("model_kwargs") or {}))

        aux_lr_val = _get(item, "aux_lr", None)
        beta2_val = _get(item, "beta2", None)
        min_lr_val = _get(item, "min_lr_ratio", None)
        steps_val = _get(item, "steps", None)
        film_val = _get(item, "film_mode", None)
        hyena_be = _get(item, "hyena_backend", None)
        occ_gate = _get(item, "occ_gate_thresh", _get(item, "occ_gate_threshold", 0.0))
        cl2d = bool(_get(item, "channels_last_2d", _get(item, "channels_last_conv", False)))
        cch = bool(_get(item, "compile_conv_heads", _get(item, "compile_regions", False)))
        zclip_zmax = _get(item, "zclip_zmax", None)
        zclip_alpha = _get(item, "zclip_alpha", None)
        zclip_max_norm = _get(item, "zclip_max_norm", None)
        grad_clip_val = _get(item, "grad_clip", None)
        aux_w_val = _get(item, "aux_loss_weight", None)
        aux_min_w_val = _get(item, "aux_loss_min_weight", None)
        fp8_min_m_val = _get(item, "fp8_min_m", None)
        fp8_min_feat_val = _get(item, "fp8_min_features", None)
        fp8_grad_dtype_val = _get(item, "fp8_grad_dtype", None)
        fp8_bf16_cd_val = _get(item, "fp8_bf16_cooldown_frac", None)
        occ_cd_floor_val = _get(item, "occ_cooldown_floor", None)
        empty_cd_floor_val = _get(item, "empty_logit_cooldown_floor", None)
        ohem_start_val = _get(item, "ohem_anneal_start", _get(item, "ohem_top_start", None))
        ohem_end_val = _get(item, "ohem_anneal_end", _get(item, "ohem_top_end", None))
        lovasz_w_val = _get(item, "lovasz_weight", None)
        occ_v2_mode = _get(item, "occ_aug_mode", None)
        occ_v2_val = bool(_get(item, "occ_aug_v2", False)) or (
            occ_v2_mode is not None and str(occ_v2_mode).strip().lower() in ("v2", "v2_3way", "3way")
        )
        occ_max_fr_val = _get(item, "occ_max_frames", None)
        hard_dist_val = float(_get(item, "hard_distractor_prob", 0.0))
        bd_tv_val = _get(item, "boundary_tversky_weight", None)
        corr_aux_val = _get(item, "corr_aux_weight", None)
        corr_aux_end_val = _get(item, "corr_aux_weight_end", _get(item, "corr_aux_min_weight", None))
        photo_drift_val = float(_get(item, "frame_photo_drift_prob", _get(item, "per_frame_photo_prob", 0.0)))
        frame_blur_val = float(_get(item, "frame_blur_prob", _get(item, "blur_t_prob", 0.0)))
        occ_sweep_val = _get(item, "occ_gate_sweep", None)
        occ_joint_sweep_val = _get(item, "occ_joint_gamma_sweep", None)
        occ_focal_g_val = _get(item, "occ_focal_gamma", None)
        occ_pos_w_val = _get(item, "occ_pos_weight", None)
        joint_emp_w_val = _get(item, "joint_empty_weight", None)
        empty_max_w_val = _get(item, "empty_max_logit_weight", None)
        occ_detach_val = bool(_get(item, "occ_detach_trunk", False))
        part_drop_val = float(_get(item, "prompt_part_drop_prob", 0.0))
        tiny_zi_val = float(_get(item, "tiny_zoom_in_prob", 0.0))
        sj_prob_val = float(_get(item, "scale_jitter_prob", 0.0))
        sj_range_raw = _get(item, "scale_jitter_range", None)
        if isinstance(sj_range_raw, (list, tuple)) and len(sj_range_raw) == 2:
            sj_range_val: str | None = f"{float(sj_range_raw[0]):g},{float(sj_range_raw[1]):g}"
        elif sj_range_raw is not None and str(sj_range_raw).strip():
            sj_range_val = str(sj_range_raw).strip()
        else:
            sj_range_val = None
        zom_pad_raw = _get(item, "zoom_out_mean_pad", None)
        aniso_ar_val = float(_get(item, "aniso_ar_prob", 0.0))
        anc_mono_raw = _get(item, "anchor_swap_monotonic", None)
        tstride_prob_val = float(_get(item, "temporal_stride_prob", 0.0))
        if "temporal_stride_prob" in item and tstride_prob_val <= 0.0 and "temporal_stride_v2" not in item:
            tstride_v2_val = False
        else:
            tstride_v2_val = bool(_get(item, "temporal_stride_v2", False))
        pr_w_val = _get(item, "pointrend_weight", None)
        eval_vit_val = bool(_get(item, "eval_viterbi", False))
        eval_hb_raw = _get(item, "eval_hmm_bayes", None)
        hb_stay_val = _get(item, "hmm_bayes_stay", _get(item, "hmm_stay_prob", None))
        hb_gamma_val = _get(item, "hmm_bayes_gamma_sweep", _get(item, "hmm_gamma_sweep", None))
        eval_s2l_val = bool(_get(item, "eval_sam2long", False))
        eval_s2l_bo_val = bool(_get(item, "eval_sam2long_best_only", False))
        eval_rz_val = bool(_get(item, "eval_roi_zoom", False))
        rz_mode_val = _get(item, "roi_zoom_mode", None)
        rz_ath_val = _get(item, "roi_zoom_area_thresh", None)
        eval_comp_val = bool(_get(item, "eval_composed_s2l_rz", _get(item, "composed_s2l_rz", False)))
        comp_rz_ath_val = _get(item, "composed_rz_area_thresh", None)
        comp_rz_uth_val = _get(item, "composed_rz_ultra_thresh", None)
        comp_s2l_ma_val = _get(item, "composed_s2l_min_area", None)
        eval_tta_val = bool(_get(item, "eval_tta_hflip", False))
        eval_tta_bo_raw = _get(item, "eval_tta_hflip_best_only", None)
        eval_tta_mode_val = _get(item, "eval_tta_hflip_mode", None)
        dist_w_val = float(_get(item, "distractor_loss_weight", 0.0))
        dist_m_val = _get(item, "distractor_margin", None)
        dist_g_val = _get(item, "distractor_gamma", None)
        dist_r_val = _get(item, "distractor_guard_radius", None)
        dist_cd_val = _get(item, "distractor_cooldown_floor", None)
        ovl_trunk_val = bool(_get(item, "overlap_trunk_opt", _get(item, "stem_opt_overlap", False)))
        unc_w_val = _get(item, "unc_weight", _get(item, "unc_loss_weight", None))
        p1_aux_w_val = _get(item, "pass1_aux_weight", None)
        fgn_raw = _get(item, "fused_gn_gelu", None)
        nvfp4_val = bool(_get(item, "nvfp4_mlp", False))
        nvfp4_min_m_val = _get(item, "nvfp4_min_m", None)
        nvfp4_skip_val = _get(item, "nvfp4_skip_last_n", None)
        nvfp4_qkv_val = bool(_get(item, "nvfp4_qkv", False))
        nvfp4_qkv_min_m_val = _get(item, "nvfp4_qkv_min_m", None)
        nvfp4_qkv_sf_val = _get(item, "nvfp4_qkv_skip_first_n", None)
        nvfp4_qkv_sl_val = _get(item, "nvfp4_qkv_skip_last_n", None)
        crossblock_l2_raw = _get(item, "crossblock_l2", None)
        fp8_sdpa_val = bool(_get(item, "fp8_sdpa", False))
        fp8_sdpa_asym_raw = _get(item, "fp8_sdpa_allow_asym_t8", None)
        fp8_cd_flush_val = _get(item, "fp8_cd_flush_okls", None)
        sprint_cd_val = _get(item, "sprint_dense_cooldown_frac", None)
        sprint_kr_val = _get(item, "sprint_keep_ratio", None)
        t16_man_val = _get(item, "t16_manifest", _get(item, "t16_real_manifest", None))
        t16_mix_val = _get(item, "t16_real_mix_prob", None)
        t16_mode_val = _get(item, "synthetic_t16_mode", None)
        t16_occ_val = _get(item, "t16_occ_aug_prob", None)
        t16_inter_val = _get(item, "t16_t8_interleave_prob", None)
        ema_prox_val = float(_get(item, "ema_prox_gamma", 0.0))
        bcap_val = _get(item, "bucket_cap_mb", None)
        vbs_val = _get(item, "val_batch_size", None)
        tm_val = _get(item, "train_manifest", None)
        prs_val = _get(item, "prog_res_stages", None)
        pr_mbs_val = _get(item, "prog_res_mbs", None)
        pr_lrm_val = _get(item, "prog_res_lr_mults", None)
        occ_sw_val = float(_get(item, "occluder_sweep_prob", 0.0))
        cam_aff_val = float(_get(item, "camera_affine_prob", 0.0))
        aug_aa_raw = _get(item, "aug_downscale_aa", None)
        scb_val = float(_get(item, "self_calibrate_budget", 0.0))
        swa_val = _get(item, "swa_tail_fracs", None)
        sema_raw = _get(item, "sharded_ema", None)
        fzclip_raw = _get(item, "fused_zclip", None)
        fvos_raw = _get(item, "fused_vos_loss", None)
        vcache_raw = _get(item, "val_cache", None)
        hb_svis_val = _get(item, "hmm_bayes_stay_vis", None)
        hb_sabs_val = _get(item, "hmm_bayes_stay_abs", None)
        hb_tvis_val = _get(item, "hmm_bayes_tau_vis", None)
        pslots_val = _get(item, "prefetch_slots", None)
        gmoe_rs_val = _get(item, "gmoe_routed_scale", None)
        gmoe_w2m_val = _get(item, "gmoe_w2_mult", None)
        gmoe_zl_val = _get(item, "gmoe_router_z_loss_coef", None)
        gmoe_rlr_val = _get(item, "gmoe_router_lr", None)
        gmoe_ewd_val = _get(item, "gmoe_expert_wd", None)
        gmoe_elr_val = _get(item, "gmoe_expert_lr", None)
        gmoe_aux_val = _get(item, "gmoe_aux_coef", None)
        gmoe_na_raw = _get(item, "gmoe_norm_affine", None)
        gmoe_ris_val = _get(item, "gmoe_router_init_std", None)
        gmoe_br_val = _get(item, "gmoe_bias_rate", None)
        gmoe_gl_raw = _get(item, "gmoe_use_gluon_fc2_combine_tma", None)
        gmoe_sv2_raw = _get(item, "gmoe_stabilize_v2", None)
        gmoe_ygc_val = _get(item, "gmoe_yg_softcap_c", None)
        sm103_pack_raw = _get(item, "sm103_loss_corr_pack", None)
        sm103_trunk_raw = _get(item, "sm103_trunk_pack", None)
        g1_seam_raw = _get(item, "g1_seam_fusions", None)
        gmoe_bwd_dw_raw = _get(item, "gmoe_bf16_bwd_dw", None)
        g5_elem_raw = _get(item, "g5_elem_fusions", None)
        g8_gmoe_raw = _get(item, "g8_gmoe_opt", None)
        g8_rms_raw = _get(item, "g8_rmsnorm", None)
        g8_gn_raw = _get(item, "g8_gn", None)
        g8_tbw_raw = _get(item, "g8_trunk_bw", None)
        wfs_raw = _get(item, "walnut_fast_stack_v1", None)
        lw_prob_raw = _get(item, "long_window_prob", None)
        lw_mode_raw = _get(item, "long_window_mode", None)
        lw_minf_raw = _get(item, "long_window_min_frames", None)
        lw_ep_raw = _get(item, "long_window_endpoint_only", None)
        lw_hw_raw = _get(item, "long_window_stage_hw", None)
        lw_man_raw = _get(item, "long_window_manifest", None)
        wrdq_raw = _get(item, "without_replacement_domain_queues", None)
        ccd_raw = _get(item, "chronology_cooldown", None)
        ccds_raw = _get(item, "chronology_cooldown_start_frac", None)
        ccde_raw = _get(item, "chronology_cooldown_end_frac", None)
        alf_lstart_raw = _get(item, "alf_slim_lstart", None)
        alf_sf_raw = _get(item, "alf_start_frac", None)
        alf_flr_raw = _get(item, "alf_frontier_lr_mult", None)
        qm_k2_raw = _get(item, "query_mask_k2", None)
        qm_cg_raw = _get(item, "qm_cudagraphs", None)
        qm_cw_raw = _get(item, "qm_coarse_weight", None)
        qm_i1w_raw = _get(item, "qm_iter1_weight", None)
        qm_og_mult_raw = _get(item, "qm_out_gate_lr_mult", None)
        rgb_norm_raw = _get(item, "rgb_norm", None)
        gmoe_bff_raw = _get(item, "gmoe_bias_freeze_frac", None)
        gmoe_bff_val: float | str | None = None
        if gmoe_bff_raw is not None:
            if isinstance(gmoe_bff_raw, str):
                _s_bff = gmoe_bff_raw.strip().lower()
                if _s_bff in ("auto", "legacy"):
                    gmoe_bff_val = _s_bff
                else:
                    gmoe_bff_val = float(_s_bff)
            else:
                gmoe_bff_val = float(gmoe_bff_raw)
        gmoe_bclip_raw = _get(item, "gmoe_bias_clip", None)
        dec_zclip_raw = _get(item, "decoupled_zclip", None)
        zclip_sc_raw = _get(item, "zclip_scalar_clip", None)
        tot_bud_raw = _get(item, "total_budget_clips", None)
        dom_rep_raw = _get(item, "domain_repeat_limit", None)
        vpre_head_raw = _get(item, "vis_pre_head", None)
        vpre_w_raw = _get(item, "vis_pre_occ_weight", None)
        vpre_fg_raw = _get(item, "vis_pre_focal_gamma", None)
        mfb_cb_raw = _get(item, "mfbank_causal_best", None)
        mfb_ils_raw = _get(item, "mfbank_inward_logit_scale", None)
        vos_saet_raw = _get(item, "vos_scale_aux_empty_topk", None)
        vos_om_raw = _get(item, "vos_occ_mode", None)
        vos_vfl_raw = _get(item, "vos_occ_vfl_floor", None)
        vos_tau_raw = _get(item, "vos_empty_softcap_tau", None)
        vos_l4_raw = _get(item, "vos_l4_boundary_tversky", None)
        edm2_ta_raw = _get(item, "edm2_tail_archive", None)
        edm2_af_raw = _get(item, "edm2_archive_fracs", None)
        edm2_sp_raw = _get(item, "edm2_synth_pairs", None)
        ema_klrb_raw = _get(item, "ema_keep_live_route_bias", None)
        exp_sm_raw = _get(item, "export_select_metric", None)

        specs.append(
            VOSRunSpec(
                run_name=str(item["run_name"]),
                phase=str(item.get("phase", gen_name)),
                model_preset=str(item["model_preset"]),
                optimizer=opt_name,
                lr=float(_get(item, "lr", DEFAULT_BASE_LRS.get(opt_name, 1e-3))),
                aux_lr=float(aux_lr_val) if aux_lr_val is not None else None,
                weight_decay=float(_get(item, "weight_decay", DEFAULT_BASE_WDS.get(opt_name, 0.05))),
                beta2=float(beta2_val) if beta2_val is not None else None,
                lr_schedule=str(_get(item, "lr_schedule", "cosine")),
                min_lr_ratio=float(min_lr_val) if min_lr_val is not None else None,
                wsd_decay_frac=float(_get(item, "wsd_decay_frac", 0.2)),
                wsd_decay_type=str(_get(item, "wsd_decay_type", "sqrt")),
                micro_batch_size=int(_get(item, "micro_batch_size", 4)),
                grad_accum=int(_get(item, "grad_accum", 1)),
                compile_model=bool(_get(item, "compile", False)),
                compile_mode=str(_get(item, "compile_mode", "default")),
                channels_last_2d=cl2d,
                compile_conv_heads=cch,
                film_mode=str(film_val) if film_val is not None else None,
                hyena_backend=str(hyena_be) if hyena_be is not None else None,
                dataset_weights=str(_get(item, "dataset_weights", base_dw)),
                extra_val_manifest=str(evm) if evm else None,
                budget_seconds=run_budget,
                steps=int(steps_val) if steps_val is not None else None,
                warmup_frac=float(_get(item, "warmup_frac", 0.08)),
                eval_every=int(_get(item, "eval_every", 0)),
                ema_mode=str(_get(item, "ema_mode", "fixed")),
                ema_decays=str(
                    _get(
                        item,
                        "ema_decays",
                        DEFAULT_EMA_DECAYS_FULL if run_budget >= 300.0 else DEFAULT_EMA_DECAYS_SCREEN,
                    )
                ),
                ema_power_sigmas=str(_get(item, "ema_power_sigmas", "0.015,0.050,0.110")),
                ema_warmup_mode=str(_get(item, "ema_warmup_mode", "short")),
                ema_update_every=(
                    int(_get(item, "ema_update_every", None))
                    if _get(item, "ema_update_every", None) is not None
                    else None
                ),
                zclip=bool(_get(item, "zclip", False)),
                zclip_zmax=float(zclip_zmax) if zclip_zmax is not None else None,
                zclip_alpha=float(zclip_alpha) if zclip_alpha is not None else None,
                zclip_max_norm=float(zclip_max_norm) if zclip_max_norm is not None else None,
                grad_clip=float(grad_clip_val) if grad_clip_val is not None else None,
                drop_path=float(_get(item, "drop_path", 0.0)),
                loss_version=str(_get(item, "loss_version", "v2")),
                loss_kwargs=loss_kw,
                aux_loss_weight=float(aux_w_val) if aux_w_val is not None else None,
                aux_loss_min_weight=float(aux_min_w_val) if aux_min_w_val is not None else None,
                occ_gate_thresh=float(occ_gate or 0.0),
                prog_res_frac=float(_get(item, "prog_res_frac", 0.0)),
                prog_res_size=int(_get(item, "prog_res_size", 384)),
                occ_aug_prob=float(_get(item, "occ_aug_prob", 0.0)),
                copy_paste_prob=float(_get(item, "copy_paste_prob", 0.0)),
                tiny_zoom_prob=float(_get(item, "tiny_zoom_prob", 0.0)),
                anchor_swap_prob=float(_get(item, "anchor_swap_prob", 0.0)),
                temporal_stride_prob=float(_get(item, "temporal_stride_prob", 0.0)),
                prompt_jitter_prob=float(_get(item, "prompt_jitter_prob", 0.0)),
                prompt_jitter_radius=int(_get(item, "prompt_jitter_radius", 2)),
                fp8_linear=bool(_get(item, "fp8_linear", False)),
                fp8_recipe=str(_get(item, "fp8_recipe", "rowwise")),
                fp8_min_m=int(fp8_min_m_val) if fp8_min_m_val is not None else None,
                fp8_min_features=int(fp8_min_feat_val) if fp8_min_feat_val is not None else None,
                fp8_grad_dtype=str(fp8_grad_dtype_val) if fp8_grad_dtype_val is not None else None,
                fp8_bf16_cooldown_frac=float(fp8_bf16_cd_val) if fp8_bf16_cd_val is not None else None,
                aug_cooldown_frac=float(_get(item, "aug_cooldown_frac", 0.0)),
                occ_cooldown_floor=float(occ_cd_floor_val) if occ_cd_floor_val is not None else None,
                empty_logit_cooldown_floor=float(empty_cd_floor_val) if empty_cd_floor_val is not None else None,
                ohem_anneal_start=float(ohem_start_val) if ohem_start_val is not None else None,
                ohem_anneal_end=float(ohem_end_val) if ohem_end_val is not None else None,
                lovasz_weight=float(lovasz_w_val) if lovasz_w_val is not None else None,
                occ_aug_v2=occ_v2_val,
                occ_max_frames=int(occ_max_fr_val) if occ_max_fr_val is not None else None,
                hard_distractor_prob=hard_dist_val,
                boundary_tversky_weight=float(bd_tv_val) if bd_tv_val is not None else None,
                corr_aux_weight=float(corr_aux_val) if corr_aux_val is not None else None,
                corr_aux_weight_end=float(corr_aux_end_val) if corr_aux_end_val is not None else None,
                frame_photo_drift_prob=photo_drift_val,
                frame_blur_prob=frame_blur_val,
                occ_gate_sweep=str(occ_sweep_val) if occ_sweep_val else None,
                occ_joint_gamma_sweep=str(occ_joint_sweep_val) if occ_joint_sweep_val else None,
                occ_focal_gamma=float(occ_focal_g_val) if occ_focal_g_val is not None else None,
                occ_pos_weight=float(occ_pos_w_val) if occ_pos_w_val is not None else None,
                joint_empty_weight=float(joint_emp_w_val) if joint_emp_w_val is not None else None,
                empty_max_logit_weight=float(empty_max_w_val) if empty_max_w_val is not None else None,
                occ_detach_trunk=occ_detach_val,
                prompt_part_drop_prob=part_drop_val,
                tiny_zoom_in_prob=tiny_zi_val,
                scale_jitter_prob=sj_prob_val,
                scale_jitter_range=sj_range_val,
                zoom_out_mean_pad=bool(zom_pad_raw) if zom_pad_raw is not None else None,
                aniso_ar_prob=aniso_ar_val,
                anchor_swap_monotonic=bool(anc_mono_raw) if anc_mono_raw is not None else None,
                temporal_stride_v2=tstride_v2_val,
                pointrend_weight=float(pr_w_val) if pr_w_val is not None else None,
                eval_viterbi=eval_vit_val,
                eval_hmm_bayes=bool(eval_hb_raw) if eval_hb_raw is not None else None,
                hmm_bayes_stay=float(hb_stay_val) if hb_stay_val is not None else None,
                hmm_bayes_gamma_sweep=str(hb_gamma_val) if hb_gamma_val else None,
                eval_sam2long=eval_s2l_val,
                eval_sam2long_best_only=eval_s2l_bo_val,
                eval_roi_zoom=eval_rz_val,
                roi_zoom_mode=str(rz_mode_val) if rz_mode_val else None,
                roi_zoom_area_thresh=float(rz_ath_val) if rz_ath_val is not None else None,
                eval_composed_s2l_rz=eval_comp_val,
                composed_rz_area_thresh=float(comp_rz_ath_val) if comp_rz_ath_val is not None else None,
                composed_rz_ultra_thresh=float(comp_rz_uth_val) if comp_rz_uth_val is not None else None,
                composed_s2l_min_area=float(comp_s2l_ma_val) if comp_s2l_ma_val is not None else None,
                eval_tta_hflip=eval_tta_val,
                eval_tta_hflip_best_only=bool(eval_tta_bo_raw) if eval_tta_bo_raw is not None else None,
                eval_tta_hflip_mode=str(eval_tta_mode_val) if eval_tta_mode_val else None,
                distractor_loss_weight=dist_w_val,
                distractor_margin=float(dist_m_val) if dist_m_val is not None else None,
                distractor_gamma=float(dist_g_val) if dist_g_val is not None else None,
                distractor_guard_radius=int(dist_r_val) if dist_r_val is not None else None,
                distractor_cooldown_floor=float(dist_cd_val) if dist_cd_val is not None else None,
                overlap_trunk_opt=ovl_trunk_val,
                unc_weight=float(unc_w_val) if unc_w_val is not None else None,
                pass1_aux_weight=float(p1_aux_w_val) if p1_aux_w_val is not None else None,
                fused_gn_gelu=bool(fgn_raw) if fgn_raw is not None else None,
                nvfp4_mlp=nvfp4_val,
                nvfp4_min_m=int(nvfp4_min_m_val) if nvfp4_min_m_val is not None else None,
                nvfp4_skip_last_n=int(nvfp4_skip_val) if nvfp4_skip_val is not None else None,
                nvfp4_qkv=nvfp4_qkv_val,
                nvfp4_qkv_min_m=int(nvfp4_qkv_min_m_val) if nvfp4_qkv_min_m_val is not None else None,
                nvfp4_qkv_skip_first_n=int(nvfp4_qkv_sf_val) if nvfp4_qkv_sf_val is not None else None,
                nvfp4_qkv_skip_last_n=int(nvfp4_qkv_sl_val) if nvfp4_qkv_sl_val is not None else None,
                crossblock_l2=bool(crossblock_l2_raw) if crossblock_l2_raw is not None else None,
                fp8_sdpa=fp8_sdpa_val,
                fp8_sdpa_allow_asym_t8=bool(fp8_sdpa_asym_raw) if fp8_sdpa_asym_raw is not None else None,
                fp8_cd_flush_okls=str(fp8_cd_flush_val) if fp8_cd_flush_val else None,
                sprint_dense_cooldown_frac=float(sprint_cd_val) if sprint_cd_val is not None else None,
                sprint_keep_ratio=float(sprint_kr_val) if sprint_kr_val is not None else None,
                t16_manifest=str(t16_man_val) if t16_man_val else None,
                t16_real_mix_prob=float(t16_mix_val) if t16_mix_val is not None else None,
                synthetic_t16_mode=str(t16_mode_val) if t16_mode_val else None,
                t16_occ_aug_prob=float(t16_occ_val) if t16_occ_val is not None else None,
                t16_t8_interleave_prob=float(t16_inter_val) if t16_inter_val is not None else None,
                ema_prox_gamma=ema_prox_val,
                bucket_cap_mb=int(bcap_val) if bcap_val is not None else None,
                val_batch_size=int(vbs_val) if vbs_val is not None else None,
                train_manifest=str(tm_val) if tm_val else None,
                prog_res_stages=str(prs_val) if prs_val else None,
                prog_res_mbs=str(pr_mbs_val) if pr_mbs_val else None,
                prog_res_lr_mults=str(pr_lrm_val) if pr_lrm_val else None,
                occluder_sweep_prob=occ_sw_val,
                camera_affine_prob=cam_aff_val,
                aug_downscale_aa=bool(aug_aa_raw) if aug_aa_raw is not None else None,
                self_calibrate_budget=scb_val,
                swa_tail_fracs=(
                    ",".join(f"{float(x):g}" for x in swa_val)
                    if isinstance(swa_val, (list, tuple))
                    else (str(swa_val) if swa_val is not None else None)
                ),
                sharded_ema=bool(sema_raw) if sema_raw is not None else None,
                fused_zclip=bool(fzclip_raw) if fzclip_raw is not None else None,
                fused_vos_loss=bool(fvos_raw) if fvos_raw is not None else None,
                val_cache=bool(vcache_raw) if vcache_raw is not None else None,
                hmm_bayes_stay_vis=float(hb_svis_val) if hb_svis_val is not None else None,
                hmm_bayes_stay_abs=float(hb_sabs_val) if hb_sabs_val is not None else None,
                hmm_bayes_tau_vis=float(hb_tvis_val) if hb_tvis_val is not None else None,
                prefetch_slots=int(pslots_val) if pslots_val is not None else None,
                gmoe_routed_scale=float(gmoe_rs_val) if gmoe_rs_val is not None else None,
                gmoe_w2_mult=float(gmoe_w2m_val) if gmoe_w2m_val is not None else None,
                gmoe_router_z_loss_coef=float(gmoe_zl_val) if gmoe_zl_val is not None else None,
                gmoe_router_lr=float(gmoe_rlr_val) if gmoe_rlr_val is not None else None,
                gmoe_expert_wd=float(gmoe_ewd_val) if gmoe_ewd_val is not None else None,
                gmoe_expert_lr=float(gmoe_elr_val) if gmoe_elr_val is not None else None,
                gmoe_aux_coef=float(gmoe_aux_val) if gmoe_aux_val is not None else None,
                gmoe_norm_affine=bool(gmoe_na_raw) if gmoe_na_raw is not None else None,
                gmoe_router_init_std=float(gmoe_ris_val) if gmoe_ris_val is not None else None,
                gmoe_bias_rate=float(gmoe_br_val) if gmoe_br_val is not None else None,
                gmoe_use_gluon_fc2_combine_tma=bool(gmoe_gl_raw) if gmoe_gl_raw is not None else None,
                sm103_loss_corr_pack=bool(sm103_pack_raw) if sm103_pack_raw is not None else None,
                sm103_trunk_pack=bool(sm103_trunk_raw) if sm103_trunk_raw is not None else None,
                g1_seam_fusions=bool(g1_seam_raw) if g1_seam_raw is not None else None,
                gmoe_bf16_bwd_dw=str(gmoe_bwd_dw_raw) if gmoe_bwd_dw_raw is not None else None,
                g5_elem_fusions=bool(g5_elem_raw) if g5_elem_raw is not None else None,
                g8_gmoe_opt=bool(g8_gmoe_raw) if g8_gmoe_raw is not None else None,
                g8_rmsnorm=bool(g8_rms_raw) if g8_rms_raw is not None else None,
                g8_gn=bool(g8_gn_raw) if g8_gn_raw is not None else None,
                g8_trunk_bw=bool(g8_tbw_raw) if g8_tbw_raw is not None else None,
                walnut_fast_stack_v1=bool(wfs_raw) if wfs_raw is not None else None,
                long_window_prob=float(lw_prob_raw) if lw_prob_raw is not None else None,
                long_window_mode=str(lw_mode_raw) if lw_mode_raw is not None else None,
                long_window_min_frames=int(lw_minf_raw) if lw_minf_raw is not None else None,
                long_window_endpoint_only=bool(lw_ep_raw) if lw_ep_raw is not None else None,
                long_window_stage_hw=int(lw_hw_raw) if lw_hw_raw is not None else None,
                long_window_manifest=str(lw_man_raw) if lw_man_raw is not None else None,
                without_replacement_domain_queues=bool(wrdq_raw) if wrdq_raw is not None else None,
                chronology_cooldown=bool(ccd_raw) if ccd_raw is not None else None,
                chronology_cooldown_start_frac=float(ccds_raw) if ccds_raw is not None else None,
                chronology_cooldown_end_frac=float(ccde_raw) if ccde_raw is not None else None,
                alf_slim_lstart=int(alf_lstart_raw) if alf_lstart_raw is not None else None,
                alf_start_frac=float(alf_sf_raw) if alf_sf_raw is not None else None,
                alf_frontier_lr_mult=float(alf_flr_raw) if alf_flr_raw is not None else None,
                query_mask_k2=bool(qm_k2_raw) if qm_k2_raw is not None else None,
                qm_cudagraphs=bool(qm_cg_raw) if qm_cg_raw is not None else None,
                qm_coarse_weight=float(qm_cw_raw) if qm_cw_raw is not None else None,
                qm_iter1_weight=float(qm_i1w_raw) if qm_i1w_raw is not None else None,
                qm_out_gate_lr_mult=float(qm_og_mult_raw) if qm_og_mult_raw is not None else None,
                rgb_norm=str(rgb_norm_raw) if rgb_norm_raw is not None else None,
                gmoe_bias_freeze_frac=gmoe_bff_val,
                gmoe_bias_clip=float(gmoe_bclip_raw) if gmoe_bclip_raw is not None else None,
                decoupled_zclip=bool(dec_zclip_raw) if dec_zclip_raw is not None else None,
                zclip_scalar_clip=float(zclip_sc_raw) if zclip_sc_raw is not None else None,
                total_budget_clips=(
                    tot_bud_raw
                    if (isinstance(tot_bud_raw, int) and not isinstance(tot_bud_raw, bool))
                    else (
                        int(tot_bud_raw.strip())
                        if (
                            isinstance(tot_bud_raw, str)
                            and re.fullmatch(r"[+-]?\d+", tot_bud_raw.strip())
                        )
                        else float(tot_bud_raw)
                    )
                ) if tot_bud_raw is not None else None,
                domain_repeat_limit=float(dom_rep_raw) if dom_rep_raw is not None else None,
                vis_pre_head=bool(vpre_head_raw) if vpre_head_raw is not None else None,
                vis_pre_occ_weight=float(vpre_w_raw) if vpre_w_raw is not None else None,
                vis_pre_focal_gamma=float(vpre_fg_raw) if vpre_fg_raw is not None else None,
                mfbank_causal_best=bool(mfb_cb_raw) if mfb_cb_raw is not None else None,
                mfbank_inward_logit_scale=bool(mfb_ils_raw) if mfb_ils_raw is not None else None,
                vos_scale_aux_empty_topk=bool(vos_saet_raw) if vos_saet_raw is not None else None,
                vos_occ_mode=str(vos_om_raw) if vos_om_raw is not None else None,
                vos_occ_vfl_floor=float(vos_vfl_raw) if vos_vfl_raw is not None else None,
                vos_empty_softcap_tau=float(vos_tau_raw) if vos_tau_raw is not None else None,
                vos_l4_boundary_tversky=bool(vos_l4_raw) if vos_l4_raw is not None else None,
                edm2_tail_archive=bool(edm2_ta_raw) if edm2_ta_raw is not None else None,
                edm2_archive_fracs=str(edm2_af_raw) if edm2_af_raw is not None else None,
                edm2_synth_pairs=str(edm2_sp_raw) if edm2_sp_raw is not None else None,
                ema_keep_live_route_bias=bool(ema_klrb_raw) if ema_klrb_raw is not None else None,
                export_select_metric=str(exp_sm_raw) if exp_sm_raw is not None else None,
                optimizer_kwargs=opt_kw,
                model_kwargs=mod_kw,
                extra_args=(
                    list(base_extra_args)
                    + (
                        ["--gmoe-stabilize-v2" if bool(gmoe_sv2_raw) else "--no-gmoe-stabilize-v2"]
                        if gmoe_sv2_raw is not None
                        else []
                    )
                    + (
                        ["--gmoe-yg-softcap-c", f"{float(gmoe_ygc_val):.6g}"]
                        if gmoe_ygc_val is not None
                        else []
                    )
                    + list(item.get("extra_args") or [])
                ),
                seed=int(_get(item, "seed", 42)),
            )
        )
    return gen_name, specs


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument(
        "--phase",
        type=str,
        required=True,
        choices=["bench_shapes", "gen1_arch", "gen2_tune", "gen2_full", "custom"],
    )
    p.add_argument("--output-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    p.add_argument(
        "--dataset-manifest",
        "--train-manifest",
        dest="dataset_manifest",
        type=Path,
        default=DEFAULT_TRAIN_MANIFEST,
    )
    p.add_argument("--val-manifest", type=Path, default=DEFAULT_VAL_MANIFEST)
    p.add_argument(
        "--extra-val-manifest",
        type=str,
        default=None,
        help="Optional extra frozen val manifest (auto-defaults to custom_val_videos.json in gen2_full/custom if present; pass 'none' to disable)",
    )
    p.add_argument(
        "--dataset-weights",
        type=str,
        default="natural",
        help="Dataset sampling policy forwarded to train_vos ('natural', 'temp:<alpha>', 'v4_balanced_hard', 'v0_default', or JSON dict)",
    )
    p.add_argument("--no-verify-val-sha", action="store_true")
    p.add_argument("--nproc", type=int, default=8)
    p.add_argument("--master-port", type=int, default=29540)
    p.add_argument("--budget-seconds", type=float, default=DEFAULT_FULL_BUDGET_S)
    p.add_argument("--screen-budget-seconds", type=float, default=None)
    p.add_argument("--tune-budget-seconds", type=float, default=None)
    p.add_argument("--safety-margin", type=float, default=DEFAULT_SAFETY_MARGIN)
    p.add_argument("--shapes", type=str, default="", help="Comma-separated model presets override")
    p.add_argument("--optimizers", type=str, default="", help="Comma-separated optimizer override")
    p.add_argument("--spec-file", type=Path, default=None, help="JSON spec file for --phase custom")
    p.add_argument("--filter", type=str, default=None, help="Regex filter on run_name")
    p.add_argument("--resume", action="store_true", help="Skip already completed valid runs")
    p.add_argument("--dry-run", action="store_true", help="Print commands & plan without launching GPUs")
    p.add_argument(
        "--include-secondary-knobs",
        action="store_true",
        help="Include WD / aux_lr / cautious / refresh_freq knob sweeps during gen2_tune",
    )
    p.add_argument(
        "--force-mbs",
        type=int,
        default=0,
        help="Override per-GPU micro-batch size (and set grad_accum=1) across gen1_arch/gen2_tune/gen2_full",
    )
    p.add_argument(
        "--force-no-compile",
        action="store_true",
        help="Force --no-compile (eager) across gen1_arch/gen2_tune/gen2_full regardless of shape_perf_profiles.json",
    )
    p.add_argument(
        "--preset-mbs-overrides",
        type=str,
        default="",
        help="Per-preset micro-batch size overrides, e.g. 'stream_mem=8,hyena_eomt=8' (applied after --force-mbs)",
    )
    p.add_argument(
        "--extra-gen1-variants",
        type=str,
        default="",
        help="Bonus gen1_arch variants, e.g. 'iso_bal_1408_3to1:film=none,pyra_hhaa:film=none'",
    )
    p.add_argument(
        "--bench-bs-grid",
        type=str,
        default="4,8,12,16",
        help="Comma-separated per-GPU micro-batch sizes for --phase bench_shapes (B300 HBM3e sweep)",
    )
    p.add_argument(
        "--bench-compile-grid",
        type=str,
        default="0,1",
        help="Comma-separated compile flags (0=eager, 1=--compile) for --phase bench_shapes",
    )
    p.add_argument(
        "--bench-film-modes",
        type=str,
        default="auto",
        help="Comma-separated --film-mode values (e.g. auto,none) for --phase bench_shapes",
    )
    p.add_argument(
        "--bench-matched-effective-mbs",
        type=int,
        default=16,
        help="Matched effective per-GPU batch size via grad_accum in bench_shapes (0 to disable)",
    )
    p.add_argument("--eval-every", type=int, default=0, help="Optional mid-run val eval cadence for gen2_full")
    p.add_argument("--torchrun-bin", type=Path, default=DEFAULT_TORCHRUN)
    return p


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    # Raise soft RLIMIT_NOFILE so spawned 8-GPU torchrun workers never hit EMFILE on large multi-shard manifests.
    try:
        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        desired = 65536 if hard == resource.RLIM_INFINITY else min(hard, 65536)
        if soft < desired:
            resource.setrlimit(resource.RLIMIT_NOFILE, (desired, hard))
    except Exception:
        pass
    args = build_arg_parser().parse_args(argv)
    if not args.dry_run:
        args.output_dir.mkdir(parents=True, exist_ok=True)

    pinned = resolve_pinned_manifests(
        args.dataset_manifest,
        args.val_manifest,
        verify_val_sha=not args.no_verify_val_sha,
    )
    print(
        f"[vos-study] phase={args.phase} dataset_version={pinned['dataset_version']} "
        f"(train={pinned['train_clips']:,} sha={pinned['train_manifest_sha256'][:12]}, "
        f"val={pinned['val_clips']:,} sha={pinned['val_manifest_sha256'][:12]})",
        flush=True,
    )

    runner = VOSStudyRunner(
        output_dir=args.output_dir,
        pinned=pinned,
        nproc=args.nproc,
        master_port=args.master_port,
        resume=args.resume,
        dry_run=args.dry_run,
        filter_pat=args.filter,
        safety_margin=args.safety_margin,
        torchrun_bin=args.torchrun_bin,
    )

    shapes_override = [s.strip() for s in args.shapes.split(",") if s.strip()] if args.shapes else []
    opts_override = [o.strip() for o in args.optimizers.split(",") if o.strip()] if args.optimizers else list(ALL_OPTIMIZERS)
    shape_profiles = load_shape_profiles(args.output_dir)
    preset_mbs_overrides = parse_preset_mbs_overrides(args.preset_mbs_overrides)
    extra_gen1_variants = parse_extra_gen1_variants(args.extra_gen1_variants)
    runtime_overrides_meta = {
        "force_mbs": int(args.force_mbs),
        "force_no_compile": bool(args.force_no_compile),
        "preset_mbs_overrides": preset_mbs_overrides,
        "extra_gen1_variants": extra_gen1_variants,
    }
    if args.force_mbs > 0 or args.force_no_compile or preset_mbs_overrides:
        print(
            f"[vos-study] runtime overrides active: force_mbs={args.force_mbs} "
            f"force_no_compile={args.force_no_compile} preset_mbs_overrides={preset_mbs_overrides}",
            flush=True,
        )

    # Resolve optional extra frozen val manifest (defaults to sibling custom_val_videos.json on gen2_full/custom)
    extra_val_manifest: str | None = None
    if args.extra_val_manifest is not None:
        raw_evm = args.extra_val_manifest.strip()
        if raw_evm and raw_evm.lower() not in ("none", "false", "0"):
            extra_val_manifest = str(Path(raw_evm).resolve())
    elif args.phase in ("gen2_full", "custom"):
        cand_cval = Path(pinned["val_manifest"]).parent / "custom_val_videos.json"
        if cand_cval.is_file():
            extra_val_manifest = str(cand_cval.resolve())

    if args.phase == "bench_shapes":
        presets = shapes_override or [p["preset"] for p in GEN1_ARCH_PRESETS[:5]]
        bs_grid = [int(x.strip()) for x in args.bench_bs_grid.split(",") if x.strip()]
        comp_grid = [x.strip().lower() in ("1", "true", "yes") for x in args.bench_compile_grid.split(",") if x.strip()]
        film_modes = [x.strip() for x in args.bench_film_modes.split(",") if x.strip()] or ["auto"]
        specs = build_bench_shapes_specs(
            presets,
            bs_grid=bs_grid,
            compile_grid=comp_grid,
            film_modes=film_modes,
            matched_effective_mbs=args.bench_matched_effective_mbs,
            budget_seconds=args.budget_seconds,
        )
        for s in specs:
            s.dataset_weights = args.dataset_weights
        runs = [
            r
            for r in (
                runner.execute_run(s, calibrate_budget_s=args.budget_seconds, allow_failure=True)
                for s in specs
            )
            if r is not None
        ]
        if not args.dry_run:
            out = summarize_bench_shapes(runs, pinned=pinned, budget_seconds=args.budget_seconds)
            _atomic_write_json(args.output_dir / "shape_perf_profiles.json", out)
            return out
        return {"phase": args.phase, "pinned": pinned, "dry_run": True, "runs": runs}

    if args.phase == "gen1_arch":
        eff_screen_budget = (
            float(args.screen_budget_seconds)
            if args.screen_budget_seconds is not None
            else (float(args.budget_seconds) if float(args.budget_seconds) < 300.0 else DEFAULT_GEN1_BUDGET_S)
        )
        specs = build_gen1_arch_specs(
            shapes_override or None,
            budget_seconds=eff_screen_budget,
            shape_profiles=shape_profiles,
            dataset_weights=args.dataset_weights,
            extra_val_manifest=extra_val_manifest,
            extra_variants=extra_gen1_variants,
        )
        specs = apply_runtime_overrides(
            specs,
            force_mbs=args.force_mbs,
            force_no_compile=args.force_no_compile,
            preset_mbs_overrides=preset_mbs_overrides,
        )
        runs = [r for r in (runner.execute_run(s) for s in specs) if r is not None]
        if not args.dry_run:
            # Rank 120s short screens by max(raw_jf, ema_jf) since Raw can edge EMA(0.985) at ~180 steps!
            ranked = sorted(
                runs,
                key=lambda r: float(r.get("max_jf") if r.get("max_jf") is not None else (r.get("best_jf") or -1.0)),
                reverse=True,
            )
            top3_shapes: list[str] = []
            for r in ranked:
                pr = str(r["model_preset"])
                if pr not in top3_shapes:
                    top3_shapes.append(pr)
                if len(top3_shapes) >= 3:
                    break
            out = {
                "phase": "gen1_arch",
                "pinned": pinned,
                "overrides": runtime_overrides_meta,
                "ranking_metric": "max(raw_jf, ema_jf)",
                "top_shapes": top3_shapes,
                "ranked_runs": ranked,
            }
            _atomic_write_json(args.output_dir / "gen1_arch_summary.json", out)
            return out
        return {"phase": args.phase, "pinned": pinned, "overrides": runtime_overrides_meta, "dry_run": True, "runs": runs}

    if args.phase == "gen2_tune":
        eff_tune_budget = (
            float(args.tune_budget_seconds)
            if args.tune_budget_seconds is not None
            else (float(args.budget_seconds) if float(args.budget_seconds) < 300.0 else DEFAULT_TUNE_BUDGET_S)
        )
        if not shapes_override:
            g1 = args.output_dir / "gen1_arch_summary.json"
            if g1.is_file():
                shapes_override = json.loads(g1.read_text()).get("top_shapes", [])
            if not shapes_override:
                shapes_override = ["pyra_hhaa", "iso_bal_1408_3to1", "stream_mem"]

        # Load prior tuned_hparams.json so sequential single-shape Waves 1–4 MERGE cleanly (never overwrite!).
        existing_tuned = load_tuned_hparams(args.output_dir)
        merged_best_by_so: dict[str, dict[str, Any]] = dict(existing_tuned.get("best_by_shape_and_optimizer") or {})
        merged_aux_by_shape: dict[str, float] = {
            str(k): float(v) for k, v in (existing_tuned.get("aux_lr_by_shape") or {}).items()
        }
        existing_runs: list[dict[str, Any]] = list(existing_tuned.get("runs") or [])

        # Two-stage per-(shape, optimizer) loop:
        # 1) Run AdamW first per shape -> derive clamped `shape_aux_lr = clamp(best_adamw_lr, 6e-4, 1.6e-3)`
        #    (or inherit previously calibrated `aux_lr_by_shape[preset]` on single-optimizer reruns).
        # 2) For each optimizer, run 3-point LR grid -> pick winning LR (strictly prioritizing 0 loss spikes)
        #    -> run optional secondary knobs AT that winning LR!
        ordered_opts = (["adamw"] if "adamw" in opts_override else []) + [o for o in opts_override if o != "adamw"]
        runs: list[dict[str, Any]] = []

        for preset in shapes_override:
            shape_aux_lr = clamp_shape_aux_lr(merged_aux_by_shape.get(preset))
            for opt in ordered_opts:
                lr_specs = build_gen2_tune_lr_specs(
                    preset,
                    opt,
                    budget_seconds=eff_tune_budget,
                    shape_profiles=shape_profiles,
                    aux_lr=shape_aux_lr,
                    dataset_weights=args.dataset_weights,
                    extra_val_manifest=extra_val_manifest,
                )
                lr_specs = apply_runtime_overrides(
                    lr_specs,
                    force_mbs=args.force_mbs,
                    force_no_compile=args.force_no_compile,
                    preset_mbs_overrides=preset_mbs_overrides,
                )
                lr_runs = [r for r in (runner.execute_run(s) for s in lr_specs) if r is not None]
                runs.extend(lr_runs)

                winning_lr = DEFAULT_BASE_LRS.get(opt, 1e-3)
                opt_runs = list(lr_runs)
                if not args.dry_run and lr_runs:
                    best_lr_run = max(lr_runs, key=tune_rank_key)
                    if float(best_lr_run.get("lr", 0.0)) > 0.0:
                        winning_lr = float(best_lr_run["lr"])
                    if opt == "adamw":
                        shape_aux_lr = clamp_shape_aux_lr(winning_lr)
                        merged_aux_by_shape[preset] = shape_aux_lr

                if args.include_secondary_knobs:
                    sec_specs = build_gen2_tune_secondary_specs(
                        preset,
                        opt,
                        winning_lr=winning_lr,
                        budget_seconds=eff_tune_budget,
                        shape_profiles=shape_profiles,
                        aux_lr=shape_aux_lr,
                        dataset_weights=args.dataset_weights,
                        extra_val_manifest=extra_val_manifest,
                    )
                    sec_specs = apply_runtime_overrides(
                        sec_specs,
                        force_mbs=args.force_mbs,
                        force_no_compile=args.force_no_compile,
                        preset_mbs_overrides=preset_mbs_overrides,
                    )
                    sec_runs = [r for r in (runner.execute_run(s) for s in sec_specs) if r is not None]
                    runs.extend(sec_runs)
                    opt_runs.extend(sec_runs)

                if not args.dry_run and opt_runs:
                    winner = max(opt_runs, key=tune_rank_key)
                    merged_best_by_so[f"{preset}::{opt}"] = dict(winner)
                    if opt == "adamw" and float(winner.get("lr", 0.0)) > 0.0:
                        shape_aux_lr = clamp_shape_aux_lr(float(winner["lr"]))
                        merged_aux_by_shape[preset] = shape_aux_lr

            if not args.dry_run and runs:
                out_partial = {
                    "phase": "gen2_tune",
                    "pinned": pinned,
                    "overrides": runtime_overrides_meta,
                    "tune_budget_seconds": eff_tune_budget,
                    "aux_lr_by_shape": merged_aux_by_shape,
                    "best_by_shape_and_optimizer": merged_best_by_so,
                    "runs": merge_runs_by_name(existing_runs, runs),
                }
                _atomic_write_json(args.output_dir / "tuned_hparams.json", out_partial)

        if not args.dry_run:
            out = {
                "phase": "gen2_tune",
                "pinned": pinned,
                "overrides": runtime_overrides_meta,
                "tune_budget_seconds": eff_tune_budget,
                "aux_lr_by_shape": merged_aux_by_shape,
                "best_by_shape_and_optimizer": merged_best_by_so,
                "runs": merge_runs_by_name(existing_runs, runs),
            }
            _atomic_write_json(args.output_dir / "tuned_hparams.json", out)
            return out
        return {
            "phase": args.phase,
            "pinned": pinned,
            "overrides": runtime_overrides_meta,
            "tune_budget_seconds": eff_tune_budget,
            "dry_run": True,
            "runs": runs,
        }

    if args.phase == "gen2_full":
        tuned = load_tuned_hparams(args.output_dir)
        existing_full = load_gen2_full_summary(args.output_dir)
        existing_full_runs: list[dict[str, Any]] = list(existing_full.get("ranked_runs") or [])
        if not shapes_override:
            g1 = args.output_dir / "gen1_arch_summary.json"
            if g1.is_file():
                shapes_override = json.loads(g1.read_text()).get("top_shapes", [])
            if not shapes_override:
                shapes_override = ["pyra_hhaa", "iso_bal_1408_3to1", "stream_mem"]
        specs = build_gen2_full_specs(
            shapes_override,
            opts_override,
            budget_seconds=args.budget_seconds,
            shape_profiles=shape_profiles,
            tuned_hparams=tuned,
            eval_every=args.eval_every,
            dataset_weights=args.dataset_weights,
            extra_val_manifest=extra_val_manifest,
        )
        specs = apply_runtime_overrides(
            specs,
            force_mbs=args.force_mbs,
            force_no_compile=args.force_no_compile,
            preset_mbs_overrides=preset_mbs_overrides,
        )
        runs: list[dict[str, Any]] = []
        for s in specs:
            r = runner.execute_run(s)
            if r is None:
                continue
            runs.append(r)
            if not args.dry_run:
                merged_ranked = sorted(
                    merge_runs_by_name(existing_full_runs, runs),
                    key=lambda x: float(x.get("best_jf") or -1.0),
                    reverse=True,
                )
                out_partial = {
                    "phase": "gen2_full",
                    "pinned": pinned,
                    "overrides": runtime_overrides_meta,
                    "budget_seconds": args.budget_seconds,
                    "ranked_runs": merged_ranked,
                }
                _atomic_write_json(args.output_dir / "gen2_full_summary.json", out_partial)
        if not args.dry_run:
            ranked = sorted(
                merge_runs_by_name(existing_full_runs, runs),
                key=lambda r: float(r.get("best_jf") or -1.0),
                reverse=True,
            )
            out = {
                "phase": "gen2_full",
                "pinned": pinned,
                "overrides": runtime_overrides_meta,
                "budget_seconds": args.budget_seconds,
                "ranked_runs": ranked,
            }
            _atomic_write_json(args.output_dir / "gen2_full_summary.json", out)
            return out
        return {"phase": args.phase, "pinned": pinned, "overrides": runtime_overrides_meta, "dry_run": True, "runs": runs}

    if args.phase == "custom":
        if args.spec_file is None or not args.spec_file.is_file():
            raise FileNotFoundError(f"--phase custom requires an existing --spec-file, got {args.spec_file}")
        gen_name, specs = load_custom_spec_file(
            args.spec_file,
            default_budget_s=args.budget_seconds,
            default_dataset_weights=args.dataset_weights,
            default_extra_val_manifest=extra_val_manifest,
        )
        specs = apply_runtime_overrides(
            specs,
            force_mbs=args.force_mbs,
            force_no_compile=args.force_no_compile,
            preset_mbs_overrides=preset_mbs_overrides,
        )
        existing_custom = load_custom_summary(args.output_dir, gen_name) if not args.dry_run else {}
        existing_custom_runs: list[dict[str, Any]] = list(existing_custom.get("ranked_runs") or [])
        prior_spec_files: list[str] = list(existing_custom.get("spec_files") or [])
        if existing_custom.get("spec_file") and str(existing_custom["spec_file"]) not in prior_spec_files:
            prior_spec_files.append(str(existing_custom["spec_file"]))
        cur_spec_str = str(args.spec_file)
        if cur_spec_str not in prior_spec_files:
            prior_spec_files.append(cur_spec_str)

        runs: list[dict[str, Any]] = []
        for s in specs:
            r = runner.execute_run(s)
            if r is None:
                continue
            runs.append(r)
            if not args.dry_run:
                merged_ranked = sorted(
                    merge_runs_by_name(existing_custom_runs, runs),
                    key=lambda x: float(x.get("best_jf") or -1.0),
                    reverse=True,
                )
                out_partial = {
                    "phase": gen_name,
                    "pinned": pinned,
                    "overrides": runtime_overrides_meta,
                    "spec_file": cur_spec_str,
                    "spec_files": prior_spec_files,
                    "ranked_runs": merged_ranked,
                }
                _atomic_write_json(args.output_dir / f"{gen_name}_summary.json", out_partial)
        if not args.dry_run:
            ranked = sorted(
                merge_runs_by_name(existing_custom_runs, runs),
                key=lambda r: float(r.get("best_jf") or -1.0),
                reverse=True,
            )
            out = {
                "phase": gen_name,
                "pinned": pinned,
                "overrides": runtime_overrides_meta,
                "spec_file": cur_spec_str,
                "spec_files": prior_spec_files,
                "ranked_runs": ranked,
            }
            _atomic_write_json(args.output_dir / f"{gen_name}_summary.json", out)
            return out
        return {
            "phase": gen_name,
            "pinned": pinned,
            "overrides": runtime_overrides_meta,
            "dry_run": True,
            "runs": runs,
        }

    raise ValueError(f"Unsupported phase: {args.phase}")


if __name__ == "__main__":
    main()
