"""~400M Hybrid HyenaND-3D + FlashAttention-3D Video Object Segmentation (sVOS) Model Zoo.

Implements all 4 distinct ~400M (`385M–415M`) architectural families from
`docs/vos_architecture_ideas.md` behind a unified factory `build_vos_model(preset, ...)`
and unified sVOS forward signature:

    forward(frames_rgb, prompt_mask, return_aux=False) -> dict[str, Tensor]
      - "mask_logits":     (B, T, 1, H, W)
      - "occ_logits":      (B, T, 1)
      - "aux_mask_logits": list[(B, T, 1, H_a, W_a)]  (when return_aux=True)

Families & Presets (14 official ~400M presets + tiny debug presets):
  1. Family 1 — `IsoHyena-FPN` (Isotropic 3D hybrid trunk + high-res boundary skip SimpleFPN):
     `iso_bal_1408_3to1`, `iso_bal_1408_1to1`, `iso_bal_1408_7to1`, `iso_bal_1408_5to1`,
     `iso_bal_1408_hhaa`, `iso_bal_1408_all_hyena`, `iso_bal_1408_all_fa`,
     `iso_nd_1024_l24`, `iso_ws_2048_l8`, `iso_bal_1408_relu2`
  2. Family 2 — `PyraHyena-UNETR` (Hierarchical 4-stage `HHAA` / `HH[3:1]A` pyramid + U-Net/FPN):
     `pyra_hhaa`, `pyra_12h4a`
  3. Family 3 — `StreamHyena-Mem` (Batched 2D HyenaND+FA encoder + causal FIFO MemoryCrossAttention3D
     + Cutie FG/BG Object Transformer + SAM2-style FPN decoder):
     `stream_mem`
  4. Family 4 — `HyenaEoMT` (Encoder-only Q=64 query-injected hybrid + EoMT mask annealing +
     Query-Conditioned HyenaND FiLM):
     `hyena_eomt`

Parameter Partitioning (`partition_vos_model`):
  Strictly routes the heavy 2D `nn.Linear` trunk/memory projections (`wq, wk, wv, wo, w1, [w3], w2`)
  to `matrix_params` (with exact contiguous `layer_idx` and `module` refs for K-FAC/Muon/NorMuon/OKLS/Shampoo)
  and routes 100% of remaining parameters into the exact 4 Auxiliary AdamW groups from
  `docs/nvidia_mixer_spec.md` (`aux_siren_pos`, `aux_no_wd`, `aux_film_wd`, `aux_decay`),
  verified with 100% coverage and zero duplicates.
"""

from __future__ import annotations

import inspect
import math
from dataclasses import asdict, dataclass, field
from typing import Any, Literal, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_ckpt

from second_opt.model import (
    MatrixParamSpec,
    ParameterPartition,
    RMSNorm,
    _relu2,
    _swiglu,
)
from second_opt.optimizers.common import build_aux_param_groups
from second_opt.vos.attention_3d import (
    FlashAttention3D,
    MemoryCrossAttention3D,
    _apply_norm_and_3d_rope,
    _HAS_TRITON as _ATTN_HAS_TRITON,
)
from second_opt.vos.hyena_nd import HyenaND3D

# Optional Gen 5 Triton correlation & convex upsample kernels (`src/second_opt/vos/corr_kernels.py`).
# Loaded lazily so `models.py` works identically with exact PyTorch fallbacks when unavailable.
_CORR_KERNELS_MOD: Any = None
_CORR_KERNELS_CHECKED: bool = False


def _get_corr_kernels() -> Any:
    global _CORR_KERNELS_MOD, _CORR_KERNELS_CHECKED
    if not _CORR_KERNELS_CHECKED:
        try:
            from second_opt.vos import corr_kernels as _ck  # type: ignore[import-not-found]

            _CORR_KERNELS_MOD = _ck
        except Exception:
            _CORR_KERNELS_MOD = None
        _CORR_KERNELS_CHECKED = True
    return _CORR_KERNELS_MOD


# Optional Gen 6D Blackwell fused MXFP8 trunk kernels (`src/second_opt/vos/fp8_fused.py`).
# Loaded lazily; all runtime guards delegate to `FP8Linear._can_use_fp8` (zero stale flags!).
_FP8_FUSED_MOD: Any = None
_FP8_FUSED_CHECKED: bool = False


def _get_fp8_fused() -> Any:
    global _FP8_FUSED_MOD, _FP8_FUSED_CHECKED
    if not _FP8_FUSED_CHECKED:
        try:
            from second_opt.vos import fp8_fused as _ff  # type: ignore[import-not-found]

            _FP8_FUSED_MOD = _ff
        except Exception:
            _FP8_FUSED_MOD = None
        _FP8_FUSED_CHECKED = True
    return _FP8_FUSED_MOD


# Optional Gen 7B P1-K6 lossless fused GroupNorm(+GELU) & DeVOS deformable sampler (`fused_gn_gelu.py`).
_FUSED_GN_MOD: Any = None
_FUSED_GN_CHECKED: bool = False


def _get_fused_gn() -> Any:
    global _FUSED_GN_MOD, _FUSED_GN_CHECKED
    if not _FUSED_GN_CHECKED:
        try:
            from second_opt.vos import fused_gn_gelu as _fgn  # type: ignore[import-not-found]

            _FUSED_GN_MOD = _fgn
        except Exception:
            _FUSED_GN_MOD = None
        _FUSED_GN_CHECKED = True
    return _FUSED_GN_MOD


# Optional Gen 7B zero-subclass Blackwell NVFP4[0..6] MLPs (`nvfp4_mlp.py`).
_NVFP4_MLP_MOD: Any = None
_NVFP4_MLP_CHECKED: bool = False


def _get_nvfp4_mlp() -> Any:
    global _NVFP4_MLP_MOD, _NVFP4_MLP_CHECKED
    if not _NVFP4_MLP_CHECKED:
        try:
            from second_opt.vos import nvfp4_mlp as _nv4  # type: ignore[import-not-found]

            _NVFP4_MLP_MOD = _nv4
        except Exception:
            _NVFP4_MLP_MOD = None
        _NVFP4_MLP_CHECKED = True
    return _NVFP4_MLP_MOD


_NVFP4_QKV_MOD: Any = None
_NVFP4_QKV_CHECKED: bool = False


def _get_nvfp4_qkv() -> Any:
    global _NVFP4_QKV_MOD, _NVFP4_QKV_CHECKED
    if not _NVFP4_QKV_CHECKED:
        try:
            from second_opt.vos import nvfp4_qkv as _nv4q  # type: ignore[import-not-found]

            _NVFP4_QKV_MOD = _nv4q
        except Exception:
            _NVFP4_QKV_MOD = None
        _NVFP4_QKV_CHECKED = True
    return _NVFP4_QKV_MOD


def _autocast_compute_dtype(x: torch.Tensor) -> torch.dtype:
    """Return active CUDA autocast dtype (e.g. bf16) so custom Triton kernels never fall back to slow IEEE FP32
    when upstream GroupNorm (`ConvGNAct`) promotes activations to FP32!
    """
    if x.is_cuda and torch.is_autocast_enabled("cuda"):
        return torch.get_autocast_dtype("cuda")
    return x.dtype


# =============================================================================
# Configuration & Official ~400M Presets
# =============================================================================


@dataclass
class VOSModelConfig:
    family: Literal[
        "iso_fpn",
        "pyra_unetr",
        "stream_mem",
        "hyena_eomt",
        "delta_grid",
        "hymba_parallel",
        "dual_scale",
        "corr_4d",
        "delta_grid_v2",
        "corr_4d_v2",
        "corr_hymba_4d",
        "corr_delta_v3",
        "corr_4d_v3",
        "corr_gdn2_v3",
        "corr_delta_v4",
    ] = "iso_fpn"
    preset_name: str = "iso_bal_1408_3to1"

    # Shared spatial/temporal defaults (`512x512`, `T=8` -> exact pow2 FFT)
    t_len: int = 8
    img_size: int = 512
    patch_size: int = 16
    mlp_type: Literal["swiglu", "relu2"] = "swiglu"
    head_dim: int = 128
    qk_norm: bool = True
    rms_norm_eps: float = 1e-6
    hyena_backend: Literal["auto", "triton", "pytorch"] = "auto"
    film_mode: Literal["auto", "none", "patch_mean", "prompt_fg"] = "auto"
    grad_checkpoint: bool = False
    is_debug: bool = False
    min_matrix_dim: int = 512

    # Gen 3/4 Mixer / Attention / Register architectural knobs (strictly backward-compatible defaults)
    use_3d_rope: bool = True
    temporal_rope: bool = True
    rope_mode: Literal["auto", "3d", "2d_spatial", "none"] = "auto"
    fov_norm_rope: bool = False
    num_registers: int = 0
    spatial_temporal_mode: Literal["3d", "2d_plus_1d_bidir", "2d_plus_1d_causal"] = "3d"
    kernel_groups: int = 0
    short_conv_mode: Literal["3d", "spatial_2d", "separable", "none"] = "3d"
    out_linear_lr_scale: float = 1.0
    causal_temporal: bool = False
    drop_path_rate: float = 0.0
    use_dual_path_s4: bool = False
    use_convex_upsample: bool = False
    use_s2_convex_up: bool = False

    # Family 1, 4 & 5 (Isotropic / EoMT / DeltaGrid) trunk parameters
    d_model: int = 1408
    n_layers: int = 16
    d_ff: int = 3584
    layer_pattern: tuple[str, ...] = ()  # sequence of "H" and "A" of length n_layers
    dec_dim: int = 256
    stem_c2: int = 64
    stem_c4: int = 128
    kernel_hidden_dim: int = 64
    kernel_num_layers: int = 3
    num_blocks: int = 8
    film_hidden_dim: int = 64
    film_weight_decay: float = 5e-3

    # Family 2 (Hierarchical 4-Stage Pyramid) parameters
    stage_dims: tuple[int, ...] = (192, 384, 768, 1536)
    stage_depths: tuple[int, ...] = (2, 4, 16, 8)
    stage_d_ffs: tuple[int, ...] = (576, 1152, 2304, 4096)
    stage_patterns: tuple[tuple[str, ...], ...] = ()
    stage_kernel_hiddens: tuple[int, ...] = (32, 48, 64, 64)
    pyra_dec_dim: int = 256

    # Family 3 (Streaming Causal Memory-Bank) parameters
    mem_d_model: int = 1024
    mem_n_layers: int = 4
    mem_d_ff: int = 2816
    mem_max_frames: int = 6
    cutie_d_model: int = 512
    cutie_n_layers: int = 3
    cutie_d_ff: int = 1536
    cutie_num_queries: int = 16

    # Family 4 (HyenaEoMT) parameters
    eomt_num_queries: int = 64
    eomt_stage_a_layers: int = 12

    # Family 5 (DeltaGridHyena — Multi-Token 2D Spatial Delta-Grid VOS) parameters
    delta_grid_size: int = 16
    delta_enc_dim: int = 384
    delta_comp_dim: int = 512
    delta_comp_layers: int = 1
    delta_dec_dim: int = 320
    delta_dec_layers: int = 1
    delta_carry_mode: Literal["cumsum", "gated", "gated_v15", "none"] = "cumsum"
    delta_use_rope: bool = True
    delta_num_anchors: int = 0
    delta_dual_prompt_s16: bool = False
    delta_gate_dx: bool = False

    # Family 6 (HymbaVOS-Parallel: Parallel HyenaND-2D1D || FlashAttention3D + CLA-2 + Value Resid)
    hymba_d_h: int = 1024
    hymba_d_a: int = 768
    hymba_cla_stride: int = 2
    hymba_value_resid: bool = True

    # Family 7 (DualScale-HyenaFA: Persistent 64x64 p=8 Hyena2D1D <-> 16x16 FA Semantic Trunk)
    dual_d_hi: int = 512
    dual_d_ff_hi: int = 1024
    dual_bridge_every: int = 2
    dual_hi_kernel_groups: int = 64

    # Family 8 (CorrHyena-4D: All-Pairs t=0 Cost Volume + 4D Local Corr + L//2 Semantic Re-Query)
    corr_feat_dim: int = 192
    corr_out_dim: int = 256
    corr_radius: int = 3
    corr_mid_requery: bool = True

    # Gen 5 Correspondence / Decoder / Trunk Structural Knobs (strictly backward-compatible defaults)
    corr_mid_dim: int = 192
    corr_mid_out_dim: int = 256
    corr_mid_adj: bool = False
    corr_bidir_adj: bool = False
    corr_dustbin: bool = False
    corr_dual_softmax_cycle: bool = False
    use_value_resid: bool = False
    use_s8_anchor_corr: bool = False
    use_sobel_boundary: bool = False
    use_s8_aux: bool = False
    use_mhc2: bool = False

    # Family 5 v2 (DeltaGridHyena v2: 32x32 Tier-1 Hyena2D1D Stream <-> 16x16 DeltaTok Trunk + Parallel Carry)
    delta_v2_d_hi: int = 512
    delta_v2_d_ff_hi: int = 1024
    delta_v2_n_hi: int = 4
    delta_v2_hi_kernel_groups: int = 64

    # Gen 6 Architectural Modules & Calibration Knobs (strictly backward-compatible defaults)
    use_mf_bank: bool = False
    mf_bank_dim: int = 128
    use_motion_gate: bool = False
    use_cutie_drm: bool = False
    drm_dim: int = 256
    drm_num_ram: int = 8
    drm_num_drm: int = 8
    drm_layers: int = 2
    drm_heads: int = 4
    use_pointrend: bool = False
    pointrend_hidden: int = 192
    pointrend_train_pts: int = 1024
    pointrend_eval_pts: int = 2048
    pointrend_train_band: float = 3.0
    pointrend_eval_unc_thresh: float = 2.0
    pointrend_eval_occ_thresh: float = 0.35
    use_roi_refiner: bool = False
    roi_dim: int = 192
    roi_size: int = 32
    occ_detach_trunk: bool = False

    # Gen 6D/6E Hardware-Aware Speedup & Architecture Knobs (strictly backward-compatible defaults)
    stem_norm: Literal["gn", "rmsnorm2d"] = "gn"
    asym_kv_pool: bool = False
    asym_kv_min_hw: int = 24
    use_fp8_sdpa: bool = False
    use_m3: bool = False
    two_tap_decoder: bool = False

    # Gen 7 Native SPRINT-VOS, DeVOS Deformable Skip, IterCorr-2Pass & PixelShuffle4x (strictly backward-compatible defaults)
    use_sprint_vos: bool = False
    sprint_keep_ratio: float = 0.5
    sprint_salient_frac: float = 0.875
    sprint_dense_init_gamma: float = 0.05
    use_devos_skip: bool = False
    devos_n_points: int = 4
    devos_max_offset_px: float = 8.0
    use_iter_corr_2pass: bool = False
    iter_corr_dim: int = 64
    iter_corr_radius: int = 2
    use_pixelshuffle_4x: bool = False

    # Gen 8 ObjectPointerDistractorMFBank & Persistent SRAM Y-128 CorrYaad-ETTT (strictly backward-compatible defaults)
    use_ptr_dist_bank: bool = False
    ptr_dist_k_fg: int = 4
    ptr_dist_k_neg: int = 4
    yaad_heads: int = 8
    yaad_ns_steps: int = 3
    yaad_huber_mode: Literal["pseudo", "hard"] = "pseudo"

    # Gen 9 Fast2Tap-v2, FastIC2 & SOTA Architecture Knobs (strictly backward-compatible defaults)
    use_fast_2tap_v2: bool = False
    fast_2tap_slim_s2: bool = False
    fast_2tap_d2: int = 0
    use_fast_ic2: bool = False
    use_hr64_ridgelda: bool = False
    hr64_lda_dim: int = 64
    asym_kv_topk_k: int = 0
    use_obj_dist_q8: bool = False
    obj_dist_q8_dim: int = 256
    obj_dist_q8_mode: Literal["triton_v2", "legacy_lda"] = "triton_v2"
    use_gdn2_occ_freeze: bool = False
    use_adaptive_motion_gate: bool = False
    use_s8_win_fusion: bool = False
    s8_win_dim: int = 128
    use_ring_proto: bool = False
    use_occ_head_v2: bool = False
    # Gen 9B Blackwell sm_103 Gluon kernel switches (safe auto-fallback when ineligible)
    use_gluon_gdn2: bool = True
    use_gluon_nvfp4_bwd: bool = True

    # Gen 10A Pillar 1 — Multi-Object Joint-Track Shared-RGB Trunk (`G10-M1`)
    use_multi_obj_idbank: bool = False
    multi_obj_k_bank: int = 4
    multi_obj_k_train: int = 3
    multi_obj_p_canonical: float = 0.25
    multi_obj_p_k1_drop: float = 0.15
    multi_obj_dec_dim: int = 96

    # Gen 10A Pillar 2 — Hierarchical s=16 + s=8 Recurrent Memory (`G10-M2`)
    use_discmf_triton: bool = False
    discmf_dim: int = 64
    use_obj_ptr_bank: bool = False
    obj_ptr_recent: int = 6
    obj_ptr_long: int = 10
    obj_ptr_long_stride: int = 8
    use_mem_quality_head: bool = False
    mem_qual_write_thresh: float = 0.35
    use_s8_recmem: bool = False
    s8_glm_heads: int = 4
    s8_glm_head_dim: int = 16

    # Gen 10A Pillar 3 — Closed-Loop Upper Trunk & v0-Fixed AsymKV-v2 (`G10-M3`)
    use_trunk_mask_feedback: bool = False
    asym_kv_v0_resid_mode: Literal["off", "parent_gather", "exact_gather"] = "off"
    use_recycled_top2: bool = False
    recycled_top2_prob: float = 0.25

    # Gen 10A Lever 5/6 — Blackwell sm_103 Kernel Flags
    use_gluon_nvfp4_fwd: bool = False
    nvfp4_save_hpre_fp8: bool = False
    use_d3_l2_chunk_gn: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _pattern_3to1(n: int) -> tuple[str, ...]:
    return tuple("A" if (i % 4 == 3) else "H" for i in range(n))


def _pattern_1to1(n: int) -> tuple[str, ...]:
    return tuple("A" if (i % 2 == 1) else "H" for i in range(n))


def _pattern_1to3(n: int) -> tuple[str, ...]:
    return tuple("H" if (i % 4 == 0) else "A" for i in range(n))


def _pattern_7to1(n: int) -> tuple[str, ...]:
    return tuple("A" if (i % 8 == 7) else "H" for i in range(n))


def _pattern_5to1(n: int) -> tuple[str, ...]:
    # For L=16 -> FA at {5, 10, 15} (13H:3A, ~4.33–5:1); for L=24 -> FA at {5,11,17,23} (20H:4A, exact 5:1)
    if n == 16:
        return tuple("A" if i in (5, 10, 15) else "H" for i in range(16))
    return tuple("A" if (i % 6 == 5) else "H" for i in range(n))


def _pattern_hhaa(n: int) -> tuple[str, ...]:
    n_fa = max(1, n // 4)
    return tuple("H" for _ in range(n - n_fa)) + tuple("A" for _ in range(n_fa))


VOS_PRESETS: dict[str, dict[str, Any]] = {
    # --- Family 1: IsoHyena-FPN (10 official ~400M presets, all 391M–403M, 1.00x/1.00x sharding) ---
    "iso_bal_1408_3to1": dict(
        family="iso_fpn",
        d_model=1408,
        n_layers=16,
        d_ff=3840,
        mlp_type="swiglu",
        layer_pattern=_pattern_3to1(16),
    ),
    "iso_bal_1408_1to1": dict(
        family="iso_fpn",
        d_model=1408,
        n_layers=16,
        d_ff=3840,
        mlp_type="swiglu",
        layer_pattern=_pattern_1to1(16),
    ),
    "iso_bal_1408_7to1": dict(
        family="iso_fpn",
        d_model=1408,
        n_layers=16,
        d_ff=3840,
        mlp_type="swiglu",
        layer_pattern=_pattern_7to1(16),
    ),
    "iso_bal_1408_5to1": dict(
        family="iso_fpn",
        d_model=1408,
        n_layers=16,
        d_ff=3840,
        mlp_type="swiglu",
        layer_pattern=_pattern_5to1(16),
    ),
    "iso_bal_1408_hhaa": dict(
        family="iso_fpn",
        d_model=1408,
        n_layers=16,
        d_ff=3840,
        mlp_type="swiglu",
        layer_pattern=_pattern_hhaa(16),
    ),
    "iso_bal_1408_all_hyena": dict(
        family="iso_fpn",
        d_model=1408,
        n_layers=16,
        d_ff=3840,
        mlp_type="swiglu",
        layer_pattern=tuple("H" for _ in range(16)),
    ),
    "iso_bal_1408_all_fa": dict(
        family="iso_fpn",
        d_model=1408,
        n_layers=16,
        d_ff=3840,
        mlp_type="swiglu",
        layer_pattern=tuple("A" for _ in range(16)),
    ),
    "iso_nd_1024_l24": dict(
        family="iso_fpn",
        d_model=1024,
        n_layers=24,
        d_ff=3968,
        mlp_type="swiglu",
        layer_pattern=_pattern_3to1(24),
    ),
    "iso_ws_2048_l8": dict(
        family="iso_fpn",
        d_model=2048,
        n_layers=8,
        d_ff=5120,
        mlp_type="swiglu",
        layer_pattern=_pattern_3to1(8),
    ),
    "iso_bal_1408_relu2": dict(
        family="iso_fpn",
        d_model=1408,
        n_layers=16,
        d_ff=5760,
        mlp_type="relu2",
        layer_pattern=_pattern_3to1(16),
    ),
    # --- Gen 1B ("Compose the Winners") IsoHyena-FPN presets (film_mode="none" baked in, 392M–399M) ---
    "iso_bal_1408_1to1_fnone": dict(
        family="iso_fpn",
        d_model=1408,
        n_layers=16,
        d_ff=3840,
        mlp_type="swiglu",
        layer_pattern=_pattern_1to1(16),
        film_mode="none",
    ),
    "iso_bal_1408_1to1_relu2_fnone": dict(
        family="iso_fpn",
        d_model=1408,
        n_layers=16,
        d_ff=5760,
        mlp_type="relu2",
        layer_pattern=_pattern_1to1(16),
        film_mode="none",
    ),
    "iso_bal_1408_1to3_fnone": dict(
        family="iso_fpn",
        d_model=1408,
        n_layers=16,
        d_ff=3840,
        mlp_type="swiglu",
        layer_pattern=_pattern_1to3(16),
        film_mode="none",
    ),
    "iso_ws_2048_1to1_fnone": dict(
        family="iso_fpn",
        d_model=2048,
        n_layers=8,
        d_ff=7680,
        mlp_type="relu2",
        layer_pattern=_pattern_1to1(8),
        film_mode="none",
    ),
    "iso_ws_2048_1to1_swiglu_fnone": dict(
        family="iso_fpn",
        d_model=2048,
        n_layers=8,
        d_ff=5120,
        mlp_type="swiglu",
        layer_pattern=_pattern_1to1(8),
        film_mode="none",
    ),
    "iso_mid_1792_l12_1to1_fnone": dict(
        family="iso_fpn",
        d_model=1792,
        n_layers=12,
        d_ff=5504,
        mlp_type="relu2",
        layer_pattern=_pattern_1to1(12),
        film_mode="none",
    ),
    "iso_ws_2048_1to3_fnone": dict(
        family="iso_fpn",
        d_model=2048,
        n_layers=8,
        d_ff=7680,
        mlp_type="relu2",
        layer_pattern=_pattern_1to3(8),
        film_mode="none",
    ),
    "iso_mid_1792_l12_1to3_fnone": dict(
        family="iso_fpn",
        d_model=1792,
        n_layers=12,
        d_ff=5504,
        mlp_type="relu2",
        layer_pattern=_pattern_1to3(12),
        film_mode="none",
    ),
    # --- Gen 3 IsoHyena-FPN presets (NoPE / Temporal-NoPE / 4 Registers / Factorized 2D+1D HHHA) ---
    "iso_mid_1792_l12_1to3_nope_fnone": dict(
        family="iso_fpn",
        d_model=1792,
        n_layers=12,
        d_ff=5504,
        mlp_type="relu2",
        layer_pattern=_pattern_1to3(12),
        film_mode="none",
        use_3d_rope=False,
        num_registers=4,
    ),
    "iso_mid_1792_l12_1to3_tnope_fnone": dict(
        family="iso_fpn",
        d_model=1792,
        n_layers=12,
        d_ff=5504,
        mlp_type="relu2",
        layer_pattern=_pattern_1to3(12),
        film_mode="none",
        use_3d_rope=True,
        temporal_rope=False,
        num_registers=4,
    ),
    "iso_mid_1792_l12_1to3_2d1d_fnone": dict(
        family="iso_fpn",
        d_model=1792,
        n_layers=12,
        d_ff=5504,
        mlp_type="relu2",
        layer_pattern=_pattern_1to3(12),
        film_mode="none",
        spatial_temporal_mode="2d_plus_1d_bidir",
    ),
    "iso_mid_1792_l12_3to1_2d1d_nope_fnone": dict(
        family="iso_fpn",
        d_model=1792,
        n_layers=12,
        d_ff=5504,
        mlp_type="relu2",
        layer_pattern=_pattern_3to1(12),
        film_mode="none",
        spatial_temporal_mode="2d_plus_1d_bidir",
        use_3d_rope=False,
        num_registers=4,
    ),
    "iso_mid_1792_l12_1to1_2d1d_tnope_fnone": dict(
        family="iso_fpn",
        d_model=1792,
        n_layers=12,
        d_ff=5504,
        mlp_type="relu2",
        layer_pattern=_pattern_1to1(12),
        film_mode="none",
        spatial_temporal_mode="2d_plus_1d_bidir",
        use_3d_rope=True,
        temporal_rope=False,
        num_registers=4,
    ),
    "iso_mid_1792_l12_1to3_2d1d_s4convup_fnone": dict(
        family="iso_fpn",
        d_model=1792,
        n_layers=12,
        d_ff=5504,
        mlp_type="relu2",
        layer_pattern=_pattern_1to3(12),
        film_mode="none",
        spatial_temporal_mode="2d_plus_1d_bidir",
        use_dual_path_s4=True,
        use_convex_upsample=True,
    ),
    # --- Family 2: PyraHyena-UNETR (3 official ~400M presets, 1.00x/1.00x sharding) ---
    "pyra_hhaa": dict(
        family="pyra_unetr",
        stage_dims=(192, 384, 768, 1536),
        stage_depths=(2, 4, 16, 8),
        stage_d_ffs=(576, 1152, 2560, 4608),
        stage_patterns=(
            ("H", "H"),
            ("H", "H", "H", "H"),
            tuple("H" for _ in range(8)) + tuple("A" for _ in range(8)),
            tuple("A" for _ in range(8)),
        ),
        stage_kernel_hiddens=(32, 48, 64, 64),
        pyra_dec_dim=320,
        min_matrix_dim=512,
    ),
    "pyra_1to1_interleaved": dict(
        family="pyra_unetr",
        stage_dims=(192, 384, 768, 1536),
        stage_depths=(2, 4, 16, 8),
        stage_d_ffs=(576, 1152, 2560, 4608),
        stage_patterns=(
            ("H", "H"),
            ("H", "H", "H", "H"),
            _pattern_1to1(16),
            tuple("A" for _ in range(8)),
        ),
        stage_kernel_hiddens=(32, 48, 64, 64),
        pyra_dec_dim=320,
        min_matrix_dim=512,
    ),
    "pyra_12h4a": dict(
        family="pyra_unetr",
        stage_dims=(192, 384, 768, 1536),
        stage_depths=(2, 4, 16, 8),
        stage_d_ffs=(576, 1152, 2560, 4608),
        stage_patterns=(
            ("H", "H"),
            ("H", "H", "H", "H"),
            _pattern_3to1(16),
            tuple("A" for _ in range(8)),
        ),
        stage_kernel_hiddens=(32, 48, 64, 64),
        pyra_dec_dim=320,
        min_matrix_dim=512,
    ),
    # --- Family 3: StreamHyena-Mem (1 official ~400M preset, 1.02x/1.01x sharding) ---
    "stream_mem": dict(
        family="stream_mem",
        d_model=1280,
        n_layers=14,
        d_ff=3840,
        mlp_type="swiglu",
        # 10H + 4A (FA at indices 3, 7, 10, 13)
        layer_pattern=tuple("A" if i in (3, 7, 10, 13) else "H" for i in range(14)),
        mem_d_model=1024,
        mem_n_layers=4,
        mem_d_ff=2816,
        mem_max_frames=6,
        cutie_d_model=512,
        cutie_n_layers=3,
        cutie_d_ff=1536,
        cutie_num_queries=16,
        dec_dim=256,
        min_matrix_dim=768,
    ),
    # --- Family 4: HyenaEoMT (1 official ~400M preset, 1.00x/1.00x sharding) ---
    "hyena_eomt": dict(
        family="hyena_eomt",
        d_model=1408,
        n_layers=16,
        d_ff=3840,
        mlp_type="swiglu",
        eomt_stage_a_layers=12,
        eomt_num_queries=64,
        # Stage A (12): (HHHA)x3 = 9H+3A; Stage B (4): A, H, A, A = 1H+3A -> total 10H+6A
        layer_pattern=_pattern_3to1(12) + ("A", "H", "A", "A"),
        dec_dim=256,
        min_matrix_dim=512,
    ),
    # --- Family 5: DeltaGridHyena (Multi-Token 2D Spatial Delta-Grid VOS, 395M–400M, 1.00x/1.00x sharding) ---
    "delta_g16_1792_1to3_fnone": dict(
        family="delta_grid",
        d_model=1792,
        n_layers=12,
        d_ff=5248,
        mlp_type="relu2",
        layer_pattern=_pattern_1to3(12),
        film_mode="none",
        delta_grid_size=16,
        delta_enc_dim=384,
        delta_comp_dim=512,
        delta_comp_layers=1,
        delta_dec_dim=320,
        delta_dec_layers=1,
        delta_carry_mode="cumsum",
    ),
    "delta_g16_1792_1to3_gated_fnone": dict(
        family="delta_grid",
        d_model=1792,
        n_layers=12,
        d_ff=5248,
        mlp_type="relu2",
        layer_pattern=_pattern_1to3(12),
        film_mode="none",
        delta_grid_size=16,
        delta_enc_dim=384,
        delta_comp_dim=512,
        delta_comp_layers=1,
        delta_dec_dim=320,
        delta_dec_layers=1,
        delta_carry_mode="gated",
    ),
    "delta_g16_1792_1to3_nope_fnone": dict(
        family="delta_grid",
        d_model=1792,
        n_layers=12,
        d_ff=5248,
        mlp_type="relu2",
        layer_pattern=_pattern_1to3(12),
        film_mode="none",
        use_3d_rope=False,
        num_registers=4,
        delta_grid_size=16,
        delta_enc_dim=384,
        delta_comp_dim=512,
        delta_comp_layers=1,
        delta_dec_dim=320,
        delta_dec_layers=1,
        delta_carry_mode="cumsum",
    ),
    "delta_g16_1792_3to1_fnone": dict(
        family="delta_grid",
        d_model=1792,
        n_layers=12,
        d_ff=5248,
        mlp_type="relu2",
        layer_pattern=_pattern_3to1(12),
        film_mode="none",
        delta_grid_size=16,
        delta_enc_dim=384,
        delta_comp_dim=512,
        delta_comp_layers=1,
        delta_dec_dim=320,
        delta_dec_layers=1,
        delta_carry_mode="cumsum",
    ),
    "delta_g16_1792_3to1_2d1d_nope_fnone": dict(
        family="delta_grid",
        d_model=1792,
        n_layers=12,
        d_ff=5248,
        mlp_type="relu2",
        layer_pattern=_pattern_3to1(12),
        film_mode="none",
        spatial_temporal_mode="2d_plus_1d_bidir",
        use_3d_rope=False,
        num_registers=4,
        delta_grid_size=16,
        delta_enc_dim=384,
        delta_comp_dim=512,
        delta_comp_layers=1,
        delta_dec_dim=320,
        delta_dec_layers=1,
        delta_carry_mode="cumsum",
    ),
    "delta_g16_1792_1to1_fnone": dict(
        family="delta_grid",
        d_model=1792,
        n_layers=12,
        d_ff=5248,
        mlp_type="relu2",
        layer_pattern=_pattern_1to1(12),
        film_mode="none",
        delta_grid_size=16,
        delta_enc_dim=384,
        delta_comp_dim=512,
        delta_comp_layers=1,
        delta_dec_dim=320,
        delta_dec_layers=1,
        delta_carry_mode="cumsum",
    ),
    "delta_g16_2048_1to3_fnone": dict(
        family="delta_grid",
        d_model=2048,
        n_layers=8,
        d_ff=7552,
        mlp_type="relu2",
        layer_pattern=_pattern_1to3(8),
        film_mode="none",
        delta_grid_size=16,
        delta_enc_dim=384,
        delta_comp_dim=512,
        delta_comp_layers=1,
        delta_dec_dim=320,
        delta_dec_layers=1,
        delta_carry_mode="cumsum",
    ),
    "delta_g8_1792_1to3_fnone": dict(
        family="delta_grid",
        d_model=1792,
        n_layers=12,
        d_ff=5120,
        mlp_type="relu2",
        layer_pattern=_pattern_1to3(12),
        film_mode="none",
        delta_grid_size=8,
        delta_enc_dim=384,
        delta_comp_dim=512,
        delta_comp_layers=2,
        delta_dec_dim=320,
        delta_dec_layers=2,
        delta_carry_mode="cumsum",
    ),
    "delta_g8_1792_3to1_fnone": dict(
        family="delta_grid",
        d_model=1792,
        n_layers=12,
        d_ff=5120,
        mlp_type="relu2",
        layer_pattern=_pattern_3to1(12),
        film_mode="none",
        spatial_temporal_mode="2d_plus_1d_bidir",
        use_3d_rope=False,
        num_registers=4,
        delta_grid_size=8,
        delta_enc_dim=384,
        delta_comp_dim=512,
        delta_comp_layers=2,
        delta_dec_dim=320,
        delta_dec_layers=2,
        delta_carry_mode="cumsum",
    ),
    # --- Family 5 v1.5 (`#311` Upgraded: GatedCarry + 8 FG/BG Anchors + DualPathS4 + 4x ConvexUp + 2D+1D) ---
    "delta_g16_v15_1792_1to1_2d1d": dict(
        family="delta_grid",
        d_model=1792,
        n_layers=12,
        d_ff=5184,
        mlp_type="relu2",
        layer_pattern=_pattern_1to1(12),
        film_mode="none",
        spatial_temporal_mode="2d_plus_1d_bidir",
        use_3d_rope=True,
        temporal_rope=False,
        rope_mode="2d_spatial",
        num_registers=4,
        use_dual_path_s4=True,
        use_convex_upsample=True,
        delta_grid_size=16,
        delta_enc_dim=384,
        delta_comp_dim=512,
        delta_comp_layers=1,
        delta_dec_dim=320,
        delta_dec_layers=1,
        delta_carry_mode="gated_v15",
        delta_num_anchors=8,
        delta_dual_prompt_s16=True,
        delta_gate_dx=True,
    ),
    "delta_g16_v15_1792_1to1_cumsum": dict(
        family="delta_grid",
        d_model=1792,
        n_layers=12,
        d_ff=5184,
        mlp_type="relu2",
        layer_pattern=_pattern_1to1(12),
        film_mode="none",
        spatial_temporal_mode="2d_plus_1d_bidir",
        use_3d_rope=True,
        temporal_rope=False,
        rope_mode="2d_spatial",
        num_registers=4,
        use_dual_path_s4=True,
        use_convex_upsample=True,
        delta_grid_size=16,
        delta_enc_dim=384,
        delta_comp_dim=512,
        delta_comp_layers=1,
        delta_dec_dim=320,
        delta_dec_layers=1,
        delta_carry_mode="cumsum",
        delta_num_anchors=8,
        delta_dual_prompt_s16=True,
        delta_gate_dx=True,
    ),
    "delta_g16_v15_1792_1to1_nocarry": dict(
        family="delta_grid",
        d_model=1792,
        n_layers=12,
        d_ff=5184,
        mlp_type="relu2",
        layer_pattern=_pattern_1to1(12),
        film_mode="none",
        spatial_temporal_mode="2d_plus_1d_bidir",
        use_3d_rope=True,
        temporal_rope=False,
        rope_mode="2d_spatial",
        num_registers=4,
        use_dual_path_s4=True,
        use_convex_upsample=True,
        delta_grid_size=16,
        delta_enc_dim=384,
        delta_comp_dim=512,
        delta_comp_layers=1,
        delta_dec_dim=320,
        delta_dec_layers=1,
        delta_carry_mode="none",
        delta_num_anchors=8,
        delta_dual_prompt_s16=True,
        delta_gate_dx=True,
    ),
    "delta_g16_v15_1792_3to1_2d1d": dict(
        family="delta_grid",
        d_model=1792,
        n_layers=12,
        d_ff=5184,
        mlp_type="relu2",
        layer_pattern=_pattern_3to1(12),
        film_mode="none",
        spatial_temporal_mode="2d_plus_1d_bidir",
        use_3d_rope=False,
        num_registers=4,
        use_dual_path_s4=True,
        use_convex_upsample=True,
        delta_grid_size=16,
        delta_enc_dim=384,
        delta_comp_dim=512,
        delta_comp_layers=1,
        delta_dec_dim=320,
        delta_dec_layers=1,
        delta_carry_mode="gated_v15",
        delta_num_anchors=8,
        delta_dual_prompt_s16=True,
        delta_gate_dx=True,
    ),
    "delta_g16_v15_1792_1to3_2d1d": dict(
        family="delta_grid",
        d_model=1792,
        n_layers=12,
        d_ff=5184,
        mlp_type="relu2",
        layer_pattern=_pattern_1to3(12),
        film_mode="none",
        spatial_temporal_mode="2d_plus_1d_bidir",
        use_3d_rope=True,
        temporal_rope=False,
        num_registers=4,
        use_dual_path_s4=True,
        use_convex_upsample=True,
        delta_grid_size=16,
        delta_enc_dim=384,
        delta_comp_dim=512,
        delta_comp_layers=1,
        delta_dec_dim=320,
        delta_dec_layers=1,
        delta_carry_mode="gated_v15",
        delta_num_anchors=8,
        delta_dual_prompt_s16=True,
        delta_gate_dx=True,
    ),
    "delta_g16_v15_2048_1to1_2d1d": dict(
        family="delta_grid",
        d_model=2048,
        n_layers=8,
        d_ff=7424,
        mlp_type="relu2",
        layer_pattern=_pattern_1to1(8),
        film_mode="none",
        spatial_temporal_mode="2d_plus_1d_bidir",
        use_3d_rope=True,
        temporal_rope=False,
        num_registers=4,
        use_dual_path_s4=True,
        use_convex_upsample=True,
        delta_grid_size=16,
        delta_enc_dim=384,
        delta_comp_dim=512,
        delta_comp_layers=1,
        delta_dec_dim=320,
        delta_dec_layers=1,
        delta_carry_mode="gated_v15",
        delta_num_anchors=8,
        delta_dual_prompt_s16=True,
        delta_gate_dx=True,
    ),
    "delta_g8_v15_1792_1to1_2d1d": dict(
        family="delta_grid",
        d_model=1792,
        n_layers=12,
        d_ff=4992,
        mlp_type="relu2",
        layer_pattern=_pattern_1to1(12),
        film_mode="none",
        spatial_temporal_mode="2d_plus_1d_bidir",
        use_3d_rope=True,
        temporal_rope=False,
        num_registers=4,
        use_dual_path_s4=True,
        use_convex_upsample=True,
        delta_grid_size=8,
        delta_enc_dim=384,
        delta_comp_dim=512,
        delta_comp_layers=2,
        delta_dec_dim=320,
        delta_dec_layers=2,
        delta_carry_mode="gated_v15",
        delta_num_anchors=8,
        delta_dual_prompt_s16=True,
        delta_gate_dx=True,
    ),
    # --- Gen 4 Family 6: HymbaVOS-Parallel (Parallel Hyena2D1D || 2DS-RoPE FA + CLA-2 + Value Resid) ---
    "hymba_1792_l12_cla2_tnope": dict(
        family="hymba_parallel",
        d_model=1792,
        hymba_d_h=1024,
        hymba_d_a=768,
        hymba_cla_stride=2,
        hymba_value_resid=True,
        n_layers=12,
        d_ff=5760,
        mlp_type="relu2",
        head_dim=128,
        film_mode="none",
        spatial_temporal_mode="2d_plus_1d_bidir",
        kernel_groups=128,
        short_conv_mode="separable",
        use_3d_rope=True,
        temporal_rope=False,
        rope_mode="2d_spatial",
        num_registers=4,
        delta_num_anchors=4,
        use_dual_path_s4=True,
        use_s2_convex_up=True,
    ),
    "hymba_ws_2048_l8_cla2_tnope": dict(
        family="hymba_parallel",
        d_model=2048,
        hymba_d_h=1024,
        hymba_d_a=1024,
        hymba_cla_stride=2,
        hymba_value_resid=True,
        n_layers=8,
        d_ff=8192,
        mlp_type="relu2",
        head_dim=128,
        film_mode="none",
        spatial_temporal_mode="2d_plus_1d_bidir",
        kernel_groups=128,
        short_conv_mode="separable",
        use_3d_rope=True,
        temporal_rope=False,
        rope_mode="2d_spatial",
        num_registers=4,
        delta_num_anchors=4,
        use_dual_path_s4=True,
        use_s2_convex_up=True,
    ),
    # --- Gen 4 Family 7: DualScale-HyenaFA (Persistent 64x64 p=8 Hyena2D1D <-> 16x16 Semantic Trunk) ---
    "dualscale_64h512_16a1792_l12": dict(
        family="dual_scale",
        d_model=1792,
        n_layers=12,
        d_ff=4608,
        mlp_type="relu2",
        head_dim=128,
        layer_pattern=("H", "A", "A") * 4,
        film_mode="none",
        spatial_temporal_mode="2d_plus_1d_bidir",
        kernel_groups=224,
        short_conv_mode="separable",
        use_3d_rope=True,
        temporal_rope=False,
        rope_mode="2d_spatial",
        dual_d_hi=512,
        dual_d_ff_hi=1024,
        dual_bridge_every=2,
        dual_hi_kernel_groups=64,
        num_registers=4,
        delta_num_anchors=8,
        use_dual_path_s4=True,
        use_s2_convex_up=True,
    ),
    "dualscale_64h512_16a2048_l8": dict(
        family="dual_scale",
        d_model=2048,
        n_layers=8,
        d_ff=6912,
        mlp_type="relu2",
        head_dim=128,
        layer_pattern=("H", "A", "A", "A") * 2,
        film_mode="none",
        spatial_temporal_mode="2d_plus_1d_bidir",
        kernel_groups=256,
        short_conv_mode="separable",
        use_3d_rope=True,
        temporal_rope=False,
        rope_mode="2d_spatial",
        dual_d_hi=512,
        dual_d_ff_hi=1280,
        dual_bridge_every=2,
        dual_hi_kernel_groups=64,
        num_registers=4,
        delta_num_anchors=8,
        use_dual_path_s4=True,
        use_s2_convex_up=True,
    ),
    # --- Gen 4 Family 8: CorrHyena-4D (32x32 2D+1D + t=0 Cost Volume + 4D Local Corr + L//2 Re-Query) ---
    "corr4d_1792_l12_1to3_2d1d": dict(
        family="corr_4d",
        d_model=1792,
        n_layers=12,
        d_ff=5376,
        mlp_type="relu2",
        head_dim=128,
        layer_pattern=_pattern_1to3(12),
        film_mode="none",
        spatial_temporal_mode="2d_plus_1d_bidir",
        kernel_groups=224,
        short_conv_mode="separable",
        use_3d_rope=True,
        temporal_rope=False,
        rope_mode="2d_spatial",
        num_registers=4,
        corr_feat_dim=192,
        corr_out_dim=256,
        corr_radius=3,
        corr_mid_requery=True,
        use_dual_path_s4=True,
        use_s2_convex_up=True,
    ),
    "corr4d_1792_l12_1to1_2d1d": dict(
        family="corr_4d",
        d_model=1792,
        n_layers=12,
        d_ff=5376,
        mlp_type="relu2",
        head_dim=128,
        layer_pattern=_pattern_1to1(12),
        film_mode="none",
        spatial_temporal_mode="2d_plus_1d_bidir",
        kernel_groups=224,
        short_conv_mode="separable",
        use_3d_rope=True,
        temporal_rope=False,
        rope_mode="2d_spatial",
        num_registers=4,
        corr_feat_dim=192,
        corr_out_dim=256,
        corr_radius=3,
        corr_mid_requery=True,
        use_dual_path_s4=True,
        use_s2_convex_up=True,
    ),
    # --- Gen 4 Family 5 v2: DeltaGridHyena v2 (32x32 Tier-1 Hyena2D1D <-> 16x16 DeltaTok + Parallel Carry) ---
    "delta_v2_g16_1792_l12_1to3": dict(
        family="delta_grid_v2",
        d_model=1792,
        n_layers=12,
        d_ff=5120,
        mlp_type="relu2",
        head_dim=128,
        layer_pattern=_pattern_1to3(12),
        film_mode="none",
        spatial_temporal_mode="2d_plus_1d_bidir",
        kernel_groups=224,
        short_conv_mode="separable",
        use_3d_rope=True,
        temporal_rope=False,
        rope_mode="2d_spatial",
        delta_v2_d_hi=512,
        delta_v2_d_ff_hi=1024,
        delta_v2_n_hi=4,
        delta_v2_hi_kernel_groups=64,
        num_registers=4,
        delta_num_anchors=8,
        use_dual_path_s4=True,
        use_s2_convex_up=True,
    ),
    "delta_v2_g16_2048_l8_1to3": dict(
        family="delta_grid_v2",
        d_model=2048,
        n_layers=8,
        d_ff=7168,
        mlp_type="relu2",
        head_dim=128,
        layer_pattern=_pattern_1to3(8),
        film_mode="none",
        spatial_temporal_mode="2d_plus_1d_bidir",
        kernel_groups=256,
        short_conv_mode="separable",
        use_3d_rope=True,
        temporal_rope=False,
        rope_mode="2d_spatial",
        delta_v2_d_hi=512,
        delta_v2_d_ff_hi=1024,
        delta_v2_n_hi=4,
        delta_v2_hi_kernel_groups=64,
        num_registers=4,
        delta_num_anchors=8,
        use_dual_path_s4=True,
        use_s2_convex_up=True,
    ),
    # --- Gen 5 Families (6 official ~400M presets, ALL n_prefix=8 -> 100% MXFP8, 1.000x/1.000x sharding!) ---
    "corr4d_v2_1792_l12_1to3": dict(
        family="corr_4d_v2",
        d_model=1792,
        n_layers=12,
        d_ff=5376,
        mlp_type="relu2",
        head_dim=128,
        layer_pattern=_pattern_1to3(12),
        film_mode="none",
        spatial_temporal_mode="2d_plus_1d_bidir",
        kernel_groups=224,
        short_conv_mode="separable",
        use_3d_rope=True,
        temporal_rope=False,
        rope_mode="2d_spatial",
        fov_norm_rope=True,
        num_registers=4,
        delta_num_anchors=4,
        corr_feat_dim=192,
        corr_out_dim=256,
        corr_mid_dim=192,
        corr_mid_out_dim=256,
        corr_radius=3,
        corr_mid_requery=True,
        corr_mid_adj=True,
        corr_bidir_adj=False,
        corr_dustbin=True,
        corr_dual_softmax_cycle=True,
        use_value_resid=True,
        use_s8_anchor_corr=True,
        use_dual_path_s4=True,
        use_s2_convex_up=True,
        use_sobel_boundary=True,
        use_s8_aux=True,
        use_mhc2=False,
    ),
    "corr4d_v2_2048_l8_1to3": dict(
        family="corr_4d_v2",
        d_model=2048,
        n_layers=8,
        d_ff=7680,
        mlp_type="relu2",
        head_dim=128,
        layer_pattern=_pattern_1to3(8),
        film_mode="none",
        spatial_temporal_mode="2d_plus_1d_bidir",
        kernel_groups=256,
        short_conv_mode="separable",
        use_3d_rope=True,
        temporal_rope=False,
        rope_mode="2d_spatial",
        fov_norm_rope=True,
        num_registers=4,
        delta_num_anchors=4,
        corr_feat_dim=192,
        corr_out_dim=256,
        corr_mid_dim=192,
        corr_mid_out_dim=256,
        corr_radius=3,
        corr_mid_requery=True,
        corr_mid_adj=True,
        corr_bidir_adj=False,
        corr_dustbin=True,
        corr_dual_softmax_cycle=True,
        use_value_resid=True,
        use_s8_anchor_corr=True,
        use_dual_path_s4=True,
        use_s2_convex_up=True,
        use_sobel_boundary=True,
        use_s8_aux=True,
        use_mhc2=False,
    ),
    "corr4d_v2_2048_l8_1to1": dict(
        family="corr_4d_v2",
        d_model=2048,
        n_layers=8,
        d_ff=7680,
        mlp_type="relu2",
        head_dim=128,
        layer_pattern=_pattern_1to1(8),
        film_mode="none",
        spatial_temporal_mode="2d_plus_1d_bidir",
        kernel_groups=256,
        short_conv_mode="separable",
        use_3d_rope=True,
        temporal_rope=False,
        rope_mode="2d_spatial",
        fov_norm_rope=True,
        num_registers=4,
        delta_num_anchors=4,
        corr_feat_dim=192,
        corr_out_dim=256,
        corr_mid_dim=192,
        corr_mid_out_dim=256,
        corr_radius=3,
        corr_mid_requery=True,
        corr_mid_adj=True,
        corr_bidir_adj=False,
        corr_dustbin=True,
        corr_dual_softmax_cycle=True,
        use_value_resid=True,
        use_s8_anchor_corr=True,
        use_dual_path_s4=True,
        use_s2_convex_up=True,
        use_sobel_boundary=True,
        use_s8_aux=True,
        use_mhc2=False,
    ),
    "corr4d_v2_2048_l8_1to3_mhc2": dict(
        family="corr_4d_v2",
        d_model=2048,
        n_layers=8,
        d_ff=7680,
        mlp_type="relu2",
        head_dim=128,
        layer_pattern=_pattern_1to3(8),
        film_mode="none",
        spatial_temporal_mode="2d_plus_1d_bidir",
        kernel_groups=256,
        short_conv_mode="separable",
        use_3d_rope=True,
        temporal_rope=False,
        rope_mode="2d_spatial",
        fov_norm_rope=True,
        num_registers=4,
        delta_num_anchors=4,
        corr_feat_dim=192,
        corr_out_dim=256,
        corr_mid_dim=192,
        corr_mid_out_dim=256,
        corr_radius=3,
        corr_mid_requery=True,
        corr_mid_adj=True,
        corr_bidir_adj=False,
        corr_dustbin=True,
        corr_dual_softmax_cycle=True,
        use_value_resid=True,
        use_s8_anchor_corr=True,
        use_dual_path_s4=True,
        use_s2_convex_up=True,
        use_sobel_boundary=True,
        use_s8_aux=True,
        use_mhc2=True,
    ),
    "corrhymba_2048_l8_cla2": dict(
        family="corr_hymba_4d",
        d_model=2048,
        hymba_d_h=1024,
        hymba_d_a=1024,
        hymba_cla_stride=2,
        hymba_value_resid=True,
        n_layers=8,
        d_ff=8192,
        mlp_type="relu2",
        head_dim=128,
        film_mode="none",
        spatial_temporal_mode="2d_plus_1d_bidir",
        kernel_groups=128,
        short_conv_mode="separable",
        use_3d_rope=True,
        temporal_rope=False,
        rope_mode="2d_spatial",
        fov_norm_rope=True,
        num_registers=4,
        delta_num_anchors=4,
        corr_feat_dim=192,
        corr_out_dim=256,
        corr_mid_dim=192,
        corr_mid_out_dim=256,
        corr_radius=3,
        corr_mid_requery=True,
        corr_mid_adj=True,
        corr_bidir_adj=False,
        corr_dustbin=True,
        corr_dual_softmax_cycle=True,
        use_value_resid=True,
        use_s8_anchor_corr=True,
        use_dual_path_s4=True,
        use_s2_convex_up=True,
        use_sobel_boundary=True,
        use_s8_aux=True,
        use_mhc2=False,
    ),
    "corrdelta_v3_2048_l8_1to3": dict(
        family="corr_delta_v3",
        d_model=2048,
        n_layers=8,
        d_ff=7168,
        mlp_type="relu2",
        head_dim=128,
        layer_pattern=_pattern_1to3(8),
        film_mode="none",
        spatial_temporal_mode="2d_plus_1d_bidir",
        kernel_groups=256,
        short_conv_mode="separable",
        use_3d_rope=True,
        temporal_rope=False,
        rope_mode="2d_spatial",
        fov_norm_rope=True,
        delta_v2_d_hi=512,
        delta_v2_d_ff_hi=1024,
        delta_v2_n_hi=4,
        delta_v2_hi_kernel_groups=64,
        num_registers=4,
        delta_num_anchors=4,
        corr_feat_dim=192,
        corr_out_dim=256,
        corr_mid_dim=192,
        corr_mid_out_dim=256,
        corr_radius=3,
        corr_mid_requery=True,
        corr_mid_adj=True,
        corr_bidir_adj=False,
        corr_dustbin=True,
        corr_dual_softmax_cycle=True,
        use_value_resid=True,
        use_s8_anchor_corr=True,
        use_dual_path_s4=True,
        use_s2_convex_up=True,
        use_sobel_boundary=True,
        use_s8_aux=True,
        use_mhc2=False,
    ),
    # --- Generation 6 Official ~400M Presets (100% MXFP8 n_prefix=8, 1.0000x 8-GPU sharding, nos8 default) ---
    "corr4d_v3_2048_l8_1to3": dict(
        family="corr_4d_v3",
        d_model=2048,
        n_layers=8,
        d_ff=7680,
        mlp_type="relu2",
        head_dim=128,
        layer_pattern=_pattern_1to3(8),
        film_mode="none",
        spatial_temporal_mode="2d_plus_1d_bidir",
        kernel_groups=256,
        short_conv_mode="separable",
        use_3d_rope=True,
        temporal_rope=False,
        rope_mode="2d_spatial",
        fov_norm_rope=True,
        num_registers=4,
        delta_num_anchors=4,
        corr_feat_dim=192,
        corr_out_dim=256,
        corr_mid_dim=192,
        corr_mid_out_dim=256,
        corr_radius=3,
        corr_mid_requery=True,
        corr_mid_adj=True,
        corr_bidir_adj=False,
        corr_dustbin=True,
        corr_dual_softmax_cycle=True,
        use_value_resid=True,
        use_s8_anchor_corr=False,
        use_dual_path_s4=True,
        use_s2_convex_up=True,
        use_sobel_boundary=True,
        use_s8_aux=False,
        use_mhc2=False,
        use_mf_bank=True,
        mf_bank_dim=128,
        use_motion_gate=True,
        use_cutie_drm=True,
        drm_dim=256,
        drm_num_ram=8,
        drm_num_drm=8,
        drm_layers=2,
        drm_heads=4,
        use_pointrend=True,
        pointrend_hidden=192,
        pointrend_train_pts=1024,
        pointrend_eval_pts=2048,
        use_roi_refiner=False,
    ),
    "corr4d_v3_2048_l8_roi": dict(
        family="corr_4d_v3",
        d_model=2048,
        n_layers=8,
        d_ff=7680,
        mlp_type="relu2",
        head_dim=128,
        layer_pattern=_pattern_1to3(8),
        film_mode="none",
        spatial_temporal_mode="2d_plus_1d_bidir",
        kernel_groups=256,
        short_conv_mode="separable",
        use_3d_rope=True,
        temporal_rope=False,
        rope_mode="2d_spatial",
        fov_norm_rope=True,
        num_registers=4,
        delta_num_anchors=4,
        corr_feat_dim=192,
        corr_out_dim=256,
        corr_mid_dim=192,
        corr_mid_out_dim=256,
        corr_radius=3,
        corr_mid_requery=True,
        corr_mid_adj=True,
        corr_bidir_adj=False,
        corr_dustbin=True,
        corr_dual_softmax_cycle=True,
        use_value_resid=True,
        use_s8_anchor_corr=False,
        use_dual_path_s4=True,
        use_s2_convex_up=True,
        use_sobel_boundary=True,
        use_s8_aux=False,
        use_mhc2=False,
        use_mf_bank=True,
        mf_bank_dim=128,
        use_motion_gate=True,
        use_cutie_drm=True,
        drm_dim=256,
        drm_num_ram=8,
        drm_num_drm=8,
        drm_layers=2,
        drm_heads=4,
        use_pointrend=True,
        pointrend_hidden=192,
        pointrend_train_pts=1024,
        pointrend_eval_pts=2048,
        use_roi_refiner=True,
        roi_dim=192,
        roi_size=32,
    ),
    "corrgdn2_v2_2048_l8": dict(
        family="corr_4d_v2",
        d_model=2048,
        n_layers=8,
        d_ff=7680,
        mlp_type="relu2",
        head_dim=128,
        layer_pattern=("H", "G", "A", "A", "H", "G", "A", "A"),
        film_mode="none",
        spatial_temporal_mode="2d_plus_1d_bidir",
        kernel_groups=256,
        short_conv_mode="separable",
        use_3d_rope=True,
        temporal_rope=False,
        rope_mode="2d_spatial",
        fov_norm_rope=True,
        num_registers=4,
        delta_num_anchors=4,
        corr_feat_dim=192,
        corr_out_dim=256,
        corr_mid_dim=192,
        corr_mid_out_dim=256,
        corr_radius=3,
        corr_mid_requery=True,
        corr_mid_adj=True,
        corr_bidir_adj=False,
        corr_dustbin=True,
        corr_dual_softmax_cycle=True,
        use_value_resid=True,
        use_s8_anchor_corr=False,
        use_dual_path_s4=True,
        use_s2_convex_up=True,
        use_sobel_boundary=True,
        use_s8_aux=False,
        use_mhc2=False,
    ),
    "corrgdn2_3to1_v2_2048_l8": dict(
        family="corr_4d_v2",
        d_model=2048,
        n_layers=8,
        d_ff=7680,
        mlp_type="relu2",
        head_dim=128,
        layer_pattern=("H", "G", "G", "A", "H", "G", "G", "A"),
        film_mode="none",
        spatial_temporal_mode="2d_plus_1d_bidir",
        kernel_groups=256,
        short_conv_mode="separable",
        use_3d_rope=True,
        temporal_rope=False,
        rope_mode="2d_spatial",
        fov_norm_rope=True,
        num_registers=4,
        delta_num_anchors=4,
        corr_feat_dim=192,
        corr_out_dim=256,
        corr_mid_dim=192,
        corr_mid_out_dim=256,
        corr_radius=3,
        corr_mid_requery=True,
        corr_mid_adj=True,
        corr_bidir_adj=False,
        corr_dustbin=True,
        corr_dual_softmax_cycle=True,
        use_value_resid=True,
        use_s8_anchor_corr=False,
        use_dual_path_s4=True,
        use_s2_convex_up=True,
        use_sobel_boundary=True,
        use_s8_aux=False,
        use_mhc2=False,
        stem_norm="gn",
        asym_kv_pool=False,
    ),
    "corrgdn2_3to1_asym_v2_2048_l8": dict(
        family="corr_4d_v2",
        d_model=2048,
        n_layers=8,
        d_ff=7680,
        mlp_type="relu2",
        head_dim=128,
        layer_pattern=("H", "G", "G", "A", "H", "G", "G", "A"),
        film_mode="none",
        spatial_temporal_mode="2d_plus_1d_bidir",
        kernel_groups=256,
        short_conv_mode="separable",
        use_3d_rope=True,
        temporal_rope=False,
        rope_mode="2d_spatial",
        fov_norm_rope=True,
        num_registers=4,
        delta_num_anchors=4,
        corr_feat_dim=192,
        corr_out_dim=256,
        corr_mid_dim=192,
        corr_mid_out_dim=256,
        corr_radius=3,
        corr_mid_requery=True,
        corr_mid_adj=True,
        corr_bidir_adj=False,
        corr_dustbin=True,
        corr_dual_softmax_cycle=True,
        use_value_resid=True,
        use_s8_anchor_corr=False,
        use_dual_path_s4=True,
        use_s2_convex_up=True,
        use_sobel_boundary=True,
        use_s8_aux=False,
        use_mhc2=False,
        stem_norm="rmsnorm2d",
        asym_kv_pool=True,
    ),
    "corrgdn2_3to1_mfbank_2048_l8": dict(
        family="corr_gdn2_v3",
        d_model=2048,
        n_layers=8,
        d_ff=7680,
        mlp_type="relu2",
        head_dim=128,
        layer_pattern=("H", "G", "G", "A", "H", "G", "G", "A"),
        film_mode="none",
        spatial_temporal_mode="2d_plus_1d_bidir",
        kernel_groups=256,
        short_conv_mode="separable",
        use_3d_rope=True,
        temporal_rope=False,
        rope_mode="2d_spatial",
        fov_norm_rope=True,
        num_registers=4,
        delta_num_anchors=4,
        corr_feat_dim=192,
        corr_out_dim=256,
        corr_mid_dim=192,
        corr_mid_out_dim=256,
        corr_radius=3,
        corr_mid_requery=True,
        corr_mid_adj=True,
        corr_bidir_adj=False,
        corr_dustbin=True,
        corr_dual_softmax_cycle=True,
        use_value_resid=True,
        use_s8_anchor_corr=False,
        use_dual_path_s4=True,
        use_s2_convex_up=True,
        use_sobel_boundary=True,
        use_s8_aux=False,
        use_mhc2=False,
        use_mf_bank=True,
        mf_bank_dim=128,
        use_motion_gate=True,
        use_cutie_drm=False,
        use_pointrend=False,
        use_roi_refiner=False,
        stem_norm="rmsnorm2d",
        asym_kv_pool=True,
    ),
    # Gen 6E Clean-GN 3:1 + MFBank / AsymKV-Unbundle / GDN2-M3 / 2-Tap Presets (~396-398M, 48/48 MXFP8, 1.0000x sharded)
    "corrgdn2_3to1_mfbank_gn_2048_l8": dict(
        family="corr_gdn2_v3",
        d_model=2048,
        n_layers=8,
        d_ff=7680,
        mlp_type="relu2",
        head_dim=128,
        layer_pattern=("H", "G", "G", "A", "H", "G", "G", "A"),
        film_mode="none",
        spatial_temporal_mode="2d_plus_1d_bidir",
        kernel_groups=256,
        short_conv_mode="separable",
        use_3d_rope=True,
        temporal_rope=False,
        rope_mode="2d_spatial",
        fov_norm_rope=True,
        num_registers=4,
        delta_num_anchors=4,
        corr_feat_dim=192,
        corr_out_dim=256,
        corr_mid_dim=192,
        corr_mid_out_dim=256,
        corr_radius=3,
        corr_mid_requery=True,
        corr_mid_adj=True,
        corr_bidir_adj=False,
        corr_dustbin=True,
        corr_dual_softmax_cycle=True,
        use_value_resid=True,
        use_s8_anchor_corr=False,
        use_dual_path_s4=True,
        use_s2_convex_up=True,
        use_sobel_boundary=True,
        use_s8_aux=False,
        use_mhc2=False,
        use_mf_bank=True,
        mf_bank_dim=128,
        use_motion_gate=True,
        use_cutie_drm=False,
        use_pointrend=False,
        use_roi_refiner=False,
        stem_norm="gn",
        asym_kv_pool=False,
        use_m3=False,
        two_tap_decoder=False,
    ),
    "corrgdn2_3to1_asym_gn_2048_l8": dict(
        family="corr_4d_v2",
        d_model=2048,
        n_layers=8,
        d_ff=7680,
        mlp_type="relu2",
        head_dim=128,
        layer_pattern=("H", "G", "G", "A", "H", "G", "G", "A"),
        film_mode="none",
        spatial_temporal_mode="2d_plus_1d_bidir",
        kernel_groups=256,
        short_conv_mode="separable",
        use_3d_rope=True,
        temporal_rope=False,
        rope_mode="2d_spatial",
        fov_norm_rope=True,
        num_registers=4,
        delta_num_anchors=4,
        corr_feat_dim=192,
        corr_out_dim=256,
        corr_mid_dim=192,
        corr_mid_out_dim=256,
        corr_radius=3,
        corr_mid_requery=True,
        corr_mid_adj=True,
        corr_bidir_adj=False,
        corr_dustbin=True,
        corr_dual_softmax_cycle=True,
        use_value_resid=True,
        use_s8_anchor_corr=False,
        use_dual_path_s4=True,
        use_s2_convex_up=True,
        use_sobel_boundary=True,
        use_s8_aux=False,
        use_mhc2=False,
        stem_norm="gn",
        asym_kv_pool=True,
        use_m3=False,
        two_tap_decoder=False,
    ),
    "corrgdn2_m3_3to1_v2_2048_l8": dict(
        family="corr_4d_v2",
        d_model=2048,
        n_layers=8,
        d_ff=7680,
        mlp_type="relu2",
        head_dim=128,
        layer_pattern=("H", "G", "G", "A", "H", "G", "G", "A"),
        film_mode="none",
        spatial_temporal_mode="2d_plus_1d_bidir",
        kernel_groups=256,
        short_conv_mode="separable",
        use_3d_rope=True,
        temporal_rope=False,
        rope_mode="2d_spatial",
        fov_norm_rope=True,
        num_registers=4,
        delta_num_anchors=4,
        corr_feat_dim=192,
        corr_out_dim=256,
        corr_mid_dim=192,
        corr_mid_out_dim=256,
        corr_radius=3,
        corr_mid_requery=True,
        corr_mid_adj=True,
        corr_bidir_adj=False,
        corr_dustbin=True,
        corr_dual_softmax_cycle=True,
        use_value_resid=True,
        use_s8_anchor_corr=False,
        use_dual_path_s4=True,
        use_s2_convex_up=True,
        use_sobel_boundary=True,
        use_s8_aux=False,
        use_mhc2=False,
        stem_norm="gn",
        asym_kv_pool=False,
        use_m3=True,
        two_tap_decoder=False,
    ),
    "corrgdn2_m3_3to1_mfbank_gn_2048_l8": dict(
        family="corr_gdn2_v3",
        d_model=2048,
        n_layers=8,
        d_ff=7680,
        mlp_type="relu2",
        head_dim=128,
        layer_pattern=("H", "G", "G", "A", "H", "G", "G", "A"),
        film_mode="none",
        spatial_temporal_mode="2d_plus_1d_bidir",
        kernel_groups=256,
        short_conv_mode="separable",
        use_3d_rope=True,
        temporal_rope=False,
        rope_mode="2d_spatial",
        fov_norm_rope=True,
        num_registers=4,
        delta_num_anchors=4,
        corr_feat_dim=192,
        corr_out_dim=256,
        corr_mid_dim=192,
        corr_mid_out_dim=256,
        corr_radius=3,
        corr_mid_requery=True,
        corr_mid_adj=True,
        corr_bidir_adj=False,
        corr_dustbin=True,
        corr_dual_softmax_cycle=True,
        use_value_resid=True,
        use_s8_anchor_corr=False,
        use_dual_path_s4=True,
        use_s2_convex_up=True,
        use_sobel_boundary=True,
        use_s8_aux=False,
        use_mhc2=False,
        use_mf_bank=True,
        mf_bank_dim=128,
        use_motion_gate=True,
        use_cutie_drm=False,
        use_pointrend=False,
        use_roi_refiner=False,
        stem_norm="gn",
        asym_kv_pool=False,
        use_m3=True,
        two_tap_decoder=False,
    ),
    "corrgdn2_3to1_mfbank_2tap_2048_l8": dict(
        family="corr_gdn2_v3",
        d_model=2048,
        n_layers=8,
        d_ff=7680,
        mlp_type="relu2",
        head_dim=128,
        layer_pattern=("H", "G", "G", "A", "H", "G", "G", "A"),
        film_mode="none",
        spatial_temporal_mode="2d_plus_1d_bidir",
        kernel_groups=256,
        short_conv_mode="separable",
        use_3d_rope=True,
        temporal_rope=False,
        rope_mode="2d_spatial",
        fov_norm_rope=True,
        num_registers=4,
        delta_num_anchors=4,
        corr_feat_dim=192,
        corr_out_dim=256,
        corr_mid_dim=192,
        corr_mid_out_dim=256,
        corr_radius=3,
        corr_mid_requery=True,
        corr_mid_adj=True,
        corr_bidir_adj=False,
        corr_dustbin=True,
        corr_dual_softmax_cycle=True,
        use_value_resid=True,
        use_s8_anchor_corr=False,
        use_dual_path_s4=True,
        use_s2_convex_up=True,
        use_sobel_boundary=True,
        use_s8_aux=False,
        use_mhc2=False,
        use_mf_bank=True,
        mf_bank_dim=128,
        use_motion_gate=True,
        use_cutie_drm=False,
        use_pointrend=False,
        use_roi_refiner=False,
        stem_norm="gn",
        asym_kv_pool=False,
        use_m3=False,
        two_tap_decoder=True,
    ),
    # Gen 6E 600s Mega-Showdown Clean-GN Super-Presets (~396-398M, 48/48 MXFP8, 1.0000x sharded, ZERO RMSNorm2D)
    "corrgdn2_3to1_asym_mfbank_gn_2048_l8": dict(
        family="corr_gdn2_v3",
        d_model=2048,
        n_layers=8,
        d_ff=7680,
        mlp_type="relu2",
        head_dim=128,
        layer_pattern=("H", "G", "G", "A", "H", "G", "G", "A"),
        film_mode="none",
        spatial_temporal_mode="2d_plus_1d_bidir",
        kernel_groups=256,
        short_conv_mode="separable",
        use_3d_rope=True,
        temporal_rope=False,
        rope_mode="2d_spatial",
        fov_norm_rope=True,
        num_registers=4,
        delta_num_anchors=4,
        corr_feat_dim=192,
        corr_out_dim=256,
        corr_mid_dim=192,
        corr_mid_out_dim=256,
        corr_radius=3,
        corr_mid_requery=True,
        corr_mid_adj=True,
        corr_bidir_adj=False,
        corr_dustbin=True,
        corr_dual_softmax_cycle=True,
        use_value_resid=True,
        use_s8_anchor_corr=False,
        use_dual_path_s4=True,
        use_s2_convex_up=True,
        use_sobel_boundary=True,
        use_s8_aux=False,
        use_mhc2=False,
        use_mf_bank=True,
        mf_bank_dim=128,
        use_motion_gate=True,
        use_cutie_drm=False,
        use_pointrend=False,
        use_roi_refiner=False,
        stem_norm="gn",
        asym_kv_pool=True,
        use_m3=False,
        two_tap_decoder=False,
    ),
    "corrgdn2_m3_3to1_asym_mfbank_gn_2048_l8": dict(
        family="corr_gdn2_v3",
        d_model=2048,
        n_layers=8,
        d_ff=7680,
        mlp_type="relu2",
        head_dim=128,
        layer_pattern=("H", "G", "G", "A", "H", "G", "G", "A"),
        film_mode="none",
        spatial_temporal_mode="2d_plus_1d_bidir",
        kernel_groups=256,
        short_conv_mode="separable",
        use_3d_rope=True,
        temporal_rope=False,
        rope_mode="2d_spatial",
        fov_norm_rope=True,
        num_registers=4,
        delta_num_anchors=4,
        corr_feat_dim=192,
        corr_out_dim=256,
        corr_mid_dim=192,
        corr_mid_out_dim=256,
        corr_radius=3,
        corr_mid_requery=True,
        corr_mid_adj=True,
        corr_bidir_adj=False,
        corr_dustbin=True,
        corr_dual_softmax_cycle=True,
        use_value_resid=True,
        use_s8_anchor_corr=False,
        use_dual_path_s4=True,
        use_s2_convex_up=True,
        use_sobel_boundary=True,
        use_s8_aux=False,
        use_mhc2=False,
        use_mf_bank=True,
        mf_bank_dim=128,
        use_motion_gate=True,
        use_cutie_drm=False,
        use_pointrend=False,
        use_roi_refiner=False,
        stem_norm="gn",
        asym_kv_pool=True,
        use_m3=True,
        two_tap_decoder=False,
    ),
    "corrgdn2_3to1_asym_mfbank_2tap_2048_l8": dict(
        family="corr_gdn2_v3",
        d_model=2048,
        n_layers=8,
        d_ff=7680,
        mlp_type="relu2",
        head_dim=128,
        layer_pattern=("H", "G", "G", "A", "H", "G", "G", "A"),
        film_mode="none",
        spatial_temporal_mode="2d_plus_1d_bidir",
        kernel_groups=256,
        short_conv_mode="separable",
        use_3d_rope=True,
        temporal_rope=False,
        rope_mode="2d_spatial",
        fov_norm_rope=True,
        num_registers=4,
        delta_num_anchors=4,
        corr_feat_dim=192,
        corr_out_dim=256,
        corr_mid_dim=192,
        corr_mid_out_dim=256,
        corr_radius=3,
        corr_mid_requery=True,
        corr_mid_adj=True,
        corr_bidir_adj=False,
        corr_dustbin=True,
        corr_dual_softmax_cycle=True,
        use_value_resid=True,
        use_s8_anchor_corr=False,
        use_dual_path_s4=True,
        use_s2_convex_up=True,
        use_sobel_boundary=True,
        use_s8_aux=False,
        use_mhc2=False,
        use_mf_bank=True,
        mf_bank_dim=128,
        use_motion_gate=True,
        use_cutie_drm=False,
        use_pointrend=False,
        use_roi_refiner=False,
        stem_norm="gn",
        asym_kv_pool=True,
        use_m3=False,
        two_tap_decoder=True,
    ),
    "corrgdn2_m3_3to1_asym_2tap_2048_l8": dict(
        family="corr_4d_v2",
        d_model=2048,
        n_layers=8,
        d_ff=7680,
        mlp_type="relu2",
        head_dim=128,
        layer_pattern=("H", "G", "G", "A", "H", "G", "G", "A"),
        film_mode="none",
        spatial_temporal_mode="2d_plus_1d_bidir",
        kernel_groups=256,
        short_conv_mode="separable",
        use_3d_rope=True,
        temporal_rope=False,
        rope_mode="2d_spatial",
        fov_norm_rope=True,
        num_registers=4,
        delta_num_anchors=4,
        corr_feat_dim=192,
        corr_out_dim=256,
        corr_mid_dim=192,
        corr_mid_out_dim=256,
        corr_radius=3,
        corr_mid_requery=True,
        corr_mid_adj=True,
        corr_bidir_adj=False,
        corr_dustbin=True,
        corr_dual_softmax_cycle=True,
        use_value_resid=True,
        use_s8_anchor_corr=False,
        use_dual_path_s4=True,
        use_s2_convex_up=True,
        use_sobel_boundary=True,
        use_s8_aux=False,
        use_mhc2=False,
        stem_norm="gn",
        asym_kv_pool=True,
        use_m3=True,
        two_tap_decoder=True,
    ),
    # Gen 7 Trunk+Decoder Flagship Presets (~395-397M, 48/48 MXFP8, 1.0000x sharded, strictly stem_norm="gn")
    "corrgdn2_sprint_3to1_mfbank_2tap_2048_l8": dict(
        family="corr_gdn2_v3",
        d_model=2048,
        n_layers=8,
        d_ff=7680,
        mlp_type="relu2",
        head_dim=128,
        layer_pattern=("H", "G", "G", "A", "G", "G", "A", "H"),
        film_mode="none",
        spatial_temporal_mode="2d_plus_1d_bidir",
        kernel_groups=256,
        short_conv_mode="separable",
        use_3d_rope=True,
        temporal_rope=False,
        rope_mode="2d_spatial",
        fov_norm_rope=True,
        num_registers=4,
        delta_num_anchors=4,
        corr_feat_dim=192,
        corr_out_dim=256,
        corr_mid_dim=192,
        corr_mid_out_dim=256,
        corr_radius=3,
        corr_mid_requery=True,
        corr_mid_adj=True,
        corr_bidir_adj=False,
        corr_dustbin=True,
        corr_dual_softmax_cycle=True,
        use_value_resid=True,
        use_s8_anchor_corr=False,
        use_dual_path_s4=True,
        use_s2_convex_up=True,
        use_sobel_boundary=True,
        use_s8_aux=False,
        use_mhc2=False,
        use_mf_bank=True,
        mf_bank_dim=128,
        use_motion_gate=True,
        use_cutie_drm=False,
        use_pointrend=False,
        use_roi_refiner=False,
        stem_norm="gn",
        asym_kv_pool=False,
        use_m3=False,
        two_tap_decoder=True,
        use_sprint_vos=True,
        sprint_keep_ratio=0.5,
        sprint_salient_frac=0.875,
    ),
    "corrgdn2_sprint_2h2g4a_mfbank_2tap_2048_l8": dict(
        family="corr_gdn2_v3",
        d_model=2048,
        n_layers=8,
        d_ff=7680,
        mlp_type="relu2",
        head_dim=128,
        layer_pattern=("H", "G", "A", "A", "G", "A", "A", "H"),
        film_mode="none",
        spatial_temporal_mode="2d_plus_1d_bidir",
        kernel_groups=256,
        short_conv_mode="separable",
        use_3d_rope=True,
        temporal_rope=False,
        rope_mode="2d_spatial",
        fov_norm_rope=True,
        num_registers=4,
        delta_num_anchors=4,
        corr_feat_dim=192,
        corr_out_dim=256,
        corr_mid_dim=192,
        corr_mid_out_dim=256,
        corr_radius=3,
        corr_mid_requery=True,
        corr_mid_adj=True,
        corr_bidir_adj=False,
        corr_dustbin=True,
        corr_dual_softmax_cycle=True,
        use_value_resid=True,
        use_s8_anchor_corr=False,
        use_dual_path_s4=True,
        use_s2_convex_up=True,
        use_sobel_boundary=True,
        use_s8_aux=False,
        use_mhc2=False,
        use_mf_bank=True,
        mf_bank_dim=128,
        use_motion_gate=True,
        use_cutie_drm=False,
        use_pointrend=False,
        use_roi_refiner=False,
        stem_norm="gn",
        asym_kv_pool=False,
        use_m3=False,
        two_tap_decoder=True,
        use_sprint_vos=True,
        sprint_keep_ratio=0.5,
        sprint_salient_frac=0.875,
    ),
    "corrgdn2_3to1_asym_mfbank_2tap_ic2_2048_l8": dict(
        family="corr_gdn2_v3",
        d_model=2048,
        n_layers=8,
        d_ff=7680,
        mlp_type="relu2",
        head_dim=128,
        layer_pattern=("H", "G", "G", "A", "H", "G", "G", "A"),
        film_mode="none",
        spatial_temporal_mode="2d_plus_1d_bidir",
        kernel_groups=256,
        short_conv_mode="separable",
        use_3d_rope=True,
        temporal_rope=False,
        rope_mode="2d_spatial",
        fov_norm_rope=True,
        num_registers=4,
        delta_num_anchors=4,
        corr_feat_dim=192,
        corr_out_dim=256,
        corr_mid_dim=192,
        corr_mid_out_dim=256,
        corr_radius=3,
        corr_mid_requery=True,
        corr_mid_adj=True,
        corr_bidir_adj=False,
        corr_dustbin=True,
        corr_dual_softmax_cycle=True,
        use_value_resid=True,
        use_s8_anchor_corr=False,
        use_dual_path_s4=True,
        use_s2_convex_up=True,
        use_sobel_boundary=True,
        use_s8_aux=False,
        use_mhc2=False,
        use_mf_bank=True,
        mf_bank_dim=128,
        use_motion_gate=True,
        use_cutie_drm=False,
        use_pointrend=False,
        use_roi_refiner=False,
        stem_norm="gn",
        asym_kv_pool=True,
        asym_kv_min_hw=24,
        use_m3=False,
        two_tap_decoder=True,
        use_devos_skip=True,
        devos_n_points=4,
        devos_max_offset_px=8.0,
        use_iter_corr_2pass=True,
        iter_corr_dim=64,
        iter_corr_radius=2,
    ),
    "corrgdn2_sprint_3to1_mfbank_2tap_ic2_2048_l8": dict(
        family="corr_gdn2_v3",
        d_model=2048,
        n_layers=8,
        d_ff=7680,
        mlp_type="relu2",
        head_dim=128,
        layer_pattern=("H", "G", "G", "A", "G", "G", "A", "H"),
        film_mode="none",
        spatial_temporal_mode="2d_plus_1d_bidir",
        kernel_groups=256,
        short_conv_mode="separable",
        use_3d_rope=True,
        temporal_rope=False,
        rope_mode="2d_spatial",
        fov_norm_rope=True,
        num_registers=4,
        delta_num_anchors=4,
        corr_feat_dim=192,
        corr_out_dim=256,
        corr_mid_dim=192,
        corr_mid_out_dim=256,
        corr_radius=3,
        corr_mid_requery=True,
        corr_mid_adj=True,
        corr_bidir_adj=False,
        corr_dustbin=True,
        corr_dual_softmax_cycle=True,
        use_value_resid=True,
        use_s8_anchor_corr=False,
        use_dual_path_s4=True,
        use_s2_convex_up=True,
        use_sobel_boundary=True,
        use_s8_aux=False,
        use_mhc2=False,
        use_mf_bank=True,
        mf_bank_dim=128,
        use_motion_gate=True,
        use_cutie_drm=False,
        use_pointrend=False,
        use_roi_refiner=False,
        stem_norm="gn",
        asym_kv_pool=False,
        use_m3=False,
        two_tap_decoder=True,
        use_sprint_vos=True,
        sprint_keep_ratio=0.5,
        sprint_salient_frac=0.875,
        use_devos_skip=True,
        devos_n_points=4,
        devos_max_offset_px=8.0,
        use_iter_corr_2pass=True,
        iter_corr_dim=64,
        iter_corr_radius=2,
    ),
    "corrgdn2_3to1_asym_mfbank_ps4x_2048_l8": dict(
        family="corr_gdn2_v3",
        d_model=2048,
        n_layers=8,
        d_ff=7680,
        mlp_type="relu2",
        head_dim=128,
        layer_pattern=("H", "G", "G", "A", "H", "G", "G", "A"),
        film_mode="none",
        spatial_temporal_mode="2d_plus_1d_bidir",
        kernel_groups=256,
        short_conv_mode="separable",
        use_3d_rope=True,
        temporal_rope=False,
        rope_mode="2d_spatial",
        fov_norm_rope=True,
        num_registers=4,
        delta_num_anchors=4,
        corr_feat_dim=192,
        corr_out_dim=256,
        corr_mid_dim=192,
        corr_mid_out_dim=256,
        corr_radius=3,
        corr_mid_requery=True,
        corr_mid_adj=True,
        corr_bidir_adj=False,
        corr_dustbin=True,
        corr_dual_softmax_cycle=True,
        use_value_resid=True,
        use_s8_anchor_corr=False,
        use_dual_path_s4=True,
        use_s2_convex_up=False,
        use_sobel_boundary=False,
        use_s8_aux=False,
        use_mhc2=False,
        use_mf_bank=True,
        mf_bank_dim=128,
        use_motion_gate=True,
        use_cutie_drm=False,
        use_pointrend=False,
        use_roi_refiner=False,
        stem_norm="gn",
        asym_kv_pool=True,
        asym_kv_min_hw=24,
        use_m3=False,
        two_tap_decoder=True,
        use_pixelshuffle_4x=True,
    ),
    # Gen 7B Monster ~396M Presets (strictly orig GN, 48/48 Tier-1, 1.0000x [6]*8 ZeRO-1)
    "corrgdn2_3to1_asym_mfbank_ps4x_ic2_2048_l8": dict(
        family="corr_gdn2_v3",
        d_model=2048,
        n_layers=8,
        d_ff=7680,
        mlp_type="relu2",
        head_dim=128,
        layer_pattern=("H", "G", "G", "A", "H", "G", "G", "A"),
        film_mode="none",
        spatial_temporal_mode="2d_plus_1d_bidir",
        kernel_groups=256,
        short_conv_mode="separable",
        use_3d_rope=True,
        temporal_rope=False,
        rope_mode="2d_spatial",
        fov_norm_rope=True,
        num_registers=4,
        delta_num_anchors=4,
        corr_feat_dim=192,
        corr_out_dim=256,
        corr_mid_dim=192,
        corr_mid_out_dim=256,
        corr_radius=3,
        corr_mid_requery=True,
        corr_mid_adj=True,
        corr_bidir_adj=False,
        corr_dustbin=True,
        corr_dual_softmax_cycle=True,
        use_value_resid=True,
        use_s8_anchor_corr=False,
        use_dual_path_s4=True,
        use_s2_convex_up=False,
        use_sobel_boundary=False,
        use_s8_aux=False,
        use_mhc2=False,
        use_mf_bank=True,
        mf_bank_dim=128,
        use_motion_gate=True,
        use_cutie_drm=False,
        use_pointrend=False,
        use_roi_refiner=False,
        stem_norm="gn",
        asym_kv_pool=True,
        asym_kv_min_hw=24,
        use_m3=False,
        two_tap_decoder=True,
        use_pixelshuffle_4x=True,
        use_devos_skip=True,
        devos_n_points=4,
        devos_max_offset_px=8.0,
        use_iter_corr_2pass=True,
        iter_corr_dim=64,
        iter_corr_radius=2,
    ),
    "corrgdn2_2h2g4a_asym_mfbank_ps4x_2048_l8": dict(
        family="corr_gdn2_v3",
        d_model=2048,
        n_layers=8,
        d_ff=7680,
        mlp_type="relu2",
        head_dim=128,
        layer_pattern=("H", "G", "A", "A", "H", "G", "A", "A"),
        film_mode="none",
        spatial_temporal_mode="2d_plus_1d_bidir",
        kernel_groups=256,
        short_conv_mode="separable",
        use_3d_rope=True,
        temporal_rope=False,
        rope_mode="2d_spatial",
        fov_norm_rope=True,
        num_registers=4,
        delta_num_anchors=4,
        corr_feat_dim=192,
        corr_out_dim=256,
        corr_mid_dim=192,
        corr_mid_out_dim=256,
        corr_radius=3,
        corr_mid_requery=True,
        corr_mid_adj=True,
        corr_bidir_adj=False,
        corr_dustbin=True,
        corr_dual_softmax_cycle=True,
        use_value_resid=True,
        use_s8_anchor_corr=False,
        use_dual_path_s4=True,
        use_s2_convex_up=False,
        use_sobel_boundary=False,
        use_s8_aux=False,
        use_mhc2=False,
        use_mf_bank=True,
        mf_bank_dim=128,
        use_motion_gate=True,
        use_cutie_drm=False,
        use_pointrend=False,
        use_roi_refiner=False,
        stem_norm="gn",
        asym_kv_pool=True,
        asym_kv_min_hw=24,
        use_m3=False,
        two_tap_decoder=True,
        use_pixelshuffle_4x=True,
    ),
    # --- Gen 8A Monster ~396M Presets (ALL orig GroupNorm, 1.0000x 8-GPU ZeRO-1, 100% from-scratch!) ---
    "corrgdn2_2h2g4a_asym_mfbank_ps4x_ic2_2048_l8": dict(
        family="corr_gdn2_v3",
        d_model=2048,
        n_layers=8,
        d_ff=7680,
        mlp_type="relu2",
        head_dim=128,
        layer_pattern=("H", "G", "A", "A", "H", "G", "A", "A"),
        film_mode="none",
        spatial_temporal_mode="2d_plus_1d_bidir",
        kernel_groups=256,
        short_conv_mode="separable",
        use_3d_rope=True,
        temporal_rope=False,
        rope_mode="2d_spatial",
        fov_norm_rope=True,
        num_registers=4,
        delta_num_anchors=4,
        corr_feat_dim=192,
        corr_out_dim=256,
        corr_mid_dim=192,
        corr_mid_out_dim=256,
        corr_radius=3,
        corr_mid_requery=True,
        corr_mid_adj=True,
        corr_bidir_adj=False,
        corr_dustbin=True,
        corr_dual_softmax_cycle=True,
        use_value_resid=True,
        use_s8_anchor_corr=False,
        use_dual_path_s4=True,
        use_s2_convex_up=False,
        use_sobel_boundary=False,
        use_s8_aux=False,
        use_mhc2=False,
        use_mf_bank=True,
        mf_bank_dim=128,
        use_motion_gate=True,
        use_cutie_drm=False,
        use_pointrend=False,
        use_roi_refiner=False,
        stem_norm="gn",
        asym_kv_pool=True,
        asym_kv_min_hw=24,
        use_m3=False,
        two_tap_decoder=True,
        use_pixelshuffle_4x=True,
        use_devos_skip=True,
        devos_n_points=4,
        devos_max_offset_px=8.0,
        use_iter_corr_2pass=True,
        iter_corr_dim=64,
        iter_corr_radius=2,
    ),
    "corrgdn2_2h2g4a_asym_ptrbank_ps4x_2048_l8": dict(
        family="corr_gdn2_v3",
        d_model=2048,
        n_layers=8,
        d_ff=7680,
        mlp_type="relu2",
        head_dim=128,
        layer_pattern=("H", "G", "A", "A", "H", "G", "A", "A"),
        film_mode="none",
        spatial_temporal_mode="2d_plus_1d_bidir",
        kernel_groups=256,
        short_conv_mode="separable",
        use_3d_rope=True,
        temporal_rope=False,
        rope_mode="2d_spatial",
        fov_norm_rope=True,
        num_registers=4,
        delta_num_anchors=4,
        corr_feat_dim=192,
        corr_out_dim=256,
        corr_mid_dim=192,
        corr_mid_out_dim=256,
        corr_radius=3,
        corr_mid_requery=True,
        corr_mid_adj=True,
        corr_bidir_adj=False,
        corr_dustbin=True,
        corr_dual_softmax_cycle=True,
        use_value_resid=True,
        use_s8_anchor_corr=False,
        use_dual_path_s4=True,
        use_s2_convex_up=False,
        use_sobel_boundary=False,
        use_s8_aux=False,
        use_mhc2=False,
        use_mf_bank=True,
        mf_bank_dim=128,
        use_ptr_dist_bank=True,
        ptr_dist_k_fg=4,
        ptr_dist_k_neg=4,
        use_motion_gate=True,
        use_cutie_drm=False,
        use_pointrend=False,
        use_roi_refiner=False,
        stem_norm="gn",
        asym_kv_pool=True,
        asym_kv_min_hw=24,
        use_m3=False,
        two_tap_decoder=True,
        use_pixelshuffle_4x=True,
    ),
    "corrgdn2_2h0g6a_asym_mfbank_ps4x_2048_l8": dict(
        family="corr_gdn2_v3",
        d_model=2048,
        n_layers=8,
        d_ff=7680,
        mlp_type="relu2",
        head_dim=128,
        layer_pattern=("H", "A", "A", "A", "H", "A", "A", "A"),
        film_mode="none",
        spatial_temporal_mode="2d_plus_1d_bidir",
        kernel_groups=256,
        short_conv_mode="separable",
        use_3d_rope=True,
        temporal_rope=False,
        rope_mode="2d_spatial",
        fov_norm_rope=True,
        num_registers=4,
        delta_num_anchors=4,
        corr_feat_dim=192,
        corr_out_dim=256,
        corr_mid_dim=192,
        corr_mid_out_dim=256,
        corr_radius=3,
        corr_mid_requery=True,
        corr_mid_adj=True,
        corr_bidir_adj=False,
        corr_dustbin=True,
        corr_dual_softmax_cycle=True,
        use_value_resid=True,
        use_s8_anchor_corr=False,
        use_dual_path_s4=True,
        use_s2_convex_up=False,
        use_sobel_boundary=False,
        use_s8_aux=False,
        use_mhc2=False,
        use_mf_bank=True,
        mf_bank_dim=128,
        use_motion_gate=True,
        use_cutie_drm=False,
        use_pointrend=False,
        use_roi_refiner=False,
        stem_norm="gn",
        asym_kv_pool=True,
        asym_kv_min_hw=24,
        use_m3=False,
        two_tap_decoder=True,
        use_pixelshuffle_4x=True,
    ),
    "corryaad_2h2y4a_asym_mfbank_ps4x_2048_l8": dict(
        family="corr_gdn2_v3",
        d_model=2048,
        n_layers=8,
        d_ff=7680,
        mlp_type="relu2",
        head_dim=128,
        layer_pattern=("H", "Y", "A", "A", "H", "Y", "A", "A"),
        yaad_heads=8,
        yaad_ns_steps=3,
        yaad_huber_mode="pseudo",
        film_mode="none",
        spatial_temporal_mode="2d_plus_1d_bidir",
        kernel_groups=256,
        short_conv_mode="separable",
        use_3d_rope=True,
        temporal_rope=False,
        rope_mode="2d_spatial",
        fov_norm_rope=True,
        num_registers=4,
        delta_num_anchors=4,
        corr_feat_dim=192,
        corr_out_dim=256,
        corr_mid_dim=192,
        corr_mid_out_dim=256,
        corr_radius=3,
        corr_mid_requery=True,
        corr_mid_adj=True,
        corr_bidir_adj=False,
        corr_dustbin=True,
        corr_dual_softmax_cycle=True,
        use_value_resid=True,
        use_s8_anchor_corr=False,
        use_dual_path_s4=True,
        use_s2_convex_up=False,
        use_sobel_boundary=False,
        use_s8_aux=False,
        use_mhc2=False,
        use_mf_bank=True,
        mf_bank_dim=128,
        use_motion_gate=True,
        use_cutie_drm=False,
        use_pointrend=False,
        use_roi_refiner=False,
        stem_norm="gn",
        asym_kv_pool=True,
        asym_kv_min_hw=24,
        use_m3=False,
        two_tap_decoder=True,
        use_pixelshuffle_4x=True,
    ),
    "corrgdn2_l12_1536_asym_mfbank_ps4x_2048": dict(
        family="corr_gdn2_v3",
        d_model=1536,
        n_layers=12,
        d_ff=7424,
        mlp_type="relu2",
        head_dim=128,
        layer_pattern=("H", "G", "A", "A", "H", "G", "A", "A", "H", "G", "A", "A"),
        film_mode="none",
        spatial_temporal_mode="2d_plus_1d_bidir",
        kernel_groups=256,
        short_conv_mode="separable",
        use_3d_rope=True,
        temporal_rope=False,
        rope_mode="2d_spatial",
        fov_norm_rope=True,
        num_registers=4,
        delta_num_anchors=4,
        corr_feat_dim=192,
        corr_out_dim=256,
        corr_mid_dim=192,
        corr_mid_out_dim=256,
        corr_radius=3,
        corr_mid_requery=True,
        corr_mid_adj=True,
        corr_bidir_adj=False,
        corr_dustbin=True,
        corr_dual_softmax_cycle=True,
        use_value_resid=True,
        use_s8_anchor_corr=False,
        use_dual_path_s4=True,
        use_s2_convex_up=False,
        use_sobel_boundary=False,
        use_s8_aux=False,
        use_mhc2=False,
        use_mf_bank=True,
        mf_bank_dim=128,
        use_motion_gate=True,
        use_cutie_drm=False,
        use_pointrend=False,
        use_roi_refiner=False,
        stem_norm="gn",
        asym_kv_pool=True,
        asym_kv_min_hw=24,
        use_m3=False,
        two_tap_decoder=True,
        use_pixelshuffle_4x=True,
    ),
    "corrgdn2_2h2g4a_asym_mfbank_2tap_2048_l8": dict(
        family="corr_gdn2_v3",
        d_model=2048,
        n_layers=8,
        d_ff=7680,
        mlp_type="relu2",
        head_dim=128,
        layer_pattern=("H", "G", "A", "A", "H", "G", "A", "A"),
        film_mode="none",
        spatial_temporal_mode="2d_plus_1d_bidir",
        kernel_groups=256,
        short_conv_mode="separable",
        use_3d_rope=True,
        temporal_rope=False,
        rope_mode="2d_spatial",
        fov_norm_rope=True,
        num_registers=4,
        delta_num_anchors=4,
        corr_feat_dim=192,
        corr_out_dim=256,
        corr_mid_dim=192,
        corr_mid_out_dim=256,
        corr_radius=3,
        corr_mid_requery=True,
        corr_mid_adj=True,
        corr_bidir_adj=False,
        corr_dustbin=True,
        corr_dual_softmax_cycle=True,
        use_value_resid=True,
        use_s8_anchor_corr=False,
        use_dual_path_s4=True,
        use_s2_convex_up=True,
        use_sobel_boundary=True,
        use_s8_aux=False,
        use_mhc2=False,
        use_mf_bank=True,
        mf_bank_dim=128,
        use_motion_gate=True,
        use_cutie_drm=False,
        use_pointrend=False,
        use_roi_refiner=False,
        stem_norm="gn",
        asym_kv_pool=True,
        asym_kv_min_hw=24,
        use_m3=False,
        two_tap_decoder=True,
        use_pixelshuffle_4x=False,
    ),
    "corrgdn2_2h2g4a_asym_mfbank_2tap_ic2_2048_l8": dict(
        family="corr_gdn2_v3",
        d_model=2048,
        n_layers=8,
        d_ff=7680,
        mlp_type="relu2",
        head_dim=128,
        layer_pattern=("H", "G", "A", "A", "H", "G", "A", "A"),
        film_mode="none",
        spatial_temporal_mode="2d_plus_1d_bidir",
        kernel_groups=256,
        short_conv_mode="separable",
        use_3d_rope=True,
        temporal_rope=False,
        rope_mode="2d_spatial",
        fov_norm_rope=True,
        num_registers=4,
        delta_num_anchors=4,
        corr_feat_dim=192,
        corr_out_dim=256,
        corr_mid_dim=192,
        corr_mid_out_dim=256,
        corr_radius=3,
        corr_mid_requery=True,
        corr_mid_adj=True,
        corr_bidir_adj=False,
        corr_dustbin=True,
        corr_dual_softmax_cycle=True,
        use_value_resid=True,
        use_s8_anchor_corr=False,
        use_dual_path_s4=True,
        use_s2_convex_up=True,
        use_sobel_boundary=True,
        use_s8_aux=False,
        use_mhc2=False,
        use_mf_bank=True,
        mf_bank_dim=128,
        use_motion_gate=True,
        use_cutie_drm=False,
        use_pointrend=False,
        use_roi_refiner=False,
        stem_norm="gn",
        asym_kv_pool=True,
        asym_kv_min_hw=24,
        use_m3=False,
        two_tap_decoder=True,
        use_pixelshuffle_4x=False,
        use_devos_skip=True,
        devos_n_points=4,
        devos_max_offset_px=8.0,
        use_iter_corr_2pass=True,
        iter_corr_dim=64,
        iter_corr_radius=2,
    ),
    # Gen 9A Official Fast2Tap-v2, FastIC2 & SOTA Frontier Presets (strictly 48/48 MXFP8 + 100% GroupNorm!)
    "corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_2048_l8": dict(
        family="corr_gdn2_v3",
        d_model=2048,
        n_layers=8,
        d_ff=7680,
        mlp_type="relu2",
        head_dim=128,
        layer_pattern=("H", "G", "A", "A", "H", "G", "A", "A"),
        film_mode="none",
        spatial_temporal_mode="2d_plus_1d_bidir",
        kernel_groups=256,
        short_conv_mode="separable",
        use_3d_rope=True,
        temporal_rope=False,
        rope_mode="2d_spatial",
        fov_norm_rope=True,
        num_registers=4,
        delta_num_anchors=4,
        corr_feat_dim=192,
        corr_out_dim=256,
        corr_mid_dim=192,
        corr_mid_out_dim=256,
        corr_radius=3,
        corr_mid_requery=True,
        corr_mid_adj=True,
        corr_bidir_adj=False,
        corr_dustbin=True,
        corr_dual_softmax_cycle=True,
        use_value_resid=True,
        use_s8_anchor_corr=False,
        use_dual_path_s4=True,
        use_s2_convex_up=True,
        use_sobel_boundary=True,
        use_s8_aux=False,
        use_mhc2=False,
        use_mf_bank=True,
        mf_bank_dim=128,
        use_motion_gate=True,
        use_cutie_drm=False,
        use_pointrend=False,
        use_roi_refiner=False,
        stem_norm="gn",
        asym_kv_pool=True,
        asym_kv_min_hw=24,
        use_m3=False,
        two_tap_decoder=True,
        use_pixelshuffle_4x=False,
        use_fast_2tap_v2=True,
    ),
    "corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_slimb_2048_l8": dict(
        family="corr_gdn2_v3",
        d_model=2048,
        n_layers=8,
        d_ff=7680,
        mlp_type="relu2",
        head_dim=128,
        layer_pattern=("H", "G", "A", "A", "H", "G", "A", "A"),
        film_mode="none",
        spatial_temporal_mode="2d_plus_1d_bidir",
        kernel_groups=256,
        short_conv_mode="separable",
        use_3d_rope=True,
        temporal_rope=False,
        rope_mode="2d_spatial",
        fov_norm_rope=True,
        num_registers=4,
        delta_num_anchors=4,
        corr_feat_dim=192,
        corr_out_dim=256,
        corr_mid_dim=192,
        corr_mid_out_dim=256,
        corr_radius=3,
        corr_mid_requery=True,
        corr_mid_adj=True,
        corr_bidir_adj=False,
        corr_dustbin=True,
        corr_dual_softmax_cycle=True,
        use_value_resid=True,
        use_s8_anchor_corr=False,
        use_dual_path_s4=True,
        use_s2_convex_up=True,
        use_sobel_boundary=True,
        use_s8_aux=False,
        use_mhc2=False,
        use_mf_bank=True,
        mf_bank_dim=128,
        use_motion_gate=True,
        use_cutie_drm=False,
        use_pointrend=False,
        use_roi_refiner=False,
        stem_norm="gn",
        asym_kv_pool=True,
        asym_kv_min_hw=24,
        use_m3=False,
        two_tap_decoder=True,
        use_pixelshuffle_4x=False,
        use_fast_2tap_v2=True,
        fast_2tap_slim_s2=True,
        fast_2tap_d2=48,
    ),
    "corrgdn2_2h2g4a_asym_mfbank_fast2tap_ic2_2048_l8": dict(
        family="corr_gdn2_v3",
        d_model=2048,
        n_layers=8,
        d_ff=7680,
        mlp_type="relu2",
        head_dim=128,
        layer_pattern=("H", "G", "A", "A", "H", "G", "A", "A"),
        film_mode="none",
        spatial_temporal_mode="2d_plus_1d_bidir",
        kernel_groups=256,
        short_conv_mode="separable",
        use_3d_rope=True,
        temporal_rope=False,
        rope_mode="2d_spatial",
        fov_norm_rope=True,
        num_registers=4,
        delta_num_anchors=4,
        corr_feat_dim=192,
        corr_out_dim=256,
        corr_mid_dim=192,
        corr_mid_out_dim=256,
        corr_radius=3,
        corr_mid_requery=True,
        corr_mid_adj=True,
        corr_bidir_adj=False,
        corr_dustbin=True,
        corr_dual_softmax_cycle=True,
        use_value_resid=True,
        use_s8_anchor_corr=False,
        use_dual_path_s4=True,
        use_s2_convex_up=True,
        use_sobel_boundary=True,
        use_s8_aux=False,
        use_mhc2=False,
        use_mf_bank=True,
        mf_bank_dim=128,
        use_motion_gate=True,
        use_cutie_drm=False,
        use_pointrend=False,
        use_roi_refiner=False,
        stem_norm="gn",
        asym_kv_pool=True,
        asym_kv_min_hw=24,
        use_m3=False,
        two_tap_decoder=True,
        use_pixelshuffle_4x=False,
        use_devos_skip=True,
        devos_n_points=4,
        devos_max_offset_px=8.0,
        use_iter_corr_2pass=True,
        iter_corr_dim=64,
        iter_corr_radius=2,
        use_fast_2tap_v2=True,
        use_fast_ic2=True,
    ),
    "corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_hr64_asymtopk_2048_l8": dict(
        family="corr_gdn2_v3",
        d_model=2048,
        n_layers=8,
        d_ff=7680,
        mlp_type="relu2",
        head_dim=128,
        layer_pattern=("H", "G", "A", "A", "H", "G", "A", "A"),
        film_mode="none",
        spatial_temporal_mode="2d_plus_1d_bidir",
        kernel_groups=256,
        short_conv_mode="separable",
        use_3d_rope=True,
        temporal_rope=False,
        rope_mode="2d_spatial",
        fov_norm_rope=True,
        num_registers=4,
        delta_num_anchors=4,
        corr_feat_dim=192,
        corr_out_dim=256,
        corr_mid_dim=192,
        corr_mid_out_dim=256,
        corr_radius=3,
        corr_mid_requery=True,
        corr_mid_adj=True,
        corr_bidir_adj=False,
        corr_dustbin=True,
        corr_dual_softmax_cycle=True,
        use_value_resid=True,
        use_s8_anchor_corr=False,
        use_dual_path_s4=True,
        use_s2_convex_up=True,
        use_sobel_boundary=True,
        use_s8_aux=False,
        use_mhc2=False,
        use_mf_bank=True,
        mf_bank_dim=128,
        use_motion_gate=True,
        use_cutie_drm=False,
        use_pointrend=False,
        use_roi_refiner=False,
        stem_norm="gn",
        asym_kv_pool=True,
        asym_kv_min_hw=24,
        use_m3=False,
        two_tap_decoder=True,
        use_pixelshuffle_4x=False,
        use_fast_2tap_v2=True,
        use_hr64_ridgelda=True,
        hr64_lda_dim=64,
        asym_kv_topk_k=64,
        use_occ_head_v2=True,
    ),
    "corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_gdnfreeze_q8_2048_l8": dict(
        family="corr_gdn2_v3",
        d_model=2048,
        n_layers=8,
        d_ff=7680,
        mlp_type="relu2",
        head_dim=128,
        layer_pattern=("H", "G", "A", "A", "H", "G", "A", "A"),
        film_mode="none",
        spatial_temporal_mode="2d_plus_1d_bidir",
        kernel_groups=256,
        short_conv_mode="separable",
        use_3d_rope=True,
        temporal_rope=False,
        rope_mode="2d_spatial",
        fov_norm_rope=True,
        num_registers=4,
        delta_num_anchors=4,
        corr_feat_dim=192,
        corr_out_dim=256,
        corr_mid_dim=192,
        corr_mid_out_dim=256,
        corr_radius=3,
        corr_mid_requery=True,
        corr_mid_adj=True,
        corr_bidir_adj=False,
        corr_dustbin=True,
        corr_dual_softmax_cycle=True,
        use_value_resid=True,
        use_s8_anchor_corr=False,
        use_dual_path_s4=True,
        use_s2_convex_up=True,
        use_sobel_boundary=True,
        use_s8_aux=False,
        use_mhc2=False,
        use_mf_bank=True,
        mf_bank_dim=128,
        use_motion_gate=True,
        use_cutie_drm=False,
        use_pointrend=False,
        use_roi_refiner=False,
        stem_norm="gn",
        asym_kv_pool=True,
        asym_kv_min_hw=24,
        use_m3=False,
        two_tap_decoder=True,
        use_pixelshuffle_4x=False,
        use_fast_2tap_v2=True,
        use_obj_dist_q8=True,
        obj_dist_q8_dim=256,
        obj_dist_q8_mode="triton_v2",
        use_gdn2_occ_freeze=True,
        use_adaptive_motion_gate=True,
        use_occ_head_v2=True,
    ),
    "corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_s8win2_2048_l8": dict(
        family="corr_gdn2_v3",
        d_model=2048,
        n_layers=8,
        d_ff=7680,
        mlp_type="relu2",
        head_dim=128,
        layer_pattern=("H", "G", "A", "A", "H", "G", "A", "A"),
        film_mode="none",
        spatial_temporal_mode="2d_plus_1d_bidir",
        kernel_groups=256,
        short_conv_mode="separable",
        use_3d_rope=True,
        temporal_rope=False,
        rope_mode="2d_spatial",
        fov_norm_rope=True,
        num_registers=4,
        delta_num_anchors=4,
        corr_feat_dim=192,
        corr_out_dim=256,
        corr_mid_dim=192,
        corr_mid_out_dim=256,
        corr_radius=3,
        corr_mid_requery=True,
        corr_mid_adj=True,
        corr_bidir_adj=False,
        corr_dustbin=True,
        corr_dual_softmax_cycle=True,
        use_value_resid=True,
        use_s8_anchor_corr=False,
        use_dual_path_s4=True,
        use_s2_convex_up=True,
        use_sobel_boundary=True,
        use_s8_aux=False,
        use_mhc2=False,
        use_mf_bank=True,
        mf_bank_dim=128,
        use_motion_gate=True,
        use_cutie_drm=False,
        use_pointrend=False,
        use_roi_refiner=False,
        stem_norm="gn",
        asym_kv_pool=True,
        asym_kv_min_hw=24,
        use_m3=False,
        two_tap_decoder=True,
        use_pixelshuffle_4x=False,
        use_fast_2tap_v2=True,
        use_s8_win_fusion=True,
        s8_win_dim=128,
        use_ring_proto=True,
    ),
    "corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_chimera_2048_l8": dict(
        family="corr_gdn2_v3",
        d_model=2048,
        n_layers=8,
        d_ff=7680,
        mlp_type="relu2",
        head_dim=128,
        layer_pattern=("H", "G", "A", "A", "H", "G", "A", "A"),
        film_mode="none",
        spatial_temporal_mode="2d_plus_1d_bidir",
        kernel_groups=256,
        short_conv_mode="separable",
        use_3d_rope=True,
        temporal_rope=False,
        rope_mode="2d_spatial",
        fov_norm_rope=True,
        num_registers=4,
        delta_num_anchors=4,
        corr_feat_dim=192,
        corr_out_dim=256,
        corr_mid_dim=192,
        corr_mid_out_dim=256,
        corr_radius=3,
        corr_mid_requery=True,
        corr_mid_adj=True,
        corr_bidir_adj=False,
        corr_dustbin=True,
        corr_dual_softmax_cycle=True,
        use_value_resid=True,
        use_s8_anchor_corr=False,
        use_dual_path_s4=True,
        use_s2_convex_up=True,
        use_sobel_boundary=True,
        use_s8_aux=False,
        use_mhc2=False,
        use_mf_bank=True,
        mf_bank_dim=128,
        use_motion_gate=True,
        use_cutie_drm=False,
        use_pointrend=False,
        use_roi_refiner=False,
        stem_norm="gn",
        asym_kv_pool=True,
        asym_kv_min_hw=24,
        use_m3=False,
        two_tap_decoder=True,
        use_pixelshuffle_4x=False,
        use_devos_skip=True,
        devos_n_points=4,
        devos_max_offset_px=8.0,
        use_iter_corr_2pass=True,
        iter_corr_dim=64,
        iter_corr_radius=2,
        use_fast_2tap_v2=True,
        use_fast_ic2=True,
        use_hr64_ridgelda=True,
        hr64_lda_dim=64,
        asym_kv_topk_k=64,
        use_obj_dist_q8=True,
        obj_dist_q8_dim=256,
        obj_dist_q8_mode="triton_v2",
        use_gdn2_occ_freeze=True,
        use_adaptive_motion_gate=True,
        use_s8_win_fusion=True,
        s8_win_dim=128,
        use_ring_proto=True,
        use_occ_head_v2=True,
    ),
    "corrgdn2_2h2g4a_asym_mfbank_fast2tap_ic2_s8win2_2048_l8": dict(
        family="corr_gdn2_v3",
        d_model=2048,
        n_layers=8,
        d_ff=7680,
        mlp_type="relu2",
        head_dim=128,
        layer_pattern=("H", "G", "A", "A", "H", "G", "A", "A"),
        film_mode="none",
        spatial_temporal_mode="2d_plus_1d_bidir",
        kernel_groups=256,
        short_conv_mode="separable",
        use_3d_rope=True,
        temporal_rope=False,
        rope_mode="2d_spatial",
        fov_norm_rope=True,
        num_registers=4,
        delta_num_anchors=4,
        corr_feat_dim=192,
        corr_out_dim=256,
        corr_mid_dim=192,
        corr_mid_out_dim=256,
        corr_radius=3,
        corr_mid_requery=True,
        corr_mid_adj=True,
        corr_bidir_adj=False,
        corr_dustbin=True,
        corr_dual_softmax_cycle=True,
        use_value_resid=True,
        use_s8_anchor_corr=False,
        use_dual_path_s4=True,
        use_s2_convex_up=True,
        use_sobel_boundary=True,
        use_s8_aux=False,
        use_mhc2=False,
        use_mf_bank=True,
        mf_bank_dim=128,
        use_motion_gate=True,
        use_cutie_drm=False,
        use_pointrend=False,
        use_roi_refiner=False,
        stem_norm="gn",
        asym_kv_pool=True,
        asym_kv_min_hw=24,
        use_m3=False,
        two_tap_decoder=True,
        use_pixelshuffle_4x=False,
        use_devos_skip=True,
        devos_n_points=4,
        devos_max_offset_px=8.0,
        use_iter_corr_2pass=True,
        iter_corr_dim=64,
        iter_corr_radius=2,
        use_fast_2tap_v2=True,
        use_fast_ic2=True,
        use_s8_win_fusion=True,
        s8_win_dim=128,
        use_ring_proto=True,
    ),
    "corrgdn2_2h2g4a_asym_mfbank_fast2tap_ic2_q8_s8win2_2048_l8": dict(
        family="corr_gdn2_v3",
        d_model=2048,
        n_layers=8,
        d_ff=7680,
        mlp_type="relu2",
        head_dim=128,
        layer_pattern=("H", "G", "A", "A", "H", "G", "A", "A"),
        film_mode="none",
        spatial_temporal_mode="2d_plus_1d_bidir",
        kernel_groups=256,
        short_conv_mode="separable",
        use_3d_rope=True,
        temporal_rope=False,
        rope_mode="2d_spatial",
        fov_norm_rope=True,
        num_registers=4,
        delta_num_anchors=4,
        corr_feat_dim=192,
        corr_out_dim=256,
        corr_mid_dim=192,
        corr_mid_out_dim=256,
        corr_radius=3,
        corr_mid_requery=True,
        corr_mid_adj=True,
        corr_bidir_adj=False,
        corr_dustbin=True,
        corr_dual_softmax_cycle=True,
        use_value_resid=True,
        use_s8_anchor_corr=False,
        use_dual_path_s4=True,
        use_s2_convex_up=True,
        use_sobel_boundary=True,
        use_s8_aux=False,
        use_mhc2=False,
        use_mf_bank=True,
        mf_bank_dim=128,
        use_motion_gate=True,
        use_cutie_drm=False,
        use_pointrend=False,
        use_roi_refiner=False,
        stem_norm="gn",
        asym_kv_pool=True,
        asym_kv_min_hw=24,
        use_m3=False,
        two_tap_decoder=True,
        use_pixelshuffle_4x=False,
        use_devos_skip=True,
        devos_n_points=4,
        devos_max_offset_px=8.0,
        use_iter_corr_2pass=True,
        iter_corr_dim=64,
        iter_corr_radius=2,
        use_fast_2tap_v2=True,
        use_fast_ic2=True,
        use_obj_dist_q8=True,
        obj_dist_q8_dim=256,
        obj_dist_q8_mode="triton_v2",
        use_gdn2_occ_freeze=True,
        use_adaptive_motion_gate=True,
        use_s8_win_fusion=True,
        s8_win_dim=128,
        use_ring_proto=True,
        use_occ_head_v2=True,
    ),
    # -------------------------------------------------------------------------
    # Gen 10A Official ~400M Presets (`#894` / `#901`: Multi-Obj K=3 Shared-Trunk,
    # Hierarchical s=16/s=8 Recurrent Memory, Closed-Loop Upper Trunk + v0-Fixed
    # AsymKV-v2, L3+L5 Full-Gluon NVFP4+FP8 h_pre Speed Gate, & Gen 10A Apex K=3)
    # -------------------------------------------------------------------------
    "corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_mo_idbank_k3_2048_l8": dict(
        family="corr_gdn2_v3",
        d_model=2048,
        n_layers=8,
        d_ff=7680,
        mlp_type="relu2",
        head_dim=128,
        layer_pattern=("H", "G", "A", "A", "H", "G", "A", "A"),
        film_mode="none",
        spatial_temporal_mode="2d_plus_1d_bidir",
        kernel_groups=256,
        short_conv_mode="separable",
        use_3d_rope=True,
        temporal_rope=False,
        rope_mode="2d_spatial",
        fov_norm_rope=True,
        num_registers=4,
        delta_num_anchors=4,
        corr_feat_dim=192,
        corr_out_dim=256,
        corr_mid_dim=192,
        corr_mid_out_dim=256,
        corr_radius=3,
        corr_mid_requery=True,
        corr_mid_adj=True,
        corr_bidir_adj=False,
        corr_dustbin=True,
        corr_dual_softmax_cycle=True,
        use_value_resid=True,
        use_s8_anchor_corr=False,
        use_dual_path_s4=True,
        use_s2_convex_up=True,
        use_sobel_boundary=True,
        use_s8_aux=False,
        use_mhc2=False,
        use_mf_bank=True,
        mf_bank_dim=128,
        use_motion_gate=True,
        use_cutie_drm=False,
        use_pointrend=False,
        use_roi_refiner=False,
        stem_norm="gn",
        asym_kv_pool=True,
        asym_kv_min_hw=24,
        use_m3=False,
        two_tap_decoder=True,
        use_pixelshuffle_4x=False,
        use_devos_skip=False,
        use_iter_corr_2pass=False,
        use_fast_2tap_v2=True,
        use_multi_obj_idbank=True,
        multi_obj_k_bank=4,
        multi_obj_k_train=3,
        multi_obj_p_canonical=0.25,
        multi_obj_p_k1_drop=0.15,
        multi_obj_dec_dim=96,
    ),
    "corrgdn2_2h2g4a_asym_mfbank_fast2tap_ic2_mo_idbank_k3_2048_l8": dict(
        family="corr_gdn2_v3",
        d_model=2048,
        n_layers=8,
        d_ff=7680,
        mlp_type="relu2",
        head_dim=128,
        layer_pattern=("H", "G", "A", "A", "H", "G", "A", "A"),
        film_mode="none",
        spatial_temporal_mode="2d_plus_1d_bidir",
        kernel_groups=256,
        short_conv_mode="separable",
        use_3d_rope=True,
        temporal_rope=False,
        rope_mode="2d_spatial",
        fov_norm_rope=True,
        num_registers=4,
        delta_num_anchors=4,
        corr_feat_dim=192,
        corr_out_dim=256,
        corr_mid_dim=192,
        corr_mid_out_dim=256,
        corr_radius=3,
        corr_mid_requery=True,
        corr_mid_adj=True,
        corr_bidir_adj=False,
        corr_dustbin=True,
        corr_dual_softmax_cycle=True,
        use_value_resid=True,
        use_s8_anchor_corr=False,
        use_dual_path_s4=True,
        use_s2_convex_up=True,
        use_sobel_boundary=True,
        use_s8_aux=False,
        use_mhc2=False,
        use_mf_bank=True,
        mf_bank_dim=128,
        use_motion_gate=True,
        use_cutie_drm=False,
        use_pointrend=False,
        use_roi_refiner=False,
        stem_norm="gn",
        asym_kv_pool=True,
        asym_kv_min_hw=24,
        use_m3=False,
        two_tap_decoder=True,
        use_pixelshuffle_4x=False,
        use_devos_skip=False,
        use_iter_corr_2pass=True,
        iter_corr_dim=64,
        iter_corr_radius=2,
        use_fast_2tap_v2=True,
        use_fast_ic2=True,
        use_multi_obj_idbank=True,
        multi_obj_k_bank=4,
        multi_obj_k_train=3,
        multi_obj_p_canonical=0.25,
        multi_obj_p_k1_drop=0.15,
        multi_obj_dec_dim=96,
    ),
    "corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_discmf_ptr_mq_2048_l8": dict(
        family="corr_gdn2_v3",
        d_model=2048,
        n_layers=8,
        d_ff=7680,
        mlp_type="relu2",
        head_dim=128,
        layer_pattern=("H", "G", "A", "A", "H", "G", "A", "A"),
        film_mode="none",
        spatial_temporal_mode="2d_plus_1d_bidir",
        kernel_groups=256,
        short_conv_mode="separable",
        use_3d_rope=True,
        temporal_rope=False,
        rope_mode="2d_spatial",
        fov_norm_rope=True,
        num_registers=4,
        delta_num_anchors=4,
        corr_feat_dim=192,
        corr_out_dim=256,
        corr_mid_dim=192,
        corr_mid_out_dim=256,
        corr_radius=3,
        corr_mid_requery=True,
        corr_mid_adj=True,
        corr_bidir_adj=False,
        corr_dustbin=True,
        corr_dual_softmax_cycle=True,
        use_value_resid=True,
        use_s8_anchor_corr=False,
        use_dual_path_s4=True,
        use_s2_convex_up=True,
        use_sobel_boundary=True,
        use_s8_aux=False,
        use_mhc2=False,
        use_mf_bank=True,
        mf_bank_dim=128,
        use_motion_gate=True,
        use_cutie_drm=False,
        use_pointrend=False,
        use_roi_refiner=False,
        stem_norm="gn",
        asym_kv_pool=True,
        asym_kv_min_hw=24,
        use_m3=False,
        two_tap_decoder=True,
        use_pixelshuffle_4x=False,
        use_devos_skip=False,
        use_iter_corr_2pass=False,
        use_fast_2tap_v2=True,
        use_discmf_triton=True,
        discmf_dim=64,
        use_obj_ptr_bank=True,
        obj_ptr_recent=6,
        obj_ptr_long=10,
        obj_ptr_long_stride=8,
        use_mem_quality_head=True,
        mem_qual_write_thresh=0.35,
        use_gdn2_occ_freeze=True,
        use_adaptive_motion_gate=True,
        use_occ_head_v2=True,
    ),
    "corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_s8recmem_2048_l8": dict(
        family="corr_gdn2_v3",
        d_model=2048,
        n_layers=8,
        d_ff=7680,
        mlp_type="relu2",
        head_dim=128,
        layer_pattern=("H", "G", "A", "A", "H", "G", "A", "A"),
        film_mode="none",
        spatial_temporal_mode="2d_plus_1d_bidir",
        kernel_groups=256,
        short_conv_mode="separable",
        use_3d_rope=True,
        temporal_rope=False,
        rope_mode="2d_spatial",
        fov_norm_rope=True,
        num_registers=4,
        delta_num_anchors=4,
        corr_feat_dim=192,
        corr_out_dim=256,
        corr_mid_dim=192,
        corr_mid_out_dim=256,
        corr_radius=3,
        corr_mid_requery=True,
        corr_mid_adj=True,
        corr_bidir_adj=False,
        corr_dustbin=True,
        corr_dual_softmax_cycle=True,
        use_value_resid=True,
        use_s8_anchor_corr=False,
        use_dual_path_s4=True,
        use_s2_convex_up=True,
        use_sobel_boundary=True,
        use_s8_aux=False,
        use_mhc2=False,
        use_mf_bank=True,
        mf_bank_dim=128,
        use_motion_gate=True,
        use_cutie_drm=False,
        use_pointrend=False,
        use_roi_refiner=False,
        stem_norm="gn",
        asym_kv_pool=True,
        asym_kv_min_hw=24,
        use_m3=False,
        two_tap_decoder=True,
        use_pixelshuffle_4x=False,
        use_devos_skip=False,
        use_iter_corr_2pass=False,
        use_fast_2tap_v2=True,
        use_s8_recmem=True,
        s8_win_dim=128,
        s8_glm_heads=4,
        s8_glm_head_dim=16,
        use_ring_proto=False,
    ),
    "corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_closedloop_fgkv_2048_l8": dict(
        family="corr_gdn2_v3",
        d_model=2048,
        n_layers=8,
        d_ff=7680,
        mlp_type="relu2",
        head_dim=128,
        layer_pattern=("H", "G", "A", "A", "H", "G", "A", "A"),
        film_mode="none",
        spatial_temporal_mode="2d_plus_1d_bidir",
        kernel_groups=256,
        short_conv_mode="separable",
        use_3d_rope=True,
        temporal_rope=False,
        rope_mode="2d_spatial",
        fov_norm_rope=True,
        num_registers=4,
        delta_num_anchors=4,
        corr_feat_dim=192,
        corr_out_dim=256,
        corr_mid_dim=192,
        corr_mid_out_dim=256,
        corr_radius=3,
        corr_mid_requery=True,
        corr_mid_adj=True,
        corr_bidir_adj=False,
        corr_dustbin=True,
        corr_dual_softmax_cycle=True,
        use_value_resid=True,
        use_s8_anchor_corr=False,
        use_dual_path_s4=True,
        use_s2_convex_up=True,
        use_sobel_boundary=True,
        use_s8_aux=False,
        use_mhc2=False,
        use_mf_bank=True,
        mf_bank_dim=128,
        use_motion_gate=True,
        use_cutie_drm=False,
        use_pointrend=False,
        use_roi_refiner=False,
        stem_norm="gn",
        asym_kv_pool=True,
        asym_kv_min_hw=24,
        asym_kv_topk_k=64,
        asym_kv_v0_resid_mode="parent_gather",
        use_m3=False,
        two_tap_decoder=True,
        use_pixelshuffle_4x=False,
        use_devos_skip=False,
        use_iter_corr_2pass=False,
        use_fast_2tap_v2=True,
        use_trunk_mask_feedback=True,
        use_recycled_top2=True,
        recycled_top2_prob=0.25,
    ),
    "corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_slimb_hprefp8_2048_l8": dict(
        family="corr_gdn2_v3",
        d_model=2048,
        n_layers=8,
        d_ff=7680,
        mlp_type="relu2",
        head_dim=128,
        layer_pattern=("H", "G", "A", "A", "H", "G", "A", "A"),
        film_mode="none",
        spatial_temporal_mode="2d_plus_1d_bidir",
        kernel_groups=256,
        short_conv_mode="separable",
        use_3d_rope=True,
        temporal_rope=False,
        rope_mode="2d_spatial",
        fov_norm_rope=True,
        num_registers=4,
        delta_num_anchors=4,
        corr_feat_dim=192,
        corr_out_dim=256,
        corr_mid_dim=192,
        corr_mid_out_dim=256,
        corr_radius=3,
        corr_mid_requery=True,
        corr_mid_adj=True,
        corr_bidir_adj=False,
        corr_dustbin=True,
        corr_dual_softmax_cycle=True,
        use_value_resid=True,
        use_s8_anchor_corr=False,
        use_dual_path_s4=True,
        use_s2_convex_up=True,
        use_sobel_boundary=True,
        use_s8_aux=False,
        use_mhc2=False,
        use_mf_bank=True,
        mf_bank_dim=128,
        use_motion_gate=True,
        use_cutie_drm=False,
        use_pointrend=False,
        use_roi_refiner=False,
        stem_norm="gn",
        asym_kv_pool=True,
        asym_kv_min_hw=24,
        use_m3=False,
        two_tap_decoder=True,
        use_pixelshuffle_4x=False,
        use_devos_skip=False,
        use_iter_corr_2pass=False,
        use_fast_2tap_v2=True,
        fast_2tap_slim_s2=True,
        fast_2tap_d2=48,
        use_gluon_nvfp4_fwd=True,
        nvfp4_save_hpre_fp8=True,
        use_d3_l2_chunk_gn=False,
    ),
    "corrgdn2_2h2g4a_asym_mfbank_g10_apex_k3_2048_l8": dict(
        family="corr_gdn2_v3",
        d_model=2048,
        n_layers=8,
        d_ff=7680,
        mlp_type="relu2",
        head_dim=128,
        layer_pattern=("H", "G", "A", "A", "H", "G", "A", "A"),
        film_mode="none",
        spatial_temporal_mode="2d_plus_1d_bidir",
        kernel_groups=256,
        short_conv_mode="separable",
        use_3d_rope=True,
        temporal_rope=False,
        rope_mode="2d_spatial",
        fov_norm_rope=True,
        num_registers=4,
        delta_num_anchors=4,
        corr_feat_dim=192,
        corr_out_dim=256,
        corr_mid_dim=192,
        corr_mid_out_dim=256,
        corr_radius=3,
        corr_mid_requery=True,
        corr_mid_adj=True,
        corr_bidir_adj=False,
        corr_dustbin=True,
        corr_dual_softmax_cycle=True,
        use_value_resid=True,
        use_s8_anchor_corr=False,
        use_dual_path_s4=True,
        use_s2_convex_up=True,
        use_sobel_boundary=True,
        use_s8_aux=False,
        use_mhc2=False,
        use_mf_bank=True,
        mf_bank_dim=128,
        use_motion_gate=True,
        use_cutie_drm=False,
        use_pointrend=False,
        use_roi_refiner=False,
        stem_norm="gn",
        asym_kv_pool=True,
        asym_kv_min_hw=24,
        asym_kv_topk_k=64,
        asym_kv_v0_resid_mode="parent_gather",
        use_m3=False,
        two_tap_decoder=True,
        use_pixelshuffle_4x=False,
        use_devos_skip=False,
        use_iter_corr_2pass=True,
        iter_corr_dim=64,
        iter_corr_radius=2,
        use_fast_2tap_v2=True,
        use_fast_ic2=True,
        use_obj_dist_q8=True,
        obj_dist_q8_dim=256,
        obj_dist_q8_mode="triton_v2",
        use_gdn2_occ_freeze=True,
        use_adaptive_motion_gate=True,
        use_ring_proto=True,
        use_occ_head_v2=True,
        use_multi_obj_idbank=True,
        multi_obj_k_bank=4,
        multi_obj_k_train=3,
        multi_obj_p_canonical=0.25,
        multi_obj_p_k1_drop=0.15,
        multi_obj_dec_dim=96,
        use_discmf_triton=True,
        discmf_dim=64,
        use_obj_ptr_bank=True,
        obj_ptr_recent=6,
        obj_ptr_long=10,
        obj_ptr_long_stride=8,
        use_mem_quality_head=True,
        mem_qual_write_thresh=0.35,
        use_s8_recmem=True,
        s8_win_dim=128,
        s8_glm_heads=4,
        s8_glm_head_dim=16,
        use_trunk_mask_feedback=True,
    ),
    "corrgdn2_v3_2048_l8": dict(
        family="corr_gdn2_v3",
        d_model=2048,
        n_layers=8,
        d_ff=7680,
        mlp_type="relu2",
        head_dim=128,
        layer_pattern=("H", "G", "A", "A", "H", "G", "A", "A"),
        film_mode="none",
        spatial_temporal_mode="2d_plus_1d_bidir",
        kernel_groups=256,
        short_conv_mode="separable",
        use_3d_rope=True,
        temporal_rope=False,
        rope_mode="2d_spatial",
        fov_norm_rope=True,
        num_registers=4,
        delta_num_anchors=4,
        corr_feat_dim=192,
        corr_out_dim=256,
        corr_mid_dim=192,
        corr_mid_out_dim=256,
        corr_radius=3,
        corr_mid_requery=True,
        corr_mid_adj=True,
        corr_bidir_adj=False,
        corr_dustbin=True,
        corr_dual_softmax_cycle=True,
        use_value_resid=True,
        use_s8_anchor_corr=False,
        use_dual_path_s4=True,
        use_s2_convex_up=True,
        use_sobel_boundary=True,
        use_s8_aux=False,
        use_mhc2=False,
        use_mf_bank=True,
        mf_bank_dim=128,
        use_motion_gate=True,
        use_cutie_drm=True,
        drm_dim=256,
        drm_num_ram=8,
        drm_num_drm=8,
        drm_layers=2,
        drm_heads=4,
        use_pointrend=True,
        pointrend_hidden=192,
        pointrend_train_pts=1024,
        pointrend_eval_pts=2048,
        use_roi_refiner=False,
    ),
    "corrdelta_v4_2048_l8_1to3": dict(
        family="corr_delta_v4",
        d_model=2048,
        n_layers=8,
        d_ff=7168,
        mlp_type="relu2",
        head_dim=128,
        layer_pattern=_pattern_1to3(8),
        film_mode="none",
        spatial_temporal_mode="2d_plus_1d_bidir",
        kernel_groups=256,
        short_conv_mode="separable",
        use_3d_rope=True,
        temporal_rope=False,
        rope_mode="2d_spatial",
        fov_norm_rope=True,
        delta_v2_d_hi=512,
        delta_v2_d_ff_hi=1024,
        delta_v2_n_hi=4,
        delta_v2_hi_kernel_groups=64,
        num_registers=4,
        delta_num_anchors=4,
        corr_feat_dim=192,
        corr_out_dim=256,
        corr_mid_dim=192,
        corr_mid_out_dim=256,
        corr_radius=3,
        corr_mid_requery=True,
        corr_mid_adj=True,
        corr_bidir_adj=False,
        corr_dustbin=True,
        corr_dual_softmax_cycle=True,
        use_value_resid=True,
        use_s8_anchor_corr=False,
        use_dual_path_s4=True,
        use_s2_convex_up=True,
        use_sobel_boundary=True,
        use_s8_aux=False,
        use_mhc2=False,
        use_mf_bank=True,
        mf_bank_dim=128,
        use_motion_gate=True,
        use_cutie_drm=False,
        use_pointrend=True,
        pointrend_hidden=192,
        pointrend_train_pts=1024,
        pointrend_eval_pts=2048,
        use_roi_refiner=False,
    ),
}

# Tiny fast debug presets for rapid CPU/GPU unit tests across all families
DEBUG_VOS_PRESETS: dict[str, dict[str, Any]] = {
    "debug_iso": dict(
        family="iso_fpn",
        d_model=64,
        n_layers=4,
        d_ff=128,
        head_dim=32,
        layer_pattern=("H", "H", "H", "A"),
        dec_dim=32,
        stem_c2=16,
        stem_c4=32,
        kernel_hidden_dim=16,
        num_blocks=4,
        film_hidden_dim=16,
        is_debug=True,
        min_matrix_dim=32,
    ),
    "debug_iso_relu2": dict(
        family="iso_fpn",
        d_model=64,
        n_layers=4,
        d_ff=192,
        mlp_type="relu2",
        head_dim=32,
        layer_pattern=("H", "H", "H", "A"),
        dec_dim=32,
        stem_c2=16,
        stem_c4=32,
        kernel_hidden_dim=16,
        num_blocks=4,
        film_hidden_dim=16,
        is_debug=True,
        min_matrix_dim=32,
    ),
    "debug_pyra": dict(
        family="pyra_unetr",
        stage_dims=(32, 48, 64, 96),
        stage_depths=(1, 1, 2, 2),
        stage_d_ffs=(64, 96, 128, 192),
        stage_patterns=(("H",), ("H",), ("H", "A"), ("A", "A")),
        stage_kernel_hiddens=(16, 16, 16, 16),
        head_dim=32,
        num_blocks=4,
        film_hidden_dim=16,
        pyra_dec_dim=32,
        stem_c2=16,
        stem_c4=32,
        is_debug=True,
        min_matrix_dim=48,
    ),
    "debug_stream": dict(
        family="stream_mem",
        d_model=64,
        n_layers=4,
        d_ff=128,
        head_dim=32,
        layer_pattern=("H", "H", "H", "A"),
        mem_d_model=64,
        mem_n_layers=2,
        mem_d_ff=128,
        mem_max_frames=3,
        cutie_d_model=32,
        cutie_n_layers=1,
        cutie_d_ff=64,
        cutie_num_queries=8,
        dec_dim=32,
        stem_c2=16,
        stem_c4=32,
        kernel_hidden_dim=16,
        num_blocks=4,
        film_hidden_dim=16,
        is_debug=True,
        min_matrix_dim=48,
    ),
    "debug_eomt": dict(
        family="hyena_eomt",
        d_model=64,
        n_layers=4,
        d_ff=128,
        head_dim=32,
        eomt_stage_a_layers=2,
        eomt_num_queries=8,
        layer_pattern=("H", "A", "H", "A"),
        dec_dim=32,
        stem_c2=16,
        stem_c4=32,
        kernel_hidden_dim=16,
        num_blocks=4,
        film_hidden_dim=16,
        is_debug=True,
        min_matrix_dim=32,
    ),
    "debug_delta_grid": dict(
        family="delta_grid",
        d_model=64,
        n_layers=4,
        d_ff=192,
        mlp_type="relu2",
        head_dim=32,
        layer_pattern=("H", "A", "A", "A"),
        film_mode="none",
        num_registers=4,
        delta_grid_size=2,
        delta_enc_dim=64,
        delta_comp_dim=64,
        delta_comp_layers=1,
        delta_dec_dim=64,
        delta_dec_layers=1,
        delta_carry_mode="cumsum",
        stem_c2=16,
        stem_c4=32,
        kernel_hidden_dim=16,
        num_blocks=4,
        film_hidden_dim=16,
        is_debug=True,
        min_matrix_dim=32,
    ),
    "debug_delta_grid_v15": dict(
        family="delta_grid",
        d_model=64,
        n_layers=4,
        d_ff=192,
        mlp_type="relu2",
        head_dim=32,
        layer_pattern=("H", "A", "H", "A"),
        film_mode="none",
        use_3d_rope=True,
        temporal_rope=False,
        num_registers=4,
        use_dual_path_s4=True,
        use_convex_upsample=True,
        delta_grid_size=2,
        delta_enc_dim=64,
        delta_comp_dim=64,
        delta_comp_layers=1,
        delta_dec_dim=64,
        delta_dec_layers=1,
        delta_carry_mode="gated_v15",
        delta_num_anchors=8,
        delta_dual_prompt_s16=True,
        delta_gate_dx=True,
        stem_c2=16,
        stem_c4=32,
        kernel_hidden_dim=16,
        num_blocks=4,
        film_hidden_dim=16,
        is_debug=True,
        min_matrix_dim=32,
    ),
    "debug_hymba": dict(
        family="hymba_parallel",
        d_model=64,
        hymba_d_h=32,
        hymba_d_a=32,
        hymba_cla_stride=2,
        hymba_value_resid=True,
        n_layers=4,
        d_ff=128,
        mlp_type="relu2",
        head_dim=32,
        film_mode="none",
        spatial_temporal_mode="2d_plus_1d_bidir",
        kernel_groups=8,
        short_conv_mode="separable",
        use_3d_rope=True,
        temporal_rope=False,
        rope_mode="2d_spatial",
        num_registers=4,
        delta_num_anchors=4,
        use_dual_path_s4=True,
        use_s2_convex_up=True,
        dec_dim=32,
        stem_c2=16,
        stem_c4=32,
        kernel_hidden_dim=16,
        num_blocks=4,
        film_hidden_dim=16,
        is_debug=True,
        min_matrix_dim=32,
    ),
    "debug_dualscale": dict(
        family="dual_scale",
        d_model=64,
        n_layers=4,
        d_ff=128,
        mlp_type="relu2",
        head_dim=32,
        layer_pattern=("H", "A", "H", "A"),
        film_mode="none",
        spatial_temporal_mode="2d_plus_1d_bidir",
        kernel_groups=8,
        short_conv_mode="separable",
        use_3d_rope=True,
        temporal_rope=False,
        rope_mode="2d_spatial",
        dual_d_hi=32,
        dual_d_ff_hi=64,
        dual_bridge_every=2,
        dual_hi_kernel_groups=8,
        num_registers=4,
        delta_num_anchors=4,
        use_dual_path_s4=True,
        use_s2_convex_up=True,
        dec_dim=32,
        stem_c2=16,
        stem_c4=32,
        kernel_hidden_dim=16,
        num_blocks=4,
        film_hidden_dim=16,
        is_debug=True,
        min_matrix_dim=32,
    ),
    "debug_corr4d": dict(
        family="corr_4d",
        d_model=64,
        n_layers=4,
        d_ff=128,
        mlp_type="relu2",
        head_dim=32,
        layer_pattern=("H", "A", "A", "A"),
        film_mode="none",
        spatial_temporal_mode="2d_plus_1d_bidir",
        kernel_groups=8,
        short_conv_mode="separable",
        use_3d_rope=True,
        temporal_rope=False,
        rope_mode="2d_spatial",
        num_registers=4,
        corr_feat_dim=32,
        corr_out_dim=32,
        corr_radius=2,
        corr_mid_requery=True,
        use_dual_path_s4=True,
        use_s2_convex_up=True,
        dec_dim=32,
        stem_c2=16,
        stem_c4=32,
        kernel_hidden_dim=16,
        num_blocks=4,
        film_hidden_dim=16,
        is_debug=True,
        min_matrix_dim=32,
    ),
    "debug_delta_v2": dict(
        family="delta_grid_v2",
        d_model=64,
        n_layers=4,
        d_ff=128,
        mlp_type="relu2",
        head_dim=32,
        layer_pattern=("H", "A", "A", "A"),
        film_mode="none",
        spatial_temporal_mode="2d_plus_1d_bidir",
        kernel_groups=8,
        short_conv_mode="separable",
        use_3d_rope=True,
        temporal_rope=False,
        rope_mode="2d_spatial",
        delta_v2_d_hi=32,
        delta_v2_d_ff_hi=64,
        delta_v2_n_hi=2,
        delta_v2_hi_kernel_groups=8,
        num_registers=4,
        delta_num_anchors=4,
        use_dual_path_s4=True,
        use_s2_convex_up=True,
        dec_dim=32,
        stem_c2=16,
        stem_c4=32,
        kernel_hidden_dim=16,
        num_blocks=4,
        film_hidden_dim=16,
        is_debug=True,
        min_matrix_dim=32,
    ),
    "debug_corr4d_v2": dict(
        family="corr_4d_v2",
        d_model=64,
        n_layers=4,
        d_ff=128,
        mlp_type="relu2",
        head_dim=32,
        layer_pattern=("H", "A", "A", "A"),
        film_mode="none",
        spatial_temporal_mode="2d_plus_1d_bidir",
        kernel_groups=8,
        short_conv_mode="separable",
        use_3d_rope=True,
        temporal_rope=False,
        rope_mode="2d_spatial",
        fov_norm_rope=True,
        num_registers=4,
        delta_num_anchors=4,
        corr_feat_dim=32,
        corr_out_dim=32,
        corr_mid_dim=32,
        corr_mid_out_dim=32,
        corr_radius=2,
        corr_mid_requery=True,
        corr_mid_adj=True,
        corr_bidir_adj=False,
        corr_dustbin=True,
        corr_dual_softmax_cycle=True,
        use_value_resid=True,
        use_s8_anchor_corr=True,
        use_dual_path_s4=True,
        use_s2_convex_up=True,
        use_sobel_boundary=True,
        use_s8_aux=True,
        use_mhc2=False,
        dec_dim=32,
        stem_c2=16,
        stem_c4=32,
        kernel_hidden_dim=16,
        num_blocks=4,
        film_hidden_dim=16,
        is_debug=True,
        min_matrix_dim=32,
    ),
    "debug_corrhymba": dict(
        family="corr_hymba_4d",
        d_model=64,
        hymba_d_h=32,
        hymba_d_a=32,
        hymba_cla_stride=2,
        hymba_value_resid=True,
        n_layers=4,
        d_ff=128,
        mlp_type="relu2",
        head_dim=32,
        film_mode="none",
        spatial_temporal_mode="2d_plus_1d_bidir",
        kernel_groups=8,
        short_conv_mode="separable",
        use_3d_rope=True,
        temporal_rope=False,
        rope_mode="2d_spatial",
        fov_norm_rope=True,
        num_registers=4,
        delta_num_anchors=4,
        corr_feat_dim=32,
        corr_out_dim=32,
        corr_mid_dim=32,
        corr_mid_out_dim=32,
        corr_radius=2,
        corr_mid_requery=True,
        corr_mid_adj=True,
        corr_bidir_adj=False,
        corr_dustbin=True,
        corr_dual_softmax_cycle=True,
        use_value_resid=True,
        use_s8_anchor_corr=True,
        use_dual_path_s4=True,
        use_s2_convex_up=True,
        use_sobel_boundary=True,
        use_s8_aux=True,
        dec_dim=32,
        stem_c2=16,
        stem_c4=32,
        kernel_hidden_dim=16,
        num_blocks=4,
        film_hidden_dim=16,
        is_debug=True,
        min_matrix_dim=32,
    ),
    "debug_corrdelta_v3": dict(
        family="corr_delta_v3",
        d_model=64,
        n_layers=4,
        d_ff=128,
        mlp_type="relu2",
        head_dim=32,
        layer_pattern=("H", "A", "A", "A"),
        film_mode="none",
        spatial_temporal_mode="2d_plus_1d_bidir",
        kernel_groups=8,
        short_conv_mode="separable",
        use_3d_rope=True,
        temporal_rope=False,
        rope_mode="2d_spatial",
        fov_norm_rope=True,
        delta_v2_d_hi=32,
        delta_v2_d_ff_hi=64,
        delta_v2_n_hi=2,
        delta_v2_hi_kernel_groups=8,
        num_registers=4,
        delta_num_anchors=4,
        corr_feat_dim=32,
        corr_out_dim=32,
        corr_mid_dim=32,
        corr_mid_out_dim=32,
        corr_radius=2,
        corr_mid_requery=True,
        corr_mid_adj=True,
        corr_bidir_adj=False,
        corr_dustbin=True,
        corr_dual_softmax_cycle=True,
        use_value_resid=True,
        use_s8_anchor_corr=True,
        use_dual_path_s4=True,
        use_s2_convex_up=True,
        use_sobel_boundary=True,
        use_s8_aux=True,
        dec_dim=32,
        stem_c2=16,
        stem_c4=32,
        kernel_hidden_dim=16,
        num_blocks=4,
        film_hidden_dim=16,
        is_debug=True,
        min_matrix_dim=32,
    ),
    "debug_corr4d_v3": dict(
        family="corr_4d_v3",
        d_model=64,
        n_layers=4,
        d_ff=128,
        mlp_type="relu2",
        head_dim=32,
        layer_pattern=("H", "A", "A", "A"),
        film_mode="none",
        spatial_temporal_mode="2d_plus_1d_bidir",
        kernel_groups=8,
        short_conv_mode="separable",
        use_3d_rope=True,
        temporal_rope=False,
        rope_mode="2d_spatial",
        fov_norm_rope=True,
        num_registers=4,
        delta_num_anchors=4,
        corr_feat_dim=32,
        corr_out_dim=32,
        corr_mid_dim=32,
        corr_mid_out_dim=32,
        corr_radius=2,
        corr_mid_requery=True,
        corr_mid_adj=True,
        corr_bidir_adj=False,
        corr_dustbin=True,
        corr_dual_softmax_cycle=True,
        use_value_resid=True,
        use_s8_anchor_corr=False,
        use_dual_path_s4=True,
        use_s2_convex_up=True,
        use_sobel_boundary=True,
        use_s8_aux=False,
        use_mf_bank=True,
        mf_bank_dim=32,
        use_motion_gate=True,
        use_cutie_drm=True,
        drm_dim=32,
        drm_num_ram=4,
        drm_num_drm=4,
        drm_layers=1,
        drm_heads=2,
        use_pointrend=True,
        pointrend_hidden=32,
        pointrend_train_pts=64,
        pointrend_eval_pts=128,
        use_roi_refiner=True,
        roi_dim=32,
        roi_size=8,
        dec_dim=32,
        stem_c2=16,
        stem_c4=32,
        kernel_hidden_dim=16,
        num_blocks=4,
        film_hidden_dim=16,
        is_debug=True,
        min_matrix_dim=32,
    ),
    "debug_corrgdn2_v2": dict(
        family="corr_4d_v2",
        d_model=64,
        n_layers=4,
        d_ff=128,
        mlp_type="relu2",
        head_dim=32,
        layer_pattern=("H", "G", "A", "A"),
        film_mode="none",
        spatial_temporal_mode="2d_plus_1d_bidir",
        kernel_groups=8,
        short_conv_mode="separable",
        use_3d_rope=True,
        temporal_rope=False,
        rope_mode="2d_spatial",
        fov_norm_rope=True,
        num_registers=4,
        delta_num_anchors=4,
        corr_feat_dim=32,
        corr_out_dim=32,
        corr_mid_dim=32,
        corr_mid_out_dim=32,
        corr_radius=2,
        corr_mid_requery=True,
        corr_mid_adj=True,
        corr_bidir_adj=False,
        corr_dustbin=True,
        corr_dual_softmax_cycle=True,
        use_value_resid=True,
        use_s8_anchor_corr=False,
        use_dual_path_s4=True,
        use_s2_convex_up=True,
        use_sobel_boundary=True,
        use_s8_aux=False,
        use_mhc2=False,
        dec_dim=32,
        stem_c2=16,
        stem_c4=32,
        kernel_hidden_dim=16,
        num_blocks=4,
        film_hidden_dim=16,
        is_debug=True,
        min_matrix_dim=32,
    ),
    "debug_corrgdn2_3to1_asym": dict(
        family="corr_4d_v2",
        d_model=64,
        n_layers=4,
        d_ff=128,
        mlp_type="relu2",
        head_dim=32,
        layer_pattern=("H", "G", "G", "A"),
        film_mode="none",
        spatial_temporal_mode="2d_plus_1d_bidir",
        kernel_groups=8,
        short_conv_mode="separable",
        use_3d_rope=True,
        temporal_rope=False,
        rope_mode="2d_spatial",
        fov_norm_rope=True,
        num_registers=4,
        delta_num_anchors=4,
        corr_feat_dim=32,
        corr_out_dim=32,
        corr_mid_dim=32,
        corr_mid_out_dim=32,
        corr_radius=2,
        corr_mid_requery=True,
        corr_mid_adj=True,
        corr_bidir_adj=False,
        corr_dustbin=True,
        corr_dual_softmax_cycle=True,
        use_value_resid=True,
        use_s8_anchor_corr=False,
        use_dual_path_s4=True,
        use_s2_convex_up=True,
        use_sobel_boundary=True,
        use_s8_aux=False,
        use_mhc2=False,
        stem_norm="rmsnorm2d",
        asym_kv_pool=True,
        dec_dim=32,
        stem_c2=16,
        stem_c4=32,
        kernel_hidden_dim=16,
        num_blocks=4,
        film_hidden_dim=16,
        is_debug=True,
        min_matrix_dim=32,
    ),
    "debug_corrgdn2_3to1_mfbank": dict(
        family="corr_gdn2_v3",
        d_model=64,
        n_layers=4,
        d_ff=128,
        mlp_type="relu2",
        head_dim=32,
        layer_pattern=("H", "G", "G", "A"),
        film_mode="none",
        spatial_temporal_mode="2d_plus_1d_bidir",
        kernel_groups=8,
        short_conv_mode="separable",
        use_3d_rope=True,
        temporal_rope=False,
        rope_mode="2d_spatial",
        fov_norm_rope=True,
        num_registers=4,
        delta_num_anchors=4,
        corr_feat_dim=32,
        corr_out_dim=32,
        corr_mid_dim=32,
        corr_mid_out_dim=32,
        corr_radius=2,
        corr_mid_requery=True,
        corr_mid_adj=True,
        corr_bidir_adj=False,
        corr_dustbin=True,
        corr_dual_softmax_cycle=True,
        use_value_resid=True,
        use_s8_anchor_corr=False,
        use_dual_path_s4=True,
        use_s2_convex_up=True,
        use_sobel_boundary=True,
        use_s8_aux=False,
        use_mf_bank=True,
        mf_bank_dim=32,
        use_motion_gate=True,
        use_cutie_drm=False,
        use_pointrend=False,
        use_roi_refiner=False,
        stem_norm="rmsnorm2d",
        asym_kv_pool=True,
        dec_dim=32,
        stem_c2=16,
        stem_c4=32,
        kernel_hidden_dim=16,
        num_blocks=4,
        film_hidden_dim=16,
        is_debug=True,
        min_matrix_dim=32,
    ),
    "debug_corrgdn2_m3_3to1_mfbank": dict(
        family="corr_gdn2_v3",
        d_model=64,
        n_layers=4,
        d_ff=128,
        mlp_type="relu2",
        head_dim=32,
        layer_pattern=("H", "G", "G", "A"),
        film_mode="none",
        spatial_temporal_mode="2d_plus_1d_bidir",
        kernel_groups=8,
        short_conv_mode="separable",
        use_3d_rope=True,
        temporal_rope=False,
        rope_mode="2d_spatial",
        fov_norm_rope=True,
        num_registers=4,
        delta_num_anchors=4,
        corr_feat_dim=32,
        corr_out_dim=32,
        corr_mid_dim=32,
        corr_mid_out_dim=32,
        corr_radius=2,
        corr_mid_requery=True,
        corr_mid_adj=True,
        corr_bidir_adj=False,
        corr_dustbin=True,
        corr_dual_softmax_cycle=True,
        use_value_resid=True,
        use_s8_anchor_corr=False,
        use_dual_path_s4=True,
        use_s2_convex_up=True,
        use_sobel_boundary=True,
        use_s8_aux=False,
        use_mf_bank=True,
        mf_bank_dim=32,
        use_motion_gate=True,
        use_cutie_drm=False,
        use_pointrend=False,
        use_roi_refiner=False,
        stem_norm="gn",
        asym_kv_pool=False,
        use_m3=True,
        two_tap_decoder=False,
        dec_dim=32,
        stem_c2=16,
        stem_c4=32,
        kernel_hidden_dim=16,
        num_blocks=4,
        film_hidden_dim=16,
        is_debug=True,
        min_matrix_dim=32,
    ),
    "debug_corrgdn2_3to1_mfbank_2tap": dict(
        family="corr_gdn2_v3",
        d_model=64,
        n_layers=4,
        d_ff=128,
        mlp_type="relu2",
        head_dim=32,
        layer_pattern=("H", "G", "G", "A"),
        film_mode="none",
        spatial_temporal_mode="2d_plus_1d_bidir",
        kernel_groups=8,
        short_conv_mode="separable",
        use_3d_rope=True,
        temporal_rope=False,
        rope_mode="2d_spatial",
        fov_norm_rope=True,
        num_registers=4,
        delta_num_anchors=4,
        corr_feat_dim=32,
        corr_out_dim=32,
        corr_mid_dim=32,
        corr_mid_out_dim=32,
        corr_radius=2,
        corr_mid_requery=True,
        corr_mid_adj=True,
        corr_bidir_adj=False,
        corr_dustbin=True,
        corr_dual_softmax_cycle=True,
        use_value_resid=True,
        use_s8_anchor_corr=False,
        use_dual_path_s4=True,
        use_s2_convex_up=True,
        use_sobel_boundary=True,
        use_s8_aux=False,
        use_mf_bank=True,
        mf_bank_dim=32,
        use_motion_gate=True,
        use_cutie_drm=False,
        use_pointrend=False,
        use_roi_refiner=False,
        stem_norm="gn",
        asym_kv_pool=False,
        use_m3=False,
        two_tap_decoder=True,
        dec_dim=32,
        stem_c2=16,
        stem_c4=32,
        kernel_hidden_dim=16,
        num_blocks=4,
        film_hidden_dim=16,
        is_debug=True,
        min_matrix_dim=32,
    ),
    "debug_corrgdn2_3to1_asym_mfbank_gn": dict(
        family="corr_gdn2_v3",
        d_model=64,
        n_layers=4,
        d_ff=128,
        mlp_type="relu2",
        head_dim=32,
        layer_pattern=("H", "G", "G", "A"),
        film_mode="none",
        spatial_temporal_mode="2d_plus_1d_bidir",
        kernel_groups=8,
        short_conv_mode="separable",
        use_3d_rope=True,
        temporal_rope=False,
        rope_mode="2d_spatial",
        fov_norm_rope=True,
        num_registers=4,
        delta_num_anchors=4,
        corr_feat_dim=32,
        corr_out_dim=32,
        corr_mid_dim=32,
        corr_mid_out_dim=32,
        corr_radius=2,
        corr_mid_requery=True,
        corr_mid_adj=True,
        corr_bidir_adj=False,
        corr_dustbin=True,
        corr_dual_softmax_cycle=True,
        use_value_resid=True,
        use_s8_anchor_corr=False,
        use_dual_path_s4=True,
        use_s2_convex_up=True,
        use_sobel_boundary=True,
        use_s8_aux=False,
        use_mf_bank=True,
        mf_bank_dim=32,
        use_motion_gate=True,
        use_cutie_drm=False,
        use_pointrend=False,
        use_roi_refiner=False,
        stem_norm="gn",
        asym_kv_pool=True,
        use_m3=False,
        two_tap_decoder=False,
        dec_dim=32,
        stem_c2=16,
        stem_c4=32,
        kernel_hidden_dim=16,
        num_blocks=4,
        film_hidden_dim=16,
        is_debug=True,
        min_matrix_dim=32,
    ),
    "debug_corrgdn2_m3_3to1_asym_mfbank_gn": dict(
        family="corr_gdn2_v3",
        d_model=64,
        n_layers=4,
        d_ff=128,
        mlp_type="relu2",
        head_dim=32,
        layer_pattern=("H", "G", "G", "A"),
        film_mode="none",
        spatial_temporal_mode="2d_plus_1d_bidir",
        kernel_groups=8,
        short_conv_mode="separable",
        use_3d_rope=True,
        temporal_rope=False,
        rope_mode="2d_spatial",
        fov_norm_rope=True,
        num_registers=4,
        delta_num_anchors=4,
        corr_feat_dim=32,
        corr_out_dim=32,
        corr_mid_dim=32,
        corr_mid_out_dim=32,
        corr_radius=2,
        corr_mid_requery=True,
        corr_mid_adj=True,
        corr_bidir_adj=False,
        corr_dustbin=True,
        corr_dual_softmax_cycle=True,
        use_value_resid=True,
        use_s8_anchor_corr=False,
        use_dual_path_s4=True,
        use_s2_convex_up=True,
        use_sobel_boundary=True,
        use_s8_aux=False,
        use_mf_bank=True,
        mf_bank_dim=32,
        use_motion_gate=True,
        use_cutie_drm=False,
        use_pointrend=False,
        use_roi_refiner=False,
        stem_norm="gn",
        asym_kv_pool=True,
        use_m3=True,
        two_tap_decoder=False,
        dec_dim=32,
        stem_c2=16,
        stem_c4=32,
        kernel_hidden_dim=16,
        num_blocks=4,
        film_hidden_dim=16,
        is_debug=True,
        min_matrix_dim=32,
    ),
    "debug_corrgdn2_3to1_asym_mfbank_2tap": dict(
        family="corr_gdn2_v3",
        d_model=64,
        n_layers=4,
        d_ff=128,
        mlp_type="relu2",
        head_dim=32,
        layer_pattern=("H", "G", "G", "A"),
        film_mode="none",
        spatial_temporal_mode="2d_plus_1d_bidir",
        kernel_groups=8,
        short_conv_mode="separable",
        use_3d_rope=True,
        temporal_rope=False,
        rope_mode="2d_spatial",
        fov_norm_rope=True,
        num_registers=4,
        delta_num_anchors=4,
        corr_feat_dim=32,
        corr_out_dim=32,
        corr_mid_dim=32,
        corr_mid_out_dim=32,
        corr_radius=2,
        corr_mid_requery=True,
        corr_mid_adj=True,
        corr_bidir_adj=False,
        corr_dustbin=True,
        corr_dual_softmax_cycle=True,
        use_value_resid=True,
        use_s8_anchor_corr=False,
        use_dual_path_s4=True,
        use_s2_convex_up=True,
        use_sobel_boundary=True,
        use_s8_aux=False,
        use_mf_bank=True,
        mf_bank_dim=32,
        use_motion_gate=True,
        use_cutie_drm=False,
        use_pointrend=False,
        use_roi_refiner=False,
        stem_norm="gn",
        asym_kv_pool=True,
        use_m3=False,
        two_tap_decoder=True,
        dec_dim=32,
        stem_c2=16,
        stem_c4=32,
        kernel_hidden_dim=16,
        num_blocks=4,
        film_hidden_dim=16,
        is_debug=True,
        min_matrix_dim=32,
    ),
    "debug_corrgdn2_m3_3to1_asym_2tap": dict(
        family="corr_4d_v2",
        d_model=64,
        n_layers=4,
        d_ff=128,
        mlp_type="relu2",
        head_dim=32,
        layer_pattern=("H", "G", "G", "A"),
        film_mode="none",
        spatial_temporal_mode="2d_plus_1d_bidir",
        kernel_groups=8,
        short_conv_mode="separable",
        use_3d_rope=True,
        temporal_rope=False,
        rope_mode="2d_spatial",
        fov_norm_rope=True,
        num_registers=4,
        delta_num_anchors=4,
        corr_feat_dim=32,
        corr_out_dim=32,
        corr_mid_dim=32,
        corr_mid_out_dim=32,
        corr_radius=2,
        corr_mid_requery=True,
        corr_mid_adj=True,
        corr_bidir_adj=False,
        corr_dustbin=True,
        corr_dual_softmax_cycle=True,
        use_value_resid=True,
        use_s8_anchor_corr=False,
        use_dual_path_s4=True,
        use_s2_convex_up=True,
        use_sobel_boundary=True,
        use_s8_aux=False,
        use_mhc2=False,
        stem_norm="gn",
        asym_kv_pool=True,
        use_m3=True,
        two_tap_decoder=True,
        dec_dim=32,
        stem_c2=16,
        stem_c4=32,
        kernel_hidden_dim=16,
        num_blocks=4,
        film_hidden_dim=16,
        is_debug=True,
        min_matrix_dim=32,
    ),
    "debug_corrgdn2_sprint_3to1_mfbank_2tap": dict(
        family="corr_gdn2_v3",
        d_model=64,
        n_layers=4,
        d_ff=128,
        mlp_type="relu2",
        head_dim=32,
        layer_pattern=("H", "G", "A", "H"),
        film_mode="none",
        spatial_temporal_mode="2d_plus_1d_bidir",
        kernel_groups=8,
        short_conv_mode="separable",
        use_3d_rope=True,
        temporal_rope=False,
        rope_mode="2d_spatial",
        fov_norm_rope=True,
        num_registers=4,
        delta_num_anchors=4,
        corr_feat_dim=32,
        corr_out_dim=32,
        corr_mid_dim=32,
        corr_mid_out_dim=32,
        corr_radius=2,
        corr_mid_requery=True,
        corr_mid_adj=True,
        corr_bidir_adj=False,
        corr_dustbin=True,
        corr_dual_softmax_cycle=True,
        use_value_resid=True,
        use_s8_anchor_corr=False,
        use_dual_path_s4=True,
        use_s2_convex_up=True,
        use_sobel_boundary=True,
        use_s8_aux=False,
        use_mf_bank=True,
        mf_bank_dim=32,
        use_motion_gate=True,
        use_cutie_drm=False,
        use_pointrend=False,
        use_roi_refiner=False,
        stem_norm="gn",
        asym_kv_pool=False,
        use_m3=False,
        two_tap_decoder=True,
        use_sprint_vos=True,
        sprint_keep_ratio=0.5,
        sprint_salient_frac=0.875,
        dec_dim=32,
        stem_c2=16,
        stem_c4=32,
        kernel_hidden_dim=16,
        num_blocks=4,
        film_hidden_dim=16,
        is_debug=True,
        min_matrix_dim=32,
    ),
    "debug_corrgdn2_sprint_2h2g4a_mfbank_2tap": dict(
        family="corr_gdn2_v3",
        d_model=64,
        n_layers=4,
        d_ff=128,
        mlp_type="relu2",
        head_dim=32,
        layer_pattern=("H", "A", "A", "H"),
        film_mode="none",
        spatial_temporal_mode="2d_plus_1d_bidir",
        kernel_groups=8,
        short_conv_mode="separable",
        use_3d_rope=True,
        temporal_rope=False,
        rope_mode="2d_spatial",
        fov_norm_rope=True,
        num_registers=4,
        delta_num_anchors=4,
        corr_feat_dim=32,
        corr_out_dim=32,
        corr_mid_dim=32,
        corr_mid_out_dim=32,
        corr_radius=2,
        corr_mid_requery=True,
        corr_mid_adj=True,
        corr_bidir_adj=False,
        corr_dustbin=True,
        corr_dual_softmax_cycle=True,
        use_value_resid=True,
        use_s8_anchor_corr=False,
        use_dual_path_s4=True,
        use_s2_convex_up=True,
        use_sobel_boundary=True,
        use_s8_aux=False,
        use_mf_bank=True,
        mf_bank_dim=32,
        use_motion_gate=True,
        use_cutie_drm=False,
        use_pointrend=False,
        use_roi_refiner=False,
        stem_norm="gn",
        asym_kv_pool=False,
        use_m3=False,
        two_tap_decoder=True,
        use_sprint_vos=True,
        sprint_keep_ratio=0.5,
        sprint_salient_frac=0.875,
        dec_dim=32,
        stem_c2=16,
        stem_c4=32,
        kernel_hidden_dim=16,
        num_blocks=4,
        film_hidden_dim=16,
        is_debug=True,
        min_matrix_dim=32,
    ),
    "debug_corrgdn2_3to1_asym_mfbank_2tap_ic2": dict(
        family="corr_gdn2_v3",
        d_model=64,
        n_layers=4,
        d_ff=128,
        mlp_type="relu2",
        head_dim=32,
        layer_pattern=("H", "G", "G", "A"),
        film_mode="none",
        spatial_temporal_mode="2d_plus_1d_bidir",
        kernel_groups=8,
        short_conv_mode="separable",
        use_3d_rope=True,
        temporal_rope=False,
        rope_mode="2d_spatial",
        fov_norm_rope=True,
        num_registers=4,
        delta_num_anchors=4,
        corr_feat_dim=32,
        corr_out_dim=32,
        corr_mid_dim=32,
        corr_mid_out_dim=32,
        corr_radius=2,
        corr_mid_requery=True,
        corr_mid_adj=True,
        corr_bidir_adj=False,
        corr_dustbin=True,
        corr_dual_softmax_cycle=True,
        use_value_resid=True,
        use_s8_anchor_corr=False,
        use_dual_path_s4=True,
        use_s2_convex_up=True,
        use_sobel_boundary=True,
        use_s8_aux=False,
        use_mf_bank=True,
        mf_bank_dim=32,
        use_motion_gate=True,
        use_cutie_drm=False,
        use_pointrend=False,
        use_roi_refiner=False,
        stem_norm="gn",
        asym_kv_pool=True,
        asym_kv_min_hw=0,
        use_m3=False,
        two_tap_decoder=True,
        use_devos_skip=True,
        devos_n_points=4,
        devos_max_offset_px=8.0,
        use_iter_corr_2pass=True,
        iter_corr_dim=32,
        iter_corr_radius=2,
        dec_dim=32,
        stem_c2=16,
        stem_c4=32,
        kernel_hidden_dim=16,
        num_blocks=4,
        film_hidden_dim=16,
        is_debug=True,
        min_matrix_dim=32,
    ),
    "debug_corrgdn2_sprint_3to1_mfbank_2tap_ic2": dict(
        family="corr_gdn2_v3",
        d_model=64,
        n_layers=4,
        d_ff=128,
        mlp_type="relu2",
        head_dim=32,
        layer_pattern=("H", "G", "A", "H"),
        film_mode="none",
        spatial_temporal_mode="2d_plus_1d_bidir",
        kernel_groups=8,
        short_conv_mode="separable",
        use_3d_rope=True,
        temporal_rope=False,
        rope_mode="2d_spatial",
        fov_norm_rope=True,
        num_registers=4,
        delta_num_anchors=4,
        corr_feat_dim=32,
        corr_out_dim=32,
        corr_mid_dim=32,
        corr_mid_out_dim=32,
        corr_radius=2,
        corr_mid_requery=True,
        corr_mid_adj=True,
        corr_bidir_adj=False,
        corr_dustbin=True,
        corr_dual_softmax_cycle=True,
        use_value_resid=True,
        use_s8_anchor_corr=False,
        use_dual_path_s4=True,
        use_s2_convex_up=True,
        use_sobel_boundary=True,
        use_s8_aux=False,
        use_mf_bank=True,
        mf_bank_dim=32,
        use_motion_gate=True,
        use_cutie_drm=False,
        use_pointrend=False,
        use_roi_refiner=False,
        stem_norm="gn",
        asym_kv_pool=False,
        use_m3=False,
        two_tap_decoder=True,
        use_sprint_vos=True,
        sprint_keep_ratio=0.5,
        sprint_salient_frac=0.875,
        use_devos_skip=True,
        devos_n_points=4,
        devos_max_offset_px=8.0,
        use_iter_corr_2pass=True,
        iter_corr_dim=32,
        iter_corr_radius=2,
        dec_dim=32,
        stem_c2=16,
        stem_c4=32,
        kernel_hidden_dim=16,
        num_blocks=4,
        film_hidden_dim=16,
        is_debug=True,
        min_matrix_dim=32,
    ),
    "debug_corrgdn2_3to1_asym_mfbank_ps4x": dict(
        family="corr_gdn2_v3",
        d_model=64,
        n_layers=4,
        d_ff=128,
        mlp_type="relu2",
        head_dim=32,
        layer_pattern=("H", "G", "G", "A"),
        film_mode="none",
        spatial_temporal_mode="2d_plus_1d_bidir",
        kernel_groups=8,
        short_conv_mode="separable",
        use_3d_rope=True,
        temporal_rope=False,
        rope_mode="2d_spatial",
        fov_norm_rope=True,
        num_registers=4,
        delta_num_anchors=4,
        corr_feat_dim=32,
        corr_out_dim=32,
        corr_mid_dim=32,
        corr_mid_out_dim=32,
        corr_radius=2,
        corr_mid_requery=True,
        corr_mid_adj=True,
        corr_bidir_adj=False,
        corr_dustbin=True,
        corr_dual_softmax_cycle=True,
        use_value_resid=True,
        use_s8_anchor_corr=False,
        use_dual_path_s4=True,
        use_s2_convex_up=False,
        use_sobel_boundary=False,
        use_s8_aux=False,
        use_mf_bank=True,
        mf_bank_dim=32,
        use_motion_gate=True,
        use_cutie_drm=False,
        use_pointrend=False,
        use_roi_refiner=False,
        stem_norm="gn",
        asym_kv_pool=True,
        asym_kv_min_hw=0,
        use_m3=False,
        two_tap_decoder=True,
        use_pixelshuffle_4x=True,
        dec_dim=32,
        stem_c2=16,
        stem_c4=32,
        kernel_hidden_dim=16,
        num_blocks=4,
        film_hidden_dim=16,
        is_debug=True,
        min_matrix_dim=32,
    ),
    "debug_corrgdn2_3to1_asym_mfbank_ps4x_ic2": dict(
        family="corr_gdn2_v3",
        d_model=64,
        n_layers=4,
        d_ff=128,
        mlp_type="relu2",
        head_dim=32,
        layer_pattern=("H", "G", "G", "A"),
        film_mode="none",
        spatial_temporal_mode="2d_plus_1d_bidir",
        kernel_groups=8,
        short_conv_mode="separable",
        use_3d_rope=True,
        temporal_rope=False,
        rope_mode="2d_spatial",
        fov_norm_rope=True,
        num_registers=4,
        delta_num_anchors=4,
        corr_feat_dim=32,
        corr_out_dim=32,
        corr_mid_dim=32,
        corr_mid_out_dim=32,
        corr_radius=2,
        corr_mid_requery=True,
        corr_mid_adj=True,
        corr_bidir_adj=False,
        corr_dustbin=True,
        corr_dual_softmax_cycle=True,
        use_value_resid=True,
        use_s8_anchor_corr=False,
        use_dual_path_s4=True,
        use_s2_convex_up=False,
        use_sobel_boundary=False,
        use_s8_aux=False,
        use_mf_bank=True,
        mf_bank_dim=32,
        use_motion_gate=True,
        use_cutie_drm=False,
        use_pointrend=False,
        use_roi_refiner=False,
        stem_norm="gn",
        asym_kv_pool=True,
        asym_kv_min_hw=0,
        use_m3=False,
        two_tap_decoder=True,
        use_pixelshuffle_4x=True,
        use_devos_skip=True,
        devos_n_points=4,
        devos_max_offset_px=8.0,
        use_iter_corr_2pass=True,
        iter_corr_dim=32,
        iter_corr_radius=2,
        dec_dim=32,
        stem_c2=16,
        stem_c4=32,
        kernel_hidden_dim=16,
        num_blocks=4,
        film_hidden_dim=16,
        is_debug=True,
        min_matrix_dim=32,
    ),
    "debug_corrgdn2_2h2g4a_asym_mfbank_ps4x": dict(
        family="corr_gdn2_v3",
        d_model=64,
        n_layers=4,
        d_ff=128,
        mlp_type="relu2",
        head_dim=32,
        layer_pattern=("H", "G", "A", "A"),
        film_mode="none",
        spatial_temporal_mode="2d_plus_1d_bidir",
        kernel_groups=8,
        short_conv_mode="separable",
        use_3d_rope=True,
        temporal_rope=False,
        rope_mode="2d_spatial",
        fov_norm_rope=True,
        num_registers=4,
        delta_num_anchors=4,
        corr_feat_dim=32,
        corr_out_dim=32,
        corr_mid_dim=32,
        corr_mid_out_dim=32,
        corr_radius=2,
        corr_mid_requery=True,
        corr_mid_adj=True,
        corr_bidir_adj=False,
        corr_dustbin=True,
        corr_dual_softmax_cycle=True,
        use_value_resid=True,
        use_s8_anchor_corr=False,
        use_dual_path_s4=True,
        use_s2_convex_up=False,
        use_sobel_boundary=False,
        use_s8_aux=False,
        use_mf_bank=True,
        mf_bank_dim=32,
        use_motion_gate=True,
        use_cutie_drm=False,
        use_pointrend=False,
        use_roi_refiner=False,
        stem_norm="gn",
        asym_kv_pool=True,
        asym_kv_min_hw=0,
        use_m3=False,
        two_tap_decoder=True,
        use_pixelshuffle_4x=True,
        dec_dim=32,
        stem_c2=16,
        stem_c4=32,
        kernel_hidden_dim=16,
        num_blocks=4,
        film_hidden_dim=16,
        is_debug=True,
        min_matrix_dim=32,
    ),
    "debug_corrgdn2_2h2g4a_asym_mfbank_ps4x_ic2": dict(
        family="corr_gdn2_v3",
        d_model=64,
        n_layers=4,
        d_ff=128,
        mlp_type="relu2",
        head_dim=32,
        layer_pattern=("H", "G", "A", "A"),
        film_mode="none",
        spatial_temporal_mode="2d_plus_1d_bidir",
        kernel_groups=8,
        short_conv_mode="separable",
        use_3d_rope=True,
        temporal_rope=False,
        rope_mode="2d_spatial",
        fov_norm_rope=True,
        num_registers=4,
        delta_num_anchors=4,
        corr_feat_dim=32,
        corr_out_dim=32,
        corr_mid_dim=32,
        corr_mid_out_dim=32,
        corr_radius=2,
        corr_mid_requery=True,
        corr_mid_adj=True,
        corr_bidir_adj=False,
        corr_dustbin=True,
        corr_dual_softmax_cycle=True,
        use_value_resid=True,
        use_s8_anchor_corr=False,
        use_dual_path_s4=True,
        use_s2_convex_up=False,
        use_sobel_boundary=False,
        use_s8_aux=False,
        use_mf_bank=True,
        mf_bank_dim=32,
        use_motion_gate=True,
        use_cutie_drm=False,
        use_pointrend=False,
        use_roi_refiner=False,
        stem_norm="gn",
        asym_kv_pool=True,
        asym_kv_min_hw=0,
        use_m3=False,
        two_tap_decoder=True,
        use_pixelshuffle_4x=True,
        use_devos_skip=True,
        devos_n_points=4,
        devos_max_offset_px=8.0,
        use_iter_corr_2pass=True,
        iter_corr_dim=32,
        iter_corr_radius=2,
        dec_dim=32,
        stem_c2=16,
        stem_c4=32,
        kernel_hidden_dim=16,
        num_blocks=4,
        film_hidden_dim=16,
        is_debug=True,
        min_matrix_dim=32,
    ),
    "debug_corrgdn2_2h2g4a_asym_ptrbank_ps4x": dict(
        family="corr_gdn2_v3",
        d_model=64,
        n_layers=4,
        d_ff=128,
        mlp_type="relu2",
        head_dim=32,
        layer_pattern=("H", "G", "A", "A"),
        film_mode="none",
        spatial_temporal_mode="2d_plus_1d_bidir",
        kernel_groups=8,
        short_conv_mode="separable",
        use_3d_rope=True,
        temporal_rope=False,
        rope_mode="2d_spatial",
        fov_norm_rope=True,
        num_registers=4,
        delta_num_anchors=4,
        corr_feat_dim=32,
        corr_out_dim=32,
        corr_mid_dim=32,
        corr_mid_out_dim=32,
        corr_radius=2,
        corr_mid_requery=True,
        corr_mid_adj=True,
        corr_bidir_adj=False,
        corr_dustbin=True,
        corr_dual_softmax_cycle=True,
        use_value_resid=True,
        use_s8_anchor_corr=False,
        use_dual_path_s4=True,
        use_s2_convex_up=False,
        use_sobel_boundary=False,
        use_s8_aux=False,
        use_mf_bank=True,
        mf_bank_dim=32,
        use_ptr_dist_bank=True,
        ptr_dist_k_fg=4,
        ptr_dist_k_neg=4,
        use_motion_gate=True,
        use_cutie_drm=False,
        use_pointrend=False,
        use_roi_refiner=False,
        stem_norm="gn",
        asym_kv_pool=True,
        asym_kv_min_hw=0,
        use_m3=False,
        two_tap_decoder=True,
        use_pixelshuffle_4x=True,
        dec_dim=32,
        stem_c2=16,
        stem_c4=32,
        kernel_hidden_dim=16,
        num_blocks=4,
        film_hidden_dim=16,
        is_debug=True,
        min_matrix_dim=32,
    ),
    "debug_corrgdn2_2h0g6a_asym_mfbank_ps4x": dict(
        family="corr_gdn2_v3",
        d_model=64,
        n_layers=4,
        d_ff=128,
        mlp_type="relu2",
        head_dim=32,
        layer_pattern=("H", "A", "A", "A"),
        film_mode="none",
        spatial_temporal_mode="2d_plus_1d_bidir",
        kernel_groups=8,
        short_conv_mode="separable",
        use_3d_rope=True,
        temporal_rope=False,
        rope_mode="2d_spatial",
        fov_norm_rope=True,
        num_registers=4,
        delta_num_anchors=4,
        corr_feat_dim=32,
        corr_out_dim=32,
        corr_mid_dim=32,
        corr_mid_out_dim=32,
        corr_radius=2,
        corr_mid_requery=True,
        corr_mid_adj=True,
        corr_bidir_adj=False,
        corr_dustbin=True,
        corr_dual_softmax_cycle=True,
        use_value_resid=True,
        use_s8_anchor_corr=False,
        use_dual_path_s4=True,
        use_s2_convex_up=False,
        use_sobel_boundary=False,
        use_s8_aux=False,
        use_mf_bank=True,
        mf_bank_dim=32,
        use_motion_gate=True,
        use_cutie_drm=False,
        use_pointrend=False,
        use_roi_refiner=False,
        stem_norm="gn",
        asym_kv_pool=True,
        asym_kv_min_hw=0,
        use_m3=False,
        two_tap_decoder=True,
        use_pixelshuffle_4x=True,
        dec_dim=32,
        stem_c2=16,
        stem_c4=32,
        kernel_hidden_dim=16,
        num_blocks=4,
        film_hidden_dim=16,
        is_debug=True,
        min_matrix_dim=32,
    ),
    "debug_corryaad_2h2y4a_asym_mfbank_ps4x": dict(
        family="corr_gdn2_v3",
        d_model=64,
        n_layers=4,
        d_ff=128,
        mlp_type="relu2",
        head_dim=32,
        layer_pattern=("H", "Y", "A", "A"),
        yaad_heads=1,
        yaad_ns_steps=3,
        yaad_huber_mode="pseudo",
        film_mode="none",
        spatial_temporal_mode="2d_plus_1d_bidir",
        kernel_groups=8,
        short_conv_mode="separable",
        use_3d_rope=True,
        temporal_rope=False,
        rope_mode="2d_spatial",
        fov_norm_rope=True,
        num_registers=4,
        delta_num_anchors=4,
        corr_feat_dim=32,
        corr_out_dim=32,
        corr_mid_dim=32,
        corr_mid_out_dim=32,
        corr_radius=2,
        corr_mid_requery=True,
        corr_mid_adj=True,
        corr_bidir_adj=False,
        corr_dustbin=True,
        corr_dual_softmax_cycle=True,
        use_value_resid=True,
        use_s8_anchor_corr=False,
        use_dual_path_s4=True,
        use_s2_convex_up=False,
        use_sobel_boundary=False,
        use_s8_aux=False,
        use_mf_bank=True,
        mf_bank_dim=32,
        use_motion_gate=True,
        use_cutie_drm=False,
        use_pointrend=False,
        use_roi_refiner=False,
        stem_norm="gn",
        asym_kv_pool=True,
        asym_kv_min_hw=0,
        use_m3=False,
        two_tap_decoder=True,
        use_pixelshuffle_4x=True,
        dec_dim=32,
        stem_c2=16,
        stem_c4=32,
        kernel_hidden_dim=16,
        num_blocks=4,
        film_hidden_dim=16,
        is_debug=True,
        min_matrix_dim=32,
    ),
    "debug_corrgdn2_l12_1536_asym_mfbank_ps4x": dict(
        family="corr_gdn2_v3",
        d_model=64,
        n_layers=12,
        d_ff=128,
        mlp_type="relu2",
        head_dim=32,
        layer_pattern=("H", "G", "A", "A", "H", "G", "A", "A", "H", "G", "A", "A"),
        film_mode="none",
        spatial_temporal_mode="2d_plus_1d_bidir",
        kernel_groups=8,
        short_conv_mode="separable",
        use_3d_rope=True,
        temporal_rope=False,
        rope_mode="2d_spatial",
        fov_norm_rope=True,
        num_registers=4,
        delta_num_anchors=4,
        corr_feat_dim=32,
        corr_out_dim=32,
        corr_mid_dim=32,
        corr_mid_out_dim=32,
        corr_radius=2,
        corr_mid_requery=True,
        corr_mid_adj=True,
        corr_bidir_adj=False,
        corr_dustbin=True,
        corr_dual_softmax_cycle=True,
        use_value_resid=True,
        use_s8_anchor_corr=False,
        use_dual_path_s4=True,
        use_s2_convex_up=False,
        use_sobel_boundary=False,
        use_s8_aux=False,
        use_mf_bank=True,
        mf_bank_dim=32,
        use_motion_gate=True,
        use_cutie_drm=False,
        use_pointrend=False,
        use_roi_refiner=False,
        stem_norm="gn",
        asym_kv_pool=True,
        asym_kv_min_hw=0,
        use_m3=False,
        two_tap_decoder=True,
        use_pixelshuffle_4x=True,
        dec_dim=32,
        stem_c2=16,
        stem_c4=32,
        kernel_hidden_dim=16,
        num_blocks=4,
        film_hidden_dim=16,
        is_debug=True,
        min_matrix_dim=32,
    ),
    "debug_corrgdn2_2h2g4a_asym_mfbank_2tap": dict(
        family="corr_gdn2_v3",
        d_model=64,
        n_layers=4,
        d_ff=128,
        mlp_type="relu2",
        head_dim=32,
        layer_pattern=("H", "G", "A", "A"),
        film_mode="none",
        spatial_temporal_mode="2d_plus_1d_bidir",
        kernel_groups=8,
        short_conv_mode="separable",
        use_3d_rope=True,
        temporal_rope=False,
        rope_mode="2d_spatial",
        fov_norm_rope=True,
        num_registers=4,
        delta_num_anchors=4,
        corr_feat_dim=32,
        corr_out_dim=32,
        corr_mid_dim=32,
        corr_mid_out_dim=32,
        corr_radius=2,
        corr_mid_requery=True,
        corr_mid_adj=True,
        corr_bidir_adj=False,
        corr_dustbin=True,
        corr_dual_softmax_cycle=True,
        use_value_resid=True,
        use_s8_anchor_corr=False,
        use_dual_path_s4=True,
        use_s2_convex_up=True,
        use_sobel_boundary=True,
        use_s8_aux=False,
        use_mf_bank=True,
        mf_bank_dim=32,
        use_motion_gate=True,
        use_cutie_drm=False,
        use_pointrend=False,
        use_roi_refiner=False,
        stem_norm="gn",
        asym_kv_pool=True,
        asym_kv_min_hw=0,
        use_m3=False,
        two_tap_decoder=True,
        use_pixelshuffle_4x=False,
        dec_dim=32,
        stem_c2=16,
        stem_c4=32,
        kernel_hidden_dim=16,
        num_blocks=4,
        film_hidden_dim=16,
        is_debug=True,
        min_matrix_dim=32,
    ),
    "debug_corrgdn2_2h2g4a_asym_mfbank_2tap_ic2": dict(
        family="corr_gdn2_v3",
        d_model=64,
        n_layers=4,
        d_ff=128,
        mlp_type="relu2",
        head_dim=32,
        layer_pattern=("H", "G", "A", "A"),
        film_mode="none",
        spatial_temporal_mode="2d_plus_1d_bidir",
        kernel_groups=8,
        short_conv_mode="separable",
        use_3d_rope=True,
        temporal_rope=False,
        rope_mode="2d_spatial",
        fov_norm_rope=True,
        num_registers=4,
        delta_num_anchors=4,
        corr_feat_dim=32,
        corr_out_dim=32,
        corr_mid_dim=32,
        corr_mid_out_dim=32,
        corr_radius=2,
        corr_mid_requery=True,
        corr_mid_adj=True,
        corr_bidir_adj=False,
        corr_dustbin=True,
        corr_dual_softmax_cycle=True,
        use_value_resid=True,
        use_s8_anchor_corr=False,
        use_dual_path_s4=True,
        use_s2_convex_up=True,
        use_sobel_boundary=True,
        use_s8_aux=False,
        use_mf_bank=True,
        mf_bank_dim=32,
        use_motion_gate=True,
        use_cutie_drm=False,
        use_pointrend=False,
        use_roi_refiner=False,
        stem_norm="gn",
        asym_kv_pool=True,
        asym_kv_min_hw=0,
        use_m3=False,
        two_tap_decoder=True,
        use_pixelshuffle_4x=False,
        use_devos_skip=True,
        devos_n_points=4,
        devos_max_offset_px=8.0,
        use_iter_corr_2pass=True,
        iter_corr_dim=32,
        iter_corr_radius=2,
        dec_dim=32,
        stem_c2=16,
        stem_c4=32,
        kernel_hidden_dim=16,
        num_blocks=4,
        film_hidden_dim=16,
        is_debug=True,
        min_matrix_dim=32,
    ),
    "debug_corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2": dict(
        family="corr_gdn2_v3",
        d_model=64,
        n_layers=4,
        d_ff=128,
        mlp_type="relu2",
        head_dim=32,
        layer_pattern=("H", "G", "A", "A"),
        film_mode="none",
        spatial_temporal_mode="2d_plus_1d_bidir",
        kernel_groups=8,
        short_conv_mode="separable",
        use_3d_rope=True,
        temporal_rope=False,
        rope_mode="2d_spatial",
        fov_norm_rope=True,
        num_registers=4,
        delta_num_anchors=4,
        corr_feat_dim=32,
        corr_out_dim=32,
        corr_mid_dim=32,
        corr_mid_out_dim=32,
        corr_radius=2,
        corr_mid_requery=True,
        corr_mid_adj=True,
        corr_bidir_adj=False,
        corr_dustbin=True,
        corr_dual_softmax_cycle=True,
        use_value_resid=True,
        use_s8_anchor_corr=False,
        use_dual_path_s4=True,
        use_s2_convex_up=True,
        use_sobel_boundary=True,
        use_s8_aux=False,
        use_mf_bank=True,
        mf_bank_dim=32,
        use_motion_gate=True,
        use_cutie_drm=False,
        use_pointrend=False,
        use_roi_refiner=False,
        stem_norm="gn",
        asym_kv_pool=True,
        asym_kv_min_hw=0,
        use_m3=False,
        two_tap_decoder=True,
        use_pixelshuffle_4x=False,
        use_fast_2tap_v2=True,
        dec_dim=32,
        stem_c2=16,
        stem_c4=32,
        kernel_hidden_dim=16,
        num_blocks=4,
        film_hidden_dim=16,
        is_debug=True,
        min_matrix_dim=32,
    ),
    "debug_corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_slimb": dict(
        family="corr_gdn2_v3",
        d_model=64,
        n_layers=4,
        d_ff=128,
        mlp_type="relu2",
        head_dim=32,
        layer_pattern=("H", "G", "A", "A"),
        film_mode="none",
        spatial_temporal_mode="2d_plus_1d_bidir",
        kernel_groups=8,
        short_conv_mode="separable",
        use_3d_rope=True,
        temporal_rope=False,
        rope_mode="2d_spatial",
        fov_norm_rope=True,
        num_registers=4,
        delta_num_anchors=4,
        corr_feat_dim=32,
        corr_out_dim=32,
        corr_mid_dim=32,
        corr_mid_out_dim=32,
        corr_radius=2,
        corr_mid_requery=True,
        corr_mid_adj=True,
        corr_bidir_adj=False,
        corr_dustbin=True,
        corr_dual_softmax_cycle=True,
        use_value_resid=True,
        use_s8_anchor_corr=False,
        use_dual_path_s4=True,
        use_s2_convex_up=True,
        use_sobel_boundary=True,
        use_s8_aux=False,
        use_mf_bank=True,
        mf_bank_dim=32,
        use_motion_gate=True,
        use_cutie_drm=False,
        use_pointrend=False,
        use_roi_refiner=False,
        stem_norm="gn",
        asym_kv_pool=True,
        asym_kv_min_hw=0,
        use_m3=False,
        two_tap_decoder=True,
        use_pixelshuffle_4x=False,
        use_fast_2tap_v2=True,
        fast_2tap_slim_s2=True,
        fast_2tap_d2=16,
        dec_dim=32,
        stem_c2=16,
        stem_c4=32,
        kernel_hidden_dim=16,
        num_blocks=4,
        film_hidden_dim=16,
        is_debug=True,
        min_matrix_dim=32,
    ),
    "debug_corrgdn2_2h2g4a_asym_mfbank_fast2tap_ic2": dict(
        family="corr_gdn2_v3",
        d_model=64,
        n_layers=4,
        d_ff=128,
        mlp_type="relu2",
        head_dim=32,
        layer_pattern=("H", "G", "A", "A"),
        film_mode="none",
        spatial_temporal_mode="2d_plus_1d_bidir",
        kernel_groups=8,
        short_conv_mode="separable",
        use_3d_rope=True,
        temporal_rope=False,
        rope_mode="2d_spatial",
        fov_norm_rope=True,
        num_registers=4,
        delta_num_anchors=4,
        corr_feat_dim=32,
        corr_out_dim=32,
        corr_mid_dim=32,
        corr_mid_out_dim=32,
        corr_radius=2,
        corr_mid_requery=True,
        corr_mid_adj=True,
        corr_bidir_adj=False,
        corr_dustbin=True,
        corr_dual_softmax_cycle=True,
        use_value_resid=True,
        use_s8_anchor_corr=False,
        use_dual_path_s4=True,
        use_s2_convex_up=True,
        use_sobel_boundary=True,
        use_s8_aux=False,
        use_mf_bank=True,
        mf_bank_dim=32,
        use_motion_gate=True,
        use_cutie_drm=False,
        use_pointrend=False,
        use_roi_refiner=False,
        stem_norm="gn",
        asym_kv_pool=True,
        asym_kv_min_hw=0,
        use_m3=False,
        two_tap_decoder=True,
        use_pixelshuffle_4x=False,
        use_devos_skip=True,
        devos_n_points=4,
        devos_max_offset_px=8.0,
        use_iter_corr_2pass=True,
        iter_corr_dim=32,
        iter_corr_radius=2,
        use_fast_2tap_v2=True,
        use_fast_ic2=True,
        dec_dim=32,
        stem_c2=16,
        stem_c4=32,
        kernel_hidden_dim=16,
        num_blocks=4,
        film_hidden_dim=16,
        is_debug=True,
        min_matrix_dim=32,
    ),
    "debug_corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_hr64_asymtopk": dict(
        family="corr_gdn2_v3",
        d_model=64,
        n_layers=4,
        d_ff=128,
        mlp_type="relu2",
        head_dim=32,
        layer_pattern=("H", "G", "A", "A"),
        film_mode="none",
        spatial_temporal_mode="2d_plus_1d_bidir",
        kernel_groups=8,
        short_conv_mode="separable",
        use_3d_rope=True,
        temporal_rope=False,
        rope_mode="2d_spatial",
        fov_norm_rope=True,
        num_registers=4,
        delta_num_anchors=4,
        corr_feat_dim=32,
        corr_out_dim=32,
        corr_mid_dim=32,
        corr_mid_out_dim=32,
        corr_radius=2,
        corr_mid_requery=True,
        corr_mid_adj=True,
        corr_bidir_adj=False,
        corr_dustbin=True,
        corr_dual_softmax_cycle=True,
        use_value_resid=True,
        use_s8_anchor_corr=False,
        use_dual_path_s4=True,
        use_s2_convex_up=True,
        use_sobel_boundary=True,
        use_s8_aux=False,
        use_mf_bank=True,
        mf_bank_dim=32,
        use_motion_gate=True,
        use_cutie_drm=False,
        use_pointrend=False,
        use_roi_refiner=False,
        stem_norm="gn",
        asym_kv_pool=True,
        asym_kv_min_hw=0,
        use_m3=False,
        two_tap_decoder=True,
        use_pixelshuffle_4x=False,
        use_fast_2tap_v2=True,
        use_hr64_ridgelda=True,
        hr64_lda_dim=16,
        asym_kv_topk_k=16,
        use_occ_head_v2=True,
        dec_dim=32,
        stem_c2=16,
        stem_c4=32,
        kernel_hidden_dim=16,
        num_blocks=4,
        film_hidden_dim=16,
        is_debug=True,
        min_matrix_dim=32,
    ),
    "debug_corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_gdnfreeze_q8": dict(
        family="corr_gdn2_v3",
        d_model=64,
        n_layers=4,
        d_ff=128,
        mlp_type="relu2",
        head_dim=32,
        layer_pattern=("H", "G", "G", "A"),
        film_mode="none",
        spatial_temporal_mode="2d_plus_1d_bidir",
        kernel_groups=8,
        short_conv_mode="separable",
        use_3d_rope=True,
        temporal_rope=False,
        rope_mode="2d_spatial",
        fov_norm_rope=True,
        num_registers=4,
        delta_num_anchors=4,
        corr_feat_dim=32,
        corr_out_dim=32,
        corr_mid_dim=32,
        corr_mid_out_dim=32,
        corr_radius=2,
        corr_mid_requery=True,
        corr_mid_adj=True,
        corr_bidir_adj=False,
        corr_dustbin=True,
        corr_dual_softmax_cycle=True,
        use_value_resid=True,
        use_s8_anchor_corr=False,
        use_dual_path_s4=True,
        use_s2_convex_up=True,
        use_sobel_boundary=True,
        use_s8_aux=False,
        use_mf_bank=True,
        mf_bank_dim=32,
        use_motion_gate=True,
        use_cutie_drm=False,
        use_pointrend=False,
        use_roi_refiner=False,
        stem_norm="gn",
        asym_kv_pool=True,
        asym_kv_min_hw=0,
        use_m3=False,
        two_tap_decoder=True,
        use_pixelshuffle_4x=False,
        use_fast_2tap_v2=True,
        use_obj_dist_q8=True,
        obj_dist_q8_dim=32,
        use_gdn2_occ_freeze=True,
        use_adaptive_motion_gate=True,
        use_occ_head_v2=True,
        dec_dim=32,
        stem_c2=16,
        stem_c4=32,
        kernel_hidden_dim=16,
        num_blocks=4,
        film_hidden_dim=16,
        is_debug=True,
        min_matrix_dim=32,
    ),
    "debug_corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_s8win2": dict(
        family="corr_gdn2_v3",
        d_model=64,
        n_layers=4,
        d_ff=128,
        mlp_type="relu2",
        head_dim=32,
        layer_pattern=("H", "G", "A", "A"),
        film_mode="none",
        spatial_temporal_mode="2d_plus_1d_bidir",
        kernel_groups=8,
        short_conv_mode="separable",
        use_3d_rope=True,
        temporal_rope=False,
        rope_mode="2d_spatial",
        fov_norm_rope=True,
        num_registers=4,
        delta_num_anchors=4,
        corr_feat_dim=32,
        corr_out_dim=32,
        corr_mid_dim=32,
        corr_mid_out_dim=32,
        corr_radius=2,
        corr_mid_requery=True,
        corr_mid_adj=True,
        corr_bidir_adj=False,
        corr_dustbin=True,
        corr_dual_softmax_cycle=True,
        use_value_resid=True,
        use_s8_anchor_corr=False,
        use_dual_path_s4=True,
        use_s2_convex_up=True,
        use_sobel_boundary=True,
        use_s8_aux=False,
        use_mf_bank=True,
        mf_bank_dim=32,
        use_motion_gate=True,
        use_cutie_drm=False,
        use_pointrend=False,
        use_roi_refiner=False,
        stem_norm="gn",
        asym_kv_pool=True,
        asym_kv_min_hw=0,
        use_m3=False,
        two_tap_decoder=True,
        use_pixelshuffle_4x=False,
        use_fast_2tap_v2=True,
        use_s8_win_fusion=True,
        s8_win_dim=32,
        use_ring_proto=True,
        dec_dim=32,
        stem_c2=16,
        stem_c4=32,
        kernel_hidden_dim=16,
        num_blocks=4,
        film_hidden_dim=16,
        is_debug=True,
        min_matrix_dim=32,
    ),
    "debug_corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_chimera": dict(
        family="corr_gdn2_v3",
        d_model=64,
        n_layers=4,
        d_ff=128,
        mlp_type="relu2",
        head_dim=32,
        layer_pattern=("H", "G", "G", "A"),
        film_mode="none",
        spatial_temporal_mode="2d_plus_1d_bidir",
        kernel_groups=8,
        short_conv_mode="separable",
        use_3d_rope=True,
        temporal_rope=False,
        rope_mode="2d_spatial",
        fov_norm_rope=True,
        num_registers=4,
        delta_num_anchors=4,
        corr_feat_dim=32,
        corr_out_dim=32,
        corr_mid_dim=32,
        corr_mid_out_dim=32,
        corr_radius=2,
        corr_mid_requery=True,
        corr_mid_adj=True,
        corr_bidir_adj=False,
        corr_dustbin=True,
        corr_dual_softmax_cycle=True,
        use_value_resid=True,
        use_s8_anchor_corr=False,
        use_dual_path_s4=True,
        use_s2_convex_up=True,
        use_sobel_boundary=True,
        use_s8_aux=False,
        use_mf_bank=True,
        mf_bank_dim=32,
        use_motion_gate=True,
        use_cutie_drm=False,
        use_pointrend=False,
        use_roi_refiner=False,
        stem_norm="gn",
        asym_kv_pool=True,
        asym_kv_min_hw=0,
        use_m3=False,
        two_tap_decoder=True,
        use_pixelshuffle_4x=False,
        use_devos_skip=True,
        devos_n_points=4,
        devos_max_offset_px=8.0,
        use_iter_corr_2pass=True,
        iter_corr_dim=32,
        iter_corr_radius=2,
        use_fast_2tap_v2=True,
        use_fast_ic2=True,
        use_hr64_ridgelda=True,
        hr64_lda_dim=16,
        asym_kv_topk_k=16,
        use_obj_dist_q8=True,
        obj_dist_q8_dim=32,
        use_gdn2_occ_freeze=True,
        use_adaptive_motion_gate=True,
        use_s8_win_fusion=True,
        s8_win_dim=32,
        use_ring_proto=True,
        use_occ_head_v2=True,
        dec_dim=32,
        stem_c2=16,
        stem_c4=32,
        kernel_hidden_dim=16,
        num_blocks=4,
        film_hidden_dim=16,
        is_debug=True,
        min_matrix_dim=32,
    ),
    "debug_corrgdn2_2h2g4a_asym_mfbank_fast2tap_ic2_s8win2": dict(
        family="corr_gdn2_v3",
        d_model=64,
        n_layers=4,
        d_ff=128,
        mlp_type="relu2",
        head_dim=32,
        layer_pattern=("H", "G", "A", "A"),
        film_mode="none",
        spatial_temporal_mode="2d_plus_1d_bidir",
        kernel_groups=8,
        short_conv_mode="separable",
        use_3d_rope=True,
        temporal_rope=False,
        rope_mode="2d_spatial",
        fov_norm_rope=True,
        num_registers=4,
        delta_num_anchors=4,
        corr_feat_dim=32,
        corr_out_dim=32,
        corr_mid_dim=32,
        corr_mid_out_dim=32,
        corr_radius=2,
        corr_mid_requery=True,
        corr_mid_adj=True,
        corr_bidir_adj=False,
        corr_dustbin=True,
        corr_dual_softmax_cycle=True,
        use_value_resid=True,
        use_s8_anchor_corr=False,
        use_dual_path_s4=True,
        use_s2_convex_up=True,
        use_sobel_boundary=True,
        use_s8_aux=False,
        use_mf_bank=True,
        mf_bank_dim=32,
        use_motion_gate=True,
        use_cutie_drm=False,
        use_pointrend=False,
        use_roi_refiner=False,
        stem_norm="gn",
        asym_kv_pool=True,
        asym_kv_min_hw=0,
        use_m3=False,
        two_tap_decoder=True,
        use_pixelshuffle_4x=False,
        use_devos_skip=True,
        devos_n_points=4,
        devos_max_offset_px=8.0,
        use_iter_corr_2pass=True,
        iter_corr_dim=32,
        iter_corr_radius=2,
        use_fast_2tap_v2=True,
        use_fast_ic2=True,
        use_s8_win_fusion=True,
        s8_win_dim=32,
        use_ring_proto=True,
        dec_dim=32,
        stem_c2=16,
        stem_c4=32,
        kernel_hidden_dim=16,
        num_blocks=4,
        film_hidden_dim=16,
        is_debug=True,
        min_matrix_dim=32,
    ),
    "debug_corrgdn2_2h2g4a_asym_mfbank_fast2tap_ic2_q8_s8win2": dict(
        family="corr_gdn2_v3",
        d_model=64,
        n_layers=4,
        d_ff=128,
        mlp_type="relu2",
        head_dim=32,
        layer_pattern=("H", "G", "G", "A"),
        film_mode="none",
        spatial_temporal_mode="2d_plus_1d_bidir",
        kernel_groups=8,
        short_conv_mode="separable",
        use_3d_rope=True,
        temporal_rope=False,
        rope_mode="2d_spatial",
        fov_norm_rope=True,
        num_registers=4,
        delta_num_anchors=4,
        corr_feat_dim=32,
        corr_out_dim=32,
        corr_mid_dim=32,
        corr_mid_out_dim=32,
        corr_radius=2,
        corr_mid_requery=True,
        corr_mid_adj=True,
        corr_bidir_adj=False,
        corr_dustbin=True,
        corr_dual_softmax_cycle=True,
        use_value_resid=True,
        use_s8_anchor_corr=False,
        use_dual_path_s4=True,
        use_s2_convex_up=True,
        use_sobel_boundary=True,
        use_s8_aux=False,
        use_mf_bank=True,
        mf_bank_dim=32,
        use_motion_gate=True,
        use_cutie_drm=False,
        use_pointrend=False,
        use_roi_refiner=False,
        stem_norm="gn",
        asym_kv_pool=True,
        asym_kv_min_hw=0,
        use_m3=False,
        two_tap_decoder=True,
        use_pixelshuffle_4x=False,
        use_devos_skip=True,
        devos_n_points=4,
        devos_max_offset_px=8.0,
        use_iter_corr_2pass=True,
        iter_corr_dim=32,
        iter_corr_radius=2,
        use_fast_2tap_v2=True,
        use_fast_ic2=True,
        use_obj_dist_q8=True,
        obj_dist_q8_dim=32,
        obj_dist_q8_mode="triton_v2",
        use_gdn2_occ_freeze=True,
        use_adaptive_motion_gate=True,
        use_s8_win_fusion=True,
        s8_win_dim=32,
        use_ring_proto=True,
        use_occ_head_v2=True,
        dec_dim=32,
        stem_c2=16,
        stem_c4=32,
        kernel_hidden_dim=16,
        num_blocks=4,
        film_hidden_dim=16,
        is_debug=True,
        min_matrix_dim=32,
    ),
    "debug_corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_mo_idbank_k3": dict(
        family="corr_gdn2_v3",
        d_model=64,
        n_layers=4,
        d_ff=128,
        mlp_type="relu2",
        head_dim=32,
        layer_pattern=("H", "G", "G", "A"),
        film_mode="none",
        spatial_temporal_mode="2d_plus_1d_bidir",
        kernel_groups=8,
        short_conv_mode="separable",
        use_3d_rope=True,
        temporal_rope=False,
        rope_mode="2d_spatial",
        fov_norm_rope=True,
        num_registers=4,
        delta_num_anchors=4,
        corr_feat_dim=32,
        corr_out_dim=32,
        corr_mid_dim=32,
        corr_mid_out_dim=32,
        corr_radius=2,
        corr_mid_requery=True,
        corr_mid_adj=True,
        corr_bidir_adj=False,
        corr_dustbin=True,
        corr_dual_softmax_cycle=True,
        use_value_resid=True,
        use_s8_anchor_corr=False,
        use_dual_path_s4=True,
        use_s2_convex_up=True,
        use_sobel_boundary=True,
        use_s8_aux=False,
        use_mf_bank=True,
        mf_bank_dim=32,
        use_motion_gate=True,
        use_cutie_drm=False,
        use_pointrend=False,
        use_roi_refiner=False,
        stem_norm="gn",
        asym_kv_pool=True,
        asym_kv_min_hw=0,
        use_m3=False,
        two_tap_decoder=True,
        use_pixelshuffle_4x=False,
        use_devos_skip=False,
        use_iter_corr_2pass=False,
        use_fast_2tap_v2=True,
        use_multi_obj_idbank=True,
        multi_obj_k_bank=4,
        multi_obj_k_train=3,
        multi_obj_dec_dim=32,
        dec_dim=32,
        stem_c2=16,
        stem_c4=32,
        kernel_hidden_dim=16,
        num_blocks=4,
        film_hidden_dim=16,
        is_debug=True,
        min_matrix_dim=32,
    ),
    "debug_corrgdn2_2h2g4a_asym_mfbank_fast2tap_ic2_mo_idbank_k3": dict(
        family="corr_gdn2_v3",
        d_model=64,
        n_layers=4,
        d_ff=128,
        mlp_type="relu2",
        head_dim=32,
        layer_pattern=("H", "G", "G", "A"),
        film_mode="none",
        spatial_temporal_mode="2d_plus_1d_bidir",
        kernel_groups=8,
        short_conv_mode="separable",
        use_3d_rope=True,
        temporal_rope=False,
        rope_mode="2d_spatial",
        fov_norm_rope=True,
        num_registers=4,
        delta_num_anchors=4,
        corr_feat_dim=32,
        corr_out_dim=32,
        corr_mid_dim=32,
        corr_mid_out_dim=32,
        corr_radius=2,
        corr_mid_requery=True,
        corr_mid_adj=True,
        corr_bidir_adj=False,
        corr_dustbin=True,
        corr_dual_softmax_cycle=True,
        use_value_resid=True,
        use_s8_anchor_corr=False,
        use_dual_path_s4=True,
        use_s2_convex_up=True,
        use_sobel_boundary=True,
        use_s8_aux=False,
        use_mf_bank=True,
        mf_bank_dim=32,
        use_motion_gate=True,
        use_cutie_drm=False,
        use_pointrend=False,
        use_roi_refiner=False,
        stem_norm="gn",
        asym_kv_pool=True,
        asym_kv_min_hw=0,
        use_m3=False,
        two_tap_decoder=True,
        use_pixelshuffle_4x=False,
        use_devos_skip=False,
        use_iter_corr_2pass=True,
        iter_corr_dim=32,
        iter_corr_radius=2,
        use_fast_2tap_v2=True,
        use_fast_ic2=True,
        use_multi_obj_idbank=True,
        multi_obj_k_bank=4,
        multi_obj_k_train=3,
        multi_obj_dec_dim=32,
        dec_dim=32,
        stem_c2=16,
        stem_c4=32,
        kernel_hidden_dim=16,
        num_blocks=4,
        film_hidden_dim=16,
        is_debug=True,
        min_matrix_dim=32,
    ),
    "debug_corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_discmf_ptr_mq": dict(
        family="corr_gdn2_v3",
        d_model=64,
        n_layers=4,
        d_ff=128,
        mlp_type="relu2",
        head_dim=32,
        layer_pattern=("H", "G", "G", "A"),
        film_mode="none",
        spatial_temporal_mode="2d_plus_1d_bidir",
        kernel_groups=8,
        short_conv_mode="separable",
        use_3d_rope=True,
        temporal_rope=False,
        rope_mode="2d_spatial",
        fov_norm_rope=True,
        num_registers=4,
        delta_num_anchors=4,
        corr_feat_dim=32,
        corr_out_dim=32,
        corr_mid_dim=32,
        corr_mid_out_dim=32,
        corr_radius=2,
        corr_mid_requery=True,
        corr_mid_adj=True,
        corr_bidir_adj=False,
        corr_dustbin=True,
        corr_dual_softmax_cycle=True,
        use_value_resid=True,
        use_s8_anchor_corr=False,
        use_dual_path_s4=True,
        use_s2_convex_up=True,
        use_sobel_boundary=True,
        use_s8_aux=False,
        use_mf_bank=True,
        mf_bank_dim=32,
        use_motion_gate=True,
        use_cutie_drm=False,
        use_pointrend=False,
        use_roi_refiner=False,
        stem_norm="gn",
        asym_kv_pool=True,
        asym_kv_min_hw=0,
        use_m3=False,
        two_tap_decoder=True,
        use_pixelshuffle_4x=False,
        use_devos_skip=False,
        use_iter_corr_2pass=False,
        use_fast_2tap_v2=True,
        use_discmf_triton=True,
        discmf_dim=32,
        use_obj_ptr_bank=True,
        obj_ptr_recent=4,
        obj_ptr_long=4,
        obj_ptr_long_stride=2,
        use_mem_quality_head=True,
        mem_qual_write_thresh=0.35,
        use_gdn2_occ_freeze=True,
        use_adaptive_motion_gate=True,
        use_occ_head_v2=True,
        dec_dim=32,
        stem_c2=16,
        stem_c4=32,
        kernel_hidden_dim=16,
        num_blocks=4,
        film_hidden_dim=16,
        is_debug=True,
        min_matrix_dim=32,
    ),
    "debug_corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_s8recmem": dict(
        family="corr_gdn2_v3",
        d_model=64,
        n_layers=4,
        d_ff=128,
        mlp_type="relu2",
        head_dim=32,
        layer_pattern=("H", "G", "G", "A"),
        film_mode="none",
        spatial_temporal_mode="2d_plus_1d_bidir",
        kernel_groups=8,
        short_conv_mode="separable",
        use_3d_rope=True,
        temporal_rope=False,
        rope_mode="2d_spatial",
        fov_norm_rope=True,
        num_registers=4,
        delta_num_anchors=4,
        corr_feat_dim=32,
        corr_out_dim=32,
        corr_mid_dim=32,
        corr_mid_out_dim=32,
        corr_radius=2,
        corr_mid_requery=True,
        corr_mid_adj=True,
        corr_bidir_adj=False,
        corr_dustbin=True,
        corr_dual_softmax_cycle=True,
        use_value_resid=True,
        use_s8_anchor_corr=False,
        use_dual_path_s4=True,
        use_s2_convex_up=True,
        use_sobel_boundary=True,
        use_s8_aux=False,
        use_mf_bank=True,
        mf_bank_dim=32,
        use_motion_gate=True,
        use_cutie_drm=False,
        use_pointrend=False,
        use_roi_refiner=False,
        stem_norm="gn",
        asym_kv_pool=True,
        asym_kv_min_hw=0,
        use_m3=False,
        two_tap_decoder=True,
        use_pixelshuffle_4x=False,
        use_devos_skip=False,
        use_iter_corr_2pass=False,
        use_fast_2tap_v2=True,
        use_s8_recmem=True,
        s8_win_dim=32,
        s8_glm_heads=4,
        s8_glm_head_dim=16,
        use_ring_proto=False,
        dec_dim=32,
        stem_c2=16,
        stem_c4=32,
        kernel_hidden_dim=16,
        num_blocks=4,
        film_hidden_dim=16,
        is_debug=True,
        min_matrix_dim=32,
    ),
    "debug_corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_closedloop_fgkv": dict(
        family="corr_gdn2_v3",
        d_model=64,
        n_layers=4,
        d_ff=128,
        mlp_type="relu2",
        head_dim=32,
        layer_pattern=("H", "A", "G", "A"),
        film_mode="none",
        spatial_temporal_mode="2d_plus_1d_bidir",
        kernel_groups=8,
        short_conv_mode="separable",
        use_3d_rope=True,
        temporal_rope=False,
        rope_mode="2d_spatial",
        fov_norm_rope=True,
        num_registers=4,
        delta_num_anchors=4,
        corr_feat_dim=32,
        corr_out_dim=32,
        corr_mid_dim=32,
        corr_mid_out_dim=32,
        corr_radius=2,
        corr_mid_requery=True,
        corr_mid_adj=True,
        corr_bidir_adj=False,
        corr_dustbin=True,
        corr_dual_softmax_cycle=True,
        use_value_resid=True,
        use_s8_anchor_corr=False,
        use_dual_path_s4=True,
        use_s2_convex_up=True,
        use_sobel_boundary=True,
        use_s8_aux=False,
        use_mf_bank=True,
        mf_bank_dim=32,
        use_motion_gate=True,
        use_cutie_drm=False,
        use_pointrend=False,
        use_roi_refiner=False,
        stem_norm="gn",
        asym_kv_pool=True,
        asym_kv_min_hw=0,
        asym_kv_topk_k=16,
        asym_kv_v0_resid_mode="parent_gather",
        use_m3=False,
        two_tap_decoder=True,
        use_pixelshuffle_4x=False,
        use_devos_skip=False,
        use_iter_corr_2pass=False,
        use_fast_2tap_v2=True,
        use_trunk_mask_feedback=True,
        use_recycled_top2=True,
        recycled_top2_prob=0.5,
        dec_dim=32,
        stem_c2=16,
        stem_c4=32,
        kernel_hidden_dim=16,
        num_blocks=4,
        film_hidden_dim=16,
        is_debug=True,
        min_matrix_dim=32,
    ),
    "debug_corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_slimb_hprefp8": dict(
        family="corr_gdn2_v3",
        d_model=64,
        n_layers=4,
        d_ff=128,
        mlp_type="relu2",
        head_dim=32,
        layer_pattern=("H", "G", "G", "A"),
        film_mode="none",
        spatial_temporal_mode="2d_plus_1d_bidir",
        kernel_groups=8,
        short_conv_mode="separable",
        use_3d_rope=True,
        temporal_rope=False,
        rope_mode="2d_spatial",
        fov_norm_rope=True,
        num_registers=4,
        delta_num_anchors=4,
        corr_feat_dim=32,
        corr_out_dim=32,
        corr_mid_dim=32,
        corr_mid_out_dim=32,
        corr_radius=2,
        corr_mid_requery=True,
        corr_mid_adj=True,
        corr_bidir_adj=False,
        corr_dustbin=True,
        corr_dual_softmax_cycle=True,
        use_value_resid=True,
        use_s8_anchor_corr=False,
        use_dual_path_s4=True,
        use_s2_convex_up=True,
        use_sobel_boundary=True,
        use_s8_aux=False,
        use_mf_bank=True,
        mf_bank_dim=32,
        use_motion_gate=True,
        use_cutie_drm=False,
        use_pointrend=False,
        use_roi_refiner=False,
        stem_norm="gn",
        asym_kv_pool=True,
        asym_kv_min_hw=0,
        use_m3=False,
        two_tap_decoder=True,
        use_pixelshuffle_4x=False,
        use_devos_skip=False,
        use_iter_corr_2pass=False,
        use_fast_2tap_v2=True,
        fast_2tap_slim_s2=True,
        fast_2tap_d2=16,
        use_gluon_nvfp4_fwd=True,
        nvfp4_save_hpre_fp8=True,
        use_d3_l2_chunk_gn=False,
        dec_dim=32,
        stem_c2=16,
        stem_c4=32,
        kernel_hidden_dim=16,
        num_blocks=4,
        film_hidden_dim=16,
        is_debug=True,
        min_matrix_dim=32,
    ),
    "debug_corrgdn2_2h2g4a_asym_mfbank_g10_apex_k3": dict(
        family="corr_gdn2_v3",
        d_model=64,
        n_layers=4,
        d_ff=128,
        mlp_type="relu2",
        head_dim=32,
        layer_pattern=("H", "A", "G", "A"),
        film_mode="none",
        spatial_temporal_mode="2d_plus_1d_bidir",
        kernel_groups=8,
        short_conv_mode="separable",
        use_3d_rope=True,
        temporal_rope=False,
        rope_mode="2d_spatial",
        fov_norm_rope=True,
        num_registers=4,
        delta_num_anchors=4,
        corr_feat_dim=32,
        corr_out_dim=32,
        corr_mid_dim=32,
        corr_mid_out_dim=32,
        corr_radius=2,
        corr_mid_requery=True,
        corr_mid_adj=True,
        corr_bidir_adj=False,
        corr_dustbin=True,
        corr_dual_softmax_cycle=True,
        use_value_resid=True,
        use_s8_anchor_corr=False,
        use_dual_path_s4=True,
        use_s2_convex_up=True,
        use_sobel_boundary=True,
        use_s8_aux=False,
        use_mf_bank=True,
        mf_bank_dim=32,
        use_motion_gate=True,
        use_cutie_drm=False,
        use_pointrend=False,
        use_roi_refiner=False,
        stem_norm="gn",
        asym_kv_pool=True,
        asym_kv_min_hw=0,
        asym_kv_topk_k=16,
        asym_kv_v0_resid_mode="parent_gather",
        use_m3=False,
        two_tap_decoder=True,
        use_pixelshuffle_4x=False,
        use_devos_skip=False,
        use_iter_corr_2pass=True,
        iter_corr_dim=32,
        iter_corr_radius=2,
        use_fast_2tap_v2=True,
        use_fast_ic2=True,
        use_obj_dist_q8=True,
        obj_dist_q8_dim=32,
        obj_dist_q8_mode="triton_v2",
        use_gdn2_occ_freeze=True,
        use_adaptive_motion_gate=True,
        use_ring_proto=True,
        use_occ_head_v2=True,
        use_multi_obj_idbank=True,
        multi_obj_k_bank=4,
        multi_obj_k_train=3,
        multi_obj_dec_dim=32,
        use_discmf_triton=True,
        discmf_dim=32,
        use_obj_ptr_bank=True,
        obj_ptr_recent=4,
        obj_ptr_long=4,
        obj_ptr_long_stride=2,
        use_mem_quality_head=True,
        mem_qual_write_thresh=0.35,
        use_s8_recmem=True,
        s8_win_dim=32,
        s8_glm_heads=4,
        s8_glm_head_dim=16,
        use_trunk_mask_feedback=True,
        dec_dim=32,
        stem_c2=16,
        stem_c4=32,
        kernel_hidden_dim=16,
        num_blocks=4,
        film_hidden_dim=16,
        is_debug=True,
        min_matrix_dim=32,
    ),
    "debug_corrgdn2_v3": dict(
        family="corr_gdn2_v3",
        d_model=64,
        n_layers=4,
        d_ff=128,
        mlp_type="relu2",
        head_dim=32,
        layer_pattern=("H", "G", "A", "A"),
        film_mode="none",
        spatial_temporal_mode="2d_plus_1d_bidir",
        kernel_groups=8,
        short_conv_mode="separable",
        use_3d_rope=True,
        temporal_rope=False,
        rope_mode="2d_spatial",
        fov_norm_rope=True,
        num_registers=4,
        delta_num_anchors=4,
        corr_feat_dim=32,
        corr_out_dim=32,
        corr_mid_dim=32,
        corr_mid_out_dim=32,
        corr_radius=2,
        corr_mid_requery=True,
        corr_mid_adj=True,
        corr_bidir_adj=False,
        corr_dustbin=True,
        corr_dual_softmax_cycle=True,
        use_value_resid=True,
        use_s8_anchor_corr=False,
        use_dual_path_s4=True,
        use_s2_convex_up=True,
        use_sobel_boundary=True,
        use_s8_aux=False,
        use_mf_bank=True,
        mf_bank_dim=32,
        use_motion_gate=True,
        use_cutie_drm=True,
        drm_dim=32,
        drm_num_ram=4,
        drm_num_drm=4,
        drm_layers=1,
        drm_heads=2,
        use_pointrend=True,
        pointrend_hidden=32,
        pointrend_train_pts=64,
        pointrend_eval_pts=128,
        use_roi_refiner=False,
        dec_dim=32,
        stem_c2=16,
        stem_c4=32,
        kernel_hidden_dim=16,
        num_blocks=4,
        film_hidden_dim=16,
        is_debug=True,
        min_matrix_dim=32,
    ),
    "debug_corrdelta_v4": dict(
        family="corr_delta_v4",
        d_model=64,
        n_layers=4,
        d_ff=128,
        mlp_type="relu2",
        head_dim=32,
        layer_pattern=("H", "A", "A", "A"),
        film_mode="none",
        spatial_temporal_mode="2d_plus_1d_bidir",
        kernel_groups=8,
        short_conv_mode="separable",
        use_3d_rope=True,
        temporal_rope=False,
        rope_mode="2d_spatial",
        fov_norm_rope=True,
        delta_v2_d_hi=32,
        delta_v2_d_ff_hi=64,
        delta_v2_n_hi=2,
        delta_v2_hi_kernel_groups=8,
        num_registers=4,
        delta_num_anchors=4,
        corr_feat_dim=32,
        corr_out_dim=32,
        corr_mid_dim=32,
        corr_mid_out_dim=32,
        corr_radius=2,
        corr_mid_requery=True,
        corr_mid_adj=True,
        corr_bidir_adj=False,
        corr_dustbin=True,
        corr_dual_softmax_cycle=True,
        use_value_resid=True,
        use_s8_anchor_corr=False,
        use_dual_path_s4=True,
        use_s2_convex_up=True,
        use_sobel_boundary=True,
        use_s8_aux=False,
        use_mf_bank=True,
        mf_bank_dim=32,
        use_motion_gate=True,
        use_cutie_drm=False,
        use_pointrend=True,
        pointrend_hidden=32,
        pointrend_train_pts=64,
        pointrend_eval_pts=128,
        use_roi_refiner=False,
        dec_dim=32,
        stem_c2=16,
        stem_c4=32,
        kernel_hidden_dim=16,
        num_blocks=4,
        film_hidden_dim=16,
        is_debug=True,
        min_matrix_dim=32,
    ),
}


# =============================================================================
# Gen 10B SlimB-Family Presets (`#957` item 6)
# =============================================================================
# Each Gen 10B arm is the Gen 10A SlimB winner (`g10a_7`) plus exactly ONE feature bundle. The presets are
# built by dict-merge, so the config diff vs SlimB is the bundle and nothing else. Every arm inherits
# `use_devos_skip=False`, keeps 48/48 MXFP8 Tier-1 matrices, and keeps 1.0000x ZeRO-1 sharding. The bundles
# match the ones already screened in Gen 9B/10A:
#   - `ic2`:             Fast IC2 decoder 2-pass corr (the `g9b_3` ingredient), without the old DeVOS confound.
#   - `s8win2`:          S8 window fusion + RingProto (the `g9_s8win2` bundle, a `g9b_7` ingredient).
#   - `closedloop_fgkv`: `g10a_6` bundle (AsymKV-TopK64 + v0 parent_gather + TrunkMaskFeedbackV2 + Recycled-Top2).
#   - `discmf_ptr_mq`:   `g10a_4` bundle (DiscMF + ObjPtrBank + MemQualityHead + GDN2 occ-freeze + adaptive gate + OccHead-v2).
# Debug twins apply the same feature flags at debug widths (mirroring the existing Gen 9B/10A debug twins).
GEN10B_SLIMB_BASE_PRESET: str = "corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_slimb_hprefp8_2048_l8"
GEN10B_SLIMB_DEBUG_BASE_PRESET: str = "debug_corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_slimb_hprefp8"

# (official preset, debug twin, official bundle, debug bundle)
_GEN10B_SLIMB_ARMS: tuple[tuple[str, str, dict[str, Any], dict[str, Any]], ...] = (
    (
        "corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_slimb_hprefp8_ic2_2048_l8",
        "debug_corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_slimb_hprefp8_ic2",
        dict(use_iter_corr_2pass=True, iter_corr_dim=64, iter_corr_radius=2, use_fast_ic2=True),
        dict(use_iter_corr_2pass=True, iter_corr_dim=32, iter_corr_radius=2, use_fast_ic2=True),
    ),
    (
        "corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_slimb_hprefp8_s8win2_2048_l8",
        "debug_corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_slimb_hprefp8_s8win2",
        dict(use_s8_win_fusion=True, s8_win_dim=128, use_ring_proto=True),
        dict(use_s8_win_fusion=True, s8_win_dim=32, use_ring_proto=True),
    ),
    (
        "corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_slimb_hprefp8_closedloop_fgkv_2048_l8",
        "debug_corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_slimb_hprefp8_closedloop_fgkv",
        dict(
            asym_kv_topk_k=64,
            asym_kv_v0_resid_mode="parent_gather",
            use_trunk_mask_feedback=True,
            use_recycled_top2=True,
            recycled_top2_prob=0.25,
        ),
        dict(
            # Debug twin needs an A block deeper than the mid-requery block so v0 parent_gather is exercised
            # (same layer pattern as `debug_..._fast2tap_v2_closedloop_fgkv`).
            layer_pattern=("H", "A", "G", "A"),
            asym_kv_topk_k=16,
            asym_kv_v0_resid_mode="parent_gather",
            use_trunk_mask_feedback=True,
            use_recycled_top2=True,
            recycled_top2_prob=0.5,
        ),
    ),
    (
        "corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_slimb_hprefp8_discmf_ptr_mq_2048_l8",
        "debug_corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_slimb_hprefp8_discmf_ptr_mq",
        dict(
            use_discmf_triton=True,
            discmf_dim=64,
            use_obj_ptr_bank=True,
            obj_ptr_recent=6,
            obj_ptr_long=10,
            obj_ptr_long_stride=8,
            use_mem_quality_head=True,
            mem_qual_write_thresh=0.35,
            use_gdn2_occ_freeze=True,
            use_adaptive_motion_gate=True,
            use_occ_head_v2=True,
        ),
        dict(
            use_discmf_triton=True,
            discmf_dim=32,
            use_obj_ptr_bank=True,
            obj_ptr_recent=4,
            obj_ptr_long=4,
            obj_ptr_long_stride=2,
            use_mem_quality_head=True,
            mem_qual_write_thresh=0.35,
            use_gdn2_occ_freeze=True,
            use_adaptive_motion_gate=True,
            use_occ_head_v2=True,
        ),
    ),
    (
        "corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_slimb_hprefp8_mo_idbank_k3_2048_l8",
        "debug_corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_slimb_hprefp8_mo_idbank_k3",
        dict(
            use_multi_obj_idbank=True,
            multi_obj_k_bank=4,
            multi_obj_k_train=3,
            multi_obj_p_canonical=0.25,
            multi_obj_p_k1_drop=0.15,
            multi_obj_dec_dim=96,
        ),
        dict(
            use_multi_obj_idbank=True,
            multi_obj_k_bank=4,
            multi_obj_k_train=3,
            multi_obj_p_canonical=0.25,
            multi_obj_p_k1_drop=0.15,
            multi_obj_dec_dim=32,
        ),
    ),
)

for _g10b_name, _g10b_dbg_name, _g10b_bundle, _g10b_dbg_bundle in _GEN10B_SLIMB_ARMS:
    if _g10b_name in VOS_PRESETS or _g10b_dbg_name in DEBUG_VOS_PRESETS:
        raise RuntimeError(f"Gen 10B preset name collision: {_g10b_name!r} / {_g10b_dbg_name!r}")
    VOS_PRESETS[_g10b_name] = {**VOS_PRESETS[GEN10B_SLIMB_BASE_PRESET], **_g10b_bundle}
    DEBUG_VOS_PRESETS[_g10b_dbg_name] = {**DEBUG_VOS_PRESETS[GEN10B_SLIMB_DEBUG_BASE_PRESET], **_g10b_dbg_bundle}
del _g10b_name, _g10b_dbg_name, _g10b_bundle, _g10b_dbg_bundle

GEN10B_SLIMB_PRESETS: tuple[str, ...] = tuple(arm[0] for arm in _GEN10B_SLIMB_ARMS)
GEN10B_SLIMB_DEBUG_PRESETS: tuple[str, ...] = tuple(arm[1] for arm in _GEN10B_SLIMB_ARMS)
GEN10B_SLIMB_BUNDLES: dict[str, dict[str, Any]] = {arm[0]: dict(arm[2]) for arm in _GEN10B_SLIMB_ARMS}


# =============================================================================
# Shared Building Blocks (B300-Optimized SwiGLU / ReLU², Stems, Skip Decoders)
# =============================================================================


def _gn_groups(ch: int) -> int:
    for g in (32, 16, 8, 4, 2, 1):
        if ch % g == 0:
            return g
    return 1


def _bilinear_keep_dtype(
    x: torch.Tensor,
    *,
    size: tuple[int, int] | None = None,
    scale_factor: float | None = None,
) -> torch.Tensor:
    """Bilinear `F.interpolate` preserving BF16/FP16 & `channels_last` under CUDA autocast."""
    if x.is_cuda and x.dtype in (torch.bfloat16, torch.float16):
        with torch.amp.autocast(device_type="cuda", enabled=False):
            return F.interpolate(
                x, size=size, scale_factor=scale_factor, mode="bilinear", align_corners=False
            )
    return F.interpolate(
        x, size=size, scale_factor=scale_factor, mode="bilinear", align_corners=False
    )


class RMSNorm2D(nn.Module):
    """Pure-BF16, `channels_last`-friendly per-pixel channel RMSNorm for 4D `(N, C, H, W)` feature maps.

    Uses ATen's fused `F.rms_norm` CUDA kernel (FP32 internal variance reduction with zero FP32
    HBM tensor allocation!) and returns strictly in `_autocast_compute_dtype(x)` while preserving
    NHWC `channels_last` strides with zero copy.
    """

    def __init__(self, num_channels: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.num_channels = int(num_channels)
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(self.num_channels))
        self.weight._no_weight_decay = True  # type: ignore[attr-defined]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4:
            raise ValueError(f"RMSNorm2D expects 4D (N, C, H, W) tensor, got {tuple(x.shape)}")
        target_dtype = _autocast_compute_dtype(x)
        is_cl = x.is_contiguous(memory_format=torch.channels_last)
        x_t = x if x.dtype == target_dtype else x.to(dtype=target_dtype)
        w_t = self.weight if self.weight.dtype == target_dtype else self.weight.to(dtype=target_dtype)
        x_nhwc = x_t.permute(0, 2, 3, 1)
        if not x_nhwc.is_contiguous():
            x_nhwc = x_nhwc.contiguous()
        with torch.amp.autocast(device_type=x_t.device.type, enabled=False):
            y_nhwc = F.rms_norm(x_nhwc, (self.num_channels,), w_t, self.eps)
        y = y_nhwc.permute(0, 3, 1, 2)
        if not is_cl and not y.is_contiguous():
            y = y.contiguous()
        return y

    def extra_repr(self) -> str:
        return f"{self.num_channels}, eps={self.eps}"


def _make_norm_2d(ch: int, norm_type: str = "gn") -> nn.Module:
    if str(norm_type).lower() == "rmsnorm2d":
        return RMSNorm2D(ch)
    return nn.GroupNorm(_gn_groups(ch), ch)


class ConvGNAct(nn.Module):
    def __init__(
        self,
        in_c: int,
        out_c: int,
        k: int = 3,
        stride: int = 1,
        padding: int = 1,
        *,
        norm_type: str = "gn",
    ) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_c, out_c, kernel_size=k, stride=stride, padding=padding, bias=False)
        self.norm = _make_norm_2d(out_c, norm_type)
        self.act = nn.GELU()

    def _apply_norm_act(self, h: torch.Tensor) -> torch.Tensor:
        if getattr(self, "_use_fused_gn_gelu", True) and isinstance(self.norm, nn.GroupNorm) and isinstance(self.act, nn.GELU):
            fgn = _get_fused_gn()
            if fgn is not None:
                return fgn.fused_groupnorm_gelu(
                    h,
                    self.norm.weight,
                    self.norm.bias,
                    num_groups=self.norm.num_groups,
                    eps=self.norm.eps,
                    gelu_approximate=getattr(self.act, "approximate", "none"),
                )
        return self.act(self.norm(h))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._apply_norm_act(self.conv(x))

    def forward_zero_cat(self, *xs: torch.Tensor) -> torch.Tensor:
        """Exact mathematically equivalent `ConvGNAct(torch.cat(xs, dim=1))` without materializing concat HBM."""
        if (
            len(xs) >= 2
            and isinstance(self.conv, nn.Conv2d)
            and self.conv.groups == 1
            and self.conv.padding_mode == "zeros"
            and sum(int(t.shape[1]) for t in xs) == int(self.conv.in_channels)
        ):
            comp_dt = _autocast_compute_dtype(xs[0])
            w = self.conv.weight
            b = self.conv.bias
            if not (xs[0].is_cuda and torch.is_autocast_enabled("cuda")):
                if w.dtype != comp_dt:
                    w = w.to(dtype=comp_dt)
                if b is not None and b.dtype != comp_dt:
                    b = b.to(dtype=comp_dt)
            stride = self.conv.stride
            padding = self.conv.padding
            dilation = self.conv.dilation
            c_off = 0
            h: torch.Tensor | None = None
            for idx, t in enumerate(xs):
                ct = int(t.shape[1])
                t_in = t if t.dtype == comp_dt else t.to(dtype=comp_dt)
                b_arg = b if idx == 0 else None
                part = F.conv2d(t_in, w[:, c_off : c_off + ct], b_arg, stride, padding, dilation, 1)
                h = part if h is None else (h + part)
                c_off += ct
            assert h is not None
            return self._apply_norm_act(h)
        return self.forward(torch.cat(xs, dim=1))


def _seq_forward_zero_cat(seq: nn.Module, *xs: torch.Tensor) -> torch.Tensor:
    """Execute `ConvGNAct.forward_zero_cat` on `seq[0]` followed by remaining layers of an `nn.Sequential`."""
    if isinstance(seq, nn.Sequential) and len(seq) >= 1 and hasattr(seq[0], "forward_zero_cat"):
        h = seq[0].forward_zero_cat(*xs)
        for i in range(1, len(seq)):
            h = seq[i](h)
        return h
    return seq(torch.cat(xs, dim=1))


def fold_conv3x3_bilinear2x_weight(w: torch.Tensor) -> torch.Tensor:
    """Exact algebraic folding of `Conv3x3(pad=1) ∘ Bilinear2x(align_corners=False)` into `PixelShuffle2_sy_sx_c ∘ Conv3x3_eff`.

    Given `w: [Cout, Cin, 3, 3]`, returns `w_eff: [4 * Cout, Cin, 3, 3]` ordered as `(sy, sx, c_out)` so each
    subpixel `(sy, sx)` is a contiguous `Cout`-channel vector in NHWC layout (exact to `3.9e-14` in FP64 on all
    interior pixels).
    """
    if w.ndim != 4 or w.shape[-2:] != (3, 3):
        raise ValueError(f"Expected 3x3 conv weight [Cout, Cin, 3, 3], got {tuple(w.shape)}")
    m0 = w.new_tensor([[0.75, 0.25, 0.0], [0.25, 0.75, 0.0], [0.0, 0.75, 0.25]], dtype=torch.float64)
    m1 = w.new_tensor([[0.25, 0.75, 0.0], [0.0, 0.75, 0.25], [0.0, 0.25, 0.75]], dtype=torch.float64)
    ms = (m0, m1)
    wf = w.detach().to(dtype=torch.float64)
    cout, cin = int(wf.shape[0]), int(wf.shape[1])
    parts = [
        torch.einsum("oiab,ak,bl->oikl", wf, ms[sy], ms[sx])
        for sy in range(2)
        for sx in range(2)
    ]
    return torch.stack(parts, dim=0).reshape(4 * cout, cin, 3, 3).to(dtype=w.dtype)


def _repeat_b_k_t_4d(x: torch.Tensor, B: int, K: int, T: int) -> torch.Tensor:
    """Expand `[B*T, C, H, W]` -> `[B*K*T, C, H, W]` preserving `channels_last` with zero NCHW transposes."""
    if K == 1:
        return x
    _, C, H, W = x.shape
    if x.is_contiguous(memory_format=torch.channels_last):
        return (
            x.permute(0, 2, 3, 1)
            .view(B, 1, T, H, W, C)
            .expand(B, K, T, H, W, C)
            .reshape(B * K * T, H, W, C)
            .permute(0, 3, 1, 2)
        )
    return x.view(B, 1, T, C, H, W).expand(B, K, T, C, H, W).reshape(B * K * T, C, H, W)


class FastUpsampleFuse2x(nn.Module):
    """Gen 9 `D1` exact folded `Conv3x3(in_up -> 4*out_c)` + optional `Conv3x3(in_skip -> out_c)` + fused `PS2+Add+GroupNorm+GELU`.

    Replaces `Bilinear2x -> Cat -> Conv3x3 -> GroupNorm -> GELU` with 100% original `nn.GroupNorm` (exact same
    `17/17` GroupNorm count and interior algebraic equivalence `3.9e-14` via `load_from_legacy_conv_gn_act`),
    eliminating 2x bilinear allocation and running `conv_up` at 1/4th the spatial area!
    """

    def __init__(
        self,
        in_up: int,
        in_skip: int,
        out_c: int,
        *,
        norm_type: str = "gn",
        has_skip: bool = True,
    ) -> None:
        super().__init__()
        self.in_up = int(in_up)
        self.in_skip = int(in_skip) if has_skip else 0
        self.out_c = int(out_c)
        self.has_skip = bool(has_skip and self.in_skip > 0)
        self.conv_up = nn.Conv2d(self.in_up, 4 * self.out_c, kernel_size=3, stride=1, padding=1, bias=False)
        self.conv_skip: nn.Conv2d | None = (
            nn.Conv2d(self.in_skip, self.out_c, kernel_size=3, stride=1, padding=1, bias=False)
            if self.has_skip
            else None
        )
        self.norm = _make_norm_2d(self.out_c, norm_type)
        self.act = nn.GELU()

    def _apply_norm_act(self, h: torch.Tensor) -> torch.Tensor:
        if (
            getattr(self, "_use_fused_gn_gelu", True)
            and isinstance(self.norm, nn.GroupNorm)
            and isinstance(self.act, nn.GELU)
            and not self.norm._forward_hooks
        ):
            fgn = _get_fused_gn()
            if fgn is not None:
                return fgn.fused_groupnorm_gelu(
                    h,
                    self.norm.weight,
                    self.norm.bias,
                    num_groups=self.norm.num_groups,
                    eps=self.norm.eps,
                    gelu_approximate=getattr(self.act, "approximate", "none"),
                )
        return self.act(self.norm(h))

    @torch.no_grad()
    def load_from_legacy_conv_gn_act(self, legacy: ConvGNAct) -> None:
        """Exact warm-start folding from a trained legacy `ConvGNAct(in_up + in_skip, out_c, k=3)`."""
        w = legacy.conv.weight.detach()
        self.conv_up.weight.copy_(fold_conv3x3_bilinear2x_weight(w[:, : self.in_up]))
        if self.conv_skip is not None:
            self.conv_skip.weight.copy_(w[:, self.in_up : self.in_up + self.in_skip])
        if hasattr(self.norm, "weight") and hasattr(legacy.norm, "weight") and self.norm.weight is not None:
            self.norm.weight.copy_(legacy.norm.weight.detach())
        if hasattr(self.norm, "bias") and hasattr(legacy.norm, "bias") and self.norm.bias is not None:
            self.norm.bias.copy_(legacy.norm.bias.detach())

    def forward(
        self,
        x_lo: torch.Tensor,
        x_skip: torch.Tensor | None = None,
        *,
        h_skip_precomputed: torch.Tensor | None = None,
    ) -> torch.Tensor:
        comp_dt = _autocast_compute_dtype(x_lo)
        x_lo_t = x_lo if x_lo.dtype == comp_dt else x_lo.to(dtype=comp_dt)
        up_4c = self.conv_up(x_lo_t)
        h_skip: torch.Tensor | None = None
        if h_skip_precomputed is not None:
            h_skip = (
                h_skip_precomputed
                if h_skip_precomputed.dtype == comp_dt
                else h_skip_precomputed.to(dtype=comp_dt)
            )
        elif self.conv_skip is not None and x_skip is not None:
            x_sk_t = x_skip if x_skip.dtype == comp_dt else x_skip.to(dtype=comp_dt)
            h_skip = self.conv_skip(x_sk_t)

        N, _, H_lo, W_lo = up_4c.shape
        exact_2x = (h_skip is None) or (h_skip.shape[-2] == H_lo * 2 and h_skip.shape[-1] == W_lo * 2)
        if (
            exact_2x
            and getattr(self, "_use_fused_gn_gelu", True)
            and isinstance(self.norm, nn.GroupNorm)
            and isinstance(self.act, nn.GELU)
            and not self.norm._forward_hooks
            and up_4c.is_cuda
        ):
            fgn = _get_fused_gn()
            if fgn is not None and hasattr(fgn, "fused_ps2_add_gn_gelu"):
                return fgn.fused_ps2_add_gn_gelu(
                    up_4c,
                    h_skip,
                    self.norm.weight,
                    self.norm.bias,
                    num_groups=self.norm.num_groups,
                    eps=self.norm.eps,
                    gelu_approximate=getattr(self.act, "approximate", "none"),
                )

        # Exact (sy, sx, c) PyTorch fallback (and odd-resolution eval resize fallback)
        C = self.out_c
        h_up = up_4c.view(N, 2, 2, C, H_lo, W_lo).permute(0, 3, 4, 1, 5, 2).reshape(N, C, H_lo * 2, W_lo * 2)
        if h_skip is not None:
            if h_up.shape[-2:] != h_skip.shape[-2:]:
                h_up = _bilinear_keep_dtype(h_up, size=h_skip.shape[-2:])
            h = h_up + h_skip
        else:
            h = h_up
        return self._apply_norm_act(h)


class FastSplitConvGNAct(nn.Module):
    """Gen 9 `D4` split two-input `Conv2d(in_a) + Conv2d(in_b)` + fused `Add + GroupNorm + GELU` (zero slicing!).

    Stores `conv_a` and `conv_b` as independent contiguous weights so there is zero runtime `w[:, :c]` slicing,
    zero concat HBM, and automatic skip of `d_x_b` backward conv when `x_b` has `requires_grad=False` (e.g. Sobel edges!).
    """

    def __init__(
        self,
        in_a: int,
        in_b: int,
        out_c: int,
        k: int = 3,
        stride: int = 1,
        padding: int = 1,
        *,
        norm_type: str = "gn",
    ) -> None:
        super().__init__()
        self.in_a = int(in_a)
        self.in_b = int(in_b)
        self.out_c = int(out_c)
        self.conv_a = nn.Conv2d(self.in_a, self.out_c, kernel_size=k, stride=stride, padding=padding, bias=False)
        self.conv_b = nn.Conv2d(self.in_b, self.out_c, kernel_size=k, stride=stride, padding=padding, bias=False)
        self.norm = _make_norm_2d(self.out_c, norm_type)
        self.act = nn.GELU()

    def _apply_norm_act(self, h: torch.Tensor) -> torch.Tensor:
        if (
            getattr(self, "_use_fused_gn_gelu", True)
            and isinstance(self.norm, nn.GroupNorm)
            and isinstance(self.act, nn.GELU)
            and not self.norm._forward_hooks
        ):
            fgn = _get_fused_gn()
            if fgn is not None:
                return fgn.fused_groupnorm_gelu(
                    h,
                    self.norm.weight,
                    self.norm.bias,
                    num_groups=self.norm.num_groups,
                    eps=self.norm.eps,
                    gelu_approximate=getattr(self.act, "approximate", "none"),
                )
        return self.act(self.norm(h))

    @torch.no_grad()
    def load_from_legacy_conv_gn_act(self, legacy: ConvGNAct) -> None:
        w = legacy.conv.weight.detach()
        self.conv_a.weight.copy_(w[:, : self.in_a])
        self.conv_b.weight.copy_(w[:, self.in_a : self.in_a + self.in_b])
        if hasattr(self.norm, "weight") and hasattr(legacy.norm, "weight") and self.norm.weight is not None:
            self.norm.weight.copy_(legacy.norm.weight.detach())
        if hasattr(self.norm, "bias") and hasattr(legacy.norm, "bias") and self.norm.bias is not None:
            self.norm.bias.copy_(legacy.norm.bias.detach())

    def forward(
        self,
        x_a: torch.Tensor,
        x_b: torch.Tensor | None = None,
        *,
        hb_precomputed: torch.Tensor | None = None,
    ) -> torch.Tensor:
        comp_dt = _autocast_compute_dtype(x_a)
        xa = x_a if x_a.dtype == comp_dt else x_a.to(dtype=comp_dt)
        ha = self.conv_a(xa)
        if hb_precomputed is not None:
            hb = hb_precomputed if hb_precomputed.dtype == comp_dt else hb_precomputed.to(dtype=comp_dt)
        else:
            assert x_b is not None
            xb = x_b if x_b.dtype == comp_dt else x_b.to(dtype=comp_dt)
            hb = self.conv_b(xb)
        if (
            getattr(self, "_use_fused_gn_gelu", True)
            and isinstance(self.norm, nn.GroupNorm)
            and isinstance(self.act, nn.GELU)
            and not self.norm._forward_hooks
            and ha.is_cuda
        ):
            fgn = _get_fused_gn()
            if fgn is not None and hasattr(fgn, "fused_add_groupnorm_gelu"):
                return fgn.fused_add_groupnorm_gelu(
                    ha,
                    hb,
                    self.norm.weight,
                    self.norm.bias,
                    num_groups=self.norm.num_groups,
                    eps=self.norm.eps,
                    gelu_approximate=getattr(self.act, "approximate", "none"),
                )
        return self._apply_norm_act(ha + hb)

    def forward_zero_cat(
        self,
        x_a: torch.Tensor,
        x_b: torch.Tensor | None = None,
        *,
        hb_precomputed: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.forward(x_a, x_b, hb_precomputed=hb_precomputed)


class ConvNeXtBlock2D(nn.Module):
    """Lightweight 2D residual spatial refinement block for high-res boundary skips & decoders."""

    def __init__(self, dim: int, expand: int = 2, kernel_size: int = 3, *, norm_type: str = "gn") -> None:
        super().__init__()
        self.dwconv = nn.Conv2d(
            dim, dim, kernel_size=kernel_size, padding=kernel_size // 2, groups=dim, bias=False
        )
        self.dwconv.weight._no_weight_decay = True  # type: ignore[attr-defined]
        self.norm = _make_norm_2d(dim, norm_type)
        self.pw1 = nn.Conv2d(dim, dim * expand, kernel_size=1, bias=False)
        self.act = nn.GELU()
        self.pw2 = nn.Conv2d(dim * expand, dim, kernel_size=1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        fgn = _get_fused_gn() if getattr(self, "_use_fused_gn_gelu", True) else None
        if (
            fgn is not None
            and hasattr(fgn, "fused_dw3x3_gn")
            and x.is_cuda
            and isinstance(self.norm, nn.GroupNorm)
            and self.dwconv.kernel_size == (3, 3)
            and self.dwconv.stride == (1, 1)
            and self.dwconv.padding == (1, 1)
            and self.dwconv.groups == self.dwconv.in_channels
            and self.dwconv.bias is None
            and not self.dwconv._forward_hooks
            and not self.norm._forward_hooks
        ):
            h = fgn.fused_dw3x3_gn(
                x,
                self.dwconv.weight,
                self.norm.weight,
                self.norm.bias,
                num_groups=self.norm.num_groups,
                eps=self.norm.eps,
            )
        else:
            h = self.dwconv(x)
            if fgn is not None and isinstance(self.norm, nn.GroupNorm) and not self.norm._forward_hooks:
                h = fgn.fused_groupnorm(
                    h, self.norm.weight, self.norm.bias, num_groups=self.norm.num_groups, eps=self.norm.eps
                )
            else:
                h = self.norm(h)
        if (
            fgn is not None
            and getattr(self, "_use_fused_convnext_pw", True)
            and hasattr(fgn, "fused_convnext_pw_mlp_resid")
            and h.is_cuda
            and isinstance(self.act, nn.GELU)
            and self.pw1.bias is None
            and self.pw2.bias is None
            and not self.pw1._forward_hooks
            and not self.pw2._forward_hooks
        ):
            return fgn.fused_convnext_pw_mlp_resid(
                h,
                x,
                self.pw1.weight,
                self.pw2.weight,
                gelu_approximate=getattr(self.act, "approximate", "none"),
            )
        h = self.pw2(self.act(self.pw1(h)))
        return x + h


class VOSMLP(nn.Module):
    """B300-optimized SwiGLU (3-mat) or ReLU^2 (2-mat) MLP with exact w1/[w3]/w2 names."""

    def __init__(self, d_model: int, d_ff: int, mlp_type: str = "swiglu") -> None:
        super().__init__()
        self.mlp_type = str(mlp_type).lower()
        self.w1 = nn.Linear(d_model, d_ff, bias=False)
        if self.mlp_type == "swiglu":
            self.w3: nn.Linear | None = nn.Linear(d_model, d_ff, bias=False)
        elif self.mlp_type == "relu2":
            self.w3 = None
        else:
            raise ValueError(f"Unsupported mlp_type={mlp_type!r}")
        self.w2 = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.w3 is not None:
            return self.w2(_swiglu(self.w1(x), self.w3(x)))
        nv4 = _get_nvfp4_mlp()
        if nv4 is not None and nv4.can_use_nvfp4_relu2_mlp(self, x):
            amax_ring = getattr(self, "_nvfp4_amax_ring", None)
            nv4_kw: dict[str, Any] = {
                "use_rht": bool(getattr(self, "_nvfp4_use_rht", True)),
                "use_bwd_sr": bool(getattr(self, "_nvfp4_use_bwd_sr", True)),
            }
            if amax_ring is not None:
                nv4_kw["amax_ring"] = amax_ring
            _fn_sig = getattr(nv4, "_nvfp4_relu2_sig_params", None)
            if _fn_sig is None:
                _fn_sig = frozenset(inspect.signature(nv4.nvfp4_relu2_mlp).parameters)
                nv4._nvfp4_relu2_sig_params = _fn_sig  # type: ignore[attr-defined]
            if "use_gluon_bwd" in _fn_sig:
                nv4_kw["use_gluon_bwd"] = bool(getattr(self, "_nvfp4_use_gluon_bwd", True))
            if "use_gluon_fwd" in _fn_sig:
                nv4_kw["use_gluon_fwd"] = bool(getattr(self, "_nvfp4_use_gluon_fwd", False))
            if "save_hpre_fp8" in _fn_sig:
                nv4_kw["save_hpre_fp8"] = bool(getattr(self, "_nvfp4_save_hpre_fp8", False))
            return nv4.nvfp4_relu2_mlp(x, self.w1.weight, self.w2.weight, **nv4_kw)
        fp8f = _get_fp8_fused()
        if fp8f is not None and fp8f.can_use_fused_relu2_mxfp8_mlp(self, x):
            return fp8f.fused_relu2_mxfp8_mlp(x, self.w1.weight, self.w2.weight)
        return self.w2(_relu2(self.w1(x)))


class MultiObjIDBank(nn.Module):
    """Gen 10A (`G10-M1`) permutation-symmetric Orthogonal ID Bank for `K=1..4` shared-trunk VOS.

    Mounts strictly outside `self.blocks[0..7]` so `48/48` Tier-1 MXFP8 & `1.0000x` ZeRO-1 remain intact.
    Preserves all `_no_weight_decay=True` / `_no_muon=True` tags across `.to()` via `_apply()`.
    """

    def __init__(
        self,
        k_bank: int,
        c4: int,
        d_model: int,
        dec_dim: int,
        *,
        p_canonical: float = 0.25,
        p_k1_drop: float = 0.15,
    ) -> None:
        super().__init__()
        self.k_bank = max(2, int(k_bank))
        self.c4 = int(c4)
        self.d_model = int(d_model)
        self.dec_dim = int(dec_dim)
        self.p_canonical = float(p_canonical)
        self.p_k1_drop = float(p_k1_drop)

        self.e_s4 = nn.Parameter(self._init_ortho(self.k_bank, self.c4, scale=0.02))
        self.e_s16 = nn.Parameter(self._init_ortho(self.k_bank, self.d_model, scale=0.02))
        self.e_s16_max = nn.Parameter(self._init_ortho(self.k_bank, self.d_model, scale=0.02))
        self.e_mid = nn.Parameter(self._init_ortho(self.k_bank, self.d_model, scale=0.02))
        self.e_dec = nn.Parameter(self._init_ortho(self.k_bank, self.dec_dim, scale=0.02))
        self.e_empty_anc = nn.Parameter(torch.randn(1, self.c4) * 0.02)
        self.gamma_id_s4 = nn.Parameter(torch.tensor(0.05))
        self.gamma_id_s16 = nn.Parameter(torch.tensor(0.05))
        self._retag_no_wd_params()

    @staticmethod
    def _init_ortho(rows: int, cols: int, scale: float = 0.02) -> torch.Tensor:
        w = torch.randn(rows, cols, dtype=torch.float32)
        if cols >= rows:
            q, _ = torch.linalg.qr(w.T, mode="reduced")
            w = q.T * (scale * math.sqrt(float(cols)))
        else:
            q, _ = torch.linalg.qr(w, mode="reduced")
            w = q * (scale * math.sqrt(float(rows)))
        return w

    def _retag_no_wd_params(self) -> None:
        for p in (
            self.e_s4,
            self.e_s16,
            self.e_s16_max,
            self.e_mid,
            self.e_dec,
            self.e_empty_anc,
            self.gamma_id_s4,
            self.gamma_id_s16,
        ):
            p._no_weight_decay = True  # type: ignore[attr-defined]
            p._no_muon = True  # type: ignore[attr-defined]

    def _apply(self, fn: Any, recurse: bool = True) -> "MultiObjIDBank":
        res = super()._apply(fn, recurse=recurse)
        self._retag_no_wd_params()
        return res

    def sample_perm_and_valid(
        self,
        B: int,
        K: int,
        valid_objects: torch.Tensor | None,
        device: torch.device,
        training: bool,
        id_perm: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(perm [B, K] int64, valid [B, K] bool)` with deterministic canonical eval & K=1 safety."""
        if valid_objects is None:
            valid = torch.ones((B, K), device=device, dtype=torch.bool)
        else:
            valid = valid_objects.to(device=device, dtype=torch.bool)
            if valid.ndim == 1:
                valid = valid.unsqueeze(0).expand(B, K)
        if id_perm is not None:
            perm = id_perm.to(device=device, dtype=torch.long)
            if perm.ndim == 1:
                perm = perm.unsqueeze(0).expand(B, K)
            return perm % self.k_bank, valid
        canon = torch.arange(K, device=device, dtype=torch.long).unsqueeze(0).expand(B, K) % self.k_bank
        if (not training) or K <= 1:
            return canon, valid
        # Vectorized random slot permutation per clip (`p_canonical` keeps canonical order!)
        scores = torch.rand((B, self.k_bank), device=device)
        rand_perm = torch.argsort(scores, dim=-1)[:, :K]
        keep_canon = (torch.rand((B, 1), device=device) < self.p_canonical)
        perm = torch.where(keep_canon, canon, rand_perm)
        if self.p_k1_drop > 0.0 and K > 1:
            drop_to_k1 = (torch.rand((B, 1), device=device) < self.p_k1_drop)
            k1_mask = torch.zeros((1, K), device=device, dtype=torch.bool)
            k1_mask[0, 0] = True
            valid = torch.where(drop_to_k1, valid & k1_mask, valid)
            perm = torch.where(drop_to_k1, canon, perm)
        return perm, valid

    def gather_embeddings(self, perm: torch.Tensor, dtype: torch.dtype) -> dict[str, torch.Tensor]:
        """Gather `[B, K, C]` embeddings for `s4, s16, s16_max, mid, dec` from `perm [B, K]`."""
        return {
            "s4": self.e_s4[perm].to(dtype=dtype),
            "s16": self.e_s16[perm].to(dtype=dtype),
            "s16_max": self.e_s16_max[perm].to(dtype=dtype),
            "mid": self.e_mid[perm].to(dtype=dtype),
            "dec": self.e_dec[perm].to(dtype=dtype),
        }

    def ddp_zero_anchor(self, dtype: torch.dtype) -> torch.Tensor:
        return (
            0.0
            * (
                self.e_s4.sum()
                + self.e_s16.sum()
                + self.e_s16_max.sum()
                + self.e_mid.sum()
                + self.e_dec.sum()
                + self.e_empty_anc.sum()
                + self.gamma_id_s4
                + self.gamma_id_s16
            )
        ).to(dtype=dtype)


class HighResBoundaryStem(nn.Module):
    """Per-frame high-res convolutional stem extracting stride-2 and stride-4 boundary skips."""

    def __init__(self, c2: int = 64, c4: int = 128, *, norm_type: str = "gn") -> None:
        super().__init__()
        self.s2_in = ConvGNAct(3, c2, k=3, stride=2, padding=1, norm_type=norm_type)
        self.s2_blk = ConvNeXtBlock2D(c2, expand=2, norm_type=norm_type)
        self.s4_in = ConvGNAct(c2, c4, k=3, stride=2, padding=1, norm_type=norm_type)
        self.s4_blk = ConvNeXtBlock2D(c4, expand=2, norm_type=norm_type)
        # Prompt mask stride-4 encoder (added cleanly to frame t=0 high-res skip!)
        self.prompt_s4 = nn.Sequential(
            nn.Conv2d(1, c4 // 2, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GELU(),
            nn.Conv2d(c4 // 2, c4, kernel_size=3, stride=2, padding=1, bias=False),
        )
        self._channels_last_input = False

    def forward(
        self,
        frames: torch.Tensor,
        prompt_mask: torch.Tensor,
        *,
        id_emb_s4: torch.Tensor | None = None,
        valid_objects: torch.Tensor | None = None,
        id_gamma_s4: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """frames: (B, T, 3, H, W), prompt_mask: (B, K, H, W) -> (f_s2, f_s4) shaped (B*T, C, h, w)."""
        B, T, C, H, W = frames.shape
        x = frames.reshape(B * T, C, H, W)
        if self._channels_last_input:
            x = x.to(memory_format=torch.channels_last)
        f2 = self.s2_blk(self.s2_in(x))  # (B*T, c2, H/2, W/2)
        f4 = self.s4_blk(self.s4_in(f2))  # (B*T, c4, H/4, W/4)
        # Zero-copy slice-add at frame t=0 preserving NHWC `channels_last` strides!
        c4, h4, w4 = f4.shape[1], f4.shape[2], f4.shape[3]
        K_pm = int(prompt_mask.shape[1])
        if K_pm > 1 or valid_objects is not None:
            v_mask = (
                valid_objects.to(device=prompt_mask.device, dtype=prompt_mask.dtype)[:, :, None, None]
                if valid_objects is not None
                else None
            )
            pm_masked = (prompt_mask * v_mask) if v_mask is not None else prompt_mask
            pm_union = pm_masked.amax(dim=1, keepdim=True)
        else:
            pm_masked = prompt_mask
            pm_union = prompt_mask
        pm_in = pm_union.to(dtype=_autocast_compute_dtype(f4))
        if self._channels_last_input:
            pm_in = pm_in.to(memory_format=torch.channels_last)
        p4 = self.prompt_s4(pm_in).to(dtype=f4.dtype)  # (B, c4, H/4, W/4)
        if id_emb_s4 is not None:
            m0_s4 = F.interpolate(pm_masked.float(), size=(h4, w4), mode="area")  # (B, K, h4, w4)
            p4_id = torch.einsum("bkhw,bkc->bchw", m0_s4, id_emb_s4.float()).to(dtype=f4.dtype)
            if id_gamma_s4 is not None:
                p4_id = p4_id * torch.tanh(id_gamma_s4.to(dtype=f4.dtype))
            p4 = p4 + p4_id
        if f4.is_contiguous(memory_format=torch.channels_last):
            f4_nhwc = f4.permute(0, 2, 3, 1).view(B, T, h4, w4, c4)
            p4_nhwc = p4.permute(0, 2, 3, 1).unsqueeze(1)
            f4_t0 = f4_nhwc[:, :1] + p4_nhwc
            f4_cat = torch.cat([f4_t0, f4_nhwc[:, 1:]], dim=1) if T > 1 else f4_t0
            f4 = f4_cat.reshape(B * T, h4, w4, c4).permute(0, 3, 1, 2)
        else:
            f4_5d = f4.view(B, T, c4, h4, w4)
            f4_t0 = f4_5d[:, :1] + p4.unsqueeze(1)
            if T > 1:
                f4 = torch.cat([f4_t0, f4_5d[:, 1:]], dim=1).reshape(B * T, c4, h4, w4)
            else:
                f4 = f4_t0.reshape(B * T, c4, h4, w4)
        return f2, f4


class PromptPatchEmbed(nn.Module):
    """Patchify RGB video frames + inject t=0 prompt mask embedding and frame-prompt indicator."""

    def __init__(self, d_model: int, patch_size: int = 16, *, dual_max: bool = False) -> None:
        super().__init__()
        self.patch_size = int(patch_size)
        self.dual_max = bool(dual_max)
        self.rgb_proj = nn.Conv2d(3, d_model, kernel_size=patch_size, stride=patch_size, bias=True)
        self.prompt_proj = nn.Conv2d(1, d_model, kernel_size=patch_size, stride=patch_size, bias=False)
        if self.dual_max:
            self.prompt_max_proj: nn.Conv2d | None = nn.Conv2d(1, d_model, kernel_size=1, bias=False)
            nn.init.zeros_(self.prompt_max_proj.weight)
        else:
            self.prompt_max_proj = None
        self.prompt_frame_emb = nn.Parameter(torch.zeros(1, 1, 1, 1, d_model))
        self.prop_frame_emb = nn.Parameter(torch.zeros(1, 1, 1, 1, d_model))
        self.prompt_frame_emb._no_weight_decay = True  # type: ignore[attr-defined]
        self.prop_frame_emb._no_weight_decay = True  # type: ignore[attr-defined]
        nn.init.normal_(self.prompt_frame_emb, std=0.02)
        nn.init.normal_(self.prop_frame_emb, std=0.02)
        nn.init.zeros_(self.prompt_proj.weight)

    def forward(
        self,
        frames: torch.Tensor,
        prompt_mask: torch.Tensor,
        *,
        id_emb_s16: torch.Tensor | None = None,
        id_emb_s16_max: torch.Tensor | None = None,
        valid_objects: torch.Tensor | None = None,
        id_gamma_s16: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return channels-last 5D tokens `(B, T, H/p, W/p, d_model)`."""
        B, T, C, H, W = frames.shape
        x = self.rgb_proj(frames.reshape(B * T, C, H, W))  # (B*T, D, Hp, Wp)
        Hp, Wp = x.shape[-2], x.shape[-1]
        x = x.view(B, T, -1, Hp, Wp).permute(0, 1, 3, 4, 2).contiguous()  # (B, T, Hp, Wp, D)

        K_pm = int(prompt_mask.shape[1])
        if K_pm > 1 or valid_objects is not None:
            v_mask = (
                valid_objects.to(device=prompt_mask.device, dtype=prompt_mask.dtype)[:, :, None, None]
                if valid_objects is not None
                else None
            )
            pm_masked = (prompt_mask * v_mask) if v_mask is not None else prompt_mask
            pm_union = pm_masked.amax(dim=1, keepdim=True)
        else:
            pm_masked = prompt_mask
            pm_union = prompt_mask

        pm_in = pm_union.to(dtype=x.dtype)
        pm_map = self.prompt_proj(pm_in)
        if pm_map.shape[-2:] != (Hp, Wp):
            pm_map = F.interpolate(pm_map, size=(Hp, Wp), mode="bilinear", align_corners=False)
        if self.prompt_max_proj is not None:
            if H % Hp == 0 and W % Wp == 0:
                pm_max = F.max_pool2d(pm_in.float(), kernel_size=(H // Hp, W // Wp), stride=(H // Hp, W // Wp))
            else:
                pm_max = F.adaptive_max_pool2d(pm_in.float(), (Hp, Wp))
            pm_map = pm_map + self.prompt_max_proj(pm_max.to(dtype=x.dtype))
        pm = pm_map.permute(0, 2, 3, 1).contiguous()  # (B, Hp, Wp, D)
        if id_emb_s16 is not None:
            pm_f = pm_masked.float()
            m0_area = F.interpolate(pm_f, size=(Hp, Wp), mode="area")  # (B, K, Hp, Wp)
            if H % Hp == 0 and W % Wp == 0:
                m0_max = F.max_pool2d(pm_f, kernel_size=(H // Hp, W // Wp), stride=(H // Hp, W // Wp))
            else:
                m0_max = F.adaptive_max_pool2d(pm_f, (Hp, Wp))
            pm_id = torch.einsum("bkhw,bkd->bhwd", m0_area, id_emb_s16.float())
            if id_emb_s16_max is not None:
                pm_id = pm_id + torch.einsum("bkhw,bkd->bhwd", m0_max, id_emb_s16_max.float())
            pm_id = pm_id.to(dtype=x.dtype)
            if id_gamma_s16 is not None:
                pm_id = pm_id * torch.tanh(id_gamma_s16.to(dtype=x.dtype))
            pm = pm + pm_id
        t0 = x[:, :1] + pm.unsqueeze(1) + self.prompt_frame_emb.to(dtype=x.dtype)
        if T > 1:
            t_rest = x[:, 1:] + self.prop_frame_emb.to(dtype=x.dtype)
            return torch.cat([t0, t_rest], dim=1)
        return t0


def _drop_path(x: torch.Tensor, drop_prob: float, training: bool) -> torch.Tensor:
    """Per-sample stochastic depth (zero overhead when `drop_prob <= 0.0` or eval)."""
    if drop_prob <= 0.0 or not training:
        return x
    keep_prob = 1.0 - float(drop_prob)
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)
    mask = x.new_empty(shape).bernoulli_(keep_prob)
    return x * (mask / keep_prob)


class VOSHybridBlock(nn.Module):
    """Pre-RMSNorm residual block wrapping `HyenaND3D` ('H'), `FlashAttention3D` ('A'), `FrameChunkGatedDeltaNet2` ('G'), or `YaadETTTMemoryBlock` ('Y') + `VOSMLP`."""

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        kind: Literal["H", "A", "G", "Y"],
        l_cache: tuple[int, int, int],
        *,
        mlp_type: str = "swiglu",
        head_dim: int = 128,
        qk_norm: bool = True,
        use_3d_rope: bool = True,
        temporal_rope: bool = True,
        rope_mode: Literal["auto", "3d", "2d_spatial", "none"] = "auto",
        fov_norm_rope: bool = False,
        kernel_hidden_dim: int = 64,
        kernel_num_layers: int = 3,
        num_blocks: int = 8,
        film_mode: Literal["none", "patch_mean", "prompt_fg", "external"] = "prompt_fg",
        film_hidden_dim: int = 64,
        film_weight_decay: float = 5e-3,
        causal_temporal: bool = False,
        spatial_temporal_mode: Literal["3d", "2d_plus_1d_bidir", "2d_plus_1d_causal"] = "3d",
        kernel_groups: int = 0,
        short_conv_mode: Literal["3d", "spatial_2d", "separable", "none"] = "3d",
        out_linear_lr_scale: float = 1.0,
        use_value_resid: bool = False,
        asym_kv_pool: bool = False,
        asym_kv_min_hw: int = 24,
        asym_kv_topk_k: int = 0,
        asym_kv_v0_resid_mode: str = "parent_gather",
        use_fp8_sdpa: bool = False,
        use_m3: bool = False,
        use_occ_freeze: bool = False,
        use_gluon_gdn2: bool = True,
        use_gluon_nvfp4_fwd: bool = False,
        nvfp4_save_hpre_fp8: bool = False,
        yaad_heads: int = 8,
        yaad_ns_steps: int = 3,
        yaad_huber_mode: Literal["pseudo", "hard"] = "pseudo",
        drop_path: float = 0.0,
        rms_norm_eps: float = 1e-6,
        hyena_backend: Literal["auto", "triton", "pytorch"] = "auto",
        fft_chunk_size: int = 0,
    ) -> None:
        super().__init__()
        self.kind = kind
        self.d_model = int(d_model)
        self.causal_temporal = bool(causal_temporal)
        self.use_value_resid = bool(use_value_resid) and (kind == "A")
        self.drop_path = float(drop_path)
        self._fa_accepts_salience: bool = False
        self._gdn2_accepts_vis: bool = False
        self._gdn2_accepts_occ_freeze: bool = False
        self._gdn2_qkv_accepts_occ_freeze: bool = False
        self.norm1 = RMSNorm(d_model, eps=rms_norm_eps)
        self.norm1.weight._no_weight_decay = True  # type: ignore[attr-defined]
        if kind == "H":
            hyena_sig = inspect.signature(HyenaND3D.__init__).parameters
            hyena_extra: dict[str, Any] = {}
            if "spatial_temporal_mode" in hyena_sig:
                hyena_extra["spatial_temporal_mode"] = spatial_temporal_mode
            if "kernel_groups" in hyena_sig:
                hyena_extra["kernel_groups"] = int(kernel_groups)
            if "short_conv_mode" in hyena_sig:
                hyena_extra["short_conv_mode"] = short_conv_mode
            if "out_linear_lr_scale" in hyena_sig:
                hyena_extra["out_linear_lr_scale"] = float(out_linear_lr_scale)
            self.mixer: nn.Module = HyenaND3D(
                d_model=d_model,
                l_cache=l_cache,
                kernel_hidden_dim=kernel_hidden_dim,
                kernel_num_layers=kernel_num_layers,
                num_blocks=num_blocks,
                film_mode=film_mode,
                film_hidden_dim=film_hidden_dim,
                film_weight_decay=film_weight_decay,
                causal_temporal=causal_temporal,
                rms_norm_eps=rms_norm_eps,
                backend=hyena_backend,
                fft_chunk_size=fft_chunk_size,
                **hyena_extra,
            )
        elif kind == "A":
            eff_rope_mode = rope_mode
            if eff_rope_mode == "auto":
                if not use_3d_rope:
                    eff_rope_mode = "none"
                elif not temporal_rope:
                    eff_rope_mode = "2d_spatial"
                else:
                    eff_rope_mode = "3d"
            fa_sig = inspect.signature(FlashAttention3D.__init__).parameters
            fa_extra: dict[str, Any] = {}
            if "rope_mode" in fa_sig:
                fa_extra["rope_mode"] = eff_rope_mode
            if "use_3d_rope" in fa_sig:
                fa_extra["use_3d_rope"] = eff_rope_mode != "none"
            if "temporal_rope" in fa_sig:
                fa_extra["temporal_rope"] = eff_rope_mode == "3d"
            if "fov_norm_rope" in fa_sig:
                fa_extra["fov_norm_rope"] = bool(fov_norm_rope)
            if "rope_ref_hw" in fa_sig and fov_norm_rope:
                fa_extra["rope_ref_hw"] = (int(l_cache[1]), int(l_cache[2]))
            if "ref_hw" in fa_sig and fov_norm_rope:
                fa_extra["ref_hw"] = (int(l_cache[1]), int(l_cache[2]))
            if "fov_ref_hw" in fa_sig and fov_norm_rope:
                fa_extra["fov_ref_hw"] = (int(l_cache[1]), int(l_cache[2]))
            if "asym_kv_pool" in fa_sig:
                fa_extra["asym_kv_pool"] = bool(asym_kv_pool)
            if "asym_kv_min_hw" in fa_sig:
                fa_extra["asym_kv_min_hw"] = int(asym_kv_min_hw)
            if "asym_kv_topk_k" in fa_sig and int(asym_kv_topk_k) > 0:
                fa_extra["asym_kv_topk_k"] = int(asym_kv_topk_k)
            if "asym_kv_v0_resid_mode" in fa_sig:
                fa_extra["asym_kv_v0_resid_mode"] = str(asym_kv_v0_resid_mode)
            if "use_fp8_sdpa" in fa_sig:
                fa_extra["use_fp8_sdpa"] = bool(use_fp8_sdpa)
            self.mixer = FlashAttention3D(
                d_model=d_model,
                head_dim=head_dim,
                qk_norm=qk_norm,
                default_grid_thw=l_cache,
                rms_norm_eps=rms_norm_eps,
                backend=hyena_backend,
                **fa_extra,
            )
            self._fa_accepts_salience = bool(
                int(asym_kv_topk_k) > 0
                and "salience_map" in inspect.signature(self.mixer.forward).parameters
            )
        elif kind == "G":
            from second_opt.vos.gdn2 import FrameChunkGatedDeltaNet2

            eff_rope_g = rope_mode
            if eff_rope_g == "auto":
                eff_rope_g = "none" if not use_3d_rope else ("2d_spatial" if not temporal_rope else "3d")
            gdn_sig = inspect.signature(FrameChunkGatedDeltaNet2.__init__).parameters
            gdn_kw: dict[str, Any] = {"d_model": d_model}
            if "head_dim" in gdn_sig:
                gdn_kw["head_dim"] = head_dim
            if "bidirectional" in gdn_sig:
                gdn_kw["bidirectional"] = not bool(causal_temporal)
            if "use_2d_rope" in gdn_sig:
                gdn_kw["use_2d_rope"] = eff_rope_g != "none"
            if "default_grid_thw" in gdn_sig:
                gdn_kw["default_grid_thw"] = l_cache
            if "fov_norm_rope" in gdn_sig:
                gdn_kw["fov_norm_rope"] = bool(fov_norm_rope)
            if "rope_ref_hw" in gdn_sig and fov_norm_rope:
                gdn_kw["rope_ref_hw"] = (int(l_cache[1]), int(l_cache[2]))
            if "rms_norm_eps" in gdn_sig:
                gdn_kw["rms_norm_eps"] = rms_norm_eps
            if "backend" in gdn_sig:
                gdn_kw["backend"] = hyena_backend
            if "use_m3" in gdn_sig:
                gdn_kw["use_m3"] = bool(use_m3)
            if "use_occ_freeze" in gdn_sig and bool(use_occ_freeze):
                gdn_kw["use_occ_freeze"] = True
            if "use_gluon_gdn2" in gdn_sig:
                gdn_kw["use_gluon_gdn2"] = bool(use_gluon_gdn2)
            self.mixer = FrameChunkGatedDeltaNet2(**gdn_kw)
            self._gdn2_accepts_vis = False
            self._gdn2_accepts_occ_freeze = bool(
                bool(use_occ_freeze)
                and "occ_logit" in inspect.signature(self.mixer.forward).parameters
            )
            self._gdn2_qkv_accepts_occ_freeze = bool(
                bool(use_occ_freeze)
                and hasattr(self.mixer, "_forward_from_qkv")
                and "occ_logit" in inspect.signature(self.mixer._forward_from_qkv).parameters
            )
        elif kind == "Y":
            from second_opt.vos.yaad_ettt import YaadETTTMemoryBlock

            eff_rope_y = rope_mode
            if eff_rope_y == "auto":
                eff_rope_y = "none" if not use_3d_rope else ("2d_spatial" if not temporal_rope else "3d")
            eff_yh = int(yaad_heads)
            if d_model % (2 * eff_yh) != 0:
                eff_yh = max(1, d_model // (2 * max(1, min(head_dim, d_model // 2))))
            yaad_hd = d_model // (2 * eff_yh)
            yaad_sig = inspect.signature(YaadETTTMemoryBlock.__init__).parameters
            yaad_kw: dict[str, Any] = {
                "d_model": d_model,
                "yaad_heads": eff_yh,
                "yaad_head_dim": yaad_hd,
                "ns_steps": int(yaad_ns_steps),
                "huber_mode": yaad_huber_mode,
                "use_2d_rope": eff_rope_y != "none",
                "default_grid_thw": l_cache,
                "fov_norm_rope": bool(fov_norm_rope),
                "rms_norm_eps": rms_norm_eps,
                "backend": hyena_backend,
            }
            if "rope_ref_hw" in yaad_sig and fov_norm_rope:
                yaad_kw["rope_ref_hw"] = (int(l_cache[1]), int(l_cache[2]))
            yaad_kw = {k: v for k, v in yaad_kw.items() if k in yaad_sig}
            self.mixer = YaadETTTMemoryBlock(**yaad_kw)
            self._gdn2_accepts_vis = False
        else:
            raise ValueError(f"Unknown block kind={kind!r}; expected 'H', 'A', 'G', or 'Y'")
        if kind != "G":
            self._gdn2_accepts_vis = False

        self._causal_mask_cache: dict[tuple[int, int, str, int | None], torch.Tensor] = {}
        if self.use_value_resid:
            n_kv = int(getattr(self.mixer, "n_kv_heads", max(1, d_model // head_dim)))
            self.v_resid_logit: nn.Parameter | None = nn.Parameter(torch.full((n_kv,), -1.5))
            self.v_resid_logit._no_weight_decay = True  # type: ignore[attr-defined]
        else:
            self.register_parameter("v_resid_logit", None)
        self.norm2 = RMSNorm(d_model, eps=rms_norm_eps)
        self.norm2.weight._no_weight_decay = True  # type: ignore[attr-defined]
        self.mlp = VOSMLP(d_model, d_ff, mlp_type=mlp_type)
        self.mlp._nvfp4_use_gluon_fwd = bool(use_gluon_nvfp4_fwd)  # type: ignore[attr-defined]
        self.mlp._nvfp4_save_hpre_fp8 = bool(nvfp4_save_hpre_fp8)  # type: ignore[attr-defined]

    def _get_block_causal_mask(self, T: int, HW: int, device: torch.device) -> torch.Tensor:
        """Boolean mask `[1, 1, T*HW, T*HW]` where frame t attends strictly to frames 0..t."""
        key = (T, HW, device.type, device.index)
        mask = self._causal_mask_cache.get(key)
        if mask is None:
            t_ids = torch.arange(T, device=device).repeat_interleave(HW)
            mask = (t_ids[:, None] >= t_ids[None, :]).view(1, 1, T * HW, T * HW)
            self._causal_mask_cache[key] = mask
        return mask

    def _apply_norm2_mlp_pair(
        self,
        x_base: torch.Tensor,
        mix_delta: torch.Tensor,
        dp: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run fused `Add+RMSNorm2 + MLP` returning deferred `(x_sum, mlp_delta)` for cross-block `L2` fusion."""
        nv4 = _get_nvfp4_mlp()
        if nv4 is not None and nv4.can_use_fused_add_rmsnorm_nvfp4_mlp(self.norm2, self.mlp, x_base):
            amax_ring = getattr(self.mlp, "_nvfp4_amax_ring", None)
            use_g_bwd = bool(getattr(self.mlp, "_nvfp4_use_gluon_bwd", True))
            use_g_fwd = bool(getattr(self.mlp, "_nvfp4_use_gluon_fwd", False))
            save_fp8 = bool(getattr(self.mlp, "_nvfp4_save_hpre_fp8", False))
            nv4_kw: dict[str, Any] = {
                "eps": float(self.norm2.eps),
                "use_rht": bool(getattr(self.mlp, "_nvfp4_use_rht", True)),
                "use_bwd_sr": bool(getattr(self.mlp, "_nvfp4_use_bwd_sr", True)),
                "use_gluon_bwd": use_g_bwd,
            }
            if amax_ring is not None:
                nv4_kw["amax_ring"] = amax_ring
            _fn_sig = getattr(nv4, "_fused_add_rmsnorm_nvfp4_sig_params", None)
            if _fn_sig is None:
                _fn_sig = frozenset(inspect.signature(nv4.fused_add_rmsnorm_nvfp4_relu2_mlp).parameters)
                nv4._fused_add_rmsnorm_nvfp4_sig_params = _fn_sig  # type: ignore[attr-defined]
            if "use_gluon_fwd" in _fn_sig:
                nv4_kw["use_gluon_fwd"] = use_g_fwd
            if "save_hpre_fp8" in _fn_sig:
                nv4_kw["save_hpre_fp8"] = save_fp8
            x_sum, mlp_out = nv4.fused_add_rmsnorm_nvfp4_relu2_mlp(
                x_base,
                mix_delta,
                self.norm2.weight,
                self.mlp.w1.weight,
                self.mlp.w2.weight,
                **nv4_kw,
            )
            return x_sum, _drop_path(mlp_out, dp, self.training)
        fp8f = _get_fp8_fused()
        if fp8f is not None:
            can_w1, can_full = fp8f.can_use_fused_add_rmsnorm_mlp(self.norm2, self.mlp, x_base)
            if can_full:
                x_sum, mlp_out = fp8f.fused_add_rmsnorm_relu2_mxfp8_mlp(
                    x_base,
                    mix_delta,
                    self.norm2.weight,
                    self.mlp.w1.weight,
                    self.mlp.w2.weight,
                    eps=float(self.norm2.eps),
                )
                return x_sum, _drop_path(mlp_out, dp, self.training)
            if can_w1:
                x_sum, h_pre = fp8f.fused_add_rmsnorm_linear_mxfp8(
                    x_base,
                    mix_delta,
                    self.norm2.weight,
                    self.mlp.w1.weight,
                    eps=float(self.norm2.eps),
                )
                mlp_out = self.mlp.w2(_relu2(h_pre))
                return x_sum, _drop_path(mlp_out, dp, self.training)
        x_sum, h2 = self.norm2.add_norm(x_base, mix_delta)
        return x_sum, _drop_path(self.mlp(h2), dp, self.training)

    def _apply_norm2_mlp(
        self,
        x_base: torch.Tensor,
        mix_delta: torch.Tensor,
        dp: float,
    ) -> torch.Tensor:
        x_sum, mlp_delta = self._apply_norm2_mlp_pair(x_base, mix_delta, dp)
        return x_sum + mlp_delta

    def _make_q1_wo_fn(self, x_ref: torch.Tensor, M: int) -> Any:
        nv4q = _get_nvfp4_qkv()
        if nv4q is None or not nv4q.can_use_nvfp4_qkv(self, x_ref, M, require_qkv=False):
            return None
        use_delayed = bool(getattr(self, "_nvfp4_qkv_delayed_amax", True))
        ring = getattr(self, "_nvfp4_qkv_amax_ring", None) if use_delayed else None
        rot = bool(use_delayed and ring is not None and not getattr(self, "_nvfp4_qkv_ring_rotated_this_step", False))
        use_rht = bool(getattr(self, "_nvfp4_qkv_use_rht", True))
        use_bwd_sr = bool(getattr(self, "_nvfp4_qkv_use_bwd_sr", True))
        w_o = self.mixer.wo.weight
        return lambda y_in: nv4q.nvfp4_linear_q1(
            y_in,
            w_o,
            amax_ring=ring,
            rotate_ring=rot,
            use_rht=use_rht,
            use_bwd_sr=use_bwd_sr,
            use_delayed_amax=use_delayed,
        )

    def _make_q1_bhld_wo_fn(self, x_ref: torch.Tensor, M: int) -> Any:
        nv4q = _get_nvfp4_qkv()
        if nv4q is None or not nv4q.can_use_nvfp4_qkv(self, x_ref, M, require_qkv=False):
            return None
        hd = int(getattr(self.mixer, "head_dim", 0))
        if hd <= 0 or (hd % 64 != 0) or int(getattr(self.mixer, "d_attn", 0)) != int(self.mixer.wo.in_features):
            return None
        use_delayed = bool(getattr(self, "_nvfp4_qkv_delayed_amax", True))
        ring = getattr(self, "_nvfp4_qkv_amax_ring", None) if use_delayed else None
        rot = bool(use_delayed and ring is not None and not getattr(self, "_nvfp4_qkv_ring_rotated_this_step", False))
        use_rht = bool(getattr(self, "_nvfp4_qkv_use_rht", True))
        use_bwd_sr = bool(getattr(self, "_nvfp4_qkv_use_bwd_sr", True))
        w_o = self.mixer.wo.weight
        return lambda attn_bhld: nv4q.fused_bhld_out_proj_nvfp4(
            attn_bhld,
            w_o,
            amax_ring=ring,
            rotate_ring=rot,
            use_rht=use_rht,
            use_bwd_sr=use_bwd_sr,
            use_delayed_amax=use_delayed,
        )

    def _can_run_asym_topk_salience(
        self,
        thw: tuple[int, int, int] | None,
        n_prefix_tokens: int,
        attn_mask: torch.Tensor | None,
        salience_map: torch.Tensor | None,
    ) -> bool:
        """True iff this `'A'` block should execute AsymKV-TopK with caller `salience_map`."""
        if (
            self.kind != "A"
            or salience_map is None
            or not getattr(self, "_fa_accepts_salience", False)
            or thw is None
            or int(thw[0]) <= 1
            or not bool(getattr(self.mixer, "asym_kv_pool", False))
            or int(getattr(self.mixer, "asym_kv_stride", 1)) <= 1
            or int(getattr(self.mixer, "asym_kv_topk_k", 0)) <= 0
            or min(int(thw[1]), int(thw[2])) < int(getattr(self.mixer, "asym_kv_min_hw", 24))
            or getattr(self.mixer, "wk", None) is None
            or getattr(self.mixer, "wv", None) is None
        ):
            return False
        if attn_mask is not None:
            s = int(self.mixer.asym_kv_stride)
            H_k = (int(thw[1]) + s - 1) // s
            W_k = (int(thw[2]) + s - 1) // s
            k_eff = min(int(self.mixer.asym_kv_topk_k), int(thw[1]) * int(thw[2]))
            L_kv_expected = int(n_prefix_tokens) + int(thw[1]) * int(thw[2]) + (int(thw[0]) - 1) * (H_k * W_k + k_eff)
            if attn_mask.shape[-1] != L_kv_expected:
                return False
        return True

    def _forward_fa_asym_topk(
        self,
        h_flat: torch.Tensor,
        x_sum_ref: torch.Tensor,
        *,
        B: int,
        L: int,
        thw: tuple[int, int, int],
        is_5d: bool,
        n_prefix_tokens: int,
        attn_mask: torch.Tensor | None,
        salience_map: torch.Tensor,
        v0_resid: torch.Tensor | None,
        v_resid_lambda: torch.Tensor | None,
        return_kv: bool,
    ) -> Any:
        """Execute `'A'`-block `AsymKV-TopK` (`salience_map != None`) with NVFP4 `wq` + `bhld_wo_fn` and MXFP8 `wk/wv`."""
        M = B * L
        x_kv, kv_cs, topk_idx = self.mixer.build_asym_kv_topk(
            h_flat,
            salience_map,
            B,
            thw,
            n_prefix_tokens,
            k_per_frame=self.mixer.asym_kv_topk_k,
            stride=self.mixer.asym_kv_stride,
            return_topk_idx=True,
        )
        eff_v0 = v0_resid
        if eff_v0 is not None:
            eff_v0 = self.mixer.build_v0_asym_topk(
                eff_v0,
                topk_idx,
                B,
                thw,
                n_prefix_tokens,
                stride=self.mixer.asym_kv_stride,
                mode=self.mixer.asym_kv_v0_resid_mode,
            )
        nv4q = _get_nvfp4_qkv()
        if nv4q is not None and nv4q.can_use_nvfp4_qkv(self, h_flat, M, require_qkv=True):
            use_delayed = bool(getattr(self, "_nvfp4_qkv_delayed_amax", True))
            q_ring: torch.Tensor | None = None
            if use_delayed:
                q_ring = getattr(self, "_nvfp4_salience_wq_amax_ring", None)
                if q_ring is None or q_ring.device != h_flat.device:
                    q_ring = nv4q.create_nvfp4_qkv_amax_ring(h_flat.device)
                    self._nvfp4_salience_wq_amax_ring = q_ring
            q_flat = nv4q.nvfp4_linear_q1(
                h_flat,
                self.mixer.wq.weight,
                amax_ring=q_ring,
                rotate_ring=bool(use_delayed and q_ring is not None),
                use_rht=bool(getattr(self, "_nvfp4_qkv_use_rht", True)),
                use_bwd_sr=bool(getattr(self, "_nvfp4_qkv_use_bwd_sr", True)),
                use_delayed_amax=use_delayed,
            )
        else:
            q_flat = self.mixer.wq(h_flat)
        # §5.1 AsymKV invariant: pooled+TopK K/V projections stay strictly MXFP8!
        k_flat = self.mixer.wk(x_kv)
        v_flat = self.mixer.wv(x_kv)
        bhld_wo_fn = self._make_q1_bhld_wo_fn(x_sum_ref, M)
        return self.mixer._forward_from_qkv(
            q_flat,
            k_flat,
            v_flat,
            B=B,
            L=L,
            thw=thw,
            is_5d=is_5d,
            is_causal=None,
            attn_mask=attn_mask,
            n_prefix_tokens=n_prefix_tokens,
            return_kv=return_kv,
            v0_resid=eff_v0,
            v_resid_lambda=v_resid_lambda,
            kv_cos_sin=kv_cs,
            bhld_wo_fn=bhld_wo_fn,
        )

    def _run_norm1_qkv_pending(
        self,
        x_base: torch.Tensor,
        pending_res: torch.Tensor | None,
        *,
        thw: tuple[int, int, int] | None,
        n_prefix_tokens: int,
        return_y: bool,
        attn_mask: torch.Tensor | None = None,
        salience_map: torch.Tensor | None = None,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        bool,
    ]:
        """Execute native `S14` `(Add+)RMSNorm1 + QKV` (`Q1` NVFP4 -> `L2` MXFP8 -> BF16 fallback)."""
        self._nvfp4_qkv_ring_rotated_this_step = False
        # When AsymKV-TopK salience is active on deep 'A' blocks, compute (Add+)RMSNorm1 and run
        # `_forward_fa_asym_topk` so TopK unpooled gather + NVFP4 `wq` + NVFP4 `bhld_wo_fn` all stay active!
        if self._can_run_asym_topk_salience(thw, n_prefix_tokens, attn_mask, salience_map):
            if pending_res is not None:
                x_sum, h = self.norm1.add_norm(x_base, pending_res)
            else:
                x_sum = x_base
                h = self.norm1(x_base)
            return x_sum, h, None, None, None, False
        M = int(x_base.numel() // max(int(x_base.shape[-1]), 1))
        nv4q = _get_nvfp4_qkv()

        if (
            self.kind == "A"
            and thw is not None
            and nv4q is not None
            and nv4q.can_use_l2_rmsnorm_asym_qkv(
                self.norm1, self.mixer, x_base, thw=thw, n_prefix_tokens=n_prefix_tokens, attn_mask=attn_mask
            )
        ):
            B, L, D = (
                x_base.shape
                if x_base.ndim == 3
                else (x_base.shape[0], int(thw[0]) * int(thw[1]) * int(thw[2]), x_base.shape[-1])
            )
            x_3d = x_base if x_base.ndim == 3 else x_base.reshape(B, L, D)
            r_3d = (
                (pending_res if pending_res.ndim == 3 else pending_res.reshape(B, L, D))
                if pending_res is not None
                else None
            )
            asym_stride = int(getattr(self.mixer, "asym_kv_stride", 2))
            if nv4q.can_use_nvfp4_qkv(self, x_3d, M, require_qkv=True):
                use_delayed = bool(getattr(self, "_nvfp4_qkv_delayed_amax", True))
                ring = getattr(self, "_nvfp4_qkv_amax_ring", None) if use_delayed else None
                self._nvfp4_qkv_ring_rotated_this_step = bool(use_delayed and ring is not None)
                x_sum_3d, q, k, v = nv4q.fused_add_rmsnorm_asym_q_nvfp4_kv_mxfp8(
                    x_3d,
                    r_3d,
                    self.norm1.weight,
                    self.mixer.wq.weight,
                    self.mixer.wk.weight,
                    self.mixer.wv.weight,
                    thw=thw,
                    n_prefix_tokens=n_prefix_tokens,
                    stride=asym_stride,
                    amax_ring=ring,
                    eps=float(self.norm1.eps),
                    use_rht=bool(getattr(self, "_nvfp4_qkv_use_rht", True)),
                    use_bwd_sr=bool(getattr(self, "_nvfp4_qkv_use_bwd_sr", True)),
                    use_delayed_amax=use_delayed,
                )
            else:
                x_sum_3d, q, k, v = nv4q.fused_add_rmsnorm_asym_kv_qkv_mxfp8(
                    x_3d,
                    r_3d,
                    self.norm1.weight,
                    self.mixer.wq.weight,
                    self.mixer.wk.weight,
                    self.mixer.wv.weight,
                    thw=thw,
                    n_prefix_tokens=n_prefix_tokens,
                    stride=asym_stride,
                    eps=float(self.norm1.eps),
                )
            x_sum = x_sum_3d if x_base.ndim == 3 else x_sum_3d.view(x_base.shape)
            return x_sum, None, q, k, v, True

        if nv4q is not None and nv4q.can_use_l2_rmsnorm_qkv(self.norm1, self.mixer, x_base, thw=thw):
            if nv4q.can_use_nvfp4_qkv(self, x_base, M, require_qkv=True):
                use_delayed = bool(getattr(self, "_nvfp4_qkv_delayed_amax", True))
                ring = getattr(self, "_nvfp4_qkv_amax_ring", None) if use_delayed else None
                self._nvfp4_qkv_ring_rotated_this_step = bool(use_delayed and ring is not None)
                x_sum, h_opt, q, k, v = nv4q.fused_add_rmsnorm_shared_qkv_nvfp4(
                    x_base,
                    pending_res,
                    self.norm1.weight,
                    self.mixer.wq.weight,
                    self.mixer.wk.weight,
                    self.mixer.wv.weight,
                    amax_ring=ring,
                    eps=float(self.norm1.eps),
                    return_y=return_y,
                    use_rht=bool(getattr(self, "_nvfp4_qkv_use_rht", True)),
                    use_bwd_sr=bool(getattr(self, "_nvfp4_qkv_use_bwd_sr", True)),
                    use_delayed_amax=use_delayed,
                )
            else:
                x_sum, h_opt, q, k, v = nv4q.fused_add_rmsnorm_shared_qkv_mxfp8(
                    x_base,
                    pending_res,
                    self.norm1.weight,
                    self.mixer.wq.weight,
                    self.mixer.wk.weight,
                    self.mixer.wv.weight,
                    eps=float(self.norm1.eps),
                    return_y=return_y,
                )
            return x_sum, h_opt, q, k, v, False

        if nv4q is None and pending_res is None:
            fp8f = _get_fp8_fused()
            if fp8f is not None:
                if (
                    self.kind == "A"
                    and thw is not None
                    and fp8f.can_use_fused_rmsnorm_asym_qkv(
                        self.norm1, self.mixer, x_base, thw=thw, n_prefix_tokens=n_prefix_tokens, attn_mask=attn_mask
                    )
                ):
                    B, L, D = (
                        x_base.shape
                        if x_base.ndim == 3
                        else (x_base.shape[0], int(thw[0]) * int(thw[1]) * int(thw[2]), x_base.shape[-1])
                    )
                    x_3d = x_base if x_base.ndim == 3 else x_base.reshape(B, L, D)
                    q, k, v = fp8f.fused_rmsnorm_asym_kv_qkv_mxfp8(
                        x_3d,
                        self.norm1.weight,
                        self.mixer.wq.weight,
                        self.mixer.wk.weight,
                        self.mixer.wv.weight,
                        thw=thw,
                        n_prefix_tokens=n_prefix_tokens,
                        stride=int(getattr(self.mixer, "asym_kv_stride", 2)),
                        eps=float(self.norm1.eps),
                    )
                    return x_base, None, q, k, v, True
                if fp8f.can_use_fused_rmsnorm_qkv(self.norm1, self.mixer, x_base, thw=thw):
                    h_opt, q, k, v = fp8f.fused_rmsnorm_shared_qkv_mxfp8(
                        x_base,
                        self.norm1.weight,
                        self.mixer.wq.weight,
                        self.mixer.wk.weight,
                        self.mixer.wv.weight,
                        eps=float(self.norm1.eps),
                        return_y=return_y,
                    )
                    return x_base, h_opt, q, k, v, False

        if pending_res is not None:
            x_sum, h = self.norm1.add_norm(x_base, pending_res)
        else:
            x_sum = x_base
            h = self.norm1(x_base)
        return x_sum, h, None, None, None, False

    def forward_flat_registers_pending(
        self,
        x_cat: torch.Tensor,
        pending_res: torch.Tensor | None = None,
        *,
        grid_thw: tuple[int, int, int],
        n_prefix_tokens: int,
        prompt_mask: torch.Tensor | None = None,
        v0_resid: torch.Tensor | None = None,
        occ_logit: torch.Tensor | None = None,
        salience_map: torch.Tensor | None = None,
        return_kv: bool = False,
        defer_output_residual: bool = False,
        return_x_in_sum: bool = False,
    ) -> Any:
        """Execute a `'G'`, `'Y'`, or `'A'` block on `[B, R + L, C]` with optional incoming & outgoing deferred residuals (`S14 L2 + Q1`)."""
        if self.kind == "H":
            raise ValueError("forward_flat_registers_pending is only valid for kind in ('G', 'Y', 'A')")
        B, L_cat, C = x_cat.shape
        T, H, W = int(grid_thw[0]), int(grid_thw[1]), int(grid_thw[2])
        R = int(n_prefix_tokens)
        dp = self.drop_path
        kv_out: tuple[torch.Tensor, torch.Tensor] | None = None
        need_h = self.kind in ("G", "Y")
        M = B * L_cat

        x_sum, h_cat, q_flat, k_flat, v_flat, used_asym = self._run_norm1_qkv_pending(
            x_cat,
            pending_res,
            thw=(T, H, W),
            n_prefix_tokens=R,
            return_y=need_h,
            attn_mask=None,
            salience_map=salience_map,
        )
        if self.kind == "G":
            use_occ_qkv = occ_logit is not None and self._gdn2_qkv_accepts_occ_freeze
            use_occ_fwd = occ_logit is not None and self._gdn2_accepts_occ_freeze
            if q_flat is not None and (not use_occ_fwd or use_occ_qkv):
                assert h_cat is not None and k_flat is not None and v_flat is not None
                wo_fn = self._make_q1_wo_fn(x_sum, M)
                g_qkv_kw: dict[str, Any] = {}
                if use_occ_qkv:
                    g_qkv_kw["occ_logit"] = occ_logit
                mix_cat_raw = self.mixer._forward_from_qkv(
                    h_cat,
                    q_flat,
                    k_flat,
                    v_flat,
                    B=B,
                    L=L_cat,
                    thw=(T, H, W),
                    is_5d=False,
                    n_prefix_tokens=R,
                    wo_fn=wo_fn,
                    **g_qkv_kw,
                )
            else:
                assert h_cat is not None
                g_fwd_kw: dict[str, Any] = {}
                if use_occ_fwd:
                    g_fwd_kw["occ_logit"] = occ_logit
                mix_cat_raw = self.mixer(h_cat, grid_thw=(T, H, W), n_prefix_tokens=R, **g_fwd_kw)
        elif self.kind == "Y":
            if q_flat is not None:
                assert h_cat is not None and k_flat is not None and v_flat is not None
                mix_cat_raw = self.mixer._forward_from_qkv(
                    h_cat,
                    q_flat,
                    k_flat,
                    v_flat,
                    B=B,
                    L=L_cat,
                    thw=(T, H, W),
                    is_5d=False,
                    n_prefix_tokens=R,
                    prompt_mask=prompt_mask,
                )
            else:
                assert h_cat is not None
                mix_cat_raw = self.mixer(
                    h_cat, grid_thw=(T, H, W), n_prefix_tokens=R, prompt_mask=prompt_mask
                )
        else:
            fa_kw_r: dict[str, Any] = {"grid_thw": (T, H, W), "n_prefix_tokens": R}
            if self.use_value_resid and v0_resid is not None:
                fa_kw_r["v0_resid"] = v0_resid
                fa_kw_r["v_resid_lambda"] = self.v_resid_logit
            if salience_map is not None and self._fa_accepts_salience:
                fa_kw_r["salience_map"] = salience_map
            if q_flat is not None:
                assert k_flat is not None and v_flat is not None
                kv_cs = (
                    self.mixer._get_asym_kv_rope((T, H, W), x_cat.device, stride=self.mixer.asym_kv_stride, t_offset=0)
                    if (used_asym and self.mixer.use_3d_rope)
                    else None
                )
                bhld_wo_fn = self._make_q1_bhld_wo_fn(x_sum, M)
                fa_res_r = self.mixer._forward_from_qkv(
                    q_flat,
                    k_flat,
                    v_flat,
                    B=B,
                    L=L_cat,
                    thw=(T, H, W),
                    is_5d=False,
                    is_causal=None,
                    attn_mask=None,
                    n_prefix_tokens=R,
                    return_kv=return_kv,
                    v0_resid=fa_kw_r.get("v0_resid"),
                    v_resid_lambda=fa_kw_r.get("v_resid_lambda"),
                    kv_cos_sin=kv_cs,
                    bhld_wo_fn=bhld_wo_fn,
                )
                if return_kv:
                    mix_cat_raw, kv_out = fa_res_r
                else:
                    mix_cat_raw = fa_res_r
            else:
                assert h_cat is not None
                if self._can_run_asym_topk_salience((T, H, W), R, None, salience_map):
                    assert salience_map is not None
                    fa_res_r = self._forward_fa_asym_topk(
                        h_cat,
                        x_sum,
                        B=B,
                        L=L_cat,
                        thw=(T, H, W),
                        is_5d=False,
                        n_prefix_tokens=R,
                        attn_mask=None,
                        salience_map=salience_map,
                        v0_resid=fa_kw_r.get("v0_resid"),
                        v_resid_lambda=fa_kw_r.get("v_resid_lambda"),
                        return_kv=return_kv,
                    )
                    if return_kv:
                        mix_cat_raw, kv_out = fa_res_r
                    else:
                        mix_cat_raw = fa_res_r
                elif return_kv:
                    mix_cat_raw, kv_out = self.mixer(h_cat, return_kv=True, **fa_kw_r)
                else:
                    mix_cat_raw = self.mixer(h_cat, **fa_kw_r)

        mix_cat = _drop_path(mix_cat_raw, dp, self.training)
        out_base, out_delta = self._apply_norm2_mlp_pair(x_sum, mix_cat, dp)
        out_val: Any = (out_base, out_delta) if defer_output_residual else (out_base + out_delta)
        if return_x_in_sum:
            return (out_val, kv_out, x_sum) if return_kv else (out_val, x_sum)
        return (out_val, kv_out) if return_kv else out_val

    def forward_flat_registers(
        self,
        x_cat: torch.Tensor,
        *,
        grid_thw: tuple[int, int, int],
        n_prefix_tokens: int,
        prompt_mask: torch.Tensor | None = None,
        v0_resid: torch.Tensor | None = None,
        occ_logit: torch.Tensor | None = None,
        salience_map: torch.Tensor | None = None,
        return_kv: bool = False,
    ) -> Any:
        """Execute a `'G'`, `'Y'`, or `'A'` block directly on pre-concatenated `[B, R + L, C]` tokens (`S5b`)."""
        return self.forward_flat_registers_pending(
            x_cat,
            None,
            grid_thw=grid_thw,
            n_prefix_tokens=n_prefix_tokens,
            prompt_mask=prompt_mask,
            v0_resid=v0_resid,
            occ_logit=occ_logit,
            salience_map=salience_map,
            return_kv=return_kv,
            defer_output_residual=False,
        )

    def forward_5d_pending(
        self,
        x: torch.Tensor,
        pending_res: torch.Tensor | None = None,
        *,
        prompt_mask: torch.Tensor | None = None,
        conditioning: torch.Tensor | None = None,
        registers: torch.Tensor | None = None,
        v0_resid: torch.Tensor | None = None,
        vis_gate: torch.Tensor | None = None,
        occ_logit: torch.Tensor | None = None,
        salience_map: torch.Tensor | None = None,
        return_kv: bool = False,
        defer_output_residual: bool = False,
        return_x_in_sum: bool = False,
    ) -> Any:
        """Execute a 5D `'H'`, `'G'`, `'Y'`, or `'A'` block with optional incoming & outgoing deferred residuals (`S14 L2 + Q1`)."""
        dp = self.drop_path
        kv_out: tuple[torch.Tensor, torch.Tensor] | None = None

        if registers is not None and self.kind != "H":
            B, T, H, W, C = x.shape
            R = registers.shape[1]
            if pending_res is not None:
                nv4q = _get_nvfp4_qkv()
                if nv4q is not None and registers.is_cuda and x.is_cuda and pending_res.is_cuda:
                    x_cat = nv4q.fused_add_cat_prefix(
                        registers, x.reshape(B, T * H * W, C), pending_res.reshape(B, T * H * W, C)
                    )
                else:
                    x_cat = torch.cat([registers, (x + pending_res).reshape(B, T * H * W, C)], dim=1)
            else:
                x_cat = torch.cat([registers, x.reshape(B, T * H * W, C)], dim=1)
            if self.kind == "G" and self._gdn2_accepts_vis and vis_gate is not None:
                h_cat = self.norm1(x_cat)
                g_vis_kw: dict[str, Any] = {"vis_gate": vis_gate}
                if occ_logit is not None and self._gdn2_accepts_occ_freeze:
                    g_vis_kw["occ_logit"] = occ_logit
                mix_raw = self.mixer(h_cat, grid_thw=(T, H, W), n_prefix_tokens=R, **g_vis_kw)
                mix_cat = _drop_path(mix_raw, dp, self.training)
                out_base, out_delta = self._apply_norm2_mlp_pair(x_cat, mix_cat, dp)
                x_in_s = x_cat if return_x_in_sum else None
                if defer_output_residual:
                    x_out: Any = (out_base[:, R:].view(B, T, H, W, C), out_delta[:, R:].view(B, T, H, W, C))
                    reg_out = out_base[:, :R] + out_delta[:, :R]
                else:
                    out_cat = out_base + out_delta
                    x_out = out_cat[:, R:].view(B, T, H, W, C)
                    reg_out = out_cat[:, :R]
            else:
                res_cat = self.forward_flat_registers_pending(
                    x_cat,
                    None,
                    grid_thw=(T, H, W),
                    n_prefix_tokens=R,
                    prompt_mask=prompt_mask,
                    v0_resid=v0_resid,
                    occ_logit=occ_logit,
                    salience_map=salience_map,
                    return_kv=return_kv,
                    defer_output_residual=defer_output_residual,
                    return_x_in_sum=return_x_in_sum,
                )
                if return_x_in_sum:
                    if return_kv:
                        out_cat, kv_out, x_in_s = res_cat
                    else:
                        out_cat, x_in_s = res_cat
                else:
                    if return_kv:
                        out_cat, kv_out = res_cat
                    else:
                        out_cat = res_cat
                    x_in_s = None
                if defer_output_residual:
                    out_base, out_delta = out_cat
                    x_out = (out_base[:, R:].view(B, T, H, W, C), out_delta[:, R:].view(B, T, H, W, C))
                    reg_out = out_base[:, :R] + out_delta[:, :R]
                else:
                    x_out = out_cat[:, R:].view(B, T, H, W, C)
                    reg_out = out_cat[:, :R]
            if return_x_in_sum:
                x_in_5d = x_in_s[:, R:].view(B, T, H, W, C) if x_in_s is not None else x
                return (x_out, reg_out, kv_out, x_in_5d) if return_kv else (x_out, reg_out, x_in_5d)
            return (x_out, reg_out, kv_out) if return_kv else (x_out, reg_out)

        if self.kind == "H":
            need_h = getattr(self.mixer, "film_mode", "none") != "none"
            M = int(x.numel() // max(int(x.shape[-1]), 1))
            x_sum, h_5d, q_p, k_p, v_p, _ = self._run_norm1_qkv_pending(
                x, pending_res, thw=None, n_prefix_tokens=0, return_y=need_h, attn_mask=None
            )
            if q_p is not None:
                assert k_p is not None and v_p is not None
                wo_fn = self._make_q1_wo_fn(x_sum, M)
                mix_raw = self.mixer._forward_from_qkv(
                    h_5d, q_p, k_p, v_p, prompt_mask=prompt_mask, conditioning=conditioning, wo_fn=wo_fn
                )
            else:
                assert h_5d is not None
                mix_raw = self.mixer(h_5d, prompt_mask=prompt_mask, conditioning=conditioning)
            mix_out = _drop_path(mix_raw, dp, self.training)
            out_base, out_delta = self._apply_norm2_mlp_pair(x_sum, mix_out, dp)
            out_val: Any = (out_base, out_delta) if defer_output_residual else (out_base + out_delta)
            if registers is not None:
                if return_x_in_sum:
                    return (out_val, registers, None, x_sum) if return_kv else (out_val, registers, x_sum)
                return (out_val, registers, None) if return_kv else (out_val, registers)
            if return_x_in_sum:
                return (out_val, None, x_sum) if return_kv else (out_val, x_sum)
            return (out_val, None) if return_kv else out_val

        # Non-register 'G', 'Y', or 'A' on 5D input
        B, T, H, W, C = x.shape
        L = T * H * W
        M = B * L
        x_flat = x.reshape(B, L, C)
        r_flat = pending_res.reshape(B, L, C) if pending_res is not None else None
        if self.kind == "G":
            use_occ_qkv = occ_logit is not None and self._gdn2_qkv_accepts_occ_freeze
            use_occ_fwd = occ_logit is not None and self._gdn2_accepts_occ_freeze
            if self._gdn2_accepts_vis and vis_gate is not None:
                x_sum, h_5d = self.norm1.add_norm(x, pending_res) if pending_res is not None else (x, self.norm1(x))
                g_vis_kw5: dict[str, Any] = {"vis_gate": vis_gate}
                if use_occ_fwd:
                    g_vis_kw5["occ_logit"] = occ_logit
                mix_raw = self.mixer(h_5d, **g_vis_kw5)
            else:
                x_sum_f, h_f, q_f, k_f, v_f, _ = self._run_norm1_qkv_pending(
                    x_flat, r_flat, thw=(T, H, W), n_prefix_tokens=0, return_y=True, attn_mask=None
                )
                x_sum = x_sum_f.view(B, T, H, W, C)
                if q_f is not None and (not use_occ_fwd or use_occ_qkv):
                    assert h_f is not None and k_f is not None and v_f is not None
                    wo_fn = self._make_q1_wo_fn(x_sum_f, M)
                    g_qkv_kw5: dict[str, Any] = {}
                    if use_occ_qkv:
                        g_qkv_kw5["occ_logit"] = occ_logit
                    mix_raw = self.mixer._forward_from_qkv(
                        h_f,
                        q_f,
                        k_f,
                        v_f,
                        B=B,
                        L=L,
                        thw=(T, H, W),
                        is_5d=True,
                        n_prefix_tokens=0,
                        wo_fn=wo_fn,
                        **g_qkv_kw5,
                    )
                else:
                    assert h_f is not None
                    g_fwd_kw5: dict[str, Any] = {}
                    if use_occ_fwd:
                        g_fwd_kw5["occ_logit"] = occ_logit
                    mix_raw = self.mixer(h_f.view(B, T, H, W, C), **g_fwd_kw5)
        elif self.kind == "Y":
            x_sum_f, h_f, q_f, k_f, v_f, _ = self._run_norm1_qkv_pending(
                x_flat, r_flat, thw=(T, H, W), n_prefix_tokens=0, return_y=True, attn_mask=None
            )
            x_sum = x_sum_f.view(B, T, H, W, C)
            if q_f is not None:
                assert h_f is not None and k_f is not None and v_f is not None
                mix_raw = self.mixer._forward_from_qkv(
                    h_f,
                    q_f,
                    k_f,
                    v_f,
                    B=B,
                    L=L,
                    thw=(T, H, W),
                    is_5d=True,
                    n_prefix_tokens=0,
                    prompt_mask=prompt_mask,
                )
            else:
                assert h_f is not None
                mix_raw = self.mixer(h_f.view(B, T, H, W, C), prompt_mask=prompt_mask)
        else:
            fa_kw: dict[str, Any] = {}
            if self.causal_temporal and T > 1:
                fa_kw["attn_mask"] = self._get_block_causal_mask(T, H * W, x.device)
            if self.use_value_resid and v0_resid is not None:
                fa_kw["v0_resid"] = v0_resid
                fa_kw["v_resid_lambda"] = self.v_resid_logit
            if salience_map is not None and self._fa_accepts_salience:
                fa_kw["salience_map"] = salience_map
            x_sum_f, h_f, q_f, k_f, v_f, used_asym = self._run_norm1_qkv_pending(
                x_flat,
                r_flat,
                thw=(T, H, W),
                n_prefix_tokens=0,
                return_y=False,
                attn_mask=fa_kw.get("attn_mask"),
                salience_map=salience_map,
            )
            x_sum = x_sum_f.view(B, T, H, W, C)
            if q_f is not None:
                assert k_f is not None and v_f is not None
                kv_cs = (
                    self.mixer._get_asym_kv_rope((T, H, W), x_flat.device, stride=self.mixer.asym_kv_stride, t_offset=0)
                    if (used_asym and self.mixer.use_3d_rope)
                    else None
                )
                bhld_wo_fn = self._make_q1_bhld_wo_fn(x_sum_f, M)
                fa_res = self.mixer._forward_from_qkv(
                    q_f,
                    k_f,
                    v_f,
                    B=B,
                    L=L,
                    thw=(T, H, W),
                    is_5d=True,
                    is_causal=None,
                    attn_mask=fa_kw.get("attn_mask"),
                    n_prefix_tokens=0,
                    return_kv=return_kv,
                    v0_resid=fa_kw.get("v0_resid"),
                    v_resid_lambda=fa_kw.get("v_resid_lambda"),
                    kv_cos_sin=kv_cs,
                    bhld_wo_fn=bhld_wo_fn,
                )
                if return_kv:
                    mix_raw, kv_out = fa_res
                else:
                    mix_raw = fa_res
            else:
                assert h_f is not None
                if self._can_run_asym_topk_salience((T, H, W), 0, fa_kw.get("attn_mask"), salience_map):
                    assert salience_map is not None
                    fa_res = self._forward_fa_asym_topk(
                        h_f,
                        x_sum_f,
                        B=B,
                        L=L,
                        thw=(T, H, W),
                        is_5d=True,
                        n_prefix_tokens=0,
                        attn_mask=fa_kw.get("attn_mask"),
                        salience_map=salience_map,
                        v0_resid=fa_kw.get("v0_resid"),
                        v_resid_lambda=fa_kw.get("v_resid_lambda"),
                        return_kv=return_kv,
                    )
                    if return_kv:
                        mix_raw, kv_out = fa_res
                    else:
                        mix_raw = fa_res
                elif return_kv:
                    mix_raw, kv_out = self.mixer(h_f.view(B, T, H, W, C), return_kv=True, **fa_kw)
                else:
                    mix_raw = self.mixer(h_f.view(B, T, H, W, C), **fa_kw)

        mix_out = _drop_path(mix_raw, dp, self.training)
        out_base, out_delta = self._apply_norm2_mlp_pair(x_sum, mix_out, dp)
        out_val = (out_base, out_delta) if defer_output_residual else (out_base + out_delta)
        if return_x_in_sum:
            return (out_val, kv_out, x_sum) if return_kv else (out_val, x_sum)
        return (out_val, kv_out) if return_kv else out_val

    def forward(
        self,
        x: torch.Tensor,
        *,
        prompt_mask: torch.Tensor | None = None,
        conditioning: torch.Tensor | None = None,
        registers: torch.Tensor | None = None,
        v0_resid: torch.Tensor | None = None,
        vis_gate: torch.Tensor | None = None,
        occ_logit: torch.Tensor | None = None,
        salience_map: torch.Tensor | None = None,
        return_kv: bool = False,
    ) -> Any:
        return self.forward_5d_pending(
            x,
            None,
            prompt_mask=prompt_mask,
            conditioning=conditioning,
            registers=registers,
            v0_resid=v0_resid,
            vis_gate=vis_gate,
            occ_logit=occ_logit,
            salience_map=salience_map,
            return_kv=return_kv,
            defer_output_residual=False,
        )


class MHC2ResidualMix(nn.Module):
    """Exact 2-stream closed-form doubly-stochastic Manifold-Constrained Hyper-Connection (`mHC-2`).

    Mixing matrix `[[1-p, p], [p, 1-p]]` (`p = sigmoid(swap_logit)`, init `-3.0`) has exact
    spectral norm `1.0` with zero Sinkhorn iterations and only 3 scalars per block.
    """

    def __init__(self, swap_init: float = -3.0) -> None:
        super().__init__()
        self.swap_logit = nn.Parameter(torch.tensor(float(swap_init)))
        self.read_logit = nn.Parameter(torch.tensor(0.0))
        self.write_logit = nn.Parameter(torch.tensor(0.0))
        self.swap_logit._no_weight_decay = True  # type: ignore[attr-defined]
        self.read_logit._no_weight_decay = True  # type: ignore[attr-defined]
        self.write_logit._no_weight_decay = True  # type: ignore[attr-defined]

    def read(self, s0: torch.Tensor, s1: torch.Tensor) -> torch.Tensor:
        wr = torch.sigmoid(self.read_logit).to(dtype=s0.dtype)
        return wr * s0 + (1.0 - wr) * s1

    def mix_and_write(
        self, s0: torch.Tensor, s1: torch.Tensor, delta: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        p = torch.sigmoid(self.swap_logit).to(dtype=s0.dtype)
        ww = torch.sigmoid(self.write_logit).to(dtype=s0.dtype)
        m0 = (1.0 - p) * s0 + p * s1
        m1 = p * s0 + (1.0 - p) * s1
        return m0 + (2.0 * ww) * delta, m1 + (2.0 * (1.0 - ww)) * delta


def _extract_s4_fg_bg_masks(
    prompt_mask: torch.Tensor, h4: int, w4: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build small-object-safe stride-4 FG mask and ±16px local hard-negative BG ring mask `(B, 1, h4, w4)`."""
    pm = prompt_mask.float()
    if pm.ndim == 3:
        pm = pm.unsqueeze(1)
    H, W = pm.shape[-2], pm.shape[-1]
    if H % h4 == 0 and W % w4 == 0:
        sh, sw = H // h4, W // w4
        m_fg = F.max_pool2d(pm, kernel_size=(sh, sw), stride=(sh, sw))
    else:
        m_fg = F.interpolate(pm, size=(h4, w4), mode="area")
    m_fg = (m_fg > 0.05).to(dtype=torch.float32)

    # Local ±16px (kernel 9 at s=4) dilated ring around target; fall back to full complement if ring empty
    m_dil = F.max_pool2d(m_fg, kernel_size=9, stride=1, padding=4)
    m_ring = (m_dil - m_fg).clamp(0.0, 1.0)
    has_ring = m_ring.sum(dim=(-2, -1), keepdim=True) > 0.5
    m_bg = torch.where(has_ring, m_ring, (1.0 - m_fg).clamp(0.0, 1.0))
    return m_fg, m_bg


class DualPathS4PromptSkip(nn.Module):
    """Fixes dead-end `prompt_s4` (`models.py:575-580`): injects dense s4 FG/BG prototype affinity across ALL t=0..T-1!"""

    def __init__(self, c4: int = 128, sim_dim: int = 64, *, norm_type: str = "gn") -> None:
        super().__init__()
        self.sim_proj = nn.Conv2d(c4, sim_dim, kernel_size=1, bias=False)
        self.aff_fuse = nn.Sequential(
            ConvGNAct(3, 32, k=3, stride=1, padding=1, norm_type=norm_type),
            nn.Conv2d(32, c4, kernel_size=1, bias=False),
        )
        nn.init.zeros_(self.aff_fuse[1].weight)

    def forward(
        self, f_s4: torch.Tensor, prompt_mask: torch.Tensor, B: int, T: int
    ) -> torch.Tensor:
        """f_s4: `(B*T, c4, H4, W4)`, prompt_mask: `(B, 1, H, W)` -> enriched `(B*T, c4, H4, W4)`."""
        H4, W4 = f_s4.shape[-2], f_s4.shape[-1]
        out_dtype = _autocast_compute_dtype(f_s4)
        is_cl = f_s4.is_contiguous(memory_format=torch.channels_last)
        m_fg, m_bg = _extract_s4_fg_bg_masks(prompt_mask, H4, W4)  # (B, 1, H4, W4) FP32

        emb_raw = self.sim_proj(f_s4).to(dtype=out_dtype)  # (B*T, sim_dim, H4, W4)
        sim_dim = emb_raw.shape[1]
        emb_nhwc = emb_raw.permute(0, 2, 3, 1)
        if not emb_nhwc.is_contiguous():
            emb_nhwc = emb_nhwc.contiguous()

        # Exact lossless L2 normalization via fused ATen F.rms_norm (FP32 internal reduction, ZERO 134 MB FP32 HBM tensor!)
        inv_sqrt_d = 1.0 / math.sqrt(float(sim_dim))
        with torch.amp.autocast(device_type=emb_nhwc.device.type, enabled=False):
            emb_norm = F.rms_norm(emb_nhwc, (sim_dim,), None, 1e-12 / float(sim_dim)) * inv_sqrt_d
        emb_5d = emb_norm.view(B, T, H4, W4, sim_dim)

        e0_f = emb_5d[:, 0].float()  # (B, H4, W4, sim_dim)
        m_fg_hw = m_fg[:, 0].unsqueeze(-1)
        m_bg_hw = m_bg[:, 0].unsqueeze(-1)
        fg_proto = (e0_f * m_fg_hw).sum(dim=(1, 2)) / m_fg_hw.sum(dim=(1, 2)).clamp_min(1e-4)
        bg_proto = (e0_f * m_bg_hw).sum(dim=(1, 2)) / m_bg_hw.sum(dim=(1, 2)).clamp_min(1e-4)
        fg_proto = F.normalize(fg_proto, p=2.0, dim=-1, eps=1e-6).to(dtype=out_dtype)
        bg_proto = F.normalize(bg_proto, p=2.0, dim=-1, eps=1e-6).to(dtype=out_dtype)

        sim_fg = torch.einsum("bthwc,bc->bthw", emb_5d, fg_proto)
        sim_bg = torch.einsum("bthwc,bc->bthw", emb_5d, bg_proto)
        sim_diff = sim_fg - sim_bg
        if is_cl:
            aff = (
                torch.stack([sim_fg, sim_bg, sim_diff], dim=-1)
                .reshape(B * T, H4, W4, 3)
                .permute(0, 3, 1, 2)
            )
        else:
            aff = torch.stack([sim_fg, sim_bg, sim_diff], dim=2).reshape(B * T, 3, H4, W4)
        return f_s4 + self.aff_fuse(aff.to(dtype=out_dtype)).to(dtype=f_s4.dtype)


class LearnedConvexUpsample4x(nn.Module):
    """AllTracker-style 4x learned 3x3 convex upsampling from s=4 + s=2 edges to full resolution."""

    def __init__(self, d4: int, c2: int, scale: int = 4, *, norm_type: str = "gn") -> None:
        super().__init__()
        self.scale = int(scale)
        self.mask_head_s4 = nn.Conv2d(d4, 1, kernel_size=1, bias=True)
        self.weight_net = nn.Sequential(
            ConvGNAct(d4 + 4 * c2, d4, k=3, stride=1, padding=1, norm_type=norm_type),
            nn.Conv2d(d4, 9 * self.scale * self.scale, kernel_size=1, bias=True),
        )
        # Near-center convex initialization (neighbor index 4 = center of 3x3) for smooth step-0 masks
        nn.init.normal_(self.weight_net[1].weight, std=0.01)
        with torch.no_grad():
            self.weight_net[1].bias.zero_()
            bias_view = self.weight_net[1].bias.view(9, self.scale * self.scale)
            bias_view[4].fill_(1.5)

    def forward(
        self, f4: torch.Tensor, f_s2: torch.Tensor, out_hw: tuple[int, int]
    ) -> torch.Tensor:
        """f4: `(N, d4, H4, W4)`, f_s2: `(N, c2, H2, W2)` -> `(N, 1, out_h, out_w)`."""
        N, _, H4, W4 = f4.shape
        if f_s2.shape[-2] == 2 * H4 and f_s2.shape[-1] == 2 * W4:
            s2_un = F.pixel_unshuffle(f_s2, 2)
        else:
            s2_un = F.pixel_unshuffle(
                F.interpolate(f_s2, size=(2 * H4, 2 * W4), mode="bilinear", align_corners=False), 2
            )
        logits_s4 = self.mask_head_s4(f4)  # (N, 1, H4, W4)
        w = self.weight_net(torch.cat([f4, s2_un], dim=1))  # (N, 9*s*s, H4, W4)
        s = self.scale
        w = torch.softmax(w.view(N, 9, s, s, H4, W4).float(), dim=1)
        unfolded = F.unfold(logits_s4.float(), kernel_size=3, padding=1).view(N, 9, 1, 1, H4, W4)
        up = (w * unfolded).sum(dim=1)  # (N, s, s, H4, W4)
        up = up.permute(0, 3, 1, 4, 2).reshape(N, 1, H4 * s, W4 * s).to(dtype=f4.dtype)
        if up.shape[-2:] != out_hw:
            up = F.interpolate(up, size=out_hw, mode="bilinear", align_corners=False)
        return up


class HybridS2ConvexUpsample2x(nn.Module):
    """Gen 4 stabilized 2x learned 3x3 convex upsampling from full `fuse_s2` (256x256 -> 512x512).

    Preserves full `fuse_s2` feature refinement + `DualPathS4PromptSkip` capacity while replacing
    blurry final 2x bilinear interpolation with near-center initialized 3x3 convex weights
    (`std=0.002`, `bias[4]=2.0`) -> zero step-1 gradient spike and razor-sharp edges!
    """

    def __init__(self, d2: int, scale: int = 2, *, norm_type: str = "gn") -> None:
        super().__init__()
        self.scale = int(scale)
        self.mask_head_s2 = nn.Conv2d(d2, 1, kernel_size=1, bias=True)
        self.weight_net = nn.Sequential(
            ConvGNAct(d2, d2, k=3, stride=1, padding=1, norm_type=norm_type),
            nn.Conv2d(d2, 9 * self.scale * self.scale, kernel_size=1, bias=True),
        )
        nn.init.normal_(self.weight_net[1].weight, std=0.002)
        with torch.no_grad():
            self.weight_net[1].bias.zero_()
            self.weight_net[1].bias.view(9, self.scale * self.scale)[4].fill_(2.0)

    def forward(
        self,
        f2: torch.Tensor,
        out_hw: tuple[int, int],
        *,
        logits_s2_bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """f2: `(N, d2, H/2, W/2)` -> `(N, 1, out_h, out_w)`."""
        N, _, H2, W2 = f2.shape
        s = self.scale
        logits_s2 = self.mask_head_s2(f2)  # (N, 1, H2, W2)
        if logits_s2_bias is not None:
            logits_s2 = logits_s2 + logits_s2_bias.to(dtype=logits_s2.dtype)
        w_logits = self.weight_net(f2)  # (N, 9*s*s, H2, W2)
        ck = _get_corr_kernels()
        if ck is not None and hasattr(ck, "triton_sobel_convex_upsample_2x") and f2.is_cuda and s == 2 and logits_s2.shape[1] == 1:
            up = ck.triton_sobel_convex_upsample_2x(logits_s2, w_logits, gamma_edge=None)
        elif ck is not None and hasattr(ck, "triton_convex_upsample_2x") and f2.is_cuda and s == 2:
            up = ck.triton_convex_upsample_2x(logits_s2, w_logits)
        else:
            w = torch.softmax(w_logits.view(N, 9, s, s, H2, W2).float(), dim=1).to(dtype=f2.dtype)
            unfolded = F.unfold(logits_s2, kernel_size=3, padding=1).view(N, 9, 1, 1, H2, W2)
            up = (w * unfolded).sum(dim=1)  # (N, s, s, H2, W2)
            up = up.permute(0, 3, 1, 4, 2).reshape(N, 1, H2 * s, W2 * s)
        if up.shape[-2:] != out_hw:
            up = _bilinear_keep_dtype(up, size=out_hw)
        return up


class SobelBoundaryConvexUpsample2x(nn.Module):
    """Gen 5/6 BiRefNet/Sobel high-frequency boundary branch + fused BF16 2x convex upsampling.

    Computes fixed luma Sobel `(G_x, G_y)`, `|grad Y|`, and Laplacian `Delta Y` at full `H x W`
    (delegating to `@mixer-researcher`'s zero-HBM BF16 Triton `triton_sobel_edges_s2` on CUDA with
    exact PyTorch fallback), packs all `4` channels via `pixel_unshuffle(2)` into `(N, 16, H/2, W/2)`,
    shares ONE `256^2` `3x3` `ConvGNAct` stem (`self.weight_net`, kept on C-AdamW!) between
    `self.weight_head` (`36`) and zero-init `self.edge_head` (`4`), and optionally returns the
    reused full-res `sobel_mag` `(N, 1, out_h, out_w)` for zero-cost `PointRendHead` refinement.
    """

    def __init__(self, d2: int, scale: int = 2, *, norm_type: str = "gn", fast_v2: bool = False) -> None:
        super().__init__()
        self.scale = int(scale)
        self.fast_v2 = bool(fast_v2)
        kx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], dtype=torch.float32) / 4.0
        ky = torch.tensor([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]], dtype=torch.float32) / 4.0
        klap = torch.tensor([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]], dtype=torch.float32) / 4.0
        self.register_buffer("_edge_kernels", torch.stack([kx, ky, klap], dim=0).unsqueeze(1), persistent=False)

        in_ch = d2 + 16
        self.mask_head_s2 = nn.Conv2d(d2, 1, kernel_size=1, bias=True)
        # Single shared 256^2 3x3 stem (named `weight_net` so `aux_conv_normuon` routes it cleanly to C-AdamW!)
        if self.fast_v2:
            self.weight_net: nn.Module = FastSplitConvGNAct(d2, 16, d2, k=3, stride=1, padding=1, norm_type=norm_type)
            self.we_head: nn.Conv2d | None = nn.Conv2d(d2, 10 * self.scale * self.scale, kernel_size=1, bias=True)
            s2 = self.scale * self.scale
            with torch.no_grad():
                nn.init.normal_(self.we_head.weight[: 9 * s2], std=0.002)
                self.we_head.weight[9 * s2 :].zero_()
                self.we_head.bias.zero_()
                self.we_head.bias[: 9 * s2].view(9, s2)[4].fill_(2.0)
            self.weight_head: nn.Conv2d | None = None
            self.edge_head: nn.Conv2d | None = None
        else:
            self.weight_net = ConvGNAct(in_ch, d2, k=3, stride=1, padding=1, norm_type=norm_type)
            self.we_head = None
            self.weight_head = nn.Conv2d(d2, 9 * self.scale * self.scale, kernel_size=1, bias=True)
            nn.init.normal_(self.weight_head.weight, std=0.002)
            with torch.no_grad():
                self.weight_head.bias.zero_()
                self.weight_head.bias.view(9, self.scale * self.scale)[4].fill_(2.0)

            self.edge_head = nn.Conv2d(d2, self.scale * self.scale, kernel_size=1, bias=True)
            nn.init.zeros_(self.edge_head.weight)
            nn.init.zeros_(self.edge_head.bias)
        self.gamma_edge = nn.Parameter(torch.full((1,), 0.1))
        self.gamma_edge._no_weight_decay = True  # type: ignore[attr-defined]

    @torch.no_grad()
    def load_from_legacy_sobel(self, legacy: "SobelBoundaryConvexUpsample2x") -> None:
        """Exact weight transfer from legacy `SobelBoundaryConvexUpsample2x` into `fast_v2=True`."""
        self.mask_head_s2.load_state_dict(legacy.mask_head_s2.state_dict())
        if isinstance(self.weight_net, FastSplitConvGNAct) and isinstance(legacy.weight_net, ConvGNAct):
            self.weight_net.load_from_legacy_conv_gn_act(legacy.weight_net)
        if self.we_head is not None and legacy.weight_head is not None and legacy.edge_head is not None:
            self.we_head.weight.copy_(torch.cat([legacy.weight_head.weight, legacy.edge_head.weight], dim=0))
            if self.we_head.bias is not None and legacy.weight_head.bias is not None and legacy.edge_head.bias is not None:
                self.we_head.bias.copy_(torch.cat([legacy.weight_head.bias, legacy.edge_head.bias], dim=0))
        self.gamma_edge.copy_(legacy.gamma_edge.detach())

    def _compute_edges_s2(
        self,
        frames_rgb: torch.Tensor | None,
        N: int,
        H2: int,
        W2: int,
        ref: torch.Tensor,
        *,
        return_mag: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        full_h, full_w = H2 * 2, W2 * 2
        if frames_rgb is None:
            edges_s2 = ref.new_zeros((N, 16, H2, W2))
            mag = ref.new_zeros((N, 1, full_h, full_w)) if return_mag else None
            return edges_s2, mag
        with torch.no_grad():
            rgb = frames_rgb.reshape(N, 3, frames_rgb.shape[-2], frames_rgb.shape[-1])
            if rgb.shape[-2:] != (full_h, full_w):
                rgb = F.interpolate(rgb.float(), size=(full_h, full_w), mode="bilinear", align_corners=False)
            ck = _get_corr_kernels()
            edge_dtype = _autocast_compute_dtype(ref)
            if (
                ck is not None
                and hasattr(ck, "triton_sobel_edges_s2")
                and ref.is_cuda
                and rgb.is_cuda
            ):
                cl = ref.is_contiguous(memory_format=torch.channels_last)
                res = ck.triton_sobel_edges_s2(
                    rgb, out_dtype=edge_dtype, channels_last=cl, return_mag=return_mag
                )
                if return_mag:
                    edges_s2, mag = res
                    return edges_s2, mag
                return res, None
            rgb_f = rgb.float()
            y_luma = 0.299 * rgb_f[:, 0:1] + 0.587 * rgb_f[:, 1:2] + 0.114 * rgb_f[:, 2:3]
            k = self._edge_kernels.to(device=y_luma.device, dtype=torch.float32)  # type: ignore[operator]
            g3 = F.conv2d(y_luma, k, padding=1)  # (N, 3, 2*H2, 2*W2): [gx, gy, lap]
            gx, gy, lap = g3[:, 0:1], g3[:, 1:2], g3[:, 2:3]
            gmag = torch.sqrt((gx * gx + gy * gy) + 1e-6)
            edges_4 = torch.cat([gx, gy, gmag, lap], dim=1)
            edges_s2 = F.pixel_unshuffle(edges_4, 2).to(dtype=edge_dtype)
            mag = gmag.to(dtype=edge_dtype) if return_mag else None
            return edges_s2, mag

    def forward(
        self,
        f2: torch.Tensor,
        out_hw: tuple[int, int],
        frames_rgb: torch.Tensor | None = None,
        *,
        logits_s2_bias: torch.Tensor | None = None,
        return_sobel_mag: bool = False,
        repeat_k: int = 1,
        batch_size: int | None = None,
        num_frames: int | None = None,
    ) -> Any:
        """f2: `(N, d2, H/2, W/2)`, frames_rgb: optional `(B, T, 3, H, W)` -> `(N, 1, out_h, out_w)` (or tuple w/ `sobel_mag`)."""
        N, _, H2, W2 = f2.shape
        s = self.scale
        hoist_k = bool(
            repeat_k > 1
            and frames_rgb is not None
            and batch_size is not None
            and num_frames is not None
            and frames_rgb.shape[0] == batch_size
            and N == batch_size * repeat_k * num_frames
        )
        if hoist_k:
            assert batch_size is not None and num_frames is not None
            edges_s2_1x, sobel_mag_1x = self._compute_edges_s2(
                frames_rgb, batch_size * num_frames, H2, W2, f2, return_mag=return_sobel_mag
            )
            f2_in = f2 if f2.dtype == edges_s2_1x.dtype else f2.to(dtype=edges_s2_1x.dtype)
            logits_s2 = self.mask_head_s2(f2)
            if logits_s2_bias is not None:
                logits_s2 = logits_s2 + logits_s2_bias.to(dtype=logits_s2.dtype)
            if isinstance(self.weight_net, FastSplitConvGNAct):
                comp_dt = _autocast_compute_dtype(f2_in)
                e_in = edges_s2_1x if edges_s2_1x.dtype == comp_dt else edges_s2_1x.to(dtype=comp_dt)
                hb_1x = self.weight_net.conv_b(e_in)
                hb_bk = _repeat_b_k_t_4d(hb_1x, batch_size, repeat_k, num_frames)
                shared_feat = self.weight_net.forward_zero_cat(f2_in, None, hb_precomputed=hb_bk)
            else:
                edges_s2 = _repeat_b_k_t_4d(edges_s2_1x, batch_size, repeat_k, num_frames)
                shared_feat = self.weight_net.forward_zero_cat(f2_in, edges_s2)
            sobel_mag = (
                _repeat_b_k_t_4d(sobel_mag_1x, batch_size, repeat_k, num_frames)
                if (return_sobel_mag and sobel_mag_1x is not None)
                else None
            )
        else:
            edges_s2, sobel_mag = self._compute_edges_s2(
                frames_rgb, N, H2, W2, f2, return_mag=return_sobel_mag
            )
            f2_in = f2 if f2.dtype == edges_s2.dtype else f2.to(dtype=edges_s2.dtype)
            logits_s2 = self.mask_head_s2(f2)
            if logits_s2_bias is not None:
                logits_s2 = logits_s2 + logits_s2_bias.to(dtype=logits_s2.dtype)
            # S10/D4 zero-cat split ConvGNAct: skips 335 MiB f2_e concat & skips no_grad d_edges_s2 bwd conv!
            shared_feat = self.weight_net.forward_zero_cat(f2_in, edges_s2)
        fgn = _get_fused_gn()
        ck = _get_corr_kernels()
        sobel_v3 = getattr(fgn, "triton_sobel_convex_upsample_2x_v3", None) if fgn is not None else None
        sobel_v1 = getattr(ck, "triton_sobel_convex_upsample_2x", None) if ck is not None else None
        sobel_kern = sobel_v3 if sobel_v3 is not None else sobel_v1
        if self.we_head is not None:
            we_logits = self.we_head(shared_feat)
            if sobel_kern is not None and f2.is_cuda and s == 2 and logits_s2.shape[1] == 1:
                up = sobel_kern(logits_s2, we_logits, self.gamma_edge)
            else:
                s2 = s * s
                w_logits = we_logits[:, : 9 * s2]
                e_logits = we_logits[:, 9 * s2 :]
                w = torch.softmax(w_logits.view(N, 9, s, s, H2, W2).float(), dim=1).to(dtype=f2.dtype)
                unfolded = F.unfold(logits_s2, kernel_size=3, padding=1).view(N, 9, 1, 1, H2, W2)
                up = (w * unfolded).sum(dim=1).permute(0, 3, 1, 4, 2).reshape(N, 1, H2 * s, W2 * s)
                up = up + torch.tanh(self.gamma_edge.to(dtype=up.dtype)) * F.pixel_shuffle(e_logits, s)
        elif sobel_kern is not None and f2.is_cuda and s == 2 and logits_s2.shape[1] == 1:
            assert self.weight_head is not None and self.edge_head is not None
            # Fuse weight_head (36) + edge_head (4) into ONE 1x1 conv -> [N, 40, H2, W2] (16B-aligned NHWC!)
            w_cat = torch.cat([self.weight_head.weight, self.edge_head.weight], dim=0)
            if self.weight_head.bias is not None and self.edge_head.bias is not None:
                b_cat: torch.Tensor | None = torch.cat([self.weight_head.bias, self.edge_head.bias], dim=0)
            elif self.weight_head.bias is None and self.edge_head.bias is None:
                b_cat = None
            else:
                wb = self.weight_head.bias if self.weight_head.bias is not None else w_cat.new_zeros(36)
                eb = self.edge_head.bias if self.edge_head.bias is not None else w_cat.new_zeros(4)
                b_cat = torch.cat([wb, eb], dim=0)
            if not (shared_feat.is_cuda and torch.is_autocast_enabled("cuda")):
                if w_cat.dtype != shared_feat.dtype:
                    w_cat = w_cat.to(dtype=shared_feat.dtype)
                if b_cat is not None and b_cat.dtype != shared_feat.dtype:
                    b_cat = b_cat.to(dtype=shared_feat.dtype)
            we_logits = F.conv2d(shared_feat, w_cat, b_cat)
            up = sobel_kern(logits_s2, we_logits, self.gamma_edge)
        else:
            assert self.weight_head is not None and self.edge_head is not None
            w_logits = self.weight_head(shared_feat)
            if ck is not None and hasattr(ck, "triton_convex_upsample_2x") and f2.is_cuda and s == 2:
                up = ck.triton_convex_upsample_2x(logits_s2, w_logits)
            else:
                w = torch.softmax(w_logits.view(N, 9, s, s, H2, W2).float(), dim=1).to(dtype=f2.dtype)
                unfolded = F.unfold(logits_s2, kernel_size=3, padding=1).view(N, 9, 1, 1, H2, W2)
                up = (w * unfolded).sum(dim=1).permute(0, 3, 1, 4, 2).reshape(N, 1, H2 * s, W2 * s)
            edge_delta = F.pixel_shuffle(self.edge_head(shared_feat), s)
            up = up + torch.tanh(self.gamma_edge.to(dtype=up.dtype)) * edge_delta
        if up.shape[-2:] != out_hw:
            up = _bilinear_keep_dtype(up, size=out_hw)
        if return_sobel_mag:
            assert sobel_mag is not None
            if sobel_mag.shape[-2:] != out_hw:
                sobel_mag = _bilinear_keep_dtype(sobel_mag, size=out_hw)
            return up, sobel_mag
        return up


class FlowGuidedS8AnchorCorr(nn.Module):
    """Gen 5 `s=8` (`64x64` @ `512^2`, `48x48` @ `384^2`) sub-patch anchor correspondence (ZERO cuFFT).

    Combines:
      - Branch A: Unwarped local `(2r+1)^2` (`5x5`, ±16px) anchor corr (`28 ch`) for tiny stationary targets.
      - Branch B: Flow-guided `3x3` warped anchor corr (`12 ch`) using detached `u_flow_s16` for 100px+ jumps.
      - Branch C: Global `s=8` FG/BG prototype affinity (`3 ch`).
    Fuses into `f8` via zero-initialized residual projections (exact identity at step 0).
    """

    def __init__(self, c4: int = 128, c_s8: int = 64, dec_dim: int = 256, r_loc: int = 2) -> None:
        super().__init__()
        self.c_s8 = int(c_s8)
        self.r_loc = int(r_loc)
        self.k_loc = 2 * self.r_loc + 1
        self.s8_enc = ConvGNAct(c4, self.c_s8, k=3, stride=2, padding=1)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(12.0)))
        self.logit_scale._no_weight_decay = True  # type: ignore[attr-defined]
        in_corr = (self.k_loc * self.k_loc + 3) + (9 + 3) + 3  # 28 + 12 + 3 = 43
        self.fuse = nn.Sequential(
            ConvGNAct(in_corr, max(32, self.c_s8), k=3, stride=1, padding=1),
            nn.Conv2d(max(32, self.c_s8), dec_dim, kernel_size=1, bias=False),
        )
        nn.init.zeros_(self.fuse[1].weight)
        self.feat_skip = nn.Conv2d(self.c_s8, dec_dim, kernel_size=1, bias=False)
        nn.init.zeros_(self.feat_skip.weight)
        self._grid_cache: dict[tuple[int, int, str, int | None], torch.Tensor] = {}

    def _get_base_yx(self, H8: int, W8: int, device: torch.device) -> torch.Tensor:
        if not torch.compiler.is_compiling():
            key = (H8, W8, device.type, device.index)
            cached = self._grid_cache.get(key)
            if cached is not None:
                return cached
        ys = torch.linspace(-1.0, 1.0, H8, device=device, dtype=torch.float32)
        xs = torch.linspace(-1.0, 1.0, W8, device=device, dtype=torch.float32)
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")
        grid = torch.stack([yy, xx], dim=0).unsqueeze(0).contiguous()  # (1, 2, H8, W8)
        if not torch.compiler.is_compiling():
            self._grid_cache[(H8, W8, device.type, device.index)] = grid
        return grid

    def forward(
        self,
        f8: torch.Tensor,
        f_s4: torch.Tensor,
        prompt_mask: torch.Tensor,
        u_flow_s16: torch.Tensor | None,
        B: int,
        T: int,
    ) -> torch.Tensor:
        """f8: `(B*T, dec_dim, H8, W8)`, f_s4: `(B*T, c4, H4, W4)`, u_flow_s16: `(B, T, Hp, Wp, 2)`."""
        H8, W8 = f8.shape[-2], f8.shape[-1]
        dtype = _autocast_compute_dtype(f8)
        f_s8 = self.s8_enc(f_s4)
        if f_s8.shape[-2:] != (H8, W8):
            f_s8 = F.interpolate(f_s8, size=(H8, W8), mode="bilinear", align_corners=False)

        C = self.c_s8
        phi_bt = F.normalize(f_s8.float(), p=2.0, dim=1, eps=1e-6).to(dtype=dtype)  # (B*T, C, H8, W8)
        phi = phi_bt.view(B, T, C, H8, W8)
        phi0 = phi[:, 0]  # (B, C, H8, W8)
        m0_s8 = _dual_area_max_prompt(prompt_mask, H8, W8).to(dtype=dtype)  # (B, 2, H8, W8)
        scale = self.logit_scale.float().exp().clamp(max=40.0)

        # Branch A: Unwarped local (2r+1)x(2r+1) anchor correlation (batch-wise over B, zero B*T unfold!)
        r = self.r_loc
        k2 = self.k_loc * self.k_loc
        phi0_pad = F.pad(phi0, (r, r, r, r))
        m0_pad = F.pad(m0_s8, (r, r, r, r))
        # (B, C, k, k, H8, W8) -> (B*H8*W8, C, k2)
        phi0_u = phi0_pad.unfold(2, H8, 1).unfold(3, W8, 1).permute(0, 4, 5, 1, 2, 3).reshape(B * H8 * W8, C, k2)
        phi_q = phi.permute(0, 3, 4, 1, 2).reshape(B * H8 * W8, T, C)
        c_loc = torch.matmul(phi_q, phi0_u).view(B, H8, W8, T, k2).permute(0, 3, 4, 1, 2).reshape(B * T, k2, H8, W8)
        attn_loc = torch.softmax(c_loc.float() * scale, dim=1).to(dtype=dtype)
        m0_u = m0_pad.unfold(2, H8, 1).unfold(3, W8, 1).reshape(B, 2, k2, H8, W8)
        p_s8_loc = torch.einsum("btuhw,bmuhw->btmhw", attn_loc.view(B, T, k2, H8, W8), m0_u).reshape(B * T, 2, H8, W8)
        loc_max = c_loc.amax(dim=1, keepdim=True)

        # Branch B: Flow-guided warped 3x3 anchor correlation using detached u_flow_s16 (dy, dx)
        base_yx = self._get_base_yx(H8, W8, f8.device)  # (1, 2, H8, W8)
        if u_flow_s16 is not None:
            Hp, Wp = u_flow_s16.shape[2], u_flow_s16.shape[3]
            u_s8 = F.interpolate(
                u_flow_s16.detach().float().permute(0, 1, 4, 2, 3).reshape(B * T, 2, Hp, Wp),
                size=(H8, W8),
                mode="bilinear",
                align_corners=True,
            )
            src_yx = (base_yx + u_s8).clamp(-1.5, 1.5)
        else:
            src_yx = base_yx.expand(B * T, -1, -1, -1)
        # grid_sample expects (x, y) order while coords/u_flow use (y, x)!
        grid_xy = src_yx.permute(0, 2, 3, 1).flip(-1).contiguous()
        phi0_rep = phi0.unsqueeze(1).expand(B, T, C, H8, W8).reshape(B * T, C, H8, W8)
        m0_rep = m0_s8.unsqueeze(1).expand(B, T, 2, H8, W8).reshape(B * T, 2, H8, W8)
        phi0_w = F.grid_sample(phi0_rep.float(), grid_xy, mode="bilinear", padding_mode="border", align_corners=True)
        phi0_w = F.normalize(phi0_w, p=2.0, dim=1, eps=1e-6).to(dtype=dtype)
        m0_w = F.grid_sample(m0_rep.float(), grid_xy, mode="bilinear", padding_mode="zeros", align_corners=True).to(dtype=dtype)

        phi0_wp = F.pad(phi0_w, (1, 1, 1, 1))
        m0_wp = F.pad(m0_w, (1, 1, 1, 1))
        c_warp_list: list[torch.Tensor] = []
        m_warp_list: list[torch.Tensor] = []
        for dy in range(3):
            for dx in range(3):
                c_warp_list.append((phi_bt * phi0_wp[:, :, dy : dy + H8, dx : dx + W8]).sum(dim=1))
                m_warp_list.append(m0_wp[:, :, dy : dy + H8, dx : dx + W8])
        c_warp = torch.stack(c_warp_list, dim=1)  # (B*T, 9, H8, W8)
        attn_w = torch.softmax(c_warp.float() * scale, dim=1).to(dtype=dtype)
        m_warp_stack = torch.stack(m_warp_list, dim=2)  # (B*T, 2, 9, H8, W8)
        p_s8_warp = (attn_w.unsqueeze(1) * m_warp_stack).sum(dim=2)  # (B*T, 2, H8, W8)
        warp_max = c_warp.amax(dim=1, keepdim=True)

        # Branch C: Global s=8 FG/BG prototype affinity (empty/full-prompt safe)
        m_fg = (m0_s8[:, 1:2].float() > 0.05).float()
        m_bg = (1.0 - m_fg).clamp(0.0, 1.0)
        has_fg = m_fg.sum(dim=(-2, -1), keepdim=True) > 0.5  # (B, 1, 1, 1)
        has_bg = m_bg.sum(dim=(-2, -1), keepdim=True) > 0.5
        phi0_f = phi0.float()
        fg_p = F.normalize((phi0_f * m_fg).sum(dim=(-2, -1)) / m_fg.sum(dim=(-2, -1)).clamp_min(1e-4), p=2.0, dim=-1, eps=1e-6)
        bg_p = F.normalize((phi0_f * m_bg).sum(dim=(-2, -1)) / m_bg.sum(dim=(-2, -1)).clamp_min(1e-4), p=2.0, dim=-1, eps=1e-6)
        z_aff = phi_bt.new_zeros((B, T, 1, H8, W8))
        s_fg = torch.where(has_fg.unsqueeze(1), torch.einsum("btchw,bc->bthw", phi.float(), fg_p).unsqueeze(2).to(dtype=dtype), z_aff)
        s_bg = torch.where(has_bg.unsqueeze(1), torch.einsum("btchw,bc->bthw", phi.float(), bg_p).unsqueeze(2).to(dtype=dtype), z_aff)
        s_diff = torch.where((has_fg & has_bg).unsqueeze(1), s_fg - s_bg, z_aff)
        glob_3 = torch.cat([s_fg, s_bg, s_diff], dim=2).reshape(B * T, 3, H8, W8)

        corr_43 = torch.cat([c_loc, p_s8_loc, loc_max, c_warp, p_s8_warp, warp_max, glob_3], dim=1)
        return f8 + self.fuse(corr_43) + self.feat_skip(f_s8)


def _spatial_grad_mag(p: torch.Tensor) -> torch.Tensor:
    """Fast finite-difference gradient magnitude `|dx p| + |dy p|` preserving exact `(N, 1, H, W)` shape."""
    dx = F.pad((p[:, :, :, 1:] - p[:, :, :, :-1]).abs(), (0, 1, 0, 0))
    dy = F.pad((p[:, :, 1:, :] - p[:, :, :-1, :]).abs(), (0, 0, 0, 1))
    return (dx + dy).clamp(0.0, 2.0)


class DeVOSDeformableSkip(nn.Module):
    """Gen 7 4-point deformable alignment of high-res `f_s4` onto `f4_up`, guided by coarse `s=8` mask & edges.

    Strictly uses `ConvGNAct(norm_type=norm_type)` (GroupNorm for clean spatial contrast),
    pixel-center `align_corners=False` FP32 `grid_sample` without `4x` `repeat_interleave` VRAM bloat,
    and zero-init `offset_conv` + `out_fuse` for exact identity (`f_s4_aligned == f_s4`) at step 0.
    """

    def __init__(
        self,
        d_up: int = 256,
        c4: int = 128,
        n_points: int = 4,
        max_offset_px: float = 8.0,
        *,
        norm_type: str = "gn",
        fast_v2: bool = False,
    ) -> None:
        super().__init__()
        self.d_up = int(d_up)
        self.c4 = int(c4)
        self.n_points = int(n_points)
        self.max_offset_px = float(max_offset_px)
        self.fast_v2 = bool(fast_v2)

        self.coarse_head = nn.Conv2d(self.d_up, 1, kernel_size=1, bias=True)
        if self.fast_v2:
            # C3: Folded s=8 -> s=4 guide (eliminates f4_up dependency & restores 16B TC alignment with 8-ch pg!)
            self.guide_up: nn.Conv2d | None = nn.Conv2d(self.d_up, 4 * 64, kernel_size=3, stride=1, padding=1, bias=False)
            self.guide_s4: nn.Conv2d | None = nn.Conv2d(self.c4, 64, kernel_size=3, stride=1, padding=1, bias=False)
            self.guide_pg: nn.Conv2d | None = nn.Conv2d(8, 64, kernel_size=3, stride=1, padding=1, bias=False)
            self.guide_norm: nn.Module | None = _make_norm_2d(64, norm_type)
            self.guide_act: nn.Module | None = nn.GELU()
            self.guide_proj: ConvGNAct | None = None
        else:
            self.guide_up = None
            self.guide_s4 = None
            self.guide_pg = None
            self.guide_norm = None
            self.guide_act = None
            self.guide_proj = ConvGNAct(self.d_up + self.c4 + 2, 64, k=3, stride=1, padding=1, norm_type=norm_type)
        self.offset_conv = nn.Conv2d(64, self.n_points * 3, kernel_size=3, stride=1, padding=1, bias=True)
        nn.init.zeros_(self.offset_conv.weight)
        nn.init.zeros_(self.offset_conv.bias)
        for p in (self.offset_conv.weight, self.offset_conv.bias):
            p._no_weight_decay = True  # type: ignore[attr-defined]
            p._lr_scale = 0.2  # type: ignore[attr-defined]
            p._cautious = False  # type: ignore[attr-defined]

        self.val_proj = nn.Conv2d(self.c4, self.c4, kernel_size=1, bias=False)
        self.out_fuse = nn.Conv2d(self.c4, self.c4, kernel_size=1, bias=False)
        nn.init.zeros_(self.out_fuse.weight)
        self._grid_cache: dict[tuple[int, int, str, int | None], tuple[torch.Tensor, torch.Tensor]] = {}

    def _get_base_xy(self, h: int, w: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact `align_corners=False` pixel-center normalized coordinates `(base_x, base_y)` shaped `(1, H, W)`."""
        if not torch.compiler.is_compiling():
            key = (h, w, device.type, device.index)
            cached = self._grid_cache.get(key)
            if cached is not None:
                return cached
        xs = (2.0 * (torch.arange(w, device=device, dtype=torch.float32) + 0.5) / float(w)) - 1.0
        ys = (2.0 * (torch.arange(h, device=device, dtype=torch.float32) + 0.5) / float(h)) - 1.0
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")
        pair = (xx.unsqueeze(0).contiguous(), yy.unsqueeze(0).contiguous())
        if not torch.compiler.is_compiling():
            self._grid_cache[(h, w, device.type, device.index)] = pair
        return pair

    def forward(self, f8: torch.Tensor, f4_up: torch.Tensor | None, f_s4: torch.Tensor) -> torch.Tensor:
        N, _, H4, W4 = f_s4.shape
        comp_dtype = _autocast_compute_dtype(f_s4)

        coarse_s8 = self.coarse_head(f8)
        coarse_s4 = F.interpolate(coarse_s8.float(), size=(H4, W4), mode="bilinear", align_corners=False)
        p_c = torch.sigmoid(coarse_s4)
        g_c = _spatial_grad_mag(p_c)
        f_s4_t = f_s4 if f_s4.dtype == comp_dtype else f_s4.to(dtype=comp_dtype)
        fgn = _get_fused_gn()

        if self.fast_v2:
            assert (
                self.guide_up is not None
                and self.guide_s4 is not None
                and self.guide_pg is not None
                and self.guide_norm is not None
                and self.guide_act is not None
            )
            f8_t = f8 if f8.dtype == comp_dtype else f8.to(dtype=comp_dtype)
            pg_8 = f_s4_t.new_zeros((N, 8, H4, W4))
            pg_8[:, 0:1] = p_c.to(dtype=comp_dtype)
            pg_8[:, 1:2] = g_c.to(dtype=comp_dtype)
            up_4c = self.guide_up(f8_t)
            h_s4 = self.guide_s4(f_s4_t) + self.guide_pg(pg_8)
            H8, W8 = int(up_4c.shape[-2]), int(up_4c.shape[-1])
            if (
                H4 == H8 * 2
                and W4 == W8 * 2
                and fgn is not None
                and hasattr(fgn, "fused_ps2_add_gn_gelu")
                and isinstance(self.guide_norm, nn.GroupNorm)
                and isinstance(self.guide_act, nn.GELU)
                and up_4c.is_cuda
            ):
                guide = fgn.fused_ps2_add_gn_gelu(
                    up_4c,
                    h_s4,
                    self.guide_norm.weight,
                    self.guide_norm.bias,
                    num_groups=self.guide_norm.num_groups,
                    eps=self.guide_norm.eps,
                    gelu_approximate=getattr(self.guide_act, "approximate", "none"),
                )
            else:
                h_up = up_4c.view(N, 2, 2, 64, H8, W8).permute(0, 3, 4, 1, 5, 2).reshape(N, 64, H8 * 2, W8 * 2)
                if h_up.shape[-2:] != (H4, W4):
                    h_up = _bilinear_keep_dtype(h_up, size=(H4, W4))
                h_sum = h_up + h_s4
                if (
                    fgn is not None
                    and isinstance(self.guide_norm, nn.GroupNorm)
                    and isinstance(self.guide_act, nn.GELU)
                    and h_sum.is_cuda
                ):
                    guide = fgn.fused_groupnorm_gelu(
                        h_sum,
                        self.guide_norm.weight,
                        self.guide_norm.bias,
                        num_groups=self.guide_norm.num_groups,
                        eps=self.guide_norm.eps,
                        gelu_approximate=getattr(self.guide_act, "approximate", "none"),
                    )
                else:
                    guide = self.guide_act(self.guide_norm(h_sum))
        else:
            assert self.guide_proj is not None
            if f4_up is None:
                f4_up = _bilinear_keep_dtype(f8, size=(H4, W4))
            pg_2 = torch.cat([p_c, g_c], dim=1).to(dtype=comp_dtype)
            f4_up_t = f4_up if f4_up.dtype == comp_dtype else f4_up.to(dtype=comp_dtype)
            # Wave-6C 3-way zero-cat split guide_proj (256 + 128 + 2 -> 64, restoring 16B NHWC Tensor Cores!)
            guide = self.guide_proj.forward_zero_cat(f4_up_t, f_s4_t, pg_2)
        raw = self.offset_conv(guide)
        v_proj = self.val_proj(f_s4_t)

        if fgn is not None and hasattr(fgn, "devos_deform_attn") and v_proj.is_cuda:
            agg = fgn.devos_deform_attn(
                v_proj,
                raw,
                max_offset_px=self.max_offset_px,
                n_points=self.n_points,
            )
            delta = self.out_fuse(agg.to(dtype=comp_dtype))
        else:
            raw_f = raw.float()
            K = self.n_points
            dy_px = self.max_offset_px * torch.tanh(raw_f[:, 0:K])
            dx_px = self.max_offset_px * torch.tanh(raw_f[:, K : 2 * K])
            attn_w = torch.softmax(raw_f[:, 2 * K : 3 * K], dim=1)
            if fgn is not None and v_proj.is_cuda and v_proj.shape[1] <= 256:
                agg = fgn.devos_deform_sample(v_proj.to(dtype=comp_dtype), dy_px, dx_px, attn_w)
                delta = self.out_fuse(agg)
            else:
                base_x, base_y = self._get_base_xy(H4, W4, f_s4.device)
                dx_norm = dx_px * (2.0 / float(max(W4, 1)))
                dy_norm = dy_px * (2.0 / float(max(H4, 1)))

                v_f = v_proj.float()
                agg_f = torch.zeros_like(v_f)
                for k in range(K):
                    gk = torch.stack([base_x + dx_norm[:, k], base_y + dy_norm[:, k]], dim=-1)
                    vk = F.grid_sample(v_f, gk, mode="bilinear", padding_mode="border", align_corners=False)
                    agg_f = agg_f + attn_w[:, k : k + 1] * vk
                delta = self.out_fuse(agg_f.to(dtype=comp_dtype))
        return f_s4 + delta.to(dtype=f_s4.dtype)


class DecoderIterCorr2Pass(nn.Module):
    """Gen 7 2-pass semantic correlation + uncertainty-gated refinement inside `SimpleFPNSkipDecoder` (`s=8` & `s=4`).

    Reuses `corr_kernels.triton_local_4d_corr(phi_s8, phi_prev, radius=2, return_c2d=True)` (exact backward
    `t -> t-1` lookup), pins `t=0` to GT prompt + `occ=1.0`, and zero-inits `iter_fb_s4[2]` for exact
    identity (`f4_2 == f4_1`) at step 0 with 100% `DDP(static_graph=True)` safety.
    """

    def __init__(
        self,
        d4: int = 128,
        c_corr: int = 64,
        radius: int = 2,
        *,
        norm_type: str = "gn",
        fast_v2: bool = False,
    ) -> None:
        super().__init__()
        self.d4 = int(d4)
        self.c_corr = int(c_corr)
        self.radius = int(radius)
        self.fast_v2 = bool(fast_v2)
        k2 = (2 * self.radius + 1) ** 2

        self.pass1_mask_head = nn.Conv2d(self.d4, 1, kernel_size=1, bias=True)
        if self.fast_v2:
            # C5: 8-ch TC-aligned split unc_head (d4 + 8 -> 64 -> 1)
            self.unc_head = nn.Sequential(
                FastSplitConvGNAct(self.d4, 8, 64, k=3, stride=1, padding=1, norm_type=norm_type),
                nn.Conv2d(64, 1, kernel_size=1, bias=True),
            )
            self.s8_sem_proj = ConvGNAct(self.d4, self.c_corr, k=3, stride=2, padding=1, norm_type=norm_type)
            # C1: Mathematically exact Conv2d(k2, 64, 3x3) + Conv1x1(64, 32) eliminating 59 MB c4d unfold HBM!
            self.adj_s8_conv: nn.Sequential | None = nn.Sequential(
                nn.Conv2d(k2, 64, kernel_size=3, stride=1, padding=1, bias=True),
                nn.GELU(),
                nn.Conv2d(64, 32, kernel_size=1, bias=True),
            )
            self.adj_s8_mlp: nn.Sequential | None = None
            # C2: 48-ch (32 + 16) TC-aligned split iter_fb_s4 (absorbs optional 2-ch RingProto cleanly!)
            self.iter_fb_s4 = nn.Sequential(
                FastSplitConvGNAct(32, 16, self.d4, k=3, stride=1, padding=1, norm_type=norm_type),
                ConvNeXtBlock2D(self.d4, expand=2, norm_type=norm_type),
                nn.Conv2d(self.d4, self.d4, kernel_size=1, bias=False),
            )
        else:
            self.unc_head = nn.Sequential(
                ConvGNAct(self.d4 + 3, 64, k=3, stride=1, padding=1, norm_type=norm_type),
                nn.Conv2d(64, 1, kernel_size=1, bias=True),
            )
            self.s8_sem_proj = ConvGNAct(self.d4, self.c_corr, k=3, stride=2, padding=1, norm_type=norm_type)
            self.adj_s8_conv = None
            self.adj_s8_mlp = nn.Sequential(
                nn.Linear(9 * k2, 64, bias=True),
                nn.GELU(),
                nn.Linear(64, 32, bias=True),
            )
            self.iter_fb_s4 = nn.Sequential(
                ConvGNAct(46, self.d4, k=3, stride=1, padding=1, norm_type=norm_type),
                ConvNeXtBlock2D(self.d4, expand=2, norm_type=norm_type),
                nn.Conv2d(self.d4, self.d4, kernel_size=1, bias=False),
            )
        nn.init.zeros_(self.iter_fb_s4[2].weight)
        self.register_buffer("_pass2_gate", torch.tensor(1.0, dtype=torch.float32), persistent=False)

    @torch.no_grad()
    def load_adj_from_legacy_mlp(self, legacy_mlp: nn.Sequential) -> None:
        """Exact algebraic transfer `Linear(9*k2, 64) -> Conv2d(k2, 64, 3x3)` & `Linear(64, 32) -> Conv1x1`."""
        assert self.adj_s8_conv is not None
        k2 = (2 * self.radius + 1) ** 2
        self.adj_s8_conv[0].weight.copy_(legacy_mlp[0].weight.detach().view(64, k2, 3, 3))
        if self.adj_s8_conv[0].bias is not None and legacy_mlp[0].bias is not None:
            self.adj_s8_conv[0].bias.copy_(legacy_mlp[0].bias.detach())
        self.adj_s8_conv[2].weight.copy_(legacy_mlp[2].weight.detach().view(32, 64, 1, 1))
        if self.adj_s8_conv[2].bias is not None and legacy_mlp[2].bias is not None:
            self.adj_s8_conv[2].bias.copy_(legacy_mlp[2].bias.detach())

    def set_pass2_gate(self, gate: float) -> None:
        self._pass2_gate.fill_(float(max(0.0, min(1.0, gate))))

    def forward(
        self,
        f4_1: torch.Tensor,
        prompt_mask: torch.Tensor | None,
        occ_logits: torch.Tensor,
        *,
        B: int,
        T: int,
        ring_proto_fn: Any | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        N, _, H4, W4 = f4_1.shape
        comp_dtype = _autocast_compute_dtype(f4_1)
        f4_1_t = f4_1 if f4_1.dtype == comp_dtype else f4_1.to(dtype=comp_dtype)

        logits_s4_1 = self.pass1_mask_head(f4_1_t)
        p1_raw = torch.sigmoid(logits_s4_1.detach().float())
        p1_ent = p1_raw * (1.0 - p1_raw)
        p1_grad = _spatial_grad_mag(p1_raw)
        if self.fast_v2:
            p_cues_8 = f4_1_t.new_zeros((N, 8, H4, W4))
            p_cues_8[:, 0:1] = p1_raw.to(dtype=comp_dtype)
            p_cues_8[:, 1:2] = p1_ent.to(dtype=comp_dtype)
            p_cues_8[:, 2:3] = p1_grad.to(dtype=comp_dtype)
            unc_logits_flat = _seq_forward_zero_cat(self.unc_head, f4_1_t, p_cues_8)
        else:
            p_cues_3 = torch.cat([p1_raw, p1_ent, p1_grad], dim=1).to(dtype=comp_dtype)
            unc_logits_flat = _seq_forward_zero_cat(self.unc_head, f4_1_t, p_cues_3)
        u1_raw = torch.sigmoid(unc_logits_flat.detach().float())

        occ_p = torch.sigmoid(occ_logits.detach().float()).view(B, T, 1, 1, 1)
        occ_1 = torch.cat([torch.ones_like(occ_p[:, :1]), occ_p[:, 1:]], dim=1) if T > 1 else torch.ones_like(occ_p)

        if prompt_mask is not None:
            m0_s4_2ch = _dual_area_max_prompt(prompt_mask, H4, W4).float()
            m0_s4 = m0_s4_2ch[:, 0:1]
        else:
            m0_s4 = p1_raw.view(B, T, 1, H4, W4)[:, 0]

        p1_bt = p1_raw.view(B, T, 1, H4, W4)
        u1_bt = u1_raw.view(B, T, 1, H4, W4)
        if T > 1:
            p1_eff = torch.cat([m0_s4.unsqueeze(1), p1_bt[:, 1:]], dim=1)
            u1_eff = torch.cat([torch.zeros_like(u1_bt[:, :1]), u1_bt[:, 1:]], dim=1)
        else:
            p1_eff = m0_s4.unsqueeze(1)
            u1_eff = torch.zeros_like(u1_bt)

        sem_s8 = self.s8_sem_proj(f4_1_t)
        H8, W8 = int(sem_s8.shape[-2]), int(sem_s8.shape[-1])
        c_corr = int(self.c_corr)

        if prompt_mask is not None:
            m_fg0, m_bg0 = _extract_s4_fg_bg_masks(prompt_mask, H8, W8)
        else:
            m_fg0 = sem_s8.new_zeros((B, 1, H8, W8), dtype=torch.float32)
            m_bg0 = sem_s8.new_ones((B, 1, H8, W8), dtype=torch.float32)

        has_fg0 = m_fg0.sum(dim=(-2, -1), keepdim=True) > 0.5
        has_bg0 = m_bg0.sum(dim=(-2, -1), keepdim=True) > 0.5

        p1_s8 = F.interpolate(p1_eff.reshape(N, 1, H4, W4), size=(H8, W8), mode="area").view(B, T, 1, H8, W8)
        u1_s8 = F.interpolate(u1_eff.reshape(N, 1, H4, W4), size=(H8, W8), mode="area").view(B, T, 1, H8, W8)

        # Wave-6C zero-copy NHWC BF16 `F.rms_norm` (autocast disabled per #731 P1-1!) + 1-GEMM batched prototype affinity
        use_bf16_rms_proto = bool(sem_s8.is_cuda and comp_dtype in (torch.bfloat16, torch.float16))
        if use_bf16_rms_proto:
            sem_nhwc = sem_s8.permute(0, 2, 3, 1)
            if sem_nhwc.dtype != comp_dtype:
                sem_nhwc = sem_nhwc.to(dtype=comp_dtype)
            sem_nhwc = sem_nhwc.contiguous()
            with torch.amp.autocast(device_type=sem_nhwc.device.type, enabled=False):
                phi_bhwc = (
                    F.rms_norm(sem_nhwc, (c_corr,), eps=1e-12 / float(c_corr)) * (float(c_corr) ** -0.5)
                ).view(B, T, H8, W8, c_corr)

            m0_2 = torch.cat([m_fg0, m_bg0], dim=1).reshape(B, 2, H8 * W8).to(dtype=comp_dtype)
            proto0_sum = torch.bmm(m0_2, phi_bhwc[:, 0].reshape(B, H8 * W8, c_corr)).float()
            e_fg0 = F.normalize(
                proto0_sum[:, 0] / m_fg0.sum(dim=(-2, -1)).clamp_min(1e-4), p=2.0, dim=-1, eps=1e-6
            )
            e_bg0 = F.normalize(
                proto0_sum[:, 1] / m_bg0.sum(dim=(-2, -1)).clamp_min(1e-4), p=2.0, dim=-1, eps=1e-6
            )
            z_aff = phi_bhwc.new_zeros((B, T, 1, H8, W8))

            if T > 1:
                p1_rest = p1_s8[:, 1:]
                cert_rest = 1.0 - u1_s8[:, 1:]
                w_fg = p1_rest * cert_rest * occ_1[:, 1:]
                p1_dil = F.max_pool2d(
                    p1_rest.reshape(B * (T - 1), 1, H8, W8), kernel_size=9, stride=1, padding=4
                ).view(B, T - 1, 1, H8, W8)
                w_bg = (p1_dil - p1_rest).clamp(0.0, 1.0) * cert_rest

                fg_den = w_fg.sum(dim=(1, 3, 4))
                bg_den = w_bg.sum(dim=(1, 3, 4))
                has_fg_dyn = fg_den > 1e-3
                has_bg_dyn = bg_den > 1e-3
                w_dyn_2 = (
                    torch.cat([w_fg, w_bg], dim=2)
                    .permute(0, 2, 1, 3, 4)
                    .reshape(B, 2, (T - 1) * H8 * W8)
                    .to(dtype=comp_dtype)
                )
                proto_dyn_sum = torch.bmm(
                    w_dyn_2, phi_bhwc[:, 1:].reshape(B, (T - 1) * H8 * W8, c_corr)
                ).float()
                e_fg_dyn_raw = F.normalize(proto_dyn_sum[:, 0] / fg_den.clamp_min(1e-4), p=2.0, dim=-1, eps=1e-6)
                e_bg_dyn_raw = F.normalize(proto_dyn_sum[:, 1] / bg_den.clamp_min(1e-4), p=2.0, dim=-1, eps=1e-6)
                e_fg_dyn = torch.where(has_fg_dyn, e_fg_dyn_raw, e_fg0)
                e_bg_dyn = torch.where(has_bg_dyn, e_bg_dyn_raw, e_bg0)
                valid_fg_dyn = has_fg_dyn.view(B, 1, 1, 1, 1) | has_fg0.unsqueeze(1)
                valid_bg_dyn = has_bg_dyn.view(B, 1, 1, 1, 1) | has_bg0.unsqueeze(1)

                proto_mat = torch.stack([e_fg0, e_bg0, e_fg_dyn, e_bg_dyn], dim=2).to(dtype=comp_dtype)
                sims4 = torch.bmm(phi_bhwc.reshape(B, T * H8 * W8, c_corr), proto_mat).view(B, T, H8, W8, 4)
                sim_fg0 = torch.where(has_fg0.unsqueeze(1), sims4[..., 0].unsqueeze(2), z_aff)
                sim_bg0 = torch.where(has_bg0.unsqueeze(1), sims4[..., 1].unsqueeze(2), z_aff)
                sim_diff0 = torch.where((has_fg0 & has_bg0).unsqueeze(1), sim_fg0 - sim_bg0, z_aff)
                sim_fg_dyn = torch.where(valid_fg_dyn, sims4[..., 2].unsqueeze(2), z_aff)
                sim_bg_dyn = torch.where(valid_bg_dyn, sims4[..., 3].unsqueeze(2), z_aff)
                sim_diff_dyn = torch.where(valid_fg_dyn & valid_bg_dyn, sim_fg_dyn - sim_bg_dyn, z_aff)
            else:
                proto_mat2 = torch.stack([e_fg0, e_bg0], dim=2).to(dtype=comp_dtype)
                sims2 = torch.bmm(phi_bhwc.reshape(B, T * H8 * W8, c_corr), proto_mat2).view(B, T, H8, W8, 2)
                sim_fg0 = torch.where(has_fg0.unsqueeze(1), sims2[..., 0].unsqueeze(2), z_aff)
                sim_bg0 = torch.where(has_bg0.unsqueeze(1), sims2[..., 1].unsqueeze(2), z_aff)
                sim_diff0 = torch.where((has_fg0 & has_bg0).unsqueeze(1), sim_fg0 - sim_bg0, z_aff)
                sim_fg_dyn, sim_bg_dyn, sim_diff_dyn = sim_fg0, sim_bg0, sim_diff0

            proto_aff_6 = torch.cat(
                [sim_fg0, sim_bg0, sim_diff0, sim_fg_dyn, sim_bg_dyn, sim_diff_dyn], dim=2
            ).reshape(N, 6, H8, W8)
        else:
            phi_s8_f = F.normalize(sem_s8.float(), p=2.0, dim=1, eps=1e-6).view(B, T, c_corr, H8, W8)
            phi0 = phi_s8_f[:, 0]
            e_fg0 = F.normalize(
                (phi0 * m_fg0).sum(dim=(-2, -1)) / m_fg0.sum(dim=(-2, -1)).clamp_min(1e-4), p=2.0, dim=-1, eps=1e-6
            )
            e_bg0 = F.normalize(
                (phi0 * m_bg0).sum(dim=(-2, -1)) / m_bg0.sum(dim=(-2, -1)).clamp_min(1e-4), p=2.0, dim=-1, eps=1e-6
            )
            phi_bhwc_f = phi_s8_f.permute(0, 1, 3, 4, 2).contiguous()
            z_aff = phi_s8_f.new_zeros((B, T, 1, H8, W8))

            if T > 1:
                p1_rest = p1_s8[:, 1:]
                cert_rest = 1.0 - u1_s8[:, 1:]
                w_fg = p1_rest * cert_rest * occ_1[:, 1:]
                p1_dil = F.max_pool2d(
                    p1_rest.reshape(B * (T - 1), 1, H8, W8), kernel_size=9, stride=1, padding=4
                ).view(B, T - 1, 1, H8, W8)
                w_bg = (p1_dil - p1_rest).clamp(0.0, 1.0) * cert_rest
                phi_rest = phi_s8_f[:, 1:]

                fg_den = w_fg.sum(dim=(1, 3, 4))
                bg_den = w_bg.sum(dim=(1, 3, 4))
                has_fg_dyn = fg_den > 1e-3
                has_bg_dyn = bg_den > 1e-3
                e_fg_dyn_raw = F.normalize(
                    (phi_rest * w_fg).sum(dim=(1, 3, 4)) / fg_den.clamp_min(1e-4), p=2.0, dim=-1, eps=1e-6
                )
                e_bg_dyn_raw = F.normalize(
                    (phi_rest * w_bg).sum(dim=(1, 3, 4)) / bg_den.clamp_min(1e-4), p=2.0, dim=-1, eps=1e-6
                )
                e_fg_dyn = torch.where(has_fg_dyn, e_fg_dyn_raw, e_fg0)
                e_bg_dyn = torch.where(has_bg_dyn, e_bg_dyn_raw, e_bg0)
                valid_fg_dyn = has_fg_dyn.view(B, 1, 1, 1, 1) | has_fg0.unsqueeze(1)
                valid_bg_dyn = has_bg_dyn.view(B, 1, 1, 1, 1) | has_bg0.unsqueeze(1)

                proto_mat = torch.stack([e_fg0, e_bg0, e_fg_dyn, e_bg_dyn], dim=2)
                sims4 = torch.bmm(phi_bhwc_f.reshape(B, T * H8 * W8, c_corr), proto_mat).view(B, T, H8, W8, 4)
                sim_fg0 = torch.where(has_fg0.unsqueeze(1), sims4[..., 0].unsqueeze(2), z_aff)
                sim_bg0 = torch.where(has_bg0.unsqueeze(1), sims4[..., 1].unsqueeze(2), z_aff)
                sim_diff0 = torch.where((has_fg0 & has_bg0).unsqueeze(1), sim_fg0 - sim_bg0, z_aff)
                sim_fg_dyn = torch.where(valid_fg_dyn, sims4[..., 2].unsqueeze(2), z_aff)
                sim_bg_dyn = torch.where(valid_bg_dyn, sims4[..., 3].unsqueeze(2), z_aff)
                sim_diff_dyn = torch.where(valid_fg_dyn & valid_bg_dyn, sim_fg_dyn - sim_bg_dyn, z_aff)
            else:
                proto_mat2 = torch.stack([e_fg0, e_bg0], dim=2)
                sims2 = torch.bmm(phi_bhwc_f.reshape(B, T * H8 * W8, c_corr), proto_mat2).view(B, T, H8, W8, 2)
                sim_fg0 = torch.where(has_fg0.unsqueeze(1), sims2[..., 0].unsqueeze(2), z_aff)
                sim_bg0 = torch.where(has_bg0.unsqueeze(1), sims2[..., 1].unsqueeze(2), z_aff)
                sim_diff0 = torch.where((has_fg0 & has_bg0).unsqueeze(1), sim_fg0 - sim_bg0, z_aff)
                sim_fg_dyn, sim_bg_dyn, sim_diff_dyn = sim_fg0, sim_bg0, sim_diff0

            proto_aff_6 = torch.cat(
                [sim_fg0, sim_bg0, sim_diff0, sim_fg_dyn, sim_bg_dyn, sim_diff_dyn], dim=2
            ).reshape(N, 6, H8, W8).to(dtype=comp_dtype)
            phi_bhwc = phi_bhwc_f.to(dtype=comp_dtype)

        # Explicit backward temporal correlation `t -> t-1` matching `p1_prev_u` unfold index-for-index!
        phi_prev = torch.cat([phi_bhwc[:, :1], phi_bhwc[:, :-1]], dim=1).contiguous() if T > 1 else phi_bhwc
        ck = _get_corr_kernels()
        fgn = _get_fused_gn()
        if self.fast_v2:
            assert self.adj_s8_conv is not None
            k2 = (2 * self.radius + 1) ** 2
            if fgn is not None and hasattr(fgn, "triton_local_2d_corr_only") and phi_bhwc.is_cuda:
                c2d = fgn.triton_local_2d_corr_only(phi_bhwc, phi_prev, radius=self.radius)
            elif ck is not None and hasattr(ck, "triton_local_4d_corr") and phi_bhwc.is_cuda:
                _, c2d = ck.triton_local_4d_corr(phi_bhwc, phi_prev, radius=self.radius, return_c2d=True)
            else:
                r = self.radius
                pa_n = phi_bhwc.reshape(N, H8, W8, c_corr).permute(0, 3, 1, 2).float()
                pb_n = phi_prev.reshape(N, H8, W8, c_corr).permute(0, 3, 1, 2).float()
                pb_u = F.pad(pb_n, (r, r, r, r)).unfold(2, H8, 1).unfold(3, W8, 1)
                c2d_n = torch.einsum("nchw,ncuvhw->nuvhw", pa_n, pb_u).reshape(N, k2, H8, W8).to(dtype=comp_dtype)
                c2d = c2d_n.permute(0, 2, 3, 1).contiguous().reshape(B, T, H8, W8, k2)
            # Zero-copy NHWC view for cuDNN Conv2d(k2, 64, 3x3) -> GELU -> Conv1x1(64, 32)!
            c2d_nchw = c2d.reshape(N, H8, W8, k2).permute(0, 3, 1, 2)
            e_adj = self.adj_s8_conv(c2d_nchw).to(dtype=comp_dtype)
        else:
            assert self.adj_s8_mlp is not None
            if ck is not None and hasattr(ck, "triton_local_4d_corr") and phi_bhwc.is_cuda:
                c4d, c2d = ck.triton_local_4d_corr(phi_bhwc, phi_prev, radius=self.radius, return_c2d=True)
            else:
                r = self.radius
                k2 = (2 * r + 1) ** 2
                pa_n = phi_bhwc.reshape(N, H8, W8, c_corr).permute(0, 3, 1, 2).float()
                pb_n = phi_prev.reshape(N, H8, W8, c_corr).permute(0, 3, 1, 2).float()
                pb_u = F.pad(pb_n, (r, r, r, r)).unfold(2, H8, 1).unfold(3, W8, 1)
                c2d_n = torch.einsum("nchw,ncuvhw->nuvhw", pa_n, pb_u).reshape(N, k2, H8, W8).to(dtype=comp_dtype)
                c4d = F.unfold(c2d_n, kernel_size=3, padding=1).transpose(1, 2).reshape(B, T, H8, W8, 9 * k2)
                c2d = c2d_n.permute(0, 2, 3, 1).contiguous().reshape(B, T, H8, W8, k2)
            e_adj = self.adj_s8_mlp(c4d).permute(0, 1, 4, 2, 3).reshape(N, 32, H8, W8).to(dtype=comp_dtype)

        if ck is not None and hasattr(ck, "triton_ic2_c2d_stats_warp") and c2d.is_cuda:
            stats_3 = ck.triton_ic2_c2d_stats_warp(c2d, p1_s8, radius=self.radius, temp=10.0)
        else:
            r = self.radius
            k2 = (2 * r + 1) ** 2
            c2d_nchw = c2d.reshape(N, H8, W8, k2).permute(0, 3, 1, 2).float()
            top2 = torch.topk(c2d_nchw, k=2, dim=1).values
            c2d_max = top2[:, 0:1]
            c2d_margin = top2[:, 0:1] - top2[:, 1:2]
            p1_prev_s8 = (
                torch.cat([p1_s8[:, :1], p1_s8[:, :-1]], dim=1).reshape(N, 1, H8, W8)
                if T > 1
                else p1_s8.reshape(N, 1, H8, W8)
            )
            p1_prev_u = F.pad(p1_prev_s8, (r, r, r, r)).unfold(2, H8, 1).unfold(3, W8, 1).reshape(N, k2, H8, W8)
            w_adj = torch.softmax(10.0 * c2d_nchw, dim=1)
            p1_warp_adj = (w_adj * p1_prev_u).sum(dim=1, keepdim=True)
            stats_3 = torch.cat([p1_warp_adj, c2d_max, c2d_margin], dim=1).to(dtype=comp_dtype)

        if self.fast_v2:
            # C6: Single fused 41-ch bilinear 2x upsample (32 + 6 + 3)
            cat_s8_41 = torch.cat([e_adj, proto_aff_6.to(dtype=comp_dtype), stats_3.to(dtype=comp_dtype)], dim=1)
            if (
                H4 == H8 * 2
                and W4 == W8 * 2
                and fgn is not None
                and hasattr(fgn, "triton_bilinear_2x")
                and cat_s8_41.is_cuda
            ):
                up_41 = fgn.triton_bilinear_2x(cat_s8_41)
            else:
                up_41 = _bilinear_keep_dtype(cat_s8_41, size=(H4, W4))
            e_adj_s4 = up_41[:, :32]
            aux_s4_9 = up_41[:, 32:]
        else:
            e_adj_s4 = _bilinear_keep_dtype(e_adj, size=(H4, W4))
            aux_s8_9 = torch.cat([proto_aff_6.to(dtype=comp_dtype), stats_3.to(dtype=comp_dtype)], dim=1)
            aux_s4_9 = _bilinear_keep_dtype(aux_s8_9, size=(H4, W4))

        p1_eff_flat = p1_eff.reshape(N, 1, H4, W4)
        u1_eff_flat = u1_eff.reshape(N, 1, H4, W4)
        occ_map = occ_1.reshape(N, 1, 1, 1).expand(N, 1, H4, W4)
        s4_cues_5 = torch.cat(
            [
                p1_eff_flat,
                p1_eff_flat * (1.0 - p1_eff_flat),
                u1_eff_flat,
                _spatial_grad_mag(p1_eff_flat),
                occ_map,
            ],
            dim=1,
        ).to(dtype=comp_dtype)
        delta_ring: torch.Tensor | None = None
        if self.fast_v2:
            if ring_proto_fn is not None:
                ring_2, delta_ring = ring_proto_fn(f4_1_t, p1_eff_flat)
                ring_2 = ring_2.to(dtype=comp_dtype)
            else:
                ring_2 = f4_1_t.new_zeros((N, 2, H4, W4))
            tail_16 = torch.cat([aux_s4_9, s4_cues_5, ring_2], dim=1)
            delta_f4 = _seq_forward_zero_cat(self.iter_fb_s4, e_adj_s4, tail_16)
        else:
            tail_14 = torch.cat([aux_s4_9, s4_cues_5], dim=1)
            delta_f4 = _seq_forward_zero_cat(self.iter_fb_s4, e_adj_s4, tail_14)
            if ring_proto_fn is not None:
                _, delta_ring = ring_proto_fn(f4_1_t, p1_eff_flat)

        gate_map = (0.25 + 0.75 * u1_eff_flat) * self._pass2_gate
        f4_2 = f4_1 + (gate_map.to(dtype=delta_f4.dtype) * delta_f4).to(dtype=f4_1.dtype)
        if delta_ring is not None:
            f4_2 = f4_2 + delta_ring.to(dtype=f4_1.dtype)

        return (
            f4_2,
            logits_s4_1.view(B, T, 1, H4, W4),
            unc_logits_flat.view(B, T, 1, H4, W4),
        )


class SobelS4PixelShuffle4x(nn.Module):
    """Gen 7 zero-`256^2` boundary upsampler at `s=4` using original `GroupNorm` (`ConvGNAct(norm_type="gn")`).

    Packs `f_s2` (`c2 @ H/2`) via `pixel_unshuffle(2)` -> `4*c2 @ H/4` and full-res luma Sobel
    `[Gx, Gy, |grad Y|, Delta Y]` (`4 @ H`) via `pixel_unshuffle(4)` -> `64 @ H/4` (reusing
    zero-HBM BF16 `triton_sobel_edges_s2` + `pixel_unshuffle(2)` on CUDA), fuses with `f4` via
    `1x1` + `3x3` `ConvGNAct` at `H/4 x W/4`, and upsamples `4x` via zero-init `Conv1x1(d4 -> 16)`
    + `F.pixel_shuffle(4)` added to a smooth coarse bilinear residual from `mask_head_s4(f4)`.
    """

    def __init__(self, d4: int = 128, c2: int = 64, scale: int = 4, *, norm_type: str = "gn") -> None:
        super().__init__()
        self.d4 = int(d4)
        self.c2 = int(c2)
        self.scale = int(scale)

        kx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], dtype=torch.float32) / 4.0
        ky = torch.tensor([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]], dtype=torch.float32) / 4.0
        klap = torch.tensor([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]], dtype=torch.float32) / 4.0
        self.register_buffer("_edge_kernels", torch.stack([kx, ky, klap], dim=0).unsqueeze(1), persistent=False)

        self.mask_head_s4 = nn.Conv2d(self.d4, 1, kernel_size=1, bias=True)
        in_ch = self.d4 + 4 * self.c2 + 64
        # Named `weight_net` so `aux_conv_normuon` keeps the boundary output head on C-AdamW cleanly!
        self.weight_net = nn.Sequential(
            ConvGNAct(in_ch, self.d4, k=1, stride=1, padding=0, norm_type=norm_type),
            ConvGNAct(self.d4, self.d4, k=3, stride=1, padding=1, norm_type=norm_type),
        )
        self.ps_head = nn.Conv2d(self.d4, self.scale * self.scale, kernel_size=1, bias=True)
        nn.init.zeros_(self.ps_head.weight)
        nn.init.zeros_(self.ps_head.bias)
        self.gamma_ps = nn.Parameter(torch.full((1,), 0.1))
        self.gamma_ps._no_weight_decay = True  # type: ignore[attr-defined]

    def _compute_edges_s4(
        self,
        frames_rgb: torch.Tensor | None,
        N: int,
        H4: int,
        W4: int,
        ref: torch.Tensor,
        *,
        return_mag: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        full_h, full_w = H4 * 4, W4 * 4
        out_dtype = _autocast_compute_dtype(ref)
        cl = ref.is_contiguous(memory_format=torch.channels_last)
        mem_fmt = torch.channels_last if cl else torch.contiguous_format

        if frames_rgb is None:
            edges_s4 = torch.zeros((N, 64, H4, W4), device=ref.device, dtype=out_dtype, memory_format=mem_fmt)
            mag = torch.zeros((N, 1, full_h, full_w), device=ref.device, dtype=out_dtype) if return_mag else None
            return edges_s4, mag

        with torch.no_grad():
            rgb = frames_rgb.reshape(N, 3, frames_rgb.shape[-2], frames_rgb.shape[-1])
            if rgb.shape[-2:] != (full_h, full_w):
                rgb = F.interpolate(rgb.float(), size=(full_h, full_w), mode="bilinear", align_corners=False)

            ck = _get_corr_kernels()
            if ck is not None and hasattr(ck, "triton_sobel_edges_s4") and ref.is_cuda and rgb.is_cuda:
                res = ck.triton_sobel_edges_s4(rgb, out_dtype=out_dtype, channels_last=cl, return_mag=return_mag)
                if return_mag:
                    edges_s4, mag = res
                else:
                    edges_s4, mag = res, None
                return edges_s4, mag
            if ck is not None and hasattr(ck, "triton_sobel_edges_s2") and ref.is_cuda and rgb.is_cuda:
                res = ck.triton_sobel_edges_s2(rgb, out_dtype=out_dtype, channels_last=cl, return_mag=return_mag)
                if return_mag:
                    edges_s2, mag = res
                else:
                    edges_s2, mag = res, None
                edges_s4 = F.pixel_unshuffle(edges_s2, 2)
                if cl:
                    edges_s4 = edges_s4.to(memory_format=torch.channels_last)
                return edges_s4, mag

            rgb_f = rgb.float()
            y_luma = 0.299 * rgb_f[:, 0:1] + 0.587 * rgb_f[:, 1:2] + 0.114 * rgb_f[:, 2:3]
            k = self._edge_kernels.to(device=y_luma.device, dtype=torch.float32)  # type: ignore[operator]
            g3 = F.conv2d(y_luma, k, padding=1)
            gx, gy, lap = g3[:, 0:1], g3[:, 1:2], g3[:, 2:3]
            gmag = torch.sqrt((gx * gx + gy * gy) + 1e-6)
            edges_4 = torch.cat([gx, gy, gmag, lap], dim=1)
            edges_s4 = F.pixel_unshuffle(edges_4, 4).to(dtype=out_dtype)
            if cl:
                edges_s4 = edges_s4.to(memory_format=torch.channels_last)
            mag = gmag.to(dtype=out_dtype) if return_mag else None
            return edges_s4, mag

    def forward(
        self,
        f4: torch.Tensor,
        f_s2: torch.Tensor,
        out_hw: tuple[int, int],
        *,
        frames_rgb: torch.Tensor | None = None,
        slot_bias_s4: torch.Tensor | None = None,
        return_sobel_mag: bool = False,
    ) -> Any:
        N, c_f4, H4, W4 = f4.shape
        c_s2 = int(f_s2.shape[1])
        target_dtype = _autocast_compute_dtype(f4)
        f4_t = f4 if f4.dtype == target_dtype else f4.to(dtype=target_dtype)
        if f_s2.shape[-2] == 2 * H4 and f_s2.shape[-1] == 2 * W4:
            f_s2_s2 = f_s2
        else:
            f_s2_s2 = _bilinear_keep_dtype(f_s2, size=(2 * H4, 2 * W4))
        f_s2_t = f_s2_s2 if f_s2_s2.dtype == target_dtype else f_s2_s2.to(dtype=target_dtype)

        can_stride2_fuse = (
            isinstance(self.weight_net, nn.Sequential)
            and len(self.weight_net) >= 1
            and isinstance(self.weight_net[0], ConvGNAct)
            and isinstance(self.weight_net[0].conv, nn.Conv2d)
            and tuple(self.weight_net[0].conv.kernel_size) == (1, 1)
            and tuple(self.weight_net[0].conv.stride) == (1, 1)
            and tuple(self.weight_net[0].conv.padding) == (0, 0)
            and tuple(self.weight_net[0].conv.dilation) == (1, 1)
            and int(self.weight_net[0].conv.groups) == 1
            and int(self.weight_net[0].conv.in_channels) == c_f4 + 4 * c_s2 + 64
        )
        if can_stride2_fuse:
            # Wave-6C exact algebraic identity: Conv1x1(pixel_unshuffle(x, 2), w) == Conv2x2(x, w.view(O, C, 2, 2), stride=2)!
            cga0 = self.weight_net[0]
            w = cga0.conv.weight
            b = cga0.conv.bias
            out_c = int(w.shape[0])
            if w.dtype != target_dtype:
                w = w.to(dtype=target_dtype)
            if b is not None and b.dtype != target_dtype:
                b = b.to(dtype=target_dtype)

            h = F.conv2d(f4_t, w[:, :c_f4], b)
            w_s2 = w[:, c_f4 : c_f4 + 4 * c_s2].contiguous().view(out_c, c_s2, 2, 2)
            if f_s2_t.is_contiguous(memory_format=torch.channels_last):
                w_s2 = w_s2.to(memory_format=torch.channels_last)
            h = h + F.conv2d(f_s2_t, w_s2, None, stride=2)

            sobel_mag: torch.Tensor | None = None
            full_h, full_w = H4 * 4, W4 * 4
            if frames_rgb is None:
                if return_sobel_mag:
                    sobel_mag = torch.zeros((N, 1, full_h, full_w), device=f4_t.device, dtype=target_dtype)
            else:
                ck = _get_corr_kernels()
                if ck is not None and hasattr(ck, "triton_sobel_edges_s4") and f4_t.is_cuda and frames_rgb.is_cuda:
                    cl = bool(f4_t.is_contiguous(memory_format=torch.channels_last))
                    with torch.no_grad():
                        rgb = frames_rgb.reshape(N, 3, frames_rgb.shape[-2], frames_rgb.shape[-1])
                        if rgb.shape[-2:] != (full_h, full_w):
                            rgb = F.interpolate(rgb.float(), size=(full_h, full_w), mode="bilinear", align_corners=False)
                        res = ck.triton_sobel_edges_s4(
                            rgb, out_dtype=target_dtype, channels_last=cl, return_mag=return_sobel_mag
                        )
                        if return_sobel_mag:
                            edges_s4, sobel_mag = res
                        else:
                            edges_s4, sobel_mag = res, None
                    h = h + F.conv2d(edges_s4, w[:, c_f4 + 4 * c_s2 :], None)
                elif ck is not None and hasattr(ck, "triton_sobel_edges_s2") and f4_t.is_cuda and frames_rgb.is_cuda:
                    cl = bool(f4_t.is_contiguous(memory_format=torch.channels_last))
                    with torch.no_grad():
                        rgb = frames_rgb.reshape(N, 3, frames_rgb.shape[-2], frames_rgb.shape[-1])
                        if rgb.shape[-2:] != (full_h, full_w):
                            rgb = F.interpolate(rgb.float(), size=(full_h, full_w), mode="bilinear", align_corners=False)
                        res = ck.triton_sobel_edges_s2(
                            rgb, out_dtype=target_dtype, channels_last=cl, return_mag=return_sobel_mag
                        )
                        if return_sobel_mag:
                            edges_s2, sobel_mag = res
                        else:
                            edges_s2, sobel_mag = res, None
                    w_edge = w[:, c_f4 + 4 * c_s2 :].contiguous().view(out_c, 16, 2, 2)
                    if edges_s2.is_contiguous(memory_format=torch.channels_last):
                        w_edge = w_edge.to(memory_format=torch.channels_last)
                    h = h + F.conv2d(edges_s2, w_edge, None, stride=2)
                else:
                    edges_s4, sobel_mag = self._compute_edges_s4(
                        frames_rgb, N, H4, W4, f4_t, return_mag=return_sobel_mag
                    )
                    edges_s4 = edges_s4 if edges_s4.dtype == target_dtype else edges_s4.to(dtype=target_dtype)
                    h = h + F.conv2d(edges_s4, w[:, c_f4 + 4 * c_s2 :], None)

            fused = cga0._apply_norm_act(h)
            for i in range(1, len(self.weight_net)):
                fused = self.weight_net[i](fused)
        else:
            s2_un = F.pixel_unshuffle(f_s2_t, 2)
            edges_s4, sobel_mag = self._compute_edges_s4(frames_rgb, N, H4, W4, f4_t, return_mag=return_sobel_mag)
            edges_s4 = edges_s4.to(dtype=target_dtype)
            fused = self.weight_net(torch.cat([f4_t, s2_un, edges_s4], dim=1))

        logits_s4 = self.mask_head_s4(f4_t)
        if slot_bias_s4 is not None:
            logits_s4 = logits_s4 + slot_bias_s4.to(dtype=logits_s4.dtype)
        ps_logits = self.ps_head(fused)
        ck_up = _get_corr_kernels()
        if (
            self.scale == 4
            and out_hw == (4 * H4, 4 * W4)
            and ck_up is not None
            and hasattr(ck_up, "triton_sobel_ps4x_up4x")
            and logits_s4.is_cuda
            and ps_logits.is_cuda
        ):
            up = ck_up.triton_sobel_ps4x_up4x(logits_s4, ps_logits, self.gamma_ps)
        else:
            coarse_full = _bilinear_keep_dtype(logits_s4, size=out_hw)
            delta_full = F.pixel_shuffle(ps_logits, self.scale)
            if delta_full.shape[-2:] != out_hw:
                delta_full = _bilinear_keep_dtype(delta_full, size=out_hw)
            gamma = torch.tanh(self.gamma_ps.float()).to(dtype=coarse_full.dtype)
            up = coarse_full + gamma * delta_full
        if return_sobel_mag:
            assert sobel_mag is not None
            if sobel_mag.shape[-2:] != out_hw:
                sobel_mag = _bilinear_keep_dtype(sobel_mag, size=out_hw)
            return up, sobel_mag
        return up


def _safe_l2_normalize(x: torch.Tensor, dim: int = -1, eps: float = 1e-4) -> torch.Tensor:
    """Backward-safe smooth L2 normalization (`x / sqrt(||x||^2 + eps)`).

    Unlike `F.normalize(x, eps=1e-6)` which clamps `||x||` at `1e-6` and amplifies gradients by
    up to `1e6` at/near zero vectors, adding `eps=1e-4` inside `rsqrt` yields exact `0.0` forward
    and exact `0.0` backward gradient on pre-masked zero vectors and caps gradient amplification
    at `1 / sqrt(eps) = 100.0`.
    """
    return x * torch.rsqrt((x * x).sum(dim=dim, keepdim=True) + float(eps))


class HR64RidgeLDAMatcher(nn.Module):
    """Gen 9A `s=8` (`64x64`) regularized Ridge-LDA linear discriminant + `4` FG / `8` hard-neg distractor matcher.

    Computes exact closed-form FP32 Cholesky `(Sigma_bg + lam * I)^{-1} (mu_fg - mu_bg)` on `t=0`, mines the
    4 spatial-quadrant FG prototypes and 8 hardest BG distractor prototypes (top-8 `s_lda` inside `m_bg0`),
    fuses 16B-aligned `16`-ch discriminant maps into `f8` via a zero-init residual (exact identity at step 0),
    and returns 4-dim `hr64_lda_stats` `[B, T, 4]` for `OccHead-v2`.
    """

    def __init__(self, c4: int = 128, d_lda: int = 64, dec_dim: int = 256, *, norm_type: str = "gn") -> None:
        super().__init__()
        self.d_lda = int(d_lda)
        self.dec_dim = int(dec_dim)
        self.feat_proj = ConvGNAct(c4, self.d_lda, k=3, stride=2, padding=1, norm_type=norm_type)
        self.log_ridge = nn.Parameter(torch.tensor(math.log(math.exp(0.15) - 1.0), dtype=torch.float32))
        self.log_ridge._no_weight_decay = True  # type: ignore[attr-defined]
        self.out_proj = nn.Sequential(
            ConvGNAct(16, self.d_lda, k=3, stride=1, padding=1, norm_type=norm_type),
            nn.Conv2d(self.d_lda, self.dec_dim, kernel_size=1, bias=False),
        )
        nn.init.zeros_(self.out_proj[1].weight)
        # Shield zero-init residual projection from aggressive NorMuon(aol) step-1 spectral jump
        self.out_proj[1].weight._lr_scale = 1.0  # type: ignore[attr-defined]

    def forward(
        self,
        f8: torch.Tensor,
        f_s4: torch.Tensor,
        prompt_mask: torch.Tensor | None,
        B: int,
        T: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        N, _, H8, W8 = f8.shape
        comp_dt = _autocast_compute_dtype(f8)
        d = self.d_lda
        phi_raw = self.feat_proj(f_s4 if f_s4.dtype == comp_dt else f_s4.to(dtype=comp_dt))
        if phi_raw.shape[-2:] != (H8, W8):
            phi_raw = _bilinear_keep_dtype(phi_raw, size=(H8, W8))

        if prompt_mask is None:
            return f8, f8.new_zeros((B, T, 4), dtype=torch.float32)

        with torch.amp.autocast(device_type=f8.device.type, enabled=False):
            phi_f = _safe_l2_normalize(phi_raw.float(), dim=1, eps=1e-4).view(B, T, d, H8, W8)
            phi_btnc = phi_f.permute(0, 1, 3, 4, 2).reshape(B, T, H8 * W8, d)
            phi0 = phi_btnc[:, 0]  # (B, HW, d)
            m_fg0, m_bg0 = _extract_s4_fg_bg_masks(prompt_mask, H8, W8)  # (B, 1, H8, W8)
            m_fg_f = m_fg0.reshape(B, H8 * W8)
            m_bg_f = m_bg0.reshape(B, H8 * W8)
            n_fg = m_fg_f.sum(dim=-1, keepdim=True)
            n_bg = m_bg_f.sum(dim=-1, keepdim=True)
            valid = (n_fg > 0.5) & (n_bg > 0.5)  # (B, 1)

            w_fg = m_fg_f / n_fg.clamp_min(1.0)
            w_bg = m_bg_f / n_bg.clamp_min(1.0)
            mu_fg = torch.bmm(w_fg.unsqueeze(1), phi0).squeeze(1)  # (B, d)
            mu_bg = torch.bmm(w_bg.unsqueeze(1), phi0).squeeze(1)  # (B, d)

            # Regularized BG covariance Sigma_bg + lam * I (strictly SPD -> safe Cholesky!)
            diff_bg = (phi0 - mu_bg.unsqueeze(1)) * torch.sqrt(w_bg.clamp_min(0.0)).unsqueeze(-1)
            sigma_bg = torch.bmm(diff_bg.transpose(1, 2), diff_bg)  # (B, d, d)
            lam = F.softplus(self.log_ridge.float()).clamp(1e-2, 10.0)
            eye = torch.eye(d, device=f8.device, dtype=torch.float32).unsqueeze(0)
            a_mat = sigma_bg + lam * eye
            L_chol = torch.linalg.cholesky(a_mat)
            w_lda = torch.cholesky_solve((mu_fg - mu_bg).unsqueeze(-1), L_chol).squeeze(-1)
            w_lda = _safe_l2_normalize(torch.where(valid, w_lda, 0.0), dim=-1, eps=1e-4)  # (B, d)

            s_lda = torch.einsum("btnd,bd->btn", phi_btnc, w_lda)  # (B, T, HW)
            s_lda = torch.where(valid.unsqueeze(-1), s_lda, 0.0)

            # 4 deterministic spatial-quadrant FG prototypes on t=0 (branchless & compile-safe)
            hy = max(1, H8 // 2)
            hx = max(1, W8 // 2)
            q_masks = torch.zeros((4, H8, W8), device=f8.device, dtype=torch.float32)
            q_masks[0, :hy, :hx] = 1.0
            q_masks[1, :hy, hx:] = 1.0
            q_masks[2, hy:, :hx] = 1.0
            q_masks[3, hy:, hx:] = 1.0
            q_w = (m_fg0 * q_masks.unsqueeze(0)).reshape(B, 4, H8 * W8)  # (B, 4, HW)
            q_sum = q_w.sum(dim=-1, keepdim=True)
            q_has = q_sum > 0.5
            fg_protos_raw = torch.bmm(q_w / q_sum.clamp_min(1.0), phi0)  # (B, 4, d)
            fg_sel = torch.where(q_has, fg_protos_raw, mu_fg.unsqueeze(1).expand_as(fg_protos_raw))
            fg_protos = _safe_l2_normalize(torch.where(valid.unsqueeze(1), fg_sel, 0.0), dim=-1, eps=1e-4)  # (B, 4, d)

            # 8 hard-negative BG distractor prototypes (top-8 highest s_lda inside t=0 BG)
            k_neg = min(8, H8 * W8)
            bg_scores = torch.where(m_bg_f > 0.5, s_lda[:, 0], torch.full_like(s_lda[:, 0], -1e4))
            neg_idx = torch.topk(bg_scores, k=k_neg, dim=-1).indices  # (B, k_neg)
            neg_protos = torch.gather(phi0, 1, neg_idx.unsqueeze(-1).expand(B, k_neg, d))
            if k_neg < 8:
                neg_protos = F.pad(neg_protos, (0, 0, 0, 8 - k_neg))
            neg_protos = _safe_l2_normalize(torch.where(valid.unsqueeze(1), neg_protos, 0.0), dim=-1, eps=1e-4)  # (B, 8, d)

            # All 12 prototype cosine similarities in ONE batched matmul
            all_p = torch.cat([fg_protos, neg_protos], dim=1)  # (B, 12, d)
            sims12 = torch.bmm(phi_btnc.reshape(B, T * H8 * W8, d), all_p.transpose(1, 2)).view(B, T, H8 * W8, 12)
            sims12 = torch.where(valid.view(B, 1, 1, 1), sims12, torch.zeros_like(sims12))
            s_fg4 = sims12[..., :4]
            s_neg8 = sims12[..., 4:]
            s_fg_max = s_fg4.amax(dim=-1, keepdim=True)
            s_neg_max = s_neg8.amax(dim=-1, keepdim=True)
            s_neg_mean = s_neg8.mean(dim=-1, keepdim=True)
            margin_fg_neg = s_fg_max - s_neg_max
            margin_lda_neg = s_lda.unsqueeze(-1) - s_neg_max

            feat_16 = torch.cat(
                [
                    s_lda.unsqueeze(-1),
                    s_fg4,
                    s_fg_max,
                    s_neg_max,
                    s_neg_mean,
                    margin_fg_neg,
                    margin_lda_neg,
                    s_neg8[..., :6],
                ],
                dim=-1,
            )  # (B, T, HW, 16)
            feat_16_nchw = feat_16.reshape(N, H8, W8, 16).permute(0, 3, 1, 2).contiguous()

            # 4-dim occlusion stats for OccHead-v2: [max(s_lda), top16_mean(s_lda), max(margin_fg_neg), frac(s_lda > 0.25)]
            k_top = min(16, H8 * W8)
            s_lda_max = s_lda.amax(dim=-1)
            s_lda_top = torch.topk(s_lda, k=k_top, dim=-1).values.mean(dim=-1)
            m_max = margin_fg_neg.squeeze(-1).amax(dim=-1)
            s_frac = (s_lda > 0.25).float().mean(dim=-1)
            lda_stats_4 = torch.stack([s_lda_max, s_lda_top, m_max, s_frac], dim=-1)  # (B, T, 4)

        delta_f8 = self.out_proj(feat_16_nchw.to(dtype=comp_dt))
        return f8 + delta_f8.to(dtype=f8.dtype), lda_stats_4


class S8WindowFusionV2(nn.Module):
    """Gen 9A `s=8` (`64x64`) zero-cat `f_s4 -> f_s8` skip + warped prev-mask + `(T x 8 x 8)` Window SDPA.

    Mounted at `decoder.s8_win_fusion` with zero-init `out_proj` for exact step-0 identity (`f8_out == f8`),
    100% original `nn.GroupNorm` on the spatial stem, and FlashAttention SDPA over `T*64` tokens per window.
    """

    def __init__(
        self,
        dec_dim: int = 256,
        c4: int = 128,
        win_dim: int = 128,
        win_size: int = 8,
        *,
        norm_type: str = "gn",
        rms_norm_eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.dec_dim = int(dec_dim)
        self.win_dim = int(win_dim)
        self.win_size = int(win_size)
        self.n_heads = max(1, self.win_dim // 32)
        self.head_dim = self.win_dim // self.n_heads

        # Zero-cat fusion: f8 (1x1) + f_s4 (stride-2 3x3) -> GroupNorm + GELU
        self.proj_f8 = nn.Conv2d(self.dec_dim, self.win_dim, kernel_size=1, bias=False)
        self.proj_s4 = nn.Conv2d(c4, self.win_dim, kernel_size=3, stride=2, padding=1, bias=False)
        self.fuse_norm = _make_norm_2d(self.win_dim, norm_type)
        self.fuse_act = nn.GELU()

        self.coarse_s8_head = nn.Conv2d(self.win_dim, 1, kernel_size=1, bias=True)
        self.mask_fuse = nn.Conv2d(3, self.win_dim, kernel_size=1, bias=False)

        self.attn_norm = RMSNorm(self.win_dim, eps=rms_norm_eps)
        self.attn_norm.weight._no_weight_decay = True  # type: ignore[attr-defined]
        self.qkv = nn.Linear(self.win_dim, 3 * self.win_dim, bias=False)
        self.q_norm = RMSNorm(self.head_dim, eps=rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, eps=rms_norm_eps)
        self.q_norm.weight._no_weight_decay = True  # type: ignore[attr-defined]
        self.k_norm.weight._no_weight_decay = True  # type: ignore[attr-defined]
        self.out_proj = nn.Linear(self.win_dim, self.dec_dim, bias=False)
        nn.init.zeros_(self.out_proj.weight)
        # Shield tiny/zero-init/step-1-zero-grad window-fusion layers from aggressive NorMuon(aol)
        self.coarse_s8_head.weight._lr_scale = 1.0  # type: ignore[attr-defined]
        self.mask_fuse.weight._lr_scale = 1.0  # type: ignore[attr-defined]
        self.qkv.weight._lr_scale = 1.0  # type: ignore[attr-defined]
        self.out_proj.weight._lr_scale = 1.0  # type: ignore[attr-defined]
        self._grid_cache: dict[tuple[int, int, str, int | None], torch.Tensor] = {}

    def _warp_prev_mask_s8(
        self,
        p_s8: torch.Tensor,
        u_flow_s16: torch.Tensor | None,
        B: int,
        T: int,
        H8: int,
        W8: int,
    ) -> torch.Tensor:
        """Warp `p_s8[:, t-1]` onto frame `t` using `u_flow_s16` (`[B, T, Hp, Wp, 2]` normalized offsets)."""
        p_bt = p_s8.view(B, T, 1, H8, W8)
        p_prev = torch.cat([p_bt[:, :1], p_bt[:, :-1]], dim=1).reshape(B * T, 1, H8, W8).float()
        if u_flow_s16 is None or T <= 1:
            return p_prev
        key = (H8, W8, p_s8.device.type, p_s8.device.index)
        base = None if torch.compiler.is_compiling() else self._grid_cache.get(key)
        if base is None:
            ys = (2.0 * (torch.arange(H8, device=p_s8.device, dtype=torch.float32) + 0.5) / float(H8)) - 1.0
            xs = (2.0 * (torch.arange(W8, device=p_s8.device, dtype=torch.float32) + 0.5) / float(W8)) - 1.0
            yy, xx = torch.meshgrid(ys, xs, indexing="ij")
            base = torch.stack([xx, yy], dim=-1).unsqueeze(0).contiguous()  # (1, H8, W8, 2)
            if not torch.compiler.is_compiling():
                self._grid_cache[key] = base
        flow_nchw = u_flow_s16.detach().float().permute(0, 1, 4, 2, 3).reshape(B * T, 2, u_flow_s16.shape[2], u_flow_s16.shape[3])
        flow_s8 = F.interpolate(flow_nchw, size=(H8, W8), mode="bilinear", align_corners=False)
        # Convert (dy, dx) flow to grid_sample (x, y) coordinates with conservative clamp
        grid = base + torch.stack([flow_s8[:, 1], flow_s8[:, 0]], dim=-1).clamp(-1.0, 1.0)
        return F.grid_sample(p_prev, grid, mode="bilinear", padding_mode="border", align_corners=False)

    def forward(
        self,
        f8: torch.Tensor,
        f_s4: torch.Tensor,
        prompt_mask: torch.Tensor | None,
        u_flow_s16: torch.Tensor | None,
        B: int,
        T: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        N, _, H8, W8 = f8.shape
        comp_dt = _autocast_compute_dtype(f8)
        f8_t = f8 if f8.dtype == comp_dt else f8.to(dtype=comp_dt)
        fs4_t = f_s4 if f_s4.dtype == comp_dt else f_s4.to(dtype=comp_dt)

        h_a = self.proj_f8(f8_t)
        h_b = self.proj_s4(fs4_t)
        if h_b.shape[-2:] != (H8, W8):
            h_b = _bilinear_keep_dtype(h_b, size=(H8, W8))

        fgn = _get_fused_gn()
        if (
            fgn is not None
            and hasattr(fgn, "fused_add_groupnorm_gelu")
            and isinstance(self.fuse_norm, nn.GroupNorm)
            and isinstance(self.fuse_act, nn.GELU)
            and h_a.is_cuda
        ):
            h = fgn.fused_add_groupnorm_gelu(
                h_a,
                h_b,
                self.fuse_norm.weight,
                self.fuse_norm.bias,
                num_groups=self.fuse_norm.num_groups,
                eps=self.fuse_norm.eps,
                gelu_approximate=getattr(self.fuse_act, "approximate", "none"),
            )
        else:
            h = self.fuse_act(self.fuse_norm(h_a + h_b))

        # Live coarse s=8 logit -> warped prev-frame mask cue (keeps coarse_s8_head 100% live in autograd!)
        logits_s8 = self.coarse_s8_head(h)  # (N, 1, H8, W8)
        p_s8_live = torch.sigmoid(logits_s8.float())
        if prompt_mask is not None and T > 1:
            m0_s8 = _dual_area_max_prompt(prompt_mask, H8, W8)[:, 0:1].float()  # (B, 1, H8, W8)
            p_bt_det = p_s8_live.detach().view(B, T, 1, H8, W8)
            p_for_warp = torch.cat([m0_s8.unsqueeze(1), p_bt_det[:, 1:]], dim=1).reshape(N, 1, H8, W8)
        else:
            p_for_warp = p_s8_live.detach()
        p_prev_w = self._warp_prev_mask_s8(p_for_warp, u_flow_s16, B, T, H8, W8)
        mask_cues = torch.cat([p_prev_w, p_s8_live, p_s8_live - p_prev_w], dim=1).to(dtype=comp_dt)
        h = h + self.mask_fuse(mask_cues)

        # (T x ws x ws) Spatiotemporal Window FlashAttention SDPA
        ws = self.win_size
        pad_h = (ws - (H8 % ws)) % ws
        pad_w = (ws - (W8 % ws)) % ws
        if pad_h > 0 or pad_w > 0:
            h_pad = F.pad(h, (0, pad_w, 0, pad_h))
        else:
            h_pad = h
        Hp_w, Wp_w = H8 + pad_h, W8 + pad_w
        nH, nW = Hp_w // ws, Wp_w // ws
        Cw = self.win_dim
        # [B, T, Cw, nH, ws, nW, ws] -> [B * nH * nW, T * ws * ws, Cw]
        tok = (
            h_pad.view(B, T, Cw, nH, ws, nW, ws)
            .permute(0, 3, 5, 1, 4, 6, 2)
            .reshape(B * nH * nW, T * ws * ws, Cw)
        )
        tok_n = self.attn_norm(tok)
        qkv = self.qkv(tok_n).view(B * nH * nW, T * ws * ws, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = self.q_norm(q).to(dtype=comp_dt).transpose(1, 2).contiguous()  # (Bn, H, S, D)
        k = self.k_norm(k).to(dtype=comp_dt).transpose(1, 2).contiguous()
        v = v.to(dtype=comp_dt).transpose(1, 2).contiguous()
        attn_out = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B * nH * nW, T * ws * ws, Cw)
        delta_tok = self.out_proj(attn_out)  # (Bn, T*ws*ws, dec_dim)
        delta_pad = (
            delta_tok.view(B, nH, nW, T, ws, ws, self.dec_dim)
            .permute(0, 3, 6, 1, 4, 2, 5)
            .reshape(N, self.dec_dim, Hp_w, Wp_w)
        )
        delta_f8 = delta_pad[:, :, :H8, :W8] if (pad_h > 0 or pad_w > 0) else delta_pad
        s8_max_logit = logits_s8.detach().float().flatten(-2).max(dim=-1).values.view(B, T)
        return f8 + delta_f8.to(dtype=f8.dtype), s8_max_logit


class RingProtoS4Gate(nn.Module):
    """Gen 9A `s=4` (`128x128`) local `5x5`-ring FG-vs-BG prototype contrast gate (zero-init residual!)."""

    def __init__(self, d4: int = 128, c_ring: int = 32, *, use_own_probe: bool = True) -> None:
        super().__init__()
        self.d4 = int(d4)
        self.c_ring = int(c_ring)
        self.proj = nn.Conv2d(self.d4, self.c_ring, kernel_size=1, bias=False)
        self.mask_probe: nn.Conv2d | None = nn.Conv2d(self.d4, 1, kernel_size=1, bias=True) if use_own_probe else None
        self.out_proj = nn.Conv2d(2, self.d4, kernel_size=1, bias=False)
        nn.init.zeros_(self.out_proj.weight)
        # Shield tiny/zero-init 1x1 convs strictly into C-AdamW (never aux_conv_normuon)
        self.proj.weight._lr_scale = 1.0  # type: ignore[attr-defined]
        if self.mask_probe is not None:
            self.mask_probe.weight._lr_scale = 1.0  # type: ignore[attr-defined]
        self.out_proj.weight._lr_scale = 1.0  # type: ignore[attr-defined]

    def forward(self, f4: torch.Tensor, p_s4: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        comp_dt = _autocast_compute_dtype(f4)
        f4_t = f4 if f4.dtype == comp_dt else f4.to(dtype=comp_dt)
        if p_s4 is None:
            assert self.mask_probe is not None
            p_map = torch.sigmoid(self.mask_probe(f4_t).float())
        else:
            p_map = p_s4.float()
            if self.mask_probe is not None:
                p_map = 0.5 * p_map + 0.5 * torch.sigmoid(self.mask_probe(f4_t).float())

        N, _, H4, W4 = f4.shape
        c = self.c_ring
        phi = self.proj(f4_t)
        with torch.amp.autocast(device_type=f4.device.type, enabled=False):
            phi_f = _safe_l2_normalize(phi.float(), dim=1, eps=1e-4).reshape(N, c, H4 * W4)
            p_det = p_map.detach()
            p_dil = F.max_pool2d(p_det, kernel_size=5, stride=1, padding=2)
            w_ring = (p_dil - p_det).clamp(0.0, 1.0).reshape(N, 1, H4 * W4)
            w_fg = p_det.reshape(N, 1, H4 * W4)
            w_fg_sum = w_fg.sum(dim=-1)          # (N, 1)
            w_ring_sum = w_ring.sum(dim=-1)      # (N, 1)
            has_fg = w_fg_sum > 1e-3             # (N, 1)
            has_ring = w_ring_sum > 1e-3         # (N, 1)
            num_fg = torch.where(has_fg, (phi_f * w_fg).sum(dim=-1) / w_fg_sum.clamp_min(1e-4), 0.0)
            num_ring = torch.where(has_ring, (phi_f * w_ring).sum(dim=-1) / w_ring_sum.clamp_min(1e-4), 0.0)
            mu_fg = _safe_l2_normalize(num_fg, dim=-1, eps=1e-4)      # (N, c)
            mu_ring = _safe_l2_normalize(num_ring, dim=-1, eps=1e-4)  # (N, c)
            sim_fg = torch.bmm(mu_fg.unsqueeze(1), phi_f).view(N, 1, H4, W4)
            sim_ring = torch.bmm(mu_ring.unsqueeze(1), phi_f).view(N, 1, H4, W4)
            valid = (has_fg & has_ring).view(N, 1, 1, 1)
            sim_fg = torch.where(has_fg.view(N, 1, 1, 1), sim_fg, 0.0)
            margin = torch.where(valid, sim_fg - sim_ring, 0.0)
            ring_2 = torch.cat([sim_fg, margin], dim=1)
            if self.mask_probe is not None:
                # Keep mask_probe live in autograd via gentle gate coupling
                ring_2 = ring_2 + (p_map - p_det) * 0.01
        ring_2_dt = ring_2.to(dtype=comp_dt)
        delta_f4 = self.out_proj(ring_2_dt)
        return ring_2_dt, delta_f4


class SimpleFPNSkipDecoder(nn.Module):
    """Lightweight 4-tap DPT-Lite / SimpleFPN decoder fusing high-res stride-8, stride-4 & stride-2 skips."""

    def __init__(
        self,
        d_model: int,
        n_taps: int = 4,
        dec_dim: int = 256,
        c2: int = 64,
        c4: int = 128,
        patch_size: int = 16,
        *,
        use_dual_path_s4: bool = False,
        use_convex_upsample: bool = False,
        use_s2_convex_up: bool = False,
        use_s8_anchor_corr: bool = False,
        use_sobel_boundary: bool = False,
        occ_stats_dim: int = 0,
        use_s8_aux: bool = False,
        occ_detach_trunk: bool = False,
        skip_aux0: bool = False,
        norm_type: str = "gn",
        use_devos_skip: bool = False,
        devos_n_points: int = 4,
        devos_max_offset_px: float = 8.0,
        use_iter_corr_2pass: bool = False,
        iter_corr_dim: int = 64,
        iter_corr_radius: int = 2,
        use_pixelshuffle_4x: bool = False,
        use_fast_2tap_v2: bool = False,
        fast_2tap_slim_s2: bool = False,
        fast_2tap_d2: int = 0,
        use_fast_ic2: bool = False,
        use_hr64_ridgelda: bool = False,
        hr64_lda_dim: int = 64,
        use_s8_win_fusion: bool = False,
        s8_win_dim: int = 128,
        use_ring_proto: bool = False,
        use_occ_head_v2: bool = False,
        use_s8_recmem: bool = False,
        s8_glm_heads: int = 4,
        s8_glm_head_dim: int = 16,
        use_multi_obj_idbank: bool = False,
    ) -> None:
        super().__init__()
        self.dec_dim = int(dec_dim)
        self.patch_size = int(patch_size)
        self.use_dual_path_s4 = bool(use_dual_path_s4)
        self.use_pixelshuffle_4x = bool(use_pixelshuffle_4x)
        self.use_convex_upsample = bool(use_convex_upsample) and not self.use_pixelshuffle_4x
        self.use_s2_convex_up = bool(use_s2_convex_up) and not self.use_convex_upsample and not self.use_pixelshuffle_4x
        self.use_s8_anchor_corr = bool(use_s8_anchor_corr)
        self.use_sobel_boundary = bool(use_sobel_boundary) and self.use_s2_convex_up
        self.occ_stats_dim = int(occ_stats_dim)
        self.use_s8_aux = bool(use_s8_aux)
        self.occ_detach_trunk = bool(occ_detach_trunk)
        self.skip_aux0 = bool(skip_aux0)
        self.use_fast_2tap_v2 = bool(use_fast_2tap_v2)
        self.fast_2tap_slim_s2 = bool(fast_2tap_slim_s2)
        self.use_fast_ic2 = bool(use_fast_ic2)
        self.use_occ_head_v2 = bool(use_occ_head_v2)
        self.use_s8_recmem = bool(use_s8_recmem)
        self.use_multi_obj_idbank = bool(use_multi_obj_idbank)
        # Keep bilinear upsampling in active compute dtype (BF16 NHWC with fused_gn_gelu!)
        self._pure_bf16_interp = True
        self.tap_projs = nn.ModuleList(
            [nn.Linear(d_model, dec_dim, bias=False) for _ in range(n_taps)]
        )
        self.tap_fuse = nn.Sequential(
            ConvGNAct(dec_dim * n_taps, dec_dim, k=1, stride=1, padding=0, norm_type=norm_type),
            ConvNeXtBlock2D(dec_dim, expand=2, norm_type=norm_type),
        )
        # s=16 -> s=8
        if self.use_fast_2tap_v2 and self.patch_size >= 16:
            self.up16_8 = nn.Sequential(
                FastUpsampleFuse2x(dec_dim, 0, dec_dim, norm_type=norm_type, has_skip=False),
                ConvNeXtBlock2D(dec_dim, expand=2, norm_type=norm_type),
            )
        else:
            self.up16_8 = nn.Sequential(
                ConvGNAct(dec_dim, dec_dim, k=3, stride=1, padding=1, norm_type=norm_type),
                ConvNeXtBlock2D(dec_dim, expand=2, norm_type=norm_type),
            )
        self.s8_anchor_corr: FlowGuidedS8AnchorCorr | None = (
            FlowGuidedS8AnchorCorr(c4=c4, c_s8=max(32, c4 // 2), dec_dim=dec_dim, r_loc=2)
            if self.use_s8_anchor_corr
            else None
        )
        self.hr64_ridgelda: HR64RidgeLDAMatcher | None = (
            HR64RidgeLDAMatcher(c4=c4, d_lda=int(hr64_lda_dim), dec_dim=dec_dim, norm_type=norm_type)
            if bool(use_hr64_ridgelda)
            else None
        )
        self.s8_win_fusion: S8WindowFusionV2 | None = (
            S8WindowFusionV2(dec_dim=dec_dim, c4=c4, win_dim=int(s8_win_dim), win_size=8, norm_type=norm_type)
            if (bool(use_s8_win_fusion) and not self.use_s8_recmem)
            else None
        )
        self.s8_recmem: nn.Module | None
        if self.use_s8_recmem:
            from second_opt.vos.hier_rec_mem_triton import S8RecMemBlock

            self.s8_recmem = S8RecMemBlock(
                dec_dim=dec_dim,
                c_f4=c4,
                win_dim=int(s8_win_dim),
                shift_dim=max(32, min(96, int(s8_win_dim) * 3 // 4)),
                glm_heads=int(s8_glm_heads),
                glm_head_dim=int(s8_glm_head_dim),
                norm_type=norm_type,
            )
        else:
            self.s8_recmem = None
        if self.use_multi_obj_idbank:
            self.mo_id_film: nn.Linear | None = nn.Linear(dec_dim, dec_dim * 2, bias=True)
            nn.init.zeros_(self.mo_id_film.weight)
            nn.init.zeros_(self.mo_id_film.bias)
            self.mo_mid_to_dec: nn.Conv2d | None = nn.Conv2d(256, dec_dim, kernel_size=1, bias=False)
            nn.init.normal_(self.mo_mid_to_dec.weight, std=0.02)
            self.mo_mid_gamma: nn.Parameter | None = nn.Parameter(torch.tensor(0.05))
            self.mo_mid_gamma._no_weight_decay = True  # type: ignore[attr-defined]
            self.mo_mid_gamma._no_muon = True  # type: ignore[attr-defined]
        else:
            self.mo_id_film = None
            self.mo_mid_to_dec = None
            self.register_parameter("mo_mid_gamma", None)
        self.s4_prompt_skip: DualPathS4PromptSkip | None = (
            DualPathS4PromptSkip(c4=c4, norm_type=norm_type) if self.use_dual_path_s4 else None
        )
        self.devos_skip: DeVOSDeformableSkip | None = (
            DeVOSDeformableSkip(
                d_up=dec_dim,
                c4=c4,
                n_points=devos_n_points,
                max_offset_px=devos_max_offset_px,
                norm_type=norm_type,
                fast_v2=self.use_fast_ic2,
            )
            if bool(use_devos_skip)
            else None
        )
        # s=8 -> s=4 (fuse stride-4 stem skip)
        d4 = max(64, dec_dim // 2)
        if self.use_fast_2tap_v2:
            self.fuse_s4 = nn.Sequential(
                FastUpsampleFuse2x(dec_dim, c4, d4, norm_type=norm_type, has_skip=True),
                ConvNeXtBlock2D(d4, expand=2, norm_type=norm_type),
            )
        else:
            self.fuse_s4 = nn.Sequential(
                ConvGNAct(dec_dim + c4, d4, k=3, stride=1, padding=1, norm_type=norm_type),
                ConvNeXtBlock2D(d4, expand=2, norm_type=norm_type),
            )
        self.iter_corr: DecoderIterCorr2Pass | None = (
            DecoderIterCorr2Pass(
                d4=d4,
                c_corr=iter_corr_dim,
                radius=iter_corr_radius,
                norm_type=norm_type,
                fast_v2=self.use_fast_ic2,
            )
            if bool(use_iter_corr_2pass)
            else None
        )
        self.ring_proto_s4: RingProtoS4Gate | None = (
            RingProtoS4Gate(d4=d4, c_ring=max(16, min(32, d4 // 4)), use_own_probe=(self.iter_corr is None))
            if bool(use_ring_proto)
            else None
        )
        # s=4 -> full resolution (PixelShuffle4x OR 4x ConvexUp OR s=2 SimpleFPN + 2x Sobel/Hybrid ConvexUp OR bilinear)
        if self.use_pixelshuffle_4x:
            self.pixelshuffle_4x: SobelS4PixelShuffle4x | None = SobelS4PixelShuffle4x(
                d4=d4, c2=c2, scale=4, norm_type=norm_type
            )
            self.convex_up: LearnedConvexUpsample4x | None = None
            self.fuse_s2: nn.Sequential | None = None
            self.s2_convex_up: HybridS2ConvexUpsample2x | SobelBoundaryConvexUpsample2x | None = None
            self.mask_head: nn.Conv2d | None = None
        elif self.use_convex_upsample:
            self.pixelshuffle_4x = None
            self.convex_up = LearnedConvexUpsample4x(d4=d4, c2=c2, scale=4, norm_type=norm_type)
            self.fuse_s2 = None
            self.s2_convex_up = None
            self.mask_head = None
        else:
            self.pixelshuffle_4x = None
            self.convex_up = None
            d2 = int(fast_2tap_d2) if (self.use_fast_2tap_v2 and int(fast_2tap_d2) > 0) else max(32, dec_dim // 4)
            if self.use_fast_2tap_v2:
                if self.fast_2tap_slim_s2:
                    self.fuse_s2 = nn.Sequential(
                        FastUpsampleFuse2x(d4, c2, d2, norm_type=norm_type, has_skip=True),
                    )
                else:
                    self.fuse_s2 = nn.Sequential(
                        FastUpsampleFuse2x(d4, c2, d2, norm_type=norm_type, has_skip=True),
                        ConvNeXtBlock2D(d2, expand=2, norm_type=norm_type),
                    )
            else:
                self.fuse_s2 = nn.Sequential(
                    ConvGNAct(d4 + c2, d2, k=3, stride=1, padding=1, norm_type=norm_type),
                    ConvNeXtBlock2D(d2, expand=2, norm_type=norm_type),
                )
            if self.use_sobel_boundary:
                self.s2_convex_up = SobelBoundaryConvexUpsample2x(
                    d2=d2, scale=2, norm_type=norm_type, fast_v2=self.use_fast_2tap_v2
                )
                self.mask_head = None
            elif self.use_s2_convex_up:
                self.s2_convex_up = HybridS2ConvexUpsample2x(d2=d2, scale=2, norm_type=norm_type)
                self.mask_head = None
            else:
                self.s2_convex_up = None
                self.mask_head = nn.Conv2d(d2, 1, kernel_size=1, bias=True)
        # Presence / occlusion head from final global pooled trunk features (+ optional cost-volume & Gen9 v2 stats)
        occ_extra = 6 if self.use_occ_head_v2 else 0
        occ_in_dim = dec_dim * 2 + self.occ_stats_dim + occ_extra
        if self.use_occ_head_v2:
            occ_ln = nn.LayerNorm(occ_in_dim)
            occ_ln.weight._no_weight_decay = True  # type: ignore[attr-defined]
            occ_ln.bias._no_weight_decay = True  # type: ignore[attr-defined]
            self.occ_head = nn.Sequential(
                occ_ln,
                nn.Linear(occ_in_dim, max(32, dec_dim // 2), bias=True),
                nn.GELU(),
                nn.Linear(max(32, dec_dim // 2), 1, bias=True),
            )
        else:
            self.occ_head = nn.Sequential(
                nn.Linear(occ_in_dim, max(16, dec_dim // 2), bias=True),
                nn.GELU(),
                nn.Linear(max(16, dec_dim // 2), 1, bias=True),
            )
        # Auxiliary deep-supervision 1x1 heads on intermediate taps (trim to 1 when skip_aux0 or n_taps <= 2 for DDP safety!)
        n_aux = 1 if (self.skip_aux0 or n_taps <= 2) else 2
        self.aux_heads = nn.ModuleList([nn.Conv2d(dec_dim, 1, kernel_size=1, bias=True) for _ in range(n_aux)])
        self.aux_head_s8: nn.Conv2d | None = (
            nn.Conv2d(dec_dim, 1, kernel_size=1, bias=True) if self.use_s8_aux else None
        )

    @torch.no_grad()
    def load_from_legacy_decoder(self, legacy: "SimpleFPNSkipDecoder") -> None:
        """Exact algebraic warm-start folding from a legacy `2-Tap` decoder into `Fast2Tap-v2-Exact`."""
        self.tap_projs.load_state_dict(legacy.tap_projs.state_dict())
        self.tap_fuse.load_state_dict(legacy.tap_fuse.state_dict())
        if isinstance(self.up16_8[0], FastUpsampleFuse2x) and isinstance(legacy.up16_8[0], ConvGNAct):
            self.up16_8[0].load_from_legacy_conv_gn_act(legacy.up16_8[0])
            self.up16_8[1].load_state_dict(legacy.up16_8[1].state_dict())
        else:
            self.up16_8.load_state_dict(legacy.up16_8.state_dict())
        if self.s4_prompt_skip is not None and legacy.s4_prompt_skip is not None:
            self.s4_prompt_skip.load_state_dict(legacy.s4_prompt_skip.state_dict())
        if isinstance(self.fuse_s4[0], FastUpsampleFuse2x) and isinstance(legacy.fuse_s4[0], ConvGNAct):
            self.fuse_s4[0].load_from_legacy_conv_gn_act(legacy.fuse_s4[0])
            self.fuse_s4[1].load_state_dict(legacy.fuse_s4[1].state_dict())
        else:
            self.fuse_s4.load_state_dict(legacy.fuse_s4.state_dict())
        if self.fuse_s2 is not None and legacy.fuse_s2 is not None:
            if isinstance(self.fuse_s2[0], FastUpsampleFuse2x) and isinstance(legacy.fuse_s2[0], ConvGNAct):
                self.fuse_s2[0].load_from_legacy_conv_gn_act(legacy.fuse_s2[0])
                if len(self.fuse_s2) > 1 and len(legacy.fuse_s2) > 1:
                    self.fuse_s2[1].load_state_dict(legacy.fuse_s2[1].state_dict())
            else:
                self.fuse_s2.load_state_dict(legacy.fuse_s2.state_dict())
        if isinstance(self.s2_convex_up, SobelBoundaryConvexUpsample2x) and isinstance(
            legacy.s2_convex_up, SobelBoundaryConvexUpsample2x
        ):
            self.s2_convex_up.load_from_legacy_sobel(legacy.s2_convex_up)
        if not self.use_occ_head_v2 and not legacy.use_occ_head_v2:
            self.occ_head.load_state_dict(legacy.occ_head.state_dict())
        self.aux_heads.load_state_dict(legacy.aux_heads.state_dict())

    def forward(
        self,
        taps: Sequence[torch.Tensor],
        f_s2: torch.Tensor,
        f_s4: torch.Tensor,
        out_hw: tuple[int, int],
        *,
        prompt_mask: torch.Tensor | None = None,
        return_aux: bool = False,
        frames_rgb: torch.Tensor | None = None,
        u_flow_s16: torch.Tensor | None = None,
        occ_stats: torch.Tensor | None = None,
        mid_dist_margin: torch.Tensor | None = None,
        slot_bias_s4: torch.Tensor | None = None,
        slot_fn_s4: Any | None = None,
        q8_state: torch.Tensor | None = None,
        q8_readout_fn: Any | None = None,
        aux0_override: torch.Tensor | None = None,
        return_feats: bool = False,
        valid_objects: torch.Tensor | None = None,
        id_emb_dec: torch.Tensor | None = None,
        mid_readout_k: torch.Tensor | None = None,
        s8_write_scale: torch.Tensor | None = None,
        s8_qual_ok: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        """taps: list of `(B, T, Hp, Wp, d_model)` tensors. Supports both `K=1` & `K>1` shared-RGB multi-object!"""
        B, T, Hp, Wp, _ = taps[-1].shape
        K = int(prompt_mask.shape[1]) if (prompt_mask is not None and prompt_mask.ndim == 4) else 1
        is_mo = bool(self.use_multi_obj_idbank or K > 1)
        BK = B * K

        # Shared RGB trunk tap & s=16->s=8 pyramid computed ONCE (`1x`)!
        proj_maps = [
            proj(t).permute(0, 1, 4, 2, 3).reshape(B * T, self.dec_dim, Hp, Wp)
            for proj, t in zip(self.tap_projs, taps)
        ]
        f16_shared = self.tap_fuse(torch.cat(proj_maps, dim=1))  # (B*T, dec_dim, Hp, Wp)

        if self.patch_size >= 16:
            if self.use_fast_2tap_v2:
                f8_shared = self.up16_8(f16_shared)
            else:
                f8_up = (
                    _bilinear_keep_dtype(f16_shared, scale_factor=2.0)
                    if self._pure_bf16_interp
                    else F.interpolate(f16_shared, scale_factor=2.0, mode="bilinear", align_corners=False)
                )
                f8_shared = self.up16_8(f8_up)
        else:
            f8_shared = self.up16_8(f16_shared)

        # Condition per-object features in multi-object mode while preserving 100% legacy K=1 fast path!
        if is_mo:
            f16_5d = f16_shared.view(B, 1, T, self.dec_dim, Hp, Wp).expand(B, K, T, self.dec_dim, Hp, Wp)
            f8_5d = f8_shared.view(B, 1, T, self.dec_dim, f8_shared.shape[-2], f8_shared.shape[-1]).expand(
                B, K, T, self.dec_dim, f8_shared.shape[-2], f8_shared.shape[-1]
            )
            if self.mo_id_film is not None and id_emb_dec is not None:
                film_p = self.mo_id_film(id_emb_dec.to(dtype=f16_shared.dtype))  # (B, K, 2*dec_dim)
                sc_id, sh_id = film_p.chunk(2, dim=-1)
                sc_id = (1.0 + torch.tanh(sc_id)).view(B, K, 1, self.dec_dim, 1, 1)
                sh_id = sh_id.view(B, K, 1, self.dec_dim, 1, 1)
                f16_k = f16_5d * sc_id + sh_id
                f8_k = f8_5d * sc_id + sh_id
            else:
                f16_k = f16_5d.contiguous()
                f8_k = f8_5d.contiguous()
            if self.mo_mid_to_dec is not None and mid_readout_k is not None:
                # mid_readout_k: [B, K, T, 256, Hp, Wp]
                mr_flat = mid_readout_k.reshape(BK * T, mid_readout_k.shape[3], Hp, Wp).to(dtype=f16_k.dtype)
                mr_dec = self.mo_mid_to_dec(mr_flat)
                g_mr = torch.tanh(self.mo_mid_gamma.to(dtype=mr_dec.dtype)) if self.mo_mid_gamma is not None else 0.05
                mr_dec = mr_dec * g_mr
                f16_k = f16_k + mr_dec.view(B, K, T, self.dec_dim, Hp, Wp)
                mr_s8 = (
                    _bilinear_keep_dtype(mr_dec, size=(f8_k.shape[-2], f8_k.shape[-1]))
                    if self._pure_bf16_interp
                    else F.interpolate(mr_dec, size=(f8_k.shape[-2], f8_k.shape[-1]), mode="bilinear", align_corners=False)
                )
                f8_k = f8_k + mr_s8.view(B, K, T, self.dec_dim, f8_k.shape[-2], f8_k.shape[-1])
            elif self.mo_mid_to_dec is not None and torch.is_grad_enabled():
                z_mo = 0.0 * self.mo_mid_to_dec.weight.sum()
                if self.mo_mid_gamma is not None:
                    z_mo = z_mo + 0.0 * self.mo_mid_gamma
                f8_k = f8_k + z_mo.to(dtype=f8_k.dtype)
            f16 = f16_k.reshape(BK * T, self.dec_dim, Hp, Wp)
            f8 = f8_k.reshape(BK * T, self.dec_dim, f8_k.shape[-2], f8_k.shape[-1])
            f_s4_eff = _repeat_b_k_t_4d(f_s4, B, K, T) if K > 1 else f_s4
            hoist_s2_skip = bool(
                K > 1
                and self.pixelshuffle_4x is None
                and self.convex_up is None
                and self.use_fast_2tap_v2
                and self.fuse_s2 is not None
                and isinstance(self.fuse_s2[0], FastUpsampleFuse2x)
                and self.fuse_s2[0].conv_skip is not None
            )
            f_s2_eff = None if hoist_s2_skip else (_repeat_b_k_t_4d(f_s2, B, K, T) if K > 1 else f_s2)
            pm_bk = prompt_mask.reshape(BK, 1, prompt_mask.shape[-2], prompt_mask.shape[-1]) if prompt_mask is not None else None
            hoist_sobel = bool(
                K > 1
                and frames_rgb is not None
                and self.pixelshuffle_4x is None
                and self.convex_up is None
                and isinstance(self.s2_convex_up, SobelBoundaryConvexUpsample2x)
            )
            rgb_bk = (
                frames_rgb
                if (hoist_sobel or frames_rgb is None or K <= 1)
                else frames_rgb.unsqueeze(1).expand(B, K, T, 3, frames_rgb.shape[-2], frames_rgb.shape[-1]).reshape(BK, T, 3, frames_rgb.shape[-2], frames_rgb.shape[-1])
            )
        else:
            f16 = f16_shared
            f8 = f8_shared
            f_s4_eff = f_s4
            hoist_s2_skip = False
            hoist_sobel = False
            f_s2_eff = f_s2
            pm_bk = prompt_mask
            rgb_bk = frames_rgb

        # Presence logit base features from deepest fused representation (+ optional cost-volume occ_stats).
        # #53 Inductor sm_103 BF16 NaN fix: flatten(-2).max(dim=-1).values stays pure BF16 with 0 NaN grads!
        f16_occ = f16.detach() if self.occ_detach_trunk else f16
        gap = f16_occ.mean(dim=(-2, -1))
        gmp = f16_occ.flatten(-2).max(dim=-1).values
        if self.occ_stats_dim > 0:
            if occ_stats is not None:
                os_flat = occ_stats.reshape(BK * T, self.occ_stats_dim).to(dtype=gap.dtype)
            else:
                os_flat = gap.new_zeros((BK * T, self.occ_stats_dim))
            occ_base_in = torch.cat([gap, gmp, os_flat], dim=-1)
        else:
            occ_base_in = torch.cat([gap, gmp], dim=-1)

        occ_logits: torch.Tensor | None = None
        if not self.use_occ_head_v2:
            occ_logits = self.occ_head(occ_base_in).view(BK, T, 1)

        if self.s8_anchor_corr is not None and pm_bk is not None:
            f8 = self.s8_anchor_corr(f8, f_s4_eff, pm_bk, u_flow_s16, BK, T)

        hr64_lda_stats: torch.Tensor | None = None
        if self.hr64_ridgelda is not None:
            f8, hr64_lda_stats = self.hr64_ridgelda(f8, f_s4_eff, pm_bk, BK, T)

        s8_coarse_max: torch.Tensor | None = None
        if self.s8_recmem is not None and prompt_mask is not None:
            H8, W8 = f8.shape[-2], f8.shape[-1]
            f8_6d = f8.view(B, K, T, self.dec_dim, H8, W8)
            f_s4_5d = f_s4.view(B, T, f_s4.shape[1], f_s4.shape[2], f_s4.shape[3])
            uf_6d: torch.Tensor | None = None
            if u_flow_s16 is not None:
                if u_flow_s16.ndim == 5 and u_flow_s16.shape[-1] == 2:
                    uf_6d = u_flow_s16.permute(0, 1, 4, 2, 3).contiguous().view(
                        B, K, T, 2, u_flow_s16.shape[2], u_flow_s16.shape[3]
                    )
                else:
                    uf_6d = u_flow_s16.view(B, K, T, 2, u_flow_s16.shape[-2], u_flow_s16.shape[-1])
            f8_out_6d, s8_cmax_4d = self.s8_recmem(
                f8_6d,
                f_s4_5d,
                prompt_mask,
                u_flow_s16_k=uf_6d,
                valid_objects=valid_objects,
                write_scale=s8_write_scale,
                qual_ok=s8_qual_ok,
            )
            f8 = f8_out_6d.reshape(BK * T, self.dec_dim, H8, W8)
            s8_coarse_max = s8_cmax_4d.reshape(BK * T, 1)
        elif self.s8_win_fusion is not None:
            f8, s8_coarse_max = self.s8_win_fusion(f8, f_s4_eff, pm_bk, u_flow_s16, BK, T)

        if self.use_occ_head_v2:
            lda_flat = (
                hr64_lda_stats.reshape(BK * T, 4).to(dtype=gap.dtype)
                if hr64_lda_stats is not None
                else gap.new_zeros((BK * T, 4))
            )
            if mid_dist_margin is not None:
                md_flat = mid_dist_margin.detach().float().reshape(BK * T, -1).amax(dim=-1, keepdim=True).to(dtype=gap.dtype)
            else:
                md_flat = gap.new_zeros((BK * T, 1))
            if s8_coarse_max is not None:
                s8m_flat = s8_coarse_max.reshape(BK * T, 1).to(dtype=gap.dtype)
            elif aux0_override is not None:
                a0_det = aux0_override.detach().float()
                if a0_det.ndim == 5 and K > 1 and a0_det.shape[0] == B and a0_det.shape[2] == K:
                    a0_det = a0_det.permute(0, 2, 1, 3, 4).contiguous()
                s8m_flat = a0_det.reshape(BK * T, -1).amax(dim=-1, keepdim=True).to(dtype=gap.dtype)
            else:
                s8m_flat = gap.new_zeros((BK * T, 1))
            occ_logits = self.occ_head(torch.cat([occ_base_in, lda_flat, md_flat, s8m_flat], dim=-1)).view(BK, T, 1)
        assert occ_logits is not None

        if self.s4_prompt_skip is not None and pm_bk is not None:
            f_s4_eff = self.s4_prompt_skip(f_s4_eff, pm_bk, BK, T)

        need_f4_up = (not self.use_fast_2tap_v2) or (
            self.devos_skip is not None and not getattr(self.devos_skip, "fast_v2", False)
        )
        f4_up: torch.Tensor | None = None
        if need_f4_up:
            f4_up = (
                _bilinear_keep_dtype(f8, size=f_s4_eff.shape[-2:])
                if self._pure_bf16_interp
                else F.interpolate(f8, size=f_s4_eff.shape[-2:], mode="bilinear", align_corners=False)
            )
        if self.devos_skip is not None:
            f_s4_eff = self.devos_skip(f8, f4_up, f_s4_eff)
        if self.use_fast_2tap_v2:
            f4 = self.fuse_s4[1](self.fuse_s4[0](f8, f_s4_eff))
        else:
            assert f4_up is not None
            f4 = _seq_forward_zero_cat(self.fuse_s4, f4_up, f_s4_eff)

        pass1_mask_logits_s4: torch.Tensor | None = None
        unc_logits: torch.Tensor | None = None
        if self.iter_corr is not None:
            f4, pass1_mask_logits_s4, unc_logits = self.iter_corr(
                f4, pm_bk, occ_logits, B=BK, T=T, ring_proto_fn=self.ring_proto_s4
            )
        elif self.ring_proto_s4 is not None:
            _, delta_ring = self.ring_proto_s4(f4, None)
            f4 = f4 + delta_ring.to(dtype=f4.dtype)

        # Gen 9B CausalObjDistQ8Triton s=4 competitive mask bias readout (0 duplicate DDP params!)
        q8_bias_s4: torch.Tensor | None = None
        q8_bg_lse_s4: torch.Tensor | None = None
        if q8_state is not None and q8_readout_fn is not None:
            q8_slot_bias, q8_bias_s4, q8_bg_lse_s4 = q8_readout_fn(f4, q8_state)
            slot_bias_s4 = q8_slot_bias if slot_bias_s4 is None else (slot_bias_s4 + q8_slot_bias)

        # Optional exclusive Cutie-DRM slot competition at s=4 (computed directly on semantic f4!)
        if slot_bias_s4 is None and slot_fn_s4 is not None:
            slot_bias_s4 = slot_fn_s4(f4)

        f2: torch.Tensor | None = None
        sobel_mag: torch.Tensor | None = None
        if self.pixelshuffle_4x is not None:
            res = self.pixelshuffle_4x(
                f4,
                f_s2_eff,
                out_hw,
                frames_rgb=rgb_bk,
                slot_bias_s4=slot_bias_s4,
                return_sobel_mag=return_feats,
            )
            if return_feats:
                logits_full, sobel_mag = res
            else:
                logits_full = res
        elif self.convex_up is not None:
            logits_full = self.convex_up(f4, f_s2_eff, out_hw)
            if slot_bias_s4 is not None:
                logits_full = logits_full + F.interpolate(
                    slot_bias_s4.to(dtype=logits_full.dtype), size=out_hw, mode="bilinear", align_corners=False
                )
        else:
            assert self.fuse_s2 is not None
            if self.use_fast_2tap_v2:
                if hoist_s2_skip:
                    assert isinstance(self.fuse_s2[0], FastUpsampleFuse2x) and self.fuse_s2[0].conv_skip is not None
                    comp_dt = _autocast_compute_dtype(f4)
                    f_s2_t = f_s2 if f_s2.dtype == comp_dt else f_s2.to(dtype=comp_dt)
                    h_skip_1x = self.fuse_s2[0].conv_skip(f_s2_t)
                    h_skip_bk = _repeat_b_k_t_4d(h_skip_1x, B, K, T)
                    f2 = self.fuse_s2[0](f4, None, h_skip_precomputed=h_skip_bk)
                else:
                    assert f_s2_eff is not None
                    f2 = self.fuse_s2[0](f4, f_s2_eff)
                for i in range(1, len(self.fuse_s2)):
                    f2 = self.fuse_s2[i](f2)
            else:
                assert f_s2_eff is not None
                f2_up = (
                    _bilinear_keep_dtype(f4, size=f_s2_eff.shape[-2:])
                    if self._pure_bf16_interp
                    else F.interpolate(f4, size=f_s2_eff.shape[-2:], mode="bilinear", align_corners=False)
                )
                f2 = _seq_forward_zero_cat(self.fuse_s2, f2_up, f_s2_eff)
            logits_s2_bias = (
                (
                    _bilinear_keep_dtype(slot_bias_s4.to(dtype=f2.dtype), size=f2.shape[-2:])
                    if self._pure_bf16_interp
                    else F.interpolate(
                        slot_bias_s4.to(dtype=f2.dtype), size=f2.shape[-2:], mode="bilinear", align_corners=False
                    )
                )
                if slot_bias_s4 is not None
                else None
            )
            if isinstance(self.s2_convex_up, SobelBoundaryConvexUpsample2x):
                res = self.s2_convex_up(
                    f2,
                    out_hw,
                    frames_rgb=rgb_bk,
                    logits_s2_bias=logits_s2_bias,
                    return_sobel_mag=return_feats,
                    repeat_k=(K if hoist_sobel else 1),
                    batch_size=(B if hoist_sobel else None),
                    num_frames=(T if hoist_sobel else None),
                )
                if return_feats:
                    logits_full, sobel_mag = res
                else:
                    logits_full = res
            elif self.s2_convex_up is not None:
                logits_full = self.s2_convex_up(f2, out_hw, logits_s2_bias=logits_s2_bias)
            else:
                assert self.mask_head is not None
                logits_s2 = self.mask_head(f2)  # (BK*T, 1, H/2, W/2)
                if logits_s2_bias is not None:
                    logits_s2 = logits_s2 + logits_s2_bias
                logits_full = F.interpolate(logits_s2, size=out_hw, mode="bilinear", align_corners=False)

        if is_mo and K > 1:
            obj_logits = logits_full.view(B, K, T, out_hw[0], out_hw[1]).permute(0, 2, 1, 3, 4).contiguous()
            occ_out = occ_logits.view(B, K, T).permute(0, 2, 1).contiguous()  # (B, T, K)
        else:
            obj_logits = logits_full.view(B, T, 1, out_hw[0], out_hw[1])
            occ_out = occ_logits.view(B, T, 1)

        out: dict[str, Any] = {
            "mask_logits": obj_logits,
            "occ_logits": occ_out,
        }
        if is_mo:
            # Exact log-space Bayes soft-aggregation `[0, l_1, ..., l_K]` (`K=1` == `sigmoid(l_1)`!)
            masked_agg = obj_logits
            if valid_objects is not None:
                v_agg = valid_objects.to(device=obj_logits.device, dtype=torch.bool)[:, None, :, None, None]
                masked_agg = torch.where(v_agg, masked_agg, masked_agg.new_full((), -1e4))
            out["agg_logits"] = torch.cat([torch.zeros_like(masked_agg[:, :, :1]), masked_agg], dim=2)
        if pass1_mask_logits_s4 is not None:
            out["pass1_mask_logits_s4"] = (
                pass1_mask_logits_s4.view(B, K, T, pass1_mask_logits_s4.shape[-2], pass1_mask_logits_s4.shape[-1])
                .permute(0, 2, 1, 3, 4)
                .contiguous()
                if (is_mo and K > 1)
                else pass1_mask_logits_s4
            )
        if unc_logits is not None:
            out["unc_logits"] = (
                unc_logits.view(B, K, T, unc_logits.shape[-2], unc_logits.shape[-1])
                .permute(0, 2, 1, 3, 4)
                .contiguous()
                if (is_mo and K > 1)
                else unc_logits
            )
        if q8_bias_s4 is not None:
            out["q8_bias_s4"] = q8_bias_s4
        if q8_bg_lse_s4 is not None:
            out["q8_bg_lse_s4"] = q8_bg_lse_s4
        if return_feats:
            out["_f2"] = f2 if f2 is not None else f_s2_eff
            out["_f4"] = f4
            out["_sobel_mag"] = sobel_mag
        if return_aux:
            aux_list: list[torch.Tensor] = []
            if self.skip_aux0:
                if aux0_override is not None:
                    aux_list.append(aux0_override)
                if is_mo:
                    al_t2 = self.aux_heads[0](f16)
                    if K > 1:
                        aux_t2 = al_t2.view(B, K, T, Hp, Wp).permute(0, 2, 1, 3, 4).contiguous()
                    else:
                        aux_t2 = al_t2.view(B, T, 1, Hp, Wp)
                else:
                    tap2_pm = proj_maps[2] if len(proj_maps) >= 3 else proj_maps[-1]
                    aux_t2 = self.aux_heads[0](tap2_pm).view(B, T, 1, Hp, Wp)
                aux_list.append(aux_t2)
            else:
                if is_mo:
                    for ah in self.aux_heads:
                        al = ah(f16)
                        if K > 1:
                            al = al.view(B, K, T, Hp, Wp).permute(0, 2, 1, 3, 4).contiguous()
                        else:
                            al = al.view(B, T, 1, Hp, Wp)
                        aux_list.append(al)
                else:
                    for ah, pm in zip(self.aux_heads, proj_maps[1:3]):
                        al = ah(pm).view(B, T, 1, Hp, Wp)
                        aux_list.append(al)
            if self.aux_head_s8 is not None:
                al8 = self.aux_head_s8(f8)
                if is_mo and K > 1:
                    al8 = al8.view(B, K, T, f8.shape[-2], f8.shape[-1]).permute(0, 2, 1, 3, 4).contiguous()
                else:
                    al8 = al8.view(B, T, 1, f8.shape[-2], f8.shape[-1])
                aux_list.append(al8)
            out["aux_mask_logits"] = aux_list
        return out


class SimpleFPNSkipDecoderV2(SimpleFPNSkipDecoder):
    """Gen 5/6 SimpleFPN decoder with FlowGuidedS8AnchorCorr, BF16 SobelBoundaryConvexUpsample2x, occ_stats & s8 aux."""

    def __init__(
        self,
        d_model: int,
        n_taps: int = 4,
        dec_dim: int = 256,
        c2: int = 64,
        c4: int = 128,
        patch_size: int = 16,
        *,
        use_dual_path_s4: bool = True,
        use_convex_upsample: bool = False,
        use_s2_convex_up: bool = True,
        use_s8_anchor_corr: bool = True,
        use_sobel_boundary: bool = True,
        occ_stats_dim: int = 16,
        use_s8_aux: bool = True,
        occ_detach_trunk: bool = False,
        skip_aux0: bool = False,
        norm_type: str = "gn",
        use_devos_skip: bool = False,
        devos_n_points: int = 4,
        devos_max_offset_px: float = 8.0,
        use_iter_corr_2pass: bool = False,
        iter_corr_dim: int = 64,
        iter_corr_radius: int = 2,
        use_pixelshuffle_4x: bool = False,
        use_fast_2tap_v2: bool = False,
        fast_2tap_slim_s2: bool = False,
        fast_2tap_d2: int = 0,
        use_fast_ic2: bool = False,
        use_hr64_ridgelda: bool = False,
        hr64_lda_dim: int = 64,
        use_s8_win_fusion: bool = False,
        s8_win_dim: int = 128,
        use_ring_proto: bool = False,
        use_occ_head_v2: bool = False,
        use_s8_recmem: bool = False,
        s8_glm_heads: int = 4,
        s8_glm_head_dim: int = 16,
        use_multi_obj_idbank: bool = False,
    ) -> None:
        super().__init__(
            d_model=d_model,
            n_taps=n_taps,
            dec_dim=dec_dim,
            c2=c2,
            c4=c4,
            patch_size=patch_size,
            use_dual_path_s4=use_dual_path_s4,
            use_convex_upsample=use_convex_upsample,
            use_s2_convex_up=use_s2_convex_up,
            use_s8_anchor_corr=use_s8_anchor_corr,
            use_sobel_boundary=use_sobel_boundary,
            occ_stats_dim=occ_stats_dim,
            use_s8_aux=use_s8_aux,
            occ_detach_trunk=occ_detach_trunk,
            skip_aux0=skip_aux0,
            norm_type=norm_type,
            use_devos_skip=use_devos_skip,
            devos_n_points=devos_n_points,
            devos_max_offset_px=devos_max_offset_px,
            use_iter_corr_2pass=use_iter_corr_2pass,
            iter_corr_dim=iter_corr_dim,
            iter_corr_radius=iter_corr_radius,
            use_pixelshuffle_4x=use_pixelshuffle_4x,
            use_fast_2tap_v2=use_fast_2tap_v2,
            fast_2tap_slim_s2=fast_2tap_slim_s2,
            fast_2tap_d2=fast_2tap_d2,
            use_fast_ic2=use_fast_ic2,
            use_hr64_ridgelda=use_hr64_ridgelda,
            hr64_lda_dim=hr64_lda_dim,
            use_s8_win_fusion=use_s8_win_fusion,
            s8_win_dim=s8_win_dim,
            use_ring_proto=use_ring_proto,
            use_occ_head_v2=use_occ_head_v2,
            use_s8_recmem=use_s8_recmem,
            s8_glm_heads=s8_glm_heads,
            s8_glm_head_dim=s8_glm_head_dim,
            use_multi_obj_idbank=use_multi_obj_idbank,
        )


# =============================================================================
# Base Initialization & Compile Helpers
# =============================================================================


def _init_vos_block_weights(block: nn.Module, d_model: int, total_depth: int) -> None:
    """Width-scaled init on trunk QKV/W1/W3 & depth-scaled residual init on WO/W2.

    Preserves HyenaND3D's carefully calibrated SIREN/FiLM/Gaussian/short_conv init untouched!
    """
    init_std = min(0.02, 1.0 / math.sqrt(float(d_model)))
    resid_std = init_std / math.sqrt(2.0 * max(1, int(total_depth)))
    for sub_attr in ("mixer", "hyena", "attn"):
        mixer = getattr(block, sub_attr, None)
        if mixer is not None:
            for nm in ("wq", "wk", "wv"):
                lin = getattr(mixer, nm, None)
                if isinstance(lin, nn.Linear):
                    nn.init.normal_(lin.weight, mean=0.0, std=init_std)
            wo = getattr(mixer, "wo", None)
            if isinstance(wo, nn.Linear):
                nn.init.normal_(wo.weight, mean=0.0, std=resid_std)
    blk_wo = getattr(block, "wo", None)
    if isinstance(blk_wo, nn.Linear):
        nn.init.normal_(blk_wo.weight, mean=0.0, std=resid_std)
    mlp = getattr(block, "mlp", None)
    if mlp is not None:
        for nm in ("w1", "w3"):
            lin = getattr(mlp, nm, None)
            if isinstance(lin, nn.Linear):
                nn.init.normal_(lin.weight, mean=0.0, std=init_std)
        w2 = getattr(mlp, "w2", None)
        if isinstance(w2, nn.Linear):
            nn.init.normal_(w2.weight, mean=0.0, std=resid_std)


class BaseVOSModel(nn.Module):
    config: VOSModelConfig

    def compile_blocks(self, mode: str = "default") -> None:
        raise NotImplementedError

    def enable_channels_last_conv(self) -> None:
        """Convert ALL 4D Conv2d weights (including 1x1 convs!) in stems/decoders/corr subtrees to channels_last.

        Skips `SobelS4PixelShuffle4x.weight_net[0].conv` (`1x1` sliced weight stays contiguous so Wave-6C
        stride-2 `2x2` `SliceBackward0` matches `w.stride() == w.grad.stride()` with 0 DDP `reducer.cpp:337` warnings!).
        """
        skip_conv_ids: set[int] = set()
        for sub in self.modules():
            orig_sub = getattr(sub, "_orig_mod", sub)
            if isinstance(orig_sub, SobelS4PixelShuffle4x):
                wn = getattr(orig_sub, "weight_net", None)
                cga0 = wn[0] if isinstance(wn, (nn.Sequential, nn.ModuleList)) and len(wn) > 0 else wn
                conv0 = getattr(cga0, "conv", None)
                if isinstance(conv0, nn.Conv2d) and conv0.kernel_size == (1, 1):
                    skip_conv_ids.add(id(conv0.weight))
        for attr in (
            "stem",
            "patch_embed",
            "patch_embed_hi",
            "enc2d",
            "decoder",
            "corr_enc",
            "mid_corr_block",
            "hi_in",
            "lo_s16",
            "lo_s32",
            "anchor_tok",
            "roi_refiner",
            "cutie_drm",
            "recycle_conv",
        ):
            mod = getattr(self, attr, None)
            if isinstance(mod, nn.Module):
                for sub in mod.modules():
                    orig = getattr(sub, "_orig_mod", sub)
                    if isinstance(orig, nn.Conv2d) and orig.weight.ndim == 4 and id(orig.weight) not in skip_conv_ids:
                        orig.weight.data = orig.weight.data.to(memory_format=torch.channels_last)
        # Mark HighResBoundaryStem so input RGB batches enter cuDNN in NHWC format
        for sub in self.modules():
            orig = getattr(sub, "_orig_mod", sub)
            if isinstance(orig, HighResBoundaryStem):
                orig._channels_last_input = True

    def compile_regions(self, mode: str = "default", dynamic: bool = False) -> None:
        """Selectively compile pure-PyTorch high-res conv/cross-attn regions in-place (zero `_orig_mod.` drift!)."""
        for attr in ("stem", "enc2d", "compressor", "decoder", "corr_enc"):
            mod = getattr(self, attr, None)
            if isinstance(mod, nn.Module):
                mod.compile(mode=mode, dynamic=dynamic)

    def estimate_fwd_flops(self, t_len: int, height: int, width: int) -> float:
        raise NotImplementedError

    def iter_matrix_blocks(self) -> list[tuple[int, str, nn.Module]]:
        """Return `(layer_idx, prefix, block_module)` for exact 2D-matrix partitioning."""
        raise NotImplementedError


# =============================================================================
# Family 1 — IsoHyena-FPN (Isotropic 3D Hybrid Trunk + SimpleFPN Boundary Skip)
# =============================================================================


class IsoHyenaFPN(BaseVOSModel):
    def __init__(self, config: VOSModelConfig) -> None:
        super().__init__()
        self.config = config
        assert len(config.layer_pattern) == config.n_layers
        hp = config.img_size // config.patch_size
        wp = config.img_size // config.patch_size
        l_cache = (max(2, config.t_len), max(2, hp), max(2, wp))

        self.stem = HighResBoundaryStem(c2=config.stem_c2, c4=config.stem_c4)
        self.patch_embed = PromptPatchEmbed(config.d_model, patch_size=config.patch_size)

        if config.num_registers > 0:
            if "A" not in config.layer_pattern:
                raise ValueError("num_registers > 0 requires at least one 'A' (FlashAttention3D) block")
            if config.causal_temporal:
                raise ValueError("Shared register tokens are incompatible with causal_temporal=True")
            self.registers: nn.Parameter | None = nn.Parameter(
                torch.randn(1, int(config.num_registers), config.d_model) * 0.02
            )
            self.registers._no_weight_decay = True  # type: ignore[attr-defined]
        else:
            self.register_parameter("registers", None)

        iso_film: Literal["none", "patch_mean", "prompt_fg"] = (
            "prompt_fg" if config.film_mode == "auto" else config.film_mode
        )
        L_iso = max(1, config.n_layers - 1)
        self.blocks = nn.ModuleList(
            [
                VOSHybridBlock(
                    d_model=config.d_model,
                    d_ff=config.d_ff,
                    kind=kind,  # type: ignore[arg-type]
                    l_cache=l_cache,
                    mlp_type=config.mlp_type,
                    head_dim=config.head_dim,
                    qk_norm=config.qk_norm,
                    use_3d_rope=config.use_3d_rope,
                    temporal_rope=config.temporal_rope,
                    rope_mode=config.rope_mode,
                    fov_norm_rope=config.fov_norm_rope,
                    kernel_hidden_dim=config.kernel_hidden_dim,
                    kernel_num_layers=config.kernel_num_layers,
                    num_blocks=config.num_blocks,
                    film_mode=iso_film,
                    film_hidden_dim=config.film_hidden_dim,
                    film_weight_decay=config.film_weight_decay,
                    causal_temporal=config.causal_temporal,
                    spatial_temporal_mode=config.spatial_temporal_mode,
                    kernel_groups=config.kernel_groups,
                    short_conv_mode=config.short_conv_mode,
                    out_linear_lr_scale=config.out_linear_lr_scale,
                    drop_path=config.drop_path_rate * (float(bi) / float(L_iso)),
                    rms_norm_eps=config.rms_norm_eps,
                    hyena_backend=config.hyena_backend,
                )
                for bi, kind in enumerate(config.layer_pattern)
            ]
        )
        self.norm_f = RMSNorm(config.d_model, eps=config.rms_norm_eps)
        self.norm_f.weight._no_weight_decay = True  # type: ignore[attr-defined]

        # 4 evenly spaced multi-depth taps
        L = config.n_layers
        self.tap_indices = sorted(
            {
                max(0, L // 4 - 1),
                max(0, L // 2 - 1),
                max(0, (3 * L) // 4 - 1),
                L - 1,
            }
        )
        self.decoder = SimpleFPNSkipDecoder(
            d_model=config.d_model,
            n_taps=len(self.tap_indices),
            dec_dim=config.dec_dim,
            c2=config.stem_c2,
            c4=config.stem_c4,
            patch_size=config.patch_size,
            use_dual_path_s4=config.use_dual_path_s4,
            use_convex_upsample=config.use_convex_upsample,
            use_s2_convex_up=config.use_s2_convex_up,
        )

        for blk in self.blocks:
            _init_vos_block_weights(blk, config.d_model, config.n_layers)

    def compile_blocks(self, mode: str = "default") -> None:
        for i in range(len(self.blocks)):
            self.blocks[i] = torch.compile(self.blocks[i], mode=mode)

    def iter_matrix_blocks(self) -> list[tuple[int, str, nn.Module]]:
        return [(i, f"blocks.{i}", getattr(b, "_orig_mod", b)) for i, b in enumerate(self.blocks)]

    def forward(
        self,
        frames_rgb: torch.Tensor,
        prompt_mask: torch.Tensor,
        *,
        return_aux: bool = False,
    ) -> dict[str, Any]:
        B = frames_rgb.shape[0]
        H, W = frames_rgb.shape[-2], frames_rgb.shape[-1]
        f_s2, f_s4 = self.stem(frames_rgb, prompt_mask)
        x = self.patch_embed(frames_rgb, prompt_mask)  # (B, T, Hp, Wp, D)
        regs = self.registers.expand(B, -1, -1).to(dtype=x.dtype) if self.registers is not None else None

        taps: list[torch.Tensor] = []
        tap_set = set(self.tap_indices)
        for idx, blk in enumerate(self.blocks):
            if regs is None:
                if self.config.grad_checkpoint and self.training:
                    x = grad_ckpt(
                        lambda t_in, pm_in, b=blk: b(t_in, prompt_mask=pm_in),
                        x,
                        prompt_mask,
                        use_reentrant=False,
                    )
                else:
                    x = blk(x, prompt_mask=prompt_mask)
            else:
                if self.config.grad_checkpoint and self.training:
                    x, regs = grad_ckpt(
                        lambda t_in, r_in, pm_in, b=blk: b(t_in, prompt_mask=pm_in, registers=r_in),
                        x,
                        regs,
                        prompt_mask,
                        use_reentrant=False,
                    )
                else:
                    x, regs = blk(x, prompt_mask=prompt_mask, registers=regs)
            if idx in tap_set:
                taps.append(self.norm_f(x) if idx == len(self.blocks) - 1 else x)

        return self.decoder(taps, f_s2, f_s4, (H, W), prompt_mask=prompt_mask, return_aux=return_aux)

    def estimate_fwd_flops(self, t_len: int, height: int, width: int) -> float:
        p = self.config.patch_size
        n_tok = float(t_len * (height // p) * (width // p))
        n_reg = float(self.config.num_registers)
        d = float(self.config.d_model)
        dff = float(self.config.d_ff)
        mlp_mul = 3.0 if self.config.mlp_type == "swiglu" else 2.0
        n_h = sum(1 for k in self.config.layer_pattern if k == "H")
        n_a = sum(1 for k in self.config.layer_pattern if k == "A")
        mat_per_blk = 4.0 * d * d + mlp_mul * d * dff
        fwd_lin = 2.0 * n_h * mat_per_blk * n_tok + 2.0 * n_a * mat_per_blk * (n_tok + n_reg)
        fwd_fa = 4.0 * n_a * ((n_tok + n_reg) ** 2) * d
        if self.config.spatial_temporal_mode.startswith("2d_plus_1d"):
            m_pad = 4.0 * float((height // p) * (width // p))
            fwd_h = n_h * (
                t_len * 10.0 * m_pad * math.log2(max(m_pad, 2.0)) * d
                + 2.0 * float((height // p) * (width // p)) * (t_len * (2 * t_len - 1)) * d
            )
        else:
            m_pad = 8.0 * n_tok
            fwd_h = n_h * (10.0 * m_pad * math.log2(max(m_pad, 2.0)) * d)
        return fwd_lin + fwd_fa + fwd_h


# =============================================================================
# Family 2 — PyraHyena-UNETR (Hierarchical 4-Stage HHAA / HH[3:1]A Pyramid)
# =============================================================================


class SpatialPatchMerge(nn.Module):
    """2x2 spatial patch-merging downsample between pyramid stages (`T` preserved!)."""

    def __init__(self, in_c: int, out_c: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.norm = RMSNorm(4 * in_c, eps=eps)
        self.norm.weight._no_weight_decay = True  # type: ignore[attr-defined]
        self.proj = nn.Linear(4 * in_c, out_c, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, H, W, C) -> (B, T, H/2, W/2, out_c)
        B, T, H, W, C = x.shape
        x = x.view(B, T, H // 2, 2, W // 2, 2, C).permute(0, 1, 2, 4, 3, 5, 6).reshape(
            B, T, H // 2, W // 2, 4 * C
        )
        return self.proj(self.norm(x))


class PyramidUNETRDecoder(nn.Module):
    """4-stage U-Net / FPN pixel decoder fusing S4 (s32) -> S3 (s16) -> S2 (s8) -> S1 (s4) -> s2 -> full."""

    def __init__(self, stage_dims: tuple[int, ...], dec_dim: int = 320, c2: int = 64) -> None:
        super().__init__()
        c_s1, c_s2, c_s3, c_s4 = stage_dims
        d4 = dec_dim
        d3 = dec_dim
        d2 = max(128, dec_dim // 2)
        d1 = max(96, dec_dim // 3)
        d0 = max(48, dec_dim // 5)

        self.lat4 = ConvGNAct(c_s4, d4, k=1, stride=1, padding=0)
        self.lat3 = ConvGNAct(c_s3, d3, k=1, stride=1, padding=0)
        self.lat2 = ConvGNAct(c_s2, d2, k=1, stride=1, padding=0)
        self.lat1 = ConvGNAct(c_s1, d1, k=1, stride=1, padding=0)

        self.fuse3 = nn.Sequential(ConvGNAct(d4 + d3, d3, k=3, stride=1, padding=1), ConvNeXtBlock2D(d3, expand=2))
        self.fuse2 = nn.Sequential(ConvGNAct(d3 + d2, d2, k=3, stride=1, padding=1), ConvNeXtBlock2D(d2, expand=2))
        self.fuse1 = nn.Sequential(ConvGNAct(d2 + d1, d1, k=3, stride=1, padding=1), ConvNeXtBlock2D(d1, expand=2))
        self.fuse0 = nn.Sequential(ConvGNAct(d1 + c2, d0, k=3, stride=1, padding=1), ConvNeXtBlock2D(d0, expand=2))

        self.mask_head = nn.Conv2d(d0, 1, kernel_size=1, bias=True)
        self.occ_head = nn.Sequential(
            nn.Linear(d4 * 2, d4 // 2, bias=True),
            nn.GELU(),
            nn.Linear(d4 // 2, 1, bias=True),
        )
        self.aux_s3_head = nn.Conv2d(d3, 1, kernel_size=1, bias=True)
        self.aux_s2_head = nn.Conv2d(d2, 1, kernel_size=1, bias=True)

    @staticmethod
    def _to_bchw(x_5d: torch.Tensor) -> torch.Tensor:
        B, T, H, W, C = x_5d.shape
        return x_5d.permute(0, 1, 4, 2, 3).reshape(B * T, C, H, W)

    def forward(
        self,
        feats: Sequence[torch.Tensor],
        f_s2: torch.Tensor,
        out_hw: tuple[int, int],
        *,
        return_aux: bool = False,
    ) -> dict[str, Any]:
        s1, s2, s3, s4 = feats
        B, T = s4.shape[0], s4.shape[1]

        p4 = self.lat4(self._to_bchw(s4))  # (B*T, d4, H/32, W/32)
        occ_logits = self.occ_head(
            torch.cat([p4.mean(dim=(-2, -1)), p4.amax(dim=(-2, -1))], dim=-1)
        ).view(B, T, 1)

        p3_lat = self.lat3(self._to_bchw(s3))
        p3 = self.fuse3(
            torch.cat([F.interpolate(p4, size=p3_lat.shape[-2:], mode="bilinear", align_corners=False), p3_lat], dim=1)
        )
        p2_lat = self.lat2(self._to_bchw(s2))
        p2 = self.fuse2(
            torch.cat([F.interpolate(p3, size=p2_lat.shape[-2:], mode="bilinear", align_corners=False), p2_lat], dim=1)
        )
        p1_lat = self.lat1(self._to_bchw(s1))
        p1 = self.fuse1(
            torch.cat([F.interpolate(p2, size=p1_lat.shape[-2:], mode="bilinear", align_corners=False), p1_lat], dim=1)
        )
        p0 = self.fuse0(
            torch.cat([F.interpolate(p1, size=f_s2.shape[-2:], mode="bilinear", align_corners=False), f_s2], dim=1)
        )

        logits_full = F.interpolate(self.mask_head(p0), size=out_hw, mode="bilinear", align_corners=False)
        out: dict[str, Any] = {
            "mask_logits": logits_full.view(B, T, 1, out_hw[0], out_hw[1]),
            "occ_logits": occ_logits,
        }
        if return_aux:
            out["aux_mask_logits"] = [
                self.aux_s3_head(p3).view(B, T, 1, p3.shape[-2], p3.shape[-1]),
                self.aux_s2_head(p2).view(B, T, 1, p2.shape[-2], p2.shape[-1]),
            ]
        return out


class PyraHyenaUNETR(BaseVOSModel):
    """Family 2: 4-Stage Hierarchical Pyramid Hybrid (S1/S2 100% HyenaND3D, S3 Hybrid, S4 100% FA3D)."""

    def __init__(self, config: VOSModelConfig) -> None:
        super().__init__()
        self.config = config
        assert len(config.stage_dims) == 4
        assert len(config.stage_depths) == 4
        assert len(config.stage_patterns) == 4

        # Stride-2 & Stride-4 stem feeding Stage 1 directly
        self.stem_s2 = nn.Sequential(
            ConvGNAct(3, config.stem_c2, k=3, stride=2, padding=1),
            ConvNeXtBlock2D(config.stem_c2, expand=2),
        )
        c1 = config.stage_dims[0]
        self.stem_s4 = ConvGNAct(config.stem_c2, c1, k=3, stride=2, padding=1)
        # Prompt mask injection at Stage 1 (s=4) and Stage 3 (s=16)
        self.prompt_s4 = nn.Sequential(
            nn.Conv2d(1, c1 // 2, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GELU(),
            nn.Conv2d(c1 // 2, c1, kernel_size=3, stride=2, padding=1, bias=False),
        )
        self.prompt_frame_emb = nn.Parameter(torch.zeros(1, 1, 1, 1, c1))
        self.prop_frame_emb = nn.Parameter(torch.zeros(1, 1, 1, 1, c1))
        self.prompt_frame_emb._no_weight_decay = True  # type: ignore[attr-defined]
        self.prop_frame_emb._no_weight_decay = True  # type: ignore[attr-defined]
        nn.init.normal_(self.prompt_frame_emb, std=0.02)
        nn.init.normal_(self.prop_frame_emb, std=0.02)
        nn.init.zeros_(self.prompt_s4[2].weight)

        strides = (4, 8, 16, 32)
        total_depth = sum(config.stage_depths)
        self.stages = nn.ModuleList()
        self.downsamples = nn.ModuleList()
        self.stage_norms = nn.ModuleList()

        for si in range(4):
            dim = config.stage_dims[si]
            dff = config.stage_d_ffs[si]
            hk = config.stage_kernel_hiddens[si]
            pats = config.stage_patterns[si]
            assert len(pats) == config.stage_depths[si]
            g_hw = max(2, config.img_size // strides[si])
            l_cache = (max(2, config.t_len), g_hw, g_hw)
            hd = min(config.head_dim, 64 if dim < 512 else config.head_dim)
            # Early high-res Stages 1–2 (s=4 128x128 & s=8 64x64) default to fast shared kernel
            # (`film_mode="none"`, 1.6x faster & beats FA3D at 64x64 per B300 microbenchmarks);
            # Stage 3 (s=16 32x32) uses foreground-conditioned FiLM (`film_mode="prompt_fg"`).
            if config.film_mode == "auto":
                fmode: Literal["none", "patch_mean", "prompt_fg"] = "none" if si <= 1 else "prompt_fg"
            else:
                fmode = config.film_mode
            chunk = 64 if si == 0 else (128 if si == 1 else 0)
            blks = nn.ModuleList(
                [
                    VOSHybridBlock(
                        d_model=dim,
                        d_ff=dff,
                        kind=kind,  # type: ignore[arg-type]
                        l_cache=l_cache,
                        mlp_type=config.mlp_type,
                        head_dim=hd,
                        qk_norm=config.qk_norm,
                        kernel_hidden_dim=hk,
                        kernel_num_layers=config.kernel_num_layers,
                        num_blocks=config.num_blocks,
                        film_mode=fmode,
                        film_hidden_dim=min(config.film_hidden_dim, hk),
                        film_weight_decay=config.film_weight_decay,
                        rms_norm_eps=config.rms_norm_eps,
                        hyena_backend=config.hyena_backend,
                        fft_chunk_size=chunk,
                    )
                    for kind in pats
                ]
            )
            for b in blks:
                _init_vos_block_weights(b, dim, total_depth)
            self.stages.append(blks)
            norm = RMSNorm(dim, eps=config.rms_norm_eps)
            norm.weight._no_weight_decay = True  # type: ignore[attr-defined]
            self.stage_norms.append(norm)
            if si < 3:
                self.downsamples.append(
                    SpatialPatchMerge(dim, config.stage_dims[si + 1], eps=config.rms_norm_eps)
                )

        self.decoder = PyramidUNETRDecoder(
            stage_dims=config.stage_dims,
            dec_dim=config.pyra_dec_dim,
            c2=config.stem_c2,
        )

    def compile_blocks(self, mode: str = "default") -> None:
        for si in range(len(self.stages)):
            st = self.stages[si]
            assert isinstance(st, nn.ModuleList)
            for bi in range(len(st)):
                st[bi] = torch.compile(st[bi], mode=mode)

    def iter_matrix_blocks(self) -> list[tuple[int, str, nn.Module]]:
        # Only stages with dim >= min_matrix_dim enter 2D matrix optimizer so S3 (L=16) + S4 (L=8)
        # yield exact 1.00x / 1.00x 8-GPU sharding!
        out: list[tuple[int, str, nn.Module]] = []
        layer_idx = 0
        for si, st in enumerate(self.stages):
            assert isinstance(st, nn.ModuleList)
            if self.config.stage_dims[si] < self.config.min_matrix_dim:
                continue
            for bi, b in enumerate(st):
                out.append((layer_idx, f"stages.{si}.{bi}", getattr(b, "_orig_mod", b)))
                layer_idx += 1
        return out

    def forward(
        self,
        frames_rgb: torch.Tensor,
        prompt_mask: torch.Tensor,
        *,
        return_aux: bool = False,
    ) -> dict[str, Any]:
        B, T, C, H, W = frames_rgb.shape
        f_s2 = self.stem_s2(frames_rgb.reshape(B * T, C, H, W))  # (B*T, c2, H/2, W/2)
        x_s4 = self.stem_s4(f_s2)  # (B*T, c1, H/4, W/4)
        H4, W4 = x_s4.shape[-2], x_s4.shape[-1]
        x = x_s4.view(B, T, -1, H4, W4).permute(0, 1, 3, 4, 2).contiguous()

        pm4 = self.prompt_s4(prompt_mask.to(dtype=x.dtype)).permute(0, 2, 3, 1).contiguous()
        t0 = x[:, :1] + pm4.unsqueeze(1) + self.prompt_frame_emb.to(dtype=x.dtype)
        x = torch.cat([t0, x[:, 1:] + self.prop_frame_emb.to(dtype=x.dtype)], dim=1) if T > 1 else t0

        stage_outs: list[torch.Tensor] = []
        for si in range(4):
            st = self.stages[si]
            assert isinstance(st, nn.ModuleList)
            for blk in st:
                if self.config.grad_checkpoint and self.training:
                    x = grad_ckpt(
                        lambda t_in, pm_in, b=blk: b(t_in, prompt_mask=pm_in),
                        x,
                        prompt_mask,
                        use_reentrant=False,
                    )
                else:
                    x = blk(x, prompt_mask=prompt_mask)
            stage_outs.append(self.stage_norms[si](x))
            if si < 3:
                x = self.downsamples[si](x)

        return self.decoder(stage_outs, f_s2, (H, W), return_aux=return_aux)

    def estimate_fwd_flops(self, t_len: int, height: int, width: int) -> float:
        strides = (4, 8, 16, 32)
        mlp_mul = 3.0 if self.config.mlp_type == "swiglu" else 2.0
        tot = 0.0
        for si in range(4):
            n_tok = float(t_len * (height // strides[si]) * (width // strides[si]))
            d = float(self.config.stage_dims[si])
            dff = float(self.config.stage_d_ffs[si])
            pats = self.config.stage_patterns[si]
            n_h = sum(1 for k in pats if k == "H")
            n_a = sum(1 for k in pats if k == "A")
            mat_per_blk = 4.0 * d * d + mlp_mul * d * dff
            tot += 2.0 * (n_h + n_a) * mat_per_blk * n_tok
            tot += 4.0 * n_a * (n_tok**2) * d
            m_pad = 8.0 * n_tok
            tot += n_h * (10.0 * m_pad * math.log2(max(m_pad, 2.0)) * d)
        return tot


# =============================================================================
# Family 3 — StreamHyena-Mem (2D Spatial Enc + Causal FIFO MemAttn + Cutie Obj)
# =============================================================================


class MemoryAttentionBlock(nn.Module):
    """SAM2-style Memory Attention block: Spatial Self-FA + MemoryCrossAttention3D + SwiGLU."""

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        *,
        head_dim: int = 128,
        qk_norm: bool = True,
        mlp_type: str = "swiglu",
        grid_hw: tuple[int, int] = (32, 32),
        rms_norm_eps: float = 1e-6,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.norm1 = RMSNorm(d_model, eps=rms_norm_eps)
        self.norm1.weight._no_weight_decay = True  # type: ignore[attr-defined]
        self.self_attn = FlashAttention3D(
            d_model=d_model,
            head_dim=head_dim,
            qk_norm=qk_norm,
            default_grid_thw=(1, grid_hw[0], grid_hw[1]),
            rms_norm_eps=rms_norm_eps,
            backend=backend,
        )
        self.norm2 = RMSNorm(d_model, eps=rms_norm_eps)
        self.norm2.weight._no_weight_decay = True  # type: ignore[attr-defined]
        self.cross_attn = MemoryCrossAttention3D(
            d_model=d_model,
            d_mem=d_model,
            head_dim=head_dim,
            qk_norm=qk_norm,
            use_3d_rope=True,
            rms_norm_eps=rms_norm_eps,
            backend=backend,
        )
        self.norm3 = RMSNorm(d_model, eps=rms_norm_eps)
        self.norm3.weight._no_weight_decay = True  # type: ignore[attr-defined]
        self.mlp = VOSMLP(d_model, d_ff, mlp_type=mlp_type)

    def forward(
        self,
        x_q: torch.Tensor,
        x_mem: torch.Tensor,
        *,
        q_t_offset: int,
        mem_t_offset: int,
    ) -> torch.Tensor:
        # x_q: (B, 1, H, W, D), x_mem: (B, Tm, H, W, D)
        x = x_q + self.self_attn(self.norm1(x_q))
        x = x + self.cross_attn(
            self.norm2(x),
            x_mem,
            q_t_offset=q_t_offset,
            mem_t_offset=mem_t_offset,
        )
        x_sum, h3 = self.norm3.add_norm(x, torch.zeros_like(x))
        return x_sum + self.mlp(h3)


class CutieObjectTransformerBlock(nn.Module):
    """Cutie-style Query-Based Object Transformer with FG/BG masked cross-attention."""

    def __init__(self, d_obj: int = 512, d_ff: int = 1536, head_dim: int = 64, eps: float = 1e-6) -> None:
        super().__init__()
        self.q_norm1 = RMSNorm(d_obj, eps=eps)
        self.q_norm1.weight._no_weight_decay = True  # type: ignore[attr-defined]
        self.q_to_pix = MemoryCrossAttention3D(
            d_model=d_obj,
            d_mem=d_obj,
            head_dim=head_dim,
            qk_norm=True,
            use_3d_rope=False,
        )
        self.q_norm2 = RMSNorm(d_obj, eps=eps)
        self.q_norm2.weight._no_weight_decay = True  # type: ignore[attr-defined]
        self.q_self = MemoryCrossAttention3D(
            d_model=d_obj,
            d_mem=d_obj,
            head_dim=head_dim,
            qk_norm=True,
            use_3d_rope=False,
        )
        self.q_norm3 = RMSNorm(d_obj, eps=eps)
        self.q_norm3.weight._no_weight_decay = True  # type: ignore[attr-defined]
        self.q_mlp = VOSMLP(d_obj, d_ff, mlp_type="swiglu")

        self.p_norm = RMSNorm(d_obj, eps=eps)
        self.p_norm.weight._no_weight_decay = True  # type: ignore[attr-defined]
        self.q_kv_norm = RMSNorm(d_obj, eps=eps)
        self.q_kv_norm.weight._no_weight_decay = True  # type: ignore[attr-defined]
        self.pix_to_q = MemoryCrossAttention3D(
            d_model=d_obj,
            d_mem=d_obj,
            head_dim=head_dim,
            qk_norm=True,
            use_3d_rope=False,
        )

    def forward(
        self,
        queries: torch.Tensor,
        pix: torch.Tensor,
        fg_bg_bias: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # queries: (B, Q, d_obj), pix: (B, L, d_obj), fg_bg_bias: (B, 1, Q, L) additive bias
        p_normed = self.p_norm(pix)
        q = queries + self.q_to_pix(self.q_norm1(queries), p_normed, attn_mask=fg_bg_bias)
        qn2 = self.q_norm2(q)
        q = q + self.q_self(qn2, qn2)
        q = q + self.q_mlp(self.q_norm3(q))
        p = pix + self.pix_to_q(p_normed, self.q_kv_norm(q))
        return q, p


class StreamHyenaMem(BaseVOSModel):
    """Family 3: Parallel 2D-HyenaND+FA Spatial Encoder + Causal FIFO Memory Bank + Cutie Object Transformer."""

    def __init__(self, config: VOSModelConfig) -> None:
        super().__init__()
        self.config = config
        assert len(config.layer_pattern) == config.n_layers
        hp = config.img_size // config.patch_size
        wp = config.img_size // config.patch_size
        # l_cache=(2, hp, wp) satisfies HyenaND3D LT >= 2 while running per-frame T=1 spatial slices!
        l_cache_2d = (2, max(2, hp), max(2, wp))

        self.stem = HighResBoundaryStem(c2=config.stem_c2, c4=config.stem_c4)
        self.rgb_patch = nn.Conv2d(
            3, config.d_model, kernel_size=config.patch_size, stride=config.patch_size, bias=True
        )

        # 2D Spatial Encoder (runs all B*T frames in parallel; prompt-agnostic so 'prompt_fg' -> 'patch_mean')
        enc_film: Literal["none", "patch_mean"] = "none" if config.film_mode == "none" else "patch_mean"
        self.enc_blocks = nn.ModuleList(
            [
                VOSHybridBlock(
                    d_model=config.d_model,
                    d_ff=config.d_ff,
                    kind=kind,  # type: ignore[arg-type]
                    l_cache=l_cache_2d,
                    mlp_type=config.mlp_type,
                    head_dim=config.head_dim,
                    qk_norm=config.qk_norm,
                    kernel_hidden_dim=config.kernel_hidden_dim,
                    kernel_num_layers=config.kernel_num_layers,
                    num_blocks=config.num_blocks,
                    film_mode=enc_film,
                    film_hidden_dim=config.film_hidden_dim,
                    film_weight_decay=config.film_weight_decay,
                    rms_norm_eps=config.rms_norm_eps,
                    hyena_backend=config.hyena_backend,
                )
                for kind in config.layer_pattern
            ]
        )
        self.enc_norm = RMSNorm(config.d_model, eps=config.rms_norm_eps)
        self.enc_norm.weight._no_weight_decay = True  # type: ignore[attr-defined]

        # Projection into Memory Space (d_model -> mem_d_model)
        self.enc_to_mem = nn.Linear(config.d_model, config.mem_d_model, bias=False)

        # Memory Encoder: fuses (F_enc_t, mask_prob_t) -> memory value (mem_d_model)
        self.mask_down = nn.Sequential(
            ConvGNAct(1, 64, k=3, stride=2, padding=1),
            ConvGNAct(64, 128, k=3, stride=2, padding=1),
            ConvGNAct(128, 256, k=3, stride=2, padding=1),
            ConvGNAct(256, config.mem_d_model, k=3, stride=2, padding=1),
        )
        self.mem_fuser = nn.Sequential(
            ConvGNAct(config.mem_d_model * 2, config.mem_d_model, k=1, stride=1, padding=0),
            ConvNeXtBlock2D(config.mem_d_model, expand=1),
        )
        self.prompt_mem_tag = nn.Parameter(torch.zeros(1, 1, 1, 1, config.mem_d_model))
        self.prompt_mem_tag._no_weight_decay = True  # type: ignore[attr-defined]
        nn.init.normal_(self.prompt_mem_tag, std=0.02)
        self.mem_bank_norm = RMSNorm(config.mem_d_model, eps=config.rms_norm_eps)
        self.mem_bank_norm.weight._no_weight_decay = True  # type: ignore[attr-defined]

        # 4-Layer Temporal Memory Attention
        mem_hd = min(config.head_dim, 64 if config.mem_d_model < 512 else config.head_dim)
        self.mem_blocks = nn.ModuleList(
            [
                MemoryAttentionBlock(
                    d_model=config.mem_d_model,
                    d_ff=config.mem_d_ff,
                    head_dim=mem_hd,
                    qk_norm=config.qk_norm,
                    mlp_type=config.mlp_type,
                    grid_hw=(hp, wp),
                    rms_norm_eps=config.rms_norm_eps,
                    backend=config.hyena_backend,
                )
                for _ in range(config.mem_n_layers)
            ]
        )
        self.mem_norm = RMSNorm(config.mem_d_model, eps=config.rms_norm_eps)
        self.mem_norm.weight._no_weight_decay = True  # type: ignore[attr-defined]

        # Cutie Query-Based Object Transformer (FG/BG separated queries!)
        c_dim = config.cutie_d_model
        self.mem_to_cutie = nn.Linear(config.mem_d_model, c_dim, bias=False)
        self.cutie_to_dec = nn.Linear(c_dim, config.dec_dim, bias=False)
        self.mem_to_dec = nn.Linear(config.mem_d_model, config.dec_dim, bias=False)
        self.base_obj_queries = nn.Parameter(torch.randn(1, config.cutie_num_queries, c_dim) * 0.02)
        self.base_obj_queries._no_weight_decay = True  # type: ignore[attr-defined]
        self.obj_summary_proj = nn.Linear(c_dim, c_dim, bias=False)
        cutie_hd = min(64, c_dim // 4) if c_dim >= 128 else min(32, c_dim // 2)
        self.cutie_blocks = nn.ModuleList(
            [
                CutieObjectTransformerBlock(
                    d_obj=c_dim,
                    d_ff=config.cutie_d_ff,
                    head_dim=max(8, cutie_hd),
                    eps=config.rms_norm_eps,
                )
                for _ in range(config.cutie_n_layers)
            ]
        )
        self.cutie_q_norm = RMSNorm(c_dim, eps=config.rms_norm_eps)
        self.cutie_q_norm.weight._no_weight_decay = True  # type: ignore[attr-defined]
        self.cutie_p_norm = RMSNorm(c_dim, eps=config.rms_norm_eps)
        self.cutie_p_norm.weight._no_weight_decay = True  # type: ignore[attr-defined]
        self.fg_query_head = nn.Linear(c_dim, config.dec_dim, bias=False)

        # SAM2-style High-Res FPN Mask Decoder (per frame)
        d = config.dec_dim
        d4 = max(64, d // 2)
        d2 = max(32, d // 4)
        self.up16_8 = nn.Sequential(ConvGNAct(d, d, k=3, stride=1, padding=1), ConvNeXtBlock2D(d, expand=2))
        self.fuse_s4 = nn.Sequential(ConvGNAct(d + config.stem_c4, d4, k=3, stride=1, padding=1), ConvNeXtBlock2D(d4, expand=2))
        self.fuse_s2 = nn.Sequential(ConvGNAct(d4 + config.stem_c2, d2, k=3, stride=1, padding=1), ConvNeXtBlock2D(d2, expand=2))
        self.pix_embed = nn.Conv2d(d2, d, kernel_size=1, bias=False)
        self.pix_embed_norm = nn.GroupNorm(min(8, d), d)
        self.pix_embed_norm.weight._no_weight_decay = True  # type: ignore[attr-defined]
        self.pix_embed_norm.bias._no_weight_decay = True  # type: ignore[attr-defined]
        self.fg_q_dot_norm = RMSNorm(d, eps=config.rms_norm_eps)
        self.fg_q_dot_norm.weight._no_weight_decay = True  # type: ignore[attr-defined]
        self.dot_scale = nn.Parameter(torch.tensor(0.25))
        self.dot_scale._no_weight_decay = True  # type: ignore[attr-defined]
        self.mask_conv = nn.Conv2d(d2, 1, kernel_size=1, bias=True)
        self.occ_head = nn.Sequential(
            nn.Linear(d + c_dim, d // 2, bias=True),
            nn.GELU(),
            nn.Linear(d // 2, 1, bias=True),
        )
        self.aux_head = nn.Conv2d(d, 1, kernel_size=1, bias=True)

        # Scheduled sampling probability (0.0 at eval)
        self._teacher_force_prob: float = 0.0

        # Width & depth scaled init (enc_blocks, mem_blocks, and cutie_blocks!)
        for blk in self.enc_blocks:
            _init_vos_block_weights(blk, config.d_model, config.n_layers)
        init_m = min(0.02, 1.0 / math.sqrt(float(config.mem_d_model)))
        resid_m = init_m / math.sqrt(2.0 * max(1, config.mem_n_layers))
        for mb in self.mem_blocks:
            for sub in (mb.self_attn, mb.cross_attn):
                for nm in ("wq", "wk", "wv"):
                    nn.init.normal_(getattr(sub, nm).weight, std=init_m)
                nn.init.normal_(sub.wo.weight, std=resid_m)
            nn.init.normal_(mb.mlp.w1.weight, std=init_m)
            if mb.mlp.w3 is not None:
                nn.init.normal_(mb.mlp.w3.weight, std=init_m)
            nn.init.normal_(mb.mlp.w2.weight, std=resid_m)
        init_c = min(0.02, 1.0 / math.sqrt(float(c_dim)))
        resid_c = init_c / math.sqrt(2.0 * max(1, config.cutie_n_layers))
        for cb in self.cutie_blocks:
            for sub in (cb.q_to_pix, cb.q_self, cb.pix_to_q):
                for nm in ("wq", "wk", "wv"):
                    nn.init.normal_(getattr(sub, nm).weight, std=init_c)
                nn.init.normal_(sub.wo.weight, std=resid_c)
            nn.init.normal_(cb.q_mlp.w1.weight, std=init_c)
            if cb.q_mlp.w3 is not None:
                nn.init.normal_(cb.q_mlp.w3.weight, std=init_c)
            nn.init.normal_(cb.q_mlp.w2.weight, std=resid_c)
        for lin in (self.enc_to_mem, self.mem_to_cutie, self.cutie_to_dec, self.mem_to_dec, self.obj_summary_proj):
            nn.init.normal_(lin.weight, std=0.02)

    def set_teacher_force_prob(self, prob: float) -> None:
        self._teacher_force_prob = float(max(0.0, min(1.0, prob)))

    def compile_blocks(self, mode: str = "default") -> None:
        for i in range(len(self.enc_blocks)):
            self.enc_blocks[i] = torch.compile(self.enc_blocks[i], mode=mode)
        for i in range(len(self.mem_blocks)):
            self.mem_blocks[i] = torch.compile(self.mem_blocks[i], mode=mode)

    def iter_matrix_blocks(self) -> list[tuple[int, str, nn.Module]]:
        out: list[tuple[int, str, nn.Module]] = []
        idx = 0
        for i, b in enumerate(self.enc_blocks):
            out.append((idx, f"enc_blocks.{i}", getattr(b, "_orig_mod", b)))
            idx += 1
        for i, mb in enumerate(self.mem_blocks):
            out.append((idx, f"mem_blocks.{i}", getattr(mb, "_orig_mod", mb)))
            idx += 1
        return out

    def _encode_memory(self, f_mem_t: torch.Tensor, mask_prob_t: torch.Tensor, is_prompt: bool) -> torch.Tensor:
        # f_mem_t: (B, Hp, Wp, D_m), mask_prob_t: (B, 1, H, W) -> (B, 1, Hp, Wp, D_m)
        B, Hp, Wp, Dm = f_mem_t.shape
        m_feat = self.mask_down(mask_prob_t.to(dtype=f_mem_t.dtype))
        if m_feat.shape[-2:] != (Hp, Wp):
            m_feat = F.interpolate(m_feat, size=(Hp, Wp), mode="bilinear", align_corners=False)
        f_ch = f_mem_t.permute(0, 3, 1, 2).contiguous()
        fused = self.mem_fuser(torch.cat([f_ch, m_feat], dim=1))  # (B, Dm, Hp, Wp)
        out = fused.permute(0, 2, 3, 1).unsqueeze(1).contiguous()
        if is_prompt:
            out = out + self.prompt_mem_tag.to(dtype=out.dtype)
        return self.mem_bank_norm(out)

    def _decode_frame(
        self,
        f_dec_16: torch.Tensor,
        fg_q: torch.Tensor,
        f2_t: torch.Tensor,
        f4_t: torch.Tensor,
        out_hw: tuple[int, int],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # f_dec_16: (B, dec_dim, Hp, Wp), fg_q: (B, c_dim)
        f8 = self.up16_8(F.interpolate(f_dec_16, scale_factor=2.0, mode="bilinear", align_corners=False))
        f4 = self.fuse_s4(
            torch.cat([F.interpolate(f8, size=f4_t.shape[-2:], mode="bilinear", align_corners=False), f4_t], dim=1)
        )
        f2 = self.fuse_s2(
            torch.cat([F.interpolate(f4, size=f2_t.shape[-2:], mode="bilinear", align_corners=False), f2_t], dim=1)
        )
        # Normalize BOTH factors before bilinear dot product + gentle learnable scale so logits stay O(1) at high LR!
        q_dot = self.fg_q_dot_norm(self.fg_query_head(fg_q)) / math.sqrt(float(self.config.dec_dim))  # (B, dec_dim)
        pix_e = self.pix_embed_norm(self.pix_embed(f2))  # (B, dec_dim, H/2, W/2)
        dot_logits = self.dot_scale.to(dtype=q_dot.dtype) * torch.einsum("bc,bchw->bhw", q_dot, pix_e).unsqueeze(1)
        logits_s2 = self.mask_conv(f2) + dot_logits
        logits_full = F.interpolate(logits_s2, size=out_hw, mode="bilinear", align_corners=False)
        occ_in = torch.cat([f_dec_16.mean(dim=(-2, -1)), fg_q], dim=-1)
        occ_t = self.occ_head(occ_in)  # (B, 1)
        aux_t = self.aux_head(f_dec_16)  # (B, 1, Hp, Wp)
        return logits_full, occ_t, aux_t

    def forward(
        self,
        frames_rgb: torch.Tensor,
        prompt_mask: torch.Tensor,
        *,
        return_aux: bool = False,
    ) -> dict[str, Any]:
        B, T, C, H, W = frames_rgb.shape
        # 1. Parallel batched 2D spatial encoding across ALL B*T frames!
        f_s2_all, f_s4_all = self.stem(frames_rgb, prompt_mask)
        f_s2 = f_s2_all.view(B, T, f_s2_all.shape[1], f_s2_all.shape[2], f_s2_all.shape[3])
        f_s4 = f_s4_all.view(B, T, f_s4_all.shape[1], f_s4_all.shape[2], f_s4_all.shape[3])

        x2d = self.rgb_patch(frames_rgb.reshape(B * T, C, H, W))
        Hp, Wp = x2d.shape[-2], x2d.shape[-1]
        x2d = x2d.permute(0, 2, 3, 1).unsqueeze(1).contiguous()  # (B*T, 1, Hp, Wp, d_model)
        for blk in self.enc_blocks:
            if self.config.grad_checkpoint and self.training:
                x2d = grad_ckpt(lambda t_in, b=blk: b(t_in), x2d, use_reentrant=False)
            else:
                x2d = blk(x2d)
        x2d = self.enc_norm(x2d).view(B, T, Hp, Wp, self.config.d_model)
        f_mem_all = self.enc_to_mem(x2d)  # (B, T, Hp, Wp, mem_d_model)

        # 2. Initialize memory bank & Cutie FG/BG object queries from t=0 prompt
        mem_prompt = self._encode_memory(f_mem_all[:, 0], prompt_mask, is_prompt=True)  # (B, 1, Hp, Wp, Dm)
        fifo_bank: list[torch.Tensor] = []

        # Build FG/BG object memory initialization from t=0 prompt mask
        p_grid = F.interpolate(prompt_mask.float(), size=(Hp, Wp), mode="area").clamp(0.0, 1.0)  # (B, 1, Hp, Wp)
        p_flat = p_grid.view(B, Hp * Wp, 1)
        f0_c = self.mem_to_cutie(f_mem_all[:, 0]).reshape(B, Hp * Wp, self.config.cutie_d_model)
        fg_sum = (f0_c.float() * p_flat).sum(dim=1) / p_flat.sum(dim=1).clamp_min(1e-4)
        bg_flat = 1.0 - p_flat
        bg_sum = (f0_c.float() * bg_flat).sum(dim=1) / bg_flat.sum(dim=1).clamp_min(1e-4)
        q_half = self.config.cutie_num_queries // 2
        q_init = self.base_obj_queries.expand(B, -1, -1).to(dtype=f0_c.dtype)
        fg_shift = self.obj_summary_proj(fg_sum.to(dtype=f0_c.dtype)).unsqueeze(1)
        bg_shift = self.obj_summary_proj(bg_sum.to(dtype=f0_c.dtype)).unsqueeze(1)
        obj_queries = torch.cat([q_init[:, :q_half] + fg_shift, q_init[:, q_half:] + bg_shift], dim=1)

        mask_logits_list: list[torch.Tensor] = []
        occ_logits_list: list[torch.Tensor] = []
        aux_logits_list: list[torch.Tensor] = []

        # 3. Causal sequential decoding across t = 0..T-1
        prev_prob_grid = p_grid.view(B, 1, Hp * Wp)  # guides Cutie FG/BG attention bias
        for t in range(T):
            x_q = f_mem_all[:, t : t + 1]  # (B, 1, Hp, Wp, Dm)
            mem_bank = torch.cat([mem_prompt] + fifo_bank, dim=1) if fifo_bank else mem_prompt
            h_mem = x_q
            for mb in self.mem_blocks:
                h_mem = mb(h_mem, mem_bank, q_t_offset=t, mem_t_offset=0)
            h_mem_n = self.mem_norm(h_mem[:, 0])

            # Cutie FG/BG Object Transformer
            pix_c = self.mem_to_cutie(h_mem_n).reshape(B, Hp * Wp, self.config.cutie_d_model)
            # Soft FG/BG attention bias: first half queries prefer foreground, second half background
            fg_b = torch.log(prev_prob_grid.clamp(1e-3, 1.0)).expand(B, q_half, Hp * Wp)
            bg_b = torch.log((1.0 - prev_prob_grid).clamp(1e-3, 1.0)).expand(
                B, self.config.cutie_num_queries - q_half, Hp * Wp
            )
            fg_bg_bias = torch.cat([fg_b, bg_b], dim=1).unsqueeze(1).to(dtype=pix_c.dtype)
            q_cur = obj_queries
            for cb in self.cutie_blocks:
                q_cur, pix_c = cb(q_cur, pix_c, fg_bg_bias=fg_bg_bias)
            q_cur = self.cutie_q_norm(q_cur)
            pix_c = self.cutie_p_norm(pix_c)
            # Gently update object memory summary (norm-bounded running residual across T!)
            obj_queries = self.cutie_q_norm(0.5 * obj_queries + 0.5 * q_cur)

            f_dec = (
                self.mem_to_dec(h_mem_n) + self.cutie_to_dec(pix_c.view(B, Hp, Wp, -1))
            ).permute(0, 3, 1, 2).contiguous()
            fg_q_mean = q_cur[:, :q_half].mean(dim=1)
            logits_t, occ_t, aux_t = self._decode_frame(f_dec, fg_q_mean, f_s2[:, t], f_s4[:, t], (H, W))
            mask_logits_list.append(logits_t)
            occ_logits_list.append(occ_t)
            if return_aux:
                aux_logits_list.append(aux_t)

            # Update rolling FIFO memory bank for t >= 1
            if t >= 1 and t < T - 1:
                prob_t = torch.sigmoid(logits_t.detach().float())
                mem_t = self._encode_memory(f_mem_all[:, t], prob_t, is_prompt=False)
                fifo_bank.append(mem_t)
                if len(fifo_bank) > self.config.mem_max_frames:
                    fifo_bank.pop(0)
                prev_prob_grid = F.interpolate(prob_t, size=(Hp, Wp), mode="area").view(B, 1, Hp * Wp)

        out: dict[str, Any] = {
            "mask_logits": torch.stack(mask_logits_list, dim=1),  # (B, T, 1, H, W)
            "occ_logits": torch.stack(occ_logits_list, dim=1),    # (B, T, 1)
        }
        if return_aux:
            out["aux_mask_logits"] = [torch.stack(aux_logits_list, dim=1)]
        return out

    def estimate_fwd_flops(self, t_len: int, height: int, width: int) -> float:
        p = self.config.patch_size
        hw = float((height // p) * (width // p))
        d = float(self.config.d_model)
        dff = float(self.config.d_ff)
        mlp_mul = 3.0 if self.config.mlp_type == "swiglu" else 2.0
        n_h = sum(1 for k in self.config.layer_pattern if k == "H")
        n_a = sum(1 for k in self.config.layer_pattern if k == "A")
        enc_lin = 2.0 * (n_h + n_a) * (4.0 * d * d + mlp_mul * d * dff) * (t_len * hw)
        enc_fa = 4.0 * n_a * t_len * (hw**2) * d
        m_pad = 4.0 * hw
        enc_h = n_h * t_len * (10.0 * m_pad * math.log2(max(m_pad, 2.0)) * d)
        dm = float(self.config.mem_d_model)
        dm_ff = float(self.config.mem_d_ff)
        avg_m = min(float(self.config.mem_max_frames + 1), 0.5 * (t_len + 1))
        mem_f = t_len * self.config.mem_n_layers * (
            2.0 * (8.0 * dm * dm + mlp_mul * dm * dm_ff) * hw
            + 4.0 * (hw * hw + hw * avg_m * hw) * dm
        )
        return enc_lin + enc_fa + enc_h + mem_f


# =============================================================================
# Family 4 — HyenaEoMT (Encoder-Only Query-Injected Hybrid + Query-FiLM)
# =============================================================================


class EoMTStageBBlock(nn.Module):
    """Stage-B Encoder-Only Query-Injected block:
      - Kind 'A': Joint FlashAttention over `[patch_tokens (with 3D-RoPE), object_queries (no RoPE)]`
        with EoMT Mask Annealing (`mask_anneal_prob` 1.0 -> 0.0; 0.0 at eval -> pure FlashAttention!).
      - Kind 'H': `HyenaND3D` on the 3D patch grid conditioned via **Query-Conditioned FiLM**
        (pooling the Q object queries into HyenaND's FiLM control vector!), plus lightweight
        query refinement!
    """

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        kind: Literal["H", "A"],
        l_cache: tuple[int, int, int],
        num_queries: int,
        *,
        mlp_type: str = "swiglu",
        head_dim: int = 128,
        qk_norm: bool = True,
        kernel_hidden_dim: int = 64,
        kernel_num_layers: int = 3,
        num_blocks: int = 8,
        film_hidden_dim: int = 64,
        film_weight_decay: float = 5e-3,
        rms_norm_eps: float = 1e-6,
        hyena_backend: Literal["auto", "triton", "pytorch"] = "auto",
    ) -> None:
        super().__init__()
        self.kind = kind
        self.d_model = int(d_model)
        self.num_queries = int(num_queries)
        self.norm1 = RMSNorm(d_model, eps=rms_norm_eps)
        self.norm1.weight._no_weight_decay = True  # type: ignore[attr-defined]
        if kind == "H":
            self.mixer: nn.Module = HyenaND3D(
                d_model=d_model,
                l_cache=l_cache,
                kernel_hidden_dim=kernel_hidden_dim,
                kernel_num_layers=kernel_num_layers,
                num_blocks=num_blocks,
                film_mode="external",
                film_hidden_dim=film_hidden_dim,
                film_weight_decay=film_weight_decay,
                rms_norm_eps=rms_norm_eps,
                backend=hyena_backend,
            )
            # Softmax routing weights over Q queries -> Query-Conditioned HyenaND FiLM!
            self.query_film_logits = nn.Parameter(torch.zeros(num_queries))
            self.query_film_logits._no_weight_decay = True  # type: ignore[attr-defined]
        else:
            self.mixer = FlashAttention3D(
                d_model=d_model,
                head_dim=head_dim,
                qk_norm=qk_norm,
                default_grid_thw=l_cache,
                rms_norm_eps=rms_norm_eps,
                backend=hyena_backend,
            )
            self.query_film_logits = None

        self.norm2 = RMSNorm(d_model, eps=rms_norm_eps)
        self.norm2.weight._no_weight_decay = True  # type: ignore[attr-defined]
        self.mlp = VOSMLP(d_model, d_ff, mlp_type=mlp_type)

    def _joint_fa_forward(
        self,
        h_patch: torch.Tensor,
        h_q: torch.Tensor,
        attn_mask: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert isinstance(self.mixer, FlashAttention3D)
        fa = self.mixer
        B, T, H, W, C = h_patch.shape
        L = T * H * W
        Q = h_q.shape[1]
        x_cat = torch.cat([h_patch.reshape(B, L, C), h_q], dim=1)  # (B, L+Q, C)

        q_all = fa.wq(x_cat).view(B, L + Q, fa.n_heads, fa.head_dim)
        k_all = fa.wk(x_cat).view(B, L + Q, fa.n_kv_heads, fa.head_dim)
        v_all = fa.wv(x_cat).view(B, L + Q, fa.n_kv_heads, fa.head_dim)

        use_triton = (fa.backend != "pytorch") and _ATTN_HAS_TRITON and x_cat.is_cuda
        cos, sin = fa._get_rope((T, H, W), x_cat.device, t_offset=0)

        # Apply QK-Norm + 3D-RoPE to spatial-temporal patch tokens only; QK-Norm (no RoPE) to queries!
        q_p = _apply_norm_and_3d_rope(q_all[:, :L], fa.q_norm_w, cos, sin, fa.rms_norm_eps, use_triton)
        k_p = _apply_norm_and_3d_rope(k_all[:, :L], fa.k_norm_w, cos, sin, fa.rms_norm_eps, use_triton)
        q_q = q_all[:, L:]
        k_q = k_all[:, L:]
        if fa.use_qk_norm and fa.q_norm_w is not None and fa.k_norm_w is not None:
            q_q = (
                q_q.float()
                * torch.rsqrt(q_q.float().square().mean(dim=-1, keepdim=True) + fa.rms_norm_eps)
                * fa.q_norm_w.float()
            ).to(q_q.dtype)
            k_q = (
                k_q.float()
                * torch.rsqrt(k_q.float().square().mean(dim=-1, keepdim=True) + fa.rms_norm_eps)
                * fa.k_norm_w.float()
            ).to(k_q.dtype)

        q_full = torch.cat([q_p, q_q], dim=1)
        k_full = torch.cat([k_p, k_q], dim=1)

        attn_out = F.scaled_dot_product_attention(
            q_full.transpose(1, 2),
            k_full.transpose(1, 2),
            v_all.transpose(1, 2),
            attn_mask=attn_mask,
            is_causal=False,
            enable_gqa=fa.enable_gqa,
        )
        attn_out = attn_out.transpose(1, 2).reshape(B, L + Q, fa.d_attn)
        proj = fa.wo(attn_out)
        return proj[:, :L].view(B, T, H, W, C), proj[:, L:]

    def forward(
        self,
        x_patch: torch.Tensor,
        queries: torch.Tensor,
        *,
        attn_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, H, W, C = x_patch.shape
        h_p = self.norm1(x_patch)
        h_q = self.norm1(queries)

        if self.kind == "H":
            assert self.query_film_logits is not None
            # Query-Conditioned HyenaND FiLM: target query 0 + learned softmax over all Q queries + patch mean
            w_q = torch.softmax(self.query_film_logits.float(), dim=0).to(dtype=h_q.dtype)
            z_q = torch.einsum("q,bqc->bc", w_q, h_q)
            z_cond = 0.5 * h_p.mean(dim=(1, 2, 3)) + 0.5 * z_q
            mix_p = self.mixer(h_p, conditioning=z_cond)
            # Lightweight global context feed into queries so queries stay synchronized through HyenaND block
            mix_q = mix_p.mean(dim=(1, 2, 3)).unsqueeze(1).expand_as(queries) * 0.1
        else:
            mix_p, mix_q = self._joint_fa_forward(h_p, h_q, attn_mask=attn_mask)

        xp_sum, hp2 = self.norm2.add_norm(x_patch, mix_p)
        xq_sum, hq2 = self.norm2.add_norm(queries, mix_q)
        return xp_sum + self.mlp(hp2), xq_sum + self.mlp(hq2)


class HyenaEoMT(BaseVOSModel):
    """Family 4: Encoder-Only Query-Injected Hybrid (>94% params in unified backbone)."""

    def __init__(self, config: VOSModelConfig) -> None:
        super().__init__()
        self.config = config
        assert len(config.layer_pattern) == config.n_layers
        hp = config.img_size // config.patch_size
        wp = config.img_size // config.patch_size
        l_cache = (max(2, config.t_len), max(2, hp), max(2, wp))

        self.stem = HighResBoundaryStem(c2=config.stem_c2, c4=config.stem_c4)
        self.patch_embed = PromptPatchEmbed(config.d_model, patch_size=config.patch_size)

        n_a = int(config.eomt_stage_a_layers)
        eomt_a_film: Literal["none", "patch_mean", "prompt_fg"] = (
            "prompt_fg" if config.film_mode == "auto" else config.film_mode
        )
        self.stage_a = nn.ModuleList(
            [
                VOSHybridBlock(
                    d_model=config.d_model,
                    d_ff=config.d_ff,
                    kind=kind,  # type: ignore[arg-type]
                    l_cache=l_cache,
                    mlp_type=config.mlp_type,
                    head_dim=config.head_dim,
                    qk_norm=config.qk_norm,
                    kernel_hidden_dim=config.kernel_hidden_dim,
                    kernel_num_layers=config.kernel_num_layers,
                    num_blocks=config.num_blocks,
                    film_mode=eomt_a_film,
                    film_hidden_dim=config.film_hidden_dim,
                    film_weight_decay=config.film_weight_decay,
                    rms_norm_eps=config.rms_norm_eps,
                    hyena_backend=config.hyena_backend,
                )
                for kind in config.layer_pattern[:n_a]
            ]
        )

        # Learnable Q=64 object/distractor queries + prompt target initializer
        self.object_queries = nn.Parameter(
            torch.randn(1, config.eomt_num_queries, config.d_model) * 0.02
        )
        self.object_queries._no_weight_decay = True  # type: ignore[attr-defined]
        self.prompt_query_proj = nn.Linear(config.d_model, config.d_model, bias=False)

        self.stage_b = nn.ModuleList(
            [
                EoMTStageBBlock(
                    d_model=config.d_model,
                    d_ff=config.d_ff,
                    kind=kind,  # type: ignore[arg-type]
                    l_cache=l_cache,
                    num_queries=config.eomt_num_queries,
                    mlp_type=config.mlp_type,
                    head_dim=config.head_dim,
                    qk_norm=config.qk_norm,
                    kernel_hidden_dim=config.kernel_hidden_dim,
                    kernel_num_layers=config.kernel_num_layers,
                    num_blocks=config.num_blocks,
                    film_hidden_dim=config.film_hidden_dim,
                    film_weight_decay=config.film_weight_decay,
                    rms_norm_eps=config.rms_norm_eps,
                    hyena_backend=config.hyena_backend,
                )
                for kind in config.layer_pattern[n_a:]
            ]
        )

        self.norm_f = RMSNorm(config.d_model, eps=config.rms_norm_eps)
        self.norm_f.weight._no_weight_decay = True  # type: ignore[attr-defined]
        self.q_norm_f = RMSNorm(config.d_model, eps=config.rms_norm_eps)
        self.q_norm_f.weight._no_weight_decay = True  # type: ignore[attr-defined]

        # Ultra-lightweight PixelShuffle + stride-4 skip neck -> dot-product mask prediction!
        d = config.dec_dim
        self.patch_to_neck = nn.Linear(config.d_model, d * 4, bias=False)
        self.up8_4 = nn.Sequential(
            ConvGNAct(d, d, k=3, stride=1, padding=1),
            ConvNeXtBlock2D(d, expand=2),
        )
        self.fuse_s4 = nn.Sequential(
            ConvGNAct(d + config.stem_c4, d, k=3, stride=1, padding=1),
            ConvNeXtBlock2D(d, expand=2),
        )
        self.fuse_s2 = nn.Sequential(
            ConvGNAct(d + config.stem_c2, d, k=3, stride=1, padding=1),
        )
        self.query_mask_mlp = nn.Sequential(
            nn.Linear(config.d_model, d, bias=True),
            nn.GELU(),
            nn.Linear(d, d, bias=True),
        )
        self.query_bias_head = nn.Linear(config.d_model, 1, bias=True)
        # Lightweight auxiliary competition projection across all Q queries (ensures 100% DDP static_graph usage!)
        self.distractor_scale = nn.Parameter(torch.tensor(0.05))
        self.distractor_scale._no_weight_decay = True  # type: ignore[attr-defined]
        self.occ_head = nn.Sequential(
            nn.Linear(config.d_model + d, d // 2, bias=True),
            nn.GELU(),
            nn.Linear(d // 2, 1, bias=True),
        )
        self.aux_query_proj = nn.Linear(config.d_model, config.d_model, bias=False)

        self._mask_anneal_prob: float = 0.0

        for blk in self.stage_a:
            _init_vos_block_weights(blk, config.d_model, config.n_layers)
        for blk in self.stage_b:
            _init_vos_block_weights(blk, config.d_model, config.n_layers)

    def set_mask_anneal_prob(self, prob: float) -> None:
        self._mask_anneal_prob = float(max(0.0, min(1.0, prob)))

    def compile_blocks(self, mode: str = "default") -> None:
        for i in range(len(self.stage_a)):
            self.stage_a[i] = torch.compile(self.stage_a[i], mode=mode)
        for i in range(len(self.stage_b)):
            self.stage_b[i] = torch.compile(self.stage_b[i], mode=mode)

    def iter_matrix_blocks(self) -> list[tuple[int, str, nn.Module]]:
        out: list[tuple[int, str, nn.Module]] = []
        idx = 0
        for i, b in enumerate(self.stage_a):
            out.append((idx, f"stage_a.{i}", getattr(b, "_orig_mod", b)))
            idx += 1
        for i, b in enumerate(self.stage_b):
            out.append((idx, f"stage_b.{i}", getattr(b, "_orig_mod", b)))
            idx += 1
        return out

    def _build_eomt_annealed_mask(
        self,
        x_patch: torch.Tensor,
        queries: torch.Tensor,
        prompt_mask: torch.Tensor,
    ) -> torch.Tensor | None:
        """Build EoMT annealed additive attention mask `(B, 1, L+Q, L+Q)` during training."""
        if not self.training or self._mask_anneal_prob <= 0.0:
            return None
        B, T, Hp, Wp, C = x_patch.shape
        L = T * Hp * Wp
        Q = queries.shape[1]
        # Sample per-batch-item boolean draw whether to apply mask annealing on this step
        apply_mask = torch.rand((B,), device=x_patch.device) < self._mask_anneal_prob
        if not bool(apply_mask.any()):
            return None

        # Coarse target query logit map on the 3D patch grid (detached for mask gating, exact EoMT!)
        with torch.no_grad():
            q0 = F.normalize(queries[:, 0:1].float(), dim=-1)  # (B, 1, C)
            pf = F.normalize(x_patch.reshape(B, L, C).float(), dim=-1)  # (B, L, C)
            sim = torch.bmm(q0, pf.transpose(1, 2)).squeeze(1)  # (B, L)
            # Keep top-50% patches + always allow all t=0 prompt foreground patches
            p0 = F.interpolate(prompt_mask.float(), size=(Hp, Wp), mode="area").view(B, Hp * Wp) > 0.05
            thresh = sim.median(dim=-1, keepdim=True).values
            keep_patch = sim >= thresh
            keep_patch[:, : Hp * Wp] = keep_patch[:, : Hp * Wp] | p0

            bias = torch.zeros((B, 1, L + Q, L + Q), device=x_patch.device, dtype=x_patch.dtype)
            # Only restrict query 0's attention to patches for active batch items; never mask all keys
            restrict = (~keep_patch) & apply_mask.view(B, 1)
            bias[:, 0, L, :L] = torch.where(restrict, torch.tensor(-1e4, device=x_patch.device, dtype=x_patch.dtype), 0.0)
        return bias

    def forward(
        self,
        frames_rgb: torch.Tensor,
        prompt_mask: torch.Tensor,
        *,
        return_aux: bool = False,
    ) -> dict[str, Any]:
        B, T, C, H, W = frames_rgb.shape
        f_s2, f_s4 = self.stem(frames_rgb, prompt_mask)
        x = self.patch_embed(frames_rgb, prompt_mask)  # (B, T, Hp, Wp, D)
        Hp, Wp = x.shape[2], x.shape[3]

        # Stage A: Pure 3D spatiotemporal encoding
        for blk in self.stage_a:
            if self.config.grad_checkpoint and self.training:
                x = grad_ckpt(
                    lambda t_in, pm_in, b=blk: b(t_in, prompt_mask=pm_in),
                    x,
                    prompt_mask,
                    use_reentrant=False,
                )
            else:
                x = blk(x, prompt_mask=prompt_mask)

        # Initialize Q=64 object queries: query 0 bound to t=0 foreground prompt mask!
        p_grid = F.interpolate(prompt_mask.float(), size=(Hp, Wp), mode="area").clamp(0.0, 1.0).squeeze(1)
        denom = p_grid.sum(dim=(1, 2)).clamp_min(1e-4).unsqueeze(-1)
        fg_pool = (x[:, 0].float() * p_grid.unsqueeze(-1)).sum(dim=(1, 2)) / denom  # (B, D)
        fg_emb = self.prompt_query_proj(fg_pool.to(dtype=x.dtype)).unsqueeze(1)  # (B, 1, D)
        base_q = self.object_queries.expand(B, -1, -1).to(dtype=x.dtype)
        queries = torch.cat([base_q[:, :1] + fg_emb, base_q[:, 1:]], dim=1)

        # Stage B: Joint query-injected hybrid blocks with EoMT mask annealing + Query-FiLM
        aux_logits_list: list[torch.Tensor] = []
        for bi, blk in enumerate(self.stage_b):
            amask = self._build_eomt_annealed_mask(x, queries, prompt_mask) if blk.kind == "A" else None
            if self.config.grad_checkpoint and self.training:
                x, queries = grad_ckpt(
                    lambda p_in, q_in, m_in, b=blk: b(p_in, q_in, attn_mask=m_in),
                    x,
                    queries,
                    amask,
                    use_reentrant=False,
                )
            else:
                x, queries = blk(x, queries, attn_mask=amask)
            if return_aux and bi == len(self.stage_b) // 2 - 1:
                q0_aux = self.aux_query_proj(queries[:, 0]) / math.sqrt(float(self.config.d_model))
                al = torch.einsum("bc,bthwc->bthw", q0_aux, x).unsqueeze(2)
                aux_logits_list.append(al)

        x = self.norm_f(x)
        queries = self.q_norm_f(queries)

        # Ultra-light PixelShuffle + boundary skip neck
        d = self.config.dec_dim
        neck = self.patch_to_neck(x).permute(0, 1, 4, 2, 3).reshape(B * T, d * 4, Hp, Wp)
        f8 = F.pixel_shuffle(neck, upscale_factor=2)  # (B*T, d, 2*Hp, 2*Wp)
        f8 = self.up8_4(f8)
        f4 = self.fuse_s4(
            torch.cat([F.interpolate(f8, size=f_s4.shape[-2:], mode="bilinear", align_corners=False), f_s4], dim=1)
        )
        f2 = self.fuse_s2(
            torch.cat([F.interpolate(f4, size=f_s2.shape[-2:], mode="bilinear", align_corners=False), f_s2], dim=1)
        )  # (B*T, d, H/2, W/2)
        f2_5d = f2.view(B, T, d, f2.shape[-2], f2.shape[-1])

        # Dot-product mask logits from target query 0 minus soft distractor competition
        q_emb = self.query_mask_mlp(queries) / math.sqrt(float(d))  # (B, Q, d)
        q_bias = self.query_bias_head(queries)  # (B, Q, 1)
        q0_emb = q_emb[:, 0]  # (B, d)
        q_dist_emb = q_emb[:, 1:].mean(dim=1)  # (B, d) -> keeps all 63 distractor queries active!
        eff_q = q0_emb - self.distractor_scale.to(dtype=q0_emb.dtype) * q_dist_emb
        logits_s2 = (
            torch.einsum("bc,btchw->bthw", eff_q, f2_5d)
            + q_bias[:, 0, 0].view(B, 1, 1, 1)
            - 0.01 * q_bias[:, 1:, 0].mean(dim=1).view(B, 1, 1, 1)
        )
        logits_full = F.interpolate(
            logits_s2.reshape(B * T, 1, f2.shape[-2], f2.shape[-1]),
            size=(H, W),
            mode="bilinear",
            align_corners=False,
        ).view(B, T, 1, H, W)

        # Presence / occlusion logits from target query 0 + per-frame pooled neck feature
        f_gap = f2_5d.mean(dim=(-2, -1))  # (B, T, d)
        q0_exp = queries[:, 0:1].expand(B, T, -1)
        occ_logits = self.occ_head(torch.cat([q0_exp, f_gap], dim=-1))  # (B, T, 1)

        out: dict[str, Any] = {
            "mask_logits": logits_full,
            "occ_logits": occ_logits,
        }
        if return_aux:
            out["aux_mask_logits"] = aux_logits_list
        return out

    def estimate_fwd_flops(self, t_len: int, height: int, width: int) -> float:
        p = self.config.patch_size
        n_tok = float(t_len * (height // p) * (width // p))
        n_q = float(self.config.eomt_num_queries)
        d = float(self.config.d_model)
        dff = float(self.config.d_ff)
        mlp_mul = 3.0 if self.config.mlp_type == "swiglu" else 2.0
        n_h = sum(1 for k in self.config.layer_pattern if k == "H")
        n_a = sum(1 for k in self.config.layer_pattern if k == "A")
        n_a_b = sum(1 for k in self.config.layer_pattern[self.config.eomt_stage_a_layers :] if k == "A")
        mat_per_blk = 4.0 * d * d + mlp_mul * d * dff
        fwd_lin = 2.0 * (n_h + n_a) * mat_per_blk * n_tok + 2.0 * len(self.stage_b) * mat_per_blk * n_q
        fwd_fa = 4.0 * (n_a - n_a_b) * (n_tok**2) * d + 4.0 * n_a_b * ((n_tok + n_q) ** 2) * d
        m_pad = 8.0 * n_tok
        fwd_h = n_h * (10.0 * m_pad * math.log2(max(m_pad, 2.0)) * d)
        return fwd_lin + fwd_fa + fwd_h


# =============================================================================
# Family 5 — DeltaGridHyena (Multi-Token 2D Spatial Delta-Grid VOS, DeltaTok-Inspired)
# =============================================================================


def _resolve_2d_rope_head_dim(dim: int, max_hd: int = 64) -> int:
    """Pick largest head_dim <= max_hd that divides `dim` and is divisible by 4 (for 2D RoPE)."""
    for hd in range(min(dim, max_hd), 3, -4):
        if dim % hd == 0:
            return hd
    raise ValueError(f"Dimension {dim} must be divisible by 4 for 2D RoPE cross-attention")


def _build_2d_rope_cos_sin(
    grid_hw: tuple[int, int],
    head_dim: int,
    *,
    scale_hw: tuple[float, float] = (1.0, 1.0),
    offset_hw: tuple[float, float] = (0.0, 0.0),
    rope_theta: float = 10000.0,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build split-half 2D spatial RoPE tables `(cos, sin)` of shape `[H*W, head_dim // 2]` (FP32)."""
    H, W = int(grid_hw[0]), int(grid_hw[1])
    d_h = head_dim // 2
    d_w = head_dim - d_h
    half_h = d_h // 2
    half_w = d_w // 2

    inv_h = 1.0 / (rope_theta ** (torch.arange(0, half_h, device=device, dtype=torch.float32) / half_h))
    inv_w = 1.0 / (rope_theta ** (torch.arange(0, half_w, device=device, dtype=torch.float32) / half_w))
    pos_h = torch.arange(H, device=device, dtype=torch.float32) * float(scale_hw[0]) + float(offset_hw[0])
    pos_w = torch.arange(W, device=device, dtype=torch.float32) * float(scale_hw[1]) + float(offset_hw[1])

    ang_h = torch.outer(pos_h, inv_h)  # [H, half_h]
    ang_w = torch.outer(pos_w, inv_w)  # [W, half_w]
    ang_2d = torch.cat(
        (
            ang_h[:, None, :].expand(H, W, half_h),
            ang_w[None, :, :].expand(H, W, half_w),
        ),
        dim=-1,
    ).reshape(H * W, head_dim // 2)
    return ang_2d.cos().contiguous(), ang_2d.sin().contiguous()


def _apply_2d_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply split-half 2D RoPE to `x: [N, L, H, D]` using `cos, sin: [L, D // 2]`."""
    c = cos.to(dtype=x.dtype)[None, :, None, :]
    s = sin.to(dtype=x.dtype)[None, :, None, :]
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((x1 * c - x2 * s, x1 * s + x2 * c), dim=-1)


class PerFrameEncoder2D(nn.Module):
    """Shared from-scratch 2D convolutional encoder extracting stride-2/4 skips & stride-16 features."""

    def __init__(
        self,
        c2: int = 64,
        c4: int = 128,
        c16: int = 384,
        patch_size: int = 16,
        *,
        dual_prompt_s16: bool = False,
    ) -> None:
        super().__init__()
        self.c16 = int(c16)
        self.patch_size = int(patch_size)
        self.dual_prompt_s16 = bool(dual_prompt_s16)
        self.stem = HighResBoundaryStem(c2=c2, c4=c4)
        c8 = max(c4, c16 // 2)
        self.s8_in = ConvGNAct(c4, c8, k=3, stride=2, padding=1)
        self.s8_blk = ConvNeXtBlock2D(c8, expand=2, kernel_size=5)
        self.s16_in = ConvGNAct(c8, c16, k=3, stride=2, padding=1)
        self.s16_blk1 = ConvNeXtBlock2D(c16, expand=2, kernel_size=5)
        self.s16_blk2 = ConvNeXtBlock2D(c16, expand=2, kernel_size=5)
        # Zero-initialized stride-16 prompt mask encoder injected cleanly at frame t=0
        self.prompt_s16 = nn.Conv2d(1, c16, kernel_size=patch_size, stride=patch_size, bias=False)
        nn.init.zeros_(self.prompt_s16.weight)
        # Optional [max_pool] companion branch so 4x4 tiny targets never dilute 64x!
        if self.dual_prompt_s16:
            self.prompt_s16_max: nn.Conv2d | None = nn.Conv2d(1, c16, kernel_size=1, bias=False)
            nn.init.zeros_(self.prompt_s16_max.weight)
        else:
            self.prompt_s16_max = None

    def forward(
        self, frames_rgb: torch.Tensor, prompt_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return `(f_s2, f_s4, x_dense)` with `x_dense: (B, T, H/16, W/16, c16)`."""
        B, T = frames_rgb.shape[0], frames_rgb.shape[1]
        f_s2, f_s4 = self.stem(frames_rgb, prompt_mask)
        f8 = self.s8_blk(self.s8_in(f_s4))
        f16 = self.s16_blk2(self.s16_blk1(self.s16_in(f8)))  # (B*T, c16, Hp, Wp)
        Hp, Wp = f16.shape[-2], f16.shape[-1]
        x = f16.view(B, T, self.c16, Hp, Wp).permute(0, 1, 3, 4, 2).contiguous()  # (B, T, Hp, Wp, c16)

        pm = prompt_mask.to(dtype=x.dtype)
        pm16 = self.prompt_s16(pm)
        if pm16.shape[-2:] != (Hp, Wp):
            pm16 = F.interpolate(pm16, size=(Hp, Wp), mode="bilinear", align_corners=False)
        if self.prompt_s16_max is not None:
            H, W = pm.shape[-2], pm.shape[-1]
            if H % Hp == 0 and W % Wp == 0:
                pm_max = F.max_pool2d(pm.float(), kernel_size=(H // Hp, W // Wp), stride=(H // Hp, W // Wp))
            else:
                pm_max = F.adaptive_max_pool2d(pm.float(), (Hp, Wp))
            pm16 = pm16 + self.prompt_s16_max(pm_max.to(dtype=x.dtype))
        pm16 = pm16.permute(0, 2, 3, 1).contiguous()  # (B, Hp, Wp, c16)
        t0 = x[:, :1] + pm16.unsqueeze(1)
        x = torch.cat([t0, x[:, 1:]], dim=1) if T > 1 else t0
        return f_s2, f_s4, x


class DeltaTokCrossAttnBlock(nn.Module):
    """DeltaTok-style Pre-RMSNorm Cross-Attention with QK-Norm, 2D RoPE, per-head sigmoid gate & SwiGLU."""

    def __init__(
        self,
        d_model: int,
        *,
        d_ff: int | None = None,
        head_dim: int | None = None,
        eps: float = 1e-6,
        n_layers_for_init: int = 1,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.head_dim = _resolve_2d_rope_head_dim(d_model) if head_dim is None else int(head_dim)
        self.n_heads = self.d_model // self.head_dim
        self.eps = float(eps)
        dff = 2 * self.d_model if d_ff is None else int(d_ff)

        self.q_norm = RMSNorm(self.d_model, eps=eps)
        self.kv_norm = RMSNorm(self.d_model, eps=eps)
        self.q_norm.weight._no_weight_decay = True  # type: ignore[attr-defined]
        self.kv_norm.weight._no_weight_decay = True  # type: ignore[attr-defined]

        self.wq = nn.Linear(self.d_model, self.d_model, bias=False)
        self.wk = nn.Linear(self.d_model, self.d_model, bias=False)
        self.wv = nn.Linear(self.d_model, self.d_model, bias=False)
        self.wo = nn.Linear(self.d_model, self.d_model, bias=False)

        self.qk_q_norm = nn.Parameter(torch.ones(self.head_dim))
        self.qk_k_norm = nn.Parameter(torch.ones(self.head_dim))
        self.qk_q_norm._no_weight_decay = True  # type: ignore[attr-defined]
        self.qk_k_norm._no_weight_decay = True  # type: ignore[attr-defined]

        # Exact DeltaTok per-head sigmoid attention gate (bias=0 -> starts smoothly near 0.5)
        self.attn_gate = nn.Linear(self.d_model, self.n_heads, bias=True)
        self.attn_gate.bias._no_weight_decay = True  # type: ignore[attr-defined]

        self.ffn_norm = RMSNorm(self.d_model, eps=eps)
        self.ffn_norm.weight._no_weight_decay = True  # type: ignore[attr-defined]
        self.mlp = VOSMLP(self.d_model, dff, mlp_type="swiglu")

        # Residual-scaled initialization for stable BF16 + second-order optimizer convergence
        init_std = min(0.02, 1.0 / math.sqrt(float(self.d_model)))
        resid_std = 0.02 / math.sqrt(2.0 * max(1, int(n_layers_for_init)))
        for lin in (self.wq, self.wk, self.wv, self.mlp.w1):
            nn.init.normal_(lin.weight, std=init_std)
        if self.mlp.w3 is not None:
            nn.init.normal_(self.mlp.w3.weight, std=init_std)
        nn.init.normal_(self.wo.weight, std=resid_std)
        nn.init.normal_(self.mlp.w2.weight, std=resid_std)
        nn.init.normal_(self.attn_gate.weight, std=0.02)
        nn.init.zeros_(self.attn_gate.bias)

    def _head_rmsnorm(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        rstd = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + self.eps)
        return (xf * rstd * w.float()).to(dtype=x.dtype)

    def forward(
        self,
        q_in: torch.Tensor,
        kv_in: torch.Tensor,
        *,
        q_rope: tuple[torch.Tensor, torch.Tensor] | None = None,
        kv_rope: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        # q_in: (N, Lq, D), kv_in: (N, Lkv, D)
        N, Lq, D = q_in.shape
        Lkv = kv_in.shape[1]
        qh = self.q_norm(q_in)
        kvh = self.kv_norm(kv_in)

        q = self.wq(qh).view(N, Lq, self.n_heads, self.head_dim)
        k = self.wk(kvh).view(N, Lkv, self.n_heads, self.head_dim)
        v = self.wv(kvh).view(N, Lkv, self.n_heads, self.head_dim)

        q = self._head_rmsnorm(q, self.qk_q_norm)
        k = self._head_rmsnorm(k, self.qk_k_norm)
        if q_rope is not None:
            q = _apply_2d_rope(q, q_rope[0], q_rope[1])
        if kv_rope is not None:
            k = _apply_2d_rope(k, kv_rope[0], kv_rope[1])

        attn_out = F.scaled_dot_product_attention(
            q.transpose(1, 2),
            k.transpose(1, 2),
            v.transpose(1, 2),
            is_causal=False,
        )
        attn_out = attn_out.transpose(1, 2)  # (N, Lq, H, head_dim)
        gate = torch.sigmoid(self.attn_gate(qh)).unsqueeze(-1)  # (N, Lq, H, 1)
        attn_out = (attn_out * gate).reshape(N, Lq, D)

        x_sum, h2 = self.ffn_norm.add_norm(q_in, self.wo(attn_out))
        return x_sum + self.mlp(h2)


class DeltaGridCompressor(nn.Module):
    """Multi-Token 2D Spatial Delta-Grid Compressor (`(B, T, Hp, Wp, c16) -> (B, T, g, g, d_trunk)`)."""

    def __init__(
        self,
        enc_dim: int,
        comp_dim: int,
        trunk_dim: int,
        *,
        grid_size: int = 16,
        fine_grid_size: int = 32,
        n_layers: int = 1,
        use_rope: bool = True,
        gate_dx: bool = False,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.enc_dim = int(enc_dim)
        self.comp_dim = int(comp_dim)
        self.trunk_dim = int(trunk_dim)
        self.grid_size = int(grid_size)
        self.use_rope = bool(use_rope)
        self.gate_dx = bool(gate_dx)
        self.stride = max(1, int(fine_grid_size) // int(grid_size))

        if self.gate_dx:
            # Wide-stride stability gate on ΔX_t (b_Δ = -1.0 -> sigmoid ≈ 0.27 at init per #311)
            self.delta_gate_logit: nn.Parameter | None = nn.Parameter(
                torch.full((1, 1, 1, 1, self.enc_dim), -1.0)
            )
            self.delta_gate_logit._no_weight_decay = True  # type: ignore[attr-defined]
        else:
            self.register_parameter("delta_gate_logit", None)

        self.q_init_conv = nn.Conv2d(
            2 * self.enc_dim, self.comp_dim, kernel_size=self.stride, stride=self.stride, bias=False
        )
        self.q_init_norm = RMSNorm(self.comp_dim, eps=eps)
        self.q_init_norm.weight._no_weight_decay = True  # type: ignore[attr-defined]
        self.z_grid_pos = nn.Parameter(torch.randn(1, self.grid_size * self.grid_size, self.comp_dim) * 0.02)
        self.z_grid_pos._no_weight_decay = True  # type: ignore[attr-defined]

        self.kv_proj = nn.Linear(self.enc_dim, self.comp_dim, bias=False)
        self.xy_embed = nn.Parameter(torch.randn(1, 2, 1, self.comp_dim) * 0.02)
        self.xy_embed._no_weight_decay = True  # type: ignore[attr-defined]

        self.head_dim = _resolve_2d_rope_head_dim(self.comp_dim)
        self.blocks = nn.ModuleList(
            [
                DeltaTokCrossAttnBlock(
                    self.comp_dim,
                    d_ff=2 * self.comp_dim,
                    head_dim=self.head_dim,
                    eps=eps,
                    n_layers_for_init=n_layers,
                )
                for _ in range(int(n_layers))
            ]
        )
        self.out_norm = RMSNorm(self.comp_dim, eps=eps)
        self.out_norm.weight._no_weight_decay = True  # type: ignore[attr-defined]
        self.to_trunk = nn.Linear(self.comp_dim, self.trunk_dim, bias=False)
        nn.init.normal_(self.to_trunk.weight, std=min(0.02, 1.0 / math.sqrt(float(self.comp_dim))))

        self.anchor_frame_emb = nn.Parameter(torch.randn(1, 1, 1, 1, self.trunk_dim) * 0.02)
        self.prop_frame_emb = nn.Parameter(torch.randn(1, 1, 1, 1, self.trunk_dim) * 0.02)
        self.anchor_frame_emb._no_weight_decay = True  # type: ignore[attr-defined]
        self.prop_frame_emb._no_weight_decay = True  # type: ignore[attr-defined]

        self._rope_cache: dict[tuple[int, int, str, int | None], tuple[Any, Any]] = {}

    @torch._dynamo.disable
    def _get_ropes(self, Hp: int, Wp: int, device: torch.device) -> tuple[Any, Any]:
        if not self.use_rope:
            return None, None
        key = (Hp, Wp, device.type, device.index)
        cached = self._rope_cache.get(key)
        if cached is not None:
            return cached
        g = self.grid_size
        sh, sw = float(Hp) / float(g), float(Wp) / float(g)
        q_cos, q_sin = _build_2d_rope_cos_sin(
            (g, g),
            self.head_dim,
            scale_hw=(sh, sw),
            offset_hw=(0.5 * (sh - 1.0), 0.5 * (sw - 1.0)),
            device=device,
        )
        f_cos, f_sin = _build_2d_rope_cos_sin((Hp, Wp), self.head_dim, device=device)
        # Exact shared-coordinate 2D RoPE across X_prev and X_t (DeltaTok cat(rope, rope))
        kv_cos = torch.cat([f_cos, f_cos], dim=0).contiguous()
        kv_sin = torch.cat([f_sin, f_sin], dim=0).contiguous()
        val = ((q_cos, q_sin), (kv_cos, kv_sin))
        self._rope_cache[key] = val
        return val

    def forward(self, x_dense: torch.Tensor) -> torch.Tensor:
        """x_dense: (B, T, Hp, Wp, c16) -> u: (B, T, g, g, d_trunk)."""
        B, T, Hp, Wp, C = x_dense.shape
        g = self.grid_size

        # Vectorized pairwise delta with blank anchor at t=0 (DeltaTok style)
        x_prev = torch.cat([torch.zeros_like(x_dense[:, :1]), x_dense[:, :-1]], dim=1)
        dx = x_dense - x_prev
        if self.delta_gate_logit is not None:
            dx = torch.sigmoid(self.delta_gate_logit.to(dtype=dx.dtype)) * dx

        pair = torch.cat([dx, x_dense], dim=-1).permute(0, 1, 4, 2, 3).reshape(B * T, 2 * C, Hp, Wp)
        target_hw = g * self.stride
        if Hp != target_hw or Wp != target_hw:
            pair = F.interpolate(pair, size=(target_hw, target_hw), mode="bilinear", align_corners=False)
        q = self.q_init_conv(pair).flatten(2).transpose(1, 2).contiguous()  # (B*T, g*g, d_c)
        q = self.q_init_norm(q) + self.z_grid_pos.to(dtype=q.dtype)

        kv_prev = self.kv_proj(x_prev.reshape(B * T, Hp * Wp, C)) + self.xy_embed[:, 0].to(dtype=q.dtype)
        kv_curr = self.kv_proj(x_dense.reshape(B * T, Hp * Wp, C)) + self.xy_embed[:, 1].to(dtype=q.dtype)
        kv = torch.cat([kv_prev, kv_curr], dim=1)  # (B*T, 2*Hp*Wp, d_c)

        q_rope, kv_rope = self._get_ropes(Hp, Wp, x_dense.device)
        for blk in self.blocks:
            q = blk(q, kv, q_rope=q_rope, kv_rope=kv_rope)

        u = self.to_trunk(self.out_norm(q)).view(B, T, g, g, self.trunk_dim)
        u0 = u[:, :1] + self.anchor_frame_emb.to(dtype=u.dtype)
        if T > 1:
            return torch.cat([u0, u[:, 1:] + self.prop_frame_emb.to(dtype=u.dtype)], dim=1)
        return u0


class DeltaStateAccumulator(nn.Module):
    """Temporal delta carry-over across trunk taps: `cumsum` (exact zero-delta identity), `gated`, or `none`."""

    def __init__(
        self,
        d_model: int,
        *,
        mode: Literal["cumsum", "gated", "none"] = "cumsum",
        init_delta_scale: float = 0.1,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.mode = str(mode)
        self.d_model = int(d_model)
        if self.mode not in ("cumsum", "gated", "none"):
            raise ValueError(f"Unsupported delta_carry_mode={mode!r}")

        if self.mode != "none":
            self.delta_scale: nn.Parameter | None = nn.Parameter(
                torch.full((1, 1, 1, 1, self.d_model), float(init_delta_scale))
            )
            self.resid_blend: nn.Parameter | None = nn.Parameter(
                torch.full((1, 1, 1, 1, self.d_model), 0.5)
            )
            self.delta_scale._no_weight_decay = True  # type: ignore[attr-defined]
            self.resid_blend._no_weight_decay = True  # type: ignore[attr-defined]
            self.norm: RMSNorm | None = RMSNorm(self.d_model, eps=eps)
            self.norm.weight._no_weight_decay = True  # type: ignore[attr-defined]
        else:
            self.register_parameter("delta_scale", None)
            self.register_parameter("resid_blend", None)
            self.norm = None

        if self.mode == "gated":
            self.forget_groups = math.gcd(self.d_model, 16)
            self.forget_proj: nn.Linear | None = nn.Linear(self.d_model, self.forget_groups, bias=True)
            nn.init.normal_(self.forget_proj.weight, std=0.01)
            nn.init.constant_(self.forget_proj.bias, 2.0)  # sigmoid(2.0) ~= 0.88 near-identity at step 0
            self.forget_proj.bias._no_weight_decay = True  # type: ignore[attr-defined]
        else:
            self.forget_groups = 0
            self.forget_proj = None

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        if self.mode == "none":
            return h
        assert self.delta_scale is not None and self.resid_blend is not None and self.norm is not None
        B, T, Gh, Gw, D = h.shape
        if T <= 1:
            return self.norm(h) + self.resid_blend.to(dtype=h.dtype) * h

        if self.mode == "cumsum":
            h0 = h[:, :1]
            dh = torch.tanh(self.delta_scale.to(dtype=h.dtype)) * h[:, 1:]
            s = torch.cumsum(torch.cat([h0, dh], dim=1), dim=1)
            return self.norm(s) + self.resid_blend.to(dtype=h.dtype) * h

        # Gated exponential forget-gate carry-over: S_t = f_t * S_{t-1} + tanh(delta_scale) * H_t
        assert self.forget_proj is not None
        h_f = h.float()
        f_gates = torch.sigmoid(self.forget_proj(h[:, 1:]).float())  # (B, T-1, Gh, Gw, n_g)
        i_scale = torch.tanh(self.delta_scale.float())               # (1, 1, 1, 1, D)
        n_g = self.forget_groups
        g_dim = D // n_g
        cur = h_f[:, 0].view(B, Gh, Gw, n_g, g_dim)
        states: list[torch.Tensor] = [h_f[:, 0]]
        for t in range(1, T):
            ft = f_gates[:, t - 1].unsqueeze(-1)
            inc = (i_scale[:, 0] * h_f[:, t]).view(B, Gh, Gw, n_g, g_dim)
            cur = ft * cur + inc
            states.append(cur.reshape(B, Gh, Gw, D))
        s = torch.stack(states, dim=1).to(dtype=h.dtype)
        return self.norm(s) + self.resid_blend.to(dtype=h.dtype) * h


class PromptAnchorTokenizer(nn.Module):
    """High-res stride-4 (`128x128`) FG + local-BG ring prompt anchor tokens with `[cx,cy,bw,bh,log_area]` geometry."""

    def __init__(
        self,
        c4: int,
        trunk_dim: int,
        dec_dim: int | None = None,
        *,
        num_anchors: int = 8,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.c4 = int(c4)
        self.num_anchors = int(num_anchors)
        self.num_fg = max(1, self.num_anchors // 2)
        self.num_bg = max(1, self.num_anchors - self.num_fg)
        self.fg_pool_attn = nn.Conv2d(self.c4, self.num_fg, kernel_size=1, bias=True)
        self.bg_pool_attn = nn.Conv2d(self.c4, self.num_bg, kernel_size=1, bias=True)
        self.geom_mlp = nn.Sequential(
            nn.Linear(5, self.c4, bias=True),
            nn.GELU(),
            nn.Linear(self.c4, self.c4, bias=True),
        )
        self.role_emb = nn.Parameter(torch.randn(1, self.num_anchors, self.c4) * 0.02)
        self.role_emb._no_weight_decay = True  # type: ignore[attr-defined]
        self.norm_in = RMSNorm(self.c4, eps=eps)
        self.norm_in.weight._no_weight_decay = True  # type: ignore[attr-defined]
        self.to_trunk = nn.Linear(self.c4, int(trunk_dim), bias=False)
        nn.init.normal_(self.to_trunk.weight, std=min(0.02, 1.0 / math.sqrt(float(self.c4))))
        if dec_dim is not None and int(dec_dim) > 0:
            self.norm_out: RMSNorm | None = RMSNorm(int(trunk_dim), eps=eps)
            self.norm_out.weight._no_weight_decay = True  # type: ignore[attr-defined]
            self.to_dec: nn.Linear | None = nn.Linear(int(trunk_dim), int(dec_dim), bias=False)
            nn.init.normal_(self.to_dec.weight, std=min(0.02, 1.0 / math.sqrt(float(trunk_dim))))
        else:
            self.norm_out = None
            self.to_dec = None

    @staticmethod
    def _masked_spatial_pool(
        feat: torch.Tensor, logits: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        """feat: `(B, C, H4, W4)`, logits: `(B, K, H4, W4)`, mask: `(B, 1, H4, W4)` -> `(B, K, C)`."""
        B, C, H4, W4 = feat.shape
        K = logits.shape[1]
        m_flat = mask.reshape(B, 1, H4 * W4) > 0.05
        has_any = m_flat.any(dim=-1, keepdim=True)  # (B, 1, 1)
        eff_mask = torch.where(has_any, m_flat, torch.ones_like(m_flat))
        l_flat = logits.float().reshape(B, K, H4 * W4)
        l_masked = torch.where(eff_mask, l_flat, torch.full_like(l_flat, -1e4))
        w = torch.softmax(l_masked, dim=-1)  # (B, K, HW)
        f_flat = feat.float().reshape(B, C, H4 * W4)
        return torch.einsum("bkn,bcn->bkc", w, f_flat).to(dtype=feat.dtype)

    @staticmethod
    def _mask_box_geometry(m_fg: torch.Tensor) -> torch.Tensor:
        """Vectorized `[cx, cy, bw, bh, log_area]` in FP32 from `(B, 1, H4, W4)`."""
        B, _, H4, W4 = m_fg.shape
        dev = m_fg.device
        m = m_fg[:, 0].float()  # (B, H4, W4)
        ys = torch.linspace(-1.0, 1.0, H4, device=dev, dtype=torch.float32).view(1, H4, 1)
        xs = torch.linspace(-1.0, 1.0, W4, device=dev, dtype=torch.float32).view(1, 1, W4)
        mass = m.sum(dim=(1, 2)).clamp_min(1e-4)  # (B,)
        area_frac = mass / float(H4 * W4)
        cy = (m * ys).sum(dim=(1, 2)) / mass
        cx = (m * xs).sum(dim=(1, 2)) / mass
        # Differentiable / exact bounding-box spread via std-scaled extent (zero host sync!)
        sy = torch.sqrt(((m * (ys - cy.view(B, 1, 1)).square()).sum(dim=(1, 2)) / mass).clamp_min(1e-6))
        sx = torch.sqrt(((m * (xs - cx.view(B, 1, 1)).square()).sum(dim=(1, 2)) / mass).clamp_min(1e-6))
        bh = (sy * 2.0).clamp(0.0, 2.0)
        bw = (sx * 2.0).clamp(0.0, 2.0)
        log_area = torch.log(area_frac.clamp_min(1e-5)) * 0.2
        return torch.stack([cx, cy, bw, bh, log_area], dim=-1)  # (B, 5)

    def encode(self, f_s4_t0: torch.Tensor, prompt_mask: torch.Tensor) -> torch.Tensor:
        """Extract `(B, num_anchors, trunk_dim)` from stride-4 frame-0 features & prompt mask."""
        H4, W4 = f_s4_t0.shape[-2], f_s4_t0.shape[-1]
        m_fg, m_bg = _extract_s4_fg_bg_masks(prompt_mask, H4, W4)
        proto_fg = self._masked_spatial_pool(f_s4_t0, self.fg_pool_attn(f_s4_t0), m_fg)
        proto_bg = self._masked_spatial_pool(f_s4_t0, self.bg_pool_attn(f_s4_t0), m_bg)
        geom = self._mask_box_geometry(m_fg).to(dtype=f_s4_t0.dtype)
        geom_emb = self.geom_mlp(geom).unsqueeze(1)  # (B, 1, c4)
        anc = torch.cat([proto_fg + geom_emb, proto_bg], dim=1) + self.role_emb.to(dtype=f_s4_t0.dtype)
        return self.to_trunk(self.norm_in(anc))

    def encode_multiobj(
        self,
        f_s4_t0: torch.Tensor,
        prompt_masks_k: torch.Tensor,
        valid_objects: torch.Tensor,
        id_emb_s4: torch.Tensor,
        e_empty_anc: torch.Tensor,
    ) -> torch.Tensor:
        """Gen 10A (`G10-M1`) multi-object anchor encoder preserving exact `(B, num_anchors, trunk_dim)`!

        Produces `1` rich FG+local-BG+geometry+ID token per valid object slot `s < min(K, num_anchors)`,
        filling unused/padded slots strictly with `e_empty_anc` -> bit-exact `K=1 == padded K=3` parity
        and exact `n_prefix = 4 + 4 = 8` (`L_q=8200 / L_kv=2824` cuDNN FP8 SDPA shapes unchanged!).
        """
        B, C, H4, W4 = f_s4_t0.shape
        K = int(prompt_masks_k.shape[1])
        S = self.num_anchors
        fg_logits_all = self.fg_pool_attn(f_s4_t0)  # (B, num_fg, H4, W4)
        bg_logits_all = self.bg_pool_attn(f_s4_t0)  # (B, num_bg, H4, W4)
        fg_log_mean = fg_logits_all.mean(dim=1, keepdim=True)  # keeps ALL fg_pool_attn channels active in DDP
        bg_log_mean = bg_logits_all.mean(dim=1, keepdim=True)  # keeps ALL bg_pool_attn channels active in DDP

        empty_tok = e_empty_anc.to(dtype=f_s4_t0.dtype).view(1, C).expand(B, C)
        slots: list[torch.Tensor] = []
        for s in range(S):
            if s < K:
                pm_s = prompt_masks_k[:, s : s + 1]
                m_fg_s, m_bg_s = _extract_s4_fg_bg_masks(pm_s, H4, W4)
                p_fg = self._masked_spatial_pool(f_s4_t0, fg_log_mean, m_fg_s).squeeze(1)  # (B, C)
                p_bg = self._masked_spatial_pool(f_s4_t0, bg_log_mean, m_bg_s).squeeze(1)  # (B, C)
                geom_s = self._mask_box_geometry(m_fg_s).to(dtype=f_s4_t0.dtype)
                g_emb = self.geom_mlp(geom_s)  # (B, C)
                obj_tok = (p_fg + 0.25 * p_bg + g_emb + id_emb_s4[:, s].to(dtype=f_s4_t0.dtype))
                v_s = valid_objects[:, s : s + 1].to(device=f_s4_t0.device, dtype=torch.bool)
                tok_s = torch.where(v_s, obj_tok, empty_tok)
            else:
                tok_s = empty_tok
            slots.append(tok_s)
        anc = torch.stack(slots, dim=1) + self.role_emb.to(dtype=f_s4_t0.dtype)  # (B, S, C)
        return self.to_trunk(self.norm_in(anc))

    def project_to_decoder(self, anc_trunk: torch.Tensor) -> torch.Tensor:
        if self.norm_out is None or self.to_dec is None:
            raise RuntimeError("PromptAnchorTokenizer was initialized with dec_dim=None")
        return self.to_dec(self.norm_out(anc_trunk))


class GatedDeltaCarryOver(nn.Module):
    """#311 v1.5 Convex Gated Carry-Over at `d_dec=320`: `S_t = (1-α_t)S_{t-1} + α_t ũ_t`, `Z_t = S_t + β ũ_t`."""

    def __init__(self, dim: int, *, init_gate_bias: float = -1.5, eps: float = 1e-6) -> None:
        super().__init__()
        self.dim = int(dim)
        self.val_norm = RMSNorm(self.dim, eps=eps)
        self.val_norm.weight._no_weight_decay = True  # type: ignore[attr-defined]
        self.gate_proj = nn.Linear(2 * self.dim, self.dim, bias=True)
        nn.init.normal_(self.gate_proj.weight, std=0.01)
        nn.init.constant_(self.gate_proj.bias, float(init_gate_bias))
        self.gate_proj.bias._no_weight_decay = True  # type: ignore[attr-defined]
        self.resid_blend = nn.Parameter(torch.full((1, 1, 1, 1, self.dim), 0.5))
        self.resid_blend._no_weight_decay = True  # type: ignore[attr-defined]

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        """u: `(B, T, Gh, Gw, D)` -> strictly convex bounded carry-over `(B, T, Gh, Gw, D)`."""
        T = u.shape[1]
        u_tilde = self.val_norm(u)
        if T <= 1:
            return u_tilde + self.resid_blend.to(dtype=u.dtype) * u_tilde
        du = u[:, 1:] - u[:, :-1]
        alpha = torch.sigmoid(self.gate_proj(torch.cat([u[:, 1:], du], dim=-1)).float())
        u_f = u_tilde.float()
        cur = u_f[:, 0]
        states: list[torch.Tensor] = [cur]
        for t in range(1, T):
            a_t = alpha[:, t - 1]
            cur = (1.0 - a_t) * cur + a_t * u_f[:, t]
            states.append(cur)
        s = torch.stack(states, dim=1).to(dtype=u.dtype)
        return s + self.resid_blend.to(dtype=u.dtype) * u_tilde


class DeltaGridDecoder(nn.Module):
    """DeltaTok-style Grid-to-Dense Cross-Attention Decoder + High-Res Boundary-Skip / 4x ConvexUp."""

    def __init__(
        self,
        trunk_dim: int,
        enc_dim: int,
        *,
        n_taps: int = 4,
        dec_dim: int = 320,
        n_dec_layers: int = 1,
        c2: int = 64,
        c4: int = 128,
        patch_size: int = 16,
        use_rope: bool = True,
        carry_mode: str = "cumsum",
        use_dual_path_s4: bool = False,
        use_convex_upsample: bool = False,
        use_s2_convex_up: bool = False,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.dec_dim = int(dec_dim)
        self.enc_dim = int(enc_dim)
        self.patch_size = int(patch_size)
        self.use_rope = bool(use_rope)
        self.carry_mode = str(carry_mode)
        self.use_dual_path_s4 = bool(use_dual_path_s4)
        self.use_convex_upsample = bool(use_convex_upsample)
        self.use_s2_convex_up = bool(use_s2_convex_up) and not self.use_convex_upsample

        self.tap_projs = nn.ModuleList([nn.Linear(trunk_dim, self.dec_dim, bias=False) for _ in range(n_taps)])
        if self.carry_mode == "gated_v15":
            self.tap_carries: nn.ModuleList | None = nn.ModuleList(
                [GatedDeltaCarryOver(self.dec_dim, eps=eps) for _ in range(n_taps)]
            )
        else:
            self.tap_carries = None
        self.tap_fuse = nn.Sequential(
            ConvGNAct(self.dec_dim * n_taps, self.dec_dim, k=1, stride=1, padding=0),
            ConvNeXtBlock2D(self.dec_dim, expand=2),
        )

        # Presence / occlusion head + deep-supervision auxiliary heads at g×g
        self.occ_head = nn.Sequential(
            nn.Linear(self.dec_dim * 2, self.dec_dim // 2, bias=True),
            nn.GELU(),
            nn.Linear(self.dec_dim // 2, 1, bias=True),
        )
        self.aux_heads = nn.ModuleList([nn.Conv2d(self.dec_dim, 1, kernel_size=1, bias=True) for _ in range(2)])

        # Grid-to-Dense cross-attention (`32×32` dense queries attending to `g×g` [+ anchors] latent tokens)
        self.dense_q_proj = nn.Conv2d(self.enc_dim + self.dec_dim, self.dec_dim, kernel_size=1, bias=False)
        self.head_dim = _resolve_2d_rope_head_dim(self.dec_dim)
        self.dec_blocks = nn.ModuleList(
            [
                DeltaTokCrossAttnBlock(
                    self.dec_dim,
                    d_ff=2 * self.dec_dim,
                    head_dim=self.head_dim,
                    eps=eps,
                    n_layers_for_init=n_dec_layers,
                )
                for _ in range(int(n_dec_layers))
            ]
        )
        self.dec_out_norm = RMSNorm(self.dec_dim, eps=eps)
        self.dec_out_norm.weight._no_weight_decay = True  # type: ignore[attr-defined]

        # High-Res Boundary-Skip SimpleFPN (32 -> 64 -> 128 (+s4) -> 4x ConvexUp OR 256 (+s2) -> full)
        self.up16_8 = nn.Sequential(
            ConvGNAct(self.dec_dim, self.dec_dim, k=3, stride=1, padding=1),
            ConvNeXtBlock2D(self.dec_dim, expand=2),
        )
        self.s4_prompt_skip: DualPathS4PromptSkip | None = (
            DualPathS4PromptSkip(c4=c4) if self.use_dual_path_s4 else None
        )
        d4 = min(128, max(64, self.dec_dim // 2))
        self.fuse_s4 = nn.Sequential(
            ConvGNAct(self.dec_dim + c4, d4, k=3, stride=1, padding=1),
            ConvNeXtBlock2D(d4, expand=2),
        )
        if self.use_convex_upsample:
            self.convex_up: LearnedConvexUpsample4x | None = LearnedConvexUpsample4x(d4=d4, c2=c2, scale=4)
            self.fuse_s2: nn.Sequential | None = None
            self.s2_convex_up: HybridS2ConvexUpsample2x | None = None
            self.mask_head: nn.Conv2d | None = None
        else:
            self.convex_up = None
            d2 = min(64, max(32, self.dec_dim // 4))
            self.fuse_s2 = nn.Sequential(
                ConvGNAct(d4 + c2, d2, k=3, stride=1, padding=1),
                ConvNeXtBlock2D(d2, expand=2),
            )
            if self.use_s2_convex_up:
                self.s2_convex_up = HybridS2ConvexUpsample2x(d2=d2, scale=2)
                self.mask_head = None
            else:
                self.s2_convex_up = None
                self.mask_head = nn.Conv2d(d2, 1, kernel_size=1, bias=True)
        self._rope_cache: dict[tuple[int, int, int, int, int, str, int | None], tuple[Any, Any]] = {}

    @torch._dynamo.disable
    def _get_ropes(
        self, Hp: int, Wp: int, Gh: int, Gw: int, n_extra_kv: int, device: torch.device
    ) -> tuple[Any, Any]:
        if not self.use_rope:
            return None, None
        key = (Hp, Wp, Gh, Gw, n_extra_kv, device.type, device.index)
        cached = self._rope_cache.get(key)
        if cached is not None:
            return cached
        sh, sw = float(Hp) / float(Gh), float(Wp) / float(Gw)
        q_rope = _build_2d_rope_cos_sin((Hp, Wp), self.head_dim, device=device)
        kv_cos, kv_sin = _build_2d_rope_cos_sin(
            (Gh, Gw),
            self.head_dim,
            scale_hw=(sh, sw),
            offset_hw=(0.5 * (sh - 1.0), 0.5 * (sw - 1.0)),
            device=device,
        )
        if n_extra_kv > 0:
            # Leave appended prompt anchor keys strictly unrotated (cos=1, sin=0)
            ones = torch.ones((n_extra_kv, self.head_dim // 2), device=device, dtype=torch.float32)
            zeros = torch.zeros((n_extra_kv, self.head_dim // 2), device=device, dtype=torch.float32)
            kv_cos = torch.cat([kv_cos, ones], dim=0).contiguous()
            kv_sin = torch.cat([kv_sin, zeros], dim=0).contiguous()
        val = (q_rope, (kv_cos, kv_sin))
        self._rope_cache[key] = val
        return val

    def forward(
        self,
        taps: Sequence[torch.Tensor],
        x_dense: torch.Tensor,
        f_s2: torch.Tensor,
        f_s4: torch.Tensor,
        out_hw: tuple[int, int],
        *,
        prompt_mask: torch.Tensor | None = None,
        anchor_tokens: torch.Tensor | None = None,
        return_aux: bool = False,
    ) -> dict[str, Any]:
        B, T, Gh, Gw, _ = taps[-1].shape
        Hp, Wp = x_dense.shape[2], x_dense.shape[3]

        proj_maps: list[torch.Tensor] = []
        for idx, (proj, t) in enumerate(zip(self.tap_projs, taps)):
            u_dec = proj(t)  # (B, T, Gh, Gw, dec_dim)
            if self.tap_carries is not None:
                u_dec = self.tap_carries[idx](u_dec)
            proj_maps.append(u_dec.permute(0, 1, 4, 2, 3).reshape(B * T, self.dec_dim, Gh, Gw))
        z_fused = self.tap_fuse(torch.cat(proj_maps, dim=1))  # (B*T, dec_dim, Gh, Gw)

        gap = z_fused.mean(dim=(-2, -1))
        gmp = z_fused.amax(dim=(-2, -1))
        occ_logits = self.occ_head(torch.cat([gap, gmp], dim=-1)).view(B, T, 1)

        # DeltaTok-style Grid-to-Dense Cross-Attention (+ unrotated high-res FG/BG prompt anchor keys!)
        z_up = F.interpolate(z_fused, size=(Hp, Wp), mode="bilinear", align_corners=False)
        x_bchw = x_dense.permute(0, 1, 4, 2, 3).reshape(B * T, self.enc_dim, Hp, Wp)
        q_dense = self.dense_q_proj(torch.cat([x_bchw, z_up], dim=1)).flatten(2).transpose(1, 2).contiguous()
        kv_grid = z_fused.flatten(2).transpose(1, 2).contiguous()
        n_anc = 0
        if anchor_tokens is not None:
            n_anc = anchor_tokens.shape[1]
            anc_exp = anchor_tokens.unsqueeze(1).expand(B, T, n_anc, self.dec_dim).reshape(B * T, n_anc, self.dec_dim)
            kv_grid = torch.cat([kv_grid, anc_exp.to(dtype=kv_grid.dtype)], dim=1)
        q_rope, kv_rope = self._get_ropes(Hp, Wp, Gh, Gw, n_anc, z_fused.device)
        for blk in self.dec_blocks:
            q_dense = blk(q_dense, kv_grid, q_rope=q_rope, kv_rope=kv_rope)
        f16 = self.dec_out_norm(q_dense).transpose(1, 2).reshape(B * T, self.dec_dim, Hp, Wp)

        if self.patch_size >= 16:
            f8 = self.up16_8(F.interpolate(f16, scale_factor=2.0, mode="bilinear", align_corners=False))
        else:
            f8 = self.up16_8(f16)
        if self.s4_prompt_skip is not None and prompt_mask is not None:
            f_s4 = self.s4_prompt_skip(f_s4, prompt_mask, B, T)
        f4 = self.fuse_s4(
            torch.cat([F.interpolate(f8, size=f_s4.shape[-2:], mode="bilinear", align_corners=False), f_s4], dim=1)
        )
        if self.convex_up is not None:
            logits_full = self.convex_up(f4, f_s2, out_hw)
        else:
            assert self.fuse_s2 is not None
            f2 = self.fuse_s2(
                torch.cat([F.interpolate(f4, size=f_s2.shape[-2:], mode="bilinear", align_corners=False), f_s2], dim=1)
            )
            if self.s2_convex_up is not None:
                logits_full = self.s2_convex_up(f2, out_hw)
            else:
                assert self.mask_head is not None
                logits_full = F.interpolate(self.mask_head(f2), size=out_hw, mode="bilinear", align_corners=False)
        out: dict[str, Any] = {
            "mask_logits": logits_full.view(B, T, 1, out_hw[0], out_hw[1]),
            "occ_logits": occ_logits,
        }
        if return_aux:
            aux_list: list[torch.Tensor] = []
            for ah, pm in zip(self.aux_heads, proj_maps[1:3]):
                aux_list.append(ah(pm).view(B, T, 1, Gh, Gw))
            out["aux_mask_logits"] = aux_list
        return out


class DeltaGridHyena(BaseVOSModel):
    """Family 5: Multi-Token 2D Spatial Delta-Grid Hybrid VOS (~400M, 2.4×–3.2× faster than IsoHyena)."""

    def __init__(self, config: VOSModelConfig) -> None:
        super().__init__()
        self.config = config
        assert len(config.layer_pattern) == config.n_layers
        g = int(config.delta_grid_size)
        hp = config.img_size // config.patch_size
        l_cache = (max(2, config.t_len), max(2, g), max(2, g))

        self.enc2d = PerFrameEncoder2D(
            c2=config.stem_c2,
            c4=config.stem_c4,
            c16=config.delta_enc_dim,
            patch_size=config.patch_size,
            dual_prompt_s16=config.delta_dual_prompt_s16,
        )
        self.compressor = DeltaGridCompressor(
            enc_dim=config.delta_enc_dim,
            comp_dim=config.delta_comp_dim,
            trunk_dim=config.d_model,
            grid_size=g,
            fine_grid_size=hp,
            n_layers=config.delta_comp_layers,
            use_rope=config.delta_use_rope,
            gate_dx=config.delta_gate_dx,
            eps=config.rms_norm_eps,
        )

        if config.delta_num_anchors > 0:
            if "A" not in config.layer_pattern:
                raise ValueError("delta_num_anchors > 0 requires at least one 'A' (FlashAttention3D) block")
            if config.causal_temporal:
                raise ValueError("Shared prompt anchor tokens are incompatible with causal_temporal=True")
            self.anchor_tok: PromptAnchorTokenizer | None = PromptAnchorTokenizer(
                c4=config.stem_c4,
                trunk_dim=config.d_model,
                dec_dim=config.delta_dec_dim,
                num_anchors=config.delta_num_anchors,
                eps=config.rms_norm_eps,
            )
        else:
            self.anchor_tok = None

        if config.num_registers > 0:
            if "A" not in config.layer_pattern:
                raise ValueError("num_registers > 0 requires at least one 'A' (FlashAttention3D) block")
            if config.causal_temporal:
                raise ValueError("Shared register tokens are incompatible with causal_temporal=True")
            self.registers: nn.Parameter | None = nn.Parameter(
                torch.randn(1, int(config.num_registers), config.d_model) * 0.02
            )
            self.registers._no_weight_decay = True  # type: ignore[attr-defined]
        else:
            self.register_parameter("registers", None)

        trunk_film: Literal["none", "patch_mean", "prompt_fg"] = (
            "prompt_fg" if config.film_mode == "auto" else config.film_mode
        )
        L_dg = max(1, config.n_layers - 1)
        self.blocks = nn.ModuleList(
            [
                VOSHybridBlock(
                    d_model=config.d_model,
                    d_ff=config.d_ff,
                    kind=kind,  # type: ignore[arg-type]
                    l_cache=l_cache,
                    mlp_type=config.mlp_type,
                    head_dim=config.head_dim,
                    qk_norm=config.qk_norm,
                    use_3d_rope=config.use_3d_rope,
                    temporal_rope=config.temporal_rope,
                    rope_mode=config.rope_mode,
                    fov_norm_rope=config.fov_norm_rope,
                    kernel_hidden_dim=config.kernel_hidden_dim,
                    kernel_num_layers=config.kernel_num_layers,
                    num_blocks=config.num_blocks,
                    film_mode=trunk_film,
                    film_hidden_dim=config.film_hidden_dim,
                    film_weight_decay=config.film_weight_decay,
                    causal_temporal=config.causal_temporal,
                    spatial_temporal_mode=config.spatial_temporal_mode,
                    kernel_groups=config.kernel_groups,
                    short_conv_mode=config.short_conv_mode,
                    out_linear_lr_scale=config.out_linear_lr_scale,
                    drop_path=config.drop_path_rate * (float(bi) / float(L_dg)),
                    rms_norm_eps=config.rms_norm_eps,
                    hyena_backend=config.hyena_backend,
                )
                for bi, kind in enumerate(config.layer_pattern)
            ]
        )
        self.norm_f = RMSNorm(config.d_model, eps=config.rms_norm_eps)
        self.norm_f.weight._no_weight_decay = True  # type: ignore[attr-defined]

        L = config.n_layers
        self.tap_indices = sorted(
            {
                max(0, L // 4 - 1),
                max(0, L // 2 - 1),
                max(0, (3 * L) // 4 - 1),
                L - 1,
            }
        )
        trunk_carry_mode: Literal["cumsum", "gated", "none"] = (
            "none" if config.delta_carry_mode == "gated_v15" else config.delta_carry_mode  # type: ignore[assignment]
        )
        self.accumulators = nn.ModuleList(
            [
                DeltaStateAccumulator(
                    config.d_model,
                    mode=trunk_carry_mode,
                    init_delta_scale=0.1,
                    eps=config.rms_norm_eps,
                )
                for _ in range(len(self.tap_indices))
            ]
        )
        self.decoder = DeltaGridDecoder(
            trunk_dim=config.d_model,
            enc_dim=config.delta_enc_dim,
            n_taps=len(self.tap_indices),
            dec_dim=config.delta_dec_dim,
            n_dec_layers=config.delta_dec_layers,
            c2=config.stem_c2,
            c4=config.stem_c4,
            patch_size=config.patch_size,
            use_rope=config.delta_use_rope,
            carry_mode=config.delta_carry_mode,
            use_dual_path_s4=config.use_dual_path_s4,
            use_convex_upsample=config.use_convex_upsample,
            use_s2_convex_up=config.use_s2_convex_up,
            eps=config.rms_norm_eps,
        )

        for blk in self.blocks:
            _init_vos_block_weights(blk, config.d_model, config.n_layers)

    def compile_blocks(self, mode: str = "default") -> None:
        for i in range(len(self.blocks)):
            self.blocks[i] = torch.compile(self.blocks[i], mode=mode)

    def iter_matrix_blocks(self) -> list[tuple[int, str, nn.Module]]:
        return [(i, f"blocks.{i}", getattr(b, "_orig_mod", b)) for i, b in enumerate(self.blocks)]

    def forward(
        self,
        frames_rgb: torch.Tensor,
        prompt_mask: torch.Tensor,
        *,
        return_aux: bool = False,
    ) -> dict[str, Any]:
        B, T = frames_rgb.shape[0], frames_rgb.shape[1]
        H, W = frames_rgb.shape[-2], frames_rgb.shape[-1]
        f_s2, f_s4, x_dense = self.enc2d(frames_rgb, prompt_mask)
        u = self.compressor(x_dense)  # (B, T, g, g, d_model)

        # Build unrotated prefix tokens: [Prompt Anchors (M_anc), Registers (R)]
        prefix_parts: list[torch.Tensor] = []
        n_anc = 0
        if self.anchor_tok is not None:
            f_s4_t0 = f_s4.view(B, T, f_s4.shape[1], f_s4.shape[2], f_s4.shape[3])[:, 0]
            anc = self.anchor_tok.encode(f_s4_t0, prompt_mask).to(dtype=u.dtype)
            n_anc = anc.shape[1]
            prefix_parts.append(anc)
        if self.registers is not None:
            prefix_parts.append(self.registers.expand(B, -1, -1).to(dtype=u.dtype))
        prefix: torch.Tensor | None = torch.cat(prefix_parts, dim=1) if prefix_parts else None

        taps: list[torch.Tensor] = []
        tap_set = set(self.tap_indices)
        acc_idx = 0
        for idx, blk in enumerate(self.blocks):
            if prefix is None:
                if self.config.grad_checkpoint and self.training:
                    u = grad_ckpt(
                        lambda t_in, pm_in, b=blk: b(t_in, prompt_mask=pm_in),
                        u,
                        prompt_mask,
                        use_reentrant=False,
                    )
                else:
                    u = blk(u, prompt_mask=prompt_mask)
            else:
                if self.config.grad_checkpoint and self.training:
                    u, prefix = grad_ckpt(
                        lambda t_in, r_in, pm_in, b=blk: b(t_in, prompt_mask=pm_in, registers=r_in),
                        u,
                        prefix,
                        prompt_mask,
                        use_reentrant=False,
                    )
                else:
                    u, prefix = blk(u, prompt_mask=prompt_mask, registers=prefix)
            if idx in tap_set:
                raw_tap = self.norm_f(u) if idx == len(self.blocks) - 1 else u
                taps.append(self.accumulators[acc_idx](raw_tap))
                acc_idx += 1

        anc_dec: torch.Tensor | None = None
        if self.anchor_tok is not None and prefix is not None and n_anc > 0:
            anc_dec = self.anchor_tok.project_to_decoder(prefix[:, :n_anc])

        return self.decoder(
            taps,
            x_dense,
            f_s2,
            f_s4,
            (H, W),
            prompt_mask=prompt_mask,
            anchor_tokens=anc_dec,
            return_aux=return_aux,
        )

    def estimate_fwd_flops(self, t_len: int, height: int, width: int) -> float:
        p = self.config.patch_size
        hw_fine = float((height // p) * (width // p))
        g = float(self.config.delta_grid_size)
        hw_grid = g * g
        n_tok = float(t_len) * hw_grid
        n_reg = float(self.config.num_registers)
        d = float(self.config.d_model)
        dff = float(self.config.d_ff)
        mlp_mul = 3.0 if self.config.mlp_type == "swiglu" else 2.0
        n_h = sum(1 for k in self.config.layer_pattern if k == "H")
        n_a = sum(1 for k in self.config.layer_pattern if k == "A")
        mat_per_blk = 4.0 * d * d + mlp_mul * d * dff
        fwd_lin = 2.0 * n_h * mat_per_blk * n_tok + 2.0 * n_a * mat_per_blk * (n_tok + n_reg)
        fwd_fa = 4.0 * n_a * ((n_tok + n_reg) ** 2) * d
        if self.config.spatial_temporal_mode.startswith("2d_plus_1d"):
            m_pad = 4.0 * hw_grid
            fwd_h = n_h * (
                t_len * 10.0 * m_pad * math.log2(max(m_pad, 2.0)) * d
                + 2.0 * hw_grid * (t_len * (2 * t_len - 1)) * d
            )
        else:
            m_pad = 8.0 * n_tok
            fwd_h = n_h * (10.0 * m_pad * math.log2(max(m_pad, 2.0)) * d)

        # Compressor + Decoder cross-attention FLOPs
        dc = float(self.config.delta_comp_dim)
        comp_f = float(t_len * self.config.delta_comp_layers) * (
            2.0 * (2.0 * hw_grid + 4.0 * hw_fine) * dc * dc
            + 4.0 * hw_grid * (2.0 * hw_fine) * dc
            + 2.0 * hw_grid * (6.0 * dc * dc)
        )
        dd = float(self.config.delta_dec_dim)
        dec_f = float(t_len * self.config.delta_dec_layers) * (
            2.0 * (2.0 * hw_fine + 2.0 * hw_grid) * dd * dd
            + 4.0 * hw_fine * hw_grid * dd
            + 2.0 * hw_fine * (6.0 * dd * dd)
        )
        return fwd_lin + fwd_fa + fwd_h + comp_f + dec_f


# =============================================================================
# Gen 4 Shared Primitives: Cross-Scale Bridge & Batched Parallel Gated Carry
# =============================================================================


class BidirectionalCrossScaleBridge(nn.Module):
    """Couples High-Res (`64x64`/`32x32`, `d_hi=512`) <-> Semantic (`16x16`, `d_lo=1792/2048`) at <1.2% FLOPs.

    Both `w_bu` (`d_hi -> d_lo`) and `w_td` (`d_lo -> d_hi`) are promoted to Tier-1 `matrix_params`!
    """

    def __init__(self, d_hi: int, d_lo: int, scale_ratio: int = 4, eps: float = 1e-6) -> None:
        super().__init__()
        self.d_hi = int(d_hi)
        self.d_lo = int(d_lo)
        self.scale_ratio = int(scale_ratio)

        # Bottom-Up (hi -> lo): depthwise strided pool -> RMSNorm -> Linear(d_hi -> d_lo) [Tier-1 Matrix]
        self.dw_pool = nn.Conv2d(
            self.d_hi, self.d_hi, kernel_size=self.scale_ratio, stride=self.scale_ratio, groups=self.d_hi, bias=False
        )
        nn.init.constant_(self.dw_pool.weight, 1.0 / float(self.scale_ratio * self.scale_ratio))
        self.dw_pool.weight._no_weight_decay = True  # type: ignore[attr-defined]
        self.norm_bu = RMSNorm(self.d_hi, eps=eps)
        self.norm_bu.weight._no_weight_decay = True  # type: ignore[attr-defined]
        self.w_bu = nn.Linear(self.d_hi, self.d_lo, bias=False)
        nn.init.normal_(self.w_bu.weight, std=min(0.02, 1.0 / math.sqrt(float(self.d_hi))))
        self.gate_bu = nn.Parameter(torch.zeros(1, 1, 1, 1, self.d_lo))
        self.gate_bu._no_weight_decay = True  # type: ignore[attr-defined]

        # Top-Down (lo -> hi): RMSNorm -> Linear(d_lo -> d_hi) [Tier-1 Matrix] -> bilinear upsample -> gated fuse
        self.norm_td = RMSNorm(self.d_lo, eps=eps)
        self.norm_td.weight._no_weight_decay = True  # type: ignore[attr-defined]
        self.w_td = nn.Linear(self.d_lo, self.d_hi, bias=False)
        nn.init.normal_(self.w_td.weight, std=min(0.02, 1.0 / math.sqrt(float(self.d_lo))))
        self.gate_td = nn.Parameter(torch.zeros(1, 1, 1, 1, self.d_hi))
        self.gate_td._no_weight_decay = True  # type: ignore[attr-defined]

    def forward(self, x_hi: torch.Tensor, x_lo: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """x_hi: `(B, T, Hh, Wh, d_hi)`, x_lo: `(B, T, Hl, Wl, d_lo)` -> updated `(x_hi, x_lo)`."""
        B, T, Hh, Wh, Ch = x_hi.shape
        Hl, Wl = x_lo.shape[2], x_lo.shape[3]

        # Bottom-Up: pool first, then linear at coarse grid
        hi_bchw = x_hi.permute(0, 1, 4, 2, 3).reshape(B * T, Ch, Hh, Wh)
        pooled = self.dw_pool(hi_bchw)
        if pooled.shape[-2:] != (Hl, Wl):
            pooled = F.interpolate(pooled, size=(Hl, Wl), mode="area")
        pooled_5d = pooled.view(B, T, Ch, Hl, Wl).permute(0, 1, 3, 4, 2).contiguous()
        bu_delta = self.w_bu(self.norm_bu(pooled_5d))
        x_lo_out = x_lo + torch.tanh(self.gate_bu.to(dtype=x_lo.dtype)) * bu_delta

        # Top-Down: linear at coarse grid first, then bilinear upsample to Hh x Wh
        td_lo = self.w_td(self.norm_td(x_lo))  # (B, T, Hl, Wl, d_hi)
        td_bchw = td_lo.permute(0, 1, 4, 2, 3).reshape(B * T, Ch, Hl, Wl)
        td_up = F.interpolate(td_bchw, size=(Hh, Wh), mode="bilinear", align_corners=False)
        td_5d = td_up.view(B, T, Ch, Hh, Wh).permute(0, 1, 3, 4, 2).contiguous()
        x_hi_out = x_hi + torch.tanh(self.gate_td.to(dtype=x_hi.dtype)) * td_5d
        return x_hi_out, x_lo_out


class BatchedParallelGatedCarry(nn.Module):
    """Zero-Python-loop vectorized convex gated carry-over across all `K` taps simultaneously.

    Exact mathematical equivalence to `K` independent `GatedDeltaCarryOver(dim_per_tap)` modules:
      `S_0 = u_tilde_0`, `S_t = (1 - a_t) * S_{t-1} + a_t * u_tilde_t`, `Z_t = S_t + beta * u_tilde_t`
    computed in FP32 via exact zero-overflow lower-triangular log-space decay matrices (`exp(C_t - C_s) <= 1`),
    chunked at `chunk_t=16` so arbitrary clip lengths `T` stay both O(1)-overflow-free and O(T) memory!
    """

    def __init__(
        self,
        dim_per_tap: int,
        n_taps: int = 4,
        *,
        init_gate_bias: float = -1.5,
        eps: float = 1e-6,
        chunk_t: int = 16,
    ) -> None:
        super().__init__()
        self.dim_per_tap = int(dim_per_tap)
        self.n_taps = int(n_taps)
        self.eps = float(eps)
        self.chunk_t = int(chunk_t)

        self.val_norm_w = nn.Parameter(torch.ones(1, 1, 1, 1, self.n_taps, self.dim_per_tap))
        self.val_norm_w._no_weight_decay = True  # type: ignore[attr-defined]

        # Batched per-tap gate projections `(K, 2*D, D)` executed in ONE strided cuBLAS bmm
        self.gate_weight = nn.Parameter(torch.empty(self.n_taps, 2 * self.dim_per_tap, self.dim_per_tap))
        nn.init.normal_(self.gate_weight, std=0.01)
        self.gate_bias = nn.Parameter(torch.full((self.n_taps, 1, self.dim_per_tap), float(init_gate_bias)))
        self.gate_bias._no_weight_decay = True  # type: ignore[attr-defined]

        self.resid_blend = nn.Parameter(torch.full((1, 1, 1, 1, self.n_taps, self.dim_per_tap), 0.5))
        self.resid_blend._no_weight_decay = True  # type: ignore[attr-defined]

    @staticmethod
    def _scan_chunk(log_d: torch.Tensor, inc: torch.Tensor) -> torch.Tensor:
        """Exact zero-overflow FP32 parallel prefix scan for `log_d, inc: (B, L, C_flat)` (`log_d <= 0`)."""
        B, L, C = log_d.shape
        if L == 1:
            return inc
        cum = torch.cumsum(log_d, dim=1)  # (B, L, C), <= 0
        # For s <= t: cum[t] - cum[s] = sum_{j=s+1}^t log(1 - a_j) <= 0 -> exp(...) in (0, 1]!
        tril = torch.ones((L, L), device=log_d.device, dtype=torch.bool).tril()
        diff = (cum.unsqueeze(2) - cum.unsqueeze(1)).clamp(max=0.0)  # (B, L, L, C)
        w = torch.where(tril.view(1, L, L, 1), torch.exp(diff), torch.zeros((), device=log_d.device, dtype=torch.float32))
        return torch.einsum("btsc,bsc->btc", w, inc)

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        """Accept `(B, T, Gh, Gw, K, D)` or `(B, T, Gh, Gw, K*D)` and return exact same shape."""
        was_5d = u.ndim == 5
        if was_5d:
            B, T, Gh, Gw, CD = u.shape
            u6 = u.view(B, T, Gh, Gw, self.n_taps, self.dim_per_tap)
        else:
            B, T, Gh, Gw, K, D = u.shape
            if K != self.n_taps or D != self.dim_per_tap:
                raise ValueError(f"Expected (..., {self.n_taps}, {self.dim_per_tap}), got {tuple(u.shape)}")
            u6 = u

        u_f = u6.float()
        rstd = torch.rsqrt(u_f.square().mean(dim=-1, keepdim=True) + self.eps)
        u_tilde_f = u_f * rstd * self.val_norm_w.float()
        u_tilde = u_tilde_f.to(dtype=u6.dtype)

        if T <= 1:
            out6 = u_tilde + self.resid_blend.to(dtype=u6.dtype) * u_tilde
            return out6.reshape(B, T, Gh, Gw, self.n_taps * self.dim_per_tap) if was_5d else out6

        du = u6[:, 1:] - u6[:, :-1]
        gate_in = torch.cat([u6[:, 1:], du], dim=-1)  # (B, T-1, Gh, Gw, K, 2D)
        K, D = self.n_taps, self.dim_per_tap
        n_tok = B * (T - 1) * Gh * Gw
        g_bmm_in = gate_in.permute(4, 0, 1, 2, 3, 5).reshape(K, n_tok, 2 * D)
        g_out = torch.bmm(g_bmm_in, self.gate_weight.to(dtype=g_bmm_in.dtype)) + self.gate_bias.to(dtype=g_bmm_in.dtype)
        g_f = g_out.view(K, B, T - 1, Gh, Gw, D).permute(1, 2, 3, 4, 0, 5).float()

        alpha_f = torch.sigmoid(g_f)
        log_1ma = F.logsigmoid(-g_f)  # strictly <= 0
        zeros_t0 = torch.zeros((B, 1, Gh, Gw, K, D), device=u6.device, dtype=torch.float32)
        log_decay = torch.cat([zeros_t0, log_1ma], dim=1)
        inc = torch.cat([u_tilde_f[:, :1], alpha_f * u_tilde_f[:, 1:]], dim=1)

        c_flat = Gh * Gw * K * D
        log_d_flat = log_decay.reshape(B, T, c_flat)
        inc_flat = inc.reshape(B, T, c_flat)

        if T <= self.chunk_t:
            s_flat = self._scan_chunk(log_d_flat, inc_flat)
        else:
            chunks: list[torch.Tensor] = []
            prev_s: torch.Tensor | None = None
            for start in range(0, T, self.chunk_t):
                end = min(T, start + self.chunk_t)
                ld_c = log_d_flat[:, start:end]
                inc_c = inc_flat[:, start:end]
                if prev_s is not None:
                    # Absorb previous chunk carry cleanly into chunk slot 0
                    first_inc = inc_c[:, :1] + torch.exp(ld_c[:, :1]) * prev_s.unsqueeze(1)
                    inc_c = torch.cat([first_inc, inc_c[:, 1:]], dim=1) if (end - start) > 1 else first_inc
                    z0 = torch.zeros_like(ld_c[:, :1])
                    ld_c = torch.cat([z0, ld_c[:, 1:]], dim=1) if (end - start) > 1 else z0
                s_c = self._scan_chunk(ld_c, inc_c)
                prev_s = s_c[:, -1]
                chunks.append(s_c)
            s_flat = torch.cat(chunks, dim=1)

        s = s_flat.view(B, T, Gh, Gw, K, D).to(dtype=u6.dtype)
        out6 = s + self.resid_blend.to(dtype=u6.dtype) * u_tilde
        return out6.reshape(B, T, Gh, Gw, K * D) if was_5d else out6


# =============================================================================
# Family 6 — HymbaVOS-Parallel (Parallel HyenaND-2D1D || FlashAttention3D + CLA-2 + Value Resid)
# =============================================================================


class HymbaVOSBlock(nn.Module):
    """Parallel HyenaND-2D1D (`d_h`) || FlashAttention3D (`d_a`) block with CLA-2 & ResFormer Value Residual."""

    def __init__(
        self,
        d_model: int,
        d_h: int,
        d_a: int,
        d_ff: int,
        l_cache: tuple[int, int, int],
        *,
        is_kv_producer: bool = True,
        use_value_resid: bool = True,
        rope_mode: Literal["auto", "3d", "2d_spatial", "none"] = "2d_spatial",
        use_3d_rope: bool = True,
        temporal_rope: bool = False,
        fov_norm_rope: bool = False,
        kernel_groups: int = 128,
        kernel_hidden_dim: int = 64,
        kernel_num_layers: int = 3,
        num_blocks: int = 8,
        short_conv_mode: Literal["3d", "spatial_2d", "separable", "none"] = "separable",
        spatial_temporal_mode: Literal["3d", "2d_plus_1d_bidir", "2d_plus_1d_causal"] = "2d_plus_1d_bidir",
        film_mode: Literal["none", "patch_mean", "prompt_fg", "external"] = "none",
        film_hidden_dim: int = 64,
        film_weight_decay: float = 5e-3,
        out_linear_lr_scale: float = 1.0,
        mlp_type: str = "relu2",
        head_dim: int = 128,
        qk_norm: bool = True,
        drop_path: float = 0.0,
        rms_norm_eps: float = 1e-6,
        hyena_backend: Literal["auto", "triton", "pytorch"] = "auto",
    ) -> None:
        super().__init__()
        if int(d_h) + int(d_a) != int(d_model):
            raise ValueError(f"HymbaVOSBlock requires d_h ({d_h}) + d_a ({d_a}) == d_model ({d_model})")
        self.d_model = int(d_model)
        self.d_h = int(d_h)
        self.d_a = int(d_a)
        self.is_kv_producer = bool(is_kv_producer)
        self.use_value_resid = bool(use_value_resid) and self.is_kv_producer
        self.drop_path = float(drop_path)

        self.norm1 = RMSNorm(self.d_model, eps=rms_norm_eps)
        self.norm1.weight._no_weight_decay = True  # type: ignore[attr-defined]

        # Branch H: Factorized 2D-HW + 1D-T HyenaND3D (`d_in=d_model -> d_h`, no internal wo)
        hyena_sig = inspect.signature(HyenaND3D.__init__).parameters
        hyena_extra: dict[str, Any] = {}
        if "spatial_temporal_mode" in hyena_sig:
            hyena_extra["spatial_temporal_mode"] = spatial_temporal_mode
        if "kernel_groups" in hyena_sig:
            hyena_extra["kernel_groups"] = int(kernel_groups)
        if "short_conv_mode" in hyena_sig:
            hyena_extra["short_conv_mode"] = short_conv_mode
        if "out_linear_lr_scale" in hyena_sig:
            hyena_extra["out_linear_lr_scale"] = float(out_linear_lr_scale)
        if "d_in" in hyena_sig:
            hyena_extra["d_in"] = self.d_model
        if "use_out_proj" in hyena_sig:
            hyena_extra["use_out_proj"] = False
        self.hyena = HyenaND3D(
            d_model=self.d_h,
            l_cache=l_cache,
            kernel_hidden_dim=kernel_hidden_dim,
            kernel_num_layers=kernel_num_layers,
            num_blocks=num_blocks,
            film_mode=film_mode,
            film_hidden_dim=film_hidden_dim,
            film_weight_decay=film_weight_decay,
            rms_norm_eps=rms_norm_eps,
            backend=hyena_backend,
            **hyena_extra,
        )

        # Branch A: 2DS-RoPE / NoPE FlashAttention3D (`d_in=d_model -> d_a`, CLA-2 KV sharing, no internal wo)
        eff_rope_mode = rope_mode
        if eff_rope_mode == "auto":
            if not use_3d_rope:
                eff_rope_mode = "none"
            elif not temporal_rope:
                eff_rope_mode = "2d_spatial"
            else:
                eff_rope_mode = "3d"
        fa_sig = inspect.signature(FlashAttention3D.__init__).parameters
        fa_extra: dict[str, Any] = {}
        if "rope_mode" in fa_sig:
            fa_extra["rope_mode"] = eff_rope_mode
        if "use_3d_rope" in fa_sig:
            fa_extra["use_3d_rope"] = eff_rope_mode != "none"
        if "temporal_rope" in fa_sig:
            fa_extra["temporal_rope"] = eff_rope_mode == "3d"
        if "d_in" in fa_sig:
            fa_extra["d_in"] = self.d_model
        if "use_out_proj" in fa_sig:
            fa_extra["use_out_proj"] = False
        if "has_kv_proj" in fa_sig:
            fa_extra["has_kv_proj"] = self.is_kv_producer
        if "fov_norm_rope" in fa_sig:
            fa_extra["fov_norm_rope"] = bool(fov_norm_rope)
        if "rope_ref_hw" in fa_sig and fov_norm_rope:
            fa_extra["rope_ref_hw"] = (int(l_cache[1]), int(l_cache[2]))
        if "ref_hw" in fa_sig and fov_norm_rope:
            fa_extra["ref_hw"] = (int(l_cache[1]), int(l_cache[2]))
        if "fov_ref_hw" in fa_sig and fov_norm_rope:
            fa_extra["fov_ref_hw"] = (int(l_cache[1]), int(l_cache[2]))
        self.attn = FlashAttention3D(
            d_model=self.d_a,
            head_dim=head_dim,
            qk_norm=qk_norm,
            default_grid_thw=l_cache,
            rms_norm_eps=rms_norm_eps,
            backend=hyena_backend,
            **fa_extra,
        )

        # Per-branch RMSNorm + learnable channel scale (Hymba parallel normalization)
        self.norm_h = RMSNorm(self.d_h, eps=rms_norm_eps)
        self.norm_a = RMSNorm(self.d_a, eps=rms_norm_eps)
        self.norm_h.weight._no_weight_decay = True  # type: ignore[attr-defined]
        self.norm_a.weight._no_weight_decay = True  # type: ignore[attr-defined]
        self.beta_h = nn.Parameter(torch.ones(self.d_h))
        self.beta_a = nn.Parameter(torch.ones(self.d_a))
        self.beta_h._no_weight_decay = True  # type: ignore[attr-defined]
        self.beta_a._no_weight_decay = True  # type: ignore[attr-defined]

        # Optional ResFormer Value Residual gate (init logit=-1.5 -> sigmoid ~= 0.18 of V_0)
        if self.use_value_resid:
            n_kv = getattr(self.attn, "n_kv_heads", self.d_a // head_dim)
            self.v_resid_logit: nn.Parameter | None = nn.Parameter(torch.full((int(n_kv),), -1.5))
            self.v_resid_logit._no_weight_decay = True  # type: ignore[attr-defined]
        else:
            self.register_parameter("v_resid_logit", None)

        # Single fused output projection wo: (d_h + d_a) -> d_model
        self.wo = nn.Linear(self.d_h + self.d_a, self.d_model, bias=False)

        self.norm2 = RMSNorm(self.d_model, eps=rms_norm_eps)
        self.norm2.weight._no_weight_decay = True  # type: ignore[attr-defined]
        self.mlp = VOSMLP(self.d_model, d_ff, mlp_type=mlp_type)

    def forward(
        self,
        x: torch.Tensor,
        meta: torch.Tensor | None = None,
        k_in: torch.Tensor | None = None,
        v_in: torch.Tensor | None = None,
        v0_resid: torch.Tensor | None = None,
        *,
        prompt_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        """Parallel Hyena || FA step with CLA-2 KV handoff and optional ResFormer Value Residual."""
        B, T, H, W, C = x.shape
        dp = self.drop_path
        x_n = self.norm1(x)

        # Branch H operates on the 5D spatial-temporal grid
        o_h = self.hyena(x_n, prompt_mask=prompt_mask)
        y_h = self.norm_h(o_h) * self.beta_h.to(dtype=o_h.dtype)

        # Branch A operates jointly on [meta ; flatten(x)] with unrotated prefix tokens
        M = 0
        if meta is not None:
            M = meta.shape[1]
            m_n = self.norm1(meta)
            a_in = torch.cat([m_n, x_n.reshape(B, T * H * W, C)], dim=1)
        else:
            a_in = x_n.reshape(B, T * H * W, C)

        ext_kv = (k_in, v_in) if (not self.is_kv_producer and k_in is not None and v_in is not None) else None
        if self.is_kv_producer:
            o_a, kv_out = self.attn(
                a_in,
                grid_thw=(T, H, W),
                n_prefix_tokens=M,
                return_kv=True,
                v0_resid=v0_resid if self.use_value_resid else None,
                v_resid_lambda=self.v_resid_logit if self.use_value_resid else None,
            )
            k_out, v_out = kv_out
        else:
            o_a = self.attn(
                a_in,
                grid_thw=(T, H, W),
                n_prefix_tokens=M,
                external_kv=ext_kv,
                return_kv=False,
            )
            k_out, v_out = k_in, v_in

        y_a = self.norm_a(o_a) * self.beta_a.to(dtype=o_a.dtype)
        if M > 0:
            y_a_meta = y_a[:, :M]
            y_a_patch = y_a[:, M:].view(B, T, H, W, self.d_a)
        else:
            y_a_meta = None
            y_a_patch = y_a.view(B, T, H, W, self.d_a)

        # Single fused output GEMM for patches + zero-extra-param attention-slice reuse for meta tokens
        mix_x = _drop_path(self.wo(torch.cat([y_h, y_a_patch], dim=-1)), dp, self.training)
        x_sum, x_h2 = self.norm2.add_norm(x, mix_x)
        x_out = x_sum + _drop_path(self.mlp(x_h2), dp, self.training)

        meta_out: torch.Tensor | None = None
        if meta is not None and y_a_meta is not None:
            mix_m = _drop_path(F.linear(y_a_meta, self.wo.weight[:, self.d_h :]), dp, self.training)
            m_sum, m_h2 = self.norm2.add_norm(meta, mix_m)
            meta_out = m_sum + _drop_path(self.mlp(m_h2), dp, self.training)

        return x_out, meta_out, k_out, v_out


class HymbaVOSParallel(BaseVOSModel):
    """Family 6: Parallel HyenaND-2D1D || 2DS-RoPE FlashAttention3D + CLA-2 + ResFormer Value Residual."""

    def __init__(self, config: VOSModelConfig) -> None:
        super().__init__()
        self.config = config
        hp = config.img_size // config.patch_size
        wp = config.img_size // config.patch_size
        l_cache = (max(2, config.t_len), max(2, hp), max(2, wp))

        self.stem = HighResBoundaryStem(c2=config.stem_c2, c4=config.stem_c4)
        self.patch_embed = PromptPatchEmbed(config.d_model, patch_size=config.patch_size)

        if config.delta_num_anchors > 0:
            self.anchor_tok: PromptAnchorTokenizer | None = PromptAnchorTokenizer(
                c4=config.stem_c4,
                trunk_dim=config.d_model,
                dec_dim=None,
                num_anchors=config.delta_num_anchors,
                eps=config.rms_norm_eps,
            )
        else:
            self.anchor_tok = None

        if config.num_registers > 0:
            self.registers: nn.Parameter | None = nn.Parameter(
                torch.randn(1, int(config.num_registers), config.d_model) * 0.02
            )
            self.registers._no_weight_decay = True  # type: ignore[attr-defined]
        else:
            self.register_parameter("registers", None)

        trunk_film: Literal["none", "patch_mean", "prompt_fg"] = (
            "none" if config.film_mode == "auto" else config.film_mode
        )
        cla_stride = max(1, int(config.hymba_cla_stride))
        L_denom = max(1, config.n_layers - 1)
        self.blocks = nn.ModuleList(
            [
                HymbaVOSBlock(
                    d_model=config.d_model,
                    d_h=config.hymba_d_h,
                    d_a=config.hymba_d_a,
                    d_ff=config.d_ff,
                    l_cache=l_cache,
                    is_kv_producer=(bi % cla_stride == 0),
                    use_value_resid=bool(config.hymba_value_resid) and (bi % cla_stride == 0) and (bi > 0),
                    rope_mode=config.rope_mode,
                    use_3d_rope=config.use_3d_rope,
                    temporal_rope=config.temporal_rope,
                    fov_norm_rope=config.fov_norm_rope,
                    kernel_groups=config.kernel_groups,
                    kernel_hidden_dim=config.kernel_hidden_dim,
                    kernel_num_layers=config.kernel_num_layers,
                    num_blocks=config.num_blocks,
                    short_conv_mode=config.short_conv_mode,
                    spatial_temporal_mode=config.spatial_temporal_mode,
                    film_mode=trunk_film,
                    film_hidden_dim=config.film_hidden_dim,
                    film_weight_decay=config.film_weight_decay,
                    out_linear_lr_scale=config.out_linear_lr_scale,
                    mlp_type=config.mlp_type,
                    head_dim=config.head_dim,
                    qk_norm=config.qk_norm,
                    drop_path=config.drop_path_rate * (float(bi) / float(L_denom)),
                    rms_norm_eps=config.rms_norm_eps,
                    hyena_backend=config.hyena_backend,
                )
                for bi in range(config.n_layers)
            ]
        )
        self.norm_f = RMSNorm(config.d_model, eps=config.rms_norm_eps)
        self.norm_f.weight._no_weight_decay = True  # type: ignore[attr-defined]

        L = config.n_layers
        self.tap_indices = sorted(
            {
                max(0, L // 4 - 1),
                max(0, L // 2 - 1),
                max(0, (3 * L) // 4 - 1),
                L - 1,
            }
        )
        self.decoder = SimpleFPNSkipDecoder(
            d_model=config.d_model,
            n_taps=len(self.tap_indices),
            dec_dim=config.dec_dim,
            c2=config.stem_c2,
            c4=config.stem_c4,
            patch_size=config.patch_size,
            use_dual_path_s4=config.use_dual_path_s4,
            use_convex_upsample=config.use_convex_upsample,
            use_s2_convex_up=config.use_s2_convex_up,
        )

        for blk in self.blocks:
            _init_vos_block_weights(blk, config.d_model, config.n_layers)

    def compile_blocks(self, mode: str = "default") -> None:
        for i in range(len(self.blocks)):
            self.blocks[i] = torch.compile(self.blocks[i], mode=mode)

    def iter_matrix_blocks(self) -> list[tuple[int, str, nn.Module]]:
        return [(i, f"blocks.{i}", getattr(b, "_orig_mod", b)) for i, b in enumerate(self.blocks)]

    def forward(
        self,
        frames_rgb: torch.Tensor,
        prompt_mask: torch.Tensor,
        *,
        return_aux: bool = False,
    ) -> dict[str, Any]:
        B, T = frames_rgb.shape[0], frames_rgb.shape[1]
        H, W = frames_rgb.shape[-2], frames_rgb.shape[-1]
        f_s2, f_s4 = self.stem(frames_rgb, prompt_mask)
        x = self.patch_embed(frames_rgb, prompt_mask)  # (B, T, Hp, Wp, D)

        meta_parts: list[torch.Tensor] = []
        if self.anchor_tok is not None:
            f_s4_t0 = f_s4.view(B, T, f_s4.shape[1], f_s4.shape[2], f_s4.shape[3])[:, 0]
            meta_parts.append(self.anchor_tok.encode(f_s4_t0, prompt_mask).to(dtype=x.dtype))
        if self.registers is not None:
            meta_parts.append(self.registers.expand(B, -1, -1).to(dtype=x.dtype))
        meta: torch.Tensor | None = torch.cat(meta_parts, dim=1) if meta_parts else None

        taps: list[torch.Tensor] = []
        tap_set = set(self.tap_indices)
        k_shared: torch.Tensor | None = None
        v_shared: torch.Tensor | None = None
        v0: torch.Tensor | None = None

        for idx, blk in enumerate(self.blocks):
            if self.config.grad_checkpoint and self.training:
                x, meta, k_shared, v_shared = grad_ckpt(
                    lambda x_i, m_i, k_i, v_i, v0_i, pm_i, b=blk: b(
                        x_i, m_i, k_i, v_i, v0_i, prompt_mask=pm_i
                    ),
                    x,
                    meta,
                    k_shared,
                    v_shared,
                    v0,
                    prompt_mask,
                    use_reentrant=False,
                )
            else:
                x, meta, k_shared, v_shared = blk(
                    x, meta, k_shared, v_shared, v0, prompt_mask=prompt_mask
                )
            if idx == 0 and v_shared is not None:
                v0 = v_shared
            if idx in tap_set:
                taps.append(self.norm_f(x) if idx == len(self.blocks) - 1 else x)

        return self.decoder(taps, f_s2, f_s4, (H, W), prompt_mask=prompt_mask, return_aux=return_aux)

    def estimate_fwd_flops(self, t_len: int, height: int, width: int) -> float:
        p = self.config.patch_size
        hw = float((height // p) * (width // p))
        n_tok = float(t_len) * hw
        n_meta = float(self.config.num_registers + self.config.delta_num_anchors)
        d = float(self.config.d_model)
        dh = float(self.config.hymba_d_h)
        da = float(self.config.hymba_d_a)
        dff = float(self.config.d_ff)
        mlp_mul = 3.0 if self.config.mlp_type == "swiglu" else 2.0
        L = self.config.n_layers
        cla = max(1, int(self.config.hymba_cla_stride))
        n_prod = sum(1 for i in range(L) if i % cla == 0)
        n_cons = L - n_prod
        # Projections + MLP
        lin_h = 2.0 * L * (3.0 * d * dh) * n_tok
        lin_a = 2.0 * (n_prod * 3.0 * d * da + n_cons * 1.0 * d * da) * (n_tok + n_meta)
        lin_wo_mlp = 2.0 * L * (d * d + mlp_mul * d * dff) * (n_tok + n_meta)
        # Attention + 2D+1D Hyena
        fwd_fa = 4.0 * L * ((n_tok + n_meta) ** 2) * da
        m_pad = 4.0 * hw
        fwd_h = L * (
            t_len * 10.0 * m_pad * math.log2(max(m_pad, 2.0)) * dh
            + 2.0 * hw * (t_len * (2 * t_len - 1)) * dh
        )
        return lin_h + lin_a + lin_wo_mlp + fwd_fa + fwd_h


# =============================================================================
# Family 7 — DualScale-HyenaFA (Persistent 64x64 p=8 Hyena2D1D <-> 16x16 FA Trunk)
# =============================================================================


def _dual_area_max_prompt(prompt_mask: torch.Tensor, h: int, w: int) -> torch.Tensor:
    """Build resolution-agnostic 2-channel `[area_pool, max_pool]` prompt tensor `(B, 2, h, w)`."""
    pm = prompt_mask.float()
    if pm.ndim == 3:
        pm = pm.unsqueeze(1)
    p_area = F.interpolate(pm, size=(h, w), mode="area")
    H, W = pm.shape[-2], pm.shape[-1]
    if H % h == 0 and W % w == 0 and H >= h and W >= w:
        p_max = F.max_pool2d(pm, kernel_size=(H // h, W // w), stride=(H // h, W // w))
    else:
        p_max = F.adaptive_max_pool2d(pm, (h, w))
    return torch.cat([p_area, p_max], dim=1)


class DualScaleFPNDecoder(nn.Module):
    """Native `64x64 (s8)` FPN decoder fusing 4 high-res `64x64` taps + 4 coarse `16x16` taps."""

    def __init__(
        self,
        d_hi: int,
        d_lo: int,
        n_taps: int = 4,
        dec_dim: int = 256,
        c2: int = 64,
        c4: int = 128,
        *,
        use_dual_path_s4: bool = True,
        use_s2_convex_up: bool = True,
    ) -> None:
        super().__init__()
        self.dec_dim = int(dec_dim)
        self.d_tap = max(24, (self.dec_dim * 3) // 4)
        self.use_dual_path_s4 = bool(use_dual_path_s4)
        self.use_s2_convex_up = bool(use_s2_convex_up)

        self.hi_tap_projs = nn.ModuleList([nn.Linear(d_hi, self.d_tap, bias=False) for _ in range(n_taps)])
        self.lo_tap_projs = nn.ModuleList([nn.Linear(d_lo, self.d_tap, bias=False) for _ in range(n_taps)])

        self.hi_fuse = nn.Sequential(
            ConvGNAct(self.d_tap * n_taps, self.d_tap, k=1, stride=1, padding=0),
            ConvNeXtBlock2D(self.d_tap, expand=2),
        )
        self.lo_fuse = nn.Sequential(
            ConvGNAct(self.d_tap * n_taps, self.d_tap, k=1, stride=1, padding=0),
            ConvNeXtBlock2D(self.d_tap, expand=2),
        )
        self.fuse_s8 = nn.Sequential(
            ConvGNAct(self.d_tap * 2, self.dec_dim, k=3, stride=1, padding=1),
            ConvNeXtBlock2D(self.dec_dim, expand=2),
        )

        self.s4_prompt_skip: DualPathS4PromptSkip | None = (
            DualPathS4PromptSkip(c4=c4) if self.use_dual_path_s4 else None
        )
        d4 = max(64, self.dec_dim // 2)
        self.fuse_s4 = nn.Sequential(
            ConvGNAct(self.dec_dim + c4, d4, k=3, stride=1, padding=1),
            ConvNeXtBlock2D(d4, expand=2),
        )
        d2 = max(32, self.dec_dim // 4)
        self.fuse_s2 = nn.Sequential(
            ConvGNAct(d4 + c2, d2, k=3, stride=1, padding=1),
            ConvNeXtBlock2D(d2, expand=2),
        )
        if self.use_s2_convex_up:
            self.s2_convex_up: HybridS2ConvexUpsample2x | None = HybridS2ConvexUpsample2x(d2=d2, scale=2)
            self.mask_head: nn.Conv2d | None = None
        else:
            self.s2_convex_up = None
            self.mask_head = nn.Conv2d(d2, 1, kernel_size=1, bias=True)

        self.occ_head = nn.Sequential(
            nn.Linear(self.d_tap * 2, max(16, self.d_tap // 2), bias=True),
            nn.GELU(),
            nn.Linear(max(16, self.d_tap // 2), 1, bias=True),
        )
        # Deep-supervision heads directly at crisp 64x64 (p=8)!
        self.aux_heads = nn.ModuleList([nn.Conv2d(self.d_tap, 1, kernel_size=1, bias=True) for _ in range(2)])

    def forward(
        self,
        hi_taps: Sequence[torch.Tensor],
        lo_taps: Sequence[torch.Tensor],
        f_s2: torch.Tensor,
        f_s4: torch.Tensor,
        out_hw: tuple[int, int],
        *,
        prompt_mask: torch.Tensor | None = None,
        return_aux: bool = False,
    ) -> dict[str, Any]:
        B, T, Hh, Wh, _ = hi_taps[-1].shape
        Hl, Wl = lo_taps[-1].shape[2], lo_taps[-1].shape[3]

        hi_maps = [
            proj(t).permute(0, 1, 4, 2, 3).reshape(B * T, self.d_tap, Hh, Wh)
            for proj, t in zip(self.hi_tap_projs, hi_taps)
        ]
        lo_maps = [
            proj(t).permute(0, 1, 4, 2, 3).reshape(B * T, self.d_tap, Hl, Wl)
            for proj, t in zip(self.lo_tap_projs, lo_taps)
        ]
        f_hi = self.hi_fuse(torch.cat(hi_maps, dim=1))  # (B*T, d_tap, Hh, Wh)
        f_lo = self.lo_fuse(torch.cat(lo_maps, dim=1))  # (B*T, d_tap, Hl, Wl)

        gap = f_lo.mean(dim=(-2, -1))
        gmp = f_lo.amax(dim=(-2, -1))
        occ_logits = self.occ_head(torch.cat([gap, gmp], dim=-1)).view(B, T, 1)

        lo_up = F.interpolate(f_lo, size=(Hh, Wh), mode="bilinear", align_corners=False)
        f8 = self.fuse_s8(torch.cat([f_hi, lo_up], dim=1))  # (B*T, dec_dim, H/8, W/8)

        if self.s4_prompt_skip is not None and prompt_mask is not None:
            f_s4 = self.s4_prompt_skip(f_s4, prompt_mask, B, T)
        f4 = self.fuse_s4(
            torch.cat([F.interpolate(f8, size=f_s4.shape[-2:], mode="bilinear", align_corners=False), f_s4], dim=1)
        )
        f2 = self.fuse_s2(
            torch.cat([F.interpolate(f4, size=f_s2.shape[-2:], mode="bilinear", align_corners=False), f_s2], dim=1)
        )
        if self.s2_convex_up is not None:
            logits_full = self.s2_convex_up(f2, out_hw)
        else:
            assert self.mask_head is not None
            logits_full = F.interpolate(self.mask_head(f2), size=out_hw, mode="bilinear", align_corners=False)

        out: dict[str, Any] = {
            "mask_logits": logits_full.view(B, T, 1, out_hw[0], out_hw[1]),
            "occ_logits": occ_logits,
        }
        if return_aux:
            aux_src = hi_maps[1:3] if len(hi_maps) >= 3 else hi_maps[:2]
            out["aux_mask_logits"] = [ah(m).view(B, T, 1, Hh, Wh) for ah, m in zip(self.aux_heads, aux_src)]
        return out


class DualScaleHyenaFA(BaseVOSModel):
    """Family 7: Persistent `64x64 (p=8)` Hyena2D1D <-> `16x16 (p=32)` 2DS-RoPE Semantic Trunk."""

    def __init__(self, config: VOSModelConfig) -> None:
        super().__init__()
        self.config = config
        assert len(config.layer_pattern) == config.n_layers
        d_hi = int(config.dual_d_hi)
        d_lo = int(config.d_model)
        h_hi, w_hi = max(2, config.img_size // 8), max(2, config.img_size // 8)
        h_lo, w_lo = max(2, config.img_size // 32), max(2, config.img_size // 32)
        l_cache_hi = (max(2, config.t_len), h_hi, w_hi)
        l_cache_lo = (max(2, config.t_len), h_lo, w_lo)

        self.stem = HighResBoundaryStem(c2=config.stem_c2, c4=config.stem_c4)

        # High-Res 64x64 (stride 8) tokenizer + dual [area, max] prompt injection
        self.hi_in = ConvGNAct(config.stem_c4, d_hi, k=3, stride=2, padding=1)
        self.prompt_s8 = nn.Conv2d(2, d_hi, kernel_size=1, bias=False)
        nn.init.zeros_(self.prompt_s8.weight)
        self.prompt_frame_emb_hi = nn.Parameter(torch.randn(1, 1, 1, 1, d_hi) * 0.02)
        self.prop_frame_emb_hi = nn.Parameter(torch.randn(1, 1, 1, 1, d_hi) * 0.02)
        self.prompt_frame_emb_hi._no_weight_decay = True  # type: ignore[attr-defined]
        self.prop_frame_emb_hi._no_weight_decay = True  # type: ignore[attr-defined]

        # Lightweight stride-2 depthwise-separable semantic stream tokenizer (s8 -> s16 -> s32)
        lo_s16_dw = nn.Conv2d(d_hi, d_hi, kernel_size=3, stride=2, padding=1, groups=d_hi, bias=False)
        lo_s16_dw.weight._no_weight_decay = True  # type: ignore[attr-defined]
        self.lo_s16 = nn.Sequential(
            lo_s16_dw,
            ConvGNAct(d_hi, d_hi, k=1, stride=1, padding=0),
            ConvNeXtBlock2D(d_hi, expand=2),
        )
        lo_s32_dw = nn.Conv2d(d_hi, d_hi, kernel_size=3, stride=2, padding=1, groups=d_hi, bias=False)
        lo_s32_dw.weight._no_weight_decay = True  # type: ignore[attr-defined]
        self.lo_s32 = nn.Sequential(
            lo_s32_dw,
            ConvGNAct(d_hi, d_lo, k=1, stride=1, padding=0),
        )
        self.prompt_s32 = nn.Conv2d(2, d_lo, kernel_size=1, bias=False)
        nn.init.zeros_(self.prompt_s32.weight)
        self.prompt_frame_emb_lo = nn.Parameter(torch.randn(1, 1, 1, 1, d_lo) * 0.02)
        self.prop_frame_emb_lo = nn.Parameter(torch.randn(1, 1, 1, 1, d_lo) * 0.02)
        self.prompt_frame_emb_lo._no_weight_decay = True  # type: ignore[attr-defined]
        self.prop_frame_emb_lo._no_weight_decay = True  # type: ignore[attr-defined]

        if config.delta_num_anchors > 0:
            self.anchor_tok: PromptAnchorTokenizer | None = PromptAnchorTokenizer(
                c4=config.stem_c4,
                trunk_dim=d_lo,
                dec_dim=None,
                num_anchors=config.delta_num_anchors,
                eps=config.rms_norm_eps,
            )
        else:
            self.anchor_tok = None

        if config.num_registers > 0:
            self.registers: nn.Parameter | None = nn.Parameter(
                torch.randn(1, int(config.num_registers), d_lo) * 0.02
            )
            self.registers._no_weight_decay = True  # type: ignore[attr-defined]
        else:
            self.register_parameter("registers", None)

        trunk_film: Literal["none", "patch_mean", "prompt_fg"] = (
            "none" if config.film_mode == "auto" else config.film_mode
        )
        L_denom = max(1, config.n_layers - 1)
        self.hi_blocks = nn.ModuleList(
            [
                VOSHybridBlock(
                    d_model=d_hi,
                    d_ff=config.dual_d_ff_hi,
                    kind="H",
                    l_cache=l_cache_hi,
                    mlp_type=config.mlp_type,
                    head_dim=min(config.head_dim, d_hi),
                    kernel_hidden_dim=config.kernel_hidden_dim,
                    kernel_num_layers=config.kernel_num_layers,
                    num_blocks=config.num_blocks,
                    film_mode=trunk_film,
                    film_hidden_dim=config.film_hidden_dim,
                    film_weight_decay=config.film_weight_decay,
                    spatial_temporal_mode=config.spatial_temporal_mode,
                    kernel_groups=config.dual_hi_kernel_groups,
                    short_conv_mode=config.short_conv_mode,
                    out_linear_lr_scale=config.out_linear_lr_scale,
                    drop_path=config.drop_path_rate * (float(bi) / float(L_denom)),
                    rms_norm_eps=config.rms_norm_eps,
                    hyena_backend=config.hyena_backend,
                )
                for bi in range(config.n_layers)
            ]
        )
        self.lo_blocks = nn.ModuleList(
            [
                VOSHybridBlock(
                    d_model=d_lo,
                    d_ff=config.d_ff,
                    kind=kind,  # type: ignore[arg-type]
                    l_cache=l_cache_lo,
                    mlp_type=config.mlp_type,
                    head_dim=config.head_dim,
                    qk_norm=config.qk_norm,
                    use_3d_rope=config.use_3d_rope,
                    temporal_rope=config.temporal_rope,
                    rope_mode=config.rope_mode,
                    fov_norm_rope=config.fov_norm_rope,
                    kernel_hidden_dim=config.kernel_hidden_dim,
                    kernel_num_layers=config.kernel_num_layers,
                    num_blocks=config.num_blocks,
                    film_mode=trunk_film,
                    film_hidden_dim=config.film_hidden_dim,
                    film_weight_decay=config.film_weight_decay,
                    spatial_temporal_mode=config.spatial_temporal_mode,
                    kernel_groups=config.kernel_groups,
                    short_conv_mode=config.short_conv_mode,
                    out_linear_lr_scale=config.out_linear_lr_scale,
                    drop_path=config.drop_path_rate * (float(bi) / float(L_denom)),
                    rms_norm_eps=config.rms_norm_eps,
                    hyena_backend=config.hyena_backend,
                )
                for bi, kind in enumerate(config.layer_pattern)
            ]
        )

        self.bridge_every = max(1, int(config.dual_bridge_every))
        n_bridges = sum(1 for bi in range(config.n_layers) if (bi + 1) % self.bridge_every == 0)
        self.bridges = nn.ModuleList(
            [
                BidirectionalCrossScaleBridge(d_hi, d_lo, scale_ratio=4, eps=config.rms_norm_eps)
                for _ in range(n_bridges)
            ]
        )

        self.norm_f_hi = RMSNorm(d_hi, eps=config.rms_norm_eps)
        self.norm_f_lo = RMSNorm(d_lo, eps=config.rms_norm_eps)
        self.norm_f_hi.weight._no_weight_decay = True  # type: ignore[attr-defined]
        self.norm_f_lo.weight._no_weight_decay = True  # type: ignore[attr-defined]

        L = config.n_layers
        self.tap_indices = sorted(
            {
                max(0, L // 4 - 1),
                max(0, L // 2 - 1),
                max(0, (3 * L) // 4 - 1),
                L - 1,
            }
        )
        self.decoder = DualScaleFPNDecoder(
            d_hi=d_hi,
            d_lo=d_lo,
            n_taps=len(self.tap_indices),
            dec_dim=config.dec_dim,
            c2=config.stem_c2,
            c4=config.stem_c4,
            use_dual_path_s4=config.use_dual_path_s4,
            use_s2_convex_up=config.use_s2_convex_up,
        )

        for blk in self.hi_blocks:
            _init_vos_block_weights(blk, d_hi, config.n_layers)
        for blk in self.lo_blocks:
            _init_vos_block_weights(blk, d_lo, config.n_layers)

    def compile_blocks(self, mode: str = "default") -> None:
        for i in range(len(self.hi_blocks)):
            self.hi_blocks[i] = torch.compile(self.hi_blocks[i], mode=mode)
        for i in range(len(self.lo_blocks)):
            self.lo_blocks[i] = torch.compile(self.lo_blocks[i], mode=mode)
        for i in range(len(self.bridges)):
            self.bridges[i] = torch.compile(self.bridges[i], mode=mode)

    def iter_matrix_blocks(self) -> list[tuple[int, str, nn.Module]]:
        out: list[tuple[int, str, nn.Module]] = []
        idx = 0
        if self.config.dual_d_hi >= self.config.min_matrix_dim:
            for i, b in enumerate(self.hi_blocks):
                out.append((idx, f"hi_blocks.{i}", getattr(b, "_orig_mod", b)))
                idx += 1
        for i, b in enumerate(self.lo_blocks):
            out.append((idx, f"lo_blocks.{i}", getattr(b, "_orig_mod", b)))
            idx += 1
        if min(self.config.dual_d_hi, self.config.d_model) >= self.config.min_matrix_dim:
            for i, b in enumerate(self.bridges):
                out.append((idx, f"bridges.{i}", getattr(b, "_orig_mod", b)))
                idx += 1
        return out

    def forward(
        self,
        frames_rgb: torch.Tensor,
        prompt_mask: torch.Tensor,
        *,
        return_aux: bool = False,
    ) -> dict[str, Any]:
        B, T = frames_rgb.shape[0], frames_rgb.shape[1]
        H, W = frames_rgb.shape[-2], frames_rgb.shape[-1]
        f_s2, f_s4 = self.stem(frames_rgb, prompt_mask)

        # Build 64x64 (s8) high-res tokens & 16x16 (s32) semantic tokens
        f_hi = self.hi_in(f_s4)  # (B*T, d_hi, H/8, W/8)
        Hh, Wh = f_hi.shape[-2], f_hi.shape[-1]
        f_lo = self.lo_s32(self.lo_s16(f_hi))  # (B*T, d_lo, H/32, W/32)
        Hl, Wl = f_lo.shape[-2], f_lo.shape[-1]

        x_hi = f_hi.view(B, T, -1, Hh, Wh).permute(0, 1, 3, 4, 2).contiguous()
        x_lo = f_lo.view(B, T, -1, Hl, Wl).permute(0, 1, 3, 4, 2).contiguous()

        pm_hi = self.prompt_s8(_dual_area_max_prompt(prompt_mask, Hh, Wh).to(dtype=x_hi.dtype)).permute(0, 2, 3, 1)
        hi_t0 = x_hi[:, :1] + pm_hi.unsqueeze(1) + self.prompt_frame_emb_hi.to(dtype=x_hi.dtype)
        x_hi = torch.cat([hi_t0, x_hi[:, 1:] + self.prop_frame_emb_hi.to(dtype=x_hi.dtype)], dim=1) if T > 1 else hi_t0

        pm_lo = self.prompt_s32(_dual_area_max_prompt(prompt_mask, Hl, Wl).to(dtype=x_lo.dtype)).permute(0, 2, 3, 1)
        lo_t0 = x_lo[:, :1] + pm_lo.unsqueeze(1) + self.prompt_frame_emb_lo.to(dtype=x_lo.dtype)
        x_lo = torch.cat([lo_t0, x_lo[:, 1:] + self.prop_frame_emb_lo.to(dtype=x_lo.dtype)], dim=1) if T > 1 else lo_t0

        prefix_parts: list[torch.Tensor] = []
        if self.anchor_tok is not None:
            f_s4_t0 = f_s4.view(B, T, f_s4.shape[1], f_s4.shape[2], f_s4.shape[3])[:, 0]
            prefix_parts.append(self.anchor_tok.encode(f_s4_t0, prompt_mask).to(dtype=x_lo.dtype))
        if self.registers is not None:
            prefix_parts.append(self.registers.expand(B, -1, -1).to(dtype=x_lo.dtype))
        prefix: torch.Tensor | None = torch.cat(prefix_parts, dim=1) if prefix_parts else None

        hi_taps: list[torch.Tensor] = []
        lo_taps: list[torch.Tensor] = []
        tap_set = set(self.tap_indices)
        b_idx = 0

        for idx, (h_blk, l_blk) in enumerate(zip(self.hi_blocks, self.lo_blocks)):
            if self.config.grad_checkpoint and self.training:
                x_hi = grad_ckpt(
                    lambda t_in, pm_in, b=h_blk: b(t_in, prompt_mask=pm_in),
                    x_hi,
                    prompt_mask,
                    use_reentrant=False,
                )
                if prefix is None:
                    x_lo = grad_ckpt(
                        lambda t_in, pm_in, b=l_blk: b(t_in, prompt_mask=pm_in),
                        x_lo,
                        prompt_mask,
                        use_reentrant=False,
                    )
                else:
                    x_lo, prefix = grad_ckpt(
                        lambda t_in, r_in, pm_in, b=l_blk: b(t_in, prompt_mask=pm_in, registers=r_in),
                        x_lo,
                        prefix,
                        prompt_mask,
                        use_reentrant=False,
                    )
            else:
                x_hi = h_blk(x_hi, prompt_mask=prompt_mask)
                if prefix is None:
                    x_lo = l_blk(x_lo, prompt_mask=prompt_mask)
                else:
                    x_lo, prefix = l_blk(x_lo, prompt_mask=prompt_mask, registers=prefix)

            if (idx + 1) % self.bridge_every == 0:
                x_hi, x_lo = self.bridges[b_idx](x_hi, x_lo)
                b_idx += 1

            if idx in tap_set:
                is_last = idx == len(self.lo_blocks) - 1
                hi_taps.append(self.norm_f_hi(x_hi) if is_last else x_hi)
                lo_taps.append(self.norm_f_lo(x_lo) if is_last else x_lo)

        return self.decoder(hi_taps, lo_taps, f_s2, f_s4, (H, W), prompt_mask=prompt_mask, return_aux=return_aux)

    def estimate_fwd_flops(self, t_len: int, height: int, width: int) -> float:
        hw_hi = float((height // 8) * (width // 8))
        hw_lo = float((height // 32) * (width // 32))
        n_hi = float(t_len) * hw_hi
        n_lo = float(t_len) * hw_lo
        n_pre = float(self.config.num_registers + self.config.delta_num_anchors)
        L = self.config.n_layers
        d_hi, dff_hi = float(self.config.dual_d_hi), float(self.config.dual_d_ff_hi)
        d_lo, dff_lo = float(self.config.d_model), float(self.config.d_ff)
        mlp_mul = 3.0 if self.config.mlp_type == "swiglu" else 2.0
        n_h_lo = sum(1 for k in self.config.layer_pattern if k == "H")
        n_a_lo = sum(1 for k in self.config.layer_pattern if k == "A")
        # High-res 64x64 100% Hyena2D1D stream
        lin_hi = 2.0 * L * (4.0 * d_hi * d_hi + mlp_mul * d_hi * dff_hi) * n_hi
        fft_hi = L * (t_len * 10.0 * (4.0 * hw_hi) * math.log2(max(4.0 * hw_hi, 2.0)) * d_hi + 2.0 * hw_hi * (t_len * (2 * t_len - 1)) * d_hi)
        # Coarse 16x16 hybrid stream
        mat_lo = 4.0 * d_lo * d_lo + mlp_mul * d_lo * dff_lo
        lin_lo = 2.0 * n_h_lo * mat_lo * n_lo + 2.0 * n_a_lo * mat_lo * (n_lo + n_pre)
        fa_lo = 4.0 * n_a_lo * ((n_lo + n_pre) ** 2) * d_lo
        fft_lo = n_h_lo * (t_len * 10.0 * (4.0 * hw_lo) * math.log2(max(4.0 * hw_lo, 2.0)) * d_lo + 2.0 * hw_lo * (t_len * (2 * t_len - 1)) * d_lo)
        # Bridges at coarse grid
        br = 2.0 * len(self.bridges) * (2.0 * d_hi * d_lo) * n_lo
        return lin_hi + fft_hi + lin_lo + fa_lo + fft_lo + br


# =============================================================================
# Family 8 — CorrHyena-4D (All-Pairs Anchor Cost Volume + 4D Local Corr + L//2 Re-Query)
# =============================================================================


class AllPairsAnchorCostVolume(nn.Module):
    """Exact all-pairs `t=0 -> t` cosine matching with soft prompt warp, displacement, distractor margin & occlusion."""

    def __init__(self, feat_dim: int = 192) -> None:
        super().__init__()
        self.feat_dim = int(feat_dim)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(14.0)))
        self.logit_scale._no_weight_decay = True  # type: ignore[attr-defined]
        self._coord_cache: dict[tuple[int, int, str, int | None], torch.Tensor] = {}

    def _get_coords(self, Hp: int, Wp: int, device: torch.device) -> torch.Tensor:
        if not torch.compiler.is_compiling():
            key = (Hp, Wp, device.type, device.index)
            cached = self._coord_cache.get(key)
            if cached is not None:
                return cached
        ys = torch.linspace(-1.0, 1.0, Hp, device=device, dtype=torch.float32)
        xs = torch.linspace(-1.0, 1.0, Wp, device=device, dtype=torch.float32)
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")
        coords = torch.stack([yy, xx], dim=-1).reshape(1, 1, Hp * Wp, 2).contiguous()
        if not torch.compiler.is_compiling():
            self._coord_cache[(Hp, Wp, device.type, device.index)] = coords
        return coords

    def forward(
        self,
        phi: torch.Tensor,
        prompt_mask: torch.Tensor,
        *,
        compute_f_warp: bool = True,
        pre_normalized: bool = False,
        return_corr_aux: bool = False,
    ) -> tuple[Any, ...]:
        """phi: `(B, T, Hp, Wp, C)`, prompt_mask: `(B, 1, H, W)` -> `(p_warp, f_warp, u_flow, d_margin, max_sim[, corr_aux])`."""
        B, T, Hp, Wp, C = phi.shape
        N = Hp * Wp
        dtype = _autocast_compute_dtype(phi)
        phi_n = (
            phi.to(dtype=dtype)
            if pre_normalized
            else F.normalize(phi.float(), p=2.0, dim=-1, eps=1e-6).to(dtype=dtype)
        )
        phi_flat = phi_n.reshape(B, T, N, C)
        phi0 = phi_flat[:, :1]  # (B, 1, N, C)

        m0_2ch = _dual_area_max_prompt(prompt_mask, Hp, Wp).flatten(2).transpose(1, 2).to(dtype=dtype)  # (B, N, 2)
        coords = self._get_coords(Hp, Wp, phi.device).to(dtype=dtype)  # (1, 1, N, 2)

        scale = self.logit_scale.float().exp().clamp(max=50.0)
        sim = torch.matmul(phi_flat, phi0.transpose(-1, -2)).float() * scale  # (B, T, N, N)
        attn = torch.softmax(sim, dim=-1).to(dtype=phi.dtype)

        p_warp = torch.matmul(attn, m0_2ch.unsqueeze(1)).view(B, T, Hp, Wp, 2)
        f_warp = torch.matmul(attn, phi0).view(B, T, Hp, Wp, C) if compute_f_warp else None
        u_flow = (torch.matmul(attn, coords) - coords).view(B, T, Hp, Wp, 2)

        k_top = min(2, N)
        top2 = sim.topk(k=k_top, dim=-1).values
        inv_scale = 1.0 / scale.clamp_min(1e-4)
        max_sim = (top2[..., 0:1] * inv_scale).to(dtype=phi.dtype).view(B, T, Hp, Wp, 1)
        if k_top == 2:
            d_margin = ((top2[..., 0:1] - top2[..., 1:2]) * inv_scale).to(dtype=phi.dtype).view(B, T, Hp, Wp, 1)
        else:
            d_margin = torch.zeros_like(max_sim)
        if return_corr_aux:
            corr_aux = {
                "p_fwd": p_warp[..., 0].float(),  # (B, T, Hp, Wp)
                "sim": sim,  # (B, T, N, N) FP32
                "m0_area": m0_2ch[..., 0].float().view(B, Hp, Wp),
                "hw": (Hp, Wp),
            }
            return p_warp, f_warp, u_flow, d_margin, max_sim, corr_aux
        return p_warp, f_warp, u_flow, d_margin, max_sim


class Local4DCorrelationBlock(nn.Module):
    """LocoTrack-style exact 4D local `(t-1 <-> t)` correlation block with zero loops over `T`."""

    def __init__(self, feat_dim: int = 192, radius: int = 3, out_dim: int = 256) -> None:
        super().__init__()
        self.feat_dim = int(feat_dim)
        self.radius = int(radius)
        self.k_sz = 2 * self.radius + 1
        in_4d = 9 * self.k_sz * self.k_sz
        self.mlp = nn.Sequential(
            nn.Linear(in_4d, out_dim, bias=True),
            nn.GELU(),
            nn.Linear(out_dim, out_dim, bias=True),
        )

    def forward(self, phi: torch.Tensor, *, pre_normalized: bool = False) -> torch.Tensor:
        """phi: `(B, T, Hp, Wp, C)` -> motion correlation embedding `(B, T, Hp, Wp, out_dim)`."""
        B, T, Hp, Wp, C = phi.shape
        r = self.radius
        k2 = self.k_sz * self.k_sz
        dtype = _autocast_compute_dtype(phi)
        phi_n = (
            phi.to(dtype=dtype)
            if pre_normalized
            else F.normalize(phi.float(), p=2.0, dim=-1, eps=1e-6).to(dtype=dtype)
        )
        ck = _get_corr_kernels()
        if ck is not None and hasattr(ck, "triton_local_4d_corr") and phi_n.is_cuda:
            res = ck.triton_local_4d_corr(phi_n, radius=r)
            c4d = res[0] if isinstance(res, tuple) else res
            return self.mlp(c4d)

        phi_prev = torch.cat([phi_n[:, :1], phi_n[:, :-1]], dim=1)
        n_bt = B * T
        p_prev = phi_prev.permute(0, 1, 4, 2, 3).reshape(n_bt, C, Hp, Wp)
        p_curr = phi_n.permute(0, 1, 4, 2, 3).reshape(n_bt, C, Hp, Wp)
        p_pad = F.pad(p_curr, (r, r, r, r))
        # Zero-copy shifted view: (n_bt, C, 2r+1, 2r+1, Hp, Wp)
        p_shift = p_pad.unfold(2, Hp, 1).unfold(3, Wp, 1)
        c2d = torch.einsum("nchw,ncuvhw->nuvhw", p_prev, p_shift).reshape(n_bt, k2, Hp, Wp)
        # Gather 3x3 local neighborhood -> exact (9 * k2)-dim 4D local correlation volume
        c4d = F.unfold(c2d, kernel_size=3, padding=1).transpose(1, 2).reshape(B, T, Hp, Wp, 9 * k2)
        return self.mlp(c4d)


class CorrHyena4D(BaseVOSModel):
    """Family 8: `32x32` `2D+1D` Hybrid Trunk + All-Pairs `t=0` Cost Volume + 4D Local Corr + L//2 Re-Query."""

    def __init__(self, config: VOSModelConfig) -> None:
        super().__init__()
        self.config = config
        assert len(config.layer_pattern) == config.n_layers
        hp = config.img_size // config.patch_size
        wp = config.img_size // config.patch_size
        l_cache = (max(2, config.t_len), max(2, hp), max(2, wp))

        self.stem = HighResBoundaryStem(c2=config.stem_c2, c4=config.stem_c4)
        self.patch_embed = PromptPatchEmbed(config.d_model, patch_size=config.patch_size)

        c_feat = int(config.corr_feat_dim)
        c_out = int(config.corr_out_dim)
        self.corr_enc = nn.Sequential(
            ConvGNAct(config.stem_c4, c_feat, k=3, stride=2, padding=1),
            ConvNeXtBlock2D(c_feat, expand=2),
            ConvGNAct(c_feat, c_feat, k=3, stride=2, padding=1),
        )
        self.anchor_cv_in = AllPairsAnchorCostVolume(feat_dim=c_feat)
        self.local_4d_corr = Local4DCorrelationBlock(feat_dim=c_feat, radius=config.corr_radius, out_dim=c_out)

        in_corr_dim = c_feat + c_out + 6  # [p_warp(2), f_warp(c_feat), u_flow(2), d_margin(1), max_sim(1), e_motion(c_out)]
        self.corr_in_norm = RMSNorm(in_corr_dim, eps=config.rms_norm_eps)
        self.corr_in_norm.weight._no_weight_decay = True  # type: ignore[attr-defined]
        self.corr_to_trunk = nn.Linear(in_corr_dim, config.d_model, bias=False)
        nn.init.normal_(self.corr_to_trunk.weight, std=min(0.02, 1.0 / math.sqrt(float(in_corr_dim))))
        self.gamma_in = nn.Parameter(torch.full((1, 1, 1, 1, config.d_model), 0.1))
        self.gamma_in._no_weight_decay = True  # type: ignore[attr-defined]

        # Mid-trunk Layer L//2 semantic re-query
        self.corr_mid_requery = bool(config.corr_mid_requery)
        self.mid_requery_idx = max(0, config.n_layers // 2 - 1)
        if self.corr_mid_requery:
            self.mid_q_norm: RMSNorm | None = RMSNorm(config.d_model, eps=config.rms_norm_eps)
            self.mid_q_norm.weight._no_weight_decay = True  # type: ignore[attr-defined]
            self.mid_to_corr: nn.Linear | None = nn.Linear(config.d_model, c_feat, bias=False)
            nn.init.normal_(self.mid_to_corr.weight, std=min(0.02, 1.0 / math.sqrt(float(config.d_model))))
            self.anchor_cv_mid: AllPairsAnchorCostVolume | None = AllPairsAnchorCostVolume(feat_dim=c_feat)
            self.mid_proj_back: nn.Sequential | None = nn.Sequential(
                nn.Linear(6, c_feat, bias=True),
                nn.GELU(),
                nn.Linear(c_feat, config.d_model, bias=False),
            )
            nn.init.normal_(self.mid_proj_back[2].weight, std=min(0.02, 1.0 / math.sqrt(float(c_feat))))
            self.gamma_mid: nn.Parameter | None = nn.Parameter(torch.zeros(1, 1, 1, 1, config.d_model))
            self.gamma_mid._no_weight_decay = True  # type: ignore[attr-defined]
        else:
            self.mid_q_norm = None
            self.mid_to_corr = None
            self.anchor_cv_mid = None
            self.mid_proj_back = None
            self.register_parameter("gamma_mid", None)

        if config.num_registers > 0:
            if "A" not in config.layer_pattern:
                raise ValueError("num_registers > 0 requires at least one 'A' (FlashAttention3D) block")
            self.registers: nn.Parameter | None = nn.Parameter(
                torch.randn(1, int(config.num_registers), config.d_model) * 0.02
            )
            self.registers._no_weight_decay = True  # type: ignore[attr-defined]
        else:
            self.register_parameter("registers", None)

        trunk_film: Literal["none", "patch_mean", "prompt_fg"] = (
            "none" if config.film_mode == "auto" else config.film_mode
        )
        L_denom = max(1, config.n_layers - 1)
        self.blocks = nn.ModuleList(
            [
                VOSHybridBlock(
                    d_model=config.d_model,
                    d_ff=config.d_ff,
                    kind=kind,  # type: ignore[arg-type]
                    l_cache=l_cache,
                    mlp_type=config.mlp_type,
                    head_dim=config.head_dim,
                    qk_norm=config.qk_norm,
                    use_3d_rope=config.use_3d_rope,
                    temporal_rope=config.temporal_rope,
                    rope_mode=config.rope_mode,
                    fov_norm_rope=config.fov_norm_rope,
                    kernel_hidden_dim=config.kernel_hidden_dim,
                    kernel_num_layers=config.kernel_num_layers,
                    num_blocks=config.num_blocks,
                    film_mode=trunk_film,
                    film_hidden_dim=config.film_hidden_dim,
                    film_weight_decay=config.film_weight_decay,
                    causal_temporal=config.causal_temporal,
                    spatial_temporal_mode=config.spatial_temporal_mode,
                    kernel_groups=config.kernel_groups,
                    short_conv_mode=config.short_conv_mode,
                    out_linear_lr_scale=config.out_linear_lr_scale,
                    drop_path=config.drop_path_rate * (float(bi) / float(L_denom)),
                    rms_norm_eps=config.rms_norm_eps,
                    hyena_backend=config.hyena_backend,
                )
                for bi, kind in enumerate(config.layer_pattern)
            ]
        )
        self.norm_f = RMSNorm(config.d_model, eps=config.rms_norm_eps)
        self.norm_f.weight._no_weight_decay = True  # type: ignore[attr-defined]

        L = config.n_layers
        self.tap_indices = sorted(
            {
                max(0, L // 4 - 1),
                max(0, L // 2 - 1),
                max(0, (3 * L) // 4 - 1),
                L - 1,
            }
        )
        self.decoder = SimpleFPNSkipDecoder(
            d_model=config.d_model,
            n_taps=len(self.tap_indices),
            dec_dim=config.dec_dim,
            c2=config.stem_c2,
            c4=config.stem_c4,
            patch_size=config.patch_size,
            use_dual_path_s4=config.use_dual_path_s4,
            use_convex_upsample=config.use_convex_upsample,
            use_s2_convex_up=config.use_s2_convex_up,
        )

        for blk in self.blocks:
            _init_vos_block_weights(blk, config.d_model, config.n_layers)

    def compile_blocks(self, mode: str = "default") -> None:
        for i in range(len(self.blocks)):
            self.blocks[i] = torch.compile(self.blocks[i], mode=mode)

    def iter_matrix_blocks(self) -> list[tuple[int, str, nn.Module]]:
        return [(i, f"blocks.{i}", getattr(b, "_orig_mod", b)) for i, b in enumerate(self.blocks)]

    def forward(
        self,
        frames_rgb: torch.Tensor,
        prompt_mask: torch.Tensor,
        *,
        return_aux: bool = False,
    ) -> dict[str, Any]:
        B, T = frames_rgb.shape[0], frames_rgb.shape[1]
        H, W = frames_rgb.shape[-2], frames_rgb.shape[-1]
        f_s2, f_s4 = self.stem(frames_rgb, prompt_mask)
        x = self.patch_embed(frames_rgb, prompt_mask)  # (B, T, Hp, Wp, D)
        Hp, Wp = x.shape[2], x.shape[3]

        # Input-level all-pairs anchor cost volume + 4D local correlation injection (shared phi_n!)
        phi_map = self.corr_enc(f_s4)
        if phi_map.shape[-2:] != (Hp, Wp):
            phi_map = F.interpolate(phi_map, size=(Hp, Wp), mode="bilinear", align_corners=False)
        phi_in = phi_map.view(B, T, -1, Hp, Wp).permute(0, 1, 3, 4, 2).contiguous()
        phi_in_n = F.normalize(phi_in.float(), p=2.0, dim=-1, eps=1e-6).to(dtype=phi_in.dtype)
        corr_aux_list: list[dict[str, Any]] = []
        if return_aux:
            p_warp, f_warp, u_flow, d_margin, max_sim, caux_in = self.anchor_cv_in(
                phi_in_n, prompt_mask, compute_f_warp=True, pre_normalized=True, return_corr_aux=True
            )
            corr_aux_list.append(caux_in)
        else:
            p_warp, f_warp, u_flow, d_margin, max_sim = self.anchor_cv_in(
                phi_in_n, prompt_mask, compute_f_warp=True, pre_normalized=True, return_corr_aux=False
            )
        e_motion = self.local_4d_corr(phi_in_n, pre_normalized=True)
        corr_cat = torch.cat([p_warp, f_warp, u_flow, d_margin, max_sim, e_motion], dim=-1)
        x = x + torch.tanh(self.gamma_in.to(dtype=x.dtype)) * self.corr_to_trunk(self.corr_in_norm(corr_cat))

        regs = self.registers.expand(B, -1, -1).to(dtype=x.dtype) if self.registers is not None else None
        taps: list[torch.Tensor] = []
        tap_set = set(self.tap_indices)
        for idx, blk in enumerate(self.blocks):
            if regs is None:
                if self.config.grad_checkpoint and self.training:
                    x = grad_ckpt(
                        lambda t_in, pm_in, b=blk: b(t_in, prompt_mask=pm_in),
                        x,
                        prompt_mask,
                        use_reentrant=False,
                    )
                else:
                    x = blk(x, prompt_mask=prompt_mask)
            else:
                if self.config.grad_checkpoint and self.training:
                    x, regs = grad_ckpt(
                        lambda t_in, r_in, pm_in, b=blk: b(t_in, prompt_mask=pm_in, registers=r_in),
                        x,
                        regs,
                        prompt_mask,
                        use_reentrant=False,
                    )
                else:
                    x, regs = blk(x, prompt_mask=prompt_mask, registers=regs)

            if self.corr_mid_requery and idx == self.mid_requery_idx:
                assert (
                    self.mid_q_norm is not None
                    and self.mid_to_corr is not None
                    and self.anchor_cv_mid is not None
                    and self.mid_proj_back is not None
                    and self.gamma_mid is not None
                )
                phi_mid = self.mid_to_corr(self.mid_q_norm(x))
                if return_aux:
                    pw_m, _fw_m, uf_m, dm_m, ms_m, caux_m = self.anchor_cv_mid(
                        phi_mid, prompt_mask, compute_f_warp=False, return_corr_aux=True
                    )
                    corr_aux_list.append(caux_m)
                else:
                    pw_m, _fw_m, uf_m, dm_m, ms_m = self.anchor_cv_mid(
                        phi_mid, prompt_mask, compute_f_warp=False, return_corr_aux=False
                    )
                mid_feat = torch.cat([pw_m, uf_m, dm_m, ms_m], dim=-1)
                x = x + torch.tanh(self.gamma_mid.to(dtype=x.dtype)) * self.mid_proj_back(mid_feat)

            if idx in tap_set:
                taps.append(self.norm_f(x) if idx == len(self.blocks) - 1 else x)

        out = self.decoder(taps, f_s2, f_s4, (H, W), prompt_mask=prompt_mask, return_aux=return_aux)
        if return_aux and corr_aux_list:
            out["corr_aux"] = corr_aux_list
        return out

    def estimate_fwd_flops(self, t_len: int, height: int, width: int) -> float:
        p = self.config.patch_size
        hw = float((height // p) * (width // p))
        n_tok = float(t_len) * hw
        n_reg = float(self.config.num_registers)
        d = float(self.config.d_model)
        dff = float(self.config.d_ff)
        mlp_mul = 3.0 if self.config.mlp_type == "swiglu" else 2.0
        n_h = sum(1 for k in self.config.layer_pattern if k == "H")
        n_a = sum(1 for k in self.config.layer_pattern if k == "A")
        mat_per_blk = 4.0 * d * d + mlp_mul * d * dff
        fwd_lin = 2.0 * n_h * mat_per_blk * n_tok + 2.0 * n_a * mat_per_blk * (n_tok + n_reg)
        fwd_fa = 4.0 * n_a * ((n_tok + n_reg) ** 2) * d
        m_pad = 4.0 * hw
        fwd_h = n_h * (
            t_len * 10.0 * m_pad * math.log2(max(m_pad, 2.0)) * d
            + 2.0 * hw * (t_len * (2 * t_len - 1)) * d
        )
        c_f = float(self.config.corr_feat_dim)
        c_o = float(self.config.corr_out_dim)
        k2 = float((2 * self.config.corr_radius + 1) ** 2)
        n_cv = 2.0 if self.config.corr_mid_requery else 1.0
        fwd_corr = n_cv * (4.0 * float(t_len) * hw * hw * c_f) + float(t_len) * hw * (2.0 * k2 * c_f + 2.0 * 9.0 * k2 * c_o)
        return fwd_lin + fwd_fa + fwd_h + fwd_corr


# =============================================================================
# Family 5 v2 — DeltaGridHyena v2 (32x32 Tier-1 Hyena2D1D Stream <-> 16x16 DeltaTok Trunk)
# =============================================================================


class DeltaGridV2Decoder(nn.Module):
    """Vectorized `BatchedParallelGatedCarry` + native `32x32` fusion + `Sobel/Hybrid S2 ConvexUpsample2x`."""

    def __init__(
        self,
        d_hi: int,
        d_lo: int,
        n_taps: int = 4,
        dec_dim: int = 256,
        c2: int = 64,
        c4: int = 128,
        *,
        use_dual_path_s4: bool = True,
        use_s2_convex_up: bool = True,
        use_s8_anchor_corr: bool = False,
        use_sobel_boundary: bool = False,
        occ_stats_dim: int = 0,
        use_s8_aux: bool = False,
        occ_detach_trunk: bool = False,
        skip_aux0: bool = False,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.dec_dim = int(dec_dim)
        self.n_taps = int(n_taps)
        self.use_dual_path_s4 = bool(use_dual_path_s4)
        self.use_s2_convex_up = bool(use_s2_convex_up)
        self.use_s8_anchor_corr = bool(use_s8_anchor_corr)
        self.use_sobel_boundary = bool(use_sobel_boundary) and self.use_s2_convex_up
        self.occ_stats_dim = int(occ_stats_dim)
        self.use_s8_aux = bool(use_s8_aux)
        self.occ_detach_trunk = bool(occ_detach_trunk)
        self.skip_aux0 = bool(skip_aux0)

        self.lo_tap_projs = nn.ModuleList([nn.Linear(d_lo, self.dec_dim, bias=False) for _ in range(n_taps)])
        self.hi_tap_projs = nn.ModuleList([nn.Linear(d_hi, self.dec_dim, bias=False) for _ in range(n_taps)])

        self.parallel_carry = BatchedParallelGatedCarry(self.dec_dim, n_taps=n_taps, eps=eps)
        self.lo_fuse = nn.Sequential(
            ConvGNAct(self.dec_dim * n_taps, self.dec_dim, k=1, stride=1, padding=0),
            ConvNeXtBlock2D(self.dec_dim, expand=2),
        )
        self.hi_fuse = nn.Sequential(
            ConvGNAct(self.dec_dim * n_taps, self.dec_dim, k=1, stride=1, padding=0),
            ConvNeXtBlock2D(self.dec_dim, expand=2),
        )
        self.fuse_s16 = nn.Sequential(
            ConvGNAct(self.dec_dim * 2, self.dec_dim, k=3, stride=1, padding=1),
            ConvNeXtBlock2D(self.dec_dim, expand=2),
        )
        self.up16_8 = nn.Sequential(
            ConvGNAct(self.dec_dim, self.dec_dim, k=3, stride=1, padding=1),
            ConvNeXtBlock2D(self.dec_dim, expand=2),
        )
        self.s8_anchor_corr: FlowGuidedS8AnchorCorr | None = (
            FlowGuidedS8AnchorCorr(c4=c4, c_s8=max(32, c4 // 2), dec_dim=self.dec_dim, r_loc=2)
            if self.use_s8_anchor_corr
            else None
        )
        self.s4_prompt_skip: DualPathS4PromptSkip | None = (
            DualPathS4PromptSkip(c4=c4) if self.use_dual_path_s4 else None
        )
        d4 = max(64, self.dec_dim // 2)
        self.fuse_s4 = nn.Sequential(
            ConvGNAct(self.dec_dim + c4, d4, k=3, stride=1, padding=1),
            ConvNeXtBlock2D(d4, expand=2),
        )
        d2 = max(32, self.dec_dim // 4)
        self.fuse_s2 = nn.Sequential(
            ConvGNAct(d4 + c2, d2, k=3, stride=1, padding=1),
            ConvNeXtBlock2D(d2, expand=2),
        )
        if self.use_sobel_boundary:
            self.s2_convex_up: HybridS2ConvexUpsample2x | SobelBoundaryConvexUpsample2x | None = (
                SobelBoundaryConvexUpsample2x(d2=d2, scale=2)
            )
            self.mask_head: nn.Conv2d | None = None
        elif self.use_s2_convex_up:
            self.s2_convex_up = HybridS2ConvexUpsample2x(d2=d2, scale=2)
            self.mask_head = None
        else:
            self.s2_convex_up = None
            self.mask_head = nn.Conv2d(d2, 1, kernel_size=1, bias=True)

        occ_in_dim = self.dec_dim * 3 + self.occ_stats_dim
        self.occ_head = nn.Sequential(
            nn.Linear(occ_in_dim, max(16, self.dec_dim // 2), bias=True),
            nn.GELU(),
            nn.Linear(max(16, self.dec_dim // 2), 1, bias=True),
        )
        # Crisp 32x32 deep supervision on hi_stream taps (post-bridge!) + optional s=8 aux head
        n_aux = 1 if self.skip_aux0 else 2
        self.aux_heads = nn.ModuleList([nn.Conv2d(self.dec_dim, 1, kernel_size=1, bias=True) for _ in range(n_aux)])
        self.aux_head_s8: nn.Conv2d | None = (
            nn.Conv2d(self.dec_dim, 1, kernel_size=1, bias=True) if self.use_s8_aux else None
        )

    def forward(
        self,
        hi_taps: Sequence[torch.Tensor],
        lo_taps: Sequence[torch.Tensor],
        f_s2: torch.Tensor,
        f_s4: torch.Tensor,
        out_hw: tuple[int, int],
        *,
        prompt_mask: torch.Tensor | None = None,
        return_aux: bool = False,
        frames_rgb: torch.Tensor | None = None,
        u_flow_s16: torch.Tensor | None = None,
        occ_stats: torch.Tensor | None = None,
        aux0_override: torch.Tensor | None = None,
        return_feats: bool = False,
    ) -> dict[str, Any]:
        B, T, Hp, Wp, _ = hi_taps[-1].shape
        Hl, Wl = lo_taps[-1].shape[2], lo_taps[-1].shape[3]

        # Project all lo taps and run ONE zero-loop vectorized BatchedParallelGatedCarry!
        lo_stack = torch.stack([proj(t) for proj, t in zip(self.lo_tap_projs, lo_taps)], dim=-2)  # (B,T,Hl,Wl,K,D)
        lo_carried = self.parallel_carry(lo_stack)  # (B, T, Hl, Wl, K, D)
        lo_bchw = lo_carried.permute(0, 1, 4, 5, 2, 3).reshape(B * T, self.n_taps * self.dec_dim, Hl, Wl)
        f_lo = self.lo_fuse(lo_bchw)  # (B*T, dec_dim, Hl, Wl)

        hi_maps = [
            proj(t).permute(0, 1, 4, 2, 3).reshape(B * T, self.dec_dim, Hp, Wp)
            for proj, t in zip(self.hi_tap_projs, hi_taps)
        ]
        f_hi = self.hi_fuse(torch.cat(hi_maps, dim=1))  # (B*T, dec_dim, Hp, Wp)

        # Presence / occlusion logit combining global semantics (lo) + fine presence (hi) (+ optional occ_stats)
        f_lo_occ = f_lo.detach() if self.occ_detach_trunk else f_lo
        f_hi_occ = f_hi.detach() if self.occ_detach_trunk else f_hi
        gap_lo = f_lo_occ.mean(dim=(-2, -1))
        gmp_lo = f_lo_occ.amax(dim=(-2, -1))
        gap_hi = f_hi_occ.mean(dim=(-2, -1))
        if self.occ_stats_dim > 0:
            if occ_stats is not None:
                os_flat = occ_stats.reshape(B * T, self.occ_stats_dim).to(dtype=gap_lo.dtype)
            else:
                os_flat = gap_lo.new_zeros((B * T, self.occ_stats_dim))
            occ_in = torch.cat([gap_lo, gmp_lo, gap_hi, os_flat], dim=-1)
        else:
            occ_in = torch.cat([gap_lo, gmp_lo, gap_hi], dim=-1)
        occ_logits = self.occ_head(occ_in).view(B, T, 1)

        lo_up = F.interpolate(f_lo, size=(Hp, Wp), mode="bilinear", align_corners=False)
        f16 = self.fuse_s16(torch.cat([f_hi, lo_up], dim=1))  # (B*T, dec_dim, 32, 32)
        f8 = self.up16_8(F.interpolate(f16, scale_factor=2.0, mode="bilinear", align_corners=False))

        if self.s8_anchor_corr is not None and prompt_mask is not None:
            f8 = self.s8_anchor_corr(f8, f_s4, prompt_mask, u_flow_s16, B, T)

        if self.s4_prompt_skip is not None and prompt_mask is not None:
            f_s4 = self.s4_prompt_skip(f_s4, prompt_mask, B, T)
        f4 = self.fuse_s4(
            torch.cat([F.interpolate(f8, size=f_s4.shape[-2:], mode="bilinear", align_corners=False), f_s4], dim=1)
        )
        f2 = self.fuse_s2(
            torch.cat([F.interpolate(f4, size=f_s2.shape[-2:], mode="bilinear", align_corners=False), f_s2], dim=1)
        )
        sobel_mag: torch.Tensor | None = None
        if isinstance(self.s2_convex_up, SobelBoundaryConvexUpsample2x):
            res = self.s2_convex_up(f2, out_hw, frames_rgb=frames_rgb, return_sobel_mag=return_feats)
            if return_feats:
                logits_full, sobel_mag = res
            else:
                logits_full = res
        elif self.s2_convex_up is not None:
            logits_full = self.s2_convex_up(f2, out_hw)
        else:
            assert self.mask_head is not None
            logits_full = F.interpolate(self.mask_head(f2), size=out_hw, mode="bilinear", align_corners=False)

        out: dict[str, Any] = {
            "mask_logits": logits_full.view(B, T, 1, out_hw[0], out_hw[1]),
            "occ_logits": occ_logits,
        }
        if return_feats:
            out["_f2"] = f2
            out["_f4"] = f4
            out["_sobel_mag"] = sobel_mag
        if return_aux:
            if self.skip_aux0:
                aux_list: list[torch.Tensor] = []
                if aux0_override is not None:
                    aux_list.append(aux0_override)
                tap2_m = hi_maps[2] if len(hi_maps) >= 3 else hi_maps[-1]
                aux_list.append(self.aux_heads[0](tap2_m).view(B, T, 1, Hp, Wp))
            else:
                aux_src = hi_maps[1:3] if len(hi_maps) >= 3 else hi_maps[:2]
                aux_list = [ah(m).view(B, T, 1, Hp, Wp) for ah, m in zip(self.aux_heads, aux_src)]
            if self.aux_head_s8 is not None:
                aux_list.append(self.aux_head_s8(f8).view(B, T, 1, f8.shape[-2], f8.shape[-1]))
            out["aux_mask_logits"] = aux_list
        return out


class DeltaGridHyenaV2(BaseVOSModel):
    """Family 5 v2: Persistent `32x32` Tier-1 Hyena2D1D Stream <-> `16x16` DeltaTok Trunk + Parallel Carry."""

    def __init__(self, config: VOSModelConfig) -> None:
        super().__init__()
        self.config = config
        assert len(config.layer_pattern) == config.n_layers
        n_stages = int(config.delta_v2_n_hi)
        if n_stages < 2 or config.n_layers % n_stages != 0:
            raise ValueError(f"delta_v2_n_hi={n_stages} must be >= 2 and divide n_layers={config.n_layers}")
        self.n_stages = n_stages
        self.lo_per_stage = config.n_layers // n_stages

        d_hi = int(config.delta_v2_d_hi)
        d_lo = int(config.d_model)
        hp = max(2, config.img_size // config.patch_size)
        wp = max(2, config.img_size // config.patch_size)
        hl = max(2, hp // 2)
        wl = max(2, wp // 2)
        l_cache_hi = (max(2, config.t_len), hp, wp)
        l_cache_lo = (max(2, config.t_len), hl, wl)

        self.stem = HighResBoundaryStem(c2=config.stem_c2, c4=config.stem_c4)
        self.patch_embed_hi = PromptPatchEmbed(d_hi, patch_size=config.patch_size, dual_max=True)

        # Lightweight depthwise-separable Initial Delta-Merge (32x32 -> 16x16, ~1.84M aux vs 7.34M dense!)
        self.delta_gate_logit = nn.Parameter(torch.full((1, 1, 1, 1, d_hi), -1.0))
        self.delta_gate_logit._no_weight_decay = True  # type: ignore[attr-defined]
        self.delta_merge_dw = nn.Conv2d(2 * d_hi, 2 * d_hi, kernel_size=2, stride=2, groups=2 * d_hi, bias=False)
        self.delta_merge_dw.weight._no_weight_decay = True  # type: ignore[attr-defined]
        self.delta_merge_pw = nn.Conv2d(2 * d_hi, d_lo, kernel_size=1, stride=1, bias=False)
        nn.init.normal_(self.delta_merge_pw.weight, std=min(0.02, 1.0 / math.sqrt(float(2 * d_hi))))
        self.delta_merge_norm = RMSNorm(d_lo, eps=config.rms_norm_eps)
        self.delta_merge_norm.weight._no_weight_decay = True  # type: ignore[attr-defined]

        self.z_grid_pos = nn.Parameter(torch.randn(1, 1, hl, wl, d_lo) * 0.02)
        self.z_grid_pos._no_weight_decay = True  # type: ignore[attr-defined]
        self.anchor_frame_emb = nn.Parameter(torch.randn(1, 1, 1, 1, d_lo) * 0.02)
        self.prop_frame_emb = nn.Parameter(torch.randn(1, 1, 1, 1, d_lo) * 0.02)
        self.anchor_frame_emb._no_weight_decay = True  # type: ignore[attr-defined]
        self.prop_frame_emb._no_weight_decay = True  # type: ignore[attr-defined]

        if config.delta_num_anchors > 0:
            self.anchor_tok: PromptAnchorTokenizer | None = PromptAnchorTokenizer(
                c4=config.stem_c4,
                trunk_dim=d_lo,
                dec_dim=None,
                num_anchors=config.delta_num_anchors,
                eps=config.rms_norm_eps,
            )
        else:
            self.anchor_tok = None

        if config.num_registers > 0:
            self.registers: nn.Parameter | None = nn.Parameter(
                torch.randn(1, int(config.num_registers), d_lo) * 0.02
            )
            self.registers._no_weight_decay = True  # type: ignore[attr-defined]
        else:
            self.register_parameter("registers", None)

        trunk_film: Literal["none", "patch_mean", "prompt_fg"] = (
            "none" if config.film_mode == "auto" else config.film_mode
        )
        hi_denom = max(1, n_stages - 1)
        self.hi_blocks = nn.ModuleList(
            [
                VOSHybridBlock(
                    d_model=d_hi,
                    d_ff=config.delta_v2_d_ff_hi,
                    kind="H",
                    l_cache=l_cache_hi,
                    mlp_type=config.mlp_type,
                    head_dim=min(config.head_dim, d_hi),
                    kernel_hidden_dim=config.kernel_hidden_dim,
                    kernel_num_layers=config.kernel_num_layers,
                    num_blocks=config.num_blocks,
                    film_mode=trunk_film,
                    film_hidden_dim=config.film_hidden_dim,
                    film_weight_decay=config.film_weight_decay,
                    spatial_temporal_mode=config.spatial_temporal_mode,
                    kernel_groups=config.delta_v2_hi_kernel_groups,
                    short_conv_mode=config.short_conv_mode,
                    out_linear_lr_scale=config.out_linear_lr_scale,
                    drop_path=config.drop_path_rate * (float(si) / float(hi_denom)),
                    rms_norm_eps=config.rms_norm_eps,
                    hyena_backend=config.hyena_backend,
                )
                for si in range(n_stages)
            ]
        )
        lo_denom = max(1, config.n_layers - 1)
        self.lo_blocks = nn.ModuleList(
            [
                VOSHybridBlock(
                    d_model=d_lo,
                    d_ff=config.d_ff,
                    kind=kind,  # type: ignore[arg-type]
                    l_cache=l_cache_lo,
                    mlp_type=config.mlp_type,
                    head_dim=config.head_dim,
                    qk_norm=config.qk_norm,
                    use_3d_rope=config.use_3d_rope,
                    temporal_rope=config.temporal_rope,
                    rope_mode=config.rope_mode,
                    fov_norm_rope=config.fov_norm_rope,
                    kernel_hidden_dim=config.kernel_hidden_dim,
                    kernel_num_layers=config.kernel_num_layers,
                    num_blocks=config.num_blocks,
                    film_mode=trunk_film,
                    film_hidden_dim=config.film_hidden_dim,
                    film_weight_decay=config.film_weight_decay,
                    spatial_temporal_mode=config.spatial_temporal_mode,
                    kernel_groups=config.kernel_groups,
                    short_conv_mode=config.short_conv_mode,
                    out_linear_lr_scale=config.out_linear_lr_scale,
                    drop_path=config.drop_path_rate * (float(bi) / float(lo_denom)),
                    rms_norm_eps=config.rms_norm_eps,
                    hyena_backend=config.hyena_backend,
                )
                for bi, kind in enumerate(config.layer_pattern)
            ]
        )
        self.bridges = nn.ModuleList(
            [
                BidirectionalCrossScaleBridge(d_hi, d_lo, scale_ratio=2, eps=config.rms_norm_eps)
                for _ in range(n_stages)
            ]
        )

        self.norm_f_hi = RMSNorm(d_hi, eps=config.rms_norm_eps)
        self.norm_f_lo = RMSNorm(d_lo, eps=config.rms_norm_eps)
        self.norm_f_hi.weight._no_weight_decay = True  # type: ignore[attr-defined]
        self.norm_f_lo.weight._no_weight_decay = True  # type: ignore[attr-defined]

        self.decoder = DeltaGridV2Decoder(
            d_hi=d_hi,
            d_lo=d_lo,
            n_taps=n_stages,
            dec_dim=config.dec_dim,
            c2=config.stem_c2,
            c4=config.stem_c4,
            use_dual_path_s4=config.use_dual_path_s4,
            use_s2_convex_up=config.use_s2_convex_up,
            eps=config.rms_norm_eps,
        )

        for blk in self.hi_blocks:
            _init_vos_block_weights(blk, d_hi, n_stages)
        for blk in self.lo_blocks:
            _init_vos_block_weights(blk, d_lo, config.n_layers)

    def compile_blocks(self, mode: str = "default") -> None:
        for i in range(len(self.hi_blocks)):
            self.hi_blocks[i] = torch.compile(self.hi_blocks[i], mode=mode)
        for i in range(len(self.lo_blocks)):
            self.lo_blocks[i] = torch.compile(self.lo_blocks[i], mode=mode)
        for i in range(len(self.bridges)):
            self.bridges[i] = torch.compile(self.bridges[i], mode=mode)

    def iter_matrix_blocks(self) -> list[tuple[int, str, nn.Module]]:
        out: list[tuple[int, str, nn.Module]] = []
        idx = 0
        for i, b in enumerate(self.lo_blocks):
            out.append((idx, f"lo_blocks.{i}", getattr(b, "_orig_mod", b)))
            idx += 1
        if self.config.delta_v2_d_hi >= self.config.min_matrix_dim:
            for i, b in enumerate(self.hi_blocks):
                out.append((idx, f"hi_blocks.{i}", getattr(b, "_orig_mod", b)))
                idx += 1
        if min(self.config.delta_v2_d_hi, self.config.d_model) >= self.config.min_matrix_dim:
            for i, b in enumerate(self.bridges):
                out.append((idx, f"bridges.{i}", getattr(b, "_orig_mod", b)))
                idx += 1
        return out

    def forward(
        self,
        frames_rgb: torch.Tensor,
        prompt_mask: torch.Tensor,
        *,
        return_aux: bool = False,
    ) -> dict[str, Any]:
        B, T = frames_rgb.shape[0], frames_rgb.shape[1]
        H, W = frames_rgb.shape[-2], frames_rgb.shape[-1]
        f_s2, f_s4 = self.stem(frames_rgb, prompt_mask)
        x_hi = self.patch_embed_hi(frames_rgb, prompt_mask)  # (B, T, Hp, Wp, d_hi)
        Hp, Wp, Ch = x_hi.shape[2], x_hi.shape[3], x_hi.shape[4]

        # Initial Delta-Merge (32x32 -> 16x16) with blank t=0 anchor
        x_prev = torch.cat([torch.zeros_like(x_hi[:, :1]), x_hi[:, :-1]], dim=1)
        dx = torch.sigmoid(self.delta_gate_logit.to(dtype=x_hi.dtype)) * (x_hi - x_prev)
        pair = torch.cat([dx, x_hi], dim=-1).permute(0, 1, 4, 2, 3).reshape(B * T, 2 * Ch, Hp, Wp)
        lo_map = self.delta_merge_pw(self.delta_merge_dw(pair))  # (B*T, d_lo, Hl, Wl)
        Hl, Wl = lo_map.shape[-2], lo_map.shape[-1]
        x_lo = self.delta_merge_norm(lo_map.view(B, T, -1, Hl, Wl).permute(0, 1, 3, 4, 2).contiguous())

        z_pos = self.z_grid_pos.to(dtype=x_lo.dtype)
        if z_pos.shape[2] != Hl or z_pos.shape[3] != Wl:
            z_pos = (
                F.interpolate(z_pos[0].permute(0, 3, 1, 2), size=(Hl, Wl), mode="bilinear", align_corners=False)
                .permute(0, 2, 3, 1)
                .unsqueeze(0)
            )
        x_lo = x_lo + z_pos
        lo_t0 = x_lo[:, :1] + self.anchor_frame_emb.to(dtype=x_lo.dtype)
        x_lo = torch.cat([lo_t0, x_lo[:, 1:] + self.prop_frame_emb.to(dtype=x_lo.dtype)], dim=1) if T > 1 else lo_t0

        prefix_parts: list[torch.Tensor] = []
        if self.anchor_tok is not None:
            f_s4_t0 = f_s4.view(B, T, f_s4.shape[1], f_s4.shape[2], f_s4.shape[3])[:, 0]
            prefix_parts.append(self.anchor_tok.encode(f_s4_t0, prompt_mask).to(dtype=x_lo.dtype))
        if self.registers is not None:
            prefix_parts.append(self.registers.expand(B, -1, -1).to(dtype=x_lo.dtype))
        prefix: torch.Tensor | None = torch.cat(prefix_parts, dim=1) if prefix_parts else None

        hi_taps: list[torch.Tensor] = []
        lo_taps: list[torch.Tensor] = []
        for s in range(self.n_stages):
            h_blk = self.hi_blocks[s]
            if self.config.grad_checkpoint and self.training:
                x_hi = grad_ckpt(
                    lambda t_in, pm_in, b=h_blk: b(t_in, prompt_mask=pm_in),
                    x_hi,
                    prompt_mask,
                    use_reentrant=False,
                )
            else:
                x_hi = h_blk(x_hi, prompt_mask=prompt_mask)

            lo_start = s * self.lo_per_stage
            for bi in range(lo_start, lo_start + self.lo_per_stage):
                l_blk = self.lo_blocks[bi]
                if prefix is None:
                    if self.config.grad_checkpoint and self.training:
                        x_lo = grad_ckpt(
                            lambda t_in, pm_in, b=l_blk: b(t_in, prompt_mask=pm_in),
                            x_lo,
                            prompt_mask,
                            use_reentrant=False,
                        )
                    else:
                        x_lo = l_blk(x_lo, prompt_mask=prompt_mask)
                else:
                    if self.config.grad_checkpoint and self.training:
                        x_lo, prefix = grad_ckpt(
                            lambda t_in, r_in, pm_in, b=l_blk: b(t_in, prompt_mask=pm_in, registers=r_in),
                            x_lo,
                            prefix,
                            prompt_mask,
                            use_reentrant=False,
                        )
                    else:
                        x_lo, prefix = l_blk(x_lo, prompt_mask=prompt_mask, registers=prefix)

            x_hi, x_lo = self.bridges[s](x_hi, x_lo)
            is_last = s == self.n_stages - 1
            hi_taps.append(self.norm_f_hi(x_hi) if is_last else x_hi)
            lo_taps.append(self.norm_f_lo(x_lo) if is_last else x_lo)

        return self.decoder(hi_taps, lo_taps, f_s2, f_s4, (H, W), prompt_mask=prompt_mask, return_aux=return_aux)

    def estimate_fwd_flops(self, t_len: int, height: int, width: int) -> float:
        p = self.config.patch_size
        hw_hi = float((height // p) * (width // p))
        hw_lo = float((height // (2 * p)) * (width // (2 * p)))
        n_hi = float(t_len) * hw_hi
        n_lo = float(t_len) * hw_lo
        n_pre = float(self.config.num_registers + self.config.delta_num_anchors)
        d_hi, dff_hi = float(self.config.delta_v2_d_hi), float(self.config.delta_v2_d_ff_hi)
        d_lo, dff_lo = float(self.config.d_model), float(self.config.d_ff)
        mlp_mul = 3.0 if self.config.mlp_type == "swiglu" else 2.0
        n_h_lo = sum(1 for k in self.config.layer_pattern if k == "H")
        n_a_lo = sum(1 for k in self.config.layer_pattern if k == "A")
        lin_hi = 2.0 * self.n_stages * (4.0 * d_hi * d_hi + mlp_mul * d_hi * dff_hi) * n_hi
        fft_hi = self.n_stages * (t_len * 10.0 * (4.0 * hw_hi) * math.log2(max(4.0 * hw_hi, 2.0)) * d_hi + 2.0 * hw_hi * (t_len * (2 * t_len - 1)) * d_hi)
        mat_lo = 4.0 * d_lo * d_lo + mlp_mul * d_lo * dff_lo
        lin_lo = 2.0 * n_h_lo * mat_lo * n_lo + 2.0 * n_a_lo * mat_lo * (n_lo + n_pre)
        fa_lo = 4.0 * n_a_lo * ((n_lo + n_pre) ** 2) * d_lo
        fft_lo = n_h_lo * (t_len * 10.0 * (4.0 * hw_lo) * math.log2(max(4.0 * hw_lo, 2.0)) * d_lo + 2.0 * hw_lo * (t_len * (2 * t_len - 1)) * d_lo)
        br = 2.0 * len(self.bridges) * (2.0 * d_hi * d_lo) * n_lo
        return lin_hi + fft_hi + lin_lo + fa_lo + fft_lo + br


# =============================================================================
# Generation 5 — `CorrHyena-4D v2`, `CorrHymba-4D`, `CorrDeltaGrid v3`
# =============================================================================


class AllPairsAnchorCostVolumeV2(nn.Module):
    """Gen 5 all-pairs `t=0 -> t` cost volume with exact FG-vs-BG margin, dustbin sink, FG-only flow,
    mutual-match cycle confidence, direct 8-dim `occ_stats`, and free-transpose `R5-4` `corr_aux` hook!

    Delegates to `@mixer-researcher`'s Flash-style Triton `triton_anchor_cost_volume_v2` when available,
    with an exact, 1px/empty/full-prompt-safe PyTorch fallback.
    """

    def __init__(
        self,
        feat_dim: int = 192,
        *,
        use_dustbin: bool = True,
        use_dual_softmax_cycle: bool = True,
    ) -> None:
        super().__init__()
        self.feat_dim = int(feat_dim)
        self.use_dustbin = bool(use_dustbin)
        self.use_dual_softmax_cycle = bool(use_dual_softmax_cycle)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(14.0)))
        self.logit_scale._no_weight_decay = True  # type: ignore[attr-defined]
        if self.use_dustbin:
            self.dustbin_cos: nn.Parameter | None = nn.Parameter(torch.tensor(0.35))
            self.dustbin_cos._no_weight_decay = True  # type: ignore[attr-defined]
        else:
            self.register_parameter("dustbin_cos", None)
        self._coord_cache: dict[tuple[int, int, str, int | None], torch.Tensor] = {}

    def _get_coords(self, Hp: int, Wp: int, device: torch.device) -> torch.Tensor:
        if not torch.compiler.is_compiling():
            key = (Hp, Wp, device.type, device.index)
            cached = self._coord_cache.get(key)
            if cached is not None:
                return cached
        ys = torch.linspace(-1.0, 1.0, Hp, device=device, dtype=torch.float32)
        xs = torch.linspace(-1.0, 1.0, Wp, device=device, dtype=torch.float32)
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")
        coords = torch.stack([yy, xx], dim=-1).reshape(1, 1, Hp * Wp, 2).contiguous()
        if not torch.compiler.is_compiling():
            self._coord_cache[(Hp, Wp, device.type, device.index)] = coords
        return coords

    def forward(
        self,
        phi: torch.Tensor,
        prompt_mask: torch.Tensor,
        *,
        compute_f_warp: bool = True,
        pre_normalized: bool = False,
        return_corr_aux: bool = False,
    ) -> dict[str, Any]:
        """phi: `(B, T, Hp, Wp, C)`, prompt_mask: `(B, 1, H, W)` -> dict with `dense` (`11+C`), `u_flow`, `occ_stats`, optional `corr_aux`."""
        B, T, Hp, Wp, C = phi.shape
        N = Hp * Wp
        dtype = _autocast_compute_dtype(phi)
        ck = _get_corr_kernels()
        if pre_normalized:
            phi_n = phi.to(dtype=dtype)
        elif ck is not None and hasattr(ck, "l2_normalize_last_fast"):
            phi_n = ck.l2_normalize_last_fast(phi, dtype)
        else:
            phi_n = F.normalize(phi.float(), p=2.0, dim=-1, eps=1e-6).to(dtype=dtype)
        phi_flat = phi_n.reshape(B, T, N, C)
        phi0 = phi_flat[:, :1]  # (B, 1, N, C)

        m0_2ch = _dual_area_max_prompt(prompt_mask, Hp, Wp).flatten(2).transpose(1, 2).to(dtype=dtype)  # (B, N, 2)
        coords = self._get_coords(Hp, Wp, phi.device).to(dtype=dtype)  # (1, 1, N, 2)

        scale = self.logit_scale.float().exp().clamp(max=50.0)
        z_dust = (
            self.dustbin_cos.float().clamp(-0.5, 0.95) * scale
            if self.dustbin_cos is not None
            else None
        )

        # Zero-HBM Flash-style Triton path (`triton_anchor_cv_q2` Blackwell 2D-TMA Split-C -> `v2` fallback)
        anchor_fn = (
            getattr(ck, "triton_anchor_cv_q2", None) or getattr(ck, "triton_anchor_cost_volume_v2", None)
            if ck is not None
            else None
        )
        if anchor_fn is not None and phi_n.is_cuda and C <= 256:
            triton_out = anchor_fn(
                phi_flat,
                phi0.squeeze(1),
                m0_2ch,
                z_dust,
                scale,
                coords=coords.squeeze(0).squeeze(0),
                grid_hw=(Hp, Wp),
                compute_f_warp=compute_f_warp,
                use_dual_softmax_cycle=self.use_dual_softmax_cycle,
                return_aux_maps=return_corr_aux,
            )
            pw = triton_out["p_warp"]  # (B, T, N, 2)
            fw = triton_out["f_warp"]  # (B, T, N, C) | None
            uf = triton_out["u_flow"]
            ufg = triton_out["u_fg_flow"]
            mrg = triton_out["fg_bg_margin"]
            sfg = triton_out["s_fg_max"]
            sbg = triton_out["s_bg_max"]
            pd = triton_out["p_dust"]
            pc = triton_out["p_cycle"]
            parts_t: list[torch.Tensor] = [pw]
            if fw is not None:
                parts_t.append(fw)
            parts_t.extend([uf, ufg, mrg, sfg, sbg, pd, pc])
            dense_t = torch.cat(parts_t, dim=-1).view(B, T, Hp, Wp, -1)
            out_t: dict[str, Any] = {
                "dense": dense_t,
                "p_warp": pw.view(B, T, Hp, Wp, 2),
                "f_warp": fw.view(B, T, Hp, Wp, C) if fw is not None else None,
                "u_flow": uf.view(B, T, Hp, Wp, 2),
                "u_fg_flow": ufg.view(B, T, Hp, Wp, 2),
                "fg_bg_margin": mrg.view(B, T, Hp, Wp, 1),
                "s_fg_max": sfg.view(B, T, Hp, Wp, 1),
                "s_bg_max": sbg.view(B, T, Hp, Wp, 1),
                "p_dust": pd.view(B, T, Hp, Wp, 1),
                "p_cycle": pc.view(B, T, Hp, Wp, 1),
                "occ_stats": triton_out["occ_stats"].to(dtype=dtype),
            }
            if return_corr_aux and "aux_maps" in triton_out:
                am = triton_out["aux_maps"]
                out_t["corr_aux"] = {
                    "p_fwd": am["p_fwd"].float().view(B, T, Hp, Wp),
                    "lse_col": am.get("lse_col"),
                    "q": am.get("q"),
                    "k": am.get("k"),
                    "logit_scale": am.get("logit_scale"),
                    "hw": (Hp, Wp),
                }
            return out_t

        # Exact PyTorch path (fast at N<=1024; supports dustbin, exact FG-BG margin, FG-only flow, dual-softmax cycle & free-transpose R5-4!)
        cos_sim = torch.matmul(phi_flat, phi0.transpose(-1, -2)).float()  # (B, T, N, N)
        sim = cos_sim * scale  # (B, T, N, N)

        if z_dust is not None:
            dust_col = z_dust.view(1, 1, 1, 1).expand(B, T, N, 1)
            attn_ext = torch.softmax(torch.cat([sim, dust_col], dim=-1), dim=-1)
            attn_f = attn_ext[..., :N]
            p_dust = attn_ext[..., N:].to(dtype=dtype)  # (B, T, N, 1)
        else:
            attn_f = torch.softmax(sim, dim=-1)
            p_dust = phi.new_zeros((B, T, N, 1))
        attn = attn_f.to(dtype=dtype)

        p_warp = torch.matmul(attn, m0_2ch.unsqueeze(1))  # (B, T, N, 2)
        f_warp = torch.matmul(attn, phi0) if compute_f_warp else None  # (B, T, N, C)
        inv_non_dust = 1.0 / (1.0 - p_dust.float()).clamp_min(1e-4)
        u_flow = ((torch.matmul(attn, coords).float() * inv_non_dust) - coords.float()).to(dtype=dtype)  # (B, T, N, 2)

        # Exact FG-vs-BG margin with empty/full-prompt safety
        fg_bool = (m0_2ch[..., 1].float() > 0.05).view(B, 1, 1, N)
        bg_bool = ~fg_bool
        has_fg = fg_bool.any(dim=-1, keepdim=True)  # (B, 1, 1, 1)
        has_bg = bg_bool.any(dim=-1, keepdim=True)
        z_one = cos_sim.new_zeros((B, T, N, 1))
        s_fg_max_f = torch.where(has_fg, cos_sim.masked_fill(~fg_bool, -2.0).amax(dim=-1, keepdim=True), z_one)
        s_bg_max_f = torch.where(has_bg, cos_sim.masked_fill(~bg_bool, -2.0).amax(dim=-1, keepdim=True), z_one)
        fg_bg_margin_f = torch.where(has_fg & has_bg, s_fg_max_f - s_bg_max_f, z_one)

        # Tiny-object-safe FG-only soft flow (2 ch)
        attn_fg = torch.softmax(sim.masked_fill(~fg_bool, -1e4), dim=-1).to(dtype=dtype)
        u_fg_raw = torch.matmul(attn_fg, coords) - coords
        u_fg_flow = torch.where(has_fg, u_fg_raw, torch.zeros_like(u_fg_raw))  # (B, T, N, 2)

        # Mutual-match dual-softmax cycle confidence (1 ch)
        a_rev: torch.Tensor | None = None
        if self.use_dual_softmax_cycle:
            a_rev = torch.softmax(sim, dim=-2)
            p_cycle_f = (attn_f * a_rev).sum(dim=-1, keepdim=True)  # (B, T, N, 1)
        else:
            p_cycle_f = z_one

        # Direct 8-dim per-frame occlusion summary fed to `occ_head`
        s_fg_flat = s_fg_max_f.squeeze(-1)  # (B, T, N)
        mrg_flat = fg_bg_margin_f.squeeze(-1)
        pw_area_flat = p_warp[..., 0].float()
        pw_max_flat = p_warp[..., 1].float()
        pcyc_flat = p_cycle_f.squeeze(-1)
        pdust_flat = p_dust.float().squeeze(-1)
        k8 = min(8, N)
        occ_stats = torch.stack(
            [
                s_fg_flat.amax(dim=-1),
                s_fg_flat.topk(k8, dim=-1).values.mean(dim=-1),
                mrg_flat.amax(dim=-1),
                mrg_flat.topk(k8, dim=-1).values.mean(dim=-1),
                pw_max_flat.amax(dim=-1),
                pw_area_flat.mean(dim=-1),
                pcyc_flat.amax(dim=-1),
                pdust_flat.mean(dim=-1),
            ],
            dim=-1,
        ).to(dtype=dtype)  # (B, T, 8)

        s_fg_max = s_fg_max_f.to(dtype=dtype)
        s_bg_max = s_bg_max_f.to(dtype=dtype)
        fg_bg_margin = fg_bg_margin_f.to(dtype=dtype)
        p_cycle = p_cycle_f.to(dtype=dtype)

        parts: list[torch.Tensor] = [p_warp]
        if f_warp is not None:
            parts.append(f_warp)
        parts.extend([u_flow, u_fg_flow, fg_bg_margin, s_fg_max, s_bg_max, p_dust, p_cycle])
        dense = torch.cat(parts, dim=-1).view(B, T, Hp, Wp, -1)

        out: dict[str, Any] = {
            "dense": dense,
            "p_warp": p_warp.view(B, T, Hp, Wp, 2),
            "f_warp": f_warp.view(B, T, Hp, Wp, C) if f_warp is not None else None,
            "u_flow": u_flow.view(B, T, Hp, Wp, 2),
            "u_fg_flow": u_fg_flow.view(B, T, Hp, Wp, 2),
            "fg_bg_margin": fg_bg_margin.view(B, T, Hp, Wp, 1),
            "s_fg_max": s_fg_max.view(B, T, Hp, Wp, 1),
            "s_bg_max": s_bg_max.view(B, T, Hp, Wp, 1),
            "p_dust": p_dust.view(B, T, Hp, Wp, 1),
            "p_cycle": p_cycle.view(B, T, Hp, Wp, 1),
            "occ_stats": occ_stats,
        }
        if return_corr_aux:
            out["corr_aux"] = {
                "p_fwd": p_warp[..., 0].float().view(B, T, Hp, Wp),
                "sim": sim,
                "a_rev": a_rev,
                "m0_area": m0_2ch[..., 0].float().view(B, Hp, Wp),
                "hw": (Hp, Wp),
            }
        return out


class AdjacentFrameCostVolume(nn.Module):
    """Gen 5 RAFT/LocoTrack-style 4D local `(t-1 -> t)` (optional bidirectional) cost volume + explicit motion scalars."""

    def __init__(
        self,
        feat_dim: int = 192,
        radius: int = 3,
        out_dim: int = 256,
        *,
        bidir: bool = False,
    ) -> None:
        super().__init__()
        self.feat_dim = int(feat_dim)
        self.radius = int(radius)
        self.k_sz = 2 * self.radius + 1
        self.bidir = bool(bidir)
        in_4d = 9 * self.k_sz * self.k_sz
        self.logit_scale = nn.Parameter(torch.tensor(math.log(10.0)))
        self.logit_scale._no_weight_decay = True  # type: ignore[attr-defined]
        self.mlp = nn.Sequential(
            nn.Linear(in_4d, out_dim, bias=True),
            nn.GELU(),
            nn.Linear(out_dim, out_dim, bias=True),
        )
        offs = torch.linspace(-1.0, 1.0, self.k_sz, dtype=torch.float32)
        dy, dx = torch.meshgrid(offs, offs, indexing="ij")
        self.register_buffer("_offset_grid", torch.stack([dy, dx], dim=-1).reshape(self.k_sz * self.k_sz, 2), persistent=False)

    def _corr_pair(
        self, phi_a: torch.Tensor, phi_b: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(c2d [B,T,Hp,Wp,k2], c4d [B,T,Hp,Wp,9*k2])` correlating `phi_a` against `phi_b`."""
        B, T, Hp, Wp, C = phi_a.shape
        r = self.radius
        k2 = self.k_sz * self.k_sz
        n_bt = B * T
        p_a = phi_a.permute(0, 1, 4, 2, 3).reshape(n_bt, C, Hp, Wp)
        p_b = phi_b.permute(0, 1, 4, 2, 3).reshape(n_bt, C, Hp, Wp)
        p_pad = F.pad(p_b, (r, r, r, r))
        p_shift = p_pad.unfold(2, Hp, 1).unfold(3, Wp, 1)
        c2d_nchw = torch.einsum("nchw,ncuvhw->nuvhw", p_a, p_shift).reshape(n_bt, k2, Hp, Wp)
        c4d = F.unfold(c2d_nchw, kernel_size=3, padding=1).transpose(1, 2).reshape(B, T, Hp, Wp, 9 * k2)
        c2d = c2d_nchw.permute(0, 2, 3, 1).reshape(B, T, Hp, Wp, k2)
        return c2d, c4d

    def forward(
        self, phi: torch.Tensor, *, pre_normalized: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """phi: `(B, T, Hp, Wp, C)` -> `(e_motion [B,T,Hp,Wp,out_dim], adj_aux [B,T,Hp,Wp,4])`."""
        B, T, Hp, Wp, C = phi.shape
        dtype = _autocast_compute_dtype(phi)
        ck = _get_corr_kernels()
        if pre_normalized:
            phi_n = phi.to(dtype=dtype)
        elif ck is not None and hasattr(ck, "l2_normalize_last_fast"):
            phi_n = ck.l2_normalize_last_fast(phi, dtype)
        else:
            phi_n = F.normalize(phi.float(), p=2.0, dim=-1, eps=1e-6).to(dtype=dtype)

        use_triton = ck is not None and hasattr(ck, "triton_local_4d_corr") and phi_n.is_cuda

        if use_triton:
            res_bwd = ck.triton_local_4d_corr(phi_n, radius=self.radius, return_c2d=True)
            if isinstance(res_bwd, tuple) and len(res_bwd) == 2:
                c4d, c2d = res_bwd
            else:
                c4d = res_bwd
                # Extract center 3x3 slice (index 4 out of 9) -> exact c2d (zero extra kernel!)
                k2 = self.k_sz * self.k_sz
                c2d = c4d.view(B, T, Hp, Wp, k2, 9)[..., 4]
            if self.bidir and T > 1:
                phi_rev = torch.flip(phi_n, dims=[1]).contiguous()
                res_fwd = ck.triton_local_4d_corr(phi_rev, radius=self.radius, return_c2d=True)
                if isinstance(res_fwd, tuple) and len(res_fwd) == 2:
                    c4d_f, c2d_f = res_fwd
                else:
                    c4d_f = res_fwd
                    k2 = self.k_sz * self.k_sz
                    c2d_f = c4d_f.view(B, T, Hp, Wp, k2, 9)[..., 4]
                c4d = 0.5 * (c4d + torch.flip(c4d_f, dims=[1]))
                c2d = 0.5 * (c2d + torch.flip(c2d_f, dims=[1]))
        else:
            phi_prev = torch.cat([phi_n[:, :1], phi_n[:, :-1]], dim=1)
            c2d, c4d = self._corr_pair(phi_prev, phi_n)
            if self.bidir and T > 1:
                phi_next = torch.cat([phi_n[:, 1:], phi_n[:, -1:]], dim=1)
                c2d_f, c4d_f = self._corr_pair(phi_next, phi_n)
                c2d = 0.5 * (c2d + c2d_f)
                c4d = 0.5 * (c4d + c4d_f)

        scale_adj = self.logit_scale.float().exp().clamp(max=40.0)
        if (
            not torch.compiler.is_compiling()
            and ck is not None
            and hasattr(ck, "triton_adj_c2d_stats_flow")
            and c2d.is_cuda
        ):
            adj_aux = ck.triton_adj_c2d_stats_flow(c2d, scale_adj, radius=self.radius).to(dtype=dtype)
        else:
            c2d_f = c2d.float()
            attn_adj = torch.softmax(c2d_f * scale_adj, dim=-1)  # (B, T, Hp, Wp, k2)
            grid = self._offset_grid.to(device=phi.device, dtype=torch.float32)  # type: ignore[operator]
            u_adj = torch.matmul(attn_adj, grid)  # (B, T, Hp, Wp, 2)
            top2 = c2d_f.topk(k=min(2, c2d_f.shape[-1]), dim=-1).values
            s_adj_max = top2[..., 0:1]
            s_adj_mrg = top2[..., 0:1] - top2[..., 1:2] if top2.shape[-1] == 2 else torch.zeros_like(s_adj_max)
            adj_aux = torch.cat([u_adj, s_adj_max, s_adj_mrg], dim=-1).to(dtype=dtype)  # (B, T, Hp, Wp, 4)

        e_motion = self.mlp(c4d)
        return e_motion, adj_aux


class MidTrunkDualCorrBlock(nn.Module):
    """Gen 5 mid-trunk (`L//2`) deep semantic dual-time correspondence re-query.

    Keeps full `f_warp_mid` (`c_mid` ch) AND runs deep semantic `t->t-1` `AdjacentFrameCostVolume`,
    projecting via `RMSNorm -> Linear` gated by `tanh(gamma_mid=0.05)` (eliminating v1's dead `0.0` start!).
    """

    def __init__(
        self,
        d_in: int,
        c_mid: int = 192,
        radius: int = 3,
        out_dim: int = 256,
        *,
        use_adj: bool = True,
        bidir_adj: bool = False,
        use_dustbin: bool = True,
        use_dual_softmax_cycle: bool = True,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.d_in = int(d_in)
        self.c_mid = int(c_mid)
        self.use_adj = bool(use_adj)
        self.mid_q_norm = RMSNorm(d_in, eps=eps)
        self.mid_q_norm.weight._no_weight_decay = True  # type: ignore[attr-defined]
        self.mid_to_corr = nn.Linear(d_in, c_mid, bias=False)
        nn.init.normal_(self.mid_to_corr.weight, std=min(0.02, 1.0 / math.sqrt(float(d_in))))

        self.anchor_cv_mid = AllPairsAnchorCostVolumeV2(
            feat_dim=c_mid,
            use_dustbin=use_dustbin,
            use_dual_softmax_cycle=use_dual_softmax_cycle,
        )
        self.adj_corr_mid: AdjacentFrameCostVolume | None = (
            AdjacentFrameCostVolume(feat_dim=c_mid, radius=radius, out_dim=out_dim, bidir=bidir_adj)
            if self.use_adj
            else None
        )
        mid_in_dim = (11 + c_mid) + ((out_dim + 4) if self.use_adj else 0)
        self.mid_out_norm = RMSNorm(mid_in_dim, eps=eps)
        self.mid_out_norm.weight._no_weight_decay = True  # type: ignore[attr-defined]
        self.mid_proj_back = nn.Linear(mid_in_dim, d_in, bias=False)
        nn.init.normal_(self.mid_proj_back.weight, std=min(0.02, 1.0 / math.sqrt(float(mid_in_dim))))
        self.gamma_mid = nn.Parameter(torch.full((1, 1, 1, 1, d_in), 0.05))
        self.gamma_mid._no_weight_decay = True  # type: ignore[attr-defined]

    def forward(
        self,
        x: torch.Tensor,
        prompt_mask: torch.Tensor,
        *,
        return_corr_aux: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any] | None]:
        """Return `(delta_x, u_flow_mid, occ_stats_mid, corr_aux_mid)`."""
        phi_mid = self.mid_to_corr(self.mid_q_norm(x))
        ck = _get_corr_kernels()
        if ck is not None and hasattr(ck, "l2_normalize_last_fast"):
            phi_mid_n = ck.l2_normalize_last_fast(phi_mid, phi_mid.dtype)
        else:
            phi_mid_n = F.normalize(phi_mid.float(), p=2.0, dim=-1, eps=1e-6).to(dtype=phi_mid.dtype)
        cv = self.anchor_cv_mid(
            phi_mid_n,
            prompt_mask,
            compute_f_warp=True,
            pre_normalized=True,
            return_corr_aux=return_corr_aux,
        )
        feats: list[torch.Tensor] = [cv["dense"]]
        if self.adj_corr_mid is not None:
            e_adj, adj_aux = self.adj_corr_mid(phi_mid_n, pre_normalized=True)
            feats.extend([e_adj, adj_aux])
        if (
            ck is not None
            and hasattr(ck, "triton_concat_rmsnorm")
            and feats[0].is_cuda
            and 2 <= len(feats) <= 5
            and sum(int(t.shape[-1]) for t in feats) <= 2048
            and not self.mid_out_norm._forward_hooks
        ):
            mid_normed = ck.triton_concat_rmsnorm(feats, self.mid_out_norm.weight, float(self.mid_out_norm.eps))
        else:
            mid_normed = self.mid_out_norm(torch.cat(feats, dim=-1))
        delta_x = torch.tanh(self.gamma_mid.to(dtype=x.dtype)) * self.mid_proj_back(mid_normed)
        return delta_x, cv["u_flow"], cv["occ_stats"], cv.get("corr_aux")


class CorrHyena4DV2(BaseVOSModel):
    """Gen 5 Family 1: `CorrHyena-4D v2` (`1792x12` & `2048x8`, `n_prefix=8` 100% MXFP8, `AllPairsAnchorCostVolumeV2`,
    `MidTrunkDualCorrBlock`, `ResFormer v0_resid`, `FlowGuidedS8AnchorCorr`, `SobelBoundaryConvexUpsample2x`, optional `mHC-2`).
    """

    def __init__(self, config: VOSModelConfig) -> None:
        super().__init__()
        self.config = config
        assert len(config.layer_pattern) == config.n_layers
        hp = config.img_size // config.patch_size
        wp = config.img_size // config.patch_size
        l_cache = (max(2, config.t_len), max(2, hp), max(2, wp))

        self.stem = HighResBoundaryStem(c2=config.stem_c2, c4=config.stem_c4, norm_type=config.stem_norm)
        self.patch_embed = PromptPatchEmbed(config.d_model, patch_size=config.patch_size)

        if config.delta_num_anchors > 0:
            self.anchor_tok: PromptAnchorTokenizer | None = PromptAnchorTokenizer(
                c4=config.stem_c4,
                trunk_dim=config.d_model,
                dec_dim=None,
                num_anchors=config.delta_num_anchors,
                eps=config.rms_norm_eps,
            )
        else:
            self.anchor_tok = None

        if config.num_registers > 0:
            if "A" not in config.layer_pattern:
                raise ValueError("num_registers > 0 requires at least one 'A' (FlashAttention3D) block")
            self.registers: nn.Parameter | None = nn.Parameter(
                torch.randn(1, int(config.num_registers), config.d_model) * 0.02
            )
            self.registers._no_weight_decay = True  # type: ignore[attr-defined]
        else:
            self.register_parameter("registers", None)

        c_feat = int(config.corr_feat_dim)
        c_out = int(config.corr_out_dim)
        self.corr_enc = nn.Sequential(
            ConvGNAct(config.stem_c4, c_feat, k=3, stride=2, padding=1, norm_type=config.stem_norm),
            ConvNeXtBlock2D(c_feat, expand=2, norm_type=config.stem_norm),
            ConvGNAct(c_feat, c_feat, k=3, stride=2, padding=1, norm_type=config.stem_norm),
        )
        self.anchor_cv_in = AllPairsAnchorCostVolumeV2(
            feat_dim=c_feat,
            use_dustbin=bool(config.corr_dustbin),
            use_dual_softmax_cycle=bool(config.corr_dual_softmax_cycle),
        )
        self.adj_corr_in = AdjacentFrameCostVolume(
            feat_dim=c_feat,
            radius=config.corr_radius,
            out_dim=c_out,
            bidir=bool(config.corr_bidir_adj),
        )
        in_corr_dim = (11 + c_feat) + (c_out + 4)  # 463 for c_feat=192, c_out=256
        self.corr_in_norm = RMSNorm(in_corr_dim, eps=config.rms_norm_eps)
        self.corr_in_norm.weight._no_weight_decay = True  # type: ignore[attr-defined]
        self.corr_to_trunk = nn.Linear(in_corr_dim, config.d_model, bias=False)
        nn.init.normal_(self.corr_to_trunk.weight, std=min(0.02, 1.0 / math.sqrt(float(in_corr_dim))))
        self.gamma_in = nn.Parameter(torch.full((1, 1, 1, 1, config.d_model), 0.1))
        self.gamma_in._no_weight_decay = True  # type: ignore[attr-defined]

        # Mid-trunk dual-time correspondence re-query
        self.corr_mid_requery = bool(config.corr_mid_requery)
        self.mid_requery_idx = max(0, config.n_layers // 2 - 1)
        if self.corr_mid_requery:
            self.mid_corr_block: MidTrunkDualCorrBlock | None = MidTrunkDualCorrBlock(
                d_in=config.d_model,
                c_mid=int(config.corr_mid_dim),
                radius=config.corr_radius,
                out_dim=int(config.corr_mid_out_dim),
                use_adj=bool(config.corr_mid_adj),
                bidir_adj=bool(config.corr_bidir_adj),
                use_dustbin=bool(config.corr_dustbin),
                use_dual_softmax_cycle=bool(config.corr_dual_softmax_cycle),
                eps=config.rms_norm_eps,
            )
        else:
            self.mid_corr_block = None

        trunk_film: Literal["none", "patch_mean", "prompt_fg"] = (
            "none" if config.film_mode == "auto" else config.film_mode
        )
        self.first_a_idx = next((i for i, k in enumerate(config.layer_pattern) if k == "A"), -1)
        self.use_value_resid = bool(config.use_value_resid) and (self.first_a_idx >= 0)
        L_denom = max(1, config.n_layers - 1)
        self.blocks = nn.ModuleList(
            [
                VOSHybridBlock(
                    d_model=config.d_model,
                    d_ff=config.d_ff,
                    kind=kind,  # type: ignore[arg-type]
                    l_cache=l_cache,
                    mlp_type=config.mlp_type,
                    head_dim=config.head_dim,
                    qk_norm=config.qk_norm,
                    use_3d_rope=config.use_3d_rope,
                    temporal_rope=config.temporal_rope,
                    rope_mode=config.rope_mode,
                    fov_norm_rope=config.fov_norm_rope,
                    kernel_hidden_dim=config.kernel_hidden_dim,
                    kernel_num_layers=config.kernel_num_layers,
                    num_blocks=config.num_blocks,
                    film_mode=trunk_film,
                    film_hidden_dim=config.film_hidden_dim,
                    film_weight_decay=config.film_weight_decay,
                    causal_temporal=config.causal_temporal,
                    spatial_temporal_mode=config.spatial_temporal_mode,
                    kernel_groups=config.kernel_groups,
                    short_conv_mode=config.short_conv_mode,
                    out_linear_lr_scale=config.out_linear_lr_scale,
                    use_value_resid=self.use_value_resid and (kind == "A") and (bi > self.first_a_idx),
                    asym_kv_pool=bool(config.asym_kv_pool) and (kind == "A"),
                    asym_kv_min_hw=int(config.asym_kv_min_hw),
                    use_fp8_sdpa=bool(config.use_fp8_sdpa) and (kind == "A"),
                    use_m3=bool(config.use_m3) and (kind == "G"),
                    yaad_heads=int(config.yaad_heads),
                    yaad_ns_steps=int(config.yaad_ns_steps),
                    yaad_huber_mode=config.yaad_huber_mode,
                    drop_path=config.drop_path_rate * (float(bi) / float(L_denom)),
                    rms_norm_eps=config.rms_norm_eps,
                    hyena_backend=config.hyena_backend,
                )
                for bi, kind in enumerate(config.layer_pattern)
            ]
        )

        self.use_mhc2 = bool(config.use_mhc2)
        self.mhc2_mixers: nn.ModuleList | None = (
            nn.ModuleList([MHC2ResidualMix() for _ in range(config.n_layers)]) if self.use_mhc2 else None
        )
        if bool(config.use_sprint_vos):
            from second_opt.vos.sprint_vos import SprintConfig, SprintDenseResidualFusion

            self._sprint_cfg: Any = SprintConfig(
                keep_ratio=float(config.sprint_keep_ratio),
                salient_frac=float(config.sprint_salient_frac),
                dense_init_gamma=float(config.sprint_dense_init_gamma),
                active=True,
            )
            self.sprint_fusion: nn.Module | None = SprintDenseResidualFusion(
                config.d_model,
                eps=float(config.rms_norm_eps),
                init_gamma=float(config.sprint_dense_init_gamma),
            )
        else:
            self._sprint_cfg = None
            self.sprint_fusion = None
        self._last_sprint_info: dict[str, Any] = {}

        self.norm_f = RMSNorm(config.d_model, eps=config.rms_norm_eps)
        self.norm_f.weight._no_weight_decay = True  # type: ignore[attr-defined]

        L = config.n_layers
        if bool(config.two_tap_decoder) and L >= 2:
            mid_tap = max(0, L // 2 - 1)
            last_tap = L - 1
            if mid_tap == last_tap:
                mid_tap = max(0, last_tap - 1)
            self.tap_indices = sorted({mid_tap, last_tap})
        else:
            self.tap_indices = sorted(
                {
                    max(0, L // 4 - 1),
                    max(0, L // 2 - 1),
                    max(0, (3 * L) // 4 - 1),
                    L - 1,
                }
            )
        self._use_flat_reg_concat: bool = True
        self._pre_trunk_wait_fn: Any = None
        occ_stats_dim = 16 if self.corr_mid_requery else 8
        self.decoder = SimpleFPNSkipDecoderV2(
            d_model=config.d_model,
            n_taps=len(self.tap_indices),
            dec_dim=config.dec_dim,
            c2=config.stem_c2,
            c4=config.stem_c4,
            patch_size=config.patch_size,
            use_dual_path_s4=config.use_dual_path_s4,
            use_convex_upsample=config.use_convex_upsample,
            use_s2_convex_up=config.use_s2_convex_up,
            use_s8_anchor_corr=config.use_s8_anchor_corr,
            use_sobel_boundary=config.use_sobel_boundary,
            occ_stats_dim=occ_stats_dim,
            use_s8_aux=config.use_s8_aux,
            occ_detach_trunk=bool(config.occ_detach_trunk),
            norm_type=config.stem_norm,
            use_devos_skip=bool(config.use_devos_skip),
            devos_n_points=int(config.devos_n_points),
            devos_max_offset_px=float(config.devos_max_offset_px),
            use_iter_corr_2pass=bool(config.use_iter_corr_2pass),
            iter_corr_dim=int(config.iter_corr_dim),
            iter_corr_radius=int(config.iter_corr_radius),
            use_pixelshuffle_4x=bool(config.use_pixelshuffle_4x),
            use_fast_2tap_v2=bool(config.use_fast_2tap_v2),
            fast_2tap_slim_s2=bool(config.fast_2tap_slim_s2),
            fast_2tap_d2=int(config.fast_2tap_d2),
            use_fast_ic2=bool(config.use_fast_ic2),
            use_hr64_ridgelda=bool(config.use_hr64_ridgelda),
            hr64_lda_dim=int(config.hr64_lda_dim),
            use_s8_win_fusion=bool(config.use_s8_win_fusion),
            s8_win_dim=int(config.s8_win_dim),
            use_ring_proto=bool(config.use_ring_proto),
            use_occ_head_v2=bool(config.use_occ_head_v2),
        )
        self.pointrend_head: PointRendHead | None = (
            PointRendHead(
                d2=max(32, config.dec_dim // 4),
                d4=max(64, config.dec_dim // 2),
                hidden=int(config.pointrend_hidden),
                n_pts_train=int(config.pointrend_train_pts),
                n_pts_eval=int(config.pointrend_eval_pts),
                train_band_thresh=float(config.pointrend_train_band),
                eval_unc_thresh=float(config.pointrend_eval_unc_thresh),
                eval_occ_thresh=float(config.pointrend_eval_occ_thresh),
            )
            if bool(config.use_pointrend)
            else None
        )

        for blk in self.blocks:
            _init_vos_block_weights(blk, config.d_model, config.n_layers)

    def compile_blocks(self, mode: str = "default") -> None:
        for i in range(len(self.blocks)):
            self.blocks[i] = torch.compile(self.blocks[i], mode=mode)

    def iter_matrix_blocks(self) -> list[tuple[int, str, nn.Module]]:
        return [(i, f"blocks.{i}", getattr(b, "_orig_mod", b)) for i, b in enumerate(self.blocks)]

    def _run_block(
        self,
        blk: nn.Module,
        x_in: torch.Tensor,
        regs: torch.Tensor | None,
        prompt_mask: torch.Tensor,
        v0: torch.Tensor | None,
        need_v0: bool,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        use_ckpt = bool(self.config.grad_checkpoint and self.training)
        if regs is None:
            if need_v0:
                if use_ckpt:
                    x_out, v_cap = grad_ckpt(
                        lambda t_i, pm_i, b=blk: (lambda r: (r[0], r[1][1]))(
                            b(t_i, prompt_mask=pm_i, return_kv=True)
                        ),
                        x_in,
                        prompt_mask,
                        use_reentrant=False,
                    )
                    return x_out, None, v_cap
                x_out, kv = blk(x_in, prompt_mask=prompt_mask, return_kv=True)
                return x_out, None, (kv[1] if kv is not None else None)
            if use_ckpt:
                if v0 is not None and getattr(blk, "use_value_resid", False):
                    x_out = grad_ckpt(
                        lambda t_i, pm_i, v0_i, b=blk: b(t_i, prompt_mask=pm_i, v0_resid=v0_i),
                        x_in,
                        prompt_mask,
                        v0,
                        use_reentrant=False,
                    )
                else:
                    x_out = grad_ckpt(
                        lambda t_i, pm_i, b=blk: b(t_i, prompt_mask=pm_i),
                        x_in,
                        prompt_mask,
                        use_reentrant=False,
                    )
                return x_out, None, v0
            x_out = blk(x_in, prompt_mask=prompt_mask, v0_resid=v0)
            return x_out, None, v0

        if need_v0:
            if use_ckpt:
                x_out, r_out, v_cap = grad_ckpt(
                    lambda t_i, r_i, pm_i, b=blk: (lambda r: (r[0], r[1], r[2][1]))(
                        b(t_i, prompt_mask=pm_i, registers=r_i, return_kv=True)
                    ),
                    x_in,
                    regs,
                    prompt_mask,
                    use_reentrant=False,
                )
                return x_out, r_out, v_cap
            x_out, r_out, kv = blk(x_in, prompt_mask=prompt_mask, registers=regs, return_kv=True)
            return x_out, r_out, (kv[1] if kv is not None else None)
        if use_ckpt:
            if v0 is not None and getattr(blk, "use_value_resid", False):
                x_out, r_out = grad_ckpt(
                    lambda t_i, r_i, pm_i, v0_i, b=blk: b(
                        t_i, prompt_mask=pm_i, registers=r_i, v0_resid=v0_i
                    ),
                    x_in,
                    regs,
                    prompt_mask,
                    v0,
                    use_reentrant=False,
                )
            else:
                x_out, r_out = grad_ckpt(
                    lambda t_i, r_i, pm_i, b=blk: b(t_i, prompt_mask=pm_i, registers=r_i),
                    x_in,
                    regs,
                    prompt_mask,
                    use_reentrant=False,
                )
            return x_out, r_out, v0
        x_out, r_out = blk(x_in, prompt_mask=prompt_mask, registers=regs, v0_resid=v0)
        return x_out, r_out, v0

    def _run_flat_register_block(
        self,
        blk: nn.Module,
        x_cat: torch.Tensor,
        grid_thw: tuple[int, int, int],
        R: int,
        v0: torch.Tensor | None,
        need_v0: bool,
        prompt_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Run a `'G'`, `'Y'`, or `'A'` `VOSHybridBlock` directly on flat `[B, R + L, C]` tokens (`S5b`)."""
        use_ckpt = bool(self.config.grad_checkpoint and self.training)
        orig_blk = getattr(blk, "_orig_mod", blk)
        pass_pm = prompt_mask is not None and getattr(orig_blk, "kind", None) == "Y"
        if not use_ckpt:
            if need_v0:
                out_cat, kv = orig_blk.forward_flat_registers(
                    x_cat,
                    grid_thw=grid_thw,
                    n_prefix_tokens=R,
                    prompt_mask=(prompt_mask if pass_pm else None),
                    return_kv=True,
                )
                return out_cat, (kv[1] if kv is not None else None)
            out_cat = orig_blk.forward_flat_registers(
                x_cat,
                grid_thw=grid_thw,
                n_prefix_tokens=R,
                prompt_mask=(prompt_mask if pass_pm else None),
                v0_resid=v0,
                return_kv=False,
            )
            return out_cat, v0

        if need_v0:
            out_cat, v_cap = grad_ckpt(
                lambda xc_i, b=orig_blk: (lambda r: (r[0], r[1][1]))(
                    b.forward_flat_registers(xc_i, grid_thw=grid_thw, n_prefix_tokens=R, return_kv=True)
                ),
                x_cat,
                use_reentrant=False,
            )
            return out_cat, v_cap
        if v0 is not None and getattr(orig_blk, "use_value_resid", False):
            out_cat = grad_ckpt(
                lambda xc_i, v0_i, b=orig_blk: b.forward_flat_registers(
                    xc_i, grid_thw=grid_thw, n_prefix_tokens=R, v0_resid=v0_i, return_kv=False
                ),
                x_cat,
                v0,
                use_reentrant=False,
            )
            return out_cat, v0
        if pass_pm:
            out_cat = grad_ckpt(
                lambda xc_i, pm_i, b=orig_blk: b.forward_flat_registers(
                    xc_i, grid_thw=grid_thw, n_prefix_tokens=R, prompt_mask=pm_i, return_kv=False
                ),
                x_cat,
                prompt_mask,
                use_reentrant=False,
            )
            return out_cat, v0
        out_cat = grad_ckpt(
            lambda xc_i, b=orig_blk: b.forward_flat_registers(
                xc_i, grid_thw=grid_thw, n_prefix_tokens=R, return_kv=False
            ),
            x_cat,
            use_reentrant=False,
        )
        return out_cat, v0

    def forward(
        self,
        frames_rgb: torch.Tensor,
        prompt_mask: torch.Tensor,
        *,
        return_aux: bool = False,
    ) -> dict[str, Any]:
        B, T = frames_rgb.shape[0], frames_rgb.shape[1]
        H, W = frames_rgb.shape[-2], frames_rgb.shape[-1]
        f_s2, f_s4 = self.stem(frames_rgb, prompt_mask)
        x = self.patch_embed(frames_rgb, prompt_mask)  # (B, T, Hp, Wp, D)
        Hp, Wp = x.shape[2], x.shape[3]

        # Build n_prefix = 4 PromptAnchors + 4 Registers = 8 (exact MXFP8 M%32==0 at 384^2 & 512^2!)
        meta_parts: list[torch.Tensor] = []
        if self.anchor_tok is not None:
            f_s4_t0 = f_s4.view(B, T, f_s4.shape[1], f_s4.shape[2], f_s4.shape[3])[:, 0]
            meta_parts.append(self.anchor_tok.encode(f_s4_t0, prompt_mask).to(dtype=x.dtype))
        if self.registers is not None:
            meta_parts.append(self.registers.expand(B, -1, -1).to(dtype=x.dtype))
        regs: torch.Tensor | None = torch.cat(meta_parts, dim=1) if meta_parts else None

        # Input-level dual-time correspondence v2 (shared phi_n!)
        phi_map = self.corr_enc(f_s4)
        if phi_map.shape[-2:] != (Hp, Wp):
            phi_map = F.interpolate(phi_map, size=(Hp, Wp), mode="bilinear", align_corners=False)
        phi_in = phi_map.view(B, T, -1, Hp, Wp).permute(0, 1, 3, 4, 2).contiguous()
        phi_in_n = F.normalize(phi_in.float(), p=2.0, dim=-1, eps=1e-6).to(dtype=phi_in.dtype)

        cv_in = self.anchor_cv_in(
            phi_in_n, prompt_mask, compute_f_warp=True, pre_normalized=True, return_corr_aux=return_aux
        )
        e_adj_in, adj_aux_in = self.adj_corr_in(phi_in_n, pre_normalized=True)
        corr_cat = torch.cat([cv_in["dense"], e_adj_in, adj_aux_in], dim=-1)
        x = x + torch.tanh(self.gamma_in.to(dtype=x.dtype)) * self.corr_to_trunk(self.corr_in_norm(corr_cat))

        corr_aux_list: list[dict[str, Any]] = []
        if return_aux and "corr_aux" in cv_in:
            corr_aux_list.append(cv_in["corr_aux"])
        u_flow_s16: torch.Tensor = cv_in["u_flow"]
        occ_stats_in: torch.Tensor = cv_in["occ_stats"]
        occ_stats_mid: torch.Tensor | None = None

        taps: list[torch.Tensor] = []
        tap_set = set(self.tap_indices)
        v0: torch.Tensor | None = None
        n_blocks = len(self.blocks)
        N_sp = Hp * Wp
        R = int(regs.shape[1]) if regs is not None else 0
        L_tok = T * N_sp
        C_dim = x.shape[-1]

        # Pre-trunk SPRINT token selection runs BEFORE `_pre_trunk_wait_fn()` for extra async W3-4 overlap!
        use_sprint = False
        keep_idx_tail: torch.Tensor | None = None
        rev_idx_tail: torch.Tensor | None = None
        K_t = N_sp
        if self.sprint_fusion is not None and self._sprint_cfg is not None:
            from second_opt.vos.sprint_vos import (
                build_sprint_rev_idx,
                gather_spatial_only,
                gather_sprint_rope,
                gather_sprint_tokens,
                run_sparse_block,
                select_sprint_tokens,
                should_use_sprint,
            )

            use_sprint = should_use_sprint(
                self._sprint_cfg,
                training=self.training,
                n_blocks=n_blocks,
                T=T,
                N=N_sp,
                use_mhc2=self.use_mhc2,
            )
            if use_sprint:
                keep_idx_tail, K_t = select_sprint_tokens(
                    cv_in,
                    adj_aux_in,
                    prompt_mask,
                    keep_ratio=self._sprint_cfg.keep_ratio,
                    salient_frac=self._sprint_cfg.salient_frac,
                )
                rev_idx_tail = build_sprint_rev_idx(keep_idx_tail, N_sp)

        if self._pre_trunk_wait_fn is not None:
            self._pre_trunk_wait_fn()

        if self.use_mhc2 and self.mhc2_mixers is not None:
            s0, s1 = x, x
            x_dense_0 = x
            for idx, blk in enumerate(self.blocks):
                mhc = self.mhc2_mixers[idx]
                x_in = mhc.read(s0, s1)
                need_v0 = self.use_value_resid and (idx == self.first_a_idx)
                x_blk, regs, v0 = self._run_block(blk, x_in, regs, prompt_mask, v0, need_v0)
                s0, s1 = mhc.mix_and_write(s0, s1, x_blk - x_in)
                if idx == 0:
                    x_dense_0 = 0.5 * (s0 + s1)
                if self.mid_corr_block is not None and idx == self.mid_requery_idx:
                    x_mid = 0.5 * (s0 + s1)
                    dx_mid, uf_m, os_m, caux_m = self.mid_corr_block(
                        x_mid, prompt_mask, return_corr_aux=return_aux
                    )
                    s0 = s0 + dx_mid
                    s1 = s1 + dx_mid
                    u_flow_s16 = uf_m
                    occ_stats_mid = os_m
                    if return_aux and caux_m is not None:
                        corr_aux_list.append(caux_m)
                if self.sprint_fusion is not None and idx == n_blocks - 2:
                    s0 = self.sprint_fusion.fuse_before_final_block(s0, x_dense_0, sparse_used=False)
                    s1 = self.sprint_fusion.fuse_before_final_block(s1, x_dense_0, sparse_used=False)
                if idx in tap_set:
                    x_tap = 0.5 * (s0 + s1)
                    taps.append(self.norm_f(x_tap) if idx == n_blocks - 1 else x_tap)
        elif use_sprint:
            assert self.sprint_fusion is not None and keep_idx_tail is not None and rev_idx_tail is not None
            use_ckpt = bool(self.config.grad_checkpoint and self.training)
            self._last_sprint_info = {
                "sparse_active": True,
                "L_full": R + L_tok,
                "L_sub": R + N_sp + (T - 1) * K_t,
                "N": N_sp,
                "K_t": K_t,
                "keep_idx_tail": keep_idx_tail,
            }
            # 1. Block 0: 100% dense
            need_v0_0 = self.use_value_resid and (0 == self.first_a_idx)
            x, regs, v0 = self._run_block(self.blocks[0], x, regs, prompt_mask, v0, need_v0_0)
            x_dense_highway = x
            if 0 in tap_set:
                taps.append(x)

            # 2. Middle blocks `blocks[1..n_blocks-2]` on sparse `[B, L_sub, D]`
            x_sub: torch.Tensor = gather_sprint_tokens(x, regs, keep_idx_tail)
            rope_sub_cache: dict[tuple[Any, ...], tuple[torch.Tensor, torch.Tensor]] = {}
            for idx in range(1, n_blocks - 1):
                blk = self.blocks[idx]
                need_v0 = self.use_value_resid and (idx == self.first_a_idx)
                orig_blk = getattr(blk, "_orig_mod", blk)
                blk_kind = getattr(orig_blk, "kind", "H")
                if blk_kind == "H":
                    regs = x_sub[:, :R] if R > 0 else None
                    x_full = self.sprint_fusion.scatter_sparse_to_dense(
                        x_sub[:, R:],
                        x_dense_highway,
                        keep_idx_tail,
                        rev_idx_tail=rev_idx_tail,
                        use_mask_token=True,
                    )
                    x_full, regs, v0 = self._run_block(blk, x_full, regs, prompt_mask, v0, need_v0)
                    x_dense_highway = x_full
                    x_sub = gather_sprint_tokens(x_full, regs, keep_idx_tail)
                else:
                    mixer = getattr(orig_blk, "mixer", None)
                    if blk_kind == "G" and getattr(mixer, "use_2d_rope", False):
                        cos_sub, sin_sub = gather_sprint_rope(
                            mixer, (T, Hp, Wp), keep_idx_tail, x_sub.device, rope_sub_cache
                        )
                    elif blk_kind == "A" and getattr(mixer, "use_3d_rope", False):
                        cos_sub, sin_sub = gather_sprint_rope(
                            mixer, (T, Hp, Wp), keep_idx_tail, x_sub.device, rope_sub_cache
                        )
                    else:
                        cos_sub = sin_sub = None
                    x_sub, v0 = run_sparse_block(
                        blk,
                        x_sub,
                        T=T,
                        N=N_sp,
                        K_t=K_t,
                        R=R,
                        cos_sub=cos_sub,
                        sin_sub=sin_sub,
                        v0=v0,
                        need_v0=need_v0,
                        use_ckpt=use_ckpt,
                    )

                cached_dense_at_idx: torch.Tensor | None = None
                if self.mid_corr_block is not None and idx == self.mid_requery_idx:
                    x_mid = self.sprint_fusion.scatter_sparse_to_dense(
                        x_sub[:, R:],
                        x_dense_highway,
                        keep_idx_tail,
                        rev_idx_tail=rev_idx_tail,
                        use_mask_token=False,
                    )
                    dx_mid, uf_m, os_m, caux_m = self.mid_corr_block(
                        x_mid, prompt_mask, return_corr_aux=return_aux
                    )
                    dx_kept = gather_spatial_only(dx_mid, keep_idx_tail)
                    x_sub = torch.cat([x_sub[:, :R], x_sub[:, R:] + dx_kept], dim=1) if R > 0 else (x_sub + dx_kept)
                    x_dense_highway = x_dense_highway + dx_mid
                    cached_dense_at_idx = x_mid + dx_mid
                    u_flow_s16 = uf_m
                    occ_stats_mid = os_m
                    if return_aux and caux_m is not None:
                        corr_aux_list.append(caux_m)

                if idx in tap_set:
                    if cached_dense_at_idx is not None:
                        taps.append(cached_dense_at_idx)
                    else:
                        taps.append(
                            self.sprint_fusion.scatter_sparse_to_dense(
                                x_sub[:, R:],
                                x_dense_highway,
                                keep_idx_tail,
                                rev_idx_tail=rev_idx_tail,
                                use_mask_token=False,
                            )
                        )

            # 3. Sparse-Dense Residual Fusion -> Dense Final Block `blocks[n_blocks - 1]`
            regs = x_sub[:, :R] if R > 0 else None
            x_scattered = self.sprint_fusion.scatter_sparse_to_dense(
                x_sub[:, R:],
                x_dense_highway,
                keep_idx_tail,
                rev_idx_tail=rev_idx_tail,
                use_mask_token=True,
            )
            x_last_in = self.sprint_fusion.fuse_before_final_block(x_scattered, x_dense_highway, sparse_used=True)
            last_idx = n_blocks - 1
            blk_last = self.blocks[last_idx]
            need_v0_last = self.use_value_resid and (last_idx == self.first_a_idx)
            v0_last = v0 if (v0 is not None and v0.shape[1] == R + L_tok) else None
            x_last, regs, _ = self._run_block(blk_last, x_last_in, regs, prompt_mask, v0_last, need_v0_last)
            if self.training and v0_last is None and getattr(getattr(blk_last, "_orig_mod", blk_last), "use_value_resid", False):
                v_logit_last = getattr(getattr(blk_last, "_orig_mod", blk_last), "v_resid_logit", None)
                if isinstance(v_logit_last, torch.Tensor) and v_logit_last.requires_grad:
                    x_last = x_last + (v_logit_last.sum().to(dtype=x_last.dtype) * 0.0)
            if last_idx in tap_set:
                taps.append(self.norm_f(x_last))
        else:
            # S5b flat register-concat dense path (also used for SPRINT dense cooldown / eval / odd grids!)
            use_flat = bool(getattr(self, "_use_flat_reg_concat", True)) and regs is not None
            x_cat: torch.Tensor | None = None
            x_dense_highway_d: torch.Tensor | None = None
            for idx, blk in enumerate(self.blocks):
                need_v0 = self.use_value_resid and (idx == self.first_a_idx)
                orig_blk = getattr(blk, "_orig_mod", blk)
                blk_kind = getattr(orig_blk, "kind", "H")
                if self.sprint_fusion is not None and idx == n_blocks - 1 and x_dense_highway_d is not None:
                    if x_cat is not None:
                        regs = x_cat[:, :R]
                        x = x_cat[:, R:].view(B, T, Hp, Wp, C_dim)
                        x_cat = None
                    x = self.sprint_fusion.fuse_before_final_block(x, x_dense_highway_d, sparse_used=False)
                if not use_flat or blk_kind == "H" or not hasattr(orig_blk, "forward_flat_registers"):
                    if x_cat is not None:
                        regs = x_cat[:, :R]
                        x = x_cat[:, R:].view(B, T, Hp, Wp, C_dim)
                        x_cat = None
                    x, regs, v0 = self._run_block(blk, x, regs, prompt_mask, v0, need_v0)
                else:
                    if x_cat is None:
                        assert regs is not None
                        x_cat = torch.cat([regs, x.reshape(B, L_tok, C_dim)], dim=1)
                    x_cat, v0 = self._run_flat_register_block(
                        blk, x_cat, (T, Hp, Wp), R, v0, need_v0, prompt_mask=prompt_mask
                    )
                if self.sprint_fusion is not None and idx == 0:
                    x_dense_highway_d = x_cat[:, R:].view(B, T, Hp, Wp, C_dim) if x_cat is not None else x
                if self.mid_corr_block is not None and idx == self.mid_requery_idx:
                    if x_cat is not None:
                        regs = x_cat[:, :R]
                        x = x_cat[:, R:].view(B, T, Hp, Wp, C_dim)
                        if self.sprint_fusion is not None:
                            x = x.contiguous()
                        x_cat = None
                    dx_mid, uf_m, os_m, caux_m = self.mid_corr_block(
                        x, prompt_mask, return_corr_aux=return_aux
                    )
                    x = x + dx_mid
                    if x_dense_highway_d is not None:
                        x_dense_highway_d = x_dense_highway_d + dx_mid
                    u_flow_s16 = uf_m
                    occ_stats_mid = os_m
                    if return_aux and caux_m is not None:
                        corr_aux_list.append(caux_m)
                if idx in tap_set:
                    x_tap = x_cat[:, R:].view(B, T, Hp, Wp, C_dim) if x_cat is not None else x
                    if self.sprint_fusion is not None and not x_tap.is_contiguous():
                        x_tap = x_tap.contiguous()
                    taps.append(self.norm_f(x_tap) if idx == n_blocks - 1 else x_tap)

        if not use_sprint and self.sprint_fusion is not None:
            self._last_sprint_info = {
                "sparse_active": False,
                "L_full": R + L_tok,
                "L_sub": R + L_tok,
                "N": N_sp,
                "K_t": N_sp,
                "keep_idx_tail": None,
            }

        occ_stats = (
            torch.cat([occ_stats_in, occ_stats_mid], dim=-1)
            if occ_stats_mid is not None
            else occ_stats_in
        )
        need_pr = getattr(self, "pointrend_head", None) is not None
        out = self.decoder(
            taps,
            f_s2,
            f_s4,
            (H, W),
            prompt_mask=prompt_mask,
            return_aux=return_aux,
            frames_rgb=frames_rgb,
            u_flow_s16=u_flow_s16,
            occ_stats=occ_stats,
            return_feats=need_pr,
        )
        if need_pr and self.pointrend_head is not None:
            dec_f2 = out.pop("_f2")
            dec_f4 = out.pop("_f4")
            sobel_mag = out.pop("_sobel_mag", None)
            pr_out = self.pointrend_head(
                out["mask_logits"],
                dec_f2,
                dec_f4,
                frames_rgb,
                sobel_mag=sobel_mag,
                occ_logits=out["occ_logits"],
            )
            out["mask_logits"] = pr_out["mask_logits"]
            if "point_logits" in pr_out:
                out["point_logits"] = pr_out["point_logits"]
                out["point_coords"] = pr_out["point_coords"]
                if "point_valid" in pr_out:
                    out["point_valid"] = pr_out["point_valid"]
        if return_aux and corr_aux_list:
            out["corr_aux"] = corr_aux_list
        return out

    def estimate_fwd_flops(self, t_len: int, height: int, width: int) -> float:
        p = self.config.patch_size
        hw = float((height // p) * (width // p))
        n_tok = float(t_len) * hw
        n_pre = float(self.config.num_registers + self.config.delta_num_anchors)
        d = float(self.config.d_model)
        dff = float(self.config.d_ff)
        mlp_mul = 3.0 if self.config.mlp_type == "swiglu" else 2.0
        n_h = sum(1 for k in self.config.layer_pattern if k == "H")
        n_g = sum(1 for k in self.config.layer_pattern if k == "G")
        n_a = sum(1 for k in self.config.layer_pattern if k == "A")
        mat_per_blk = 4.0 * d * d + mlp_mul * d * dff
        l_q = n_tok + n_pre
        l_kv = (n_pre + hw + max(0.0, float(t_len - 1)) * (hw * 0.25)) if self.config.asym_kv_pool else l_q
        fa_lin = 2.0 * d * d * (l_q + l_kv) + mlp_mul * d * dff * l_q
        fwd_lin = 2.0 * (n_h + n_g) * mat_per_blk * n_tok + 2.0 * n_a * fa_lin
        fwd_fa = 4.0 * n_a * (l_q * l_kv) * d
        fwd_g = n_g * 4.0 * float(t_len) * hw * float(self.config.head_dim) * d
        m_pad = 4.0 * hw
        fwd_h = n_h * (
            t_len * 10.0 * m_pad * math.log2(max(m_pad, 2.0)) * d
            + 2.0 * hw * (t_len * (2 * t_len - 1)) * d
        )
        c_f = float(self.config.corr_feat_dim)
        c_o = float(self.config.corr_out_dim)
        k2 = float((2 * self.config.corr_radius + 1) ** 2)
        n_cv = 2.0 if self.config.corr_mid_requery else 1.0
        n_adj = 2.0 if (self.config.corr_mid_requery and self.config.corr_mid_adj) else 1.0
        fwd_corr = n_cv * (4.0 * float(t_len) * hw * hw * c_f) + n_adj * float(t_len) * hw * (2.0 * k2 * c_f + 2.0 * 9.0 * k2 * c_o)
        fwd_gen7 = 0.0
        if self.config.use_devos_skip:
            fwd_gen7 += 274.8e9 * (hw / 1024.0) * (float(t_len) / 8.0)
        if self.config.use_iter_corr_2pass:
            fwd_gen7 += 246.1e9 * (hw / 1024.0) * (float(t_len) / 8.0)
        return fwd_lin + fwd_fa + fwd_g + fwd_h + fwd_corr + fwd_gen7


class CorrHymba4D(BaseVOSModel):
    """Gen 5 Family 2: `CorrHymba-4D` — Parallel `HyenaND-2D1D (1024) || 2DS-RoPE FA (1024)` + `CLA-2` +
    `ResFormer v0_resid` fused with `CorrHyena-4D v2` dual-time correspondence, `FlowGuidedS8AnchorCorr`, & `SobelBoundaryConvexUpsample2x`.
    """

    def __init__(self, config: VOSModelConfig) -> None:
        super().__init__()
        self.config = config
        hp = config.img_size // config.patch_size
        wp = config.img_size // config.patch_size
        l_cache = (max(2, config.t_len), max(2, hp), max(2, wp))

        self.stem = HighResBoundaryStem(c2=config.stem_c2, c4=config.stem_c4)
        self.patch_embed = PromptPatchEmbed(config.d_model, patch_size=config.patch_size)

        if config.delta_num_anchors > 0:
            self.anchor_tok: PromptAnchorTokenizer | None = PromptAnchorTokenizer(
                c4=config.stem_c4,
                trunk_dim=config.d_model,
                dec_dim=None,
                num_anchors=config.delta_num_anchors,
                eps=config.rms_norm_eps,
            )
        else:
            self.anchor_tok = None

        if config.num_registers > 0:
            self.registers: nn.Parameter | None = nn.Parameter(
                torch.randn(1, int(config.num_registers), config.d_model) * 0.02
            )
            self.registers._no_weight_decay = True  # type: ignore[attr-defined]
        else:
            self.register_parameter("registers", None)

        c_feat = int(config.corr_feat_dim)
        c_out = int(config.corr_out_dim)
        self.corr_enc = nn.Sequential(
            ConvGNAct(config.stem_c4, c_feat, k=3, stride=2, padding=1),
            ConvNeXtBlock2D(c_feat, expand=2),
            ConvGNAct(c_feat, c_feat, k=3, stride=2, padding=1),
        )
        self.anchor_cv_in = AllPairsAnchorCostVolumeV2(
            feat_dim=c_feat,
            use_dustbin=bool(config.corr_dustbin),
            use_dual_softmax_cycle=bool(config.corr_dual_softmax_cycle),
        )
        self.adj_corr_in = AdjacentFrameCostVolume(
            feat_dim=c_feat,
            radius=config.corr_radius,
            out_dim=c_out,
            bidir=bool(config.corr_bidir_adj),
        )
        in_corr_dim = (11 + c_feat) + (c_out + 4)
        self.corr_in_norm = RMSNorm(in_corr_dim, eps=config.rms_norm_eps)
        self.corr_in_norm.weight._no_weight_decay = True  # type: ignore[attr-defined]
        self.corr_to_trunk = nn.Linear(in_corr_dim, config.d_model, bias=False)
        nn.init.normal_(self.corr_to_trunk.weight, std=min(0.02, 1.0 / math.sqrt(float(in_corr_dim))))
        self.gamma_in = nn.Parameter(torch.full((1, 1, 1, 1, config.d_model), 0.1))
        self.gamma_in._no_weight_decay = True  # type: ignore[attr-defined]

        # Mid-trunk dual corr placed at CLA-2 consumer boundary (idx=3 for L=8 -> right before KV-producer Block 4!)
        self.corr_mid_requery = bool(config.corr_mid_requery)
        self.mid_requery_idx = max(0, config.n_layers // 2 - 1)
        if self.corr_mid_requery:
            self.mid_corr_block: MidTrunkDualCorrBlock | None = MidTrunkDualCorrBlock(
                d_in=config.d_model,
                c_mid=int(config.corr_mid_dim),
                radius=config.corr_radius,
                out_dim=int(config.corr_mid_out_dim),
                use_adj=bool(config.corr_mid_adj),
                bidir_adj=bool(config.corr_bidir_adj),
                use_dustbin=bool(config.corr_dustbin),
                use_dual_softmax_cycle=bool(config.corr_dual_softmax_cycle),
                eps=config.rms_norm_eps,
            )
        else:
            self.mid_corr_block = None

        trunk_film: Literal["none", "patch_mean", "prompt_fg"] = (
            "none" if config.film_mode == "auto" else config.film_mode
        )
        cla_stride = max(1, int(config.hymba_cla_stride))
        L_denom = max(1, config.n_layers - 1)
        self.blocks = nn.ModuleList(
            [
                HymbaVOSBlock(
                    d_model=config.d_model,
                    d_h=config.hymba_d_h,
                    d_a=config.hymba_d_a,
                    d_ff=config.d_ff,
                    l_cache=l_cache,
                    is_kv_producer=(bi % cla_stride == 0),
                    use_value_resid=(bool(config.hymba_value_resid) and bool(config.use_value_resid))
                    and (bi % cla_stride == 0)
                    and (bi > 0),
                    rope_mode=config.rope_mode,
                    use_3d_rope=config.use_3d_rope,
                    temporal_rope=config.temporal_rope,
                    fov_norm_rope=config.fov_norm_rope,
                    kernel_groups=config.kernel_groups,
                    kernel_hidden_dim=config.kernel_hidden_dim,
                    kernel_num_layers=config.kernel_num_layers,
                    num_blocks=config.num_blocks,
                    short_conv_mode=config.short_conv_mode,
                    spatial_temporal_mode=config.spatial_temporal_mode,
                    film_mode=trunk_film,
                    film_hidden_dim=config.film_hidden_dim,
                    film_weight_decay=config.film_weight_decay,
                    out_linear_lr_scale=config.out_linear_lr_scale,
                    mlp_type=config.mlp_type,
                    head_dim=config.head_dim,
                    qk_norm=config.qk_norm,
                    drop_path=config.drop_path_rate * (float(bi) / float(L_denom)),
                    rms_norm_eps=config.rms_norm_eps,
                    hyena_backend=config.hyena_backend,
                )
                for bi in range(config.n_layers)
            ]
        )
        self.norm_f = RMSNorm(config.d_model, eps=config.rms_norm_eps)
        self.norm_f.weight._no_weight_decay = True  # type: ignore[attr-defined]

        L = config.n_layers
        self.tap_indices = sorted(
            {
                max(0, L // 4 - 1),
                max(0, L // 2 - 1),
                max(0, (3 * L) // 4 - 1),
                L - 1,
            }
        )
        occ_stats_dim = 16 if self.corr_mid_requery else 8
        self.decoder = SimpleFPNSkipDecoderV2(
            d_model=config.d_model,
            n_taps=len(self.tap_indices),
            dec_dim=config.dec_dim,
            c2=config.stem_c2,
            c4=config.stem_c4,
            patch_size=config.patch_size,
            use_dual_path_s4=config.use_dual_path_s4,
            use_convex_upsample=config.use_convex_upsample,
            use_s2_convex_up=config.use_s2_convex_up,
            use_s8_anchor_corr=config.use_s8_anchor_corr,
            use_sobel_boundary=config.use_sobel_boundary,
            occ_stats_dim=occ_stats_dim,
            use_s8_aux=config.use_s8_aux,
            occ_detach_trunk=bool(config.occ_detach_trunk),
        )
        self.pointrend_head: PointRendHead | None = (
            PointRendHead(
                d2=max(32, config.dec_dim // 4),
                d4=max(64, config.dec_dim // 2),
                hidden=int(config.pointrend_hidden),
                n_pts_train=int(config.pointrend_train_pts),
                n_pts_eval=int(config.pointrend_eval_pts),
                train_band_thresh=float(config.pointrend_train_band),
                eval_unc_thresh=float(config.pointrend_eval_unc_thresh),
                eval_occ_thresh=float(config.pointrend_eval_occ_thresh),
            )
            if bool(config.use_pointrend)
            else None
        )

        for blk in self.blocks:
            _init_vos_block_weights(blk, config.d_model, config.n_layers)

    def compile_blocks(self, mode: str = "default") -> None:
        for i in range(len(self.blocks)):
            self.blocks[i] = torch.compile(self.blocks[i], mode=mode)

    def iter_matrix_blocks(self) -> list[tuple[int, str, nn.Module]]:
        return [(i, f"blocks.{i}", getattr(b, "_orig_mod", b)) for i, b in enumerate(self.blocks)]

    def forward(
        self,
        frames_rgb: torch.Tensor,
        prompt_mask: torch.Tensor,
        *,
        return_aux: bool = False,
    ) -> dict[str, Any]:
        B, T = frames_rgb.shape[0], frames_rgb.shape[1]
        H, W = frames_rgb.shape[-2], frames_rgb.shape[-1]
        f_s2, f_s4 = self.stem(frames_rgb, prompt_mask)
        x = self.patch_embed(frames_rgb, prompt_mask)  # (B, T, Hp, Wp, D)
        Hp, Wp = x.shape[2], x.shape[3]

        meta_parts: list[torch.Tensor] = []
        if self.anchor_tok is not None:
            f_s4_t0 = f_s4.view(B, T, f_s4.shape[1], f_s4.shape[2], f_s4.shape[3])[:, 0]
            meta_parts.append(self.anchor_tok.encode(f_s4_t0, prompt_mask).to(dtype=x.dtype))
        if self.registers is not None:
            meta_parts.append(self.registers.expand(B, -1, -1).to(dtype=x.dtype))
        meta: torch.Tensor | None = torch.cat(meta_parts, dim=1) if meta_parts else None

        # Input-level dual-time correspondence v2
        phi_map = self.corr_enc(f_s4)
        if phi_map.shape[-2:] != (Hp, Wp):
            phi_map = F.interpolate(phi_map, size=(Hp, Wp), mode="bilinear", align_corners=False)
        phi_in = phi_map.view(B, T, -1, Hp, Wp).permute(0, 1, 3, 4, 2).contiguous()
        phi_in_n = F.normalize(phi_in.float(), p=2.0, dim=-1, eps=1e-6).to(dtype=phi_in.dtype)

        cv_in = self.anchor_cv_in(
            phi_in_n, prompt_mask, compute_f_warp=True, pre_normalized=True, return_corr_aux=return_aux
        )
        e_adj_in, adj_aux_in = self.adj_corr_in(phi_in_n, pre_normalized=True)
        corr_cat = torch.cat([cv_in["dense"], e_adj_in, adj_aux_in], dim=-1)
        x = x + torch.tanh(self.gamma_in.to(dtype=x.dtype)) * self.corr_to_trunk(self.corr_in_norm(corr_cat))

        corr_aux_list: list[dict[str, Any]] = []
        if return_aux and "corr_aux" in cv_in:
            corr_aux_list.append(cv_in["corr_aux"])
        u_flow_s16: torch.Tensor = cv_in["u_flow"]
        occ_stats_in: torch.Tensor = cv_in["occ_stats"]
        occ_stats_mid: torch.Tensor | None = None

        taps: list[torch.Tensor] = []
        tap_set = set(self.tap_indices)
        k_shared: torch.Tensor | None = None
        v_shared: torch.Tensor | None = None
        v0: torch.Tensor | None = None

        for idx, blk in enumerate(self.blocks):
            if self.config.grad_checkpoint and self.training:
                x, meta, k_shared, v_shared = grad_ckpt(
                    lambda x_i, m_i, k_i, v_i, v0_i, pm_i, b=blk: b(
                        x_i, m_i, k_i, v_i, v0_i, prompt_mask=pm_i
                    ),
                    x,
                    meta,
                    k_shared,
                    v_shared,
                    v0,
                    prompt_mask,
                    use_reentrant=False,
                )
            else:
                x, meta, k_shared, v_shared = blk(
                    x, meta, k_shared, v_shared, v0, prompt_mask=prompt_mask
                )
            if idx == 0 and v_shared is not None:
                v0 = v_shared
            if self.mid_corr_block is not None and idx == self.mid_requery_idx:
                dx_mid, uf_m, os_m, caux_m = self.mid_corr_block(
                    x, prompt_mask, return_corr_aux=return_aux
                )
                x = x + dx_mid
                u_flow_s16 = uf_m
                occ_stats_mid = os_m
                if return_aux and caux_m is not None:
                    corr_aux_list.append(caux_m)
            if idx in tap_set:
                taps.append(self.norm_f(x) if idx == len(self.blocks) - 1 else x)

        occ_stats = (
            torch.cat([occ_stats_in, occ_stats_mid], dim=-1)
            if occ_stats_mid is not None
            else occ_stats_in
        )
        need_pr = getattr(self, "pointrend_head", None) is not None
        out = self.decoder(
            taps,
            f_s2,
            f_s4,
            (H, W),
            prompt_mask=prompt_mask,
            return_aux=return_aux,
            frames_rgb=frames_rgb,
            u_flow_s16=u_flow_s16,
            occ_stats=occ_stats,
            return_feats=need_pr,
        )
        if need_pr and self.pointrend_head is not None:
            dec_f2 = out.pop("_f2")
            dec_f4 = out.pop("_f4")
            sobel_mag = out.pop("_sobel_mag", None)
            pr_out = self.pointrend_head(
                out["mask_logits"],
                dec_f2,
                dec_f4,
                frames_rgb,
                sobel_mag=sobel_mag,
                occ_logits=out["occ_logits"],
            )
            out["mask_logits"] = pr_out["mask_logits"]
            if "point_logits" in pr_out:
                out["point_logits"] = pr_out["point_logits"]
                out["point_coords"] = pr_out["point_coords"]
                if "point_valid" in pr_out:
                    out["point_valid"] = pr_out["point_valid"]
        if return_aux and corr_aux_list:
            out["corr_aux"] = corr_aux_list
        return out

    def estimate_fwd_flops(self, t_len: int, height: int, width: int) -> float:
        p = self.config.patch_size
        hw = float((height // p) * (width // p))
        n_tok = float(t_len) * hw
        n_meta = float(self.config.num_registers + self.config.delta_num_anchors)
        d = float(self.config.d_model)
        dh = float(self.config.hymba_d_h)
        da = float(self.config.hymba_d_a)
        dff = float(self.config.d_ff)
        mlp_mul = 3.0 if self.config.mlp_type == "swiglu" else 2.0
        L = self.config.n_layers
        cla = max(1, int(self.config.hymba_cla_stride))
        n_prod = sum(1 for i in range(L) if i % cla == 0)
        n_cons = L - n_prod
        lin_h = 2.0 * L * (3.0 * d * dh) * n_tok
        lin_a = 2.0 * (n_prod * 3.0 * d * da + n_cons * 1.0 * d * da) * (n_tok + n_meta)
        lin_wo_mlp = 2.0 * L * (d * d + mlp_mul * d * dff) * (n_tok + n_meta)
        fwd_fa = 4.0 * L * ((n_tok + n_meta) ** 2) * da
        m_pad = 4.0 * hw
        fwd_h = L * (
            t_len * 10.0 * m_pad * math.log2(max(m_pad, 2.0)) * dh
            + 2.0 * hw * (t_len * (2 * t_len - 1)) * dh
        )
        c_f = float(self.config.corr_feat_dim)
        c_o = float(self.config.corr_out_dim)
        k2 = float((2 * self.config.corr_radius + 1) ** 2)
        n_cv = 2.0 if self.config.corr_mid_requery else 1.0
        n_adj = 2.0 if (self.config.corr_mid_requery and self.config.corr_mid_adj) else 1.0
        fwd_corr = n_cv * (4.0 * float(t_len) * hw * hw * c_f) + n_adj * float(t_len) * hw * (2.0 * k2 * c_f + 2.0 * 9.0 * k2 * c_o)
        return lin_h + lin_a + lin_wo_mlp + fwd_fa + fwd_h + fwd_corr


class CorrDeltaGridV3(BaseVOSModel):
    """Gen 5 Family 3: `CorrDeltaGrid v3` — `32x32` Dual-Time Corr + Tier-1 Hyena2D1D Stream (`d_hi=512`)
    <-> `16x16` DeltaTok Trunk (`d_lo=2048, n_prefix=8` 100% MXFP8, `ResFormer v0_resid`) + Parallel Carry + `s=8` Corr + Sobel Convex2x.
    """

    def __init__(self, config: VOSModelConfig) -> None:
        super().__init__()
        self.config = config
        assert len(config.layer_pattern) == config.n_layers
        n_stages = int(config.delta_v2_n_hi)
        if n_stages < 2 or config.n_layers % n_stages != 0:
            raise ValueError(f"delta_v2_n_hi={n_stages} must be >= 2 and divide n_layers={config.n_layers}")
        self.n_stages = n_stages
        self.lo_per_stage = config.n_layers // n_stages

        d_hi = int(config.delta_v2_d_hi)
        d_lo = int(config.d_model)
        hp = max(2, config.img_size // config.patch_size)
        wp = max(2, config.img_size // config.patch_size)
        hl = max(2, hp // 2)
        wl = max(2, wp // 2)
        l_cache_hi = (max(2, config.t_len), hp, wp)
        l_cache_lo = (max(2, config.t_len), hl, wl)

        self.stem = HighResBoundaryStem(c2=config.stem_c2, c4=config.stem_c4)
        self.patch_embed_hi = PromptPatchEmbed(d_hi, patch_size=config.patch_size, dual_max=True)

        # Input-level 32x32 dual-time correspondence injected directly onto x_hi (`463 -> 512`, only 0.24M!)
        c_feat = int(config.corr_feat_dim)
        c_out = int(config.corr_out_dim)
        self.corr_enc = nn.Sequential(
            ConvGNAct(config.stem_c4, c_feat, k=3, stride=2, padding=1),
            ConvNeXtBlock2D(c_feat, expand=2),
            ConvGNAct(c_feat, c_feat, k=3, stride=2, padding=1),
        )
        self.anchor_cv_in = AllPairsAnchorCostVolumeV2(
            feat_dim=c_feat,
            use_dustbin=bool(config.corr_dustbin),
            use_dual_softmax_cycle=bool(config.corr_dual_softmax_cycle),
        )
        self.adj_corr_in = AdjacentFrameCostVolume(
            feat_dim=c_feat,
            radius=config.corr_radius,
            out_dim=c_out,
            bidir=bool(config.corr_bidir_adj),
        )
        in_corr_dim = (11 + c_feat) + (c_out + 4)
        self.corr_in_norm = RMSNorm(in_corr_dim, eps=config.rms_norm_eps)
        self.corr_in_norm.weight._no_weight_decay = True  # type: ignore[attr-defined]
        self.corr_to_hi = nn.Linear(in_corr_dim, d_hi, bias=False)
        nn.init.normal_(self.corr_to_hi.weight, std=min(0.02, 1.0 / math.sqrt(float(in_corr_dim))))
        self.gamma_in = nn.Parameter(torch.full((1, 1, 1, 1, d_hi), 0.1))
        self.gamma_in._no_weight_decay = True  # type: ignore[attr-defined]

        # Mid-trunk 32x32 dual-time correspondence on x_hi right after bridge[n_stages//2 - 1] top-down semantic inject!
        self.corr_mid_requery = bool(config.corr_mid_requery)
        self.mid_stage_idx = max(0, n_stages // 2 - 1)
        if self.corr_mid_requery:
            self.mid_corr_block: MidTrunkDualCorrBlock | None = MidTrunkDualCorrBlock(
                d_in=d_hi,
                c_mid=int(config.corr_mid_dim),
                radius=config.corr_radius,
                out_dim=int(config.corr_mid_out_dim),
                use_adj=bool(config.corr_mid_adj),
                bidir_adj=bool(config.corr_bidir_adj),
                use_dustbin=bool(config.corr_dustbin),
                use_dual_softmax_cycle=bool(config.corr_dual_softmax_cycle),
                eps=config.rms_norm_eps,
            )
        else:
            self.mid_corr_block = None

        # Depthwise-separable Initial Delta-Merge (32x32 -> 16x16)
        self.delta_gate_logit = nn.Parameter(torch.full((1, 1, 1, 1, d_hi), -1.0))
        self.delta_gate_logit._no_weight_decay = True  # type: ignore[attr-defined]
        self.delta_merge_dw = nn.Conv2d(2 * d_hi, 2 * d_hi, kernel_size=2, stride=2, groups=2 * d_hi, bias=False)
        self.delta_merge_dw.weight._no_weight_decay = True  # type: ignore[attr-defined]
        self.delta_merge_pw = nn.Conv2d(2 * d_hi, d_lo, kernel_size=1, stride=1, bias=False)
        nn.init.normal_(self.delta_merge_pw.weight, std=min(0.02, 1.0 / math.sqrt(float(2 * d_hi))))
        self.delta_merge_norm = RMSNorm(d_lo, eps=config.rms_norm_eps)
        self.delta_merge_norm.weight._no_weight_decay = True  # type: ignore[attr-defined]

        self.z_grid_pos = nn.Parameter(torch.randn(1, 1, hl, wl, d_lo) * 0.02)
        self.z_grid_pos._no_weight_decay = True  # type: ignore[attr-defined]
        self.anchor_frame_emb = nn.Parameter(torch.randn(1, 1, 1, 1, d_lo) * 0.02)
        self.prop_frame_emb = nn.Parameter(torch.randn(1, 1, 1, 1, d_lo) * 0.02)
        self.anchor_frame_emb._no_weight_decay = True  # type: ignore[attr-defined]
        self.prop_frame_emb._no_weight_decay = True  # type: ignore[attr-defined]

        if config.delta_num_anchors > 0:
            self.anchor_tok: PromptAnchorTokenizer | None = PromptAnchorTokenizer(
                c4=config.stem_c4,
                trunk_dim=d_lo,
                dec_dim=None,
                num_anchors=config.delta_num_anchors,
                eps=config.rms_norm_eps,
            )
        else:
            self.anchor_tok = None

        if config.num_registers > 0:
            self.registers: nn.Parameter | None = nn.Parameter(
                torch.randn(1, int(config.num_registers), d_lo) * 0.02
            )
            self.registers._no_weight_decay = True  # type: ignore[attr-defined]
        else:
            self.register_parameter("registers", None)

        trunk_film: Literal["none", "patch_mean", "prompt_fg"] = (
            "none" if config.film_mode == "auto" else config.film_mode
        )
        hi_denom = max(1, n_stages - 1)
        self.hi_blocks = nn.ModuleList(
            [
                VOSHybridBlock(
                    d_model=d_hi,
                    d_ff=config.delta_v2_d_ff_hi,
                    kind="H",
                    l_cache=l_cache_hi,
                    mlp_type=config.mlp_type,
                    head_dim=min(config.head_dim, d_hi),
                    kernel_hidden_dim=config.kernel_hidden_dim,
                    kernel_num_layers=config.kernel_num_layers,
                    num_blocks=config.num_blocks,
                    film_mode=trunk_film,
                    film_hidden_dim=config.film_hidden_dim,
                    film_weight_decay=config.film_weight_decay,
                    spatial_temporal_mode=config.spatial_temporal_mode,
                    kernel_groups=config.delta_v2_hi_kernel_groups,
                    short_conv_mode=config.short_conv_mode,
                    out_linear_lr_scale=config.out_linear_lr_scale,
                    drop_path=config.drop_path_rate * (float(si) / float(hi_denom)),
                    rms_norm_eps=config.rms_norm_eps,
                    hyena_backend=config.hyena_backend,
                )
                for si in range(n_stages)
            ]
        )

        self.first_lo_a_idx = next((i for i, k in enumerate(config.layer_pattern) if k == "A"), -1)
        self.use_value_resid = bool(config.use_value_resid) and (self.first_lo_a_idx >= 0)
        lo_denom = max(1, config.n_layers - 1)
        self.lo_blocks = nn.ModuleList(
            [
                VOSHybridBlock(
                    d_model=d_lo,
                    d_ff=config.d_ff,
                    kind=kind,  # type: ignore[arg-type]
                    l_cache=l_cache_lo,
                    mlp_type=config.mlp_type,
                    head_dim=config.head_dim,
                    qk_norm=config.qk_norm,
                    use_3d_rope=config.use_3d_rope,
                    temporal_rope=config.temporal_rope,
                    rope_mode=config.rope_mode,
                    fov_norm_rope=config.fov_norm_rope,
                    kernel_hidden_dim=config.kernel_hidden_dim,
                    kernel_num_layers=config.kernel_num_layers,
                    num_blocks=config.num_blocks,
                    film_mode=trunk_film,
                    film_hidden_dim=config.film_hidden_dim,
                    film_weight_decay=config.film_weight_decay,
                    spatial_temporal_mode=config.spatial_temporal_mode,
                    kernel_groups=config.kernel_groups,
                    short_conv_mode=config.short_conv_mode,
                    out_linear_lr_scale=config.out_linear_lr_scale,
                    use_value_resid=self.use_value_resid and (kind == "A") and (bi > self.first_lo_a_idx),
                    drop_path=config.drop_path_rate * (float(bi) / float(lo_denom)),
                    rms_norm_eps=config.rms_norm_eps,
                    hyena_backend=config.hyena_backend,
                )
                for bi, kind in enumerate(config.layer_pattern)
            ]
        )
        self.bridges = nn.ModuleList(
            [
                BidirectionalCrossScaleBridge(d_hi, d_lo, scale_ratio=2, eps=config.rms_norm_eps)
                for _ in range(n_stages)
            ]
        )

        self.norm_f_hi = RMSNorm(d_hi, eps=config.rms_norm_eps)
        self.norm_f_lo = RMSNorm(d_lo, eps=config.rms_norm_eps)
        self.norm_f_hi.weight._no_weight_decay = True  # type: ignore[attr-defined]
        self.norm_f_lo.weight._no_weight_decay = True  # type: ignore[attr-defined]

        occ_stats_dim = 16 if self.corr_mid_requery else 8
        self.decoder = DeltaGridV2Decoder(
            d_hi=d_hi,
            d_lo=d_lo,
            n_taps=n_stages,
            dec_dim=config.dec_dim,
            c2=config.stem_c2,
            c4=config.stem_c4,
            use_dual_path_s4=config.use_dual_path_s4,
            use_s2_convex_up=config.use_s2_convex_up,
            use_s8_anchor_corr=config.use_s8_anchor_corr,
            use_sobel_boundary=config.use_sobel_boundary,
            occ_stats_dim=occ_stats_dim,
            use_s8_aux=config.use_s8_aux,
            eps=config.rms_norm_eps,
        )

        for blk in self.hi_blocks:
            _init_vos_block_weights(blk, d_hi, n_stages)
        for blk in self.lo_blocks:
            _init_vos_block_weights(blk, d_lo, config.n_layers)

    def compile_blocks(self, mode: str = "default") -> None:
        for i in range(len(self.hi_blocks)):
            self.hi_blocks[i] = torch.compile(self.hi_blocks[i], mode=mode)
        for i in range(len(self.lo_blocks)):
            self.lo_blocks[i] = torch.compile(self.lo_blocks[i], mode=mode)
        for i in range(len(self.bridges)):
            self.bridges[i] = torch.compile(self.bridges[i], mode=mode)

    def iter_matrix_blocks(self) -> list[tuple[int, str, nn.Module]]:
        out: list[tuple[int, str, nn.Module]] = []
        idx = 0
        for i, b in enumerate(self.lo_blocks):
            out.append((idx, f"lo_blocks.{i}", getattr(b, "_orig_mod", b)))
            idx += 1
        if self.config.delta_v2_d_hi >= self.config.min_matrix_dim:
            for i, b in enumerate(self.hi_blocks):
                out.append((idx, f"hi_blocks.{i}", getattr(b, "_orig_mod", b)))
                idx += 1
        if min(self.config.delta_v2_d_hi, self.config.d_model) >= self.config.min_matrix_dim:
            for i, b in enumerate(self.bridges):
                out.append((idx, f"bridges.{i}", getattr(b, "_orig_mod", b)))
                idx += 1
        return out

    def forward(
        self,
        frames_rgb: torch.Tensor,
        prompt_mask: torch.Tensor,
        *,
        return_aux: bool = False,
    ) -> dict[str, Any]:
        B, T = frames_rgb.shape[0], frames_rgb.shape[1]
        H, W = frames_rgb.shape[-2], frames_rgb.shape[-1]
        f_s2, f_s4 = self.stem(frames_rgb, prompt_mask)
        x_hi = self.patch_embed_hi(frames_rgb, prompt_mask)  # (B, T, Hp, Wp, d_hi)
        Hp, Wp, Ch = x_hi.shape[2], x_hi.shape[3], x_hi.shape[4]

        # Input-level 32x32 dual-time correspondence injected directly onto x_hi before Delta-Merge
        phi_map = self.corr_enc(f_s4)
        if phi_map.shape[-2:] != (Hp, Wp):
            phi_map = F.interpolate(phi_map, size=(Hp, Wp), mode="bilinear", align_corners=False)
        phi_in = phi_map.view(B, T, -1, Hp, Wp).permute(0, 1, 3, 4, 2).contiguous()
        phi_in_n = F.normalize(phi_in.float(), p=2.0, dim=-1, eps=1e-6).to(dtype=phi_in.dtype)

        cv_in = self.anchor_cv_in(
            phi_in_n, prompt_mask, compute_f_warp=True, pre_normalized=True, return_corr_aux=return_aux
        )
        e_adj_in, adj_aux_in = self.adj_corr_in(phi_in_n, pre_normalized=True)
        corr_cat = torch.cat([cv_in["dense"], e_adj_in, adj_aux_in], dim=-1)
        x_hi = x_hi + torch.tanh(self.gamma_in.to(dtype=x_hi.dtype)) * self.corr_to_hi(self.corr_in_norm(corr_cat))

        corr_aux_list: list[dict[str, Any]] = []
        if return_aux and "corr_aux" in cv_in:
            corr_aux_list.append(cv_in["corr_aux"])
        u_flow_s16: torch.Tensor = cv_in["u_flow"]
        occ_stats_in: torch.Tensor = cv_in["occ_stats"]
        occ_stats_mid: torch.Tensor | None = None

        # Initial Delta-Merge (32x32 -> 16x16) with blank t=0 anchor
        x_prev = torch.cat([torch.zeros_like(x_hi[:, :1]), x_hi[:, :-1]], dim=1)
        dx = torch.sigmoid(self.delta_gate_logit.to(dtype=x_hi.dtype)) * (x_hi - x_prev)
        pair = torch.cat([dx, x_hi], dim=-1).permute(0, 1, 4, 2, 3).reshape(B * T, 2 * Ch, Hp, Wp)
        lo_map = self.delta_merge_pw(self.delta_merge_dw(pair))  # (B*T, d_lo, Hl, Wl)
        Hl, Wl = lo_map.shape[-2], lo_map.shape[-1]
        x_lo = self.delta_merge_norm(lo_map.view(B, T, -1, Hl, Wl).permute(0, 1, 3, 4, 2).contiguous())

        z_pos = self.z_grid_pos.to(dtype=x_lo.dtype)
        if z_pos.shape[2] != Hl or z_pos.shape[3] != Wl:
            z_pos = (
                F.interpolate(z_pos[0].permute(0, 3, 1, 2), size=(Hl, Wl), mode="bilinear", align_corners=False)
                .permute(0, 2, 3, 1)
                .unsqueeze(0)
            )
        x_lo = x_lo + z_pos
        lo_t0 = x_lo[:, :1] + self.anchor_frame_emb.to(dtype=x_lo.dtype)
        x_lo = torch.cat([lo_t0, x_lo[:, 1:] + self.prop_frame_emb.to(dtype=x_lo.dtype)], dim=1) if T > 1 else lo_t0

        prefix_parts: list[torch.Tensor] = []
        if self.anchor_tok is not None:
            f_s4_t0 = f_s4.view(B, T, f_s4.shape[1], f_s4.shape[2], f_s4.shape[3])[:, 0]
            prefix_parts.append(self.anchor_tok.encode(f_s4_t0, prompt_mask).to(dtype=x_lo.dtype))
        if self.registers is not None:
            prefix_parts.append(self.registers.expand(B, -1, -1).to(dtype=x_lo.dtype))
        prefix: torch.Tensor | None = torch.cat(prefix_parts, dim=1) if prefix_parts else None

        hi_taps: list[torch.Tensor] = []
        lo_taps: list[torch.Tensor] = []
        v0: torch.Tensor | None = None
        use_ckpt = bool(self.config.grad_checkpoint and self.training)

        for s in range(self.n_stages):
            h_blk = self.hi_blocks[s]
            if use_ckpt:
                x_hi = grad_ckpt(
                    lambda t_in, pm_in, b=h_blk: b(t_in, prompt_mask=pm_in),
                    x_hi,
                    prompt_mask,
                    use_reentrant=False,
                )
            else:
                x_hi = h_blk(x_hi, prompt_mask=prompt_mask)

            lo_start = s * self.lo_per_stage
            for bi in range(lo_start, lo_start + self.lo_per_stage):
                l_blk = self.lo_blocks[bi]
                need_v0 = self.use_value_resid and (bi == self.first_lo_a_idx)
                if prefix is None:
                    if need_v0:
                        if use_ckpt:
                            x_lo, v0 = grad_ckpt(
                                lambda t_in, pm_in, b=l_blk: (lambda r: (r[0], r[1][1]))(
                                    b(t_in, prompt_mask=pm_in, return_kv=True)
                                ),
                                x_lo,
                                prompt_mask,
                                use_reentrant=False,
                            )
                        else:
                            x_lo, kv = l_blk(x_lo, prompt_mask=prompt_mask, return_kv=True)
                            v0 = kv[1] if kv is not None else None
                    elif use_ckpt:
                        if v0 is not None and getattr(l_blk, "use_value_resid", False):
                            x_lo = grad_ckpt(
                                lambda t_in, pm_in, v0_i, b=l_blk: b(t_in, prompt_mask=pm_in, v0_resid=v0_i),
                                x_lo,
                                prompt_mask,
                                v0,
                                use_reentrant=False,
                            )
                        else:
                            x_lo = grad_ckpt(
                                lambda t_in, pm_in, b=l_blk: b(t_in, prompt_mask=pm_in),
                                x_lo,
                                prompt_mask,
                                use_reentrant=False,
                            )
                    else:
                        x_lo = l_blk(x_lo, prompt_mask=prompt_mask, v0_resid=v0)
                else:
                    if need_v0:
                        if use_ckpt:
                            x_lo, prefix, v0 = grad_ckpt(
                                lambda t_in, r_in, pm_in, b=l_blk: (lambda r: (r[0], r[1], r[2][1]))(
                                    b(t_in, prompt_mask=pm_in, registers=r_in, return_kv=True)
                                ),
                                x_lo,
                                prefix,
                                prompt_mask,
                                use_reentrant=False,
                            )
                        else:
                            x_lo, prefix, kv = l_blk(
                                x_lo, prompt_mask=prompt_mask, registers=prefix, return_kv=True
                            )
                            v0 = kv[1] if kv is not None else None
                    elif use_ckpt:
                        if v0 is not None and getattr(l_blk, "use_value_resid", False):
                            x_lo, prefix = grad_ckpt(
                                lambda t_in, r_in, pm_in, v0_i, b=l_blk: b(
                                    t_in, prompt_mask=pm_in, registers=r_in, v0_resid=v0_i
                                ),
                                x_lo,
                                prefix,
                                prompt_mask,
                                v0,
                                use_reentrant=False,
                            )
                        else:
                            x_lo, prefix = grad_ckpt(
                                lambda t_in, r_in, pm_in, b=l_blk: b(t_in, prompt_mask=pm_in, registers=r_in),
                                x_lo,
                                prefix,
                                prompt_mask,
                                use_reentrant=False,
                            )
                    else:
                        x_lo, prefix = l_blk(x_lo, prompt_mask=prompt_mask, registers=prefix, v0_resid=v0)

            x_hi, x_lo = self.bridges[s](x_hi, x_lo)

            # Mid-trunk 32x32 dual corr right after bridge[mid_stage_idx] top-down semantic inject!
            if self.mid_corr_block is not None and s == self.mid_stage_idx:
                dx_mid, uf_m, os_m, caux_m = self.mid_corr_block(
                    x_hi, prompt_mask, return_corr_aux=return_aux
                )
                x_hi = x_hi + dx_mid
                u_flow_s16 = uf_m
                occ_stats_mid = os_m
                if return_aux and caux_m is not None:
                    corr_aux_list.append(caux_m)

            is_last = s == self.n_stages - 1
            hi_taps.append(self.norm_f_hi(x_hi) if is_last else x_hi)
            lo_taps.append(self.norm_f_lo(x_lo) if is_last else x_lo)

        occ_stats = (
            torch.cat([occ_stats_in, occ_stats_mid], dim=-1)
            if occ_stats_mid is not None
            else occ_stats_in
        )
        out = self.decoder(
            hi_taps,
            lo_taps,
            f_s2,
            f_s4,
            (H, W),
            prompt_mask=prompt_mask,
            return_aux=return_aux,
            frames_rgb=frames_rgb,
            u_flow_s16=u_flow_s16,
            occ_stats=occ_stats,
        )
        if return_aux and corr_aux_list:
            out["corr_aux"] = corr_aux_list
        return out

    def estimate_fwd_flops(self, t_len: int, height: int, width: int) -> float:
        p = self.config.patch_size
        hw_hi = float((height // p) * (width // p))
        hw_lo = float((height // (2 * p)) * (width // (2 * p)))
        n_hi = float(t_len) * hw_hi
        n_lo = float(t_len) * hw_lo
        n_pre = float(self.config.num_registers + self.config.delta_num_anchors)
        d_hi, dff_hi = float(self.config.delta_v2_d_hi), float(self.config.delta_v2_d_ff_hi)
        d_lo, dff_lo = float(self.config.d_model), float(self.config.d_ff)
        mlp_mul = 3.0 if self.config.mlp_type == "swiglu" else 2.0
        n_h_lo = sum(1 for k in self.config.layer_pattern if k == "H")
        n_a_lo = sum(1 for k in self.config.layer_pattern if k == "A")
        lin_hi = 2.0 * self.n_stages * (4.0 * d_hi * d_hi + mlp_mul * d_hi * dff_hi) * n_hi
        fft_hi = self.n_stages * (t_len * 10.0 * (4.0 * hw_hi) * math.log2(max(4.0 * hw_hi, 2.0)) * d_hi + 2.0 * hw_hi * (t_len * (2 * t_len - 1)) * d_hi)
        mat_lo = 4.0 * d_lo * d_lo + mlp_mul * d_lo * dff_lo
        lin_lo = 2.0 * n_h_lo * mat_lo * n_lo + 2.0 * n_a_lo * mat_lo * (n_lo + n_pre)
        fa_lo = 4.0 * n_a_lo * ((n_lo + n_pre) ** 2) * d_lo
        fft_lo = n_h_lo * (t_len * 10.0 * (4.0 * hw_lo) * math.log2(max(4.0 * hw_lo, 2.0)) * d_lo + 2.0 * hw_lo * (t_len * (2 * t_len - 1)) * d_lo)
        br = 2.0 * len(self.bridges) * (2.0 * d_hi * d_lo) * n_lo
        c_f = float(self.config.corr_feat_dim)
        c_o = float(self.config.corr_out_dim)
        k2 = float((2 * self.config.corr_radius + 1) ** 2)
        n_cv = 2.0 if self.config.corr_mid_requery else 1.0
        n_adj = 2.0 if (self.config.corr_mid_requery and self.config.corr_mid_adj) else 1.0
        fwd_corr = n_cv * (4.0 * float(t_len) * hw_hi * hw_hi * c_f) + n_adj * float(t_len) * hw_hi * (2.0 * k2 * c_f + 2.0 * 9.0 * k2 * c_o)
        return lin_hi + fft_hi + lin_lo + fa_lo + fft_lo + br + fwd_corr


# =============================================================================
# Generation 6 — `CorrHyena-4D v3`, `CorrGDN2-2048x8`, `PointRend + MVANet-ROI`, `CorrDeltaGrid v4`
# =============================================================================


class SAMURAIMotionGate(nn.Module):
    """Gen 6 branchless differentiable constant-velocity kinematic trajectory prior (`3` scalar params).

    Tracks soft mass, centroid, and spatial variance across `t=0..T-1` (`t=0` pinned to GT `prompt_mask`)
    with zero D2H syncs, automatically tightening on visible motion and widening across occlusion gaps
    (`sigma_eff^2 = var + sigma_base^2 + ((1 - v) + 0.25 * gap) * sigma_reappear^2`).
    """

    def __init__(self, sigma_base: float = 0.18, sigma_reappear: float = 0.85, *, adaptive: bool = False) -> None:
        super().__init__()
        self.adaptive = bool(adaptive)
        self.log_sigma_base = nn.Parameter(torch.tensor(math.log(max(1e-3, float(sigma_base)))))
        self.log_sigma_reappear = nn.Parameter(torch.tensor(math.log(max(1e-3, float(sigma_reappear)))))
        self.vel_damp_logit = nn.Parameter(torch.tensor(1.0))
        self.log_sigma_base._no_weight_decay = True  # type: ignore[attr-defined]
        self.log_sigma_reappear._no_weight_decay = True  # type: ignore[attr-defined]
        self.vel_damp_logit._no_weight_decay = True  # type: ignore[attr-defined]
        if self.adaptive:
            self.jump_thresh_logit: nn.Parameter | None = nn.Parameter(torch.tensor(0.0))
            self.jump_suppress_logit: nn.Parameter | None = nn.Parameter(torch.tensor(-2.0))
            self.jump_thresh_logit._no_weight_decay = True  # type: ignore[attr-defined]
            self.jump_suppress_logit._no_weight_decay = True  # type: ignore[attr-defined]
        else:
            self.jump_thresh_logit = None
            self.jump_suppress_logit = None
        self._grid_cache: dict[tuple[int, int, str, int | None], tuple[torch.Tensor, torch.Tensor]] = {}
        self._scan_mask_cache: dict[tuple[int, str, int | None], tuple[torch.Tensor, torch.Tensor]] = {}

    def _get_yx(self, Hp: int, Wp: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        if not torch.compiler.is_compiling():
            key = (Hp, Wp, device.type, device.index)
            cached = self._grid_cache.get(key)
            if cached is not None:
                return cached
        ys = torch.linspace(-1.0, 1.0, Hp, device=device, dtype=torch.float32)
        xs = torch.linspace(-1.0, 1.0, Wp, device=device, dtype=torch.float32)
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")
        pair = (yy.contiguous(), xx.contiguous())
        if not torch.compiler.is_compiling():
            self._grid_cache[(Hp, Wp, device.type, device.index)] = pair
        return pair

    def _get_scan_masks(self, T: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        """Cache `(in_prod [1,T,T,T], tril [1,T,T])` for exact closed-form vectorized kinematic recurrence."""
        if not torch.compiler.is_compiling():
            key = (T, device.type, device.index)
            cached = self._scan_mask_cache.get(key)
            if cached is not None:
                return cached
        idx = torch.arange(T, device=device)
        t_i = idx.view(T, 1, 1)
        j_i = idx.view(1, T, 1)
        k_i = idx.view(1, 1, T)
        in_prod = ((k_i > j_i) & (k_i <= t_i)).unsqueeze(0).contiguous()  # (1, T, T, T)
        tril = (idx.view(1, T) <= idx.view(T, 1)).float().unsqueeze(0).contiguous()  # (1, T, T)
        pair = (in_prod, tril)
        if not torch.compiler.is_compiling():
            self._scan_mask_cache[(T, device.type, device.index)] = pair
        return pair

    def forward(
        self,
        p_mid: torch.Tensor,
        vis_prob: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """p_mid: `(B, T, Hp, Wp)` in `[0,1]` (`t=0` pinned to GT), vis_prob: `(B, T)` -> `(mot_feats [B,T,Hp,Wp,3], log_g [B,T,Hp,Wp])`."""
        B, T, Hp, Wp = p_mid.shape
        out_dtype = _autocast_compute_dtype(p_mid)
        yy, xx = self._get_yx(Hp, Wp, p_mid.device)  # (Hp, Wp)
        yy_b = yy.view(1, 1, Hp, Wp)
        xx_b = xx.view(1, 1, Hp, Wp)

        p_f = p_mid.float().clamp(0.0, 1.0)
        mass = p_f.sum(dim=(-2, -1))  # (B, T)
        has_mass = mass > 1e-3  # (B, T)
        mass_safe = mass.clamp_min(1e-4)

        cy = (p_f * yy_b).sum(dim=(-2, -1)) / mass_safe  # (B, T)
        cx = (p_f * xx_b).sum(dim=(-2, -1)) / mass_safe  # (B, T)
        cy = torch.where(has_mass, cy, torch.zeros_like(cy))
        cx = torch.where(has_mass, cx, torch.zeros_like(cx))
        c_all = torch.stack([cy, cx], dim=-1)  # (B, T, 2)

        dist2_self = (yy_b - cy.view(B, T, 1, 1)).square() + (xx_b - cx.view(B, T, 1, 1)).square()
        var_all = (p_f * dist2_self).sum(dim=(-2, -1)) / mass_safe
        var_all = torch.where(has_mass, var_all.clamp(0.01, 0.35), torch.full_like(var_all, 0.15))  # (B, T)

        sb2 = self.log_sigma_base.float().exp().clamp(0.05, 1.0).square()
        sr2 = self.log_sigma_reappear.float().exp().clamp(0.10, 2.5).square()
        vel_damp = torch.sigmoid(self.vel_damp_logit.float())
        v_all = vis_prob.float().clamp(0.0, 1.0) * has_mass.float()  # (B, T)

        if self.adaptive and T > 1 and self.jump_thresh_logit is not None and self.jump_suppress_logit is not None:
            # Gen 9A Adaptive SAMURAI distractor-jump suppression (branchless, vectorized, zero D2H syncs):
            # Attenuates v_all[t] when centroid c[t] makes an implausible jump relative to object radius + prior motion.
            c_prev_step = torch.cat([c_all[:, :1], c_all[:, :-1]], dim=1)
            jump_dist = torch.sqrt(((c_all - c_prev_step).square().sum(dim=-1)) + 1e-6)  # (B, T)
            rad_prev = torch.sqrt(torch.cat([var_all[:, :1], var_all[:, :-1]], dim=1).clamp_min(1e-4))
            thresh = 0.25 + 0.50 * torch.sigmoid(self.jump_thresh_logit.float())
            alpha_sup = torch.sigmoid(self.jump_suppress_logit.float())
            jump_pen = alpha_sup * torch.sigmoid(8.0 * (jump_dist - (rad_prev + thresh)))
            # Never suppress t=0 anchor!
            jump_pen = torch.cat([torch.zeros_like(jump_pen[:, :1]), jump_pen[:, 1:]], dim=1)
            v_all = (v_all * (1.0 - jump_pen)).clamp(0.0, 1.0)

        # Fully vectorized closed-form kinematic scan (zero Python T-loop, exact parity for all T >= 1!)
        # Every state follows `s[t] = a[t] * s[t-1] + b[t]` with `a[t] = 1 - v_all[t]`, solved in
        # two tiny `(B, T, T) @ (B, T, C)` batched matmuls with zero `log(0)` NaNs!
        if T == 1:
            c_hat = c_all  # (B, 1, 2)
            se2 = (var_all + sb2).clamp_min(1e-4)  # (B, 1)
        else:
            a = 1.0 - v_all  # (B, T)
            in_prod, tril = self._get_scan_masks(T, p_mid.device)
            a_4d = a.view(B, 1, 1, T).expand(B, T, T, T)
            trans_m = torch.where(in_prod, a_4d, torch.ones_like(a_4d)).prod(dim=-1) * tril  # (B, T, T)

            v_rest = v_all[:, 1:]  # (B, T-1)
            a_rest = a[:, 1:]  # (B, T-1)
            rhs0 = torch.stack(
                [c_all[:, 0, 0], c_all[:, 0, 1], var_all[:, 0], torch.zeros_like(var_all[:, 0])], dim=-1
            ).unsqueeze(1)  # (B, 1, 4)
            rhs_rest = torch.stack(
                [v_rest * c_all[:, 1:, 0], v_rest * c_all[:, 1:, 1], v_rest * var_all[:, 1:], a_rest], dim=-1
            )  # (B, T-1, 4)
            state = torch.bmm(trans_m, torch.cat([rhs0, rhs_rest], dim=1))  # (B, T, 4)
            c_vis = state[..., :2]  # (B, T, 2)
            var_vis = state[..., 2]  # (B, T)
            gap = state[..., 3]  # (B, T)

            rhs2 = torch.cat([c_all[:, :1], v_rest.unsqueeze(-1) * c_vis[:, :-1]], dim=1)  # (B, T, 2)
            c_vis_prev2 = torch.bmm(trans_m, rhs2)  # (B, T, 2)

            v_prev = torch.cat([has_mass[:, :1].float(), v_all[:, 1:-1]], dim=1)  # (B, T-1)
            vel = (c_vis[:, :-1] - c_vis_prev2[:, :-1]).clamp(-0.45, 0.45) * vel_damp  # (B, T-1, 2)
            c_hat_rest = (c_vis[:, :-1] + v_prev.unsqueeze(-1) * vel).clamp(-1.0, 1.0)
            se2_rest = var_vis[:, :-1] + sb2 + ((1.0 - v_prev) + 0.25 * gap[:, :-1]).clamp_min(0.0) * sr2

            c_hat = torch.cat([c_all[:, :1], c_hat_rest], dim=1)  # (B, T, 2)
            se2 = torch.cat([var_all[:, :1] + sb2, se2_rest], dim=1).clamp_min(1e-4)  # (B, T)

        dy = yy_b - c_hat[..., 0].view(B, T, 1, 1)
        dx = xx_b - c_hat[..., 1].view(B, T, 1, 1)
        log_g = (-(dy.square() + dx.square()) / (2.0 * se2.view(B, T, 1, 1))).clamp(-12.0, 0.0)

        # Empty-prompt safety: if t=0 has zero foreground mass, fall back to uniform neutral spotlight
        has_t0 = has_mass[:, 0].view(B, 1, 1, 1)
        log_g = torch.where(has_t0, log_g, torch.zeros_like(log_g))
        sig_eff = torch.sqrt(se2).view(B, T, 1, 1)
        ny = torch.where(has_t0, (dy / sig_eff).clamp(-4.0, 4.0), torch.zeros_like(dy))
        nx = torch.where(has_t0, (dx / sig_eff).clamp(-4.0, 4.0), torch.zeros_like(dx))
        mot_feats = torch.stack([torch.exp(log_g), ny, nx], dim=-1).to(dtype=out_dtype)  # (B, T, Hp, Wp, 3)
        return mot_feats, log_g


class SelfBootstrappedMultiFrameBank(nn.Module):
    """Gen 6/8 Layer-`L//2` self-bootstrapped `[t_prev, t*_best]` confidence-gated multi-frame memory bank.

    Reuses `phi_mid_n[..., :c_mf]` (`0` extra feature projection params!), detaches `p_mem` weighted by
    `conf^2` to prevent early self-confirmation loops, and emits `mid_mask_logits` reused directly as
    Aux Head 0 (zero `aux_mask_logits` dilution!).

    When `use_ptr_dist_bank=True` (Gen 8 Pillar 2 `ObjectPointerDistractorMFBank`), appends a parallel
    zero-D2H-sync `fullgraph=True` multi-part FG pointer (`K_fg=4` pinned `t=0` + `K_fg=4` causal `t_prev_vis`,
    ZERO `t=0` eviction!) + boundary-eroded `3x3`-NMS self-mined hard-negative distractor bank (`K_neg=4` × 2)
    with signed `(dy, dx)` relative centroids and compact `+26` channels (`48/48` Tier-1 & `1.0000x` ZeRO-1 preserved!).
    """

    def __init__(
        self,
        d_in: int,
        c_mf: int = 128,
        occ_stats_in_dim: int = 8,
        *,
        use_ptr_dist_bank: bool = False,
        ptr_k_fg: int = 4,
        ptr_k_neg: int = 4,
    ) -> None:
        super().__init__()
        self.d_in = int(d_in)
        self.c_mf = int(c_mf)
        self.occ_stats_in_dim = int(occ_stats_in_dim)
        self.use_ptr_dist_bank = bool(use_ptr_dist_bank)
        self.ptr_k_fg = int(ptr_k_fg)
        self.ptr_k_neg = int(ptr_k_neg)
        self.ptr_feat_dim = 16
        self.mid_mask_head = nn.Linear(d_in, 1, bias=True)
        self.mid_occ_head = nn.Linear(self.c_mf + self.occ_stats_in_dim, 1, bias=True)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(14.0)))
        self.dustbin_cos = nn.Parameter(torch.tensor(0.35))
        self.logit_scale._no_weight_decay = True  # type: ignore[attr-defined]
        self.dustbin_cos._no_weight_decay = True  # type: ignore[attr-defined]

        if self.use_ptr_dist_bank:
            q_init = torch.empty(self.ptr_k_fg, self.c_mf)
            nn.init.orthogonal_(q_init)
            self.q_fg: nn.Parameter | None = nn.Parameter(q_init)
            self.q_fg._no_weight_decay = True  # type: ignore[attr-defined]
            self.ptr_k_proj: nn.Linear | None = nn.Linear(self.c_mf, self.c_mf, bias=False)
            nn.init.normal_(self.ptr_k_proj.weight, std=min(0.02, 1.0 / math.sqrt(float(self.c_mf))))
            self.ptr_out_proj: nn.Linear | None = nn.Linear(self.c_mf, self.ptr_feat_dim, bias=False)
            nn.init.normal_(self.ptr_out_proj.weight, std=min(0.02, 1.0 / math.sqrt(float(self.c_mf))))
            self.ptr_logit_scale: nn.Parameter | None = nn.Parameter(torch.tensor(math.log(14.0)))
            self.ptr_dust_cos: nn.Parameter | None = nn.Parameter(torch.tensor(0.35))
            self.ptr_logit_scale._no_weight_decay = True  # type: ignore[attr-defined]
            self.ptr_dust_cos._no_weight_decay = True  # type: ignore[attr-defined]
        else:
            self.register_parameter("q_fg", None)
            self.ptr_k_proj = None
            self.ptr_out_proj = None
            self.register_parameter("ptr_logit_scale", None)
            self.register_parameter("ptr_dust_cos", None)
        self._ptr_grid_cache: dict[tuple[int, int, str, int | None], torch.Tensor] = {}

    @property
    def out_dim(self) -> int:
        # Base: [p_warp_mf(2), f_warp_mf(c_mf), fg_bg_margin_mf(1), s_fg_mf(1), p_dust_mf(1), p_mid(1)]
        # +26 when `use_ptr_dist_bank=True`: [p_ptr_fg(1), s_fg_t0(1), s_fg_prev(1), s_neg_t0(1), s_neg_prev(1),
        #   margin_ptr(1), delta_fg(2), delta_neg(2), ptr_delta_feat(16)]
        return self.c_mf + 6 + ((10 + self.ptr_feat_dim) if self.use_ptr_dist_bank else 0)

    def _get_ptr_grid_yx(self, Hp: int, Wp: int, device: torch.device) -> torch.Tensor:
        """Normalized `(y, x)` spatial coordinates `[Hp*Wp, 2]` in `[-1, 1]` (Dynamo-safe cache)."""
        if not torch.compiler.is_compiling():
            key = (Hp, Wp, device.type, device.index)
            cached = self._ptr_grid_cache.get(key)
            if cached is not None:
                return cached
        ys = torch.linspace(-1.0, 1.0, Hp, device=device, dtype=torch.float32)
        xs = torch.linspace(-1.0, 1.0, Wp, device=device, dtype=torch.float32)
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")
        grid = torch.stack([yy.reshape(-1), xx.reshape(-1)], dim=-1).contiguous()
        if not torch.compiler.is_compiling():
            self._ptr_grid_cache[(Hp, Wp, device.type, device.index)] = grid
        return grid

    def _compute_ptr_dist_features(
        self,
        phi_mf: torch.Tensor,
        phi_mf_d: torch.Tensor,
        p_mid: torch.Tensor,
        p_mid_max: torch.Tensor,
        conf: torch.Tensor,
        t_prev_idx: torch.Tensor,
        *,
        Hp: int,
        Wp: int,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Strictly-causal pinned-`t=0` + `t_prev_vis` multi-part FG pointer & hard-negative distractor features `[B,T,Hp,Wp,26]`."""
        assert (
            self.q_fg is not None
            and self.ptr_k_proj is not None
            and self.ptr_out_proj is not None
            and self.ptr_logit_scale is not None
            and self.ptr_dust_cos is not None
        )
        B, T, N, c_mf = phi_mf.shape
        K_fg = self.ptr_k_fg
        K_neg = self.ptr_k_neg
        grid_yx = self._get_ptr_grid_yx(Hp, Wp, phi_mf.device)  # (N, 2)

        # 1. Multi-part FG pointers (`K_fg` per frame) via masked part attention
        k_ptr = self.ptr_k_proj(phi_mf_d).float()  # (B, T, N, c_mf)
        p_area_det = p_mid.detach().reshape(B, T, N)
        p_max_det = p_mid_max.detach().reshape(B, T, N)
        w_fg = torch.maximum(p_area_det, 0.1 * p_max_det) * conf.detach().square().view(B, T, 1)
        fg_bin = p_max_det > 0.05  # (B, T, N)
        has_fg_frame = fg_bin.any(dim=-1)  # (B, T)

        a_logits = torch.einsum("kc,btnc->btkn", self.q_fg.float(), k_ptr) * (float(c_mf) ** -0.5)
        a_logits = a_logits + torch.log(w_fg.clamp_min(1e-4)).unsqueeze(2)
        alpha_fg = torch.softmax(a_logits, dim=-1)  # (B, T, K_fg, N)

        P_fg_frame = F.normalize(torch.einsum("btkn,btnc->btkc", alpha_fg, phi_mf), p=2.0, dim=-1, eps=1e-6)
        C_fg_frame = torch.einsum("btkn,nd->btkd", alpha_fg, grid_yx)  # (B, T, K_fg, 2)

        # Pin `t=0` + strictly causal `t_prev_idx` (ZERO `t=0` eviction!)
        P_fg_0 = P_fg_frame[:, :1].expand(B, T, K_fg, c_mf)
        C_fg_0 = C_fg_frame[:, :1].expand(B, T, K_fg, 2)
        v_fg_0 = has_fg_frame[:, :1].view(B, 1, 1).expand(B, T, K_fg)

        idx_p_fg = t_prev_idx.view(B, T, 1, 1).expand(B, T, K_fg, c_mf)
        idx_c_fg = t_prev_idx.view(B, T, 1, 1).expand(B, T, K_fg, 2)
        P_fg_prev = torch.gather(P_fg_frame, 1, idx_p_fg)
        C_fg_prev = torch.gather(C_fg_frame, 1, idx_c_fg)
        v_fg_prev = torch.gather(has_fg_frame, 1, t_prev_idx).unsqueeze(-1).expand(B, T, K_fg)

        P_fg = torch.cat([P_fg_0, P_fg_prev], dim=2)  # (B, T, 2*K_fg, c_mf)
        C_fg = torch.cat([C_fg_0, C_fg_prev], dim=2)  # (B, T, 2*K_fg, 2)
        v_fg = torch.cat([v_fg_0, v_fg_prev], dim=2)  # (B, T, 2*K_fg)

        # 2. Boundary-eroded 3x3-NMS self-mined hard-negative distractors (`K_neg` per frame)
        fg_bin_2d = fg_bin.view(B * T, 1, Hp, Wp).float()
        strict_bg = (F.max_pool2d(fg_bin_2d, kernel_size=3, stride=1, padding=1) < 0.5).view(B, T, N)
        sim_to_fg = torch.einsum("btnc,btkc->btnk", phi_mf.detach(), P_fg_frame.detach()).amax(dim=-1)
        d_score = torch.where(strict_bg, sim_to_fg, sim_to_fg.new_full((), -2.0))
        d_2d = d_score.view(B * T, 1, Hp, Wp)
        local_max = F.max_pool2d(d_2d, kernel_size=3, stride=1, padding=1)
        is_peak = ((d_2d >= (local_max - 1e-5)) & (d_2d > -1.5)).view(B, T, N)
        nms_score = d_score - 0.5 * (~is_peak).float()

        k_pick = min(K_neg, N)
        _, top_idx = torch.topk(nms_score, k=k_pick, dim=-1)  # (B, T, k_pick)
        if k_pick < K_neg:
            pad_idx = top_idx[..., :1].expand(B, T, K_neg - k_pick)
            top_idx = torch.cat([top_idx, pad_idx], dim=-1)
        raw_vals = torch.gather(d_score, 2, top_idx)
        v_neg_frame = (raw_vals > 0.15) & torch.gather(strict_bg, 2, top_idx) & has_fg_frame.unsqueeze(-1)
        P_neg_frame = torch.gather(phi_mf, 2, top_idx.unsqueeze(-1).expand(B, T, K_neg, c_mf))
        C_neg_frame = torch.gather(
            grid_yx.view(1, 1, N, 2).expand(B, T, N, 2),
            2,
            top_idx.unsqueeze(-1).expand(B, T, K_neg, 2),
        )

        P_neg_0 = P_neg_frame[:, :1].expand(B, T, K_neg, c_mf)
        C_neg_0 = C_neg_frame[:, :1].expand(B, T, K_neg, 2)
        v_neg_0 = v_neg_frame[:, :1].expand(B, T, K_neg)

        idx_p_neg = t_prev_idx.view(B, T, 1, 1).expand(B, T, K_neg, c_mf)
        idx_c_neg = t_prev_idx.view(B, T, 1, 1).expand(B, T, K_neg, 2)
        idx_v_neg = t_prev_idx.view(B, T, 1).expand(B, T, K_neg)
        P_neg_prev = torch.gather(P_neg_frame, 1, idx_p_neg)
        C_neg_prev = torch.gather(C_neg_frame, 1, idx_c_neg)
        v_neg_prev = torch.gather(v_neg_frame, 1, idx_v_neg)

        P_neg = torch.cat([P_neg_0, P_neg_prev], dim=2)  # (B, T, 2*K_neg, c_mf)
        C_neg = torch.cat([C_neg_0, C_neg_prev], dim=2)  # (B, T, 2*K_neg, 2)
        v_neg = torch.cat([v_neg_0, v_neg_prev], dim=2)  # (B, T, 2*K_neg)

        # 3. Competitive FG-vs-Distractor-vs-Dustbin cross-attention + signed (dy, dx) trajectory + 16-ch feature delta
        S_fg = torch.einsum("btnc,btkc->btnk", phi_mf, P_fg)  # (B, T, N, 2*K_fg)
        S_neg = torch.einsum("btnc,btmc->btnm", phi_mf, P_neg)  # (B, T, N, 2*K_neg)

        v_fg_n = v_fg.unsqueeze(2)  # (B, T, 1, 2*K_fg)
        v_neg_n = v_neg.unsqueeze(2)  # (B, T, 1, 2*K_neg)
        tau = self.ptr_logit_scale.float().exp().clamp(max=50.0)
        z_dust = self.ptr_dust_cos.float().clamp(-0.5, 0.95) * tau
        neg_big = S_fg.new_full((), -1e4)
        fg_logits = torch.where(v_fg_n, S_fg * tau, neg_big)
        neg_logits = torch.where(v_neg_n, S_neg * tau, neg_big)
        dust_logit = z_dust.view(1, 1, 1, 1).expand(B, T, N, 1)

        n_fg = 2 * K_fg
        joint_attn = torch.softmax(torch.cat([fg_logits, neg_logits, dust_logit], dim=-1), dim=-1)
        p_ptr_fg = joint_attn[..., :n_fg].sum(dim=-1, keepdim=True)  # (B, T, N, 1)

        neg_two = S_fg.new_full((), -2.0)
        z1 = S_fg.new_zeros((B, T, N, 1))
        has_fg_0 = v_fg_0.any(dim=-1).view(B, T, 1, 1)
        has_fg_p = v_fg_prev.any(dim=-1).view(B, T, 1, 1)
        has_neg_0 = v_neg_0.any(dim=-1).view(B, T, 1, 1)
        has_neg_p = v_neg_prev.any(dim=-1).view(B, T, 1, 1)
        has_any_fg = has_fg_0 | has_fg_p
        has_any_neg = has_neg_0 | has_neg_p

        s_fg_t0_max = torch.where(has_fg_0, S_fg[..., :K_fg].amax(dim=-1, keepdim=True), z1)
        s_fg_prev_max = torch.where(has_fg_p, S_fg[..., K_fg:].amax(dim=-1, keepdim=True), z1)
        s_neg_t0_max = torch.where(
            has_neg_0, torch.where(v_neg_0.unsqueeze(2), S_neg[..., :K_neg], neg_two).amax(dim=-1, keepdim=True), z1
        )
        s_neg_prev_max = torch.where(
            has_neg_p, torch.where(v_neg_prev.unsqueeze(2), S_neg[..., K_neg:], neg_two).amax(dim=-1, keepdim=True), z1
        )
        s_fg_max = torch.where(has_any_fg, torch.where(v_fg_n, S_fg, neg_two).amax(dim=-1, keepdim=True), z1)
        s_neg_max = torch.where(has_any_neg, torch.where(v_neg_n, S_neg, neg_two).amax(dim=-1, keepdim=True), z1)
        margin_ptr = torch.where(has_any_fg & has_any_neg, s_fg_max - s_neg_max, z1)

        w_fg_only = torch.where(has_any_fg, torch.softmax(fg_logits, dim=-1), torch.zeros_like(fg_logits))
        w_neg_only = torch.where(has_any_neg, torch.softmax(neg_logits, dim=-1), torch.zeros_like(neg_logits))
        c_fg_hat = torch.einsum("btnk,btkd->btnd", w_fg_only, C_fg)
        c_neg_hat = torch.einsum("btnm,btmd->btnd", w_neg_only, C_neg)
        g_b = grid_yx.view(1, 1, N, 2)
        delta_fg = torch.where(has_any_fg, g_b - c_fg_hat, torch.zeros_like(c_fg_hat))
        delta_neg = torch.where(has_any_neg, g_b - c_neg_hat, torch.zeros_like(c_neg_hat))

        f_fg_hat = torch.einsum("btnk,btkc->btnc", w_fg_only, P_fg)
        f_neg_hat = torch.einsum("btnm,btmc->btnc", w_neg_only, P_neg)
        ptr_delta_feat = self.ptr_out_proj((f_fg_hat - f_neg_hat).to(dtype=dtype))  # (B, T, N, 16)

        ptr_scalars = torch.cat(
            [
                p_ptr_fg,
                s_fg_t0_max,
                s_fg_prev_max,
                s_neg_t0_max,
                s_neg_prev_max,
                margin_ptr,
                delta_fg,
                delta_neg,
            ],
            dim=-1,
        ).to(dtype=dtype)
        return torch.cat([ptr_scalars, ptr_delta_feat], dim=-1).view(B, T, Hp, Wp, 10 + self.ptr_feat_dim)

    def forward(
        self,
        x_mid: torch.Tensor,
        phi_mid_n: torch.Tensor,
        prompt_mask: torch.Tensor,
        occ_stats_in: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """x_mid: `(B,T,Hp,Wp,d_in)`, phi_mid_n: `(B,T,Hp,Wp,C>=c_mf)` -> dict w/ `dense`, `mid_mask_logits`, `p_mid`, `conf`."""
        B, T, Hp, Wp, _ = x_mid.shape
        N = Hp * Wp
        c_mf = self.c_mf
        dtype = _autocast_compute_dtype(x_mid)

        mid_mask_logits = self.mid_mask_head(x_mid).squeeze(-1)  # (B, T, Hp, Wp)
        p_mid_raw = torch.sigmoid(mid_mask_logits.float())  # (B, T, Hp, Wp)

        m0_2ch = _dual_area_max_prompt(prompt_mask, Hp, Wp).float()  # (B, 2, Hp, Wp)
        m0_area = m0_2ch[:, 0]  # (B, Hp, Wp)
        m0_max = m0_2ch[:, 1]  # (B, Hp, Wp)

        if T > 1:
            p_mid = torch.cat([m0_area.unsqueeze(1), p_mid_raw[:, 1:]], dim=1)
            p_mid_max = torch.cat([m0_max.unsqueeze(1), p_mid_raw[:, 1:]], dim=1)
        else:
            p_mid = m0_area.unsqueeze(1)
            p_mid_max = m0_max.unsqueeze(1)

        ck = _get_corr_kernels()
        phi_slice = phi_mid_n[..., :c_mf]
        if self.use_ptr_dist_bank:
            # [P0-1] Keep FP32 `phi_mf` when PtrBank is enabled (`_compute_ptr_dist_features` FP32 einsum!).
            phi_mf = F.normalize(phi_slice.float(), p=2.0, dim=-1, eps=1e-6).reshape(B, T, N, c_mf)
            phi_mf_d = phi_mf.to(dtype=dtype)
            gap_phi = phi_mf.mean(dim=2)  # (B, T, c_mf)
        else:
            if ck is not None and hasattr(ck, "l2_normalize_last_fast"):
                phi_mf_d = ck.l2_normalize_last_fast(phi_slice, dtype).reshape(B, T, N, c_mf)
            else:
                phi_mf_d = F.normalize(phi_slice.float(), p=2.0, dim=-1, eps=1e-6).to(dtype=dtype).reshape(B, T, N, c_mf)
            phi_mf = phi_mf_d
            gap_phi = phi_mf_d.mean(dim=2, dtype=torch.float32)  # (B, T, c_mf)
        if occ_stats_in is not None:
            os_in = occ_stats_in.float()
            if os_in.shape[-1] != self.occ_stats_in_dim:
                if os_in.shape[-1] > self.occ_stats_in_dim:
                    os_in = os_in[..., : self.occ_stats_in_dim]
                else:
                    os_in = F.pad(os_in, (0, self.occ_stats_in_dim - os_in.shape[-1]))
        else:
            os_in = gap_phi.new_zeros((B, T, self.occ_stats_in_dim))
        conf_logits = self.mid_occ_head(torch.cat([gap_phi, os_in], dim=-1).to(dtype=x_mid.dtype)).squeeze(-1)
        conf_raw = torch.sigmoid(conf_logits.float())  # (B, T)
        if T > 1:
            conf = torch.cat([torch.ones_like(conf_raw[:, :1]), conf_raw[:, 1:]], dim=1)
        else:
            conf = torch.ones_like(conf_raw)

        # Select `[t_prev_vis, t*_best]` bank indices per frame `t` (strictly causal s < t, zero D2H sync!)
        t_idx = torch.arange(T, device=x_mid.device)
        if T > 1:
            lag = (t_idx[:, None] - 1 - t_idx[None, :]).clamp_min(0).to(dtype=torch.float32)  # (T, T)
            prev_pen = 0.08 * lag.clamp_max(6.0) + 1e-4 * lag
            prev_mask = t_idx[None, :] < t_idx[:, None]  # strictly causal s < t
            prev_mask[0, 0] = True  # t=0 anchors cleanly to s=0
            prev_scores = conf.detach().unsqueeze(1) - prev_pen.unsqueeze(0)  # (B, T, T)
            prev_scores = prev_scores.clone()
            prev_scores[:, :, 0] = prev_scores[:, :, 0] - 0.10  # avoid pinned conf_0=1.0 hijacking visible t=1
            prev_scores = prev_scores.masked_fill(~prev_mask.unsqueeze(0), -1e4)
            t_prev_idx = prev_scores.argmax(dim=-1)  # (B, T)
            # Prefer clean non-t=0 frame whenever conf_s > conf_0 - 0.05; exclude self s == t
            scores = conf.detach().unsqueeze(1).expand(B, T, T).clone()
            scores[:, :, 0] = scores[:, :, 0] - 0.05
            eye_mask = torch.eye(T, device=x_mid.device, dtype=torch.bool).unsqueeze(0)
            scores = scores.masked_fill(eye_mask, -1e4)
            t_best_idx = scores.argmax(dim=-1)  # (B, T)
        else:
            t_prev_idx = torch.zeros((B, 1), device=x_mid.device, dtype=torch.long)
            t_best_idx = torch.zeros((B, 1), device=x_mid.device, dtype=torch.long)

        # Detached memory masks weighted by `conf^2` (suppresses occluded refs, keeps grads into `mid_occ_head`!)
        m_mem = torch.stack([p_mid.detach().reshape(B, T, N), p_mid_max.detach().reshape(B, T, N)], dim=-1)  # (B,T,N,2)
        w_prev = torch.gather(conf, 1, t_prev_idx).square().view(B, T, 1, 1)
        w_best = torch.gather(conf, 1, t_best_idx).square().view(B, T, 1, 1)
        scale_f = self.logit_scale.float().exp().clamp(max=50.0)
        z_dust_f = self.dustbin_cos.float().clamp(-0.5, 0.95) * scale_f

        base_dim = self.c_mf + 6
        mf_fn = (
            getattr(ck, "triton_mf_bank_flash_q2", None) or getattr(ck, "triton_mf_bank_flash_v1", None)
            if ck is not None
            else None
        )
        if mf_fn is not None and phi_mf_d.is_cuda and c_mf <= 256:
            mf_res = mf_fn(
                phi_mf_d,
                m_mem,
                t_prev_idx,
                t_best_idx,
                w_prev,
                w_best,
                scale_f,
                z_dust_f,
                fg_thresh=0.05,
            )
            p_mid_ch = p_mid_raw.reshape(B, T, N, 1).to(dtype=dtype)
            dense_mf = torch.cat(
                [
                    mf_res["p_warp_mf"],
                    mf_res["f_warp_mf"],
                    mf_res["fg_bg_margin"],
                    mf_res["s_fg"],
                    mf_res["p_dust_mf"],
                    p_mid_ch,
                ],
                dim=-1,
            ).view(B, T, Hp, Wp, base_dim)
        else:
            idx_k_prev = t_prev_idx.view(B, T, 1, 1).expand(B, T, N, c_mf)
            idx_k_best = t_best_idx.view(B, T, 1, 1).expand(B, T, N, c_mf)
            k_prev = torch.gather(phi_mf_d, 1, idx_k_prev)
            k_best = torch.gather(phi_mf_d, 1, idx_k_best)

            idx_m_prev = t_prev_idx.view(B, T, 1, 1).expand(B, T, N, 2)
            idx_m_best = t_best_idx.view(B, T, 1, 1).expand(B, T, N, 2)
            m_prev = torch.gather(m_mem, 1, idx_m_prev) * w_prev
            m_best = torch.gather(m_mem, 1, idx_m_best) * w_best

            k_bank = torch.cat([k_prev, k_best], dim=2).reshape(B * T, 2 * N, c_mf)  # (B*T, 2N, c_mf)
            m_bank = torch.cat([m_prev, m_best], dim=2).reshape(B * T, 2 * N, 2)  # (B*T, 2N, 2)
            q_bt = phi_mf_d.reshape(B * T, N, c_mf)

            # Batched BF16 Tensor-Core matching `[B*T, N, c_mf] @ [B*T, c_mf, 2N]` (zero FP32 268MB copies!)
            cos_sim = torch.bmm(q_bt, k_bank.transpose(1, 2))  # (B*T, N, 2N) in native compute dtype (BF16)
            scale = scale_f.to(dtype=dtype)
            z_dust = z_dust_f.to(dtype=dtype)
            dust_col = z_dust.view(1, 1, 1).expand(B * T, N, 1)
            attn_ext = torch.softmax(torch.cat([cos_sim * scale, dust_col], dim=-1), dim=-1)
            attn = attn_ext[..., : 2 * N]
            p_dust_mf = attn_ext[..., 2 * N :]  # (B*T, N, 1)

            m_bank_d = m_bank.to(dtype=dtype)
            p_warp_mf = torch.bmm(attn, m_bank_d)  # (B*T, N, 2)
            f_warp_mf = torch.bmm(attn, k_bank)  # (B*T, N, c_mf)

            # Empty/full-prompt safe FG-vs-BG margin over the 2N bank keys (native compute dtype!)
            fg_b = (m_bank[..., 1] > 0.05).unsqueeze(1)  # (B*T, 1, 2N)
            has_fg = fg_b.any(dim=-1, keepdim=True)  # (B*T, 1, 1)
            has_bg = (~fg_b).any(dim=-1, keepdim=True)
            neg_two = cos_sim.new_full((), -2.0)
            z_one = cos_sim.new_zeros((B * T, N, 1))
            s_fg = torch.where(has_fg, torch.where(fg_b, cos_sim, neg_two).amax(dim=-1, keepdim=True), z_one)
            s_bg = torch.where(has_bg, torch.where(fg_b, neg_two, cos_sim).amax(dim=-1, keepdim=True), z_one)
            margin = torch.where(has_fg & has_bg, s_fg - s_bg, z_one)

            p_mid_ch = p_mid_raw.reshape(B * T, N, 1).to(dtype=dtype)
            dense_mf = torch.cat(
                [p_warp_mf, f_warp_mf, margin, s_fg, p_dust_mf, p_mid_ch],
                dim=-1,
            ).view(B, T, Hp, Wp, base_dim)

        if self.use_ptr_dist_bank:
            ptr_feats = self._compute_ptr_dist_features(
                phi_mf,
                phi_mf_d,
                p_mid,
                p_mid_max,
                conf,
                t_prev_idx,
                Hp=Hp,
                Wp=Wp,
                dtype=dtype,
            )
            dense_mf = torch.cat([dense_mf, ptr_feats], dim=-1)

        fg_bg_margin_map = dense_mf[..., self.c_mf + 2]  # (B, T, Hp, Wp)
        return {
            "dense": dense_mf,
            "mid_mask_logits": mid_mask_logits.unsqueeze(2),  # (B, T, 1, Hp, Wp) for Aux Head 0
            "p_mid": p_mid,
            "conf": conf,
            "conf_logits": conf_logits,
            "fg_bg_margin": fg_bg_margin_map,
        }


class CausalObjDistQ8(nn.Module):
    """Gen 9A Causal 8-Query Object-vs-Distractor Memory (`4` FG + `4` Distractor) + Mid-Trunk RidgeLDA DiscHead (`c_lda=32`).

    Mounted strictly at `mid_corr_block.obj_dist_q8` so Phase-2 `aux_conv_normuon` routes it cleanly without
    perturbing the `48/48` MXFP8 trunk. Marks `gate_fg.weight`, `gate_bg.weight`, and `base_queries` with
    `_no_weight_decay = True`, and zero-inits `q8_out_proj` for exact step-0 identity (`delta_q8 == 0`).
    """

    def __init__(
        self,
        d_in: int,
        d_q: int = 256,
        c_lda: int = 32,
        n_fg: int = 4,
        n_dist: int = 4,
        *,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.d_in = int(d_in)
        self.d_q = int(d_q)
        self.c_lda = int(c_lda)
        self.n_fg = int(n_fg)
        self.n_dist = int(n_dist)
        self.n_q = self.n_fg + self.n_dist

        # Mid-trunk RidgeLDA linear discriminant head
        self.lda_proj = nn.Linear(self.d_in, self.c_lda, bias=False)
        nn.init.normal_(self.lda_proj.weight, std=min(0.02, 1.0 / math.sqrt(float(self.d_in))))
        self.log_ridge = nn.Parameter(torch.tensor(math.log(math.exp(0.15) - 1.0), dtype=torch.float32))
        self.log_ridge._no_weight_decay = True  # type: ignore[attr-defined]

        # 8 Causal FG + Distractor query slots
        self.base_queries = nn.Parameter(torch.randn(1, self.n_q, self.d_q) * 0.02)
        self.base_queries._no_weight_decay = True  # type: ignore[attr-defined]
        self.k_proj = nn.Linear(self.d_in, self.d_q, bias=False)
        self.v_proj = nn.Linear(self.d_in, self.d_q, bias=False)
        nn.init.normal_(self.k_proj.weight, std=min(0.02, 1.0 / math.sqrt(float(self.d_in))))
        nn.init.normal_(self.v_proj.weight, std=min(0.02, 1.0 / math.sqrt(float(self.d_in))))
        self.q_norm = RMSNorm(self.d_q, eps=eps)
        self.k_norm = RMSNorm(self.d_q, eps=eps)
        self.q_norm.weight._no_weight_decay = True  # type: ignore[attr-defined]
        self.k_norm.weight._no_weight_decay = True  # type: ignore[attr-defined]

        # Update gates — MANDATORY `_no_weight_decay = True` per Lane 2 contract!
        self.gate_fg = nn.Linear(self.d_q, self.d_q, bias=False)
        self.gate_bg = nn.Linear(self.d_q, self.d_q, bias=False)
        nn.init.zeros_(self.gate_fg.weight)
        nn.init.zeros_(self.gate_bg.weight)
        self.gate_fg.weight._no_weight_decay = True  # type: ignore[attr-defined]
        self.gate_bg.weight._no_weight_decay = True  # type: ignore[attr-defined]

        feat_dim = self.n_q + 4  # [A_t (8), fg_max, dist_max, q8_margin, s_lda_mid] = 12
        self.feat_norm = RMSNorm(feat_dim, eps=eps)
        self.feat_norm.weight._no_weight_decay = True  # type: ignore[attr-defined]
        self.q8_out_proj = nn.Linear(feat_dim, self.d_in, bias=False)
        nn.init.zeros_(self.q8_out_proj.weight)
        self.q8_out_proj.weight._lr_scale = 1.0  # type: ignore[attr-defined]

    def forward(
        self,
        x_norm: torch.Tensor,
        prompt_mask: torch.Tensor,
        p_mid: torch.Tensor,
        conf: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """x_norm: `(B, T, Hp, Wp, d_in)`, p_mid: `(B, T, Hp, Wp)`, conf: `(B, T)` -> `(delta_q8, margin_map)`."""
        B, T, Hp, Wp, _ = x_norm.shape
        N = Hp * Wp
        comp_dt = _autocast_compute_dtype(x_norm)
        x_flat = x_norm.reshape(B, T, N, self.d_in)

        # 1. Closed-form FP32 Cholesky Ridge-LDA discriminant on t=0 (c_lda=32)
        z_raw = self.lda_proj(x_flat)  # (B, T, N, c_lda)
        with torch.amp.autocast(device_type=x_norm.device.type, enabled=False):
            z_f = _safe_l2_normalize(z_raw.float(), dim=-1, eps=1e-4)
            z0 = z_f[:, 0]  # (B, N, c_lda)
            m0_2 = _dual_area_max_prompt(prompt_mask, Hp, Wp).float()
            m_fg0 = (m0_2[:, 1] > 0.05).float().reshape(B, N)
            m_bg0 = (1.0 - m_fg0).clamp(0.0, 1.0)
            n_fg = m_fg0.sum(dim=-1, keepdim=True)
            n_bg = m_bg0.sum(dim=-1, keepdim=True)
            valid = (n_fg > 0.5) & (n_bg > 0.5)

            w_fg0 = m_fg0 / n_fg.clamp_min(1.0)
            w_bg0 = m_bg0 / n_bg.clamp_min(1.0)
            mu_fg = torch.bmm(w_fg0.unsqueeze(1), z0).squeeze(1)
            mu_bg = torch.bmm(w_bg0.unsqueeze(1), z0).squeeze(1)
            diff_bg = (z0 - mu_bg.unsqueeze(1)) * torch.sqrt(w_bg0.clamp_min(0.0)).unsqueeze(-1)
            sigma_bg = torch.bmm(diff_bg.transpose(1, 2), diff_bg)
            lam = F.softplus(self.log_ridge.float()).clamp(1e-2, 10.0)
            eye = torch.eye(self.c_lda, device=x_norm.device, dtype=torch.float32).unsqueeze(0)
            L_chol = torch.linalg.cholesky(sigma_bg + lam * eye)
            w_lda = torch.cholesky_solve((mu_fg - mu_bg).unsqueeze(-1), L_chol).squeeze(-1)
            w_lda = _safe_l2_normalize(torch.where(valid, w_lda, 0.0), dim=-1, eps=1e-4)
            s_lda = torch.einsum("btnd,bd->btn", z_f, w_lda)  # (B, T, N)
            s_lda = torch.where(valid.unsqueeze(-1), s_lda, 0.0)

        # 2. Causal 8-Query Object-vs-Distractor memory rollout (t = 0..T-1)
        k_all = self.k_norm(self.k_proj(x_flat)).float()  # (B, T, N, d_q)
        v_all = self.v_proj(x_flat).float()  # (B, T, N, d_q)
        inv_sqrt_d = float(self.d_q) ** -0.5

        q_cur = self.base_queries.float().expand(B, -1, -1)  # (B, 8, d_q)
        q_fg = q_cur[:, : self.n_fg]  # (B, 4, d_q)
        q_bg = q_cur[:, self.n_fg :]  # (B, 4, d_q)

        # Seed t=0 FG quadrants + hard-negative BG patches into initial queries
        with torch.amp.autocast(device_type=x_norm.device.type, enabled=False):
            v0 = v_all[:, 0]  # (B, N, d_q)
            hy = max(1, Hp // 2)
            hx = max(1, Wp // 2)
            qm = torch.zeros((self.n_fg, Hp, Wp), device=x_norm.device, dtype=torch.float32)
            qm[0, :hy, :hx] = 1.0
            if self.n_fg > 1:
                qm[1, :hy, hx:] = 1.0
            if self.n_fg > 2:
                qm[2, hy:, :hx] = 1.0
            if self.n_fg > 3:
                qm[3, hy:, hx:] = 1.0
            qw0 = (m_fg0.view(B, 1, Hp, Wp) * qm.unsqueeze(0)).reshape(B, self.n_fg, N)
            q_has = qw0.sum(dim=-1, keepdim=True) > 0.5
            fg_seed = torch.bmm(qw0 / qw0.sum(dim=-1, keepdim=True).clamp_min(1.0), v0)
            fg_mean = torch.bmm(w_fg0.unsqueeze(1), v0).expand_as(fg_seed)
            q_fg = q_fg + torch.where(q_has, fg_seed, fg_mean) * valid.float().unsqueeze(-1)

            k_dist = min(self.n_dist, N)
            bg_sc0 = torch.where(m_bg0 > 0.5, s_lda[:, 0], torch.full_like(s_lda[:, 0], -1e4))
            neg_idx0 = torch.topk(bg_sc0, k=k_dist, dim=-1).indices  # (B, k_dist)
            bg_seed = torch.gather(v0, 1, neg_idx0.unsqueeze(-1).expand(B, k_dist, self.d_q))
            if k_dist < self.n_dist:
                bg_seed = F.pad(bg_seed, (0, 0, 0, self.n_dist - k_dist))
            q_bg = q_bg + bg_seed * valid.float().unsqueeze(-1)

            p_flat = p_mid.detach().float().reshape(B, T, N).clamp(0.0, 1.0)
            conf_f = conf.detach().float().clamp(0.0, 1.0)  # (B, T)

            feat_steps: list[torch.Tensor] = []
            margin_steps: list[torch.Tensor] = []
            for t in range(T):
                q_cat = torch.cat([q_fg, q_bg], dim=1)
                q_all = self.q_norm(q_cat.to(dtype=self.q_norm.weight.dtype)).float()  # (B, 8, d_q)
                kt = k_all[:, t]  # (B, N, d_q)
                vt = v_all[:, t]  # (B, N, d_q)
                aff = torch.bmm(kt, q_all.transpose(1, 2)) * inv_sqrt_d  # (B, N, 8)
                fg_max = aff[..., : self.n_fg].amax(dim=-1, keepdim=True)
                dist_max = aff[..., self.n_fg :].amax(dim=-1, keepdim=True)
                q8_m = fg_max - dist_max
                s_lda_t = s_lda[:, t].unsqueeze(-1)
                feat_steps.append(torch.cat([aff, fg_max, dist_max, q8_m, s_lda_t], dim=-1))
                margin_steps.append(q8_m.squeeze(-1) + s_lda[:, t])

                # Causal slot update (skip after last frame t == T - 1 so no wasted work!)
                if t + 1 < T:
                    pt = p_flat[:, t]  # (B, N)
                    ct = conf_f[:, t].view(B, 1, 1)
                    # FG slot soft assignment weighted by p_mid[t]
                    fg_attn = torch.softmax(aff[..., : self.n_fg], dim=-1) * pt.unsqueeze(-1)  # (B, N, n_fg)
                    fg_den = fg_attn.sum(dim=1, keepdim=True).clamp_min(1e-4)  # (B, 1, n_fg)
                    u_fg = torch.bmm((fg_attn / fg_den).transpose(1, 2), vt)  # (B, n_fg, d_q)
                    g_fg = torch.sigmoid(self.gate_fg(u_fg.to(dtype=self.gate_fg.weight.dtype)).float())
                    q_fg = q_fg + (ct * g_fg) * (u_fg - q_fg)

                    # Hard-negative distractor slot soft assignment weighted by (1 - p_mid[t]) * sigmoid(s_lda[t])
                    hard_bg_w = (1.0 - pt) * torch.sigmoid(4.0 * s_lda[:, t])
                    bg_attn = torch.softmax(aff[..., self.n_fg :], dim=-1) * hard_bg_w.unsqueeze(-1)
                    bg_den = bg_attn.sum(dim=1, keepdim=True).clamp_min(1e-4)
                    u_bg = torch.bmm((bg_attn / bg_den).transpose(1, 2), vt)
                    g_bg = torch.sigmoid(self.gate_bg(u_bg.to(dtype=self.gate_bg.weight.dtype)).float())
                    q_bg = q_bg + g_bg * (u_bg - q_bg)

            q8_feats = torch.stack(feat_steps, dim=1).view(B, T, Hp, Wp, self.n_q + 4)
            margin_map = torch.stack(margin_steps, dim=1).view(B, T, Hp, Wp)

        delta_q8 = self.q8_out_proj(self.feat_norm(q8_feats.to(dtype=comp_dt)))
        return delta_q8.to(dtype=x_norm.dtype), margin_map


class TrunkMaskFeedbackV2(nn.Module):
    """Gen 10A (`G10-M3`) Closed-Loop Mid-Trunk `6`-ch Diagnostic Feedback + Midpoint Prefix Anchor Refresh.

    Strictly uses original `nn.GroupNorm` (zero `RMSNorm2D`) and zero-init residual gates (`gamma_fb`,
    `gamma_pref`) so Step-0 behavior matches open-loop Gen 9B cleanly while giving `Blocks 4..7` live
    mask/margin/uncertainty/quality feedback and live multi-frame object anchor queries!
    """

    def __init__(self, d_in: int, mem_dim: int = 256, hidden: int = 32, num_anchor_slots: int = 4) -> None:
        super().__init__()
        self.d_in = int(d_in)
        self.mem_dim = int(mem_dim)
        self.num_anchor_slots = int(num_anchor_slots)
        g_norm = min(8, max(1, hidden // 4))
        while hidden % g_norm != 0 and g_norm > 1:
            g_norm -= 1
        self.fb_conv = nn.Sequential(
            nn.Conv2d(6, hidden, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(g_norm, hidden),
            nn.GELU(),
        )
        self.fb_to_trunk = nn.Linear(hidden, self.d_in, bias=False)
        nn.init.normal_(self.fb_to_trunk.weight, std=min(0.02, 1.0 / math.sqrt(float(hidden))))
        self.prefix_refresh = nn.Linear(self.mem_dim, self.d_in, bias=False)
        nn.init.normal_(self.prefix_refresh.weight, std=min(0.02, 1.0 / math.sqrt(float(self.mem_dim))))
        self.gamma_fb = nn.Parameter(torch.tensor(0.0))
        self.gamma_pref = nn.Parameter(torch.tensor(0.0))
        self._retag_no_wd_params()

    def _retag_no_wd_params(self) -> None:
        for p in (self.gamma_fb, self.gamma_pref):
            p._no_weight_decay = True  # type: ignore[attr-defined]
            p._no_muon = True  # type: ignore[attr-defined]

    def _apply(self, fn: Any, recurse: bool = True) -> "TrunkMaskFeedbackV2":
        res = super()._apply(fn, recurse=recurse)
        self._retag_no_wd_params()
        return res

    def forward(
        self,
        m_fb_k: torch.Tensor,                      # [B, K, T, 6, Hp, Wp]
        ptr_summary_k: torch.Tensor | None,        # [B, K, mem_dim]
        valid_objects: torch.Tensor | None,        # [B, K] bool
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(dx_fb_k [B, K, T, Hp, Wp, d_in], delta_prefix [B, num_anchor_slots, d_in])`."""
        B, K, T, _, Hp, Wp = m_fb_k.shape
        h = self.fb_conv(m_fb_k.reshape(B * K * T, 6, Hp, Wp).to(dtype=dtype))
        h_tok = h.permute(0, 2, 3, 1).contiguous()
        dx_k = (self.fb_to_trunk(h_tok) * torch.tanh(self.gamma_fb.to(dtype=dtype))).view(B, K, T, Hp, Wp, self.d_in)
        if valid_objects is not None:
            dx_k = dx_k * valid_objects.to(device=dx_k.device, dtype=dx_k.dtype)[:, :, None, None, None, None]

        S = self.num_anchor_slots
        if ptr_summary_k is not None:
            pref_k = self.prefix_refresh(ptr_summary_k.to(dtype=dtype)) * torch.tanh(self.gamma_pref.to(dtype=dtype))
            if valid_objects is not None:
                pref_k = pref_k * valid_objects.to(device=pref_k.device, dtype=pref_k.dtype)[:, :, None]
            if K >= S:
                delta_pref = pref_k[:, :S]
            else:
                pad = pref_k.new_zeros((B, S - K, self.d_in))
                delta_pref = torch.cat([pref_k, pad], dim=1)
        else:
            delta_pref = dx_k.new_zeros((B, S, self.d_in))
            if torch.is_grad_enabled():
                delta_pref = delta_pref + (0.0 * (self.prefix_refresh.weight.sum() + self.gamma_pref)).to(dtype=dtype)
        return dx_k, delta_pref


class MidTrunkDualCorrBlockV3(nn.Module):
    """Gen 6/9/10A mid-trunk (`L//2`) pinned `t=0` AnchorCV2 + Adjacent4D + `SelfBootstrappedMultiFrameBank` + `SAMURAIMotionGate` + optional `CausalObjDistQ8` / `DiscMF-Triton` / `ObjPtrBank` / `MemQualityHead` / `TrunkMaskFeedbackV2`."""

    def __init__(
        self,
        d_in: int,
        c_mid: int = 192,
        radius: int = 3,
        out_dim: int = 256,
        *,
        use_adj: bool = True,
        bidir_adj: bool = False,
        use_dustbin: bool = True,
        use_dual_softmax_cycle: bool = True,
        use_mf_bank: bool = True,
        c_mf: int = 128,
        use_ptr_dist_bank: bool = False,
        ptr_k_fg: int = 4,
        ptr_k_neg: int = 4,
        use_motion_gate: bool = True,
        use_adaptive_motion_gate: bool = False,
        use_obj_dist_q8: bool = False,
        obj_dist_q8_dim: int = 256,
        obj_dist_q8_mode: str = "triton_v2",
        c_f4: int = 128,
        occ_stats_in_dim: int = 8,
        eps: float = 1e-6,
        use_discmf_triton: bool = False,
        discmf_dim: int = 64,
        use_obj_ptr_bank: bool = False,
        obj_ptr_recent: int = 6,
        obj_ptr_long: int = 10,
        obj_ptr_long_stride: int = 8,
        use_mem_quality_head: bool = False,
        mem_qual_write_thresh: float = 0.35,
        use_trunk_mask_feedback: bool = False,
        use_multi_obj_idbank: bool = False,
        num_anchor_slots: int = 4,
    ) -> None:
        super().__init__()
        self.d_in = int(d_in)
        self.c_mid = int(c_mid)
        self.use_adj = bool(use_adj)
        self.use_mf_bank = bool(use_mf_bank)
        self.use_motion_gate = bool(use_motion_gate)
        self.use_multi_obj_idbank = bool(use_multi_obj_idbank)

        self.mid_q_norm = RMSNorm(d_in, eps=eps)
        self.mid_q_norm.weight._no_weight_decay = True  # type: ignore[attr-defined]
        self.mid_to_corr = nn.Linear(d_in, c_mid, bias=False)
        nn.init.normal_(self.mid_to_corr.weight, std=min(0.02, 1.0 / math.sqrt(float(d_in))))

        self.anchor_cv_mid = AllPairsAnchorCostVolumeV2(
            feat_dim=c_mid,
            use_dustbin=use_dustbin,
            use_dual_softmax_cycle=use_dual_softmax_cycle,
        )
        self.adj_corr_mid: AdjacentFrameCostVolume | None = (
            AdjacentFrameCostVolume(feat_dim=c_mid, radius=radius, out_dim=out_dim, bidir=bidir_adj)
            if self.use_adj
            else None
        )
        self.mf_bank: SelfBootstrappedMultiFrameBank | None = (
            SelfBootstrappedMultiFrameBank(
                d_in=d_in,
                c_mf=min(int(c_mf), c_mid),
                occ_stats_in_dim=occ_stats_in_dim,
                use_ptr_dist_bank=bool(use_ptr_dist_bank),
                ptr_k_fg=int(ptr_k_fg),
                ptr_k_neg=int(ptr_k_neg),
            )
            if self.use_mf_bank
            else None
        )
        self.motion_gate: SAMURAIMotionGate | None = (
            SAMURAIMotionGate(adaptive=bool(use_adaptive_motion_gate)) if self.use_motion_gate else None
        )
        # Mounted strictly at `mid_corr_block.obj_dist_q8` per Lane 2 Phase-2 routing contract!
        self.obj_dist_q8: nn.Module | None
        if bool(use_obj_dist_q8):
            if str(obj_dist_q8_mode) == "legacy_lda":
                self.obj_dist_q8 = CausalObjDistQ8(
                    d_in=d_in,
                    d_q=int(obj_dist_q8_dim),
                    c_lda=min(32, max(16, int(obj_dist_q8_dim) // 4)),
                    eps=eps,
                )
            else:
                from second_opt.vos.causal_objdist_q8_triton import CausalObjDistQ8Triton

                self.obj_dist_q8 = CausalObjDistQ8Triton(
                    d_model=d_in,
                    c_f4=int(c_f4),
                    d_q=int(obj_dist_q8_dim),
                    n_fg=4,
                    n_bg=4,
                    n_heads=4,
                    eps=eps,
                )
        else:
            self.obj_dist_q8 = None

        mid_in_dim = (11 + c_mid) + ((out_dim + 4) if self.use_adj else 0)
        if self.mf_bank is not None:
            mid_in_dim += self.mf_bank.out_dim
        if self.motion_gate is not None:
            mid_in_dim += 3
        self.mid_out_norm = RMSNorm(mid_in_dim, eps=eps)
        self.mid_out_norm.weight._no_weight_decay = True  # type: ignore[attr-defined]
        self.mid_proj_back = nn.Linear(mid_in_dim, d_in, bias=False)
        nn.init.normal_(self.mid_proj_back.weight, std=min(0.02, 1.0 / math.sqrt(float(mid_in_dim))))
        self.gamma_mid = nn.Parameter(torch.full((1, 1, 1, 1, d_in), 0.05))
        self.gamma_mid._no_weight_decay = True  # type: ignore[attr-defined]

        # Gen 10A (`G10-M2a` + `G10-M3`): Strictly Phase-2 hierarchical memory & closed-loop feedback
        mem_dim_g10 = 256
        need_mid_readout = bool(
            use_obj_ptr_bank or use_mem_quality_head or use_multi_obj_idbank or use_trunk_mask_feedback
        )
        if need_mid_readout:
            self.mid_readout_proj: nn.Linear | None = nn.Linear(mid_in_dim, mem_dim_g10, bias=False)
            nn.init.normal_(self.mid_readout_proj.weight, std=min(0.02, 1.0 / math.sqrt(float(mid_in_dim))))
            self.shared_f16_proj: nn.Linear | None = (
                nn.Linear(d_in, mem_dim_g10, bias=False) if bool(use_obj_ptr_bank) else None
            )
            if self.shared_f16_proj is not None:
                nn.init.normal_(self.shared_f16_proj.weight, std=min(0.02, 1.0 / math.sqrt(float(d_in))))
        else:
            self.mid_readout_proj = None
            self.shared_f16_proj = None

        self.disc_mf: nn.Module | None
        self.disc_to_trunk: nn.Linear | None
        if bool(use_discmf_triton):
            from second_opt.vos.hier_rec_mem_triton import DiscMFTriton

            disc_out_dim = 128
            self.disc_mf = DiscMFTriton(d_in=d_in, disc_dim=int(discmf_dim), out_dim=disc_out_dim, eps=eps)
            self.disc_to_trunk = nn.Linear(disc_out_dim, d_in, bias=False)
            nn.init.normal_(self.disc_to_trunk.weight, std=min(0.02, 1.0 / math.sqrt(float(disc_out_dim))))
        else:
            self.disc_mf = None
            self.disc_to_trunk = None

        self.obj_ptr_cross: nn.Module | None
        self.ptr_to_trunk: nn.Linear | None
        if bool(use_obj_ptr_bank):
            from second_opt.vos.hier_rec_mem_triton import ObjPtrCrossAttnMid

            self.obj_ptr_cross = ObjPtrCrossAttnMid(
                mem_dim=mem_dim_g10,
                num_heads=8,
                num_recent_ptrs=int(obj_ptr_recent),
                num_long_ptrs=int(obj_ptr_long),
                long_ptr_stride=int(obj_ptr_long_stride),
                ptr_attn_dim=128,
                inst_sim_dim=64,
            )
            self.ptr_to_trunk = nn.Linear(mem_dim_g10, d_in, bias=False)
            nn.init.normal_(self.ptr_to_trunk.weight, std=min(0.02, 1.0 / math.sqrt(float(mem_dim_g10))))
            self.gamma_ptr_trunk = nn.Parameter(torch.tensor(0.0))
            self.gamma_ptr_trunk._no_weight_decay = True  # type: ignore[attr-defined]
            self.gamma_ptr_trunk._no_muon = True  # type: ignore[attr-defined]
        else:
            self.obj_ptr_cross = None
            self.ptr_to_trunk = None
            self.register_parameter("gamma_ptr_trunk", None)

        self.mem_quality: nn.Module | None
        if bool(use_mem_quality_head):
            from second_opt.vos.hier_rec_mem_triton import MemQualityHead

            self.mem_quality = MemQualityHead(
                mem_dim=mem_dim_g10,
                hidden_dim=128,
                bottleneck_dim=64,
                qual_write_thresh=float(mem_qual_write_thresh),
            )
        else:
            self.mem_quality = None

        self.trunk_fb: TrunkMaskFeedbackV2 | None = (
            TrunkMaskFeedbackV2(d_in=d_in, mem_dim=mem_dim_g10, hidden=32, num_anchor_slots=int(num_anchor_slots))
            if bool(use_trunk_mask_feedback)
            else None
        )

    def forward(
        self,
        x: torch.Tensor,
        prompt_mask: torch.Tensor,
        *,
        occ_stats_in: torch.Tensor | None = None,
        return_corr_aux: bool = False,
        valid_objects: torch.Tensor | None = None,
        id_emb_mid: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        """Return dict with `delta_x`, `u_flow`, `occ_stats`, `corr_aux`, `mid_mask_logits`, `log_g`, `conf`, `occ_logit_mid`, `salience_map`, `dist_margin`, `q8_state`, plus Gen 10A `mid_readout_k`, `delta_prefix`, `pred_iou`, `pred_occ`, `write_scale`, `qual_ok`, `qual_logit`."""
        B, T, Hp, Wp, D = x.shape
        K = int(prompt_mask.shape[1]) if prompt_mask.ndim == 4 else 1
        BK = B * K
        is_mo = bool(self.use_multi_obj_idbank or K > 1)

        # Shared RGB normalization, projection & adjacent correspondence computed ONCE (`1x`)!
        x_norm = self.mid_q_norm(x)
        phi_mid = self.mid_to_corr(x_norm)
        ck_m = _get_corr_kernels()
        if ck_m is not None and hasattr(ck_m, "l2_normalize_last_fast"):
            phi_mid_n = ck_m.l2_normalize_last_fast(phi_mid, phi_mid.dtype)
        else:
            phi_mid_n = F.normalize(phi_mid.float(), p=2.0, dim=-1, eps=1e-6).to(dtype=phi_mid.dtype)

        e_adj_s: torch.Tensor | None = None
        adj_aux_s: torch.Tensor | None = None
        if self.adj_corr_mid is not None:
            e_adj_s, adj_aux_s = self.adj_corr_mid(phi_mid_n, pre_normalized=True)

        if K > 1:
            phi_mid_bk = phi_mid_n.unsqueeze(1).expand(B, K, T, Hp, Wp, self.c_mid).reshape(BK, T, Hp, Wp, self.c_mid)
            pm_bk = prompt_mask.reshape(BK, 1, prompt_mask.shape[-2], prompt_mask.shape[-1])
        else:
            phi_mid_bk = phi_mid_n
            pm_bk = prompt_mask

        # Multi-object FiLM conditioning BEFORE `self.mf_bank` so `mid_mask_head`, `p_mid`, and `alpha_k`
        # are genuinely object-specific across K slots (exact no-op when `id_emb_mid is None`, i.e. non-MO K=1).
        if id_emb_mid is not None:
            e_mid = id_emb_mid.to(dtype=x_norm.dtype)[:, :, None, None, None, :]  # [B, K, 1, 1, 1, D]
            x_norm_bk = (x_norm.unsqueeze(1) * (1.0 + e_mid) + e_mid).reshape(BK, T, Hp, Wp, D)
        elif K > 1:
            x_norm_bk = x_norm.unsqueeze(1).expand(B, K, T, Hp, Wp, D).reshape(BK, T, Hp, Wp, D)
        else:
            x_norm_bk = x_norm

        # Always keep exact GT-pinned t=0 AnchorCV2 in parallel!
        cv = self.anchor_cv_mid(
            phi_mid_bk,
            pm_bk,
            compute_f_warp=True,
            pre_normalized=True,
            return_corr_aux=return_corr_aux,
        )
        feats: list[torch.Tensor] = [cv["dense"]]
        if e_adj_s is not None and adj_aux_s is not None:
            if K > 1:
                feats.append(e_adj_s.unsqueeze(1).expand(B, K, *e_adj_s.shape[1:]).reshape(BK, *e_adj_s.shape[1:]))
                feats.append(adj_aux_s.unsqueeze(1).expand(B, K, *adj_aux_s.shape[1:]).reshape(BK, *adj_aux_s.shape[1:]))
            else:
                feats.extend([e_adj_s, adj_aux_s])

        mid_mask_logits: torch.Tensor | None = None
        p_mid: torch.Tensor | None = None
        conf: torch.Tensor | None = None
        occ_logit_mid: torch.Tensor | None = None
        fg_bg_margin: torch.Tensor | None = None
        if self.mf_bank is not None:
            occ_in_bk = (
                occ_stats_in.unsqueeze(1).expand(B, K, *occ_stats_in.shape[1:]).reshape(BK, *occ_stats_in.shape[1:])
                if (occ_stats_in is not None and K > 1 and occ_stats_in.shape[0] == B)
                else occ_stats_in
            )
            mf_out = self.mf_bank(x_norm_bk, phi_mid_bk, pm_bk, occ_stats_in=occ_in_bk)
            feats.append(mf_out["dense"])
            mid_mask_logits = mf_out["mid_mask_logits"]
            p_mid = mf_out["p_mid"]
            conf = mf_out["conf"]
            occ_logit_mid = mf_out.get("conf_logits")
            fg_bg_margin = mf_out.get("fg_bg_margin")

        if p_mid is None:
            m0_area = _dual_area_max_prompt(pm_bk, Hp, Wp)[:, 0].float()
            pw0 = cv["p_warp"][..., 0].float()
            p_mid = (
                torch.cat([m0_area.unsqueeze(1), pw0[:, 1:]], dim=1)
                if T > 1
                else m0_area.unsqueeze(1)
            )
        if conf is None:
            pw_max = cv["p_warp"][..., 1].float().amax(dim=(-2, -1)).clamp(0.0, 1.0)
            conf = (
                torch.cat([torch.ones_like(pw_max[:, :1]), pw_max[:, 1:]], dim=1)
                if T > 1
                else torch.ones_like(pw_max)
            )

        log_g: torch.Tensor | None = None
        if self.motion_gate is not None:
            mot_feats, log_g = self.motion_gate(p_mid, conf)
            feats.append(mot_feats)

        if (
            ck_m is not None
            and hasattr(ck_m, "triton_concat_rmsnorm")
            and feats[0].is_cuda
            and 2 <= len(feats) <= 5
            and sum(int(t.shape[-1]) for t in feats) <= 2048
            and not self.mid_out_norm._forward_hooks
        ):
            mid_normed = ck_m.triton_concat_rmsnorm(feats, self.mid_out_norm.weight, float(self.mid_out_norm.eps))
        else:
            mid_normed = self.mid_out_norm(torch.cat(feats, dim=-1))
        delta_x_bk = torch.tanh(self.gamma_mid.to(dtype=x.dtype)) * self.mid_proj_back(mid_normed)  # [BK, T, Hp, Wp, D]

        p_mid_k = p_mid.view(B, K, T, Hp, Wp)
        mid_readout_k: torch.Tensor | None = None
        if self.mid_readout_proj is not None:
            mr_tok = self.mid_readout_proj(mid_normed)  # [BK, T, Hp, Wp, 256]
            mid_readout_k = mr_tok.permute(0, 1, 4, 2, 3).contiguous().view(B, K, T, 256, Hp, Wp)

        # Gen 10A MemQualityHead (drives ALL 4 memory write gates: GDN2 Block 5, MFBank, DiscMF, ObjPtrBank!)
        pred_iou: torch.Tensor | None = None
        pred_occ: torch.Tensor | None = None
        write_scale: torch.Tensor | None = None
        qual_ok: torch.Tensor | None = None
        qual_logit: torch.Tensor | None = None
        if self.mem_quality is not None and mid_readout_k is not None:
            mq_cues: dict[str, torch.Tensor] = {}
            if fg_bg_margin is not None:
                mq_cues["disc_margin"] = fg_bg_margin.view(B, K, T, Hp, Wp)
            mq_out = self.mem_quality(
                mid_readout_k,
                p_mid_k,
                prompt_ptr=None,
                corr_cues=mq_cues,
                valid_objects=valid_objects,
            )
            pred_iou = mq_out["pred_iou"]
            pred_occ = mq_out["pred_occ"]
            write_scale = mq_out["write_scale"]
            qual_ok = mq_out["qual_ok"]
            qual_logit = mq_out["qual_logit"]
            if valid_objects is not None and K > 1:
                v_f = valid_objects.to(device=qual_logit.device, dtype=torch.float32).unsqueeze(-1)
                occ_logit_mid = (qual_logit.float() * v_f).sum(dim=1) / v_f.sum(dim=1).clamp_min(1.0)
            else:
                occ_logit_mid = qual_logit.mean(dim=1)  # [B, T] unified calibrated freeze logit for GDN2 Block 5!

        # Gen 10A DiscMF-Triton (D_p=64 diagonal Ridge-LDA + quality-gated Yaad-ETTT, 0 Cholesky!)
        dist_margin: torch.Tensor | None = fg_bg_margin
        disc_margin_k: torch.Tensor | None = None
        if self.disc_mf is not None and self.disc_to_trunk is not None:
            disc_out = self.disc_mf(
                x_norm,
                prompt_mask,
                p_mid_k,
                valid_objects=valid_objects,
                write_scale=write_scale,
                qual_ok=qual_ok,
            )
            disc_f = disc_out["feat_2d"].permute(0, 1, 2, 4, 5, 3).reshape(BK, T, Hp, Wp, -1)
            delta_x_bk = delta_x_bk + self.disc_to_trunk(disc_f.to(dtype=x.dtype))
            disc_margin_k = disc_out["disc_margin"]  # [B, K, T, Hp, Wp]
            dm_bk = disc_margin_k.reshape(BK, T, Hp, Wp)
            dist_margin = dm_bk if dist_margin is None else (dist_margin.float() + dm_bk.float())

        # Gen 10A ObjPtrBank (M=16) + Masked K-Object Cross-Instance Attention (`ObjCrossAttn`)
        ptr_summary_k: torch.Tensor | None = None
        if self.obj_ptr_cross is not None and self.ptr_to_trunk is not None and mid_readout_k is not None:
            assert self.shared_f16_proj is not None
            f16_sh = self.shared_f16_proj(x_norm).permute(0, 1, 4, 2, 3).contiguous()  # [B, T, 256, Hp, Wp]
            ptr_out = self.obj_ptr_cross(
                mid_readout_k,
                f16_sh,
                p_mid_k,
                prompt_mask,
                valid_objects=valid_objects,
                qual_ok=qual_ok,
            )
            mid_readout_k = ptr_out["readout_k"]
            ptr_summary_k = ptr_out["ptr_summary"]  # [B, K, 256]
            g_pt = torch.tanh(self.gamma_ptr_trunk.to(dtype=x.dtype)) if self.gamma_ptr_trunk is not None else 0.0
            dx_ptr = self.ptr_to_trunk(mid_readout_k.permute(0, 1, 2, 4, 5, 3).reshape(BK, T, Hp, Wp, 256).to(dtype=x.dtype))
            delta_x_bk = delta_x_bk + g_pt * dx_ptr
            if "inst_margin" in ptr_out:
                im_bk = ptr_out["inst_margin"].reshape(BK, T, Hp, Wp)
                dist_margin = im_bk if dist_margin is None else (dist_margin.float() + im_bk.float())

        # Gen 9B CausalObjDistQ8Triton (mounted strictly at `mid_corr_block.obj_dist_q8`)
        q8_state: torch.Tensor | None = None
        if self.obj_dist_q8 is not None:
            if hasattr(self.obj_dist_q8, "forward_mid"):
                delta_q8, q8_state = self.obj_dist_q8.forward_mid(
                    x_norm_bk + delta_x_bk, pm_bk, mid_mask_logits=mid_mask_logits, conf=conf
                )
                delta_x_bk = delta_x_bk + delta_q8
            else:
                delta_q8, q8_margin_map = self.obj_dist_q8(x_norm_bk, pm_bk, p_mid, conf)
                delta_x_bk = delta_x_bk + delta_q8
                dist_margin = q8_margin_map if dist_margin is None else (dist_margin.float() + q8_margin_map)

        # Gen 10A TrunkMaskFeedbackV2 + Midpoint Prefix Anchor Refresh (`Block 3 -> 4`)
        delta_prefix: torch.Tensor | None = None
        if self.trunk_fb is not None:
            p_cl = p_mid_k.float().clamp(0.0, 1.0)
            unc_single = 4.0 * p_cl * (1.0 - p_cl)
            if K > 1:
                if valid_objects is not None:
                    v_bool = valid_objects.to(device=p_cl.device, dtype=torch.bool)
                    has_multi = (v_bool.sum(dim=1) > 1)[:, None, None, None, None]
                    p_m = torch.where(v_bool[:, :, None, None, None], p_cl, torch.zeros_like(p_cl))
                else:
                    has_multi = torch.ones((B, 1, 1, 1, 1), device=p_cl.device, dtype=torch.bool)
                    p_m = p_cl
                top2 = torch.topk(p_m, k=2, dim=1).values
                unc_multi = (1.0 - (top2[:, 0:1] - top2[:, 1:2])).expand(B, K, T, Hp, Wp)
                unc_map = torch.where(has_multi, unc_multi, unc_single)
            else:
                unc_map = unc_single
            dm_fb = (
                torch.tanh(0.25 * disc_margin_k.float())
                if disc_margin_k is not None
                else (torch.tanh(0.25 * dist_margin.view(B, K, T, Hp, Wp).float()) if dist_margin is not None else torch.zeros_like(p_cl))
            )
            iou_fb = (
                pred_iou.float()[:, :, :, None, None].expand(B, K, T, Hp, Wp)
                if pred_iou is not None
                else conf.view(B, K, T).float()[:, :, :, None, None].expand(B, K, T, Hp, Wp)
            )
            occ_fb = (
                torch.sigmoid(pred_occ.float())[:, :, :, None, None].expand(B, K, T, Hp, Wp)
                if pred_occ is not None
                else conf.view(B, K, T).float()[:, :, :, None, None].expand(B, K, T, Hp, Wp)
            )
            m_fb_k = torch.stack([p_cl, unc_map, dm_fb, p_cl * iou_fb, iou_fb, occ_fb], dim=3)  # [B, K, T, 6, Hp, Wp]
            if ptr_summary_k is None and mid_readout_k is not None:
                # Pool causal t-mean foreground prototype for prefix refresh when ObjPtrBank is off
                w_p = p_cl.reshape(B, K, T, Hp * Wp)
                w_n = w_p / w_p.sum(dim=-1, keepdim=True).clamp_min(1e-4)
                mr_f = mid_readout_k.float().reshape(B, K, T, 256, Hp * Wp)
                ptr_summary_k = torch.einsum("bktn,bktcn->bkc", w_n, mr_f) / float(max(1, T))
            dx_fb_k, delta_prefix = self.trunk_fb(m_fb_k, ptr_summary_k, valid_objects, x.dtype)
            delta_x_bk = delta_x_bk + dx_fb_k.reshape(BK, T, Hp, Wp, D)

        # Aggregate K object deltas back into single `[B, T, Hp, Wp, D]` shared trunk (bit-exact K=1 identity!)
        if is_mo and (K > 1 or id_emb_mid is not None):
            dx_k = delta_x_bk.view(B, K, T, Hp, Wp, D)
            if id_emb_mid is not None:
                dx_k = dx_k + id_emb_mid.to(dtype=dx_k.dtype)[:, :, None, None, None, :]
            if K > 1:
                w_k = p_mid_k.float().clamp(0.0, 1.0) + 1e-4
                if valid_objects is not None:
                    w_k = w_k * valid_objects.to(device=w_k.device, dtype=torch.float32)[:, :, None, None, None]
                alpha_k = w_k / w_k.sum(dim=1, keepdim=True).clamp_min(1e-4)  # [B, K, T, Hp, Wp]
                delta_x = (alpha_k.to(dtype=dx_k.dtype).unsqueeze(-1) * dx_k).sum(dim=1)
            else:
                delta_x = dx_k[:, 0]
        else:
            delta_x = delta_x_bk

        # Compute [B, T, Hp, Wp] shared-trunk salience map for deep AsymKV-v2 blocks (detached!)
        if K > 1:
            p_sal = p_mid_k.detach().float()
            if valid_objects is not None:
                p_sal = p_sal * valid_objects.to(device=p_sal.device, dtype=torch.float32)[:, :, None, None, None]
            p_max_k = p_sal.amax(dim=1)
            if dist_margin is not None:
                dm_k = dist_margin.detach().float().view(B, K, T, Hp, Wp)
                if valid_objects is not None:
                    v_dm = valid_objects.to(device=dm_k.device, dtype=torch.bool)[:, :, None, None, None]
                    has_any_v = v_dm.any(dim=1, keepdim=True)
                    dm_masked = torch.where(v_dm, dm_k, dm_k.new_full((), -1e4))
                    dm_max_k = torch.where(has_any_v, dm_masked.amax(dim=1, keepdim=True), dm_k[:, :1]).squeeze(1)
                else:
                    dm_max_k = dm_k.amax(dim=1)
                salience_map = p_max_k + 0.5 * torch.sigmoid(dm_max_k)
            else:
                salience_map = p_max_k
        else:
            if dist_margin is not None:
                salience_map = p_mid.detach().float() + 0.5 * torch.sigmoid(dist_margin.detach().float())
            else:
                salience_map = p_mid.detach().float()

        return {
            "delta_x": delta_x,
            "u_flow": cv["u_flow"],
            "occ_stats": cv["occ_stats"],
            "corr_aux": cv.get("corr_aux"),
            "mid_mask_logits": mid_mask_logits,
            "log_g": log_g,
            "conf": conf,
            "occ_logit_mid": occ_logit_mid,
            "salience_map": salience_map,
            "dist_margin": dist_margin,
            "q8_state": q8_state,
            "mid_readout_k": mid_readout_k,
            "delta_prefix": delta_prefix,
            "pred_iou": pred_iou,
            "pred_occ": pred_occ,
            "write_scale": write_scale,
            "qual_ok": qual_ok,
            "qual_logit": qual_logit,
        }


class CutieDRMLayer(nn.Module):
    """Single spatiotemporal object-distractor competition layer with uniform `(d_q, d_q)` bias-free linears.

    All 12 attention projections (`s2p_{q,k,v,o}`, `t_{q,k,v,o}`, `p2s_{q,k,v,o}`) share the exact
    `(d_q, d_q)` shape so `aux_conv_normuon` collapses all 24 matrices across 2 layers into ONE
    `SuperBkt+CG` bucket (`<0.05 ms` optimizer time!).
    """

    def __init__(self, d_q: int = 256, n_heads: int = 4, eps: float = 1e-6) -> None:
        super().__init__()
        self.d_q = int(d_q)
        self.n_heads = int(n_heads)
        self.head_dim = self.d_q // self.n_heads
        assert self.d_q % self.n_heads == 0

        # 1. Slots <- Pixels cross-attention (with opposite SAMURAI motion biases on RAM vs DRM!)
        self.n_s2p_q = RMSNorm(d_q, eps=eps)
        self.n_s2p_kv = RMSNorm(d_q, eps=eps)
        self.s2p_q = nn.Linear(d_q, d_q, bias=False)
        self.s2p_k = nn.Linear(d_q, d_q, bias=False)
        self.s2p_v = nn.Linear(d_q, d_q, bias=False)
        self.s2p_o = nn.Linear(d_q, d_q, bias=False)

        # 2. Joint spatiotemporal Slot <-> Slot self-attention across (B, T*K, d_q)
        self.n_t = RMSNorm(d_q, eps=eps)
        self.t_q = nn.Linear(d_q, d_q, bias=False)
        self.t_k = nn.Linear(d_q, d_q, bias=False)
        self.t_v = nn.Linear(d_q, d_q, bias=False)
        self.t_o = nn.Linear(d_q, d_q, bias=False)

        # 3. Slot ReLU^2 MLP (d_q -> 2*d_q -> d_q)
        self.n_mlp = RMSNorm(d_q, eps=eps)
        self.mlp_w1 = nn.Linear(d_q, 2 * d_q, bias=False)
        self.mlp_w2 = nn.Linear(2 * d_q, d_q, bias=False)

        # 4. Pixels <- Slots read-back cross-attention
        self.n_p2s_q = RMSNorm(d_q, eps=eps)
        self.n_p2s_kv = RMSNorm(d_q, eps=eps)
        self.p2s_q = nn.Linear(d_q, d_q, bias=False)
        self.p2s_k = nn.Linear(d_q, d_q, bias=False)
        self.p2s_v = nn.Linear(d_q, d_q, bias=False)
        self.p2s_o = nn.Linear(d_q, d_q, bias=False)

        for n_mod in (self.n_s2p_q, self.n_s2p_kv, self.n_t, self.n_mlp, self.n_p2s_q, self.n_p2s_kv):
            n_mod.weight._no_weight_decay = True  # type: ignore[attr-defined]

    def _mh_attn(
        self,
        q_in: torch.Tensor,
        k_in: torch.Tensor,
        v_in: torch.Tensor,
        wq: nn.Linear,
        wk: nn.Linear,
        wv: nn.Linear,
        wo: nn.Linear,
        attn_bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        N_b, Lq, C = q_in.shape
        Lk = k_in.shape[1]
        H, Dh = self.n_heads, self.head_dim
        q = wq(q_in).view(N_b, Lq, H, Dh).transpose(1, 2)
        k = wk(k_in).view(N_b, Lk, H, Dh).transpose(1, 2)
        v = wv(v_in).view(N_b, Lk, H, Dh).transpose(1, 2)
        if attn_bias is None:
            y = F.scaled_dot_product_attention(q, k, v)
        else:
            # Tiny [B*T, H, 16, 1024] explicit Tensor-Core BMM avoids SDPA float-mask slow path!
            sc = Dh ** -0.5
            logits = torch.matmul(q, k.transpose(-1, -2)) * sc + attn_bias.to(dtype=q.dtype)
            y = torch.matmul(torch.softmax(logits, dim=-1), v)
        return wo(y.transpose(1, 2).reshape(N_b, Lq, C))

    def forward(
        self,
        slots: torch.Tensor,
        pix: torch.Tensor,
        *,
        s2p_bias: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """slots: `(B, T, K, d_q)`, pix: `(B, T, N, d_q)`, s2p_bias: optional `(B*T, 1, K, N)`."""
        B, T, K, C = slots.shape
        N = pix.shape[2]
        sl_bt = slots.reshape(B * T, K, C)
        px_bt = pix.reshape(B * T, N, C)

        # 1. Slots <- Pixels (motion-biased!)
        kv_p = self.n_s2p_kv(px_bt)
        sl_bt = sl_bt + self._mh_attn(
            self.n_s2p_q(sl_bt), kv_p, kv_p, self.s2p_q, self.s2p_k, self.s2p_v, self.s2p_o, attn_bias=s2p_bias
        )

        # 2. Joint spatiotemporal Slot <-> Slot across (B, T*K, C)
        sl_seq = sl_bt.view(B, T * K, C)
        hn_t = self.n_t(sl_seq)
        sl_seq = sl_seq + self._mh_attn(hn_t, hn_t, hn_t, self.t_q, self.t_k, self.t_v, self.t_o)

        # 3. Slot ReLU^2 MLP
        sl_seq = sl_seq + self.mlp_w2(_relu2(self.mlp_w1(self.n_mlp(sl_seq))))
        sl_bt = sl_seq.view(B * T, K, C)

        # 4. Pixels <- Slots read-back
        kv_s = self.n_p2s_kv(sl_bt)
        px_bt = px_bt + self._mh_attn(
            self.n_p2s_q(px_bt), kv_s, kv_s, self.p2s_q, self.p2s_k, self.p2s_v, self.p2s_o
        )
        return sl_bt.view(B, T, K, C), px_bt.view(B, T, N, C)


class CutieDRMSlotModule(nn.Module):
    """Gen 6 `Cutie-DRM` (`d_q=256`, `8 RAM + 8 Hard-Negative NMS DRM` slots) object-distractor competition module.

    Seeds `8 RAM` slots via FG-masked cross-attention and `8 DRM` slots via zero-label `3x3` NMS hard-negative
    mining at `t=0`, runs 2 layers of motion-biased spatiotemporal competition (reading back into `x_mid`),
    and computes exclusive target-vs-distractor competition `Y_ram - softplus(Y_drm)` directly on semantic `f4`!
    """

    def __init__(
        self,
        d_model: int = 2048,
        d_q: int = 256,
        n_ram: int = 8,
        n_drm: int = 8,
        n_layers: int = 2,
        n_heads: int = 4,
        d_f4: int = 128,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.d_q = int(d_q)
        self.n_ram = int(n_ram)
        self.n_drm = int(n_drm)
        self.n_slots = self.n_ram + self.n_drm

        self.in_norm = RMSNorm(d_model, eps=eps)
        self.in_norm.weight._no_weight_decay = True  # type: ignore[attr-defined]
        self.to_q = nn.Linear(d_model, d_q, bias=False)
        self.from_q = nn.Linear(d_q, d_model, bias=False)
        self.out_norm = RMSNorm(d_q, eps=eps)
        self.out_norm.weight._no_weight_decay = True  # type: ignore[attr-defined]

        nn.init.normal_(self.to_q.weight, std=min(0.02, 1.0 / math.sqrt(float(d_model))))
        nn.init.normal_(self.from_q.weight, std=min(0.02, 1.0 / math.sqrt(float(d_q))))

        self.ram_seed = nn.Parameter(torch.randn(1, self.n_ram, d_q) * 0.02)
        self.drm_pos = nn.Parameter(torch.randn(1, self.n_drm, d_q) * 0.02)
        self.gamma_drm = nn.Parameter(torch.full((1, 1, 1, 1, d_model), 0.05))
        self.ram_seed._no_weight_decay = True  # type: ignore[attr-defined]
        self.drm_pos._no_weight_decay = True  # type: ignore[attr-defined]
        self.gamma_drm._no_weight_decay = True  # type: ignore[attr-defined]

        self.layers = nn.ModuleList([CutieDRMLayer(d_q=d_q, n_heads=n_heads, eps=eps) for _ in range(n_layers)])

        # Exclusive s=4 decoder competition `gamma_slot * (Y_ram - softplus(Y_drm))`
        self.f4_proj = nn.Conv2d(d_f4, d_q, kernel_size=1, bias=False)
        self.gamma_slot = nn.Parameter(torch.zeros(1))
        self.gamma_slot._no_weight_decay = True  # type: ignore[attr-defined]

    def forward(
        self,
        x_mid: torch.Tensor,
        prompt_mask: torch.Tensor,
        *,
        log_g: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(delta_x [B,T,Hp,Wp,d_model], slots [B,T,n_ram+n_drm,d_q])`."""
        B, T, Hp, Wp, _ = x_mid.shape
        N = Hp * Wp
        dtype = _autocast_compute_dtype(x_mid)

        pix = self.to_q(self.in_norm(x_mid)).reshape(B, T, N, self.d_q)
        q0 = pix[:, 0]  # (B, N, d_q)

        # Dual area/max prompt at (Hp, Wp) -> 1px/empty/full prompt safe!
        m0_max = _dual_area_max_prompt(prompt_mask, Hp, Wp)[:, 1].reshape(B, N)  # (B, N)
        m0_fg = m0_max > 0.05  # (B, N)
        has_fg = m0_fg.any(dim=-1, keepdim=True)  # (B, 1)
        has_bg = (~m0_fg).any(dim=-1, keepdim=True)  # (B, 1)

        # 1. Seed `n_ram` target slots via FG-masked cross-attention on t=0 tokens
        ram_seed = self.ram_seed.expand(B, -1, -1).to(dtype=q0.dtype)
        logits_ram = torch.bmm(ram_seed.float(), q0.float().transpose(1, 2)) * (self.d_q ** -0.5)  # (B, n_ram, N)
        masked_ram = logits_ram.masked_fill(~m0_fg.unsqueeze(1), -1e4)
        logits_ram = torch.where(has_fg.unsqueeze(1), masked_ram, logits_ram)
        attn_ram = torch.softmax(logits_ram, dim=-1).to(dtype=q0.dtype)
        ram_0 = ram_seed + torch.bmm(attn_ram, q0)  # (B, n_ram, d_q)

        # 2. Seed `n_drm` hard-negative distractor slots via 3x3 spatial NMS cosine similarity to t=0 FG prototype
        q0_n = F.normalize(q0.float(), p=2.0, dim=-1, eps=1e-6)
        m0_fg_f = m0_fg.float().unsqueeze(-1)  # (B, N, 1)
        fg_proto = F.normalize(
            (q0_n * m0_fg_f).sum(dim=1, keepdim=True) / m0_fg_f.sum(dim=1, keepdim=True).clamp_min(1e-4),
            p=2.0,
            dim=-1,
            eps=1e-6,
        )  # (B, 1, d_q)
        sim_bg = (q0_n * fg_proto).sum(dim=-1)  # (B, N)
        # Mask out FG tokens ONLY when both FG and BG exist (empty/full prompt safe!)
        valid_bg_mine = has_fg & has_bg
        sim_bg = torch.where(valid_bg_mine & m0_fg, torch.full_like(sim_bg, -2.0), sim_bg)
        sim_2d = sim_bg.view(B, 1, Hp, Wp)
        local_max = F.max_pool2d(sim_2d, kernel_size=3, stride=1, padding=1)
        is_peak = (sim_2d >= (local_max - 1e-5)) & (~(valid_bg_mine.view(B, 1, 1, 1) & m0_fg.view(B, 1, Hp, Wp)))
        score_nms = (sim_2d + is_peak.float()).reshape(B, N)

        k_pick = min(self.n_drm, N)
        topk_idx = score_nms.topk(k=k_pick, dim=-1).indices  # (B, k_pick)
        if k_pick < self.n_drm:
            pad_idx = topk_idx[:, :1].expand(B, self.n_drm - k_pick)
            topk_idx = torch.cat([topk_idx, pad_idx], dim=-1)
        drm_tok = torch.gather(q0, 1, topk_idx.unsqueeze(-1).expand(B, self.n_drm, self.d_q))
        drm_0 = drm_tok + self.drm_pos.expand(B, -1, -1).to(dtype=q0.dtype)

        slots = torch.cat([ram_0, drm_0], dim=1).unsqueeze(1).expand(B, T, self.n_slots, self.d_q).contiguous()

        # Build opposite motion-gate biases: +0.25*log_g on RAM, -0.15*clamp(log_g,-4,0) on DRM
        s2p_bias: torch.Tensor | None = None
        if log_g is not None:
            lg_bt = log_g.float().reshape(B * T, 1, N)
            ram_b = (0.25 * lg_bt).expand(B * T, self.n_ram, N)
            drm_b = (-0.15 * lg_bt.clamp(-4.0, 0.0)).expand(B * T, self.n_drm, N)
            s2p_bias = torch.cat([ram_b, drm_b], dim=1).unsqueeze(1).to(dtype=dtype)  # (B*T, 1, K, N)

        for layer in self.layers:
            slots, pix = layer(slots, pix, s2p_bias=s2p_bias)

        pix_5d = pix.view(B, T, Hp, Wp, self.d_q)
        delta_x = torch.tanh(self.gamma_drm.to(dtype=x_mid.dtype)) * self.from_q(self.out_norm(pix_5d))
        return delta_x, slots

    def compute_s4_competition(self, f4: torch.Tensor, slots: torch.Tensor) -> torch.Tensor:
        """Compute exclusive `tanh(gamma_slot) * (Y_ram - softplus(Y_drm))` `(B*T, 1, H4, W4)` on semantic `f4` in native BF16!"""
        ck = _get_corr_kernels()
        if (
            ck is not None
            and getattr(ck, "triton_drm_s4_competition_v1", None) is not None
            and f4.is_cuda
            and f4.shape[1] <= 128
            and self.d_q <= 512
            and self.n_slots <= 32
        ):
            cdtype = _autocast_compute_dtype(f4)
            f4_c = f4.to(dtype=cdtype) if f4.dtype != cdtype else f4
            slots_c = slots.to(dtype=cdtype) if slots.dtype != cdtype else slots
            return ck.triton_drm_s4_competition_v1(
                f4_c,
                self.f4_proj.weight,
                slots_c,
                self.gamma_slot,
                n_ram=self.n_ram,
                scale=6.0,
                eps=1e-6,
            )
        BT, _, H4, W4 = f4.shape
        e_raw = self.f4_proj(f4)  # (B*T, d_q, H4, W4) in compute dtype (BF16)
        e_flat = F.normalize(e_raw, p=2.0, dim=1, eps=1e-6).flatten(2)  # (B*T, d_q, H4*W4)
        q_s = F.normalize(slots.reshape(BT, self.n_slots, self.d_q).to(dtype=e_flat.dtype), p=2.0, dim=-1, eps=1e-6)
        sim = (torch.bmm(q_s, e_flat) * 6.0).view(BT, self.n_slots, H4, W4)
        y_ram = sim[:, : self.n_ram].amax(dim=1, keepdim=True)
        y_drm = sim[:, self.n_ram :].amax(dim=1, keepdim=True)
        return torch.tanh(self.gamma_slot.to(dtype=f4.dtype)) * (y_ram - F.softplus(y_drm))


class PointRendHead(nn.Module):
    """Gen 6C post-decoder semantic `PointRend` head (`+0.07M` params, tiny-object safe).

    Samples semantic decoder features (`f2`, `f4`), full-res RGB (`3`), reused BF16 `sobel_mag` (`1`),
    and detached coarse logit (`1`) at uncertain boundary pixels in native compute dtype (zero FP32 copies!):
      - Training: uses a `4x4` min-`|coarse|` / max-`coarse` pyramid to guarantee dense boundary (`70%`) +
        FG/near-mask (`20%`) + uniform (`10%`) sampling even on tiny `10x10 px` targets, returning
        `(point_logits [B,T,K], point_coords [B,T,K,2], point_valid [B,T,K])` where `point_valid` masks
        strictly to the boundary/near-mask band (`|coarse| < train_band_thresh` or FG-slice `coarse > -1.0`)
        so far-away background / absent frames never inject negative bias.
      - Eval: scatter-adds zero-init bounded residual refinement STRICTLY into uncertain pixels with
        `|coarse| < eval_unc_thresh` (default `2.0`, `p in (0.12, 0.88)`) capped per frame at
        `min(K_eval, max(64, int(2.0 * boundary_count)))` on visible frames (`sigmoid(occ) >= eval_occ_thresh`),
        guaranteeing confident interiors of tiny `50-400 px` objects can NEVER be erased!
    """

    def __init__(
        self,
        d2: int = 64,
        d4: int = 128,
        hidden: int = 192,
        n_pts_train: int = 1024,
        n_pts_eval: int = 2048,
        oversample_ratio: int = 2,
        importance_ratio: float = 0.70,
        train_band_thresh: float = 3.0,
        eval_unc_thresh: float = 2.0,
        eval_occ_thresh: float = 0.35,
    ) -> None:
        super().__init__()
        self.d2 = int(d2)
        self.d4 = int(d4)
        self.hidden = int(hidden)
        self.n_pts_train = int(n_pts_train)
        self.n_pts_eval = int(n_pts_eval)
        self.oversample_ratio = int(oversample_ratio)
        self.importance_ratio = float(importance_ratio)
        self.train_band_thresh = float(train_band_thresh)
        self.eval_unc_thresh = float(eval_unc_thresh)
        self.eval_occ_thresh = float(eval_occ_thresh)

        in_ch = self.d2 + self.d4 + 3 + 1 + 1  # 197 for d2=64, d4=128
        self.mlp = nn.Sequential(
            nn.Conv1d(in_ch, self.hidden, kernel_size=1, bias=True),
            nn.GELU(),
            nn.Conv1d(self.hidden, self.hidden, kernel_size=1, bias=True),
            nn.GELU(),
            nn.Conv1d(self.hidden, 1, kernel_size=1, bias=True),
        )
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def _sample_at_coords(
        self,
        coords_xy: torch.Tensor,
        coarse_bt: torch.Tensor,
        f2: torch.Tensor,
        f4: torch.Tensor,
        rgb_bt: torch.Tensor,
        sobel_mag: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """coords_xy: `(N, K, 2)` in `[-1,1]` -> `(feats [N, in_ch, K], coarse_pt [N, 1, K])` (native dtype, zero FP32 copies!)."""
        grid_f = coords_xy.unsqueeze(2)  # (N, K, 1, 2)
        dtype = f2.dtype
        f2_pt = F.grid_sample(f2, grid_f.to(dtype=f2.dtype), mode="bilinear", align_corners=False).squeeze(-1)
        f4_pt = F.grid_sample(f4, grid_f.to(dtype=f4.dtype), mode="bilinear", align_corners=False).squeeze(-1)
        rgb_det = rgb_bt.detach()
        rgb_pt = F.grid_sample(rgb_det, grid_f.to(dtype=rgb_det.dtype), mode="bilinear", align_corners=False).squeeze(-1)
        if sobel_mag is not None:
            sob_det = sobel_mag.detach()
            sob_pt = F.grid_sample(
                sob_det, grid_f.to(dtype=sob_det.dtype), mode="bilinear", align_corners=False
            ).squeeze(-1)
        else:
            sob_pt = f2_pt.new_zeros((f2_pt.shape[0], 1, coords_xy.shape[1]))
        coarse_det = coarse_bt.detach()
        coarse_pt = F.grid_sample(
            coarse_det, grid_f.to(dtype=coarse_det.dtype), mode="bilinear", align_corners=False
        ).squeeze(-1)
        feats = torch.cat(
            [
                f2_pt,
                f4_pt.to(dtype=dtype),
                rgb_pt.to(dtype=dtype),
                sob_pt.to(dtype=dtype),
                coarse_pt.to(dtype=dtype),
            ],
            dim=1,
        )
        return feats, coarse_pt.float()

    @staticmethod
    def _cell_indices_to_xy(
        cell_idx: torch.Tensor,
        hc: int,
        wc: int,
        stride_p: int,
        h: int,
        w: int,
    ) -> torch.Tensor:
        """Convert pooled cell indices `(N, M)` into sub-cell jittered normalized `[-1, 1]` `(x, y)` coords."""
        cy = (cell_idx // wc).float()
        cx = (cell_idx % wc).float()
        if stride_p > 1:
            jy = torch.rand_like(cy) * float(stride_p)
            jx = torch.rand_like(cx) * float(stride_p)
            py = (cy * float(stride_p) + jy).clamp(0.0, float(h) - 1e-3)
            px = (cx * float(stride_p) + jx).clamp(0.0, float(w) - 1e-3)
        else:
            py = cy + 0.5
            px = cx + 0.5
        gx = (px / float(w)) * 2.0 - 1.0
        gy = (py / float(h)) * 2.0 - 1.0
        return torch.stack([gx, gy], dim=-1)

    def forward(
        self,
        coarse_logits: torch.Tensor,
        f2: torch.Tensor,
        f4: torch.Tensor,
        frames_rgb: torch.Tensor,
        *,
        sobel_mag: torch.Tensor | None = None,
        occ_logits: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """coarse_logits: `(B,T,1,H,W)` -> dict updating `mask_logits` (eval) or emitting `point_logits`/`point_coords`/`point_valid` (train)."""
        B, T, _, H, W = coarse_logits.shape
        N_bt = B * T
        device = coarse_logits.device
        coarse_bt = coarse_logits.reshape(N_bt, 1, H, W)
        rgb_bt = frames_rgb.reshape(N_bt, 3, frames_rgb.shape[-2], frames_rgb.shape[-1])
        if rgb_bt.shape[-2:] != (H, W):
            rgb_bt = F.interpolate(rgb_bt, size=(H, W), mode="bilinear", align_corners=False)

        if self.training:
            n_pts = min(self.n_pts_train, max(16, H * W))
            n_imp = min(n_pts, max(1, int(round(n_pts * self.importance_ratio))))
            n_rem = n_pts - n_imp
            n_fg = min(n_rem, max(1, (2 * n_rem) // 3)) if n_rem > 0 else 0
            n_uni = max(0, n_rem - n_fg)

            coarse_det = coarse_bt.detach()
            abs_det = coarse_det.abs()
            stride_p = 4 if (H >= 16 and W >= 16 and (H % 4 == 0) and (W % 4 == 0)) else 1
            if stride_p > 1:
                cell_min_abs = -F.max_pool2d(-abs_det, kernel_size=stride_p, stride=stride_p).flatten(1).float()
                cell_max_pos = F.max_pool2d(coarse_det, kernel_size=stride_p, stride=stride_p).flatten(1).float()
                hc, wc = H // stride_p, W // stride_p
            else:
                cell_min_abs = abs_det.flatten(1).float()
                cell_max_pos = coarse_det.flatten(1).float()
                hc, wc = H, W
            n_cells = hc * wc

            # 1. 70% boundary-uncertain candidates from 4x4 min-|coarse| cells (4 jittered pts/cell -> 4x denser on tiny 8x8 targets!)
            sub_k = 4 if stride_p > 1 else 1
            k_cand_cells = min(n_cells, max(16, (n_imp * max(1, self.oversample_ratio) + sub_k - 1) // sub_k))
            tie_noise = torch.rand_like(cell_min_abs) * 0.05
            cand_cells = (-(cell_min_abs + tie_noise)).topk(k=k_cand_cells, dim=1).indices
            if sub_k > 1:
                cand_cells = cand_cells.repeat_interleave(sub_k, dim=1)
            if cand_cells.shape[1] < n_imp:
                rep = (n_imp + cand_cells.shape[1] - 1) // cand_cells.shape[1]
                cand_cells = cand_cells.repeat(1, rep)[:, :n_imp]
            cand_xy = self._cell_indices_to_xy(cand_cells, hc, wc, stride_p, H, W)
            cand_c = F.grid_sample(
                coarse_det, cand_xy.unsqueeze(2).to(dtype=coarse_det.dtype), mode="bilinear", align_corners=False
            ).view(N_bt, cand_xy.shape[1])
            imp_idx = (-cand_c.abs()).topk(k=n_imp, dim=1).indices
            imp_xy = torch.gather(cand_xy, 1, imp_idx.unsqueeze(-1).expand(N_bt, n_imp, 2))

            parts_xy: list[torch.Tensor] = [imp_xy]
            # 2. 20% FG/near-mask prioritized points (4 jittered pts/cell -> dense positive samples on tiny objects!)
            if n_fg > 0:
                k_fg = min(n_cells, max(8, (n_fg + sub_k - 1) // sub_k))
                fg_score = cell_max_pos + torch.rand_like(cell_max_pos) * 0.5
                fg_cells = fg_score.topk(k=k_fg, dim=1).indices
                if sub_k > 1:
                    fg_cells = fg_cells.repeat_interleave(sub_k, dim=1)
                if fg_cells.shape[1] < n_fg:
                    rep = (n_fg + fg_cells.shape[1] - 1) // fg_cells.shape[1]
                    fg_cells = fg_cells.repeat(1, rep)
                fg_cells = fg_cells[:, :n_fg]
                parts_xy.append(self._cell_indices_to_xy(fg_cells, hc, wc, stride_p, H, W))
            # 3. 10% uniform random points for global calibration
            if n_uni > 0:
                parts_xy.append(torch.rand((N_bt, n_uni, 2), device=device, dtype=torch.float32) * 2.0 - 1.0)
            pts_xy = torch.cat(parts_xy, dim=1) if len(parts_xy) > 1 else imp_xy

            feats, coarse_pt = self._sample_at_coords(pts_xy, coarse_bt, f2, f4, rgb_bt, sobel_mag)
            raw_delta = self.mlp(feats).float()  # (N_bt, 1, n_pts)
            delta_pt = 3.0 * torch.tanh(raw_delta / 3.0)  # zero-init identity at step 0, smooth +/-3.0 cap
            pt_logits = (coarse_pt + delta_pt).view(B, T, n_pts)

            # Validity mask: strictly keep boundary band |coarse| < train_band_thresh (3.0) + FG-slice near-mask (> -1.0)
            c_flat = coarse_pt.squeeze(1)  # (N_bt, n_pts)
            in_band = c_flat.abs() < self.train_band_thresh
            if n_fg > 0:
                idx_p = torch.arange(n_pts, device=device)
                is_fg_slice = ((idx_p >= n_imp) & (idx_p < (n_imp + n_fg))).unsqueeze(0)
                pt_valid = (in_band | (is_fg_slice & (c_flat > -1.0))).view(B, T, n_pts).float()
            else:
                pt_valid = in_band.view(B, T, n_pts).float()

            return {
                "mask_logits": coarse_logits,
                "point_logits": pt_logits,
                "point_coords": pts_xy.view(B, T, n_pts, 2),
                "point_valid": pt_valid,
            }

        # Eval mode: scatter-add zero-init residual refinement STRICTLY on uncertain boundary pixels
        # (`|coarse| < eval_unc_thresh`, capped at `min(K_eval, max(64, 2 * boundary_count))`) on visible frames!
        K = min(self.n_pts_eval, H * W)
        flat_c = coarse_bt.reshape(N_bt, H * W)
        abs_c = flat_c.detach().abs()
        boundary_count = (abs_c < self.eval_unc_thresh).sum(dim=1, keepdim=True)  # (N_bt, 1)
        max_pts = (2 * boundary_count).clamp(min=64, max=K)  # (N_bt, 1)

        neg_top, unc_idx = (-abs_c).topk(k=K, dim=1)  # (N_bt, K), ascending by |coarse|
        top_abs = -neg_top
        rank = torch.arange(K, device=device).unsqueeze(0)  # (1, K)
        unc_ok = (top_abs < self.eval_unc_thresh) & (rank < max_pts)  # (N_bt, K)

        iy = unc_idx // W
        ix = unc_idx % W
        gx = ((ix.float() + 0.5) / float(W)) * 2.0 - 1.0
        gy = ((iy.float() + 0.5) / float(H)) * 2.0 - 1.0
        pts_xy = torch.stack([gx, gy], dim=-1)  # (N_bt, K, 2)

        feats, _ = self._sample_at_coords(pts_xy, coarse_bt, f2, f4, rgb_bt, sobel_mag)
        raw_delta = self.mlp(feats).float().squeeze(1)  # (N_bt, K)
        delta_pt = (3.0 * torch.tanh(raw_delta / 3.0)).to(dtype=coarse_logits.dtype)
        delta_pt = delta_pt * unc_ok.to(dtype=delta_pt.dtype)
        if occ_logits is not None:
            vis_ok = torch.sigmoid(occ_logits.float()).reshape(B, T) >= self.eval_occ_thresh
            vis_ok[:, 0] = True
            delta_pt = delta_pt * vis_ok.reshape(N_bt, 1).to(dtype=delta_pt.dtype)
        refined_flat = flat_c.clone()
        refined_flat.scatter_add_(1, unc_idx, delta_pt)
        return {"mask_logits": refined_flat.view(B, T, 1, H, W)}


class MVANetROIRefiner(nn.Module):
    """Gen 6 post-decoder occlusion-gated `2x-8x` optical-zoom tiny-object ROI refiner (`+1.16M` params).

    Extracts dynamic soft-bbox crops (`half in [0.125, 0.50]`) from semantic decoder features `[f2, f4, coarse]`,
    runs close-up `32x32` all-pairs anchor cross-attention (`t_crop -> 0_crop`), inverse-warps `delta_crop` back
    to full resolution, and hard-gates by `sigmoid(occ_logits.detach())` so absent frames stay strictly `0.00`!
    """

    def __init__(self, d2: int = 64, d4: int = 128, c_roi: int = 192, roi_sz: int = 32) -> None:
        super().__init__()
        self.d2 = int(d2)
        self.d4 = int(d4)
        self.c_roi = int(c_roi)
        self.roi_sz = int(roi_sz)

        self.in_proj = nn.Conv2d(self.d2 + self.d4 + 1, self.c_roi, kernel_size=1, bias=False)
        self.norm_in = nn.GroupNorm(_gn_groups(self.c_roi), self.c_roi)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(12.0)))
        self.logit_scale._no_weight_decay = True  # type: ignore[attr-defined]

        # Fuse [feat_roi(c_roi), f_warp_roi(c_roi), p_warp_roi(2), s_fg_roi(1), s_bg_roi(1)] -> c_roi
        self.corr_fuse = nn.Sequential(
            ConvGNAct(2 * self.c_roi + 4, self.c_roi, k=3, stride=1, padding=1),
            ConvNeXtBlock2D(self.c_roi, expand=2),
        )
        self.out_head = nn.Conv2d(self.c_roi, 1, kernel_size=1, bias=True)
        nn.init.zeros_(self.out_head.weight)
        nn.init.zeros_(self.out_head.bias)
        self.gamma_roi = nn.Parameter(torch.full((1,), 0.1))
        self.gamma_roi._no_weight_decay = True  # type: ignore[attr-defined]
        self._grid_cache: dict[tuple[int, int, str, int | None], tuple[torch.Tensor, torch.Tensor]] = {}

    def _get_grid_yx(self, h: int, w: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        if not torch.compiler.is_compiling():
            key = (h, w, device.type, device.index)
            cached = self._grid_cache.get(key)
            if cached is not None:
                return cached
        ys = torch.linspace(-1.0, 1.0, h, device=device, dtype=torch.float32)
        xs = torch.linspace(-1.0, 1.0, w, device=device, dtype=torch.float32)
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")
        pair = (yy.contiguous(), xx.contiguous())
        if not torch.compiler.is_compiling():
            self._grid_cache[(h, w, device.type, device.index)] = pair
        return pair

    def forward(
        self,
        coarse_logits: torch.Tensor,
        f2: torch.Tensor,
        f4: torch.Tensor,
        occ_logits: torch.Tensor,
        prompt_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Return occlusion-gated ROI-refined mask logits `(B, T, 1, H, W)` (native BF16, zero FP32 copies!)."""
        B, T, _, H, W = coarse_logits.shape
        N_bt = B * T
        R = self.roi_sz
        dtype = _autocast_compute_dtype(f2)
        coarse_bt = coarse_logits.reshape(N_bt, 1, H, W)

        # 1. Dynamic soft-bbox extraction on s=4 (`t=0` pinned to GT `prompt_mask`)
        H4, W4 = f4.shape[-2], f4.shape[-1]
        p_t0 = F.interpolate(prompt_mask.float(), size=(H4, W4), mode="area")  # (B, 1, H4, W4)
        if T > 1:
            p_rest = F.interpolate(
                torch.sigmoid(coarse_logits[:, 1:].detach().float()).reshape(B * (T - 1), 1, H, W),
                size=(H4, W4),
                mode="area",
            ).view(B, T - 1, H4, W4)
            p_s4 = torch.cat([p_t0, p_rest], dim=1)  # (B, T, H4, W4)
        else:
            p_s4 = p_t0

        yy4, xx4 = self._get_grid_yx(H4, W4, f4.device)
        yy4_b = yy4.view(1, 1, H4, W4)
        xx4_b = xx4.view(1, 1, H4, W4)
        mass = p_s4.sum(dim=(-2, -1))  # (B, T)
        has_mass = mass > 1e-3
        mass_safe = mass.clamp_min(1e-4)

        cy = torch.where(has_mass, (p_s4 * yy4_b).sum(dim=(-2, -1)) / mass_safe, torch.zeros_like(mass))
        cx = torch.where(has_mass, (p_s4 * xx4_b).sum(dim=(-2, -1)) / mass_safe, torch.zeros_like(mass))
        sy = torch.sqrt(
            ((p_s4 * (yy4_b - cy.view(B, T, 1, 1)).square()).sum(dim=(-2, -1)) / mass_safe).clamp_min(1e-4)
        )
        sx = torch.sqrt(
            ((p_s4 * (xx4_b - cx.view(B, T, 1, 1)).square()).sum(dim=(-2, -1)) / mass_safe).clamp_min(1e-4)
        )
        half = torch.where(has_mass, (2.5 * torch.maximum(sy, sx)).clamp(0.125, 0.50), torch.full_like(mass, 0.50))
        cy = cy.clamp(-1.0 + half, 1.0 - half).reshape(N_bt, 1, 1)
        cx = cx.clamp(-1.0 + half, 1.0 - half).reshape(N_bt, 1, 1)
        half_bt = half.reshape(N_bt, 1, 1)

        # 2. Sample magnified `R x R` crops of [f2, f4, coarse.detach()] & `prompt_mask` in native dtype!
        uy, ux = self._get_grid_yx(R, R, f4.device)  # (R, R)
        gx_roi = cx + half_bt * ux.unsqueeze(0)  # (N_bt, R, R)
        gy_roi = cy + half_bt * uy.unsqueeze(0)
        grid_roi = torch.stack([gx_roi, gy_roi], dim=-1)  # (N_bt, R, R, 2)

        f2_roi = F.grid_sample(f2, grid_roi.to(dtype=f2.dtype), mode="bilinear", align_corners=False)
        f4_roi = F.grid_sample(f4, grid_roi.to(dtype=f4.dtype), mode="bilinear", align_corners=False)
        c_det = coarse_bt.detach()
        c_roi_in = F.grid_sample(c_det, grid_roi.to(dtype=c_det.dtype), mode="bilinear", align_corners=False)
        feat_roi = self.norm_in(
            self.in_proj(
                torch.cat([f2_roi, f4_roi.to(dtype=f2_roi.dtype), c_roi_in.to(dtype=f2_roi.dtype)], dim=1)
            )
        )  # (N_bt, c_roi, R, R)

        grid_t0 = grid_roi.view(B, T, R, R, 2)[:, 0]  # (B, R, R, 2)
        m0_roi_area = F.grid_sample(
            prompt_mask.to(dtype=dtype), grid_t0.to(dtype=dtype), mode="bilinear", align_corners=False
        )
        m0_roi_bin = (m0_roi_area > 0.05).to(dtype=dtype)
        m0_roi_2ch = torch.cat([m0_roi_area, m0_roi_bin], dim=1).flatten(2).transpose(1, 2)  # (B, R^2, 2)

        # 3. Close-up `R^2 x R^2` (`1024 x 1024`) all-pairs anchor cross-attention (`P0-1`: Triton Flash CV2 reuse!)
        RR = R * R
        q_n = (
            F.normalize(feat_roi.float(), p=2.0, dim=1, eps=1e-6)
            .to(dtype=dtype)
            .view(B, T, self.c_roi, RR)
            .transpose(-1, -2)
            .contiguous()
        )
        ck = _get_corr_kernels()
        if (
            ck is not None
            and getattr(ck, "triton_anchor_cost_volume_v2", None) is not None
            and q_n.is_cuda
            and self.c_roi <= 256
        ):
            scale_f = self.logit_scale.float().exp().clamp(max=40.0)
            cv_roi = ck.triton_anchor_cost_volume_v2(
                q_n,
                q_n[:, 0].contiguous(),
                m0_roi_2ch.contiguous(),
                z_dust=None,
                logit_scale=scale_f,
                grid_hw=(R, R),
                compute_f_warp=True,
                use_dual_softmax_cycle=False,
                fg_thresh=0.5,
            )
            f_warp_roi = cv_roi["f_warp"].to(dtype=feat_roi.dtype).transpose(-1, -2).reshape(N_bt, self.c_roi, R, R)
            p_warp_roi = cv_roi["p_warp"].to(dtype=feat_roi.dtype).transpose(-1, -2).reshape(N_bt, 2, R, R)
            s_fg = cv_roi["s_fg_max"].to(dtype=feat_roi.dtype).transpose(-1, -2).reshape(N_bt, 1, R, R)
            s_bg = cv_roi["s_bg_max"].to(dtype=feat_roi.dtype).transpose(-1, -2).reshape(N_bt, 1, R, R)
        else:
            k0_n = q_n[:, :1]  # (B, 1, RR, c_roi)
            cos = torch.matmul(q_n, k0_n.transpose(-1, -2))  # (B, T, RR, RR)
            scale = self.logit_scale.float().exp().clamp(max=40.0).to(dtype=cos.dtype)
            attn = torch.softmax(cos * scale, dim=-1)

            f_warp_roi = torch.matmul(attn, k0_n).transpose(-1, -2).reshape(N_bt, self.c_roi, R, R)
            p_warp_roi = torch.matmul(attn, m0_roi_2ch.to(dtype=attn.dtype).unsqueeze(1)).transpose(-1, -2).reshape(N_bt, 2, R, R)

            fg_b = (m0_roi_bin.reshape(B, 1, 1, RR) > 0.5)
            has_fg = fg_b.any(dim=-1, keepdim=True)
            has_bg = (~fg_b).any(dim=-1, keepdim=True)
            neg_two = cos.new_full((), -2.0)
            z_r = cos.new_zeros((B, T, RR, 1))
            s_fg = torch.where(has_fg, torch.where(fg_b, cos, neg_two).amax(dim=-1, keepdim=True), z_r).transpose(-1, -2).reshape(N_bt, 1, R, R)
            s_bg = torch.where(has_bg, torch.where(fg_b, neg_two, cos).amax(dim=-1, keepdim=True), z_r).transpose(-1, -2).reshape(N_bt, 1, R, R)

        fused = self.corr_fuse(torch.cat([feat_roi, f_warp_roi, p_warp_roi, s_fg, s_bg], dim=1))
        delta_crop = self.out_head(fused)  # (N_bt, 1, R, R)

        # 4. Inverse-warp `delta_crop` onto full `(H, W)` in native dtype with zero padding outside ROI
        by, bx = self._get_grid_yx(H, W, f4.device)  # (H, W)
        inv_x = (bx.unsqueeze(0) - cx) / half_bt.clamp_min(1e-4)
        inv_y = (by.unsqueeze(0) - cy) / half_bt.clamp_min(1e-4)
        inv_grid = torch.stack([inv_x, inv_y], dim=-1).to(dtype=delta_crop.dtype)  # (N_bt, H, W, 2)
        delta_full = F.grid_sample(
            delta_crop, inv_grid, mode="bilinear", padding_mode="zeros", align_corners=False
        ).view(B, T, 1, H, W).to(dtype=coarse_logits.dtype)

        # 5. Hard occlusion gate (prevents s8's SA-V empty-frame bloat!)
        occ_gate = torch.sigmoid(occ_logits.detach().float()).view(B, T, 1, 1, 1).to(dtype=coarse_logits.dtype)
        return coarse_logits + torch.tanh(self.gamma_roi.to(dtype=coarse_logits.dtype)) * occ_gate * delta_full


class CorrHyena4DV3(BaseVOSModel):
    """Gen 6 Flagship (`family="corr_4d_v3"` & `"corr_gdn2_v3"`): `2048x8` (`n_prefix=8` 100% MXFP8, `nos8` default)
    with `SelfBootstrappedMultiFrameBank` + `SAMURAIMotionGate` + `CutieDRMSlotModule (d_q=256)` + BF16 Sobel
    + post-decoder `PointRendHead` + optional occlusion-gated `MVANetROIRefiner` + optional `GDN2` (`kind="G"`) trunk!
    """

    def __init__(self, config: VOSModelConfig) -> None:
        super().__init__()
        self.config = config
        self._enable_crossblock_l2: bool = True
        assert len(config.layer_pattern) == config.n_layers
        hp = config.img_size // config.patch_size
        wp = config.img_size // config.patch_size
        l_cache = (max(2, config.t_len), max(2, hp), max(2, wp))

        self.stem = HighResBoundaryStem(c2=config.stem_c2, c4=config.stem_c4, norm_type=config.stem_norm)
        self.patch_embed = PromptPatchEmbed(config.d_model, patch_size=config.patch_size)
        self.id_bank: MultiObjIDBank | None = (
            MultiObjIDBank(
                k_bank=int(config.multi_obj_k_bank),
                c4=int(config.stem_c4),
                d_model=int(config.d_model),
                dec_dim=int(config.dec_dim),
                p_canonical=float(config.multi_obj_p_canonical),
                p_k1_drop=float(config.multi_obj_p_k1_drop),
            )
            if bool(config.use_multi_obj_idbank)
            else None
        )

        if config.delta_num_anchors > 0:
            self.anchor_tok: PromptAnchorTokenizer | None = PromptAnchorTokenizer(
                c4=config.stem_c4,
                trunk_dim=config.d_model,
                dec_dim=None,
                num_anchors=config.delta_num_anchors,
                eps=config.rms_norm_eps,
            )
        else:
            self.anchor_tok = None

        if config.num_registers > 0:
            if "A" not in config.layer_pattern:
                raise ValueError("num_registers > 0 requires at least one 'A' (FlashAttention3D) block")
            self.registers: nn.Parameter | None = nn.Parameter(
                torch.randn(1, int(config.num_registers), config.d_model) * 0.02
            )
            self.registers._no_weight_decay = True  # type: ignore[attr-defined]
        else:
            self.register_parameter("registers", None)

        c_feat = int(config.corr_feat_dim)
        c_out = int(config.corr_out_dim)
        self.corr_enc = nn.Sequential(
            ConvGNAct(config.stem_c4, c_feat, k=3, stride=2, padding=1, norm_type=config.stem_norm),
            ConvNeXtBlock2D(c_feat, expand=2, norm_type=config.stem_norm),
            ConvGNAct(c_feat, c_feat, k=3, stride=2, padding=1, norm_type=config.stem_norm),
        )
        self.anchor_cv_in = AllPairsAnchorCostVolumeV2(
            feat_dim=c_feat,
            use_dustbin=bool(config.corr_dustbin),
            use_dual_softmax_cycle=bool(config.corr_dual_softmax_cycle),
        )
        self.adj_corr_in = AdjacentFrameCostVolume(
            feat_dim=c_feat,
            radius=config.corr_radius,
            out_dim=c_out,
            bidir=bool(config.corr_bidir_adj),
        )
        in_corr_dim = (11 + c_feat) + (c_out + 4)
        self.corr_in_norm = RMSNorm(in_corr_dim, eps=config.rms_norm_eps)
        self.corr_in_norm.weight._no_weight_decay = True  # type: ignore[attr-defined]
        self.corr_to_trunk = nn.Linear(in_corr_dim, config.d_model, bias=False)
        nn.init.normal_(self.corr_to_trunk.weight, std=min(0.02, 1.0 / math.sqrt(float(in_corr_dim))))
        self.gamma_in = nn.Parameter(torch.full((1, 1, 1, 1, config.d_model), 0.1))
        self.gamma_in._no_weight_decay = True  # type: ignore[attr-defined]

        # Mid-trunk dual-time correspondence v3 (`MFBank` + `SAMURAI-MotionGate` + pinned `t=0` AnchorCV2)
        self.corr_mid_requery = bool(config.corr_mid_requery)
        self.mid_requery_idx = max(0, config.n_layers // 2 - 1)
        if self.corr_mid_requery:
            self.mid_corr_block: MidTrunkDualCorrBlockV3 | None = MidTrunkDualCorrBlockV3(
                d_in=config.d_model,
                c_mid=int(config.corr_mid_dim),
                radius=config.corr_radius,
                out_dim=int(config.corr_mid_out_dim),
                use_adj=bool(config.corr_mid_adj),
                bidir_adj=bool(config.corr_bidir_adj),
                use_dustbin=bool(config.corr_dustbin),
                use_dual_softmax_cycle=bool(config.corr_dual_softmax_cycle),
                use_mf_bank=bool(config.use_mf_bank),
                c_mf=int(config.mf_bank_dim),
                use_ptr_dist_bank=bool(config.use_ptr_dist_bank),
                ptr_k_fg=int(config.ptr_dist_k_fg),
                ptr_k_neg=int(config.ptr_dist_k_neg),
                use_motion_gate=bool(config.use_motion_gate),
                use_adaptive_motion_gate=bool(config.use_adaptive_motion_gate),
                use_obj_dist_q8=bool(config.use_obj_dist_q8),
                obj_dist_q8_dim=int(config.obj_dist_q8_dim),
                obj_dist_q8_mode=str(config.obj_dist_q8_mode),
                c_f4=max(64, int(config.dec_dim) // 2),
                occ_stats_in_dim=8,
                eps=config.rms_norm_eps,
                use_discmf_triton=bool(config.use_discmf_triton),
                discmf_dim=int(config.discmf_dim),
                use_obj_ptr_bank=bool(config.use_obj_ptr_bank),
                obj_ptr_recent=int(config.obj_ptr_recent),
                obj_ptr_long=int(config.obj_ptr_long),
                obj_ptr_long_stride=int(config.obj_ptr_long_stride),
                use_mem_quality_head=bool(config.use_mem_quality_head),
                mem_qual_write_thresh=float(config.mem_qual_write_thresh),
                use_trunk_mask_feedback=bool(config.use_trunk_mask_feedback),
                use_multi_obj_idbank=bool(config.use_multi_obj_idbank),
                num_anchor_slots=max(1, int(config.delta_num_anchors)),
            )
        else:
            self.mid_corr_block = None

        d4 = max(64, config.dec_dim // 2)
        d2 = (
            int(config.fast_2tap_d2)
            if (bool(config.use_fast_2tap_v2) and int(config.fast_2tap_d2) > 0)
            else max(32, config.dec_dim // 4)
        )
        self.cutie_drm: CutieDRMSlotModule | None = (
            CutieDRMSlotModule(
                d_model=config.d_model,
                d_q=int(config.drm_dim),
                n_ram=int(config.drm_num_ram),
                n_drm=int(config.drm_num_drm),
                n_layers=int(config.drm_layers),
                n_heads=int(config.drm_heads),
                d_f4=d4,
                eps=config.rms_norm_eps,
            )
            if bool(config.use_cutie_drm)
            else None
        )

        trunk_film: Literal["none", "patch_mean", "prompt_fg"] = (
            "none" if config.film_mode == "auto" else config.film_mode
        )
        self.first_a_idx = next((i for i, k in enumerate(config.layer_pattern) if k == "A"), -1)
        self.use_value_resid = bool(config.use_value_resid) and (self.first_a_idx >= 0)
        L_denom = max(1, config.n_layers - 1)
        self.blocks = nn.ModuleList(
            [
                VOSHybridBlock(
                    d_model=config.d_model,
                    d_ff=config.d_ff,
                    kind=kind,  # type: ignore[arg-type]
                    l_cache=l_cache,
                    mlp_type=config.mlp_type,
                    head_dim=config.head_dim,
                    qk_norm=config.qk_norm,
                    use_3d_rope=config.use_3d_rope,
                    temporal_rope=config.temporal_rope,
                    rope_mode=config.rope_mode,
                    fov_norm_rope=config.fov_norm_rope,
                    kernel_hidden_dim=config.kernel_hidden_dim,
                    kernel_num_layers=config.kernel_num_layers,
                    num_blocks=config.num_blocks,
                    film_mode=trunk_film,
                    film_hidden_dim=config.film_hidden_dim,
                    film_weight_decay=config.film_weight_decay,
                    causal_temporal=config.causal_temporal,
                    spatial_temporal_mode=config.spatial_temporal_mode,
                    kernel_groups=config.kernel_groups,
                    short_conv_mode=config.short_conv_mode,
                    out_linear_lr_scale=config.out_linear_lr_scale,
                    use_value_resid=(
                        self.use_value_resid
                        and (kind == "A")
                        and (bi > self.first_a_idx)
                        and not (
                            int(config.asym_kv_topk_k) > 0
                            and bi > self.mid_requery_idx
                            and str(config.asym_kv_v0_resid_mode) == "off"
                        )
                    ),
                    asym_kv_pool=bool(config.asym_kv_pool) and (kind == "A"),
                    asym_kv_min_hw=int(config.asym_kv_min_hw),
                    asym_kv_topk_k=(
                        int(config.asym_kv_topk_k) if (kind == "A" and bi > self.mid_requery_idx) else 0
                    ),
                    asym_kv_v0_resid_mode=str(config.asym_kv_v0_resid_mode),
                    use_fp8_sdpa=bool(config.use_fp8_sdpa) and (kind == "A"),
                    use_m3=bool(config.use_m3) and (kind == "G"),
                    use_occ_freeze=(
                        (bool(config.use_gdn2_occ_freeze) or bool(config.use_mem_quality_head))
                        and (kind == "G")
                        and (bi > self.mid_requery_idx)
                    ),
                    use_gluon_gdn2=bool(config.use_gluon_gdn2) and (kind == "G"),
                    use_gluon_nvfp4_fwd=bool(config.use_gluon_nvfp4_fwd),
                    nvfp4_save_hpre_fp8=bool(config.nvfp4_save_hpre_fp8),
                    yaad_heads=int(config.yaad_heads),
                    yaad_ns_steps=int(config.yaad_ns_steps),
                    yaad_huber_mode=config.yaad_huber_mode,
                    drop_path=config.drop_path_rate * (float(bi) / float(L_denom)),
                    rms_norm_eps=config.rms_norm_eps,
                    hyena_backend=config.hyena_backend,
                )
                for bi, kind in enumerate(config.layer_pattern)
            ]
        )

        if bool(config.use_sprint_vos):
            from second_opt.vos.sprint_vos import SprintConfig, SprintDenseResidualFusion

            self._sprint_cfg: Any = SprintConfig(
                keep_ratio=float(config.sprint_keep_ratio),
                salient_frac=float(config.sprint_salient_frac),
                dense_init_gamma=float(config.sprint_dense_init_gamma),
                active=True,
            )
            self.sprint_fusion: nn.Module | None = SprintDenseResidualFusion(
                config.d_model,
                eps=float(config.rms_norm_eps),
                init_gamma=float(config.sprint_dense_init_gamma),
            )
        else:
            self._sprint_cfg = None
            self.sprint_fusion = None
        self._last_sprint_info: dict[str, Any] = {}

        self.norm_f = RMSNorm(config.d_model, eps=config.rms_norm_eps)
        self.norm_f.weight._no_weight_decay = True  # type: ignore[attr-defined]

        L = config.n_layers
        if bool(config.two_tap_decoder) and L >= 2:
            mid_tap = max(0, L // 2 - 1)
            last_tap = L - 1
            if mid_tap == last_tap:
                mid_tap = max(0, last_tap - 1)
            self.tap_indices = sorted({mid_tap, last_tap})
        else:
            self.tap_indices = sorted(
                {
                    max(0, L // 4 - 1),
                    max(0, L // 2 - 1),
                    max(0, (3 * L) // 4 - 1),
                    L - 1,
                }
            )
        self._use_flat_reg_concat: bool = True
        self._pre_trunk_wait_fn: Any = None
        occ_stats_dim = 16 if self.corr_mid_requery else 8
        skip_aux0 = bool(self.mid_corr_block is not None and self.mid_corr_block.mf_bank is not None)
        self.decoder = SimpleFPNSkipDecoderV2(
            d_model=config.d_model,
            n_taps=len(self.tap_indices),
            dec_dim=config.dec_dim,
            c2=config.stem_c2,
            c4=config.stem_c4,
            patch_size=config.patch_size,
            use_dual_path_s4=config.use_dual_path_s4,
            use_convex_upsample=config.use_convex_upsample,
            use_s2_convex_up=config.use_s2_convex_up,
            use_s8_anchor_corr=config.use_s8_anchor_corr,
            use_sobel_boundary=config.use_sobel_boundary,
            occ_stats_dim=occ_stats_dim,
            use_s8_aux=config.use_s8_aux,
            occ_detach_trunk=bool(config.occ_detach_trunk),
            skip_aux0=skip_aux0,
            norm_type=config.stem_norm,
            use_devos_skip=bool(config.use_devos_skip),
            devos_n_points=int(config.devos_n_points),
            devos_max_offset_px=float(config.devos_max_offset_px),
            use_iter_corr_2pass=bool(config.use_iter_corr_2pass),
            iter_corr_dim=int(config.iter_corr_dim),
            iter_corr_radius=int(config.iter_corr_radius),
            use_pixelshuffle_4x=bool(config.use_pixelshuffle_4x),
            use_fast_2tap_v2=bool(config.use_fast_2tap_v2),
            fast_2tap_slim_s2=bool(config.fast_2tap_slim_s2),
            fast_2tap_d2=int(config.fast_2tap_d2),
            use_fast_ic2=bool(config.use_fast_ic2),
            use_hr64_ridgelda=bool(config.use_hr64_ridgelda),
            hr64_lda_dim=int(config.hr64_lda_dim),
            use_s8_win_fusion=bool(config.use_s8_win_fusion),
            s8_win_dim=int(config.s8_win_dim),
            use_ring_proto=bool(config.use_ring_proto),
            use_occ_head_v2=bool(config.use_occ_head_v2),
            use_s8_recmem=bool(config.use_s8_recmem),
            s8_glm_heads=int(config.s8_glm_heads),
            s8_glm_head_dim=int(config.s8_glm_head_dim),
            use_multi_obj_idbank=bool(config.use_multi_obj_idbank),
        )

        # Gen 10A (`G10-M3`): DDP-safe AlphaFold2-style `no_grad` Pass-1 Recycled-Top2 (`Blocks 6..7`)
        self._recycle_step_counter: int = 0
        if bool(config.use_recycled_top2):
            self.recycle_conv: nn.Sequential | None = nn.Sequential(
                nn.Conv2d(4, 32, kernel_size=3, padding=1, bias=False),
                nn.GroupNorm(8, 32),
                nn.GELU(),
            )
            self.recycle_to_trunk: nn.Linear | None = nn.Linear(32, config.d_model, bias=False)
            nn.init.zeros_(self.recycle_to_trunk.weight)
            self.gamma_recycle: nn.Parameter | None = nn.Parameter(torch.tensor(0.0))
            self.gamma_recycle._no_weight_decay = True  # type: ignore[attr-defined]
            self.gamma_recycle._no_muon = True  # type: ignore[attr-defined]
        else:
            self.recycle_conv = None
            self.recycle_to_trunk = None
            self.register_parameter("gamma_recycle", None)

        self.roi_refiner: MVANetROIRefiner | None = (
            MVANetROIRefiner(d2=d2, d4=d4, c_roi=int(config.roi_dim), roi_sz=int(config.roi_size))
            if bool(config.use_roi_refiner)
            else None
        )
        self.pointrend_head: PointRendHead | None = (
            PointRendHead(
                d2=d2,
                d4=d4,
                hidden=int(config.pointrend_hidden),
                n_pts_train=int(config.pointrend_train_pts),
                n_pts_eval=int(config.pointrend_eval_pts),
                train_band_thresh=float(config.pointrend_train_band),
                eval_unc_thresh=float(config.pointrend_eval_unc_thresh),
                eval_occ_thresh=float(config.pointrend_eval_occ_thresh),
            )
            if bool(config.use_pointrend)
            else None
        )

        for blk in self.blocks:
            _init_vos_block_weights(blk, config.d_model, config.n_layers)

    def compile_blocks(self, mode: str = "default") -> None:
        for i in range(len(self.blocks)):
            self.blocks[i] = torch.compile(self.blocks[i], mode=mode)

    def iter_matrix_blocks(self) -> list[tuple[int, str, nn.Module]]:
        return [(i, f"blocks.{i}", getattr(b, "_orig_mod", b)) for i, b in enumerate(self.blocks)]

    def _run_block(
        self,
        blk: nn.Module,
        x_in: torch.Tensor,
        regs: torch.Tensor | None,
        prompt_mask: torch.Tensor,
        v0: torch.Tensor | None,
        need_v0: bool,
        vis_gate: torch.Tensor | None = None,
        occ_logit: torch.Tensor | None = None,
        salience_map: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        use_ckpt = bool(self.config.grad_checkpoint and self.training)
        orig_blk = getattr(blk, "_orig_mod", blk)
        pass_vis = vis_gate is not None and getattr(orig_blk, "_gdn2_accepts_vis", False)
        pass_occ = occ_logit is not None and getattr(orig_blk, "_gdn2_accepts_occ_freeze", False)
        pass_sal = salience_map is not None and getattr(orig_blk, "_fa_accepts_salience", False)
        occ_arg = occ_logit if pass_occ else None
        sal_arg = salience_map if pass_sal else None
        vis_arg = vis_gate if pass_vis else None
        if regs is None:
            if need_v0:
                if use_ckpt:
                    x_out, v_cap = grad_ckpt(
                        lambda t_i, pm_i, sal_i, b=blk: (lambda r: (r[0], r[1][1]))(
                            b(t_i, prompt_mask=pm_i, salience_map=sal_i, return_kv=True)
                        ),
                        x_in,
                        prompt_mask,
                        sal_arg,
                        use_reentrant=False,
                    )
                    return x_out, None, v_cap
                x_out, kv = blk(x_in, prompt_mask=prompt_mask, salience_map=sal_arg, return_kv=True)
                return x_out, None, (kv[1] if kv is not None else None)
            if use_ckpt:
                v0_arg = v0 if (v0 is not None and getattr(orig_blk, "use_value_resid", False)) else None
                x_out = grad_ckpt(
                    lambda t_i, pm_i, v0_i, vg_i, oc_i, sl_i, b=blk: b(
                        t_i,
                        prompt_mask=pm_i,
                        v0_resid=v0_i,
                        vis_gate=vg_i,
                        occ_logit=oc_i,
                        salience_map=sl_i,
                    ),
                    x_in,
                    prompt_mask,
                    v0_arg,
                    vis_arg,
                    occ_arg,
                    sal_arg,
                    use_reentrant=False,
                )
                return x_out, None, v0
            x_out = blk(
                x_in,
                prompt_mask=prompt_mask,
                v0_resid=v0,
                vis_gate=vis_arg,
                occ_logit=occ_arg,
                salience_map=sal_arg,
            )
            return x_out, None, v0

        if need_v0:
            if use_ckpt:
                x_out, r_out, v_cap = grad_ckpt(
                    lambda t_i, r_i, pm_i, sal_i, b=blk: (lambda r: (r[0], r[1], r[2][1]))(
                        b(t_i, prompt_mask=pm_i, registers=r_i, salience_map=sal_i, return_kv=True)
                    ),
                    x_in,
                    regs,
                    prompt_mask,
                    sal_arg,
                    use_reentrant=False,
                )
                return x_out, r_out, v_cap
            x_out, r_out, kv = blk(
                x_in, prompt_mask=prompt_mask, registers=regs, salience_map=sal_arg, return_kv=True
            )
            return x_out, r_out, (kv[1] if kv is not None else None)
        if use_ckpt:
            v0_arg = v0 if (v0 is not None and getattr(orig_blk, "use_value_resid", False)) else None
            x_out, r_out = grad_ckpt(
                lambda t_i, r_i, pm_i, v0_i, vg_i, oc_i, sl_i, b=blk: b(
                    t_i,
                    prompt_mask=pm_i,
                    registers=r_i,
                    v0_resid=v0_i,
                    vis_gate=vg_i,
                    occ_logit=oc_i,
                    salience_map=sl_i,
                ),
                x_in,
                regs,
                prompt_mask,
                v0_arg,
                vis_arg,
                occ_arg,
                sal_arg,
                use_reentrant=False,
            )
            return x_out, r_out, v0
        x_out, r_out = blk(
            x_in,
            prompt_mask=prompt_mask,
            registers=regs,
            v0_resid=v0,
            vis_gate=vis_arg,
            occ_logit=occ_arg,
            salience_map=sal_arg,
        )
        return x_out, r_out, v0

    def _run_flat_register_block(
        self,
        blk: nn.Module,
        x_cat: torch.Tensor,
        grid_thw: tuple[int, int, int],
        R: int,
        v0: torch.Tensor | None,
        need_v0: bool,
        prompt_mask: torch.Tensor | None = None,
        occ_logit: torch.Tensor | None = None,
        salience_map: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Run a `'G'`, `'Y'`, or `'A'` `VOSHybridBlock` directly on flat `[B, R + L, C]` tokens (`S5b`)."""
        use_ckpt = bool(self.config.grad_checkpoint and self.training)
        orig_blk = getattr(blk, "_orig_mod", blk)
        pass_pm = prompt_mask is not None and getattr(orig_blk, "kind", None) == "Y"
        pass_occ = occ_logit is not None and getattr(orig_blk, "_gdn2_accepts_occ_freeze", False)
        pass_sal = salience_map is not None and getattr(orig_blk, "_fa_accepts_salience", False)
        pm_arg = prompt_mask if pass_pm else None
        occ_arg = occ_logit if pass_occ else None
        sal_arg = salience_map if pass_sal else None
        if not use_ckpt:
            if need_v0:
                out_cat, kv = orig_blk.forward_flat_registers(
                    x_cat,
                    grid_thw=grid_thw,
                    n_prefix_tokens=R,
                    prompt_mask=pm_arg,
                    occ_logit=occ_arg,
                    salience_map=sal_arg,
                    return_kv=True,
                )
                return out_cat, (kv[1] if kv is not None else None)
            out_cat = orig_blk.forward_flat_registers(
                x_cat,
                grid_thw=grid_thw,
                n_prefix_tokens=R,
                prompt_mask=pm_arg,
                v0_resid=v0,
                occ_logit=occ_arg,
                salience_map=sal_arg,
                return_kv=False,
            )
            return out_cat, v0

        if need_v0:
            out_cat, v_cap = grad_ckpt(
                lambda xc_i, sal_i, b=orig_blk: (lambda r: (r[0], r[1][1]))(
                    b.forward_flat_registers(
                        xc_i, grid_thw=grid_thw, n_prefix_tokens=R, salience_map=sal_i, return_kv=True
                    )
                ),
                x_cat,
                sal_arg,
                use_reentrant=False,
            )
            return out_cat, v_cap
        v0_arg = v0 if (v0 is not None and getattr(orig_blk, "use_value_resid", False)) else None
        out_cat = grad_ckpt(
            lambda xc_i, v0_i, pm_i, oc_i, sl_i, b=orig_blk: b.forward_flat_registers(
                xc_i,
                grid_thw=grid_thw,
                n_prefix_tokens=R,
                prompt_mask=pm_i,
                v0_resid=v0_i,
                occ_logit=oc_i,
                salience_map=sl_i,
                return_kv=False,
            ),
            x_cat,
            v0_arg,
            pm_arg,
            occ_arg,
            sal_arg,
            use_reentrant=False,
        )
        return out_cat, v0

    def _compute_recycle_delta(
        self,
        mask_logits_p1: torch.Tensor,         # [B, T, K, H, W] detached
        Hp: int,
        Wp: int,
        valid_objects: torch.Tensor | None,
        id_emb_mid: torch.Tensor | None,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Compute `[B, T, Hp, Wp, D]` AlphaFold2-style detached Pass-1 mask recycling delta for `Blocks 6..7`."""
        assert self.recycle_conv is not None and self.recycle_to_trunk is not None and self.gamma_recycle is not None
        B, T, K, H, W = mask_logits_p1.shape
        p1 = torch.sigmoid(mask_logits_p1.detach().float())  # [B, T, K, H, W]
        p1_flat = p1.reshape(B * T * K, 1, H, W)
        p_area = F.interpolate(p1_flat, size=(Hp, Wp), mode="area")
        p_max = F.adaptive_max_pool2d(p1_flat, (Hp, Wp))
        gx = F.pad((p_area[:, :, :, 1:] - p_area[:, :, :, :-1]).abs(), (0, 1, 0, 0))
        gy = F.pad((p_area[:, :, 1:, :] - p_area[:, :, :-1, :]).abs(), (0, 0, 0, 1))
        edge_s16 = (gx + gy).clamp(0.0, 2.0)
        p_a5 = p_area.view(B, T, K, Hp, Wp)
        unc_s16_single = 4.0 * p_area * (1.0 - p_area)
        if K > 1:
            if valid_objects is not None:
                v_bool = valid_objects.to(device=p_a5.device, dtype=torch.bool)
                has_multi = (v_bool.sum(dim=1) > 1)[:, None, None, None, None]
                p_m = torch.where(v_bool[:, None, :, None, None], p_a5, torch.zeros_like(p_a5))
            else:
                has_multi = torch.ones((B, 1, 1, 1, 1), device=p_a5.device, dtype=torch.bool)
                p_m = p_a5
            top2 = torch.topk(p_m, k=2, dim=2).values
            unc_multi = (1.0 - (top2[:, :, 0:1] - top2[:, :, 1:2])).expand(B, T, K, Hp, Wp)
            unc_s16 = torch.where(has_multi, unc_multi, unc_s16_single.view(B, T, K, Hp, Wp)).reshape(
                B * T * K, 1, Hp, Wp
            )
        else:
            unc_s16 = unc_s16_single
        rec_in = torch.cat([p_area, p_max, edge_s16, unc_s16], dim=1).to(dtype=dtype)  # [BTK, 4, Hp, Wp]
        h_rec = self.recycle_conv(rec_in).permute(0, 2, 3, 1).contiguous()
        dx_k = self.recycle_to_trunk(h_rec).view(B, T, K, Hp, Wp, -1)
        if id_emb_mid is not None:
            dx_k = dx_k + id_emb_mid.to(dtype=dx_k.dtype)[:, None, :, None, None, :]
        dx_k = dx_k * torch.tanh(self.gamma_recycle.to(dtype=dtype))
        if K > 1:
            w_k = p_a5 + 1e-4
            if valid_objects is not None:
                w_k = w_k * valid_objects.to(device=w_k.device, dtype=torch.float32)[:, None, :, None, None]
            alpha_k = w_k / w_k.sum(dim=2, keepdim=True).clamp_min(1e-4)
            return (alpha_k.to(dtype=dx_k.dtype).unsqueeze(-1) * dx_k).sum(dim=2)
        return dx_k[:, :, 0]

    def _forward_pre_trunk(
        self,
        frames_rgb: torch.Tensor,
        prompt_mask: torch.Tensor,
        *,
        return_aux: bool = False,
        valid_objects: torch.Tensor | None = None,
        id_perm: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        """Unified PreTrunk (`stem` + `patch_embed` + `anchor_tok` + `corr_enc` + `anchor_cv_in` + `adj_corr_in`).

        Runs strictly BEFORE `_pre_trunk_wait_fn()` so `W3-4c` Phase-2 overlap stays 100% intact.
        """
        B, T = frames_rgb.shape[0], frames_rgb.shape[1]
        K = int(prompt_mask.shape[1]) if prompt_mask.ndim == 4 else 1
        BK = B * K
        is_mo = bool(self.id_bank is not None or K > 1)

        eff_valid: torch.Tensor | None = valid_objects
        id_embs: dict[str, torch.Tensor] | None = None
        if self.id_bank is not None:
            perm, eff_valid = self.id_bank.sample_perm_and_valid(
                B, K, valid_objects, frames_rgb.device, self.training, id_perm=id_perm
            )
            id_embs = self.id_bank.gather_embeddings(perm, frames_rgb.dtype)
            f_s2, f_s4 = self.stem(
                frames_rgb,
                prompt_mask,
                id_emb_s4=id_embs["s4"],
                valid_objects=eff_valid,
                id_gamma_s4=self.id_bank.gamma_id_s4,
            )
            x = self.patch_embed(
                frames_rgb,
                prompt_mask,
                id_emb_s16=id_embs["s16"],
                id_emb_s16_max=id_embs["s16_max"],
                valid_objects=eff_valid,
                id_gamma_s16=self.id_bank.gamma_id_s16,
            )
            if torch.is_grad_enabled():
                x = x + self.id_bank.ddp_zero_anchor(x.dtype)
        else:
            f_s2, f_s4 = self.stem(frames_rgb, prompt_mask, valid_objects=eff_valid)
            x = self.patch_embed(frames_rgb, prompt_mask, valid_objects=eff_valid)
        Hp, Wp = x.shape[2], x.shape[3]

        # Build n_prefix = 4 PromptAnchors + 4 Registers = 8 (100% MXFP8 & cuDNN FP8 SDPA unchanged!)
        meta_parts: list[torch.Tensor] = []
        if self.anchor_tok is not None:
            f_s4_t0 = f_s4.view(B, T, f_s4.shape[1], f_s4.shape[2], f_s4.shape[3])[:, 0]
            if self.id_bank is not None and id_embs is not None and eff_valid is not None:
                meta_parts.append(
                    self.anchor_tok.encode_multiobj(
                        f_s4_t0, prompt_mask, eff_valid, id_embs["s4"], self.id_bank.e_empty_anc
                    ).to(dtype=x.dtype)
                )
            else:
                meta_parts.append(self.anchor_tok.encode(f_s4_t0, prompt_mask).to(dtype=x.dtype))
        if self.registers is not None:
            meta_parts.append(self.registers.expand(B, -1, -1).to(dtype=x.dtype))
        regs: torch.Tensor | None = torch.cat(meta_parts, dim=1) if meta_parts else None

        # Input-level dual-time correspondence (`corr_enc` & `adj_corr_in` run ONCE for shared RGB!)
        phi_map = self.corr_enc(f_s4)
        if phi_map.shape[-2:] != (Hp, Wp):
            phi_map = F.interpolate(phi_map, size=(Hp, Wp), mode="bilinear", align_corners=False)
        phi_in = phi_map.view(B, T, -1, Hp, Wp).permute(0, 1, 3, 4, 2).contiguous()
        ck_in = _get_corr_kernels()
        if ck_in is not None and hasattr(ck_in, "l2_normalize_last_fast"):
            phi_in_n = ck_in.l2_normalize_last_fast(phi_in, phi_in.dtype)
        else:
            phi_in_n = F.normalize(phi_in.float(), p=2.0, dim=-1, eps=1e-6).to(dtype=phi_in.dtype)

        e_adj_in, adj_aux_in = self.adj_corr_in(phi_in_n, pre_normalized=True)
        if K > 1:
            phi_in_bk = phi_in_n.unsqueeze(1).expand(B, K, T, Hp, Wp, phi_in_n.shape[-1]).reshape(
                BK, T, Hp, Wp, phi_in_n.shape[-1]
            )
            pm_bk = prompt_mask.reshape(BK, 1, prompt_mask.shape[-2], prompt_mask.shape[-1])
            cv_in = self.anchor_cv_in(
                phi_in_bk, pm_bk, compute_f_warp=True, pre_normalized=True, return_corr_aux=return_aux
            )
            e_adj_bk = e_adj_in.unsqueeze(1).expand(B, K, *e_adj_in.shape[1:]).reshape(BK, *e_adj_in.shape[1:])
            adj_aux_bk = adj_aux_in.unsqueeze(1).expand(B, K, *adj_aux_in.shape[1:]).reshape(BK, *adj_aux_in.shape[1:])
            corr_feats = [cv_in["dense"], e_adj_bk, adj_aux_bk]
        else:
            cv_in = self.anchor_cv_in(
                phi_in_n, prompt_mask, compute_f_warp=True, pre_normalized=True, return_corr_aux=return_aux
            )
            corr_feats = [cv_in["dense"], e_adj_in, adj_aux_in]

        if (
            ck_in is not None
            and hasattr(ck_in, "triton_concat_rmsnorm")
            and corr_feats[0].is_cuda
            and sum(int(t.shape[-1]) for t in corr_feats) <= 2048
            and not self.corr_in_norm._forward_hooks
        ):
            corr_normed = ck_in.triton_concat_rmsnorm(
                corr_feats, self.corr_in_norm.weight, float(self.corr_in_norm.eps)
            )
        else:
            corr_normed = self.corr_in_norm(torch.cat(corr_feats, dim=-1))
        corr_delta_bk = torch.tanh(self.gamma_in.to(dtype=x.dtype)) * self.corr_to_trunk(corr_normed)

        if is_mo and K > 1:
            dx_in_k = corr_delta_bk.view(B, K, T, Hp, Wp, x.shape[-1])
            if id_embs is not None:
                dx_in_k = dx_in_k + id_embs["mid"].to(dtype=dx_in_k.dtype)[:, :, None, None, None, :]
            p_in_k = cv_in["p_warp"][..., 0].float().view(B, K, T, Hp, Wp).clamp(0.0, 1.0) + 1e-4
            if eff_valid is not None:
                p_in_k = p_in_k * eff_valid.to(device=p_in_k.device, dtype=torch.float32)[:, :, None, None, None]
            alpha_in = p_in_k / p_in_k.sum(dim=1, keepdim=True).clamp_min(1e-4)
            corr_delta = (alpha_in.to(dtype=dx_in_k.dtype).unsqueeze(-1) * dx_in_k).sum(dim=1)
        elif is_mo and id_embs is not None:
            corr_delta = corr_delta_bk + id_embs["mid"].to(dtype=corr_delta_bk.dtype)[:, 0, None, None, None, :]
        else:
            corr_delta = corr_delta_bk

        return {
            "f_s2": f_s2,
            "f_s4": f_s4,
            "x": x,
            "regs": regs,
            "corr_delta": corr_delta,
            "cv_in": cv_in,
            "adj_aux_in": adj_aux_in,
            "eff_valid": eff_valid,
            "id_embs": id_embs,
        }

    def forward(
        self,
        frames_rgb: torch.Tensor,
        prompt_mask: torch.Tensor,
        *,
        return_aux: bool = False,
        valid_objects: torch.Tensor | None = None,
        id_perm: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        B, T = frames_rgb.shape[0], frames_rgb.shape[1]
        H, W = frames_rgb.shape[-2], frames_rgb.shape[-1]
        K_obj = int(prompt_mask.shape[1]) if prompt_mask.ndim == 4 else 1

        pre = self._forward_pre_trunk(
            frames_rgb,
            prompt_mask,
            return_aux=return_aux,
            valid_objects=valid_objects,
            id_perm=id_perm,
        )
        f_s2 = pre["f_s2"]
        f_s4 = pre["f_s4"]
        x = pre["x"]
        regs = pre["regs"]
        corr_delta = pre["corr_delta"]
        cv_in = pre["cv_in"]
        adj_aux_in = pre["adj_aux_in"]
        eff_valid = pre["eff_valid"]
        id_embs = pre["id_embs"]
        Hp, Wp = x.shape[2], x.shape[3]

        corr_aux_list: list[dict[str, Any]] = []
        if return_aux and "corr_aux" in cv_in:
            corr_aux_list.append(cv_in["corr_aux"])
        u_flow_s16: torch.Tensor = cv_in["u_flow"]
        occ_stats_in: torch.Tensor = cv_in["occ_stats"]
        occ_stats_mid: torch.Tensor | None = None
        mid_mask_logits: torch.Tensor | None = None
        drm_slots: torch.Tensor | None = None
        mid_vis_gate: torch.Tensor | None = None
        mid_occ_logit: torch.Tensor | None = None
        mid_salience_map: torch.Tensor | None = None
        mid_dist_margin: torch.Tensor | None = None
        mid_q8_state: torch.Tensor | None = None
        mid_readout_k: torch.Tensor | None = None
        mid_pred_iou: torch.Tensor | None = None
        mid_pred_occ: torch.Tensor | None = None
        mid_write_scale: torch.Tensor | None = None
        mid_qual_ok: torch.Tensor | None = None
        id_emb_mid: torch.Tensor | None = id_embs["mid"] if id_embs is not None else None
        id_emb_dec: torch.Tensor | None = id_embs["dec"] if id_embs is not None else None

        taps: list[torch.Tensor] = []
        tap_set = set(self.tap_indices)
        v0: torch.Tensor | None = None
        R = int(regs.shape[1]) if regs is not None else 0
        N_sp = Hp * Wp
        L_tok = T * N_sp
        C_dim = x.shape[-1]
        n_blocks = len(self.blocks)

        # Pre-trunk SPRINT token selection runs BEFORE `_pre_trunk_wait_fn()` for extra async W3-4 overlap!
        use_sprint = False
        keep_idx_tail: torch.Tensor | None = None
        rev_idx_tail: torch.Tensor | None = None
        K_t = N_sp
        if self.sprint_fusion is not None and self._sprint_cfg is not None:
            from second_opt.vos.sprint_vos import (
                build_sprint_rev_idx,
                gather_spatial_only,
                gather_sprint_rope,
                gather_sprint_tokens,
                run_sparse_block,
                select_sprint_tokens,
                should_use_sprint,
            )

            use_sprint = should_use_sprint(
                self._sprint_cfg,
                training=self.training,
                n_blocks=n_blocks,
                T=T,
                N=N_sp,
                use_mhc2=False,
            )
            if use_sprint:
                keep_idx_tail, K_t = select_sprint_tokens(
                    cv_in,
                    adj_aux_in,
                    prompt_mask,
                    keep_ratio=self._sprint_cfg.keep_ratio,
                    salient_frac=self._sprint_cfg.salient_frac,
                )
                rev_idx_tail = build_sprint_rev_idx(keep_idx_tail, N_sp)

        if self._pre_trunk_wait_fn is not None:
            self._pre_trunk_wait_fn()

        can_defer_l2 = bool(
            bool(getattr(self, "_enable_crossblock_l2", True))
            and (not use_sprint)
            and (self.sprint_fusion is None)
            and (not (self.config.grad_checkpoint and self.training))
            and n_blocks > 0
            and hasattr(getattr(self.blocks[0], "_orig_mod", self.blocks[0]), "forward_5d_pending")
        )
        pending_in_res: torch.Tensor | None = None
        if can_defer_l2:
            pending_in_res = corr_delta
        else:
            x = x + corr_delta

        # Decide DDP-safe AlphaFold2 `no_grad` Pass-1 Recycled-Top2 (`Blocks 6..7` only!)
        recycle_start = max(self.mid_requery_idx + 1, n_blocks - 2)
        do_recycle = False
        if self.recycle_conv is not None and (not use_sprint) and recycle_start < n_blocks:
            if self.training:
                step_c = int(self._recycle_step_counter)
                self._recycle_step_counter = step_c + 1
                rec_period = max(1, int(round(1.0 / max(1e-3, float(self.config.recycled_top2_prob)))))
                do_recycle = (step_c % rec_period == 0)
            else:
                do_recycle = True

        def _run_recycle_no_grad_pass1(
            x_base_5d: torch.Tensor,
            regs_base: torch.Tensor | None,
            taps_so_far: list[torch.Tensor],
            v0_cur: torch.Tensor | None,
        ) -> torch.Tensor:
            """Run Pass-1 `Blocks[recycle_start:] + decoder` under `torch.no_grad()` -> detached `mask_logits`."""
            with torch.no_grad():
                xr = x_base_5d.detach()
                rr = regs_base.detach() if regs_base is not None else None
                vr = v0_cur.detach() if v0_cur is not None else None
                taps_r = [t.detach() for t in taps_so_far]
                for r_idx in range(recycle_start, n_blocks):
                    r_blk = self.blocks[r_idx]
                    need_v0_r = self.use_value_resid and (r_idx == self.first_a_idx)
                    xr, rr, vr = self._run_block(
                        r_blk,
                        xr,
                        rr,
                        prompt_mask,
                        vr,
                        need_v0_r,
                        vis_gate=mid_vis_gate.detach() if mid_vis_gate is not None else None,
                        occ_logit=mid_occ_logit.detach() if mid_occ_logit is not None else None,
                        salience_map=mid_salience_map.detach() if mid_salience_map is not None else None,
                    )
                    if r_idx in tap_set:
                        taps_r.append(self.norm_f(xr) if r_idx == n_blocks - 1 else xr)
                occ_r = (
                    torch.cat([occ_stats_in.detach(), occ_stats_mid.detach()], dim=-1)
                    if occ_stats_mid is not None
                    else occ_stats_in.detach()
                )
                mc_o = getattr(self.mid_corr_block, "_orig_mod", self.mid_corr_block) if self.mid_corr_block is not None else None
                q8_m = getattr(mc_o, "obj_dist_q8", None) if mc_o is not None else None
                q8_fn = (
                    q8_m.compute_s4_readout
                    if (q8_m is not None and mid_q8_state is not None and hasattr(q8_m, "compute_s4_readout"))
                    else None
                )
                out_r = self.decoder(
                    taps_r,
                    f_s2.detach(),
                    f_s4.detach(),
                    (H, W),
                    prompt_mask=prompt_mask,
                    return_aux=False,
                    frames_rgb=frames_rgb,
                    u_flow_s16=u_flow_s16.detach(),
                    occ_stats=occ_r,
                    mid_dist_margin=mid_dist_margin.detach() if mid_dist_margin is not None else None,
                    q8_state=mid_q8_state.detach() if mid_q8_state is not None else None,
                    q8_readout_fn=q8_fn,
                    valid_objects=eff_valid,
                    id_emb_dec=id_emb_dec.detach() if id_emb_dec is not None else None,
                    mid_readout_k=mid_readout_k.detach() if mid_readout_k is not None else None,
                    s8_write_scale=mid_write_scale.detach() if mid_write_scale is not None else None,
                    s8_qual_ok=mid_qual_ok,
                )
                return out_r["mask_logits"].detach()

        if use_sprint:
            assert self.sprint_fusion is not None and keep_idx_tail is not None and rev_idx_tail is not None
            use_ckpt = bool(self.config.grad_checkpoint and self.training)
            self._last_sprint_info = {
                "sparse_active": True,
                "L_full": R + L_tok,
                "L_sub": R + N_sp + (T - 1) * K_t,
                "N": N_sp,
                "K_t": K_t,
                "keep_idx_tail": keep_idx_tail,
            }
            # 1. Block 0: 100% dense
            need_v0_0 = self.use_value_resid and (0 == self.first_a_idx)
            x, regs, v0 = self._run_block(self.blocks[0], x, regs, prompt_mask, v0, need_v0_0, vis_gate=mid_vis_gate)
            x_dense_highway = x
            if 0 in tap_set:
                taps.append(x)

            # 2. Middle blocks `blocks[1..n_blocks-2]` on sparse `[B, L_sub, D]`
            x_sub: torch.Tensor = gather_sprint_tokens(x, regs, keep_idx_tail)
            rope_sub_cache: dict[tuple[Any, ...], tuple[torch.Tensor, torch.Tensor]] = {}
            for idx in range(1, n_blocks - 1):
                blk = self.blocks[idx]
                need_v0 = self.use_value_resid and (idx == self.first_a_idx)
                orig_blk = getattr(blk, "_orig_mod", blk)
                blk_kind = getattr(orig_blk, "kind", "H")
                if blk_kind == "H":
                    regs = x_sub[:, :R] if R > 0 else None
                    x_full = self.sprint_fusion.scatter_sparse_to_dense(
                        x_sub[:, R:],
                        x_dense_highway,
                        keep_idx_tail,
                        rev_idx_tail=rev_idx_tail,
                        use_mask_token=True,
                    )
                    x_full, regs, v0 = self._run_block(blk, x_full, regs, prompt_mask, v0, need_v0, vis_gate=mid_vis_gate)
                    x_dense_highway = x_full
                    x_sub = gather_sprint_tokens(x_full, regs, keep_idx_tail)
                else:
                    mixer = getattr(orig_blk, "mixer", None)
                    if blk_kind == "G" and getattr(mixer, "use_2d_rope", False):
                        cos_sub, sin_sub = gather_sprint_rope(
                            mixer, (T, Hp, Wp), keep_idx_tail, x_sub.device, rope_sub_cache
                        )
                    elif blk_kind == "A" and getattr(mixer, "use_3d_rope", False):
                        cos_sub, sin_sub = gather_sprint_rope(
                            mixer, (T, Hp, Wp), keep_idx_tail, x_sub.device, rope_sub_cache
                        )
                    else:
                        cos_sub = sin_sub = None
                    pass_vis_sp = mid_vis_gate is not None and getattr(orig_blk, "_gdn2_accepts_vis", False)
                    x_sub, v0 = run_sparse_block(
                        blk,
                        x_sub,
                        T=T,
                        N=N_sp,
                        K_t=K_t,
                        R=R,
                        cos_sub=cos_sub,
                        sin_sub=sin_sub,
                        v0=v0,
                        need_v0=need_v0,
                        use_ckpt=use_ckpt,
                        frame_vis=(mid_vis_gate if pass_vis_sp else None),
                    )

                cached_dense_at_idx: torch.Tensor | None = None
                if idx == self.mid_requery_idx and (self.mid_corr_block is not None or self.cutie_drm is not None):
                    x_mid = self.sprint_fusion.scatter_sparse_to_dense(
                        x_sub[:, R:],
                        x_dense_highway,
                        keep_idx_tail,
                        rev_idx_tail=rev_idx_tail,
                        use_mask_token=False,
                    )
                    dx_mid_tot: torch.Tensor | None = None
                    log_g: torch.Tensor | None = None
                    x_cur = x_mid
                    if self.mid_corr_block is not None:
                        mid_out = self.mid_corr_block(
                            x_cur,
                            prompt_mask,
                            occ_stats_in=occ_stats_in,
                            return_corr_aux=return_aux,
                            valid_objects=eff_valid,
                            id_emb_mid=id_emb_mid,
                        )
                        dx_corr = mid_out["delta_x"]
                        x_cur = x_cur + dx_corr
                        dx_mid_tot = dx_corr
                        u_flow_s16 = mid_out["u_flow"]
                        occ_stats_mid = mid_out["occ_stats"]
                        mid_mask_logits = mid_out["mid_mask_logits"]
                        log_g = mid_out["log_g"]
                        mid_vis_gate = mid_out["conf"]
                        mid_occ_logit = mid_out.get("occ_logit_mid")
                        mid_salience_map = mid_out.get("salience_map")
                        mid_dist_margin = mid_out.get("dist_margin")
                        mid_q8_state = mid_out.get("q8_state")
                        mid_readout_k = mid_out.get("mid_readout_k")
                        mid_pred_iou = mid_out.get("pred_iou")
                        mid_pred_occ = mid_out.get("pred_occ")
                        mid_write_scale = mid_out.get("write_scale")
                        mid_qual_ok = mid_out.get("qual_ok")
                        delta_pref = mid_out.get("delta_prefix")
                        if delta_pref is not None and R > 0:
                            n_a_r = min(int(delta_pref.shape[1]), R)
                            x_sub = torch.cat(
                                [x_sub[:, :n_a_r] + delta_pref[:, :n_a_r].to(dtype=x_sub.dtype), x_sub[:, n_a_r:]],
                                dim=1,
                            )
                        if return_aux and mid_out["corr_aux"] is not None:
                            corr_aux_list.append(mid_out["corr_aux"])
                    if self.cutie_drm is not None:
                        dx_drm, drm_slots = self.cutie_drm(x_cur, prompt_mask, log_g=log_g)
                        x_cur = x_cur + dx_drm
                        dx_mid_tot = dx_drm if dx_mid_tot is None else (dx_mid_tot + dx_drm)
                    if dx_mid_tot is not None:
                        dx_kept = gather_spatial_only(dx_mid_tot, keep_idx_tail)
                        x_sub = (
                            torch.cat([x_sub[:, :R], x_sub[:, R:] + dx_kept], dim=1) if R > 0 else (x_sub + dx_kept)
                        )
                        x_dense_highway = x_dense_highway + dx_mid_tot
                    cached_dense_at_idx = x_cur

                if idx in tap_set:
                    if cached_dense_at_idx is not None:
                        taps.append(cached_dense_at_idx)
                    else:
                        taps.append(
                            self.sprint_fusion.scatter_sparse_to_dense(
                                x_sub[:, R:],
                                x_dense_highway,
                                keep_idx_tail,
                                rev_idx_tail=rev_idx_tail,
                                use_mask_token=False,
                            )
                        )

            # 3. Sparse-Dense Residual Fusion -> Dense Final Block `blocks[n_blocks - 1]`
            regs = x_sub[:, :R] if R > 0 else None
            x_scattered = self.sprint_fusion.scatter_sparse_to_dense(
                x_sub[:, R:],
                x_dense_highway,
                keep_idx_tail,
                rev_idx_tail=rev_idx_tail,
                use_mask_token=True,
            )
            x_last_in = self.sprint_fusion.fuse_before_final_block(x_scattered, x_dense_highway, sparse_used=True)
            last_idx = n_blocks - 1
            blk_last = self.blocks[last_idx]
            need_v0_last = self.use_value_resid and (last_idx == self.first_a_idx)
            v0_last = v0 if (v0 is not None and v0.shape[1] == R + L_tok) else None
            x_last, regs, _ = self._run_block(
                blk_last, x_last_in, regs, prompt_mask, v0_last, need_v0_last, vis_gate=mid_vis_gate
            )
            if self.training and v0_last is None and getattr(getattr(blk_last, "_orig_mod", blk_last), "use_value_resid", False):
                v_logit_last = getattr(getattr(blk_last, "_orig_mod", blk_last), "v_resid_logit", None)
                if isinstance(v_logit_last, torch.Tensor) and v_logit_last.requires_grad:
                    x_last = x_last + (v_logit_last.sum().to(dtype=x_last.dtype) * 0.0)
            if last_idx in tap_set:
                taps.append(self.norm_f(x_last))
        elif can_defer_l2:
            # Native S14 L2 cross-block deferred residual loop (deletes inter-block 134MB round-trips!)
            use_flat = bool(getattr(self, "_use_flat_reg_concat", True)) and regs is not None
            nv4q = _get_nvfp4_qkv()
            x_cat: torch.Tensor | None = None
            pending_5d: torch.Tensor | None = pending_in_res
            pending_cat: torch.Tensor | None = None
            pending_tap_prev: bool = False
            for idx, blk in enumerate(self.blocks):
                need_v0 = self.use_value_resid and (idx == self.first_a_idx)
                orig_blk = getattr(blk, "_orig_mod", blk)
                blk_kind = getattr(orig_blk, "kind", "H")
                has_blk_hooks = bool(blk._forward_pre_hooks or blk._forward_hooks)
                has_pending = hasattr(orig_blk, "forward_flat_registers_pending") and not has_blk_hooks
                next_raw_blk = self.blocks[idx + 1] if (idx + 1 < n_blocks) else None
                next_blk = getattr(next_raw_blk, "_orig_mod", next_raw_blk) if next_raw_blk is not None else None
                next_kind = getattr(next_blk, "kind", "H") if next_blk is not None else None
                next_has_hooks = next_raw_blk is not None and bool(
                    next_raw_blk._forward_pre_hooks or next_raw_blk._forward_hooks
                )
                next_has_pending = (
                    next_blk is not None
                    and hasattr(next_blk, "forward_flat_registers_pending")
                    and not next_has_hooks
                )
                is_mid_here = (idx == self.mid_requery_idx) and (
                    self.mid_corr_block is not None or self.cutie_drm is not None
                )
                is_last = idx == n_blocks - 1
                want_tap_here = idx in tap_set
                pass_vis = mid_vis_gate is not None and getattr(orig_blk, "_gdn2_accepts_vis", False)

                if do_recycle and idx == recycle_start:
                    if x_cat is not None:
                        if pending_cat is not None:
                            x_cat = x_cat + pending_cat
                            pending_cat = None
                        regs = x_cat[:, :R]
                        x = x_cat[:, R:].view(B, T, Hp, Wp, C_dim)
                        x_cat = None
                        if pending_tap_prev:
                            taps.append(x)
                            pending_tap_prev = False
                    elif pending_5d is not None:
                        x = x + pending_5d
                        pending_5d = None
                        if pending_tap_prev:
                            taps.append(x)
                            pending_tap_prev = False
                    logits_p1 = _run_recycle_no_grad_pass1(x, regs, taps, v0)
                    x = x + self._compute_recycle_delta(logits_p1, Hp, Wp, eff_valid, id_emb_mid, x.dtype)

                if not use_flat or blk_kind == "H" or pass_vis or not has_pending:
                    if x_cat is not None:
                        if pending_cat is not None:
                            x_cat = x_cat + pending_cat
                            pending_cat = None
                        regs = x_cat[:, :R]
                        x = x_cat[:, R:].view(B, T, Hp, Wp, C_dim)
                        x_cat = None
                        if pending_tap_prev:
                            taps.append(x)
                            pending_tap_prev = False

                    defer_out = bool(
                        has_pending
                        and (not is_mid_here)
                        and (
                            (not is_last and next_has_pending and (next_kind == "H" or use_flat))
                            or (is_last and hasattr(self.norm_f, "add_norm"))
                        )
                    )
                    if has_pending:
                        res = orig_blk.forward_5d_pending(
                            x,
                            pending_5d,
                            prompt_mask=prompt_mask,
                            registers=regs,
                            v0_resid=v0,
                            vis_gate=(mid_vis_gate if pass_vis else None),
                            occ_logit=(mid_occ_logit if getattr(orig_blk, "_gdn2_accepts_occ_freeze", False) else None),
                            salience_map=(mid_salience_map if getattr(orig_blk, "_fa_accepts_salience", False) else None),
                            return_kv=need_v0,
                            defer_output_residual=defer_out,
                            return_x_in_sum=pending_tap_prev,
                        )
                        pending_5d = None
                        if pending_tap_prev:
                            if regs is not None:
                                if need_v0:
                                    out_v, regs, kv, x_in_s = res
                                else:
                                    out_v, regs, x_in_s = res
                                    kv = None
                            else:
                                if need_v0:
                                    out_v, kv, x_in_s = res
                                else:
                                    out_v, x_in_s = res
                                    kv = None
                            taps.append(x_in_s)
                            pending_tap_prev = False
                        else:
                            if regs is not None:
                                if need_v0:
                                    out_v, regs, kv = res
                                else:
                                    out_v, regs = res
                                    kv = None
                            else:
                                if need_v0:
                                    out_v, kv = res
                                else:
                                    out_v = res
                                    kv = None
                        if need_v0 and kv is not None:
                            v0 = kv[1]
                        if defer_out:
                            x, pending_5d = out_v
                        else:
                            x = out_v
                    else:
                        if pending_5d is not None:
                            x = x + pending_5d
                            pending_5d = None
                            if pending_tap_prev:
                                taps.append(x)
                                pending_tap_prev = False
                        x, regs, v0 = self._run_block(
                            blk,
                            x,
                            regs,
                            prompt_mask,
                            v0,
                            need_v0,
                            vis_gate=mid_vis_gate,
                            occ_logit=mid_occ_logit,
                            salience_map=mid_salience_map,
                        )
                else:
                    if x_cat is None:
                        assert regs is not None
                        if pending_5d is not None:
                            if nv4q is not None and regs.is_cuda and x.is_cuda and pending_5d.is_cuda:
                                x_cat = nv4q.fused_add_cat_prefix(
                                    regs, x.reshape(B, L_tok, C_dim), pending_5d.reshape(B, L_tok, C_dim)
                                )
                            else:
                                x_cat = torch.cat([regs, (x + pending_5d).reshape(B, L_tok, C_dim)], dim=1)
                            pending_5d = None
                            if pending_tap_prev:
                                taps.append(x_cat[:, R:].view(B, T, Hp, Wp, C_dim))
                                pending_tap_prev = False
                        else:
                            x_cat = torch.cat([regs, x.reshape(B, L_tok, C_dim)], dim=1)

                    defer_out = bool(
                        (not is_mid_here)
                        and (
                            (not is_last and next_has_pending and next_kind in ("G", "Y", "A"))
                            or (is_last and hasattr(self.norm_f, "add_norm"))
                        )
                    )
                    res = orig_blk.forward_flat_registers_pending(
                        x_cat,
                        pending_cat,
                        grid_thw=(T, Hp, Wp),
                        n_prefix_tokens=R,
                        prompt_mask=(prompt_mask if blk_kind == "Y" else None),
                        v0_resid=v0,
                        occ_logit=(mid_occ_logit if getattr(orig_blk, "_gdn2_accepts_occ_freeze", False) else None),
                        salience_map=(mid_salience_map if getattr(orig_blk, "_fa_accepts_salience", False) else None),
                        return_kv=need_v0,
                        defer_output_residual=defer_out,
                        return_x_in_sum=pending_tap_prev,
                    )
                    pending_cat = None
                    if pending_tap_prev:
                        if need_v0:
                            out_v, kv, x_in_s = res
                        else:
                            out_v, x_in_s = res
                            kv = None
                        taps.append(x_in_s[:, R:].view(B, T, Hp, Wp, C_dim))
                        pending_tap_prev = False
                    else:
                        if need_v0:
                            out_v, kv = res
                        else:
                            out_v = res
                            kv = None
                    if need_v0 and kv is not None:
                        v0 = kv[1]
                    if defer_out:
                        x_cat, pending_cat = out_v
                    else:
                        x_cat = out_v

                if is_mid_here:
                    if x_cat is not None:
                        if pending_cat is not None:
                            x_cat = x_cat + pending_cat
                            pending_cat = None
                        regs = x_cat[:, :R]
                        x = x_cat[:, R:].view(B, T, Hp, Wp, C_dim)
                        x_cat = None
                    elif pending_5d is not None:
                        x = x + pending_5d
                        pending_5d = None

                    log_g_d: torch.Tensor | None = None
                    dx_mid_acc: torch.Tensor | None = None
                    if self.mid_corr_block is not None:
                        mid_out = self.mid_corr_block(
                            x,
                            prompt_mask,
                            occ_stats_in=occ_stats_in,
                            return_corr_aux=return_aux,
                            valid_objects=eff_valid,
                            id_emb_mid=id_emb_mid,
                        )
                        dx_mid_acc = mid_out["delta_x"]
                        u_flow_s16 = mid_out["u_flow"]
                        occ_stats_mid = mid_out["occ_stats"]
                        mid_mask_logits = mid_out["mid_mask_logits"]
                        log_g_d = mid_out["log_g"]
                        mid_vis_gate = mid_out["conf"]
                        mid_occ_logit = mid_out.get("occ_logit_mid")
                        mid_salience_map = mid_out.get("salience_map")
                        mid_dist_margin = mid_out.get("dist_margin")
                        mid_q8_state = mid_out.get("q8_state")
                        mid_readout_k = mid_out.get("mid_readout_k")
                        mid_pred_iou = mid_out.get("pred_iou")
                        mid_pred_occ = mid_out.get("pred_occ")
                        mid_write_scale = mid_out.get("write_scale")
                        mid_qual_ok = mid_out.get("qual_ok")
                        delta_pref = mid_out.get("delta_prefix")
                        if delta_pref is not None and regs is not None and R > 0:
                            n_a_r = min(int(delta_pref.shape[1]), R)
                            regs = torch.cat(
                                [regs[:, :n_a_r] + delta_pref[:, :n_a_r].to(dtype=regs.dtype), regs[:, n_a_r:]],
                                dim=1,
                            )
                        if return_aux and mid_out["corr_aux"] is not None:
                            corr_aux_list.append(mid_out["corr_aux"])
                    if self.cutie_drm is not None:
                        x_for_drm = (x + dx_mid_acc) if dx_mid_acc is not None else x
                        dx_drm, drm_slots = self.cutie_drm(x_for_drm, prompt_mask, log_g=log_g_d)
                        x = x_for_drm
                        dx_mid_acc = dx_drm
                    if dx_mid_acc is not None:
                        if (not is_last) and next_has_pending and (next_kind == "H" or use_flat):
                            pending_5d = dx_mid_acc
                        else:
                            x = x + dx_mid_acc

                if want_tap_here:
                    if is_last:
                        if x_cat is not None:
                            if pending_cat is not None and hasattr(self.norm_f, "add_norm"):
                                _, x_norm_cat = self.norm_f.add_norm(x_cat, pending_cat)
                                taps.append(x_norm_cat[:, R:].view(B, T, Hp, Wp, C_dim))
                            else:
                                x_fin = (x_cat + pending_cat) if pending_cat is not None else x_cat
                                taps.append(self.norm_f(x_fin[:, R:].view(B, T, Hp, Wp, C_dim)))
                        else:
                            if pending_5d is not None and hasattr(self.norm_f, "add_norm"):
                                _, x_norm = self.norm_f.add_norm(x, pending_5d)
                                taps.append(x_norm)
                            else:
                                x_fin = (x + pending_5d) if pending_5d is not None else x
                                taps.append(self.norm_f(x_fin))
                    else:
                        if pending_cat is not None or pending_5d is not None:
                            pending_tap_prev = True
                        else:
                            x_tap = x_cat[:, R:].view(B, T, Hp, Wp, C_dim) if x_cat is not None else x
                            taps.append(x_tap)
        else:
            # S5b flat register-concat dense path (grad_checkpoint=True & SPRINT dense cooldown / eval / odd grids!)
            use_flat = bool(getattr(self, "_use_flat_reg_concat", True)) and regs is not None
            x_cat: torch.Tensor | None = None
            x_dense_highway_d: torch.Tensor | None = None
            for idx, blk in enumerate(self.blocks):
                need_v0 = self.use_value_resid and (idx == self.first_a_idx)
                orig_blk = getattr(blk, "_orig_mod", blk)
                blk_kind = getattr(orig_blk, "kind", "H")
                pass_vis = mid_vis_gate is not None and getattr(orig_blk, "_gdn2_accepts_vis", False)
                if self.sprint_fusion is not None and idx == n_blocks - 1 and x_dense_highway_d is not None:
                    if x_cat is not None:
                        regs = x_cat[:, :R]
                        x = x_cat[:, R:].view(B, T, Hp, Wp, C_dim)
                        x_cat = None
                    x = self.sprint_fusion.fuse_before_final_block(x, x_dense_highway_d, sparse_used=False)
                if do_recycle and idx == recycle_start:
                    if x_cat is not None:
                        regs = x_cat[:, :R]
                        x = x_cat[:, R:].view(B, T, Hp, Wp, C_dim)
                        x_cat = None
                    logits_p1 = _run_recycle_no_grad_pass1(x, regs, taps, v0)
                    x = x + self._compute_recycle_delta(logits_p1, Hp, Wp, eff_valid, id_emb_mid, x.dtype)
                if not use_flat or blk_kind == "H" or pass_vis or not hasattr(orig_blk, "forward_flat_registers"):
                    if x_cat is not None:
                        regs = x_cat[:, :R]
                        x = x_cat[:, R:].view(B, T, Hp, Wp, C_dim)
                        x_cat = None
                    x, regs, v0 = self._run_block(
                        blk,
                        x,
                        regs,
                        prompt_mask,
                        v0,
                        need_v0,
                        vis_gate=mid_vis_gate,
                        occ_logit=mid_occ_logit,
                        salience_map=mid_salience_map,
                    )
                else:
                    if x_cat is None:
                        assert regs is not None
                        x_cat = torch.cat([regs, x.reshape(B, L_tok, C_dim)], dim=1)
                    x_cat, v0 = self._run_flat_register_block(
                        blk,
                        x_cat,
                        (T, Hp, Wp),
                        R,
                        v0,
                        need_v0,
                        prompt_mask=prompt_mask,
                        occ_logit=mid_occ_logit,
                        salience_map=mid_salience_map,
                    )
                if self.sprint_fusion is not None and idx == 0:
                    x_dense_highway_d = x_cat[:, R:].view(B, T, Hp, Wp, C_dim) if x_cat is not None else x
                if idx == self.mid_requery_idx:
                    if x_cat is not None and (self.mid_corr_block is not None or self.cutie_drm is not None):
                        regs = x_cat[:, :R]
                        x = x_cat[:, R:].view(B, T, Hp, Wp, C_dim)
                        if self.sprint_fusion is not None:
                            x = x.contiguous()
                        x_cat = None
                    log_g_d: torch.Tensor | None = None
                    if self.mid_corr_block is not None:
                        mid_out = self.mid_corr_block(
                            x,
                            prompt_mask,
                            occ_stats_in=occ_stats_in,
                            return_corr_aux=return_aux,
                            valid_objects=eff_valid,
                            id_emb_mid=id_emb_mid,
                        )
                        x = x + mid_out["delta_x"]
                        if x_dense_highway_d is not None:
                            x_dense_highway_d = x_dense_highway_d + mid_out["delta_x"]
                        u_flow_s16 = mid_out["u_flow"]
                        occ_stats_mid = mid_out["occ_stats"]
                        mid_mask_logits = mid_out["mid_mask_logits"]
                        log_g_d = mid_out["log_g"]
                        mid_vis_gate = mid_out["conf"]
                        mid_occ_logit = mid_out.get("occ_logit_mid")
                        mid_salience_map = mid_out.get("salience_map")
                        mid_dist_margin = mid_out.get("dist_margin")
                        mid_q8_state = mid_out.get("q8_state")
                        mid_readout_k = mid_out.get("mid_readout_k")
                        mid_pred_iou = mid_out.get("pred_iou")
                        mid_pred_occ = mid_out.get("pred_occ")
                        mid_write_scale = mid_out.get("write_scale")
                        mid_qual_ok = mid_out.get("qual_ok")
                        delta_pref = mid_out.get("delta_prefix")
                        if delta_pref is not None and regs is not None and R > 0:
                            n_a_r = min(int(delta_pref.shape[1]), R)
                            regs = torch.cat(
                                [regs[:, :n_a_r] + delta_pref[:, :n_a_r].to(dtype=regs.dtype), regs[:, n_a_r:]],
                                dim=1,
                            )
                        if return_aux and mid_out["corr_aux"] is not None:
                            corr_aux_list.append(mid_out["corr_aux"])
                    if self.cutie_drm is not None:
                        dx_drm, drm_slots = self.cutie_drm(x, prompt_mask, log_g=log_g_d)
                        x = x + dx_drm
                        if x_dense_highway_d is not None:
                            x_dense_highway_d = x_dense_highway_d + dx_drm
                if idx in tap_set:
                    x_tap = x_cat[:, R:].view(B, T, Hp, Wp, C_dim) if x_cat is not None else x
                    if self.sprint_fusion is not None and not x_tap.is_contiguous():
                        x_tap = x_tap.contiguous()
                    taps.append(self.norm_f(x_tap) if idx == n_blocks - 1 else x_tap)

        if not use_sprint and self.sprint_fusion is not None:
            self._last_sprint_info = {
                "sparse_active": False,
                "L_full": R + L_tok,
                "L_sub": R + L_tok,
                "N": N_sp,
                "K_t": N_sp,
                "keep_idx_tail": None,
            }

        occ_stats = (
            torch.cat([occ_stats_in, occ_stats_mid], dim=-1)
            if occ_stats_mid is not None
            else occ_stats_in
        )
        need_feats = (self.roi_refiner is not None) or (self.pointrend_head is not None)
        slot_fn_s4 = (
            (lambda f4_in, sl=drm_slots: self.cutie_drm.compute_s4_competition(f4_in, sl))
            if (self.cutie_drm is not None and drm_slots is not None)
            else None
        )
        mid_corr_orig = (
            getattr(self.mid_corr_block, "_orig_mod", self.mid_corr_block)
            if self.mid_corr_block is not None
            else None
        )
        q8_mod = getattr(mid_corr_orig, "obj_dist_q8", None) if mid_corr_orig is not None else None
        q8_readout_fn = (
            q8_mod.compute_s4_readout
            if (q8_mod is not None and mid_q8_state is not None and hasattr(q8_mod, "compute_s4_readout"))
            else None
        )
        aux0_eff = mid_mask_logits
        if aux0_eff is not None and K_obj > 1 and aux0_eff.shape[0] == B * K_obj:
            aux0_eff = aux0_eff.view(B, K_obj, T, aux0_eff.shape[-2], aux0_eff.shape[-1]).permute(0, 2, 1, 3, 4).contiguous()
        out = self.decoder(
            taps,
            f_s2,
            f_s4,
            (H, W),
            prompt_mask=prompt_mask,
            return_aux=return_aux,
            frames_rgb=frames_rgb,
            u_flow_s16=u_flow_s16,
            occ_stats=occ_stats,
            mid_dist_margin=mid_dist_margin,
            slot_fn_s4=slot_fn_s4,
            q8_state=mid_q8_state,
            q8_readout_fn=q8_readout_fn,
            aux0_override=aux0_eff,
            return_feats=need_feats,
            valid_objects=eff_valid,
            id_emb_dec=id_emb_dec,
            mid_readout_k=mid_readout_k,
            s8_write_scale=mid_write_scale,
            s8_qual_ok=mid_qual_ok,
        )
        if self.recycle_conv is not None and (not do_recycle) and torch.is_grad_enabled():
            assert self.recycle_to_trunk is not None and self.gamma_recycle is not None
            z_rec = self.gamma_recycle + self.recycle_to_trunk.weight.sum()
            for p_rc in self.recycle_conv.parameters():
                z_rec = z_rec + p_rc.sum()
            out["mask_logits"] = out["mask_logits"] + (0.0 * z_rec).to(dtype=out["mask_logits"].dtype)
        if mid_pred_iou is not None:
            out["pred_iou"] = mid_pred_iou.permute(0, 2, 1).contiguous()  # [B, T, K]
        if mid_pred_occ is not None:
            out["pred_occ"] = mid_pred_occ.permute(0, 2, 1).contiguous()  # [B, T, K]
        if eff_valid is not None:
            out["valid_objects"] = eff_valid
        if need_feats:
            dec_f2 = out.pop("_f2")
            dec_f4 = out.pop("_f4")
            sobel_mag = out.pop("_sobel_mag", None)
            if self.roi_refiner is not None:
                out["mask_logits"] = self.roi_refiner(
                    out["mask_logits"], dec_f2, dec_f4, out["occ_logits"], prompt_mask
                )
            if self.pointrend_head is not None:
                pr_out = self.pointrend_head(
                    out["mask_logits"],
                    dec_f2,
                    dec_f4,
                    frames_rgb,
                    sobel_mag=sobel_mag,
                    occ_logits=out["occ_logits"],
                )
                out["mask_logits"] = pr_out["mask_logits"]
                if "point_logits" in pr_out:
                    out["point_logits"] = pr_out["point_logits"]
                    out["point_coords"] = pr_out["point_coords"]
                    if "point_valid" in pr_out:
                        out["point_valid"] = pr_out["point_valid"]

        if return_aux and corr_aux_list:
            out["corr_aux"] = corr_aux_list
        return out

    def estimate_fwd_flops(self, t_len: int, height: int, width: int) -> float:
        p = self.config.patch_size
        hw = float((height // p) * (width // p))
        n_tok = float(t_len) * hw
        n_pre = float(self.config.num_registers + self.config.delta_num_anchors)
        d = float(self.config.d_model)
        dff = float(self.config.d_ff)
        mlp_mul = 3.0 if self.config.mlp_type == "swiglu" else 2.0
        n_h = sum(1 for k in self.config.layer_pattern if k == "H")
        n_g = sum(1 for k in self.config.layer_pattern if k == "G")
        n_y = sum(1 for k in self.config.layer_pattern if k == "Y")
        n_a = sum(1 for k in self.config.layer_pattern if k == "A")
        mat_per_blk = 4.0 * d * d + mlp_mul * d * dff
        l_q = n_tok + n_pre
        l_kv = (n_pre + hw + max(0.0, float(t_len - 1)) * (hw * 0.25)) if self.config.asym_kv_pool else l_q
        fa_lin = 2.0 * d * d * (l_q + l_kv) + mlp_mul * d * dff * l_q
        fwd_lin = 2.0 * (n_h + n_g + n_y) * mat_per_blk * n_tok + 2.0 * n_a * fa_lin
        fwd_fa = 4.0 * n_a * (l_q * l_kv) * d
        fwd_g = n_g * 4.0 * float(t_len) * hw * float(self.config.head_dim) * d
        yaad_hd = float(max(1, self.config.d_model // max(1, 2 * int(self.config.yaad_heads))))
        fwd_y = n_y * (18.0 * float(t_len) * hw * yaad_hd * d + float(t_len) * float(self.config.yaad_ns_steps) * 6.0 * (yaad_hd ** 2) * d)
        m_pad = 4.0 * hw
        fwd_h = n_h * (
            t_len * 10.0 * m_pad * math.log2(max(m_pad, 2.0)) * d
            + 2.0 * hw * (t_len * (2 * t_len - 1)) * d
        )
        c_f = float(self.config.corr_feat_dim)
        c_o = float(self.config.corr_out_dim)
        k2 = float((2 * self.config.corr_radius + 1) ** 2)
        n_cv = 2.0 if self.config.corr_mid_requery else 1.0
        n_adj = 2.0 if (self.config.corr_mid_requery and self.config.corr_mid_adj) else 1.0
        fwd_corr = n_cv * (4.0 * float(t_len) * hw * hw * c_f) + n_adj * float(t_len) * hw * (
            2.0 * k2 * c_f + 2.0 * 9.0 * k2 * c_o
        )
        fwd_gen6 = 0.0
        if self.config.use_mf_bank:
            fwd_gen6 += 8.0 * float(t_len) * hw * hw * float(self.config.mf_bank_dim)
            if self.config.use_ptr_dist_bank:
                k_tot = float(2 * (int(self.config.ptr_dist_k_fg) + int(self.config.ptr_dist_k_neg)))
                fwd_gen6 += 4.0 * float(t_len) * hw * k_tot * float(self.config.mf_bank_dim)
        if self.config.use_cutie_drm:
            fwd_gen6 += 10.8e9 * (hw / 1024.0) * (float(t_len) / 8.0)
        if self.config.use_pointrend:
            fwd_gen6 += 1.5e9 * (float(t_len) / 8.0)
        if self.config.use_roi_refiner:
            fwd_gen6 += 16.4e9 * (float(t_len) / 8.0)
        if self.config.use_devos_skip:
            fwd_gen6 += 274.8e9 * (hw / 1024.0) * (float(t_len) / 8.0)
        if self.config.use_iter_corr_2pass:
            fwd_gen6 += 246.1e9 * (hw / 1024.0) * (float(t_len) / 8.0)
        return fwd_lin + fwd_fa + fwd_g + fwd_y + fwd_h + fwd_corr + fwd_gen6


class CorrDeltaGridV4(BaseVOSModel):
    """Gen 6 `CorrDeltaGrid v4` (`family="corr_delta_v4"`, `~399M`, `nos8`, `256^2->512^2` pow2 FFT ready).

    Upgrades `CorrDeltaGrid v3` with `nos8` default, `SelfBootstrappedMultiFrameBank` + `SAMURAIMotionGate`
    directly on `32x32` `x_hi` (`d_hi=512`), BF16 Sobel fusion, and post-decoder `PointRendHead` (+ optional ROI)!
    """

    def __init__(self, config: VOSModelConfig) -> None:
        super().__init__()
        self.config = config
        assert len(config.layer_pattern) == config.n_layers
        n_stages = int(config.delta_v2_n_hi)
        if n_stages < 2 or config.n_layers % n_stages != 0:
            raise ValueError(f"delta_v2_n_hi={n_stages} must be >= 2 and divide n_layers={config.n_layers}")
        self.n_stages = n_stages
        self.lo_per_stage = config.n_layers // n_stages

        d_hi = int(config.delta_v2_d_hi)
        d_lo = int(config.d_model)
        hp = max(2, config.img_size // config.patch_size)
        wp = max(2, config.img_size // config.patch_size)
        hl = max(2, hp // 2)
        wl = max(2, wp // 2)
        l_cache_hi = (max(2, config.t_len), hp, wp)
        l_cache_lo = (max(2, config.t_len), hl, wl)

        self.stem = HighResBoundaryStem(c2=config.stem_c2, c4=config.stem_c4)
        self.patch_embed_hi = PromptPatchEmbed(d_hi, patch_size=config.patch_size, dual_max=True)

        c_feat = int(config.corr_feat_dim)
        c_out = int(config.corr_out_dim)
        self.corr_enc = nn.Sequential(
            ConvGNAct(config.stem_c4, c_feat, k=3, stride=2, padding=1),
            ConvNeXtBlock2D(c_feat, expand=2),
            ConvGNAct(c_feat, c_feat, k=3, stride=2, padding=1),
        )
        self.anchor_cv_in = AllPairsAnchorCostVolumeV2(
            feat_dim=c_feat,
            use_dustbin=bool(config.corr_dustbin),
            use_dual_softmax_cycle=bool(config.corr_dual_softmax_cycle),
        )
        self.adj_corr_in = AdjacentFrameCostVolume(
            feat_dim=c_feat,
            radius=config.corr_radius,
            out_dim=c_out,
            bidir=bool(config.corr_bidir_adj),
        )
        in_corr_dim = (11 + c_feat) + (c_out + 4)
        self.corr_in_norm = RMSNorm(in_corr_dim, eps=config.rms_norm_eps)
        self.corr_in_norm.weight._no_weight_decay = True  # type: ignore[attr-defined]
        self.corr_to_hi = nn.Linear(in_corr_dim, d_hi, bias=False)
        nn.init.normal_(self.corr_to_hi.weight, std=min(0.02, 1.0 / math.sqrt(float(in_corr_dim))))
        self.gamma_in = nn.Parameter(torch.full((1, 1, 1, 1, d_hi), 0.1))
        self.gamma_in._no_weight_decay = True  # type: ignore[attr-defined]

        # Mid-trunk 32x32 dual corr v3 (`MFBank + MotionGate` on `d_hi=512`!)
        self.corr_mid_requery = bool(config.corr_mid_requery)
        self.mid_stage_idx = max(0, n_stages // 2 - 1)
        if self.corr_mid_requery:
            self.mid_corr_block: MidTrunkDualCorrBlockV3 | None = MidTrunkDualCorrBlockV3(
                d_in=d_hi,
                c_mid=int(config.corr_mid_dim),
                radius=config.corr_radius,
                out_dim=int(config.corr_mid_out_dim),
                use_adj=bool(config.corr_mid_adj),
                bidir_adj=bool(config.corr_bidir_adj),
                use_dustbin=bool(config.corr_dustbin),
                use_dual_softmax_cycle=bool(config.corr_dual_softmax_cycle),
                use_mf_bank=bool(config.use_mf_bank),
                c_mf=int(config.mf_bank_dim),
                use_ptr_dist_bank=bool(config.use_ptr_dist_bank),
                ptr_k_fg=int(config.ptr_dist_k_fg),
                ptr_k_neg=int(config.ptr_dist_k_neg),
                use_motion_gate=bool(config.use_motion_gate),
                occ_stats_in_dim=8,
                eps=config.rms_norm_eps,
            )
        else:
            self.mid_corr_block = None

        self.delta_gate_logit = nn.Parameter(torch.full((1, 1, 1, 1, d_hi), -1.0))
        self.delta_gate_logit._no_weight_decay = True  # type: ignore[attr-defined]
        self.delta_merge_dw = nn.Conv2d(2 * d_hi, 2 * d_hi, kernel_size=2, stride=2, groups=2 * d_hi, bias=False)
        self.delta_merge_dw.weight._no_weight_decay = True  # type: ignore[attr-defined]
        self.delta_merge_pw = nn.Conv2d(2 * d_hi, d_lo, kernel_size=1, stride=1, bias=False)
        nn.init.normal_(self.delta_merge_pw.weight, std=min(0.02, 1.0 / math.sqrt(float(2 * d_hi))))
        self.delta_merge_norm = RMSNorm(d_lo, eps=config.rms_norm_eps)
        self.delta_merge_norm.weight._no_weight_decay = True  # type: ignore[attr-defined]

        self.z_grid_pos = nn.Parameter(torch.randn(1, 1, hl, wl, d_lo) * 0.02)
        self.z_grid_pos._no_weight_decay = True  # type: ignore[attr-defined]
        self.anchor_frame_emb = nn.Parameter(torch.randn(1, 1, 1, 1, d_lo) * 0.02)
        self.prop_frame_emb = nn.Parameter(torch.randn(1, 1, 1, 1, d_lo) * 0.02)
        self.anchor_frame_emb._no_weight_decay = True  # type: ignore[attr-defined]
        self.prop_frame_emb._no_weight_decay = True  # type: ignore[attr-defined]

        if config.delta_num_anchors > 0:
            self.anchor_tok: PromptAnchorTokenizer | None = PromptAnchorTokenizer(
                c4=config.stem_c4,
                trunk_dim=d_lo,
                dec_dim=None,
                num_anchors=config.delta_num_anchors,
                eps=config.rms_norm_eps,
            )
        else:
            self.anchor_tok = None

        if config.num_registers > 0:
            self.registers: nn.Parameter | None = nn.Parameter(
                torch.randn(1, int(config.num_registers), d_lo) * 0.02
            )
            self.registers._no_weight_decay = True  # type: ignore[attr-defined]
        else:
            self.register_parameter("registers", None)

        trunk_film: Literal["none", "patch_mean", "prompt_fg"] = (
            "none" if config.film_mode == "auto" else config.film_mode
        )
        hi_denom = max(1, n_stages - 1)
        self.hi_blocks = nn.ModuleList(
            [
                VOSHybridBlock(
                    d_model=d_hi,
                    d_ff=config.delta_v2_d_ff_hi,
                    kind="H",
                    l_cache=l_cache_hi,
                    mlp_type=config.mlp_type,
                    head_dim=min(config.head_dim, d_hi),
                    kernel_hidden_dim=config.kernel_hidden_dim,
                    kernel_num_layers=config.kernel_num_layers,
                    num_blocks=config.num_blocks,
                    film_mode=trunk_film,
                    film_hidden_dim=config.film_hidden_dim,
                    film_weight_decay=config.film_weight_decay,
                    spatial_temporal_mode=config.spatial_temporal_mode,
                    kernel_groups=config.delta_v2_hi_kernel_groups,
                    short_conv_mode=config.short_conv_mode,
                    out_linear_lr_scale=config.out_linear_lr_scale,
                    drop_path=config.drop_path_rate * (float(si) / float(hi_denom)),
                    rms_norm_eps=config.rms_norm_eps,
                    hyena_backend=config.hyena_backend,
                )
                for si in range(n_stages)
            ]
        )

        self.first_lo_a_idx = next((i for i, k in enumerate(config.layer_pattern) if k == "A"), -1)
        self.use_value_resid = bool(config.use_value_resid) and (self.first_lo_a_idx >= 0)
        lo_denom = max(1, config.n_layers - 1)
        self.lo_blocks = nn.ModuleList(
            [
                VOSHybridBlock(
                    d_model=d_lo,
                    d_ff=config.d_ff,
                    kind=kind,  # type: ignore[arg-type]
                    l_cache=l_cache_lo,
                    mlp_type=config.mlp_type,
                    head_dim=config.head_dim,
                    qk_norm=config.qk_norm,
                    use_3d_rope=config.use_3d_rope,
                    temporal_rope=config.temporal_rope,
                    rope_mode=config.rope_mode,
                    fov_norm_rope=config.fov_norm_rope,
                    kernel_hidden_dim=config.kernel_hidden_dim,
                    kernel_num_layers=config.kernel_num_layers,
                    num_blocks=config.num_blocks,
                    film_mode=trunk_film,
                    film_hidden_dim=config.film_hidden_dim,
                    film_weight_decay=config.film_weight_decay,
                    spatial_temporal_mode=config.spatial_temporal_mode,
                    kernel_groups=config.kernel_groups,
                    short_conv_mode=config.short_conv_mode,
                    out_linear_lr_scale=config.out_linear_lr_scale,
                    use_value_resid=self.use_value_resid and (kind == "A") and (bi > self.first_lo_a_idx),
                    drop_path=config.drop_path_rate * (float(bi) / float(lo_denom)),
                    rms_norm_eps=config.rms_norm_eps,
                    hyena_backend=config.hyena_backend,
                )
                for bi, kind in enumerate(config.layer_pattern)
            ]
        )
        self.bridges = nn.ModuleList(
            [
                BidirectionalCrossScaleBridge(d_hi, d_lo, scale_ratio=2, eps=config.rms_norm_eps)
                for _ in range(n_stages)
            ]
        )

        self.norm_f_hi = RMSNorm(d_hi, eps=config.rms_norm_eps)
        self.norm_f_lo = RMSNorm(d_lo, eps=config.rms_norm_eps)
        self.norm_f_hi.weight._no_weight_decay = True  # type: ignore[attr-defined]
        self.norm_f_lo.weight._no_weight_decay = True  # type: ignore[attr-defined]

        occ_stats_dim = 16 if self.corr_mid_requery else 8
        skip_aux0 = bool(self.mid_corr_block is not None and self.mid_corr_block.mf_bank is not None)
        self.decoder = DeltaGridV2Decoder(
            d_hi=d_hi,
            d_lo=d_lo,
            n_taps=n_stages,
            dec_dim=config.dec_dim,
            c2=config.stem_c2,
            c4=config.stem_c4,
            use_dual_path_s4=config.use_dual_path_s4,
            use_s2_convex_up=config.use_s2_convex_up,
            use_s8_anchor_corr=config.use_s8_anchor_corr,
            use_sobel_boundary=config.use_sobel_boundary,
            occ_stats_dim=occ_stats_dim,
            use_s8_aux=config.use_s8_aux,
            occ_detach_trunk=bool(config.occ_detach_trunk),
            skip_aux0=skip_aux0,
            eps=config.rms_norm_eps,
        )

        d4 = max(64, config.dec_dim // 2)
        d2 = max(32, config.dec_dim // 4)
        self.roi_refiner: MVANetROIRefiner | None = (
            MVANetROIRefiner(d2=d2, d4=d4, c_roi=int(config.roi_dim), roi_sz=int(config.roi_size))
            if bool(config.use_roi_refiner)
            else None
        )
        self.pointrend_head: PointRendHead | None = (
            PointRendHead(
                d2=d2,
                d4=d4,
                hidden=int(config.pointrend_hidden),
                n_pts_train=int(config.pointrend_train_pts),
                n_pts_eval=int(config.pointrend_eval_pts),
                train_band_thresh=float(config.pointrend_train_band),
                eval_unc_thresh=float(config.pointrend_eval_unc_thresh),
                eval_occ_thresh=float(config.pointrend_eval_occ_thresh),
            )
            if bool(config.use_pointrend)
            else None
        )

        for blk in self.hi_blocks:
            _init_vos_block_weights(blk, d_hi, n_stages)
        for blk in self.lo_blocks:
            _init_vos_block_weights(blk, d_lo, config.n_layers)

    def compile_blocks(self, mode: str = "default") -> None:
        for i in range(len(self.hi_blocks)):
            self.hi_blocks[i] = torch.compile(self.hi_blocks[i], mode=mode)
        for i in range(len(self.lo_blocks)):
            self.lo_blocks[i] = torch.compile(self.lo_blocks[i], mode=mode)
        for i in range(len(self.bridges)):
            self.bridges[i] = torch.compile(self.bridges[i], mode=mode)

    def iter_matrix_blocks(self) -> list[tuple[int, str, nn.Module]]:
        out: list[tuple[int, str, nn.Module]] = []
        idx = 0
        for i, b in enumerate(self.lo_blocks):
            out.append((idx, f"lo_blocks.{i}", getattr(b, "_orig_mod", b)))
            idx += 1
        if self.config.delta_v2_d_hi >= self.config.min_matrix_dim:
            for i, b in enumerate(self.hi_blocks):
                out.append((idx, f"hi_blocks.{i}", getattr(b, "_orig_mod", b)))
                idx += 1
        if min(self.config.delta_v2_d_hi, self.config.d_model) >= self.config.min_matrix_dim:
            for i, b in enumerate(self.bridges):
                out.append((idx, f"bridges.{i}", getattr(b, "_orig_mod", b)))
                idx += 1
        return out

    def forward(
        self,
        frames_rgb: torch.Tensor,
        prompt_mask: torch.Tensor,
        *,
        return_aux: bool = False,
    ) -> dict[str, Any]:
        B, T = frames_rgb.shape[0], frames_rgb.shape[1]
        H, W = frames_rgb.shape[-2], frames_rgb.shape[-1]
        f_s2, f_s4 = self.stem(frames_rgb, prompt_mask)
        x_hi = self.patch_embed_hi(frames_rgb, prompt_mask)
        Hp, Wp, Ch = x_hi.shape[2], x_hi.shape[3], x_hi.shape[4]

        phi_map = self.corr_enc(f_s4)
        if phi_map.shape[-2:] != (Hp, Wp):
            phi_map = F.interpolate(phi_map, size=(Hp, Wp), mode="bilinear", align_corners=False)
        phi_in = phi_map.view(B, T, -1, Hp, Wp).permute(0, 1, 3, 4, 2).contiguous()
        phi_in_n = F.normalize(phi_in.float(), p=2.0, dim=-1, eps=1e-6).to(dtype=phi_in.dtype)

        cv_in = self.anchor_cv_in(
            phi_in_n, prompt_mask, compute_f_warp=True, pre_normalized=True, return_corr_aux=return_aux
        )
        e_adj_in, adj_aux_in = self.adj_corr_in(phi_in_n, pre_normalized=True)
        corr_cat = torch.cat([cv_in["dense"], e_adj_in, adj_aux_in], dim=-1)
        x_hi = x_hi + torch.tanh(self.gamma_in.to(dtype=x_hi.dtype)) * self.corr_to_hi(self.corr_in_norm(corr_cat))

        corr_aux_list: list[dict[str, Any]] = []
        if return_aux and "corr_aux" in cv_in:
            corr_aux_list.append(cv_in["corr_aux"])
        u_flow_s16: torch.Tensor = cv_in["u_flow"]
        occ_stats_in: torch.Tensor = cv_in["occ_stats"]
        occ_stats_mid: torch.Tensor | None = None
        mid_mask_logits: torch.Tensor | None = None

        x_prev = torch.cat([torch.zeros_like(x_hi[:, :1]), x_hi[:, :-1]], dim=1)
        dx = torch.sigmoid(self.delta_gate_logit.to(dtype=x_hi.dtype)) * (x_hi - x_prev)
        pair = torch.cat([dx, x_hi], dim=-1).permute(0, 1, 4, 2, 3).reshape(B * T, 2 * Ch, Hp, Wp)
        lo_map = self.delta_merge_pw(self.delta_merge_dw(pair))
        Hl, Wl = lo_map.shape[-2], lo_map.shape[-1]
        x_lo = self.delta_merge_norm(lo_map.view(B, T, -1, Hl, Wl).permute(0, 1, 3, 4, 2).contiguous())

        z_pos = self.z_grid_pos.to(dtype=x_lo.dtype)
        if z_pos.shape[2] != Hl or z_pos.shape[3] != Wl:
            z_pos = (
                F.interpolate(z_pos[0].permute(0, 3, 1, 2), size=(Hl, Wl), mode="bilinear", align_corners=False)
                .permute(0, 2, 3, 1)
                .unsqueeze(0)
            )
        x_lo = x_lo + z_pos
        lo_t0 = x_lo[:, :1] + self.anchor_frame_emb.to(dtype=x_lo.dtype)
        x_lo = torch.cat([lo_t0, x_lo[:, 1:] + self.prop_frame_emb.to(dtype=x_lo.dtype)], dim=1) if T > 1 else lo_t0

        prefix_parts: list[torch.Tensor] = []
        if self.anchor_tok is not None:
            f_s4_t0 = f_s4.view(B, T, f_s4.shape[1], f_s4.shape[2], f_s4.shape[3])[:, 0]
            prefix_parts.append(self.anchor_tok.encode(f_s4_t0, prompt_mask).to(dtype=x_lo.dtype))
        if self.registers is not None:
            prefix_parts.append(self.registers.expand(B, -1, -1).to(dtype=x_lo.dtype))
        prefix: torch.Tensor | None = torch.cat(prefix_parts, dim=1) if prefix_parts else None

        hi_taps: list[torch.Tensor] = []
        lo_taps: list[torch.Tensor] = []
        v0: torch.Tensor | None = None
        use_ckpt = bool(self.config.grad_checkpoint and self.training)

        for s in range(self.n_stages):
            h_blk = self.hi_blocks[s]
            if use_ckpt:
                x_hi = grad_ckpt(
                    lambda t_in, pm_in, b=h_blk: b(t_in, prompt_mask=pm_in),
                    x_hi,
                    prompt_mask,
                    use_reentrant=False,
                )
            else:
                x_hi = h_blk(x_hi, prompt_mask=prompt_mask)

            lo_start = s * self.lo_per_stage
            for bi in range(lo_start, lo_start + self.lo_per_stage):
                l_blk = self.lo_blocks[bi]
                need_v0 = self.use_value_resid and (bi == self.first_lo_a_idx)
                if prefix is None:
                    if need_v0:
                        if use_ckpt:
                            x_lo, v0 = grad_ckpt(
                                lambda t_in, pm_in, b=l_blk: (lambda r: (r[0], r[1][1]))(
                                    b(t_in, prompt_mask=pm_in, return_kv=True)
                                ),
                                x_lo,
                                prompt_mask,
                                use_reentrant=False,
                            )
                        else:
                            x_lo, kv = l_blk(x_lo, prompt_mask=prompt_mask, return_kv=True)
                            v0 = kv[1] if kv is not None else None
                    elif use_ckpt:
                        if v0 is not None and getattr(l_blk, "use_value_resid", False):
                            x_lo = grad_ckpt(
                                lambda t_in, pm_in, v0_i, b=l_blk: b(t_in, prompt_mask=pm_in, v0_resid=v0_i),
                                x_lo,
                                prompt_mask,
                                v0,
                                use_reentrant=False,
                            )
                        else:
                            x_lo = grad_ckpt(
                                lambda t_in, pm_in, b=l_blk: b(t_in, prompt_mask=pm_in),
                                x_lo,
                                prompt_mask,
                                use_reentrant=False,
                            )
                    else:
                        x_lo = l_blk(x_lo, prompt_mask=prompt_mask, v0_resid=v0)
                else:
                    if need_v0:
                        if use_ckpt:
                            x_lo, prefix, v0 = grad_ckpt(
                                lambda t_in, r_in, pm_in, b=l_blk: (lambda r: (r[0], r[1], r[2][1]))(
                                    b(t_in, prompt_mask=pm_in, registers=r_in, return_kv=True)
                                ),
                                x_lo,
                                prefix,
                                prompt_mask,
                                use_reentrant=False,
                            )
                        else:
                            x_lo, prefix, kv = l_blk(
                                x_lo, prompt_mask=prompt_mask, registers=prefix, return_kv=True
                            )
                            v0 = kv[1] if kv is not None else None
                    elif use_ckpt:
                        if v0 is not None and getattr(l_blk, "use_value_resid", False):
                            x_lo, prefix = grad_ckpt(
                                lambda t_in, r_in, pm_in, v0_i, b=l_blk: b(
                                    t_in, prompt_mask=pm_in, registers=r_in, v0_resid=v0_i
                                ),
                                x_lo,
                                prefix,
                                prompt_mask,
                                v0,
                                use_reentrant=False,
                            )
                        else:
                            x_lo, prefix = grad_ckpt(
                                lambda t_in, r_in, pm_in, b=l_blk: b(t_in, prompt_mask=pm_in, registers=r_in),
                                x_lo,
                                prefix,
                                prompt_mask,
                                use_reentrant=False,
                            )
                    else:
                        x_lo, prefix = l_blk(x_lo, prompt_mask=prompt_mask, registers=prefix, v0_resid=v0)

            x_hi, x_lo = self.bridges[s](x_hi, x_lo)

            if self.mid_corr_block is not None and s == self.mid_stage_idx:
                mid_out = self.mid_corr_block(
                    x_hi, prompt_mask, occ_stats_in=occ_stats_in, return_corr_aux=return_aux
                )
                x_hi = x_hi + mid_out["delta_x"]
                u_flow_s16 = mid_out["u_flow"]
                occ_stats_mid = mid_out["occ_stats"]
                mid_mask_logits = mid_out["mid_mask_logits"]
                if return_aux and mid_out["corr_aux"] is not None:
                    corr_aux_list.append(mid_out["corr_aux"])

            is_last = s == self.n_stages - 1
            hi_taps.append(self.norm_f_hi(x_hi) if is_last else x_hi)
            lo_taps.append(self.norm_f_lo(x_lo) if is_last else x_lo)

        occ_stats = (
            torch.cat([occ_stats_in, occ_stats_mid], dim=-1)
            if occ_stats_mid is not None
            else occ_stats_in
        )
        need_feats = (self.roi_refiner is not None) or (self.pointrend_head is not None)
        out = self.decoder(
            hi_taps,
            lo_taps,
            f_s2,
            f_s4,
            (H, W),
            prompt_mask=prompt_mask,
            return_aux=return_aux,
            frames_rgb=frames_rgb,
            u_flow_s16=u_flow_s16,
            occ_stats=occ_stats,
            aux0_override=mid_mask_logits,
            return_feats=need_feats,
        )
        if need_feats:
            dec_f2 = out.pop("_f2")
            dec_f4 = out.pop("_f4")
            sobel_mag = out.pop("_sobel_mag", None)
            if self.roi_refiner is not None:
                out["mask_logits"] = self.roi_refiner(
                    out["mask_logits"], dec_f2, dec_f4, out["occ_logits"], prompt_mask
                )
            if self.pointrend_head is not None:
                pr_out = self.pointrend_head(
                    out["mask_logits"],
                    dec_f2,
                    dec_f4,
                    frames_rgb,
                    sobel_mag=sobel_mag,
                    occ_logits=out["occ_logits"],
                )
                out["mask_logits"] = pr_out["mask_logits"]
                if "point_logits" in pr_out:
                    out["point_logits"] = pr_out["point_logits"]
                    out["point_coords"] = pr_out["point_coords"]
                    if "point_valid" in pr_out:
                        out["point_valid"] = pr_out["point_valid"]

        if return_aux and corr_aux_list:
            out["corr_aux"] = corr_aux_list
        return out

    def estimate_fwd_flops(self, t_len: int, height: int, width: int) -> float:
        p = self.config.patch_size
        hw_hi = float((height // p) * (width // p))
        hw_lo = float((height // (2 * p)) * (width // (2 * p)))
        n_hi = float(t_len) * hw_hi
        n_lo = float(t_len) * hw_lo
        n_pre = float(self.config.num_registers + self.config.delta_num_anchors)
        d_hi, dff_hi = float(self.config.delta_v2_d_hi), float(self.config.delta_v2_d_ff_hi)
        d_lo, dff_lo = float(self.config.d_model), float(self.config.d_ff)
        mlp_mul = 3.0 if self.config.mlp_type == "swiglu" else 2.0
        n_h_lo = sum(1 for k in self.config.layer_pattern if k == "H")
        n_a_lo = sum(1 for k in self.config.layer_pattern if k == "A")
        lin_hi = 2.0 * self.n_stages * (4.0 * d_hi * d_hi + mlp_mul * d_hi * dff_hi) * n_hi
        fft_hi = self.n_stages * (
            t_len * 10.0 * (4.0 * hw_hi) * math.log2(max(4.0 * hw_hi, 2.0)) * d_hi
            + 2.0 * hw_hi * (t_len * (2 * t_len - 1)) * d_hi
        )
        mat_lo = 4.0 * d_lo * d_lo + mlp_mul * d_lo * dff_lo
        lin_lo = 2.0 * n_h_lo * mat_lo * n_lo + 2.0 * n_a_lo * mat_lo * (n_lo + n_pre)
        fa_lo = 4.0 * n_a_lo * ((n_lo + n_pre) ** 2) * d_lo
        fft_lo = n_h_lo * (
            t_len * 10.0 * (4.0 * hw_lo) * math.log2(max(4.0 * hw_lo, 2.0)) * d_lo
            + 2.0 * hw_lo * (t_len * (2 * t_len - 1)) * d_lo
        )
        br = 2.0 * len(self.bridges) * (2.0 * d_hi * d_lo) * n_lo
        c_f = float(self.config.corr_feat_dim)
        c_o = float(self.config.corr_out_dim)
        k2 = float((2 * self.config.corr_radius + 1) ** 2)
        n_cv = 2.0 if self.config.corr_mid_requery else 1.0
        n_adj = 2.0 if (self.config.corr_mid_requery and self.config.corr_mid_adj) else 1.0
        fwd_corr = n_cv * (4.0 * float(t_len) * hw_hi * hw_hi * c_f) + n_adj * float(t_len) * hw_hi * (
            2.0 * k2 * c_f + 2.0 * 9.0 * k2 * c_o
        )
        fwd_gen6 = 0.0
        if self.config.use_mf_bank:
            fwd_gen6 += 8.0 * float(t_len) * hw_hi * hw_hi * float(self.config.mf_bank_dim)
        if self.config.use_pointrend:
            fwd_gen6 += 1.5e9 * (float(t_len) / 8.0)
        if self.config.use_roi_refiner:
            fwd_gen6 += 16.4e9 * (float(t_len) / 8.0)
        return lin_hi + fft_hi + lin_lo + fa_lo + fft_lo + br + fwd_corr + fwd_gen6


# =============================================================================
# Unified Model Factory & Exact 5-Group Parameter Partitioner
# =============================================================================


def build_vos_model(
    preset: str,
    *,
    t_len: int | None = None,
    img_size: int | None = None,
    hyena_backend: Literal["auto", "triton", "pytorch"] = "auto",
    grad_checkpoint: bool = False,
    **overrides: Any,
) -> BaseVOSModel:
    """Instantiate any official ~400M (or debug) VOS model preset."""
    key = preset.lower()
    if key in VOS_PRESETS:
        spec = dict(VOS_PRESETS[key])
    elif key in DEBUG_VOS_PRESETS:
        spec = dict(DEBUG_VOS_PRESETS[key])
    else:
        raise ValueError(
            f"Unknown VOS model preset {preset!r}. Available presets: {sorted(VOS_PRESETS)}"
        )
    spec["preset_name"] = key
    if t_len is not None:
        spec["t_len"] = int(t_len)
    if img_size is not None:
        spec["img_size"] = int(img_size)
    spec["hyena_backend"] = hyena_backend
    spec["grad_checkpoint"] = bool(grad_checkpoint)
    spec.update(overrides)
    if "bidir_adj" in spec and "corr_bidir_adj" not in overrides:
        spec["corr_bidir_adj"] = bool(spec.pop("bidir_adj"))
    if "use_drm" in spec and "use_cutie_drm" not in overrides:
        spec["use_cutie_drm"] = bool(spec.pop("use_drm"))
    cfg = VOSModelConfig(**spec)

    if cfg.family == "iso_fpn":
        return IsoHyenaFPN(cfg)
    if cfg.family == "pyra_unetr":
        return PyraHyenaUNETR(cfg)
    if cfg.family == "stream_mem":
        return StreamHyenaMem(cfg)
    if cfg.family == "hyena_eomt":
        return HyenaEoMT(cfg)
    if cfg.family == "delta_grid":
        return DeltaGridHyena(cfg)
    if cfg.family == "hymba_parallel":
        return HymbaVOSParallel(cfg)
    if cfg.family == "dual_scale":
        return DualScaleHyenaFA(cfg)
    if cfg.family == "corr_4d":
        return CorrHyena4D(cfg)
    if cfg.family == "delta_grid_v2":
        return DeltaGridHyenaV2(cfg)
    if cfg.family == "corr_4d_v2":
        return CorrHyena4DV2(cfg)
    if cfg.family == "corr_hymba_4d":
        return CorrHymba4D(cfg)
    if cfg.family == "corr_delta_v3":
        return CorrDeltaGridV3(cfg)
    if cfg.family in ("corr_4d_v3", "corr_gdn2_v3"):
        return CorrHyena4DV3(cfg)
    if cfg.family == "corr_delta_v4":
        return CorrDeltaGridV4(cfg)
    raise ValueError(f"Unknown VOS model family {cfg.family!r}")


def unwrap_vos_model(model: nn.Module) -> BaseVOSModel:
    cur: nn.Module = model
    while hasattr(cur, "module") or hasattr(cur, "_orig_mod"):
        if hasattr(cur, "module"):
            cur = getattr(cur, "module")
        elif hasattr(cur, "_orig_mod"):
            cur = getattr(cur, "_orig_mod")
    if not isinstance(cur, BaseVOSModel):
        raise TypeError(f"Expected BaseVOSModel after unwrapping, got {type(cur).__name__}")
    return cur


@dataclass
class VOSParameterPartition(ParameterPartition):
    """ParameterPartition with explicit 4-group HyenaND aux tracking metadata."""

    vos_aux_groups: dict[str, list[tuple[str, nn.Parameter]]] = field(default_factory=dict)

    def build_vos_aux_param_groups(
        self,
        lr: float,
        embed_weight_decay: float = 0.02,
    ) -> list[dict[str, Any]]:
        """Return exact 4-group aux AdamW param groups via `build_aux_param_groups()`."""
        return build_aux_param_groups(self, lr=lr, embed_weight_decay=embed_weight_decay)


def partition_vos_model(model: nn.Module) -> VOSParameterPartition:
    """Exact, duplicate-free 100% parameter partitioner for all 4 hybrid HyenaND+FA VOS families.

    Routes:
      - `matrix_params`: strictly the separate 2D `nn.Linear` trunk/memory weights
        (`wq, wk, wv, wo, w1, [w3], w2` — plus `self_wq..wo`, `cross_wq..wo` in MemoryAttentionBlock)
        with contiguous `layer_idx` and direct `module: nn.Linear` refs for K-FAC hooks.
      - Exact 4 Aux AdamW groups (honored via `_lr_scale`, `_weight_decay`, `_no_weight_decay`
        tags by `second_opt.optimizers.common.build_aux_param_groups()`):
          1. `aux_siren_pos`: `pos_linear.{weight,bias}` (`wd=0`, `lr_scale = 1/(2*pi*omega_0_max)`)
          2. `aux_no_wd`: `short_conv`, SIREN `hidden_linears`, `omega_0_scale`, `std_param`,
             `shortcut`, all norms, biases, queries, DWConv2d (`wd=0`)
          3. `aux_film_wd`: `film_mlp.{0,2}.weight` (`wd=5e-3`)
          4. `aux_decay`: stem, patchify, mask decoder, narrow pyramid stages, SIREN `out_linear.weight`
    """
    vos = unwrap_vos_model(model)

    matrix_params: list[MatrixParamSpec] = []
    aux_siren_pos: list[tuple[str, nn.Parameter]] = []
    aux_no_wd: list[tuple[str, nn.Parameter]] = []
    aux_film_wd: list[tuple[str, nn.Parameter]] = []
    aux_decay: list[tuple[str, nn.Parameter]] = []
    seen_ids: set[int] = set()

    def _claim(p: nn.Parameter) -> bool:
        pid = id(p)
        if pid in seen_ids:
            return False
        seen_ids.add(pid)
        return True

    # 1. Extract all 2D matrix_params from designated trunk/memory blocks + exact HyenaND/FA aux tags
    for layer_idx, prefix, blk in vos.iter_matrix_blocks():
        # Helper to ingest HyenaND3D or FlashAttention3D / MemoryCrossAttention3D sub-modules
        def _ingest_mixer(mod: nn.Module, mod_prefix: str, role_prefix: str = "") -> None:
            if isinstance(mod, HyenaND3D):
                tags = mod.hyena_param_group_tags(prefix=mod_prefix)
                for full_name, param, lin in tags["matrix_params"]:
                    if _claim(param):
                        role = f"{role_prefix}{full_name.split('.')[-2]}"
                        matrix_params.append(
                            MatrixParamSpec(
                                name=full_name,
                                param=param,
                                layer_idx=layer_idx,
                                role=role,
                                module=lin,
                            )
                        )
                for full_name, param in tags["aux_siren_pos"]:
                    if _claim(param):
                        aux_siren_pos.append((full_name, param))
                for full_name, param in tags["aux_no_wd"]:
                    if _claim(param):
                        aux_no_wd.append((full_name, param))
                for full_name, param in tags["aux_film_wd"]:
                    if _claim(param):
                        aux_film_wd.append((full_name, param))
                for full_name, param in tags["aux_decay"]:
                    if _claim(param):
                        aux_decay.append((full_name, param))
            elif isinstance(mod, (FlashAttention3D, MemoryCrossAttention3D)):
                tags = mod.attention_param_group_tags(prefix=mod_prefix)
                for full_name, param, lin in tags["matrix_params"]:
                    if _claim(param):
                        role = f"{role_prefix}{full_name.split('.')[-2]}"
                        matrix_params.append(
                            MatrixParamSpec(
                                name=full_name,
                                param=param,
                                layer_idx=layer_idx,
                                role=role,
                                module=lin,
                            )
                        )
                for full_name, param in tags["aux_no_wd"]:
                    if _claim(param):
                        aux_no_wd.append((full_name, param))
            elif hasattr(mod, "gdn2_param_group_tags"):
                tags = mod.gdn2_param_group_tags(prefix=mod_prefix)
                for full_name, param, lin in tags.get("matrix_params", []):
                    if _claim(param):
                        role = f"{role_prefix}{full_name.split('.')[-2]}"
                        matrix_params.append(
                            MatrixParamSpec(
                                name=full_name,
                                param=param,
                                layer_idx=layer_idx,
                                role=role,
                                module=lin,
                            )
                        )
                for full_name, param in tags.get("aux_siren_pos", []):
                    if _claim(param):
                        aux_siren_pos.append((full_name, param))
                for full_name, param in tags.get("aux_no_wd", []):
                    if _claim(param):
                        aux_no_wd.append((full_name, param))
                for full_name, param in tags.get("aux_film_wd", []):
                    if _claim(param):
                        aux_film_wd.append((full_name, param))
                for full_name, param in tags.get("aux_decay", []):
                    if _claim(param):
                        aux_decay.append((full_name, param))

        if isinstance(blk, (VOSHybridBlock, EoMTStageBBlock)):
            _ingest_mixer(blk.mixer, f"{prefix}.mixer")
        elif isinstance(blk, MemoryAttentionBlock):
            _ingest_mixer(blk.self_attn, f"{prefix}.self_attn", role_prefix="self_")
            _ingest_mixer(blk.cross_attn, f"{prefix}.cross_attn", role_prefix="cross_")
        elif isinstance(blk, HymbaVOSBlock):
            _ingest_mixer(blk.hyena, f"{prefix}.hyena", role_prefix="h_")
            _ingest_mixer(blk.attn, f"{prefix}.attn", role_prefix="a_")
            if _claim(blk.wo.weight):
                matrix_params.append(
                    MatrixParamSpec(
                        name=f"{prefix}.wo.weight",
                        param=blk.wo.weight,
                        layer_idx=layer_idx,
                        role="wo",
                        module=blk.wo,
                    )
                )
        elif isinstance(blk, BidirectionalCrossScaleBridge):
            for role in ("w_bu", "w_td"):
                lin = getattr(blk, role, None)
                if isinstance(lin, nn.Linear) and _claim(lin.weight):
                    matrix_params.append(
                        MatrixParamSpec(
                            name=f"{prefix}.{role}.weight",
                            param=lin.weight,
                            layer_idx=layer_idx,
                            role=role,
                            module=lin,
                        )
                    )

        # Block MLP 2D weights (`w1, [w3], w2`)
        mlp = getattr(blk, "mlp", None)
        if isinstance(mlp, VOSMLP):
            for role in ("w1", "w3", "w2"):
                lin = getattr(mlp, role, None)
                if isinstance(lin, nn.Linear) and _claim(lin.weight):
                    matrix_params.append(
                        MatrixParamSpec(
                            name=f"{prefix}.mlp.{role}.weight",
                            param=lin.weight,
                            layer_idx=layer_idx,
                            role=role,
                            module=lin,
                        )
                    )

    # 2. Sweep ALL remaining HyenaND3D modules (e.g. narrow Stages 1-2 in PyraHyena-UNETR) so their
    #    exact 4-group tags (`aux_siren_pos`, `aux_no_wd`, `aux_film_wd`, `aux_decay`) are ALWAYS honored!
    for mod_name, mod in vos.named_modules():
        orig = getattr(mod, "_orig_mod", mod)
        if isinstance(orig, HyenaND3D):
            clean_mod = ".".join(seg for seg in mod_name.split(".") if seg != "_orig_mod")
            tags = orig.hyena_param_group_tags(prefix=clean_mod)
            # Narrow-stage HyenaND QKV/O go to aux_decay (standard WD), internal params keep exact 4-group tags!
            for full_name, param, _lin in tags["matrix_params"]:
                if _claim(param):
                    aux_decay.append((full_name, param))
            for full_name, param in tags["aux_siren_pos"]:
                if _claim(param):
                    aux_siren_pos.append((full_name, param))
            for full_name, param in tags["aux_no_wd"]:
                if _claim(param):
                    aux_no_wd.append((full_name, param))
            for full_name, param in tags["aux_film_wd"]:
                if _claim(param):
                    aux_film_wd.append((full_name, param))
            for full_name, param in tags["aux_decay"]:
                if _claim(param):
                    aux_decay.append((full_name, param))

    # 3. Map remaining parameters (stems, decoders, norms, biases, queries, Cutie, etc.) cleanly
    param_to_owner: dict[int, tuple[str, nn.Module]] = {}
    for _mn, mod in vos.named_modules():
        orig = getattr(mod, "_orig_mod", mod)
        for local_n, p in orig.named_parameters(recurse=False):
            pid = id(p)
            if pid not in param_to_owner:
                param_to_owner[pid] = (local_n, orig)

    norm_types = (RMSNorm, RMSNorm2D, nn.LayerNorm, nn.GroupNorm, nn.BatchNorm2d, nn.BatchNorm3d)
    for raw_name, p in vos.named_parameters():
        if not _claim(p):
            continue
        clean_name = ".".join(seg for seg in raw_name.split(".") if seg != "_orig_mod")
        local_n, owner = param_to_owner.get(id(p), (clean_name.split(".")[-1], vos))
        is_bias = local_n == "bias" or clean_name.endswith(".bias")
        is_dw = isinstance(owner, (nn.Conv2d, nn.Conv3d)) and owner.groups > 1

        if getattr(p, "_lr_scale", None) is not None:
            p._no_weight_decay = True  # type: ignore[attr-defined]
            aux_siren_pos.append((clean_name, p))
        elif getattr(p, "_weight_decay", None) is not None:
            aux_film_wd.append((clean_name, p))
        elif is_bias or p.ndim <= 1 or isinstance(owner, norm_types) or is_dw or bool(getattr(p, "_no_weight_decay", False)):
            p._no_weight_decay = True  # type: ignore[attr-defined]
            aux_no_wd.append((clean_name, p))
        else:
            aux_decay.append((clean_name, p))

    all_ids = {id(p) for p in vos.parameters()}
    if seen_ids != all_ids:
        raise AssertionError(
            f"partition_vos_model coverage mismatch: missing={len(all_ids - seen_ids)}, "
            f"extra={len(seen_ids - all_ids)}"
        )

    # Combine into ParameterPartition fields cleanly so `build_aux_param_groups()` splits
    # them into the EXACT 4 groups (`aux_lr_scaled`, `aux_norms`, `aux_custom_wd`, `aux_embeddings`)
    # with ZERO double-scaling!
    embedding_params = aux_film_wd + aux_decay
    norm_params = aux_siren_pos + aux_no_wd

    return VOSParameterPartition(
        matrix_params=matrix_params,
        embedding_params=embedding_params,
        norm_params=norm_params,
        vos_aux_groups={
            "aux_siren_pos": aux_siren_pos,
            "aux_no_wd": aux_no_wd,
            "aux_film_wd": aux_film_wd,
            "aux_decay": aux_decay,
        },
    )


__all__ = [
    "AdjacentFrameCostVolume",
    "AllPairsAnchorCostVolume",
    "AllPairsAnchorCostVolumeV2",
    "BaseVOSModel",
    "BatchedParallelGatedCarry",
    "BidirectionalCrossScaleBridge",
    "CorrDeltaGridV3",
    "CorrDeltaGridV4",
    "CorrHyena4D",
    "CorrHyena4DV2",
    "CorrHyena4DV3",
    "CorrHymba4D",
    "CutieDRMLayer",
    "CutieDRMSlotModule",
    "DEBUG_VOS_PRESETS",
    "DeVOSDeformableSkip",
    "DecoderIterCorr2Pass",
    "DeltaGridCompressor",
    "DeltaGridDecoder",
    "DeltaGridHyena",
    "DeltaGridHyenaV2",
    "DeltaGridV2Decoder",
    "DeltaStateAccumulator",
    "DeltaTokCrossAttnBlock",
    "DualPathS4PromptSkip",
    "DualScaleFPNDecoder",
    "DualScaleHyenaFA",
    "FlowGuidedS8AnchorCorr",
    "GatedDeltaCarryOver",
    "HybridS2ConvexUpsample2x",
    "HyenaEoMT",
    "HymbaVOSBlock",
    "HymbaVOSParallel",
    "IsoHyenaFPN",
    "LearnedConvexUpsample4x",
    "Local4DCorrelationBlock",
    "MHC2ResidualMix",
    "MVANetROIRefiner",
    "MidTrunkDualCorrBlock",
    "MidTrunkDualCorrBlockV3",
    "MultiObjIDBank",
    "PerFrameEncoder2D",
    "PointRendHead",
    "PromptAnchorTokenizer",
    "PyraHyenaUNETR",
    "RMSNorm2D",
    "SAMURAIMotionGate",
    "SelfBootstrappedMultiFrameBank",
    "SimpleFPNSkipDecoder",
    "SimpleFPNSkipDecoderV2",
    "SobelBoundaryConvexUpsample2x",
    "SobelS4PixelShuffle4x",
    "StreamHyenaMem",
    "TrunkMaskFeedbackV2",
    "VOSModelConfig",
    "VOSParameterPartition",
    "VOS_PRESETS",
    "build_vos_model",
    "partition_vos_model",
    "unwrap_vos_model",
]
