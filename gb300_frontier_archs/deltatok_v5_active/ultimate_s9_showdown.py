#!/usr/bin/env python3
"""Ultimate Track 1+2 Full-Stack `S9` `180s` Iso-Time Dual-Val Showdown (`#217`).

Tests our two ultimate Track 1+2 cross-pollination stacks on top of clean `be4ca92`
(P0 `ed592bc` optimizer fix), original `GroupNorm` 100% intact (ZERO `RMSNorm2D`!),
paired `Power-EMA` + pure-BF16 `LateTailSWA 85/90`, and full 1,883-track Dual-Val:

  1. **`ult1_s9_fused_asymkv_gn` (100% Dense-Query Zero-Token-Drop Ultimate Champion):**
     - `corrgdn2_v2_2048_l8` (`2H:2G:4A`, `396.59M`, `48/48` MXFP8, `1.0000x` ZeRO-1)
     - **`S9`** = `S8` (`TrunkCUDAGraph` + `hyena_loss_wave3` + `P0-K2/K3` + `gdn2_fast` + `corr_hyena_fast`
       + `regional_compile` + Wave-2 opt) + **`P1-K6` Lossless NHWC `GroupNorm+GELU`**
       + **Fused `AsymKV-FA3D` MXFP8 (`min_hw=24`)** (`#166` dense guard at `256^2` + fused Q/KV MXFP8 & prep at `384^2/512^2`)
     - Proven W1 winners: `cosWSD(0.30, min=0.00)`, `attn_wd=0.008`, `aux_lr=1.35e-3`, `GDN2` gate `no_wd`,
       Guarded 3-stage `256^2(15%) -> 384^2(30%) -> 512^2(55%)` ProgRes.

  2. **`ult2_s9_nvfp4_cudnn_fp8_sprint` (Definitive `180s` Dual-Val Proof of Native Blackwell `NVFP4 + cuDNN 9.26 FP8 SDPA`):**
     - `champ2_sprint_2h4g2a_cd20` (`2H:4G:2A (3:1)`, `396.81M`, `48/48` FP8 base, `20%` dense cooldown)
     - **`S9`** (`P1-K6` Lossless NHWC `GroupNorm+GELU` + `TrunkCUDAGraph` + `hyena_loss_wave3`)
     - **Native Blackwell Fused `NVFP4` (`blocks[0..6]`, `16x16` RHT + SR bwd + fused `norm2->NVFP4`, `min_m=10000`)**
     - **Native `cuDNN 9.26` FP8 SDPA (`STATIC_TRAIN_LS = {4616, 8200, ...}` on BOTH `512^2` SPRINT sparse & dense)**
     - **Last-10% BF16 cooldown** (`set_cooldown_bf16(enabled=False)` + `set_cudnn_fp8_attn_enabled(False)`, `0` recompiles!).

Zero checkpoints saved on `/home` (all transient scratch strictly under `/dev/shm/gb300_tmp`).

Examples:
    # 1. Zero-GPU dry-run compliance, GroupNorm-intact, NVFP4/AsymKV/FP8-SDPA, & 3-stage geometry audit:
    "$GB300_PYTHON" gb300_frontier_archs/deltatok_v5_active/ultimate_s9_showdown.py --dry-run

    # 2. Fast standalone S9 pilot timing & VRAM benchmark (<60s under gpu_lock.sh):
    /home/catid/video_model/gb300_speedup_lab/infra/gpu_lock.sh \
      "$GB300_PYTHON" gb300_frontier_archs/deltatok_v5_active/ultimate_s9_showdown.py \
      --pilot-timing --arms ult1_s9_fused_asymkv_gn,ult2_s9_nvfp4_cudnn_fp8_sprint

    # 3. Controlled 180s iso-time Dual-Val arm (STRICTLY AFTER S9+AsymKV commit & sign-off, 1 arm/hold!):
    /home/catid/video_model/gb300_speedup_lab/infra/gpu_lock.sh \
      "$GB300_PYTHON" gb300_frontier_archs/deltatok_v5_active/ultimate_s9_showdown.py \
      --arm ult1_s9_fused_asymkv_gn --budget-s 180 --seed 42
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import json
import math
import shutil
import statistics
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from gb300_speedup_lab.compile_stem.arch_speedups import patch_asymkv_fa3d
from gb300_speedup_lab.compile_stem.regional_compile import (
    apply_regional_compile,
    configure_dynamo_for_regional_compile,
    patch_channels_last_1x1,
)
from gb300_speedup_lab.compile_stem.rmsnorm2d_stem_decoder import (
    RMSNorm2D,
    patch_flat_register_concat,
)
from gb300_speedup_lab.compile_stem import sprint_vos as _sprint_vos_mod
from gb300_speedup_lab.compile_stem.sprint_vos import (
    apply_batched_norm_and_rope,
    build_corrgdn2_sprint_2048_l8,
    build_corrgdn2_sprint_2h4g2a_2048_l8,
    is_sprint_active,
    patch_sprint_vos,
    set_sprint_active,
)
from gb300_speedup_lab.compile_stem import trunk_cudagraph as _trunk_cg_mod
from gb300_speedup_lab.compile_stem.trunk_cudagraph import (
    clear_trunk_graphs,
    get_trunk_cudagraph_stats,
    patch_trunk_cudagraph,
)
from gb300_speedup_lab.fp8_trunk.asymkv_fused_mxfp8 import (
    FusedAsymKVHybridBlock,
    patch_asymkv_fused_mxfp8,
)
from gb300_speedup_lab.fp8_trunk import cudnn_fp8_sdpa_probe as _cudnn_fp8_mod
from gb300_speedup_lab.fp8_trunk.cudnn_fp8_sdpa_probe import (
    STATIC_ASYM_KV_LS,
    STATIC_TRAIN_LS,
    clear_cudnn_fp8_sdpa_cache,
    is_cudnn_fp8_sdpa_available,
    patch_fa3d_cudnn_fp8,
    set_cudnn_fp8_attn_enabled,
)
from gb300_speedup_lab.fp8_trunk.fa3d_fused_prep import patch_fa3d_fused_prep
from gb300_speedup_lab.fp8_trunk.fused_relu2_mxfp8 import patch_vos_mlp_fused_relu2
from gb300_speedup_lab.fp8_trunk.fused_rmsnorm_qkv_mxfp8 import patch_trunk_fused_rmsnorm_mxfp8
from gb300_speedup_lab.fp8_trunk.nvfp4_fused_rmsnorm import (
    FusedNorm2NVFP4HybridBlock,
    patch_trunk_fused_nvfp4_rmsnorm,
)
from gb300_speedup_lab.fp8_trunk.nvfp4_mlp import NVFP4ReLU2MLP, patch_vos_mlp_nvfp4
from gb300_speedup_lab.loss_corr.corr_hyena_fast import patch_corr_hyena_fast
from gb300_speedup_lab.loss_corr.fused_gn_gelu import patch_fused_groupnorm_stem_decoder
from gb300_speedup_lab.loss_corr.fused_vos_loss_v2 import patch_vos_loss_v2
from gb300_speedup_lab.loss_corr.gdn2_fast import patch_gdn2_fast
from gb300_speedup_lab.loss_corr.hyena_loss_wave3 import (
    patch_hyena_wave3,
    patch_vos_loss_v2_wave3,
)
from gb300_speedup_lab.opt_ema.dual_stream_cg_opt import optimize_hybrid_optimizer_m3
from gb300_speedup_lab.opt_ema.fused_zclip import FusedGPUZClip, attach_clip_scale_to_optimizer
from gb300_speedup_lab.opt_ema.opt_wave2 import optimize_hybrid_optimizer_wave2
from gb300_speedup_lab.opt_ema.unified_aux_conv_normuon import (
    patch_hybrid_optimizer_unified_aux_conv,
)
from gb300_speedup_lab.walnut_dropin.lifecycle_e2e import (
    apply_annealed_loss_scalars,
    dynamo_compile_count,
    set_cooldown_bf16,
)

from gb300_frontier_archs.deltatok_v5_active.iso_comparison import (
    _build_train_prefetcher,
    _ensure_clean_shm_tmp,
    _extract_tiny_object_summary,
    compute_arch_step_loss,
)
from gb300_frontier_archs.deltatok_v5_active.sprint_champion_showdown import (
    _compute_blended_stage_ms,
)
from gb300_frontier_archs.transfer_ablations.dual_val import (
    DEFAULT_CUSTOM_VAL_MANIFEST,
    DEFAULT_PRIMARY_VAL_MANIFEST,
    evaluate_full_dual_val,
)
from gb300_frontier_archs.transfer_ablations.recipes import (
    DEFAULT_TRAIN_MANIFEST,
    R6_STAR_BASE_AUG,
    audit_model_compliance,
    inspect_optimizer_hyperparams,
    tag_gdn2_gates_no_wd,
)
from gb300_frontier_archs.transfer_ablations.schedules import (
    PROGRES_PRESETS,
    SCHEDULE_PRESETS,
    DualAveragerTracker,
    ProgResCurriculum,
    ScheduleConfig,
    compute_lr_scale,
    resize_batch_for_stage,
    validate_progres_geometry,
)

DEFAULT_ULTIMATE_TMP_DIR = "/dev/shm/gb300_tmp/ultimate_s9_showdown"


# =============================================================================
# 1. Scoped SPRINT `_sdpa_override` Bridge (Zero Edits to Committed Files!)
# =============================================================================


def _fa3d_sparse_post_qkv_with_sdpa_override(
    mixer: Any,
    q_flat: torch.Tensor,
    k_flat: torch.Tensor,
    v_flat: torch.Tensor,
    *,
    B: int,
    L_sub: int,
    R: int,
    cos_sub: torch.Tensor | None,
    sin_sub: torch.Tensor | None,
    attn_mask: torch.Tensor | None = None,
    v0_resid: torch.Tensor | None = None,
    v_resid_lambda: torch.Tensor | float | None = None,
    return_kv: bool = False,
) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
    """Exact mirror of `sprint_vos._fa3d_sparse_post_qkv` honoring `mixer._sdpa_override` (`cuDNN FP8`)."""
    q = q_flat.view(B, L_sub, mixer.n_heads, mixer.head_dim)
    k = k_flat.view(B, L_sub, mixer.n_kv_heads, mixer.head_dim)
    v = v_flat.view(B, L_sub, mixer.n_kv_heads, mixer.head_dim)

    use_triton = (mixer.backend != "pytorch") and bool(_sprint_vos_mod._HAS_TRITON) and q.is_cuda
    if mixer.use_3d_rope and cos_sub is not None and sin_sub is not None:
        q = apply_batched_norm_and_rope(
            q, mixer.q_norm_w, cos_sub, sin_sub, mixer.rms_norm_eps, use_triton=use_triton, n_prefix_tokens=R
        )
        k = apply_batched_norm_and_rope(
            k, mixer.k_norm_w, cos_sub, sin_sub, mixer.rms_norm_eps, use_triton=use_triton, n_prefix_tokens=R
        )
    elif mixer.use_qk_norm:
        q = apply_batched_norm_and_rope(
            q, mixer.q_norm_w, None, None, mixer.rms_norm_eps, use_triton=use_triton, n_prefix_tokens=R
        )
        k = apply_batched_norm_and_rope(
            k, mixer.k_norm_w, None, None, mixer.rms_norm_eps, use_triton=use_triton, n_prefix_tokens=R
        )

    used_v_resid_lambda = False
    if v0_resid is not None and v0_resid.shape == v.shape:
        if v_resid_lambda is None:
            v = (0.5 * v.float() + 0.5 * v0_resid.float()).to(v.dtype)
        else:
            used_v_resid_lambda = True
            if isinstance(v_resid_lambda, torch.Tensor):
                lam = torch.sigmoid(v_resid_lambda.float())
                if lam.ndim == 0:
                    lam = lam.view(1, 1, 1, 1)
                elif lam.ndim == 1:
                    lam = lam.view(1, 1, mixer.n_kv_heads if lam.shape[0] == mixer.n_kv_heads else 1, 1)
            else:
                lam = torch.sigmoid(
                    torch.tensor(float(v_resid_lambda), device=v.device, dtype=torch.float32)
                ).view(1, 1, 1, 1)
            v = ((1.0 - lam) * v.float() + lam * v0_resid.float()).to(v.dtype)

    q_sdpa = q.transpose(1, 2)
    k_sdpa = k.transpose(1, 2)
    v_sdpa = v.transpose(1, 2)
    causal_flag = bool(mixer.is_causal) and (attn_mask is None)
    sdpa_override = getattr(mixer, "_sdpa_override", None)
    if sdpa_override is not None:
        attn_out = sdpa_override(
            mixer,
            q_sdpa,
            k_sdpa,
            v_sdpa,
            attn_mask=attn_mask,
            is_causal=causal_flag,
            enable_gqa=mixer.enable_gqa,
        )
    else:
        attn_out = F.scaled_dot_product_attention(
            q_sdpa,
            k_sdpa,
            v_sdpa,
            attn_mask=attn_mask,
            is_causal=causal_flag,
            enable_gqa=mixer.enable_gqa,
        )

    attn_out = attn_out.transpose(1, 2).reshape(B, L_sub, mixer.d_attn)
    out = mixer.wo(attn_out) if mixer.wo is not None else attn_out
    if (
        not used_v_resid_lambda
        and isinstance(v_resid_lambda, torch.Tensor)
        and v_resid_lambda.requires_grad
    ):
        out = out + (v_resid_lambda.sum().to(dtype=out.dtype) * 0.0)
    return out, ((k, v) if return_kv else None)


@contextlib.contextmanager
def _scoped_sprint_sdpa_override(enabled: bool) -> Iterator[None]:
    """Temporarily route SPRINT sparse SDPA through `mixer._sdpa_override` with guaranteed restore."""
    if not enabled:
        yield
        return
    orig_sv = _sprint_vos_mod._fa3d_sparse_post_qkv
    orig_cg = _trunk_cg_mod._fa3d_sparse_post_qkv
    _sprint_vos_mod._fa3d_sparse_post_qkv = _fa3d_sparse_post_qkv_with_sdpa_override  # type: ignore[assignment]
    _trunk_cg_mod._fa3d_sparse_post_qkv = _fa3d_sparse_post_qkv_with_sdpa_override  # type: ignore[assignment]
    try:
        yield
    finally:
        _sprint_vos_mod._fa3d_sparse_post_qkv = orig_sv  # type: ignore[assignment]
        _trunk_cg_mod._fa3d_sparse_post_qkv = orig_cg  # type: ignore[assignment]


class _FusedAsymKVNorm2NVFP4HybridBlock(FusedAsymKVHybridBlock, FusedNorm2NVFP4HybridBlock):
    """Composes `FusedAsymKVHybridBlock` (`norm1+AsymKV MXFP8`) with `FusedNorm2NVFP4HybridBlock` (`norm2->NVFP4`)."""

    _run_norm2_mlp = FusedNorm2NVFP4HybridBlock._run_norm2_mlp


def _upgrade_asymkv_nvfp4_blocks(model: nn.Module) -> int:
    """Restore fused `norm2->NVFP4` on `FusedAsymKVHybridBlock` blocks carrying `NVFP4ReLU2MLP`."""
    upgraded = 0
    for mod in model.modules():
        if isinstance(mod, FusedAsymKVHybridBlock) and isinstance(getattr(mod, "mlp", None), NVFP4ReLU2MLP):
            if not isinstance(mod, _FusedAsymKVNorm2NVFP4HybridBlock):
                mod.__class__ = _FusedAsymKVNorm2NVFP4HybridBlock
            upgraded += 1
    return upgraded


# =============================================================================
# 2. Ultimate S9 Arm Specs & Stack Builder
# =============================================================================


@dataclass(frozen=True)
class UltimateS9Spec:
    name: str
    description: str
    arch_kind: str  # "dense_2h2g4a_asymkv" | "sprint_2h4g2a_nvfp4_fp8sdpa" | "sprint_2h2g4a_nvfp4_fp8sdpa"
    schedule_name: str = "cos_wsd_30_d2z"
    progres_name: str = "three_stage_safe"
    # Architecture & kernel knobs
    use_fused_gn_gelu: bool = True
    use_fused_asymkv: bool = False
    asymkv_min_hw: int = 24
    use_sprint: bool = False
    sprint_keep_ratio: float = 0.50
    sprint_salient_frac: float = 0.875
    sprint_dense_cooldown_frac: float = 0.0
    use_nvfp4_mlp: bool = False
    nvfp4_skip_last_n: int = 1
    nvfp4_min_m: int = 4096
    use_cudnn_fp8_sdpa: bool = False
    cudnn_fp8_extra_kv_ls: tuple[int, ...] = ()
    # FP8 & W1 optimizer recipe
    fp8_min_in_features: int = 1024
    fp8_min_m: int = 4096
    pointrend_weight: float = 0.25
    attn_lr: float = 0.030
    attn_wd: float = 0.008
    aux_lr: float = 0.00135
    embed_wd: float = 0.020
    mlp_lr: float = 0.00105
    mlp_wd: float = 0.043
    aux_conv_lr: float = 0.001
    aux_conv_wd: float = 0.030
    aux_corr_lr_scale: float = 1.5
    nesterov_alpha: float = 0.5
    gdn2_gate_no_wd: bool = True

    def schedule_cfg(self) -> ScheduleConfig:
        return SCHEDULE_PRESETS[self.schedule_name]

    def progres_cfg(self) -> ProgResCurriculum:
        return PROGRES_PRESETS[self.progres_name]


ULTIMATE_S9_SPECS: dict[str, UltimateS9Spec] = {
    "ult1_s9_fused_asymkv_gn": UltimateS9Spec(
        name="ult1_s9_fused_asymkv_gn",
        description=(
            "Ultimate #1 (100% Dense-Query Zero-Token-Drop): corrgdn2_v2_2048_l8 + S9 "
            "(P1-K6 Lossless GroupNorm + Fused AsymKV-FA3D MXFP8(min_hw=24) + TrunkCUDAGraph "
            "+ hyena_loss_wave3) + W1 winners (cosWSD 0.30, attn_wd=0.008, aux_lr=1.35e-3, "
            "GDN2 no_wd, Guarded 3-stage 256^2->384^2->512^2)"
        ),
        arch_kind="dense_2h2g4a_asymkv",
        use_fused_gn_gelu=True,
        use_fused_asymkv=True,
        asymkv_min_hw=24,
        use_sprint=False,
        sprint_dense_cooldown_frac=0.0,
        use_nvfp4_mlp=False,
        use_cudnn_fp8_sdpa=False,
    ),
    "ult2_s9_nvfp4_cudnn_fp8_sprint": UltimateS9Spec(
        name="ult2_s9_nvfp4_cudnn_fp8_sprint",
        description=(
            "Ultimate #2 (Native Blackwell NVFP4 + cuDNN 9.26 FP8 SDPA Dual-Val Proof): "
            "champ2_sprint_2h4g2a_cd20 (3:1, 20% dense cd) + S9 (P1-K6 Lossless GroupNorm "
            "+ TrunkCUDAGraph + hyena_loss_wave3) + Fused NVFP4 MLPs (blocks[0..6], RHT+SR, min_m=10000: "
            "100% active on 384^2 & 512^2 SPRINT+dense, fused MXFP8 on 256^2) "
            "+ Native cuDNN 9.26 FP8 SDPA + last-10% BF16 cooldown"
        ),
        arch_kind="sprint_2h4g2a_nvfp4_fp8sdpa",
        use_fused_gn_gelu=True,
        use_fused_asymkv=False,
        use_sprint=True,
        sprint_keep_ratio=0.50,
        sprint_salient_frac=0.875,
        sprint_dense_cooldown_frac=0.20,
        use_nvfp4_mlp=True,
        nvfp4_skip_last_n=1,
        nvfp4_min_m=10000,
        use_cudnn_fp8_sdpa=True,
    ),
    "ult3_s9_nvfp4_cudnn_fp8_dense_asymkv": UltimateS9Spec(
        name="ult3_s9_nvfp4_cudnn_fp8_dense_asymkv",
        description=(
            "Ultimate #3 (100% Dense-Query Zero-Token-Drop + Native Blackwell NVFP4 + cuDNN 9.26 FP8 SDPA): "
            "ult1 (corrgdn2_v2_2048_l8 + S9 P1-K6 GN + Fused AsymKV(min_hw=24) + TrunkCUDAGraph) "
            "+ Fused NVFP4 MLPs (blocks[0..6], RHT+SR, min_m=10000, composed with FusedAsymKVHybridBlock) "
            "+ Native cuDNN 9.26 FP8 SDPA (4x A blocks @ 512^2 L_q=8200, L_kv=2824) + last-10% BF16 cooldown"
        ),
        arch_kind="dense_2h2g4a_asymkv",
        use_fused_gn_gelu=True,
        use_fused_asymkv=True,
        asymkv_min_hw=24,
        use_sprint=False,
        sprint_dense_cooldown_frac=0.0,
        use_nvfp4_mlp=True,
        nvfp4_skip_last_n=1,
        nvfp4_min_m=10000,
        use_cudnn_fp8_sdpa=True,
        cudnn_fp8_extra_kv_ls=(2824,),
    ),
    "ult4_s9_nvfp4_cudnn_fp8_sprint_2to2": UltimateS9Spec(
        name="ult4_s9_nvfp4_cudnn_fp8_sprint_2to2",
        description=(
            "Ultimate #4 (SPRINT 2:2 4x FA3D Head-to-Head vs ult2 3:1 under Native Blackwell NVFP4 + cuDNN 9.26 FP8 SDPA): "
            "champ1_sprint_2h2g4a_cd20 (2:2, 20% dense cd) + S9 (P1-K6 Lossless GroupNorm + TrunkCUDAGraph) "
            "+ Fused NVFP4 MLPs (blocks[0..6], RHT+SR, min_m=10000) "
            "+ 4x Native cuDNN 9.26 FP8 SDPA (512^2 SPRINT L=4616 & dense L=8200) + last-10% BF16 cooldown"
        ),
        arch_kind="sprint_2h2g4a_nvfp4_fp8sdpa",
        use_fused_gn_gelu=True,
        use_fused_asymkv=False,
        use_sprint=True,
        sprint_keep_ratio=0.50,
        sprint_salient_frac=0.875,
        sprint_dense_cooldown_frac=0.20,
        use_nvfp4_mlp=True,
        nvfp4_skip_last_n=1,
        nvfp4_min_m=10000,
        use_cudnn_fp8_sdpa=True,
    ),
}


@dataclass
class UltimateStackBundle:
    spec: UltimateS9Spec
    model: nn.Module
    raw_model: nn.Module
    criterion: Any
    optimizer: Any
    zclip: Any
    averagers: DualAveragerTracker
    schedule: ScheduleConfig
    curriculum: ProgResCurriculum
    compliance: dict[str, Any]
    fp8_conversion: dict[str, int]
    geometry: list[dict[str, Any]]
    opt_hyperparams: dict[str, Any]
    meta: dict[str, Any]


def _count_norm_types(model: nn.Module) -> dict[str, int]:
    n_gn = 0
    n_rms2d = 0
    for m in model.modules():
        if isinstance(m, nn.GroupNorm):
            n_gn += 1
        elif isinstance(m, RMSNorm2D):
            n_rms2d += 1
    return {"groupnorm_count": n_gn, "rmsnorm2d_count": n_rms2d}


def _instantiate_ultimate_model(
    spec: UltimateS9Spec,
    *,
    t_len: int = 8,
    img_size: int = 512,
    hyena_backend: str = "triton",
) -> nn.Module:
    from second_opt.vos.models import build_vos_model

    if spec.arch_kind == "dense_2h2g4a_asymkv":
        return build_vos_model(
            "corrgdn2_v2_2048_l8",
            t_len=int(t_len),
            img_size=int(img_size),
            hyena_backend=hyena_backend,
            grad_checkpoint=False,
            fov_norm_rope=True,
        )
    if spec.arch_kind == "sprint_2h4g2a_nvfp4_fp8sdpa":
        return build_corrgdn2_sprint_2h4g2a_2048_l8(
            t_len=int(t_len),
            img_size=int(img_size),
            keep_ratio=float(spec.sprint_keep_ratio),
            salient_frac=float(spec.sprint_salient_frac),
            apply_sprint=False,
            hyena_backend=hyena_backend,
            grad_checkpoint=False,
            fov_norm_rope=True,
        )
    if spec.arch_kind == "sprint_2h2g4a_nvfp4_fp8sdpa":
        return build_corrgdn2_sprint_2048_l8(
            t_len=int(t_len),
            img_size=int(img_size),
            keep_ratio=float(spec.sprint_keep_ratio),
            salient_frac=float(spec.sprint_salient_frac),
            apply_sprint=False,
            hyena_backend=hyena_backend,
            grad_checkpoint=False,
            fov_norm_rope=True,
        )
    raise ValueError(f"Unsupported arch_kind={spec.arch_kind!r}")


def build_ultimate_s9_stack(
    spec_or_name: UltimateS9Spec | str,
    *,
    total_steps: int,
    batch_size: int = 4,
    t_len: int = 8,
    device: torch.device | str = "cuda",
    seed: int = 42,
    use_cudagraph: bool = True,
    use_loss_cudagraph: bool = True,
    fp8_enabled: bool = True,
    channels_last_2d: bool = True,
) -> UltimateStackBundle:
    """Build one Ultimate Track 1+2 `S9` stack in canonical `stacked_speedups.py` order."""
    from second_opt.distributed import build_sharding_plan
    from second_opt.vos.fp8_linear import FP8Config, convert_vos_trunk_to_fp8
    from second_opt.vos.metrics import VOSLoss
    from second_opt.vos.models import partition_vos_model
    from second_opt.vos.train_vos import create_vos_optimizer

    spec = ULTIMATE_S9_SPECS[spec_or_name] if isinstance(spec_or_name, str) else spec_or_name
    sched = spec.schedule_cfg()
    curr = spec.progres_cfg()
    curr.validate_with_schedule(sched)
    dev = torch.device(device)

    torch.manual_seed(int(seed))
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(int(seed))
        configure_dynamo_for_regional_compile()

    raw_model = _instantiate_ultimate_model(
        spec, t_len=int(t_len), img_size=512, hyena_backend=("triton" if dev.type == "cuda" else "pytorch")
    ).to(dev)
    meta: dict[str, Any] = {}

    # 1. `pre_fp8` stage (canonical order: gaa_flat_concat [dense only] -> fused_gn_gelu -> sprint/asymkv)
    if not spec.use_sprint:
        meta["gaa_flat_concat"] = bool(patch_flat_register_concat(raw_model))
    else:
        meta["gaa_flat_concat"] = False
    if spec.use_fused_gn_gelu:
        gn_rep = patch_fused_groupnorm_stem_decoder(raw_model)
        meta["fused_gn_gelu"] = {
            "patched_conv_gn_act": gn_rep.patched_conv_gn_act,
            "patched_groupnorms": gn_rep.patched_groupnorms,
            "patched_stems_p4": gn_rep.patched_stems_p4,
            "patched_dual_path_s4": gn_rep.patched_dual_path_s4,
            "patched_sobel_ups": gn_rep.patched_sobel_ups,
            "patched_decoders_interp": gn_rep.patched_decoders_interp,
        }
    if spec.use_sprint:
        meta["sprint_vos"] = patch_sprint_vos(
            raw_model,
            keep_ratio=float(spec.sprint_keep_ratio),
            salient_frac=float(spec.sprint_salient_frac),
            active=True,
        )
    if spec.use_fused_asymkv:
        meta["asymkv_fa3d"] = {"replaced": int(patch_asymkv_fa3d(raw_model, pool_mode="avg"))}

    # Verify GroupNorm-intact guardrail (ZERO RMSNorm2D!)
    norm_counts = _count_norm_types(raw_model)
    if norm_counts["rmsnorm2d_count"] != 0 or norm_counts["groupnorm_count"] == 0:
        raise RuntimeError(f"GroupNorm guardrail violated: {norm_counts}")
    meta["norm_counts"] = norm_counts

    # 2. MXFP8 conversion
    fp8_cfg = FP8Config(
        enabled=bool(fp8_enabled),
        recipe="mxfp8",
        min_m=int(spec.fp8_min_m),
        min_dim=int(getattr(raw_model.config, "min_matrix_dim", 512)),
        min_in_features=int(spec.fp8_min_in_features),
        grad_dtype="e4m3fn",
        fp8_eval=False,
    )
    fp8_conv = convert_vos_trunk_to_fp8(raw_model, fp8_cfg)

    # 3. `fp8` stage (canonical order: P0-K2 -> NVFP4 -> P0-K3 -> FusedNorm2NVFP4 -> M2a / FusedAsymKV -> cuDNN FP8)
    if dev.type == "cuda":
        meta["fused_relu2_mxfp8"] = patch_vos_mlp_fused_relu2(raw_model)
        if spec.use_nvfp4_mlp:
            meta["nvfp4_mlp"] = patch_vos_mlp_nvfp4(
                raw_model,
                skip_last_n_blocks=int(spec.nvfp4_skip_last_n),
                use_rht=True,
                use_bwd_sr=True,
                min_m=int(spec.nvfp4_min_m),
                min_dim=512,
            )
        meta["fused_rmsnorm_qkv_mxfp8"] = patch_trunk_fused_rmsnorm_mxfp8(raw_model, fuse_norm2=True)
        if spec.use_nvfp4_mlp:
            meta["nvfp4_fused_rmsnorm"] = patch_trunk_fused_nvfp4_rmsnorm(raw_model, fuse_norm2=True)
        if spec.use_fused_asymkv:
            meta["asymkv_fused_mxfp8"] = patch_asymkv_fused_mxfp8(
                raw_model,
                min_hw=int(spec.asymkv_min_hw),
                pool_mode="avg",
                prefer_bhld=False,
                convert_plain_fa3d=False,
                fuse_norm2=True,
            )
            if spec.use_nvfp4_mlp:
                meta["asymkv_nvfp4_blocks_upgraded"] = int(_upgrade_asymkv_nvfp4_blocks(raw_model))
        else:
            meta["fa3d_fused_prep"] = patch_fa3d_fused_prep(raw_model, prefer_bhld=False)
        if spec.use_cudnn_fp8_sdpa:
            eff_kv_ls = STATIC_ASYM_KV_LS | frozenset(int(x) for x in spec.cudnn_fp8_extra_kv_ls)
            meta["cudnn_fp8_sdpa"] = patch_fa3d_cudnn_fp8(
                raw_model,
                static_train_ls=STATIC_TRAIN_LS,
                static_kv_ls=eff_kv_ls,
            )
            meta["cudnn_fp8_available"] = bool(is_cudnn_fp8_sdpa_available(dev))

        # 4. `post_fp8_pre_partition`
        meta["gdn2_fast"] = {"patched": int(patch_gdn2_fast(raw_model))}
        meta["corr_hyena_fast"] = patch_corr_hyena_fast(raw_model)
        meta["hyena_wave3"] = {"patched": int(patch_hyena_wave3(raw_model))}

    if spec.gdn2_gate_no_wd:
        meta["gdn2_gates_no_wd"] = int(tag_gdn2_gates_no_wd(raw_model))

    # 5. Partition, compliance audit, channels_last_2d + 1x1, and exact locked R6* + W1 optimizer stack
    part = partition_vos_model(raw_model)
    compliance = audit_model_compliance(raw_model, part)
    sharding = build_sharding_plan(part.matrix_params, rank=0, world_size=1)
    if channels_last_2d and hasattr(raw_model, "enable_channels_last_conv"):
        raw_model.enable_channels_last_conv()
    if dev.type == "cuda":
        meta["channels_last_1x1"] = {"converted": int(patch_channels_last_1x1(raw_model))}

    opt_kwargs: dict[str, Any] = {
        "mlp_lr": float(spec.mlp_lr),
        "mlp_wd": float(spec.mlp_wd),
        "mlp_ns_precond": "aol",
        "mlp_scale_mode": "mup_okls",
        "mup_d_ref": 2048,
        "aux_conv_lr": float(spec.aux_conv_lr),
        "aux_conv_wd": float(spec.aux_conv_wd),
        "aux_conv_ns_precond": "aol",
        "aux_corr_lr_scale": float(spec.aux_corr_lr_scale),
        "nesterov_alpha": float(spec.nesterov_alpha),
        "sketch_seed": int(seed),
    }
    opt = create_vos_optimizer(
        name="hyb_norokls_normuon_v3",
        partition=part,
        sharding=sharding,
        lr=float(spec.attn_lr),
        aux_lr=float(spec.aux_lr),
        weight_decay=float(spec.attn_wd),
        embed_weight_decay=float(spec.embed_wd),
        betas=(0.9, 0.95),
        eps=1e-8,
        shard_optimizer=False,
        kwargs=opt_kwargs,
    )

    # Exact locked R6* VOSLoss v2 (100% apples-to-apples with arm0..arm14 & champ1..champ3!)
    criterion: Any = VOSLoss(
        loss_version="v2",
        bce_weight=1.0,
        focal_weight=2.0,
        dice_weight=1.0,
        occ_weight=0.5,
        prompt_recon_weight=0.05,
        aux_weight=0.35,
        lovasz_weight=0.45,
        boundary_tversky_weight=0.10,
        corr_aux_weight=0.10,
        occ_focal_gamma=1.5,
        occ_pos_weight=0.50,
        joint_empty_weight=0.15,
        empty_max_logit_weight=0.30,
        pointrend_weight=float(spec.pointrend_weight),
    ).to(dev)
    criterion.set_ohem_top_frac(0.35)

    if dev.type == "cuda":
        # 6. `post_opt_pre_compile` (with `be4ca92` clean P0-fixed unified aux conv + Wave-2 opt!)
        unified = patch_hybrid_optimizer_unified_aux_conv(opt, max_padded_buckets=4)
        meta["unified_aux_conv_normuon"] = {"patched": unified is not None}
        optimize_hybrid_optimizer_m3(
            opt,
            enable_mlp_cudagraph=True,
            enable_dual_stream=True,
            schur_min_block=512,
            staggered_refresh=False,
        )
        meta["opt_wave2"] = optimize_hybrid_optimizer_wave2(
            opt,
            enable_fast_ns=True,
            enable_aux_conv_cg=True,
            enable_fast_aux_adamw=True,
            enable_fast_okls=True,
            fast_wy_tf32=True,
            fast_syrk_cublas=True,
            schur_min_block=256,
            staggered_refresh=False,
            exact_cov_every=1,
        )
        zclip = FusedGPUZClip(dev, zmax=2.5, alpha=0.97, max_norm=5.0, apply_scale=False)
        attach_clip_scale_to_optimizer(opt, zclip)
        criterion = patch_vos_loss_v2(criterion, lovasz_mode="hist_exact", device=dev)

        # 7. `compile` stage: regional_compile -> vos_loss_wave3 -> trunk_cudagraph
        model, criterion = apply_regional_compile(
            raw_model,
            criterion,
            mode="default",
            dynamic=False,
            fullgraph=True,
            compile_gdn2_prologue=True,
            patch_1x1_channels_last=False,
        )
        criterion = patch_vos_loss_v2_wave3(
            criterion,
            lovasz_mode="hist_exact",
            use_cudagraph=bool(use_loss_cudagraph),
            max_graph_entries=1,
            device=dev,
        )
        if use_cudagraph:
            meta["trunk_cudagraph"] = patch_trunk_cudagraph(
                raw_model,
                num_warmup_iters=2,
                max_cached_stages=1,
                graph_h_blocks=True,
                graph_g_blocks=True,
                graph_a_blocks=True,
                graph_sprint_blocks=True,
                enabled=True,
            )
    else:
        model = raw_model
        zclip = FusedGPUZClip(dev, zmax=2.5, alpha=0.97, max_norm=5.0, apply_scale=True)

    opt_hyperparams = inspect_optimizer_hyperparams(opt)
    averagers = DualAveragerTracker(
        raw_model,
        mode="paired",
        total_steps=int(total_steps),
        ema_sigmas=(0.025, 0.060, 0.105),
        ema_update_every=4,
        swa_presets=("swa_85", "swa_90"),
        sharding=sharding,
        swa_dtype=torch.bfloat16,
    )
    geom = validate_progres_geometry(curr, batch_size=int(batch_size), t_len=int(t_len), n_prefix=8)
    return UltimateStackBundle(
        spec=spec,
        model=model,
        raw_model=raw_model,
        criterion=criterion,
        optimizer=opt,
        zclip=zclip,
        averagers=averagers,
        schedule=sched,
        curriculum=curr,
        compliance=compliance,
        fp8_conversion=fp8_conv,
        geometry=geom,
        opt_hyperparams=opt_hyperparams,
        meta=meta,
    )


def _cleanup_graphs(raw_model: nn.Module, criterion: Any | None = None, clear_fp8_sdpa: bool = False) -> None:
    clear_trunk_graphs(raw_model)
    if criterion is not None and hasattr(criterion, "clear_graphs") and callable(criterion.clear_graphs):
        criterion.clear_graphs()
    if clear_fp8_sdpa:
        clear_cudnn_fp8_sdpa_cache()


# =============================================================================
# 3. Zero-GPU Dry-Run Audit, Standalone Pilot Timing, & Iso-Time Dual-Val Runner
# =============================================================================


def run_ultimate_dry_run_audit(spec_names: Sequence[str] | None = None) -> dict[str, Any]:
    """$0.00 / zero-GPU compliance, GroupNorm-intact, NVFP4/AsymKV/FP8, & 3-stage geometry audit."""
    from second_opt.vos.fp8_linear import FP8Config, convert_vos_trunk_to_fp8
    from second_opt.vos.models import partition_vos_model

    names = list(spec_names) if spec_names else list(ULTIMATE_S9_SPECS.keys())
    report: dict[str, Any] = {}
    for name in names:
        spec = ULTIMATE_S9_SPECS[name]
        sched = spec.schedule_cfg()
        curr = spec.progres_cfg()
        curr.validate_with_schedule(sched)
        with torch.device("meta"):
            m = _instantiate_ultimate_model(spec, t_len=8, img_size=512, hyena_backend="pytorch")
            if not spec.use_sprint:
                patch_flat_register_concat(m)
            gn_rep = patch_fused_groupnorm_stem_decoder(m) if spec.use_fused_gn_gelu else None
            if spec.use_sprint:
                patch_sprint_vos(
                    m,
                    keep_ratio=spec.sprint_keep_ratio,
                    salient_frac=spec.sprint_salient_frac,
                    active=True,
                )
            if spec.use_fused_asymkv:
                patch_asymkv_fa3d(m, pool_mode="avg")
            norm_counts = _count_norm_types(m)
            fp8_cfg = FP8Config(
                enabled=True,
                recipe="mxfp8",
                min_m=int(spec.fp8_min_m),
                min_dim=int(getattr(m.config, "min_matrix_dim", 512)),
                min_in_features=int(spec.fp8_min_in_features),
                grad_dtype="e4m3fn",
                fp8_eval=False,
            )
            fp8_conv = convert_vos_trunk_to_fp8(m, fp8_cfg)
            patch_vos_mlp_fused_relu2(m)
            nvfp4_info: dict[str, int] = {}
            if spec.use_nvfp4_mlp:
                nvfp4_info = patch_vos_mlp_nvfp4(
                    m,
                    skip_last_n_blocks=int(spec.nvfp4_skip_last_n),
                    use_rht=True,
                    use_bwd_sr=True,
                    min_m=int(spec.nvfp4_min_m),
                    min_dim=512,
                )
            patch_trunk_fused_rmsnorm_mxfp8(m, fuse_norm2=True)
            if spec.use_nvfp4_mlp:
                patch_trunk_fused_nvfp4_rmsnorm(m, fuse_norm2=True)
            asym_info: dict[str, int] = {}
            asym_nvfp4_upgraded = 0
            if spec.use_fused_asymkv:
                asym_info = patch_asymkv_fused_mxfp8(m, min_hw=int(spec.asymkv_min_hw))
                if spec.use_nvfp4_mlp:
                    asym_nvfp4_upgraded = int(_upgrade_asymkv_nvfp4_blocks(m))
            else:
                patch_fa3d_fused_prep(m, prefer_bhld=False)
            fp8_sdpa_info: dict[str, int] = {}
            if spec.use_cudnn_fp8_sdpa:
                eff_kv_ls = STATIC_ASYM_KV_LS | frozenset(int(x) for x in spec.cudnn_fp8_extra_kv_ls)
                fp8_sdpa_info = patch_fa3d_cudnn_fp8(
                    m,
                    static_train_ls=STATIC_TRAIN_LS,
                    static_kv_ls=eff_kv_ls,
                )
            if spec.gdn2_gate_no_wd:
                tag_gdn2_gates_no_wd(m)
            part = partition_vos_model(m)
            comp = audit_model_compliance(m, part)
            n_nvfp4 = sum(1 for mod in m.modules() if isinstance(mod, NVFP4ReLU2MLP))
            n_fused_norm2_nvfp4 = sum(1 for mod in m.modules() if isinstance(mod, FusedNorm2NVFP4HybridBlock))

        geom = validate_progres_geometry(curr, batch_size=4, t_len=8, n_prefix=8)
        report[name] = {
            "description": spec.description,
            "arch_kind": spec.arch_kind,
            "schedule": spec.schedule_name,
            "progres": spec.progres_name,
            "attn_wd": spec.attn_wd,
            "aux_lr": spec.aux_lr,
            "norm_counts": norm_counts,
            "fused_gn_gelu": (
                {
                    "patched_conv_gn_act": gn_rep.patched_conv_gn_act,
                    "patched_groupnorms": gn_rep.patched_groupnorms,
                }
                if gn_rep is not None
                else None
            ),
            "compliance": comp,
            "fp8_conversion": fp8_conv,
            "asymkv_fused_mxfp8": asym_info,
            "asymkv_nvfp4_blocks_upgraded": asym_nvfp4_upgraded,
            "nvfp4_mlp": nvfp4_info,
            "nvfp4_block_count": n_nvfp4,
            "fused_norm2_nvfp4_block_count": n_fused_norm2_nvfp4,
            "cudnn_fp8_sdpa": fp8_sdpa_info,
            "cudnn_fp8_extra_kv_ls": list(spec.cudnn_fp8_extra_kv_ls),
            "sprint_dense_cooldown_frac": spec.sprint_dense_cooldown_frac,
            "geometry": geom,
        }
    return report


def run_ultimate_pilot_timing(
    spec_names: Sequence[str] = ("ult1_s9_fused_asymkv_gn", "ult2_s9_nvfp4_cudnn_fp8_sprint"),
    *,
    img_sizes: Sequence[int] = (256, 384, 512),
    batch_size: int = 4,
    t_len: int = 8,
    warmup: int = 3,
    timed: int = 5,
    use_cudagraph: bool = True,
    check_cooldown_recompiles: bool = True,
) -> dict[str, Any]:
    """Fast standalone `S9` 3-stage timing, peak VRAM, & zero-recompile cooldown pilot."""
    from second_opt.vos.train_vos import set_lr_scale

    device = torch.device("cuda")
    results: dict[str, Any] = {}

    for name in spec_names:
        spec = ULTIMATE_S9_SPECS[name]
        torch.cuda.empty_cache()
        gc.collect()
        torch.cuda.reset_peak_memory_stats(device)

        bundle = build_ultimate_s9_stack(
            spec,
            total_steps=100,
            batch_size=int(batch_size),
            t_len=int(t_len),
            device=device,
            seed=42,
            use_cudagraph=use_cudagraph,
        )
        model = bundle.model
        raw_model = bundle.raw_model
        opt = bundle.optimizer
        crit = bundle.criterion
        zclip = bundle.zclip
        has_step_async = hasattr(opt, "step_async")

        model.train()
        set_lr_scale(opt, 1.0)
        stage_ms: dict[str, float] = {}
        stage_recompiles: dict[str, int] = {}

        class _SynthBatch:
            def __init__(self, sz: int) -> None:
                self.frames = torch.randn(batch_size, t_len, 3, sz, sz, device=device, dtype=torch.bfloat16)
                pm = torch.zeros(batch_size, 1, sz, sz, device=device, dtype=torch.bfloat16)
                pm[:, :, sz // 4 : sz // 2, sz // 4 : sz // 2] = 1.0
                self.prompt_mask = pm
                self.target_masks = pm.unsqueeze(1).expand(batch_size, t_len, 1, sz, sz).contiguous()
                self.valid_frame_mask = torch.ones(batch_size, t_len, device=device, dtype=torch.bool)
                self.ignore_pixel_mask = None
                self.sample_weights = torch.ones(batch_size, device=device, dtype=torch.float32)

        all_finite = True
        with _scoped_sprint_sdpa_override(spec.use_sprint and spec.use_cudnn_fp8_sdpa):
            for sz in img_sizes:
                b_in = _SynthBatch(int(sz))
                times: list[float] = []
                c_after_warm = 0
                for it in range(warmup + timed):
                    ev0 = torch.cuda.Event(enable_timing=True)
                    ev1 = torch.cuda.Event(enable_timing=True)
                    if it >= warmup:
                        ev0.record()
                    opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        out = model(b_in.frames, b_in.prompt_mask, return_aux=True)
                        loss, _ = compute_arch_step_loss(
                            crit,
                            out,
                            b_in,
                            corr_aux_weight=0.10,
                            saliency_loss_weight=0.0,
                            pointrend_weight=spec.pointrend_weight,
                        )
                    loss.backward()
                    zclip.clip(raw_model.parameters())
                    if has_step_async:
                        opt.step_async()
                    else:
                        opt.step()
                    if it == warmup - 1:
                        torch.cuda.synchronize(device)
                        c_after_warm = dynamo_compile_count()
                    if it >= warmup:
                        ev1.record()
                        ev1.synchronize()
                        times.append(float(ev0.elapsed_time(ev1)))
                    if not math.isfinite(float(loss.detach().item())):
                        all_finite = False
                stage_ms[str(sz)] = round(statistics.median(times), 3)
                stage_recompiles[str(sz)] = int(dynamo_compile_count() - c_after_warm)

            c0_cd = dynamo_compile_count()
            if spec.sprint_dense_cooldown_frac > 0.0 and is_sprint_active(raw_model):
                b_dn = _SynthBatch(int(img_sizes[-1]))
                set_sprint_active(raw_model, False)
                dn_times: list[float] = []
                for it in range(5):
                    ev0 = torch.cuda.Event(enable_timing=True)
                    ev1 = torch.cuda.Event(enable_timing=True)
                    if it >= 2:
                        ev0.record()
                    opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        out = model(b_dn.frames, b_dn.prompt_mask, return_aux=True)
                        loss, _ = compute_arch_step_loss(
                            crit,
                            out,
                            b_dn,
                            corr_aux_weight=0.10,
                            saliency_loss_weight=0.0,
                            pointrend_weight=spec.pointrend_weight,
                        )
                    loss.backward()
                    zclip.clip(raw_model.parameters())
                    if has_step_async:
                        opt.step_async()
                    else:
                        opt.step()
                    if it >= 2:
                        ev1.record()
                        ev1.synchronize()
                        dn_times.append(float(ev0.elapsed_time(ev1)))
                    if not math.isfinite(float(loss.detach().item())):
                        all_finite = False
                stage_ms[f"{int(img_sizes[-1])}_dense"] = round(statistics.median(dn_times), 3)

            cooldown_recompiles = 0
            cooldown_info: dict[str, int] | None = None
            if check_cooldown_recompiles:
                b_cd = _SynthBatch(int(img_sizes[-1]))
                cooldown_info = set_cooldown_bf16(raw_model, enabled=False, optimizer=opt, flush_okls=True)
                if spec.use_cudnn_fp8_sdpa:
                    cooldown_info["cudnn_fp8_sdpa_toggled"] = int(set_cudnn_fp8_attn_enabled(raw_model, False))
                for _ in range(2):
                    opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        out = model(b_cd.frames, b_cd.prompt_mask, return_aux=True)
                        loss, _ = compute_arch_step_loss(
                            crit,
                            out,
                            b_cd,
                            corr_aux_weight=0.10,
                            saliency_loss_weight=0.0,
                            pointrend_weight=spec.pointrend_weight,
                        )
                    loss.backward()
                    zclip.clip(raw_model.parameters())
                    if has_step_async:
                        opt.step_async()
                    else:
                        opt.step()
                    if not math.isfinite(float(loss.detach().item())):
                        all_finite = False
                torch.cuda.synchronize(device)
                cooldown_recompiles = int(dynamo_compile_count() - c0_cd)

        cudnn_fp8_fwd_lens = sorted({(int(k[3]), int(k[4])) for k in _cudnn_fp8_mod._FWD_PLAN_CACHE})
        cudnn_fp8_bwd_lens = sorted({(int(k[3]), int(k[4])) for k in _cudnn_fp8_mod._BWD_PLAN_CACHE})
        cg_stats = get_trunk_cudagraph_stats(raw_model)
        peak_vram_gib = round(torch.cuda.max_memory_allocated(device) / (1024**3), 3)
        curr = spec.progres_cfg()
        blended_3st = _compute_blended_stage_ms(
            curr, stage_ms, sprint_dense_cooldown_frac=spec.sprint_dense_cooldown_frac
        )
        results[name] = {
            "compliance": bundle.compliance,
            "norm_counts": bundle.meta["norm_counts"],
            "fp8_conversion": bundle.fp8_conversion,
            "all_finite": bool(all_finite),
            "stage_median_ms": stage_ms,
            "blended_3stage_ms": blended_3st,
            "stage_steady_recompiles": stage_recompiles,
            "cooldown_recompiles": cooldown_recompiles,
            "cooldown_info": cooldown_info,
            "cudnn_fp8_fwd_plan_lens": cudnn_fp8_fwd_lens,
            "cudnn_fp8_bwd_plan_lens": cudnn_fp8_bwd_lens,
            "cudagraph_stats": {k: v for k, v in cg_stats.items() if k != "stage_keys"},
            "peak_vram_gib": peak_vram_gib,
        }
        _cleanup_graphs(raw_model, crit, clear_fp8_sdpa=spec.use_cudnn_fp8_sdpa)
        del bundle, model, raw_model, opt, crit, zclip
        torch.cuda.empty_cache()
        gc.collect()

    return results


def run_ultimate_iso_time_arm(
    spec_name: str,
    *,
    steps: int | None = None,
    budget_s: float | None = None,
    batch_size: int = 4,
    t_len: int = 8,
    seed: int = 42,
    train_manifest: str | Path = DEFAULT_TRAIN_MANIFEST,
    primary_val_manifest: str | Path = DEFAULT_PRIMARY_VAL_MANIFEST,
    custom_val_manifest: str | Path = DEFAULT_CUSTOM_VAL_MANIFEST,
    val_batch_size: int = 16,
    val_max_batches: int | None = None,
    augment: bool = True,
    use_cudagraph: bool = True,
    tmp_dir: str | Path = DEFAULT_ULTIMATE_TMP_DIR,
    skip_val: bool = False,
) -> dict[str, Any]:
    """Execute one Ultimate `S9` iso-time Dual-Val arm (zero checkpoints, clean `/dev/shm` cleanup)."""
    from second_opt.vos.train_vos import set_lr_scale

    if spec_name not in ULTIMATE_S9_SPECS:
        raise ValueError(f"Unknown arm {spec_name!r}. Choices: {sorted(ULTIMATE_S9_SPECS)}")
    if steps is None and budget_s is None:
        raise ValueError("Specify either --steps <N> or --budget-s <seconds>")

    spec = ULTIMATE_S9_SPECS[spec_name]
    tmp_path = _ensure_clean_shm_tmp(tmp_dir)
    device = torch.device("cuda")
    torch.cuda.empty_cache()
    gc.collect()

    calib_stage_ms: dict[str, float] | None = None
    blended_calib_ms: float | None = None
    if steps is not None:
        total_steps = int(steps)
    else:
        assert budget_s is not None
        curr = spec.progres_cfg()
        unique_sz = tuple(sorted({st.img_size for st in curr.stages}))
        pilot = run_ultimate_pilot_timing(
            (spec_name,),
            img_sizes=unique_sz,
            batch_size=int(batch_size),
            t_len=int(t_len),
            warmup=3,
            timed=5,
            use_cudagraph=use_cudagraph,
            check_cooldown_recompiles=False,
        )[spec_name]
        calib_stage_ms = pilot["stage_median_ms"]
        blended_calib_ms = _compute_blended_stage_ms(
            curr, calib_stage_ms, sprint_dense_cooldown_frac=spec.sprint_dense_cooldown_frac
        )
        assert blended_calib_ms is not None
        total_steps = max(20, int(math.floor((float(budget_s) * 1000.0) / max(1.0, blended_calib_ms))))

    torch.cuda.reset_peak_memory_stats(device)
    t_wall0 = time.perf_counter()

    bundle = build_ultimate_s9_stack(
        spec,
        total_steps=total_steps,
        batch_size=int(batch_size),
        t_len=int(t_len),
        device=device,
        seed=int(seed),
        use_cudagraph=use_cudagraph,
    )
    prefetcher = _build_train_prefetcher(
        train_manifest, batch_size=batch_size, device=device, seed=seed, augment=augment
    )

    model = bundle.model
    raw_model = bundle.raw_model
    criterion = bundle.criterion
    optimizer = bundle.optimizer
    zclip = bundle.zclip
    averagers = bundle.averagers
    sched = bundle.schedule
    curriculum = bundle.curriculum
    has_step_async = hasattr(optimizer, "step_async")

    sprint_dense_start = (
        total_steps - max(1, int(round(spec.sprint_dense_cooldown_frac * total_steps))) + 1
        if spec.sprint_dense_cooldown_frac > 0.0
        else total_steps + 1
    )
    bf16_cooldown_start = (
        total_steps - max(1, int(round(sched.fp8_cooldown_frac * total_steps))) + 1
        if sched.fp8_cooldown_frac > 0.0
        else total_steps + 1
    )
    in_sprint_dense_cooldown = False
    in_bf16_cooldown = False
    c_before_sprint_cd = 0
    c_before_bf16_cd = 0
    sprint_cooldown_recompiles = 0
    bf16_cooldown_recompiles = 0
    cooldown_info: dict[str, int] | None = None

    stage_step_ms: dict[int, list[float]] = {st.img_size: [] for st in curriculum.stages}
    stage_steady_recompiles: dict[int, int] = {st.img_size: 0 for st in curriculum.stages}
    stage_seen_steps: dict[int, int] = {st.img_size: 0 for st in curriculum.stages}
    stage_lock_compile: dict[int, int] = {}

    losses: list[float] = []
    model.train()
    torch.cuda.synchronize(device)
    t_train0 = time.perf_counter()

    try:
        with _scoped_sprint_sdpa_override(spec.use_sprint and spec.use_cudnn_fp8_sdpa):
            for step in range(1, total_steps + 1):
                progress = float(step - 1) / float(max(1, total_steps))
                lr_scale = compute_lr_scale(sched, step, total_steps)
                set_lr_scale(optimizer, lr_scale)

                sc = apply_annealed_loss_scalars(criterion, progress)
                aug_p = curriculum.stage_aug_params(
                    progress,
                    R6_STAR_BASE_AUG,
                    aug_cooldown_frac=sched.aug_cooldown_frac,
                    base_empty_max_logit_weight=0.30,
                )
                cur_sz = int(aug_p["img_size"])
                if hasattr(criterion, "set_empty_max_logit_weight"):
                    criterion.set_empty_max_logit_weight(float(aug_p["empty_max_logit_weight"]))
                if augment and hasattr(prefetcher, "set_aug_probs"):
                    prefetcher.set_aug_probs(
                        occ_aug_prob=float(aug_p["occ_aug_prob"]),
                        copy_paste_prob=float(aug_p["copy_paste_prob"]),
                        tiny_zoom_prob=float(aug_p["tiny_zoom_prob"]),
                        tiny_zoom_in_prob=float(aug_p["tiny_zoom_in_prob"]),
                        aniso_ar_prob=float(aug_p["aniso_ar_prob"]),
                        anchor_swap_prob=float(aug_p["anchor_swap_prob"]),
                        temporal_stride_prob=float(aug_p["temporal_stride_prob"]),
                        prompt_jitter_prob=float(aug_p["prompt_jitter_prob"]),
                        prompt_jitter_radius=int(aug_p["prompt_jitter_radius"]),
                        prompt_part_drop_prob=float(aug_p["prompt_part_drop_prob"]),
                    )

                # 20% SPRINT dense cooldown (sparse -> 100% dense, 0 Dynamo recompiles!)
                if (not in_sprint_dense_cooldown) and step >= sprint_dense_start and is_sprint_active(raw_model):
                    c_before_sprint_cd = dynamo_compile_count()
                    set_sprint_active(raw_model, False)
                    in_sprint_dense_cooldown = True

                # Step-90% BF16 cooldown (MXFP8 + NVFP4 + cuDNN FP8 SDPA -> 100% BF16 + OKLS refresh!)
                if (not in_bf16_cooldown) and step >= bf16_cooldown_start:
                    if in_sprint_dense_cooldown:
                        sprint_cooldown_recompiles = dynamo_compile_count() - c_before_sprint_cd
                    c_before_bf16_cd = dynamo_compile_count()
                    cooldown_info = set_cooldown_bf16(
                        raw_model, enabled=False, optimizer=optimizer, flush_okls=True
                    )
                    if spec.use_cudnn_fp8_sdpa:
                        cooldown_info["cudnn_fp8_sdpa_toggled"] = int(
                            set_cudnn_fp8_attn_enabled(raw_model, False)
                        )
                    in_bf16_cooldown = True

                batch = resize_batch_for_stage(prefetcher.next_batch(), cur_sz)

                ev0 = torch.cuda.Event(enable_timing=True)
                ev1 = torch.cuda.Event(enable_timing=True)
                ev0.record()

                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = model(batch.frames, batch.prompt_mask, return_aux=True)
                    loss, _ = compute_arch_step_loss(
                        criterion,
                        out,
                        batch,
                        corr_aux_weight=sc["corr_aux_weight"],
                        saliency_loss_weight=0.0,
                        pointrend_weight=spec.pointrend_weight,
                    )

                loss.backward()
                zclip.clip(raw_model.parameters())
                if has_step_async:
                    optimizer.step_async()
                else:
                    optimizer.step()
                averagers.update(step)

                ev1.record()
                ev1.synchronize()
                step_ms = float(ev0.elapsed_time(ev1))
                loss_f = float(loss.detach().item())
                if not math.isfinite(loss_f):
                    raise RuntimeError(f"Non-finite loss on {spec_name} at step {step} ({cur_sz}^2): {loss_f}")
                losses.append(loss_f)

                stage_seen_steps[cur_sz] += 1
                seen = stage_seen_steps[cur_sz]
                if seen == 2:
                    stage_lock_compile[cur_sz] = dynamo_compile_count()
                elif seen > 2:
                    if cur_sz in stage_lock_compile and not in_bf16_cooldown and not in_sprint_dense_cooldown:
                        stage_steady_recompiles[cur_sz] = max(
                            stage_steady_recompiles[cur_sz],
                            dynamo_compile_count() - stage_lock_compile[cur_sz],
                        )
                    if not in_bf16_cooldown and not in_sprint_dense_cooldown:
                        stage_step_ms[cur_sz].append(step_ms)

            if in_sprint_dense_cooldown and not in_bf16_cooldown:
                sprint_cooldown_recompiles = dynamo_compile_count() - c_before_sprint_cd
            if in_bf16_cooldown:
                bf16_cooldown_recompiles = dynamo_compile_count() - c_before_bf16_cd
    finally:
        prefetcher.close()

    torch.cuda.synchronize(device)
    train_wall_s = time.perf_counter() - t_train0
    peak_vram_gib = round(torch.cuda.max_memory_allocated(device) / (1024**3), 3)
    cg_stats = get_trunk_cudagraph_stats(raw_model)
    cudnn_fp8_fwd_lens = sorted({(int(k[3]), int(k[4])) for k in _cudnn_fp8_mod._FWD_PLAN_CACHE})
    cudnn_fp8_bwd_lens = sorted({(int(k[3]), int(k[4])) for k in _cudnn_fp8_mod._BWD_PLAN_CACHE})

    _cleanup_graphs(raw_model, criterion, clear_fp8_sdpa=spec.use_cudnn_fp8_sdpa)
    torch.cuda.empty_cache()

    dual_val_res: dict[str, Any] | None = None
    if not skip_val:
        dual_val_res = evaluate_full_dual_val(
            raw_model,
            criterion=criterion,
            averagers=averagers,
            primary_manifest=primary_val_manifest,
            custom_manifest=custom_val_manifest,
            val_batch_size=val_batch_size,
            max_batches=val_max_batches,
            device=device,
        )

    total_wall_s = time.perf_counter() - t_wall0
    if tmp_path.exists():
        shutil.rmtree(tmp_path, ignore_errors=True)

    return {
        "arm": spec_name,
        "arch_kind": spec.arch_kind,
        "description": spec.description,
        "schedule": spec.schedule_name,
        "progres": spec.progres_name,
        "sprint_dense_cooldown_frac": spec.sprint_dense_cooldown_frac,
        "use_fused_gn_gelu": spec.use_fused_gn_gelu,
        "use_fused_asymkv": spec.use_fused_asymkv,
        "asymkv_min_hw": spec.asymkv_min_hw if spec.use_fused_asymkv else None,
        "use_nvfp4_mlp": spec.use_nvfp4_mlp,
        "use_cudnn_fp8_sdpa": spec.use_cudnn_fp8_sdpa,
        "total_steps": total_steps,
        "budget_s": budget_s,
        "batch_size": batch_size,
        "t_len": t_len,
        "seed": seed,
        "use_cudagraph": use_cudagraph,
        "compliance": bundle.compliance,
        "norm_counts": bundle.meta["norm_counts"],
        "fp8_conversion": bundle.fp8_conversion,
        "geometry": bundle.geometry,
        "opt_hyperparams": bundle.opt_hyperparams,
        "stack_meta": {
            k: v for k, v in bundle.meta.items() if k not in ("trunk_cudagraph",)
        },
        "calib_stage_ms": calib_stage_ms,
        "blended_calib_ms": round(blended_calib_ms, 3) if blended_calib_ms is not None else None,
        "stage_median_ms": {
            str(sz): round(statistics.median(vals), 3) if vals else 0.0
            for sz, vals in stage_step_ms.items()
        },
        "stage_steps": {str(sz): int(c) for sz, c in stage_seen_steps.items()},
        "stage_steady_recompiles": {str(sz): int(c) for sz, c in stage_steady_recompiles.items()},
        "sprint_cooldown_recompiles": int(sprint_cooldown_recompiles),
        "bf16_cooldown_recompiles": int(bf16_cooldown_recompiles),
        "cooldown_info": cooldown_info,
        "cudnn_fp8_fwd_plan_lens": cudnn_fp8_fwd_lens,
        "cudnn_fp8_bwd_plan_lens": cudnn_fp8_bwd_lens,
        "cudagraph_stats": {k: v for k, v in cg_stats.items() if k != "stage_keys"},
        "train_wall_s": round(train_wall_s, 3),
        "total_wall_s": round(total_wall_s, 3),
        "peak_vram_gib": peak_vram_gib,
        "all_finite": True,
        "loss_step_1": round(losses[0], 6),
        "loss_last_10_mean": round(statistics.fmean(losses[-min(10, len(losses)) :]), 6),
        "tiny_object_JF": _extract_tiny_object_summary(dual_val_res),
        "dual_val": dual_val_res,
    }


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Ultimate Track 1+2 S9 Iso-Time Dual-Val Showdown")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--pilot-timing", action="store_true")
    p.add_argument(
        "--arms",
        type=str,
        default="ult1_s9_fused_asymkv_gn,ult2_s9_nvfp4_cudnn_fp8_sprint",
    )
    p.add_argument(
        "--arm",
        type=str,
        default="ult1_s9_fused_asymkv_gn",
        choices=sorted(ULTIMATE_S9_SPECS),
    )
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--budget-s", type=float, default=None)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--t-len", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--val-batch-size", type=int, default=16)
    p.add_argument("--val-max-batches", type=int, default=None)
    p.add_argument("--no-cudagraph", action="store_true")
    p.add_argument("--skip-val", action="store_true")
    p.add_argument("--out", type=str, default=None)
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.dry_run:
        rep = run_ultimate_dry_run_audit()
        txt = json.dumps(rep, indent=2)
        if args.out:
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out).write_text(txt + "\n")
        print(txt)
        return 0

    if args.pilot_timing:
        names = [s.strip() for s in args.arms.split(",") if s.strip()]
        rep = run_ultimate_pilot_timing(
            names,
            img_sizes=(256, 384, 512),
            batch_size=int(args.batch_size),
            t_len=int(args.t_len),
            use_cudagraph=(not args.no_cudagraph),
        )
        txt = json.dumps(rep, indent=2)
        if args.out:
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out).write_text(txt + "\n")
        print(txt)
        return 0

    res = run_ultimate_iso_time_arm(
        args.arm,
        steps=args.steps,
        budget_s=args.budget_s,
        batch_size=int(args.batch_size),
        t_len=int(args.t_len),
        seed=int(args.seed),
        val_batch_size=int(args.val_batch_size),
        val_max_batches=args.val_max_batches,
        use_cudagraph=(not args.no_cudagraph),
        skip_val=bool(args.skip_val),
    )
    txt = json.dumps(res, indent=2)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(txt + "\n")
    print(txt)
    return 0


__all__ = [
    "ULTIMATE_S9_SPECS",
    "UltimateS9Spec",
    "UltimateStackBundle",
    "build_ultimate_s9_stack",
    "run_ultimate_dry_run_audit",
    "run_ultimate_iso_time_arm",
    "run_ultimate_pilot_timing",
]

if __name__ == "__main__":
    raise SystemExit(main())
