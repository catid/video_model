"""Track 1 FP8 / MXFP8 / NVFP4 Trunk & FA3D Acceleration Modules for NVIDIA GB300 (sm_103).

All modules live strictly inside `gb300_speedup_lab/fp8_trunk/` and import read-only
baselines from `second_opt` (`b300_400m_scratch/src`).
"""

from __future__ import annotations

from .fused_relu2_mxfp8 import (
    FusedReLU2MXFP8MLP,
    fused_relu2_mxfp8_mlp,
    mxfp8_relu2_bwd_quant,
    mxfp8_relu2_fwd_quant,
    patch_vos_mlp_fused_relu2,
    unpatch_vos_mlp_fused_relu2,
)
from .fused_rmsnorm_qkv_mxfp8 import (
    FusedRMSNormMXFP8HybridBlock,
    fused_add_rmsnorm_mxfp8_quant,
    fused_rmsnorm_mxfp8_quant,
    fused_rmsnorm_shared_qkv_mxfp8,
    patch_trunk_fused_rmsnorm_mxfp8,
    rmsnorm_bwd_multi,
    unpatch_trunk_fused_rmsnorm_mxfp8,
)

__all__ = [
    "FusedReLU2MXFP8MLP",
    "FusedRMSNormMXFP8HybridBlock",
    "fused_add_rmsnorm_mxfp8_quant",
    "fused_relu2_mxfp8_mlp",
    "fused_rmsnorm_mxfp8_quant",
    "fused_rmsnorm_shared_qkv_mxfp8",
    "mxfp8_relu2_bwd_quant",
    "mxfp8_relu2_fwd_quant",
    "patch_trunk_fused_rmsnorm_mxfp8",
    "patch_vos_mlp_fused_relu2",
    "rmsnorm_bwd_multi",
    "unpatch_trunk_fused_rmsnorm_mxfp8",
    "unpatch_vos_mlp_fused_relu2",
]
