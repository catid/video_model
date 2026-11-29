"""Track 1 FP8 / MXFP8 / NVFP4 Trunk & FA3D Acceleration Modules for NVIDIA GB300 (sm_103).

All modules live strictly inside `gb300_speedup_lab/fp8_trunk/` and import read-only
baselines from `second_opt` (`b300_400m_scratch/src`).
"""

from __future__ import annotations

from .cudnn_fp8_sdpa_probe import (
    STATIC_ASYM_KV_LS,
    clear_cudnn_fp8_sdpa_cache,
    cudnn_fp8_sdpa,
    get_cudnn_version,
    is_cudnn_fp8_sdpa_available,
    patch_fa3d_cudnn_fp8,
    probe_cudnn_fp8_sdpa_benchmarks,
    set_cudnn_fp8_attn_enabled,
    unpatch_fa3d_cudnn_fp8,
)
from .fa3d_fused_prep import (
    FusedPrepFlashAttention3D,
    fused_bhld_out_proj_mxfp8,
    mxfp8_quant_bhld_to_blc_v1,
    patch_fa3d_fused_prep,
    unpatch_fa3d_fused_prep,
    vos_fa3d_qkv_prep_v1,
)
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
from .nvfp4_fused_rmsnorm import (
    FusedNorm2NVFP4HybridBlock,
    fused_add_rmsnorm_nvfp4_quant,
    fused_add_rmsnorm_nvfp4_relu2_mlp,
    patch_trunk_fused_nvfp4_rmsnorm,
    unpatch_trunk_fused_nvfp4_rmsnorm,
)
from .nvfp4_mlp import (
    NVFP4ReLU2MLP,
    NVFP4_E2M1_MAX,
    NVFP4_MAX_PRODUCT,
    NVFP4_SCALE_E4M3_MAX,
    dequantize_nvfp4_reference,
    get_rht16_matrix,
    nvfp4_relu2_mlp,
    patch_vos_mlp_nvfp4,
    set_nvfp4_enabled,
    unpatch_vos_mlp_nvfp4,
)
from .triton_fp8_fa_sm103 import (
    STATIC_TRAIN_LS,
    patch_fa3d_triton_fp8,
    triton_fp8_fa_sm103,
    unpatch_fa3d_triton_fp8,
)

__all__ = [
    "FusedNorm2NVFP4HybridBlock",
    "FusedPrepFlashAttention3D",
    "FusedReLU2MXFP8MLP",
    "FusedRMSNormMXFP8HybridBlock",
    "NVFP4ReLU2MLP",
    "NVFP4_E2M1_MAX",
    "NVFP4_MAX_PRODUCT",
    "NVFP4_SCALE_E4M3_MAX",
    "STATIC_ASYM_KV_LS",
    "STATIC_TRAIN_LS",
    "clear_cudnn_fp8_sdpa_cache",
    "cudnn_fp8_sdpa",
    "dequantize_nvfp4_reference",
    "fused_add_rmsnorm_mxfp8_quant",
    "fused_add_rmsnorm_nvfp4_quant",
    "fused_add_rmsnorm_nvfp4_relu2_mlp",
    "fused_bhld_out_proj_mxfp8",
    "fused_relu2_mxfp8_mlp",
    "fused_rmsnorm_mxfp8_quant",
    "fused_rmsnorm_shared_qkv_mxfp8",
    "get_cudnn_version",
    "get_rht16_matrix",
    "is_cudnn_fp8_sdpa_available",
    "mxfp8_quant_bhld_to_blc_v1",
    "mxfp8_relu2_bwd_quant",
    "mxfp8_relu2_fwd_quant",
    "nvfp4_relu2_mlp",
    "patch_fa3d_cudnn_fp8",
    "patch_fa3d_fused_prep",
    "patch_fa3d_triton_fp8",
    "patch_trunk_fused_nvfp4_rmsnorm",
    "patch_trunk_fused_rmsnorm_mxfp8",
    "patch_vos_mlp_fused_relu2",
    "patch_vos_mlp_nvfp4",
    "probe_cudnn_fp8_sdpa_benchmarks",
    "rmsnorm_bwd_multi",
    "set_cudnn_fp8_attn_enabled",
    "set_nvfp4_enabled",
    "triton_fp8_fa_sm103",
    "unpatch_fa3d_cudnn_fp8",
    "unpatch_fa3d_fused_prep",
    "unpatch_fa3d_triton_fp8",
    "unpatch_trunk_fused_nvfp4_rmsnorm",
    "unpatch_trunk_fused_rmsnorm_mxfp8",
    "unpatch_vos_mlp_fused_relu2",
    "unpatch_vos_mlp_nvfp4",
    "vos_fa3d_qkv_prep_v1",
]
