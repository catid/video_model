"""Track 1 Compile, Stem/Decoder, & W4 Architecture Speedups for GB300 (`sm_103`).

Strict read-only dependency on `second_opt` (`b300_400m_scratch/src`).
"""

from __future__ import annotations

from gb300_speedup_lab.compile_stem.arch_speedups import (
    PATTERN_1H5G2A,
    PATTERN_2H4G2A,
    AsymKVFlashAttention3D,
    LeanS4BoundaryStem,
    SobelS4PixelShuffle4x,
    build_corrgdn2_1h5g2a,
    build_corrgdn2_2h4g2a,
    build_tier1_fast_corrgdn2,
    build_tier2_fast_corrgdn2,
    check_zero1_sharding_parity,
    patch_asymkv_fa3d,
    patch_sobel_s4_pixelshuffle4x,
    register_arch_speedup_presets,
)
from gb300_speedup_lab.compile_stem.ddp_calib_helpers import (
    SelfCalibratingStepBudget,
    build_ddp_kwargs,
    clean_calib_cache_key,
    estimate_ddp_bucket_plan,
    recommended_ddp_bucket_cap_mb,
    warmup_prefetcher_pre_barrier,
)
from gb300_speedup_lab.compile_stem.regional_compile import (
    CompilableVOSLoss,
    RegionalCompileReport,
    apply_regional_compile,
    configure_dynamo_for_regional_compile,
    eval_eager_guard,
    make_compilable_vos_loss,
    patch_channels_last_1x1,
)
from gb300_speedup_lab.compile_stem.rmsnorm2d_stem_decoder import (
    ConvNeXtBlock2DRMS,
    ConvRMSAct,
    RMSNorm2D,
    RMSNorm2DPatchReport,
    patch_flat_register_concat,
    patch_rmsnorm2d_stem_decoder,
)

__all__ = [
    "AsymKVFlashAttention3D",
    "CompilableVOSLoss",
    "ConvNeXtBlock2DRMS",
    "ConvRMSAct",
    "LeanS4BoundaryStem",
    "PATTERN_1H5G2A",
    "PATTERN_2H4G2A",
    "RMSNorm2D",
    "RMSNorm2DPatchReport",
    "RegionalCompileReport",
    "SelfCalibratingStepBudget",
    "SobelS4PixelShuffle4x",
    "apply_regional_compile",
    "build_corrgdn2_1h5g2a",
    "build_corrgdn2_2h4g2a",
    "build_ddp_kwargs",
    "build_tier1_fast_corrgdn2",
    "build_tier2_fast_corrgdn2",
    "check_zero1_sharding_parity",
    "clean_calib_cache_key",
    "configure_dynamo_for_regional_compile",
    "estimate_ddp_bucket_plan",
    "eval_eager_guard",
    "make_compilable_vos_loss",
    "patch_asymkv_fa3d",
    "patch_channels_last_1x1",
    "patch_flat_register_concat",
    "patch_rmsnorm2d_stem_decoder",
    "patch_sobel_s4_pixelshuffle4x",
    "recommended_ddp_bucket_cap_mb",
    "register_arch_speedup_presets",
    "warmup_prefetcher_pre_barrier",
]
