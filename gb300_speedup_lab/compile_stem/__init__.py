"""Track 1 Compile, Stem/Decoder, & W4 Architecture Speedups for GB300 (`sm_103`).

Strict read-only dependency on `second_opt` (`b300_400m_scratch/src`).
"""

from __future__ import annotations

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

__all__ = [
    "CompilableVOSLoss",
    "RegionalCompileReport",
    "SelfCalibratingStepBudget",
    "apply_regional_compile",
    "build_ddp_kwargs",
    "clean_calib_cache_key",
    "configure_dynamo_for_regional_compile",
    "estimate_ddp_bucket_plan",
    "eval_eager_guard",
    "make_compilable_vos_loss",
    "patch_channels_last_1x1",
    "recommended_ddp_bucket_cap_mb",
    "warmup_prefetcher_pre_barrier",
]
