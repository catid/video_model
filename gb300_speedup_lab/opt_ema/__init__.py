"""Workstream W6: Optimizer, ZeRO-1 Sync, Sharded Power-EMA, & Fused ZClip speedups."""

from gb300_speedup_lab.opt_ema.batched_sharded_ema import (
    ShardedPowerModelEMA,
    mock_all_gather_models_fp32,
)
from gb300_speedup_lab.opt_ema.dual_stream_cg_opt import (
    batched_cholesky_inv_refresh_static,
    clear_schur_workspace_cache,
    enable_canonical_cudagraph_muon,
    enable_dual_stream_composite,
    optimize_hybrid_optimizer_m3,
    patch_okls_fast_refresh,
    schur_chol_inv_static_ws,
)
from gb300_speedup_lab.opt_ema.fused_zclip import (
    FusedGPUZClip,
    attach_clip_scale_to_optimizer,
    okls_stack_grads_scaled,
)
from gb300_speedup_lab.opt_ema.opt_wave2 import (
    LateTailSWA,
    build_late_tail_swa,
    enable_dynamic_cg_aux_conv,
    enable_fast_cadamw,
    enable_fast_ns_muon,
    enable_fast_okls_wave2,
    optimize_hybrid_optimizer_wave2,
)
from gb300_speedup_lab.opt_ema.pipelined_bf16_allgather import (
    MockCollectiveAllGather,
    PipelinedAsyncSyncHandle,
    PipelinedHybridOptimizer,
    SplitPhaseShardingPlan,
    attach_fused_sendbuf_to_muon,
    attach_fused_sendbuf_to_okls,
)
from gb300_speedup_lab.opt_ema.unified_aux_conv_normuon import (
    UnifiedAuxConvNorMuonOptimizer,
    compute_superbucket_ns_flops,
    patch_hybrid_optimizer_unified_aux_conv,
    unify_normuon_param_groups,
)

__all__ = [
    "ShardedPowerModelEMA",
    "mock_all_gather_models_fp32",
    "FusedGPUZClip",
    "okls_stack_grads_scaled",
    "attach_clip_scale_to_optimizer",
    "UnifiedAuxConvNorMuonOptimizer",
    "compute_superbucket_ns_flops",
    "unify_normuon_param_groups",
    "patch_hybrid_optimizer_unified_aux_conv",
    "SplitPhaseShardingPlan",
    "PipelinedAsyncSyncHandle",
    "PipelinedHybridOptimizer",
    "MockCollectiveAllGather",
    "attach_fused_sendbuf_to_muon",
    "attach_fused_sendbuf_to_okls",
    "enable_canonical_cudagraph_muon",
    "enable_dual_stream_composite",
    "schur_chol_inv_static_ws",
    "batched_cholesky_inv_refresh_static",
    "clear_schur_workspace_cache",
    "patch_okls_fast_refresh",
    "optimize_hybrid_optimizer_m3",
    "enable_fast_ns_muon",
    "enable_dynamic_cg_aux_conv",
    "enable_fast_cadamw",
    "enable_fast_okls_wave2",
    "LateTailSWA",
    "build_late_tail_swa",
    "optimize_hybrid_optimizer_wave2",
]
