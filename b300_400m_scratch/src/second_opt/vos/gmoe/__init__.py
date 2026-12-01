"""Blackwell `sm_103` Grouped MoE (GMoE-G4) kernels and `VideoGroupedMoE` layers for `second_opt`.

All Triton/Gluon custom ops are registered exclusively under the ``second_opt::gmoe_*`` namespace
with public ``Library("second_opt", "IMPL")`` FP64-preserving ``AutocastCUDA`` dispatch.
Note: ``gluon_tcgen05_moe`` is strictly opt-in and lazily imported only when explicitly requested.
"""

from .expert_ops import ACTS, expert_ffn, expert_relu2, expert_swiglu
from .fused_router_sort import (
    fused_counting_sort_route_meta,
    fused_gmoe_fs_route,
    fused_grouped_topk_route,
    fused_topk_route,
    gather_active_expert_weights,
    select_topk,
)
from .layers import (
    G12_PRESETS,
    GMoEAuxAccumulator,
    GMoEConfig,
    RoutedExperts,
    SwiGLUMLP,
    VideoGroupedMoE,
    VideoGroupedMoEConfig,
    accumulate_gmoe_packed_counts,
    alloc_gmoe_packed_counts,
    build_video_gmoe,
    collect_and_clear_gmoe_aux_loss,
    collect_gmoe_layers,
    compute_gmoe_telemetry,
    get_active_gmoe_aux_accumulator,
    gmoe_aux_z_loss_scope,
    pop_gmoe_aux_z_loss,
    update_gmoe_biases_from_packed_counts,
    update_route_biases,
    zero_gmoe_step_counts,
)
from .reference import expert_ffn_reference
from .routing import (
    expert_counts,
    grouped_topk_route,
    load_balance_aux_loss,
    router_z_loss,
    router_z_loss_from_lse,
    topk_route,
    update_lossfree_bias,
    update_lossfree_bias_prop,
    update_lossfree_bias_prop_idzero,
)

__all__ = [
    "ACTS",
    "G12_PRESETS",
    "GMoEAuxAccumulator",
    "GMoEConfig",
    "RoutedExperts",
    "SwiGLUMLP",
    "VideoGroupedMoE",
    "VideoGroupedMoEConfig",
    "accumulate_gmoe_packed_counts",
    "alloc_gmoe_packed_counts",
    "build_video_gmoe",
    "collect_and_clear_gmoe_aux_loss",
    "collect_gmoe_layers",
    "compute_gmoe_telemetry",
    "expert_counts",
    "expert_ffn",
    "expert_ffn_reference",
    "expert_relu2",
    "expert_swiglu",
    "fused_counting_sort_route_meta",
    "fused_gmoe_fs_route",
    "fused_grouped_topk_route",
    "fused_topk_route",
    "gather_active_expert_weights",
    "get_active_gmoe_aux_accumulator",
    "gmoe_aux_z_loss_scope",
    "grouped_topk_route",
    "load_balance_aux_loss",
    "pop_gmoe_aux_z_loss",
    "router_z_loss",
    "router_z_loss_from_lse",
    "select_topk",
    "topk_route",
    "update_gmoe_biases_from_packed_counts",
    "update_lossfree_bias",
    "update_lossfree_bias_prop",
    "update_lossfree_bias_prop_idzero",
    "update_route_biases",
    "zero_gmoe_step_counts",
]
