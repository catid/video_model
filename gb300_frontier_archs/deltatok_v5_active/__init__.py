"""Track 2 Workstream 2 — `DeltaTok-v5-Active` (`deltatok_v5_active_2048_l8`) & `SPRINT-VOS` Iso-Time Lab."""

from gb300_frontier_archs.deltatok_v5_active.deltatok_cudagraph import (
    clear_deltatok_graphs,
    get_deltatok_cudagraph_stats,
    is_deltatok_cudagraph_enabled,
    patch_deltatok_cudagraph,
    set_deltatok_cudagraph_enabled,
)
from gb300_frontier_archs.deltatok_v5_active.iso_comparison import (
    ARCH_COMPARISON_SPECS,
    ArchComparisonSpec,
    ArchStackBundle,
    build_arch_stack,
    compute_arch_step_loss,
    run_dry_run_arch_audit,
    run_iso_time_arch_arm,
    run_pilot_timing_benchmark,
)
from gb300_frontier_archs.deltatok_v5_active.model import (
    DELTATOK_V5_ACTIVE_PATTERN,
    DELTATOK_V5_ACTIVE_PRESET,
    DeltaTokV5ActiveModel,
    build_deltatok_v5_active_2048_l8,
    build_deltatok_v5_active_debug,
    verify_deltatok_mxfp8_geometry,
)
from gb300_frontier_archs.deltatok_v5_active.saliency_active import (
    ActiveTokenSelector,
    assemble_joint_frame_rope,
    build_aligned_multiscale_rope_cos_sin,
    compute_k_act,
    compute_k_bg,
    compute_saliency_loss,
    gather_active_tokens,
    scatter_active_to_hi,
)
from gb300_frontier_archs.deltatok_v5_active.sprint_champion_showdown import (
    CHAMPION_SHOWDOWN_SPECS,
    build_champion_stack,
    run_champion_dry_run_audit,
    run_champion_iso_time_arm,
    run_champion_pilot_timing,
)

__all__ = [
    "ARCH_COMPARISON_SPECS",
    "ActiveTokenSelector",
    "ArchComparisonSpec",
    "ArchStackBundle",
    "CHAMPION_SHOWDOWN_SPECS",
    "DELTATOK_V5_ACTIVE_PATTERN",
    "DELTATOK_V5_ACTIVE_PRESET",
    "DeltaTokV5ActiveModel",
    "assemble_joint_frame_rope",
    "build_aligned_multiscale_rope_cos_sin",
    "build_arch_stack",
    "build_champion_stack",
    "build_deltatok_v5_active_2048_l8",
    "build_deltatok_v5_active_debug",
    "clear_deltatok_graphs",
    "compute_arch_step_loss",
    "compute_k_act",
    "compute_k_bg",
    "compute_saliency_loss",
    "gather_active_tokens",
    "get_deltatok_cudagraph_stats",
    "is_deltatok_cudagraph_enabled",
    "patch_deltatok_cudagraph",
    "run_champion_dry_run_audit",
    "run_champion_iso_time_arm",
    "run_champion_pilot_timing",
    "run_dry_run_arch_audit",
    "run_iso_time_arch_arm",
    "run_pilot_timing_benchmark",
    "scatter_active_to_hi",
    "set_deltatok_cudagraph_enabled",
    "verify_deltatok_mxfp8_geometry",
]
