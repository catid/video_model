"""Track 2 Gen 8A Frontier: `L=12 D=1536` Readiness Audit & Dual-Val + Composed S2L+RZ+HMM + `T=16` Showdown."""

from gb300_frontier_archs.gen8a_frontier.gen8a_l12_runner import (
    G8A_L8_NAME,
    G8A_L12_NAME,
    GEN8A_ARM_SPECS,
    build_gen8a_s14_stack,
    resolve_gen8a_arm_name,
    run_gen8a_gpu_smoke,
    run_gen8a_iso_time,
    run_gen8a_readiness_audit,
)

__all__ = [
    "G8A_L8_NAME",
    "G8A_L12_NAME",
    "GEN8A_ARM_SPECS",
    "build_gen8a_s14_stack",
    "resolve_gen8a_arm_name",
    "run_gen8a_gpu_smoke",
    "run_gen8a_iso_time",
    "run_gen8a_readiness_audit",
]
