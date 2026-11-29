"""Grand `600s` (`walnut`-Horizon!) 5-Arm Flagship Showdown (`#257`).

Evaluates the top 5 Track 1+2 Gen-7 champions side-by-side at full `600s` iso-time
(`~3,800–4,900` steps) on BOTH full `1,883`-track `T=8` Dual-Val AND `598`-clip native
`T=16` Long-Horizon Stress Eval with original `GroupNorm` 100% intact (`0` `RMSNorm2D`),
`0` eval leakage, `1.0000x` 8-GPU ZeRO-1, and `0` checkpoints on `/home`.
"""

from gb300_frontier_archs.flagship_600s.run_flagship_600s import (
    FLAGSHIP_600S_ARMS,
    FlagshipArmSpec,
    build_flagship_summary,
    render_flagship_report_md,
    run_flagship_arm,
    run_flagship_dry_run_audit,
)

__all__ = [
    "FLAGSHIP_600S_ARMS",
    "FlagshipArmSpec",
    "build_flagship_summary",
    "render_flagship_report_md",
    "run_flagship_arm",
    "run_flagship_dry_run_audit",
]
