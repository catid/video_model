"""Attention Latent Feedback (ALF, arXiv:2611.31154) for 128M Walnut-aligned SlimB+IC2 VOS on GB300 (sm_103).

Self-contained under `gb300_speedup_lab/alf_128m/` with zero edits to `b300_400m_scratch/` or `hyena_attn_128m/`.
"""

from __future__ import annotations

from .alf_module import (
    ALFConfig,
    AttentionLatentFeedback,
    SLIMB_IC2_128M_BASE_PRESET,
    build_slimb_ic2_128m,
    compute_alf_losses,
    patch_corrgdn2_with_alf,
    unpatch_corrgdn2_with_alf,
)

__all__ = [
    "ALFConfig",
    "AttentionLatentFeedback",
    "SLIMB_IC2_128M_BASE_PRESET",
    "build_slimb_ic2_128m",
    "compute_alf_losses",
    "patch_corrgdn2_with_alf",
    "unpatch_corrgdn2_with_alf",
]
