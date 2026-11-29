"""Track 1 Wave 6C Gen-7B Blackwell (`sm_103`) Accelerator Kernels (`gb300_speedup_lab/gen7b_kernels/`).

Provides 100% lossless pure-Triton 3.9 + zero-cat NHWC accelerators targeting `walnut`'s Gen-7B
flagship bottlenecks (`DeVOSDeformableSkip`, `DecoderIterCorr2Pass`, and `SobelS4PixelShuffle4x`),
preserving `100%` of original `nn.GroupNorm` modules (`0` `RMSNorm2D`) and `nn.Parameter` IDs.
"""

from __future__ import annotations

from gb300_speedup_lab.gen7b_kernels.ic2_devos_fast_wave6 import (
    IC2DeVOSWave6PatchReport,
    devos_deform_attn_pytorch,
    ic2_c2d_stats_warp_pytorch,
    patch_ic2_devos_fast_wave6,
    triton_devos_deform_attn,
    triton_ic2_c2d_stats_warp,
)

__all__ = [
    "IC2DeVOSWave6PatchReport",
    "devos_deform_attn_pytorch",
    "ic2_c2d_stats_warp_pytorch",
    "patch_ic2_devos_fast_wave6",
    "triton_devos_deform_attn",
    "triton_ic2_c2d_stats_warp",
]
