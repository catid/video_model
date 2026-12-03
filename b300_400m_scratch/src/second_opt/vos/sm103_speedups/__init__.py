"""Audited Blackwell (`sm_103`) lossless `loss_corr` speedup pack for `second_opt.vos`.

Integrates five dual/triple-audited, zero-spill, zero-accuracy-drift `sm_103` accelerators:
  1. `stem_tma_dw3x3_gn_sm103` (`e72177e` + `3cacd53`): cuDNN `DW3x3+GN` + wide-C NHWC `beta=1 addmm` PW-MLP.
  2. `convnext_pw_mlp_resid_sm103` (`fcce0d2`): persistent `tcgen05` (`BM=64`) ConvNeXt PW-MLP + residual (`C <= 64`).
  3. `hyena_tc_fft64_shortconv_sm103` (`fdb0f49`): frame-batched Toeplitz-GEMM HyenaND 2D spatial conv (`0 MiB` extra bwd cache).
  4. `ic2_fused_proto_margin_sm103` (`6b20189`): fused `DecoderIterCorr2Pass` (`fast_v2=True`) prototype pool + cosine margin.
  5. `acv_q2_sm103` (`8186dce`): `sm_103a` `tcgen05-bmm` `AllPairsAnchorCostVolumeV2` (`0/0 B` spills).

All five preserve `nn.Parameter` identities, `state_dict()` keys, `nn.GroupNorm` modules, and compose cleanly before
`apply_regional_compile(..., fullgraph=True)` and `DDP(static_graph=True)`.
"""

from __future__ import annotations

from typing import Any

import torch.nn as nn

from .acv_q2_sm103 import patch_acv_q2_sm103, unpatch_acv_q2_sm103
from .convnext_pw_mlp_resid_sm103 import (
    patch_convnext_pw_mlp_resid_sm103,
    unpatch_convnext_pw_mlp_resid_sm103,
)
from .hyena_nvsubq_sm103 import (
    clamp_with_inward_grad,
    has_owned_fft2d_ops,
    has_subq_ops,
    is_nvsubq_enabled,
    load_owned_fft2d_kernels,
    load_subq_ops_kernels,
    set_nvsubq_enabled,
)
from .hyena_tc_fft64_shortconv_sm103 import (
    patch_hyena_toeplitz_fftconv,
    unpatch_hyena_toeplitz_fftconv,
)
from .ic2_fused_proto_margin_sm103 import (
    patch_ic2_fused_proto_margin,
    unpatch_ic2_fused_proto_margin,
)
from .stem_tma_dw3x3_gn_sm103 import patch_stem_dw3x3_gn, unpatch_stem_dw3x3_gn


def apply_sm103_loss_corr_pack(
    model: nn.Module,
    *,
    stem_dw3x3: bool = True,
    convnext_pw: bool = True,
    hyena_toeplitz: bool = True,
    ic2_proto: bool = True,
    acv_q2: bool = True,
) -> dict[str, Any]:
    """Apply the audited Blackwell `sm_103` lossless `loss_corr` speedup pack to `model` and module hooks."""
    report: dict[str, Any] = {}
    if stem_dw3x3:
        r = patch_stem_dw3x3_gn(model)
        report["stem_dw3x3_gn"] = {
            "patched": int(r.patched_convnext),
            "already": int(r.skipped_already_patched),
            "foreign": int(r.skipped_foreign_forward),
        }
    if convnext_pw:
        report["convnext_pw_mlp_resid"] = bool(patch_convnext_pw_mlp_resid_sm103(include_gen9=False))
    if hyena_toeplitz:
        report["hyena_toeplitz"] = bool(patch_hyena_toeplitz_fftconv())
    if ic2_proto:
        r = patch_ic2_fused_proto_margin(model)
        report["ic2_proto_margin"] = {
            "patched": int(r.patched),
            "rewrapped": int(r.rewrapped),
            "already": int(r.skipped_already_patched),
            "not_fast_v2": int(r.skipped_not_fast_v2),
        }
    if acv_q2:
        report["acv_q2"] = bool(patch_acv_q2_sm103())
    return report


def unpatch_sm103_loss_corr_pack(model: nn.Module) -> dict[str, Any]:
    """Reverse all five `sm_103` `loss_corr` patches cleanly."""
    return {
        "acv_q2": bool(unpatch_acv_q2_sm103()),
        "ic2_proto_margin": int(unpatch_ic2_fused_proto_margin(model)),
        "hyena_toeplitz": bool(unpatch_hyena_toeplitz_fftconv()),
        "convnext_pw_mlp_resid": bool(unpatch_convnext_pw_mlp_resid_sm103()),
        "stem_dw3x3_gn": int(unpatch_stem_dw3x3_gn(model)),
    }


__all__ = [
    "apply_sm103_loss_corr_pack",
    "unpatch_sm103_loss_corr_pack",
    "clamp_with_inward_grad",
    "has_owned_fft2d_ops",
    "has_subq_ops",
    "is_nvsubq_enabled",
    "load_owned_fft2d_kernels",
    "load_subq_ops_kernels",
    "set_nvsubq_enabled",
    "patch_acv_q2_sm103",
    "unpatch_acv_q2_sm103",
    "patch_convnext_pw_mlp_resid_sm103",
    "unpatch_convnext_pw_mlp_resid_sm103",
    "patch_hyena_toeplitz_fftconv",
    "unpatch_hyena_toeplitz_fftconv",
    "patch_ic2_fused_proto_margin",
    "unpatch_ic2_fused_proto_margin",
    "patch_stem_dw3x3_gn",
    "unpatch_stem_dw3x3_gn",
]
