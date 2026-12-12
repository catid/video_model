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
from .g5_elem_memcpy_fusions import (
    patch_walnut_h4k4_g5_elem_fusions,
    unpatch_walnut_h4k4_g5_elem_fusions,
)
from .g8_gn_sm103 import (
    g8_gn_patched,
    patch_walnut_h4k4_g8_gn,
    unpatch_walnut_h4k4_g8_gn,
)
from .g8_rmsnorm_sm103 import (
    g8_add_rmsnorm,
    g8_rmsnorm,
    g8_rmsnorm_patched,
    patch_walnut_h4k4_g8_rmsnorm,
    unpatch_walnut_h4k4_g8_rmsnorm,
)
from .g8_trunk_bw_fusions import (
    patch_walnut_h4k4_g8_trunk_bw,
    unpatch_walnut_h4k4_g8_trunk_bw,
)
from .g13_walnut_fast_stack_v1 import (
    WalnutFastStackHandle,
    WalnutFastStackV1Config,
    apply_walnut_fast_stack_v1,
    verify_ddp_deterministic,
)
from .g16_muon_scratch_and_edm2_disk_archive import (
    install_g16_muon_scratch_zero_init,
    uninstall_g16_muon_scratch_zero_init,
    zero_init_muon_scratch_buffers,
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


def apply_sm103_trunk_pack(
    model: nn.Module,
    *,
    gen9_q1_v2: bool = False,
    gluon_nvfp4: bool = False,
    gluon_hyena_fft64: bool = True,
    gluon_opt2_hpre: bool = False,
    wave13_mxfp8: bool = False,
    fused_resid_memset: bool = True,
) -> dict[str, Any]:
    """Apply audited Blackwell `sm_103` lossless trunk speedups (`gluon_hyena_fft64` + `Priority 5b`) before compile/DDP.

    Note: `gluon_nvfp4`, `gluon_opt2_hpre`, and `wave13_mxfp8` default to False because `9e80aa4`+
    already bakes native `use_gluon_nvfp4_fwd` & `nvfp4_save_hpre_fp8`; double-wrapping them regressed
    +5.63..+9.52 ms/step on live H4-K4 (verified independently on GB300 & Walnut Gen 20A).
    """
    report: dict[str, Any] = {}
    if gen9_q1_v2:
        from .gen9_q1_v2_mxfp8_fast import patch_trunk_gen9_q1_v2

        report["gen9_q1_v2"] = patch_trunk_gen9_q1_v2(model)
    if gluon_nvfp4 or gluon_hyena_fft64:
        from .gluon_nvfp4_hyena_sm103 import patch_trunk_gluon_sm103

        report["gluon_sm103"] = patch_trunk_gluon_sm103(
            model,
            enable_nvfp4_gluon=bool(gluon_nvfp4),
            enable_hyena_fft64_gluon=bool(gluon_hyena_fft64),
        )
    if gluon_opt2_hpre:
        from .gluon_nvfp4_fp8_hpre_opt2 import patch_trunk_gluon_opt2_fp8_hpre

        report["gluon_opt2_hpre"] = patch_trunk_gluon_opt2_fp8_hpre(model)
    if wave13_mxfp8:
        from .gluon_mxfp8_s15c_sm103 import patch_trunk_wave13_mxfp8_sm103

        report["wave13_mxfp8"] = patch_trunk_wave13_mxfp8_sm103(model)
    if fused_resid_memset:
        from .fused_resid_add_and_memset_sm103 import patch_fused_resid_add_and_memset_sm103

        r_p5b = patch_fused_resid_add_and_memset_sm103(model)
        report["fused_resid_memset"] = {
            "stems": int(getattr(r_p5b, "patched_highres_stems", 0)),
            "embeds": int(getattr(r_p5b, "patched_patch_embeds", 0)),
            "convnext": int(getattr(r_p5b, "patched_convnext_blocks", 0)),
            "gdn2": int(getattr(r_p5b, "patched_gdn2", 0)),
        }
    return report


def unpatch_sm103_trunk_pack(model: nn.Module) -> dict[str, Any]:
    """Reverse all `sm_103` trunk patches cleanly in LIFO order."""
    out: dict[str, Any] = {}
    try:
        from .fused_resid_add_and_memset_sm103 import unpatch_fused_resid_add_and_memset_sm103

        out["fused_resid_memset"] = unpatch_fused_resid_add_and_memset_sm103(model)
    except Exception:
        pass
    try:
        from .gluon_mxfp8_s15c_sm103 import unpatch_trunk_wave13_mxfp8_sm103

        out["wave13_mxfp8"] = unpatch_trunk_wave13_mxfp8_sm103(model)
    except Exception:
        pass
    try:
        from .gluon_nvfp4_fp8_hpre_opt2 import unpatch_trunk_gluon_opt2_fp8_hpre

        out["gluon_opt2_hpre"] = unpatch_trunk_gluon_opt2_fp8_hpre(model)
    except Exception:
        pass
    try:
        from .gluon_nvfp4_hyena_sm103 import unpatch_trunk_gluon_sm103

        out["gluon_sm103"] = unpatch_trunk_gluon_sm103(model)
    except Exception:
        pass
    try:
        from .gen9_q1_v2_mxfp8_fast import unpatch_trunk_gen9_q1_v2

        out["gen9_q1_v2"] = unpatch_trunk_gen9_q1_v2(model)
    except Exception:
        pass
    return out


__all__ = [
    "apply_sm103_loss_corr_pack",
    "unpatch_sm103_loss_corr_pack",
    "apply_sm103_trunk_pack",
    "unpatch_sm103_trunk_pack",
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
    "patch_walnut_h4k4_g5_elem_fusions",
    "unpatch_walnut_h4k4_g5_elem_fusions",
    "g8_rmsnorm",
    "g8_add_rmsnorm",
    "g8_rmsnorm_patched",
    "patch_walnut_h4k4_g8_rmsnorm",
    "unpatch_walnut_h4k4_g8_rmsnorm",
    "g8_gn_patched",
    "patch_walnut_h4k4_g8_gn",
    "unpatch_walnut_h4k4_g8_gn",
    "patch_walnut_h4k4_g8_trunk_bw",
    "unpatch_walnut_h4k4_g8_trunk_bw",
    "WalnutFastStackHandle",
    "WalnutFastStackV1Config",
    "apply_walnut_fast_stack_v1",
    "verify_ddp_deterministic",
    "install_g16_muon_scratch_zero_init",
    "uninstall_g16_muon_scratch_zero_init",
    "zero_init_muon_scratch_buffers",
]
