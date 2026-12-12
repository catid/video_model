"""Fused IC2 prototype-pool + cosine-margin (`sem_s8 -> phi_bhwc, proto_aff_6`) for `DecoderIterCorr2Pass` (sm_103).

Scope (upstream `b300_400m_scratch/src/second_opt/vos/models.py::DecoderIterCorr2Pass.forward`, `fast_v2=True`,
`s=8` grid = `64x64` at `512^2`): everything from `sem_s8` to `proto_aff_6`:

  * BF16/FP16 NHWC `F.rms_norm(eps=1e-12/c) * c^-0.5` (CUDA + half autocast) or FP32 `F.normalize(dim=C)` (else),
  * frame-0 fg/bg prototype `bmm` + `F.normalize` (+ `has_fg0/has_bg0`),
  * dynamic `w_fg = p1*(1-u1)*occ`, `w_bg = clamp(maxpool9x9(p1)-p1, 0, 1)*(1-u1)` over `t>=1` + `bmm` +
    `F.normalize` + `has_*_dyn` fallbacks to the frame-0 prototypes,
  * the 4-prototype `sims` `bmm` + `torch.where` masks -> 6-channel `proto_aff_6`.

Kernels (all deterministic, zero atomics, fixed-order partial reductions):
  fwd: `_ic2pm_pool_fwd_kernel` (norm -> `phi` store + per-chunk proto partial sums, 9x9 dilation in-register)
       `_ic2pm_finalize_fwd_kernel` (per-batch partial reduce -> normalized prototypes + flags)
       `_ic2pm_aff_fwd_kernel` (4 dots + masks -> `proto_aff_6`; no `sims4`/`where`/`cat` HBM temporaries)
  bwd: `_ic2pm_gpool_bwd_kernel` (`G_k = sum_p g_k[p] phi[p]` partials)
       `_ic2pm_finalize_bwd_kernel` (fallback routing + `F.normalize` backward -> `dS_k`)
       `_ic2pm_dsem_bwd_kernel` (`dphi = dphi_in + sum_k g_k e_k + w*dS` + norm backward -> `dsem`)

Gradients flow only through `sem_s8 -> phi` (`p1`/`u1`/`occ`/prompt masks are detached upstream).

Upstream revisions (auto-detected from the live `DecoderIterCorr2Pass.forward` source, `ic2_upstream_variant()`):
  * `b6a1e0c` (`[AMP-P1-3]`, current origin/main): only `phi` is half (`rms_norm` output rounded, `* c^-0.5`
    re-rounded); prototypes, weights, sums, sims and diffs are FP32 (autocast disabled); one final cast of
    `proto_aff_6` to the compute dtype. The fused kernels use exact FP32 (upstream runs these `bmm`s in TF32 when
    `allow_tf32=True`, i.e. the fused path is at least as accurate).
  * `bb0530a`: half rounding emulated at every upstream materialization point: masks/weights rounded to half for
    the `bmm`s while denominators stay FP32, `bmm` outputs (`proto*_sum`, `sims`) rounded to half, `proto_mat`
    rounded to half, `sim_diff` = half(half - half).

Drop-in: `patch_ic2_fused_proto_margin(model)` wraps every `fast_v2=True` `DecoderIterCorr2Pass` instance
outermost (stores the previous bound `forward` in `_orig_ic2pm_forward`). Composition (zero call-site edits):
  * Gen 9 `_g9_iter_corr_2pass_forward` delegates `fast_v2=True` to its saved forward -> any order works.
  * wave-6 `_wave6_iter_corr_2pass_forward` delegates `fast_v2=True` to the *class* forward (`type(self).forward`),
    so a wave-6 patch applied after this one would bypass it. Apply wave-6 first, or simply call
    `patch_ic2_fused_proto_margin(model)` again: it detects the bypassing wave-6 wrapper and re-wraps outermost
    (`IC2FusedProtoMarginPatchReport.rewrapped`).
"""

from __future__ import annotations

import contextlib
import inspect
import os
import types
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False


_NORM_EPS = 1e-6  # F.normalize eps (prototypes + FP32 phi path)
_DEN_EPS = 1e-4  # clamp_min on prototype denominators
_HAS0_THR = 0.5  # has_fg0 / has_bg0 threshold on mask sums
_HASDYN_THR = 1e-3  # has_fg_dyn / has_bg_dyn threshold on weight sums
_NW_TILE = int(os.environ.get("IC2PM_NUM_WARPS", "4"))  # warps for the [BP, BC] tile kernels
_W_BLOCK = 512  # pixels per program in the 1-D weights (9x9 dilation) kernel
_FIN_RB = 64  # partial rows per reduction step in the per-batch finalize kernels
_FIN_NW = 8
_SC_W = 16  # scalar-stat row width: [nrm0..3, den0..3, f0, f1, f01, f2, f3, f23, has_fd, has_bd]

_COMPILED_KERNELS: dict[str, Any] = {}


def get_ic2pm_compiled_kernels() -> dict[str, Any]:
    """Recorded Triton compiled specializations (for SMEM/spill audits)."""
    return dict(_COMPILED_KERNELS)


def _record(name: str, ck: Any) -> None:
    if ck is not None and name not in _COMPILED_KERNELS:
        _COMPILED_KERNELS[name] = ck


_CODE_TO_DTYPE = {0: torch.float32, 1: torch.bfloat16, 2: torch.float16, 3: torch.float64}


def _dtype_to_code(dt: torch.dtype) -> int:
    for k, v in _CODE_TO_DTYPE.items():
        if v == dt:
            return k
    raise ValueError(f"unsupported dtype {dt}")


def _acc_dtype(*dts: torch.dtype) -> torch.dtype:
    return torch.float64 if any(d == torch.float64 for d in dts) else torch.float32


def _use_triton(t: torch.Tensor) -> bool:
    if not _HAS_TRITON:
        return False
    if t.is_cuda:
        return True
    return os.environ.get("TRITON_INTERPRET", "0") == "1" and os.environ.get("IC2PM_INTERPRET", "0") == "1"


# =============================================================================
# 1. Verbatim upstream reference (extracted from `DecoderIterCorr2Pass.forward`, both branches)
# =============================================================================


def ic2_proto_margin_upstream_reference(
    sem_s8: torch.Tensor,
    m_fg0: torch.Tensor,
    m_bg0: torch.Tensor,
    p1_s8: torch.Tensor,
    u1_s8: torch.Tensor,
    occ_1: torch.Tensor,
    *,
    B: int,
    T: int,
    comp_dtype: torch.dtype,
    _force_rms: bool | None = None,
    variant: str = "bb0530a",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Line-for-line copy of upstream `sem_s8 -> (phi_bhwc, proto_aff_6)` for both upstream revisions.

    `variant="bb0530a"`: `models.py` 9688-9820 (half `bmm`s with half-rounded masks/weights/sums/protos/sims).
    `variant="b6a1e0c"`: `[AMP-P1-3]` (only `phi` is half; prototypes/sims FP32 with autocast disabled, one final cast).
    `_force_rms` (tests only) overrides the `sem_s8.is_cuda` gate so the half/RMS branch can run on CPU.
    """
    if variant not in ("bb0530a", "b6a1e0c"):
        raise ValueError(f"unknown upstream variant {variant!r}")
    if variant == "b6a1e0c":
        return _ic2_proto_margin_upstream_reference_b6(
            sem_s8, m_fg0, m_bg0, p1_s8, u1_s8, occ_1, B=B, T=T, comp_dtype=comp_dtype, _force_rms=_force_rms
        )
    N = B * T
    c_corr = int(sem_s8.shape[1])
    H8, W8 = int(sem_s8.shape[-2]), int(sem_s8.shape[-1])
    has_fg0 = m_fg0.sum(dim=(-2, -1), keepdim=True) > 0.5
    has_bg0 = m_bg0.sum(dim=(-2, -1), keepdim=True) > 0.5
    use_bf16_rms_proto = bool(sem_s8.is_cuda and comp_dtype in (torch.bfloat16, torch.float16))
    if _force_rms is not None:
        use_bf16_rms_proto = bool(_force_rms)
    if use_bf16_rms_proto:
        sem_nhwc = sem_s8.permute(0, 2, 3, 1)
        if sem_nhwc.dtype != comp_dtype:
            sem_nhwc = sem_nhwc.to(dtype=comp_dtype)
        sem_nhwc = sem_nhwc.contiguous()
        with torch.amp.autocast(device_type=sem_nhwc.device.type, enabled=False):
            phi_bhwc = (
                F.rms_norm(sem_nhwc, (c_corr,), eps=1e-12 / float(c_corr)) * (float(c_corr) ** -0.5)
            ).view(B, T, H8, W8, c_corr)

        m0_2 = torch.cat([m_fg0, m_bg0], dim=1).reshape(B, 2, H8 * W8).to(dtype=comp_dtype)
        proto0_sum = torch.bmm(m0_2, phi_bhwc[:, 0].reshape(B, H8 * W8, c_corr)).float()
        e_fg0 = F.normalize(proto0_sum[:, 0] / m_fg0.sum(dim=(-2, -1)).clamp_min(1e-4), p=2.0, dim=-1, eps=1e-6)
        e_bg0 = F.normalize(proto0_sum[:, 1] / m_bg0.sum(dim=(-2, -1)).clamp_min(1e-4), p=2.0, dim=-1, eps=1e-6)
        z_aff = phi_bhwc.new_zeros((B, T, 1, H8, W8))

        if T > 1:
            p1_rest = p1_s8[:, 1:]
            cert_rest = 1.0 - u1_s8[:, 1:]
            w_fg = p1_rest * cert_rest * occ_1[:, 1:]
            p1_dil = F.max_pool2d(
                p1_rest.reshape(B * (T - 1), 1, H8, W8), kernel_size=9, stride=1, padding=4
            ).view(B, T - 1, 1, H8, W8)
            w_bg = (p1_dil - p1_rest).clamp(0.0, 1.0) * cert_rest

            fg_den = w_fg.sum(dim=(1, 3, 4))
            bg_den = w_bg.sum(dim=(1, 3, 4))
            has_fg_dyn = fg_den > 1e-3
            has_bg_dyn = bg_den > 1e-3
            w_dyn_2 = (
                torch.cat([w_fg, w_bg], dim=2)
                .permute(0, 2, 1, 3, 4)
                .reshape(B, 2, (T - 1) * H8 * W8)
                .to(dtype=comp_dtype)
            )
            proto_dyn_sum = torch.bmm(w_dyn_2, phi_bhwc[:, 1:].reshape(B, (T - 1) * H8 * W8, c_corr)).float()
            e_fg_dyn_raw = F.normalize(proto_dyn_sum[:, 0] / fg_den.clamp_min(1e-4), p=2.0, dim=-1, eps=1e-6)
            e_bg_dyn_raw = F.normalize(proto_dyn_sum[:, 1] / bg_den.clamp_min(1e-4), p=2.0, dim=-1, eps=1e-6)
            e_fg_dyn = torch.where(has_fg_dyn, e_fg_dyn_raw, e_fg0)
            e_bg_dyn = torch.where(has_bg_dyn, e_bg_dyn_raw, e_bg0)
            valid_fg_dyn = has_fg_dyn.view(B, 1, 1, 1, 1) | has_fg0.unsqueeze(1)
            valid_bg_dyn = has_bg_dyn.view(B, 1, 1, 1, 1) | has_bg0.unsqueeze(1)

            proto_mat = torch.stack([e_fg0, e_bg0, e_fg_dyn, e_bg_dyn], dim=2).to(dtype=comp_dtype)
            sims4 = torch.bmm(phi_bhwc.reshape(B, T * H8 * W8, c_corr), proto_mat).view(B, T, H8, W8, 4)
            sim_fg0 = torch.where(has_fg0.unsqueeze(1), sims4[..., 0].unsqueeze(2), z_aff)
            sim_bg0 = torch.where(has_bg0.unsqueeze(1), sims4[..., 1].unsqueeze(2), z_aff)
            sim_diff0 = torch.where((has_fg0 & has_bg0).unsqueeze(1), sim_fg0 - sim_bg0, z_aff)
            sim_fg_dyn = torch.where(valid_fg_dyn, sims4[..., 2].unsqueeze(2), z_aff)
            sim_bg_dyn = torch.where(valid_bg_dyn, sims4[..., 3].unsqueeze(2), z_aff)
            sim_diff_dyn = torch.where(valid_fg_dyn & valid_bg_dyn, sim_fg_dyn - sim_bg_dyn, z_aff)
        else:
            proto_mat2 = torch.stack([e_fg0, e_bg0], dim=2).to(dtype=comp_dtype)
            sims2 = torch.bmm(phi_bhwc.reshape(B, T * H8 * W8, c_corr), proto_mat2).view(B, T, H8, W8, 2)
            sim_fg0 = torch.where(has_fg0.unsqueeze(1), sims2[..., 0].unsqueeze(2), z_aff)
            sim_bg0 = torch.where(has_bg0.unsqueeze(1), sims2[..., 1].unsqueeze(2), z_aff)
            sim_diff0 = torch.where((has_fg0 & has_bg0).unsqueeze(1), sim_fg0 - sim_bg0, z_aff)
            sim_fg_dyn, sim_bg_dyn, sim_diff_dyn = sim_fg0, sim_bg0, sim_diff0

        proto_aff_6 = torch.cat(
            [sim_fg0, sim_bg0, sim_diff0, sim_fg_dyn, sim_bg_dyn, sim_diff_dyn], dim=2
        ).reshape(N, 6, H8, W8)
    else:
        phi_s8_f = F.normalize(sem_s8.float(), p=2.0, dim=1, eps=1e-6).view(B, T, c_corr, H8, W8)
        phi0 = phi_s8_f[:, 0]
        e_fg0 = F.normalize(
            (phi0 * m_fg0).sum(dim=(-2, -1)) / m_fg0.sum(dim=(-2, -1)).clamp_min(1e-4), p=2.0, dim=-1, eps=1e-6
        )
        e_bg0 = F.normalize(
            (phi0 * m_bg0).sum(dim=(-2, -1)) / m_bg0.sum(dim=(-2, -1)).clamp_min(1e-4), p=2.0, dim=-1, eps=1e-6
        )
        phi_bhwc_f = phi_s8_f.permute(0, 1, 3, 4, 2).contiguous()
        z_aff = phi_s8_f.new_zeros((B, T, 1, H8, W8))

        if T > 1:
            p1_rest = p1_s8[:, 1:]
            cert_rest = 1.0 - u1_s8[:, 1:]
            w_fg = p1_rest * cert_rest * occ_1[:, 1:]
            p1_dil = F.max_pool2d(
                p1_rest.reshape(B * (T - 1), 1, H8, W8), kernel_size=9, stride=1, padding=4
            ).view(B, T - 1, 1, H8, W8)
            w_bg = (p1_dil - p1_rest).clamp(0.0, 1.0) * cert_rest
            phi_rest = phi_s8_f[:, 1:]

            fg_den = w_fg.sum(dim=(1, 3, 4))
            bg_den = w_bg.sum(dim=(1, 3, 4))
            has_fg_dyn = fg_den > 1e-3
            has_bg_dyn = bg_den > 1e-3
            e_fg_dyn_raw = F.normalize(
                (phi_rest * w_fg).sum(dim=(1, 3, 4)) / fg_den.clamp_min(1e-4), p=2.0, dim=-1, eps=1e-6
            )
            e_bg_dyn_raw = F.normalize(
                (phi_rest * w_bg).sum(dim=(1, 3, 4)) / bg_den.clamp_min(1e-4), p=2.0, dim=-1, eps=1e-6
            )
            e_fg_dyn = torch.where(has_fg_dyn, e_fg_dyn_raw, e_fg0)
            e_bg_dyn = torch.where(has_bg_dyn, e_bg_dyn_raw, e_bg0)
            valid_fg_dyn = has_fg_dyn.view(B, 1, 1, 1, 1) | has_fg0.unsqueeze(1)
            valid_bg_dyn = has_bg_dyn.view(B, 1, 1, 1, 1) | has_bg0.unsqueeze(1)

            proto_mat = torch.stack([e_fg0, e_bg0, e_fg_dyn, e_bg_dyn], dim=2)
            sims4 = torch.bmm(phi_bhwc_f.reshape(B, T * H8 * W8, c_corr), proto_mat).view(B, T, H8, W8, 4)
            sim_fg0 = torch.where(has_fg0.unsqueeze(1), sims4[..., 0].unsqueeze(2), z_aff)
            sim_bg0 = torch.where(has_bg0.unsqueeze(1), sims4[..., 1].unsqueeze(2), z_aff)
            sim_diff0 = torch.where((has_fg0 & has_bg0).unsqueeze(1), sim_fg0 - sim_bg0, z_aff)
            sim_fg_dyn = torch.where(valid_fg_dyn, sims4[..., 2].unsqueeze(2), z_aff)
            sim_bg_dyn = torch.where(valid_bg_dyn, sims4[..., 3].unsqueeze(2), z_aff)
            sim_diff_dyn = torch.where(valid_fg_dyn & valid_bg_dyn, sim_fg_dyn - sim_bg_dyn, z_aff)
        else:
            proto_mat2 = torch.stack([e_fg0, e_bg0], dim=2)
            sims2 = torch.bmm(phi_bhwc_f.reshape(B, T * H8 * W8, c_corr), proto_mat2).view(B, T, H8, W8, 2)
            sim_fg0 = torch.where(has_fg0.unsqueeze(1), sims2[..., 0].unsqueeze(2), z_aff)
            sim_bg0 = torch.where(has_bg0.unsqueeze(1), sims2[..., 1].unsqueeze(2), z_aff)
            sim_diff0 = torch.where((has_fg0 & has_bg0).unsqueeze(1), sim_fg0 - sim_bg0, z_aff)
            sim_fg_dyn, sim_bg_dyn, sim_diff_dyn = sim_fg0, sim_bg0, sim_diff0

        proto_aff_6 = torch.cat(
            [sim_fg0, sim_bg0, sim_diff0, sim_fg_dyn, sim_bg_dyn, sim_diff_dyn], dim=2
        ).reshape(N, 6, H8, W8).to(dtype=comp_dtype)
        phi_bhwc = phi_bhwc_f.to(dtype=comp_dtype)
    return phi_bhwc, proto_aff_6


def _ic2_proto_margin_upstream_reference_b6(
    sem_s8, m_fg0, m_bg0, p1_s8, u1_s8, occ_1, *, B: int, T: int, comp_dtype: torch.dtype, _force_rms=None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Line-for-line copy of upstream `b6a1e0c` `DecoderIterCorr2Pass.forward` proto section (`[AMP-P1-3]`)."""
    N = B * T
    c_corr = int(sem_s8.shape[1])
    H8, W8 = int(sem_s8.shape[-2]), int(sem_s8.shape[-1])
    has_fg0 = m_fg0.sum(dim=(-2, -1), keepdim=True) > 0.5
    has_bg0 = m_bg0.sum(dim=(-2, -1), keepdim=True) > 0.5
    use_bf16_rms_proto = bool(sem_s8.is_cuda and comp_dtype in (torch.bfloat16, torch.float16))
    if _force_rms is not None:
        use_bf16_rms_proto = bool(_force_rms)
    if use_bf16_rms_proto:
        sem_nhwc = sem_s8.permute(0, 2, 3, 1)
        if sem_nhwc.dtype != comp_dtype:
            sem_nhwc = sem_nhwc.to(dtype=comp_dtype)
        sem_nhwc = sem_nhwc.contiguous()
        with torch.amp.autocast(device_type=sem_nhwc.device.type, enabled=False):
            phi_bhwc = (
                F.rms_norm(sem_nhwc, (c_corr,), eps=1e-12 / float(c_corr)) * (float(c_corr) ** -0.5)
            ).view(B, T, H8, W8, c_corr)
            phi_bhwc_f = phi_bhwc.float()

            m0_2 = torch.cat([m_fg0, m_bg0], dim=1).reshape(B, 2, H8 * W8)
            proto0_sum = torch.bmm(m0_2, phi_bhwc_f[:, 0].reshape(B, H8 * W8, c_corr))
            e_fg0 = F.normalize(
                proto0_sum[:, 0] / m_fg0.sum(dim=(-2, -1)).clamp_min(1e-4), p=2.0, dim=-1, eps=1e-6
            )
            e_bg0 = F.normalize(
                proto0_sum[:, 1] / m_bg0.sum(dim=(-2, -1)).clamp_min(1e-4), p=2.0, dim=-1, eps=1e-6
            )
            z_aff = phi_bhwc_f.new_zeros((B, T, 1, H8, W8))

            if T > 1:
                p1_rest = p1_s8[:, 1:]
                cert_rest = 1.0 - u1_s8[:, 1:]
                w_fg = p1_rest * cert_rest * occ_1[:, 1:]
                p1_dil = F.max_pool2d(
                    p1_rest.reshape(B * (T - 1), 1, H8, W8), kernel_size=9, stride=1, padding=4
                ).view(B, T - 1, 1, H8, W8)
                w_bg = (p1_dil - p1_rest).clamp(0.0, 1.0) * cert_rest

                fg_den = w_fg.sum(dim=(1, 3, 4))
                bg_den = w_bg.sum(dim=(1, 3, 4))
                has_fg_dyn = fg_den > 1e-3
                has_bg_dyn = bg_den > 1e-3
                w_dyn_2 = (
                    torch.cat([w_fg, w_bg], dim=2)
                    .permute(0, 2, 1, 3, 4)
                    .reshape(B, 2, (T - 1) * H8 * W8)
                )
                proto_dyn_sum = torch.bmm(
                    w_dyn_2, phi_bhwc_f[:, 1:].reshape(B, (T - 1) * H8 * W8, c_corr)
                )
                e_fg_dyn_raw = F.normalize(proto_dyn_sum[:, 0] / fg_den.clamp_min(1e-4), p=2.0, dim=-1, eps=1e-6)
                e_bg_dyn_raw = F.normalize(proto_dyn_sum[:, 1] / bg_den.clamp_min(1e-4), p=2.0, dim=-1, eps=1e-6)
                e_fg_dyn = torch.where(has_fg_dyn, e_fg_dyn_raw, e_fg0)
                e_bg_dyn = torch.where(has_bg_dyn, e_bg_dyn_raw, e_bg0)
                valid_fg_dyn = has_fg_dyn.view(B, 1, 1, 1, 1) | has_fg0.unsqueeze(1)
                valid_bg_dyn = has_bg_dyn.view(B, 1, 1, 1, 1) | has_bg0.unsqueeze(1)

                proto_mat = torch.stack([e_fg0, e_bg0, e_fg_dyn, e_bg_dyn], dim=2)
                sims4 = torch.bmm(phi_bhwc_f.reshape(B, T * H8 * W8, c_corr), proto_mat).view(B, T, H8, W8, 4)
                sim_fg0 = torch.where(has_fg0.unsqueeze(1), sims4[..., 0].unsqueeze(2), z_aff)
                sim_bg0 = torch.where(has_bg0.unsqueeze(1), sims4[..., 1].unsqueeze(2), z_aff)
                sim_diff0 = torch.where((has_fg0 & has_bg0).unsqueeze(1), sim_fg0 - sim_bg0, z_aff)
                sim_fg_dyn = torch.where(valid_fg_dyn, sims4[..., 2].unsqueeze(2), z_aff)
                sim_bg_dyn = torch.where(valid_bg_dyn, sims4[..., 3].unsqueeze(2), z_aff)
                sim_diff_dyn = torch.where(valid_fg_dyn & valid_bg_dyn, sim_fg_dyn - sim_bg_dyn, z_aff)
            else:
                proto_mat2 = torch.stack([e_fg0, e_bg0], dim=2)
                sims2 = torch.bmm(phi_bhwc_f.reshape(B, T * H8 * W8, c_corr), proto_mat2).view(B, T, H8, W8, 2)
                sim_fg0 = torch.where(has_fg0.unsqueeze(1), sims2[..., 0].unsqueeze(2), z_aff)
                sim_bg0 = torch.where(has_bg0.unsqueeze(1), sims2[..., 1].unsqueeze(2), z_aff)
                sim_diff0 = torch.where((has_fg0 & has_bg0).unsqueeze(1), sim_fg0 - sim_bg0, z_aff)
                sim_fg_dyn, sim_bg_dyn, sim_diff_dyn = sim_fg0, sim_bg0, sim_diff0

            proto_aff_6 = (
                torch.cat([sim_fg0, sim_bg0, sim_diff0, sim_fg_dyn, sim_bg_dyn, sim_diff_dyn], dim=2)
                .reshape(N, 6, H8, W8)
                .to(dtype=comp_dtype)
            )
        return phi_bhwc, proto_aff_6
    # FP32 `F.normalize` branch: numerically identical to bb0530a (b6a1e0c only wraps it in autocast-disabled).
    with torch.amp.autocast(device_type=sem_s8.device.type, enabled=False):
        return ic2_proto_margin_upstream_reference(
            sem_s8, m_fg0, m_bg0, p1_s8, u1_s8, occ_1, B=B, T=T, comp_dtype=comp_dtype, _force_rms=False
        )


_VARIANT_CACHE: dict[int, str] = {}


def _assume_constant(fn: Any) -> Any:
    # #1432 [P1]: never let Dynamo trace `inspect.getsource` (cold cache under `fullgraph=True`); the result is a
    # process-constant string, so tell Dynamo to call it eagerly and bake the value into the graph.
    deco = getattr(getattr(torch, "_dynamo", None), "assume_constant_result", None)
    return deco(fn) if deco is not None else fn


@_assume_constant
def ic2_upstream_variant() -> str:
    """Detect the live upstream `DecoderIterCorr2Pass.forward` revision: `"b6a1e0c"` (FP32 protos) or `"bb0530a"`."""
    try:
        from second_opt.vos.models import DecoderIterCorr2Pass
    except Exception:  # pragma: no cover
        return "b6a1e0c"
    fn = DecoderIterCorr2Pass.forward
    key = id(fn)
    v = _VARIANT_CACHE.get(key)
    if v is None:
        try:
            src = inspect.getsource(fn)
        except Exception:  # pragma: no cover
            src = ""
        v = "b6a1e0c" if "phi_bhwc_f = phi_bhwc.float()" in src else "bb0530a"
        _VARIANT_CACHE[key] = v
    return v


# =============================================================================
# 2. PyTorch mirror of the fused kernels (CPU / non-Triton fallback + FP64 gradcheck target)
# =============================================================================


def _rnd(z: torch.Tensor, out_dt: torch.dtype, rms: bool) -> torch.Tensor:
    return z.to(out_dt).to(z.dtype) if rms else z


def _ic2pm_weights_torch(
    m_fg0: torch.Tensor, m_bg0: torch.Tensor, p1: torch.Tensor, u1: torch.Tensor, occ: torch.Tensor, acc: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-pixel pooling weights `(B, T, P)` x2: t=0 -> prompt fg/bg masks, t>=1 -> dynamic `w_fg`/`w_bg`."""
    B, T, H, W = p1.shape
    wa = torch.zeros((B, T, H, W), dtype=acc, device=p1.device)
    wb = torch.zeros_like(wa)
    wa[:, 0] = m_fg0.to(acc)
    wb[:, 0] = m_bg0.to(acc)
    if T > 1:
        p1r = p1[:, 1:].to(acc)
        cert = 1.0 - u1[:, 1:].to(acc)
        wa[:, 1:] = p1r * cert * occ[:, 1:].to(acc).view(B, T - 1, 1, 1)
        dil = F.max_pool2d(p1r.reshape(B * (T - 1), 1, H, W), kernel_size=9, stride=1, padding=4).view(B, T - 1, H, W)
        wb[:, 1:] = (dil - p1r).clamp(0.0, 1.0) * cert
    return wa.reshape(B, T, H * W), wb.reshape(B, T, H * W)


def _ic2pm_norm_torch(x: torch.Tensor, rms: bool, out_dt: torch.dtype, C: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Return `(phi_out [out_dt], phi_acc [acc])` exactly as the kernels materialize them."""
    if rms:
        ss = (x * x).sum(-1, keepdim=True)
        r = torch.rsqrt(ss / C + 1e-12 / float(C))
        y1 = (x * r).to(out_dt)
        phi_o = (y1.float() * float(float(C) ** -0.5)).to(out_dt)
        return phi_o, phi_o.to(x.dtype)
    nrm = (x * x).sum(-1, keepdim=True).sqrt()
    phi = x / nrm.clamp_min(_NORM_EPS)
    return phi.to(out_dt), phi


def _ic2pm_fwd_torch(
    sem: torch.Tensor,
    m_fg0: torch.Tensor,
    m_bg0: torch.Tensor,
    p1: torch.Tensor,
    u1: torch.Tensor,
    occ: torch.Tensor,
    T: int,
    rms: bool,
    out_dt: torch.dtype,
    rnd: bool | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    rms = bool(rms)
    rnd = rms if rnd is None else bool(rnd)
    N, H, W, C = sem.shape
    B = N // T
    P = H * W
    acc = _acc_dtype(sem.dtype, out_dt)
    x = sem.to(acc).reshape(B, T, P, C)
    phi_o, phi = _ic2pm_norm_torch(x, rms, out_dt, C)
    wa, wb = _ic2pm_weights_torch(m_fg0, m_bg0, p1, u1, occ, acc)
    wa_c, wb_c = _rnd(wa, out_dt, rnd), _rnd(wb, out_dt, rnd)

    S0 = torch.einsum("bp,bpc->bc", wa_c[:, 0], phi[:, 0])
    S1 = torch.einsum("bp,bpc->bc", wb_c[:, 0], phi[:, 0])
    S2 = torch.einsum("btp,btpc->bc", wa_c[:, 1:], phi[:, 1:])
    S3 = torch.einsum("btp,btpc->bc", wb_c[:, 1:], phi[:, 1:])
    S = _rnd(torch.stack([S0, S1, S2, S3], dim=1), out_dt, rnd)  # (B, 4, C)
    den = torch.stack([wa[:, 0].sum(-1), wb[:, 0].sum(-1), wa[:, 1:].sum((1, 2)), wb[:, 1:].sum((1, 2))], dim=1)
    denc = den.clamp_min(_DEN_EPS)
    v = S / denc.unsqueeze(-1)
    nrm = (v * v).sum(-1).sqrt()
    er = v / nrm.clamp_min(_NORM_EPS).unsqueeze(-1)

    f0 = den[:, 0] > _HAS0_THR
    f1 = den[:, 1] > _HAS0_THR
    hfd = den[:, 2] > _HASDYN_THR
    hbd = den[:, 3] > _HASDYN_THR
    f2 = hfd | f0
    f3 = hbd | f1
    E = torch.stack(
        [er[:, 0], er[:, 1], torch.where(hfd[:, None], er[:, 2], er[:, 0]), torch.where(hbd[:, None], er[:, 3], er[:, 1])],
        dim=1,
    )
    E = _rnd(E, out_dt, rnd)
    flags = torch.stack([f0, f1, f0 & f1, f2, f3, f2 & f3, hfd, hbd], dim=1).to(acc)
    SC = torch.cat([nrm, denc, flags], dim=1)

    s = torch.einsum("btpc,bkc->btpk", phi, E)
    s = _rnd(s, out_dt, rnd)
    fl = flags.view(B, 1, 1, 8)
    a0 = torch.where(fl[..., 0] > 0, s[..., 0], torch.zeros_like(s[..., 0]))
    a1 = torch.where(fl[..., 1] > 0, s[..., 1], torch.zeros_like(s[..., 1]))
    a2 = torch.where(fl[..., 2] > 0, _rnd(a0 - a1, out_dt, rnd), torch.zeros_like(a0))
    a3 = torch.where(fl[..., 3] > 0, s[..., 2], torch.zeros_like(s[..., 2]))
    a4 = torch.where(fl[..., 4] > 0, s[..., 3], torch.zeros_like(s[..., 3]))
    a5 = torch.where(fl[..., 5] > 0, _rnd(a3 - a4, out_dt, rnd), torch.zeros_like(a3))
    aff = torch.stack([a0, a1, a2, a3, a4, a5], dim=2).reshape(N, 6, H, W).to(out_dt)
    Wt = torch.stack([wa_c, wb_c], dim=2).reshape(N, 2, H, W)
    return phi_o.reshape(N, H, W, C), aff, E, er, SC, Wt


def _ic2pm_g_from_daff(daff: torch.Tensor, flags: torch.Tensor) -> torch.Tensor:
    """`daff (B, T, 6, P)`, `flags (B, 8)` -> per-pixel sim grads `g (B, T, P, 4)`."""
    fl = flags.view(-1, 1, 8, 1)
    d0, d1, d2, d3, d4, d5 = daff.unbind(2)
    f = fl.unbind(2)
    g0 = f[0] * (d0 + f[2] * d2)
    g1 = f[1] * (d1 - f[2] * d2)
    g2 = f[3] * (d3 + f[5] * d5)
    g3 = f[4] * (d4 - f[5] * d5)
    return torch.stack([g0, g1, g2, g3], dim=-1)


def _ic2pm_finalize_bwd_torch(G: torch.Tensor, er: torch.Tensor, SC: torch.Tensor) -> torch.Tensor:
    """Fallback routing + `F.normalize` backward + `/den` -> `dS (B, 4, C)`."""
    hfd = SC[:, 14:15]
    hbd = SC[:, 15:16]
    Graw = torch.stack(
        [G[:, 0] + (1.0 - hfd) * G[:, 2], G[:, 1] + (1.0 - hbd) * G[:, 3], hfd * G[:, 2], hbd * G[:, 3]], dim=1
    )
    nrm = SC[:, 0:4].unsqueeze(-1)
    den = SC[:, 4:8].unsqueeze(-1)
    dot = (er * Graw).sum(-1, keepdim=True)
    full = nrm >= _NORM_EPS
    dv = torch.where(full, (Graw - er * dot) / nrm.clamp_min(_NORM_EPS), Graw / _NORM_EPS)
    return dv / den


def _ic2pm_bwd_torch(
    dphi: torch.Tensor | None,
    daff: torch.Tensor | None,
    sem: torch.Tensor,
    Wt: torch.Tensor,
    E: torch.Tensor,
    er: torch.Tensor,
    SC: torch.Tensor,
    phi_o: torch.Tensor,
    T: int,
    rms: bool,
) -> torch.Tensor:
    N, H, W, C = sem.shape
    B = N // T
    P = H * W
    acc = E.dtype
    out_dt = phi_o.dtype
    x = sem.to(acc).reshape(B, T, P, C)
    phi = phi_o.to(acc).reshape(B, T, P, C)
    if daff is not None:
        g = _ic2pm_g_from_daff(daff.to(acc).reshape(B, T, 6, P), SC[:, 8:16])
        G = torch.einsum("btpk,btpc->bkc", g, phi)
    else:
        g = torch.zeros((B, T, P, 4), dtype=acc, device=sem.device)
        G = torch.zeros((B, 4, C), dtype=acc, device=sem.device)
    dS = _ic2pm_finalize_bwd_torch(G, er, SC)

    Wv = Wt.to(acc).reshape(B, T, 2, P)
    wa_c, wb_c = Wv[:, :, 0], Wv[:, :, 1]
    dp = torch.einsum("btpk,bkc->btpc", g, E)
    if dphi is not None:
        dp = dp + dphi.to(acc).reshape(B, T, P, C)
    src_a = torch.cat([dS[:, 0:1].expand(B, 1, C), dS[:, 2:3].expand(B, T - 1, C)], dim=1)  # (B, T, C)
    src_b = torch.cat([dS[:, 1:2].expand(B, 1, C), dS[:, 3:4].expand(B, T - 1, C)], dim=1)
    dp = dp + wa_c.unsqueeze(-1) * src_a.unsqueeze(2) + wb_c.unsqueeze(-1) * src_b.unsqueeze(2)

    ss = (x * x).sum(-1, keepdim=True)
    if rms:
        r = torch.rsqrt(ss / C + 1e-12 / float(C))
        dy = dp * float(float(C) ** -0.5)
        dx = r * dy - x * (r * r * r) * ((dy * x).sum(-1, keepdim=True) / C)
    else:
        nrm = ss.sqrt()
        phi_f = x / nrm.clamp_min(_NORM_EPS)
        dot = (phi_f * dp).sum(-1, keepdim=True)
        dx = torch.where(nrm >= _NORM_EPS, (dp - phi_f * dot) / nrm.clamp_min(_NORM_EPS), dp / _NORM_EPS)
    return dx.reshape(N, H, W, C).to(sem.dtype)


# =============================================================================
# 3. Triton kernels
# =============================================================================

if _HAS_TRITON:

    @triton.jit
    def _ic2pm_load_weights(
        mfg_ptr, mbg_ptr, p1_ptr, u1_ptr, occ_ptr,
        b, t, n64, offs_p, pmask, H, W, P,
        ACC: tl.constexpr,
    ):
        """Pooling weights for a pixel tile: t==0 -> prompt masks; t>=1 -> dynamic `w_fg`/`w_bg` (9x9 dilation)."""
        if t == 0:
            mrow = b.to(tl.int64) * P + offs_p
            wa = tl.load(mfg_ptr + mrow, mask=pmask, other=0.0).to(ACC)
            wb = tl.load(mbg_ptr + mrow, mask=pmask, other=0.0).to(ACC)
        else:
            # scalar int64 frame base pointers + int32 in-frame offsets (no 64-bit math in the 81-tap loop)
            p1f = p1_ptr + n64 * P
            u1f = u1_ptr + n64 * P
            p1c = tl.load(p1f + offs_p, mask=pmask, other=0.0).to(ACC)
            u1c = tl.load(u1f + offs_p, mask=pmask, other=0.0).to(ACC)
            occ = tl.load(occ_ptr + n64).to(ACC)
            yy = offs_p // W
            xx = offs_p - yy * W
            dil = tl.full(p1c.shape, float("-inf"), ACC)
            for dy in range(9):
                y2 = yy + (dy - 4)
                vy = pmask & (y2 >= 0) & (y2 < H)
                roff = y2 * W
                for dx in tl.static_range(9):
                    x2 = xx + (dx - 4)
                    v = vy & (x2 >= 0) & (x2 < W)
                    pv = tl.load(p1f + roff + x2, mask=v, other=float("-inf")).to(ACC)
                    dil = tl.maximum(dil, pv)
            cert = 1.0 - u1c
            wa = p1c * cert * occ
            wb = tl.minimum(tl.maximum(dil - p1c, 0.0), 1.0) * cert
            wa = tl.where(pmask, wa, 0.0)
            wb = tl.where(pmask, wb, 0.0)
        return wa, wb

    @triton.jit
    def _ic2pm_weights_kernel(
        mfg_ptr, mbg_ptr, p1_ptr, u1_ptr, occ_ptr, w_ptr, dpart_ptr,
        T, H, W, NBW,
        ROUND: tl.constexpr,
        W_DT: tl.constexpr,
        ACC: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """1-D pass: pooling weights `Wt [N, 2, P]` (bmm-rounded in half mode) + unrounded per-block denominators."""
        pid = tl.program_id(0)
        t = tl.program_id(1)
        b = tl.program_id(2)
        P = H * W
        n64 = b.to(tl.int64) * T + t
        offs_p = pid * BLOCK + tl.arange(0, BLOCK)
        pmask = offs_p < P
        wa, wb = _ic2pm_load_weights(
            mfg_ptr, mbg_ptr, p1_ptr, u1_ptr, occ_ptr, b, t, n64, offs_p, pmask, H, W, P, ACC
        )
        drow = n64 * NBW + pid
        tl.store(dpart_ptr + drow * 2, tl.sum(wa, axis=0))
        tl.store(dpart_ptr + drow * 2 + 1, tl.sum(wb, axis=0))
        if ROUND:
            wa = wa.to(W_DT).to(ACC)
            wb = wb.to(W_DT).to(ACC)
        wrow = n64 * 2 * P + offs_p
        tl.store(w_ptr + wrow, wa, mask=pmask)
        tl.store(w_ptr + wrow + P, wb, mask=pmask)

    @triton.jit
    def _ic2pm_pool_fwd_kernel(
        sem_ptr, phi_ptr, w_ptr, part_ptr,
        T, P, CHUNK, NCH, eps_rms, s_scale,
        C: tl.constexpr,
        RMS: tl.constexpr,
        ACC: tl.constexpr,
        BP: tl.constexpr,
        BC: tl.constexpr,
    ):
        """Norm (`phi` store) + per-chunk partial prototype sums (t==0: prompt fg/bg; t>=1: dynamic fg/bg)."""
        pid_c = tl.program_id(0)
        t = tl.program_id(1)
        b = tl.program_id(2)
        OUT_DT: tl.constexpr = phi_ptr.dtype.element_ty
        n64 = b.to(tl.int64) * T + t
        offs_c = tl.arange(0, BC)
        cmask = offs_c < C
        acc_a = tl.zeros([BC], ACC)
        acc_b = tl.zeros([BC], ACC)
        p_start = pid_c * CHUNK
        for i in range(0, CHUNK, BP):
            offs_p = p_start + i + tl.arange(0, BP)
            pmask = offs_p < P
            m2 = pmask[:, None] & cmask[None, :]
            # scalar int64 tile base + int32 in-tile offsets (keeps 64-bit pointer math out of the [BP, BC] tile)
            tbase = (n64 * P + p_start + i) * C
            ptrs = tbase + (tl.arange(0, BP)[:, None] * C + offs_c[None, :])
            x = tl.load(sem_ptr + ptrs, mask=m2, other=0.0).to(ACC)
            ss = tl.sum(x * x, axis=1)
            if RMS:
                r = 1.0 / tl.sqrt_rn(ss / C + eps_rms)
                y1 = (x * r[:, None]).to(OUT_DT)
                phi_o = (y1.to(tl.float32) * s_scale).to(OUT_DT)
                phi = phi_o.to(ACC)
            else:
                nrm = tl.sqrt(ss)
                phi = x / tl.maximum(nrm, 1e-6)[:, None]
                phi_o = phi.to(OUT_DT)
            tl.store(phi_ptr + ptrs, phi_o, mask=m2)
            wrow = n64 * 2 * P + offs_p
            wa = tl.load(w_ptr + wrow, mask=pmask, other=0.0).to(ACC)
            wb = tl.load(w_ptr + wrow + P, mask=pmask, other=0.0).to(ACC)
            acc_a += tl.sum(wa[:, None] * phi, axis=0)
            acc_b += tl.sum(wb[:, None] * phi, axis=0)
        prow = n64 * NCH + pid_c
        tl.store(part_ptr + (prow * 2) * BC + offs_c, acc_a)
        tl.store(part_ptr + (prow * 2 + 1) * BC + offs_c, acc_b)

    @triton.jit
    def _ic2pm_reduce_rows(part_ptr, r_lo, r_hi, RB: tl.constexpr, BC: tl.constexpr, ACC: tl.constexpr):
        offs_c = tl.arange(0, BC)
        sa = tl.zeros([BC], ACC)
        sb = tl.zeros([BC], ACC)
        for r0 in range(r_lo, r_hi, RB):
            rows = (r0 + tl.arange(0, RB)).to(tl.int64)
            rm = rows < r_hi
            pa = tl.load(part_ptr + (rows * 2)[:, None] * BC + offs_c[None, :], mask=rm[:, None], other=0.0)
            pb = tl.load(part_ptr + (rows * 2 + 1)[:, None] * BC + offs_c[None, :], mask=rm[:, None], other=0.0)
            sa += tl.sum(pa, axis=0)
            sb += tl.sum(pb, axis=0)
        return sa, sb

    @triton.jit
    def _ic2pm_reduce_den(dpart_ptr, r_lo, r_hi, RD: tl.constexpr, ACC: tl.constexpr):
        da = tl.zeros([RD], ACC)
        db = tl.zeros([RD], ACC)
        for r0 in range(r_lo, r_hi, RD):
            rows = (r0 + tl.arange(0, RD)).to(tl.int64)
            rm = rows < r_hi
            da += tl.load(dpart_ptr + rows * 2, mask=rm, other=0.0)
            db += tl.load(dpart_ptr + rows * 2 + 1, mask=rm, other=0.0)
        return tl.sum(da, axis=0), tl.sum(db, axis=0)

    @triton.jit
    def _ic2pm_normalize(S, den, OUT_DT: tl.constexpr, RND: tl.constexpr):
        if RND:
            S = S.to(OUT_DT).to(S.dtype)
        denc = tl.maximum(den, 1e-4)
        v = S / denc
        nrm = tl.sqrt(tl.sum(v * v, axis=0))
        e = v / tl.maximum(nrm, 1e-6)
        return e, nrm, denc

    @triton.jit
    def _ic2pm_finalize_fwd_kernel(
        part_ptr, dpart_ptr, e_ptr, er_ptr, sc_ptr,
        T, NCH, NBW,
        RND: tl.constexpr,
        OUT_DT: tl.constexpr,
        ACC: tl.constexpr,
        RB: tl.constexpr,
        BC: tl.constexpr,
    ):
        """Per-batch fixed-order partial reduction -> raw/effective normalized prototypes + flags."""
        b = tl.program_id(0).to(tl.int64)
        offs_c = tl.arange(0, BC)
        base = b * T * NCH
        s0, s1 = _ic2pm_reduce_rows(part_ptr, base, base + NCH, RB, BC, ACC)
        s2, s3 = _ic2pm_reduce_rows(part_ptr, base + NCH, base + T * NCH, RB, BC, ACC)
        dbase = b * T * NBW
        c0, c1 = _ic2pm_reduce_den(dpart_ptr, dbase, dbase + NBW, 128, ACC)
        c2, c3 = _ic2pm_reduce_den(dpart_ptr, dbase + NBW, dbase + T * NBW, 128, ACC)
        e0, n0, d0 = _ic2pm_normalize(s0, c0, OUT_DT, RND)
        e1, n1, d1 = _ic2pm_normalize(s1, c1, OUT_DT, RND)
        e2, n2, d2 = _ic2pm_normalize(s2, c2, OUT_DT, RND)
        e3, n3, d3 = _ic2pm_normalize(s3, c3, OUT_DT, RND)
        f0 = c0 > 0.5
        f1 = c1 > 0.5
        hfd = c2 > 1e-3
        hbd = c3 > 1e-3
        f2 = hfd | f0
        f3 = hbd | f1
        E2 = tl.where(hfd, e2, e0)
        E3 = tl.where(hbd, e3, e1)
        E0 = e0
        E1 = e1
        if RND:
            E0 = E0.to(OUT_DT).to(ACC)
            E1 = E1.to(OUT_DT).to(ACC)
            E2 = E2.to(OUT_DT).to(ACC)
            E3 = E3.to(OUT_DT).to(ACC)
        eb = b * 4 * BC
        tl.store(e_ptr + eb + offs_c, E0)
        tl.store(e_ptr + eb + BC + offs_c, E1)
        tl.store(e_ptr + eb + 2 * BC + offs_c, E2)
        tl.store(e_ptr + eb + 3 * BC + offs_c, E3)
        tl.store(er_ptr + eb + offs_c, e0)
        tl.store(er_ptr + eb + BC + offs_c, e1)
        tl.store(er_ptr + eb + 2 * BC + offs_c, e2)
        tl.store(er_ptr + eb + 3 * BC + offs_c, e3)
        sb = b * 16
        tl.store(sc_ptr + sb + 0, n0)
        tl.store(sc_ptr + sb + 1, n1)
        tl.store(sc_ptr + sb + 2, n2)
        tl.store(sc_ptr + sb + 3, n3)
        tl.store(sc_ptr + sb + 4, d0)
        tl.store(sc_ptr + sb + 5, d1)
        tl.store(sc_ptr + sb + 6, d2)
        tl.store(sc_ptr + sb + 7, d3)
        tl.store(sc_ptr + sb + 8, f0.to(ACC))
        tl.store(sc_ptr + sb + 9, f1.to(ACC))
        tl.store(sc_ptr + sb + 10, (f0 & f1).to(ACC))
        tl.store(sc_ptr + sb + 11, f2.to(ACC))
        tl.store(sc_ptr + sb + 12, f3.to(ACC))
        tl.store(sc_ptr + sb + 13, (f2 & f3).to(ACC))
        tl.store(sc_ptr + sb + 14, hfd.to(ACC))
        tl.store(sc_ptr + sb + 15, hbd.to(ACC))

    @triton.jit
    def _ic2pm_aff_fwd_kernel(
        phi_ptr, e_ptr, sc_ptr, aff_ptr,
        T, P,
        C: tl.constexpr,
        RND: tl.constexpr,
        ACC: tl.constexpr,
        BP: tl.constexpr,
        BC: tl.constexpr,
    ):
        """4 prototype dots + `torch.where` masks + diffs -> `proto_aff_6 [N, 6, P]` (one pass over `phi`)."""
        pid_p = tl.program_id(0)
        n64 = tl.program_id(1).to(tl.int64)
        b = n64 // T
        OUT_DT: tl.constexpr = aff_ptr.dtype.element_ty
        offs_c = tl.arange(0, BC)
        cmask = offs_c < C
        offs_p = pid_p * BP + tl.arange(0, BP)
        pmask = offs_p < P
        tbase = (n64 * P + pid_p * BP) * C
        phi = tl.load(
            phi_ptr + tbase + (tl.arange(0, BP)[:, None] * C + offs_c[None, :]),
            mask=pmask[:, None] & cmask[None, :],
            other=0.0,
        ).to(ACC)
        eb = b * 4 * BC
        E0 = tl.load(e_ptr + eb + offs_c)
        E1 = tl.load(e_ptr + eb + BC + offs_c)
        E2 = tl.load(e_ptr + eb + 2 * BC + offs_c)
        E3 = tl.load(e_ptr + eb + 3 * BC + offs_c)
        sb = b * 16
        f0 = tl.load(sc_ptr + sb + 8) > 0.5
        f1 = tl.load(sc_ptr + sb + 9) > 0.5
        f01 = tl.load(sc_ptr + sb + 10) > 0.5
        f2 = tl.load(sc_ptr + sb + 11) > 0.5
        f3 = tl.load(sc_ptr + sb + 12) > 0.5
        f23 = tl.load(sc_ptr + sb + 13) > 0.5
        s0 = tl.sum(phi * E0[None, :], axis=1)
        s1 = tl.sum(phi * E1[None, :], axis=1)
        s2 = tl.sum(phi * E2[None, :], axis=1)
        s3 = tl.sum(phi * E3[None, :], axis=1)
        if RND:
            s0 = s0.to(OUT_DT).to(ACC)
            s1 = s1.to(OUT_DT).to(ACC)
            s2 = s2.to(OUT_DT).to(ACC)
            s3 = s3.to(OUT_DT).to(ACC)
        a0 = tl.where(f0, s0, 0.0)
        a1 = tl.where(f1, s1, 0.0)
        a3 = tl.where(f2, s2, 0.0)
        a4 = tl.where(f3, s3, 0.0)
        a2 = tl.where(f01, a0 - a1, 0.0)
        a5 = tl.where(f23, a3 - a4, 0.0)
        ob = n64 * 6 * P + offs_p
        tl.store(aff_ptr + ob, a0.to(OUT_DT), mask=pmask)
        tl.store(aff_ptr + ob + P, a1.to(OUT_DT), mask=pmask)
        tl.store(aff_ptr + ob + 2 * P, a2.to(OUT_DT), mask=pmask)
        tl.store(aff_ptr + ob + 3 * P, a3.to(OUT_DT), mask=pmask)
        tl.store(aff_ptr + ob + 4 * P, a4.to(OUT_DT), mask=pmask)
        tl.store(aff_ptr + ob + 5 * P, a5.to(OUT_DT), mask=pmask)

    @triton.jit
    def _ic2pm_load_g(daff_ptr, n64, offs_p, pmask, P, f0, f1, f01, f2, f3, f23, ACC: tl.constexpr):
        db = n64 * 6 * P + offs_p
        d0 = tl.load(daff_ptr + db, mask=pmask, other=0.0).to(ACC)
        d1 = tl.load(daff_ptr + db + P, mask=pmask, other=0.0).to(ACC)
        d2 = tl.load(daff_ptr + db + 2 * P, mask=pmask, other=0.0).to(ACC)
        d3 = tl.load(daff_ptr + db + 3 * P, mask=pmask, other=0.0).to(ACC)
        d4 = tl.load(daff_ptr + db + 4 * P, mask=pmask, other=0.0).to(ACC)
        d5 = tl.load(daff_ptr + db + 5 * P, mask=pmask, other=0.0).to(ACC)
        g0 = f0 * (d0 + f01 * d2)
        g1 = f1 * (d1 - f01 * d2)
        g2 = f2 * (d3 + f23 * d5)
        g3 = f3 * (d4 - f23 * d5)
        return g0, g1, g2, g3

    @triton.jit
    def _ic2pm_load_flags(sc_ptr, b):
        sb = b * 16
        f0 = tl.load(sc_ptr + sb + 8)
        f1 = tl.load(sc_ptr + sb + 9)
        f01 = tl.load(sc_ptr + sb + 10)
        f2 = tl.load(sc_ptr + sb + 11)
        f3 = tl.load(sc_ptr + sb + 12)
        f23 = tl.load(sc_ptr + sb + 13)
        return f0, f1, f01, f2, f3, f23

    @triton.jit
    def _ic2pm_gpool_bwd_kernel(
        phi_ptr, daff_ptr, sc_ptr, gpart_ptr,
        T, P, CHUNK, NCH,
        C: tl.constexpr,
        ACC: tl.constexpr,
        BP: tl.constexpr,
        BC: tl.constexpr,
    ):
        """Per-chunk partial `G_k = sum_p g_k[p] * phi[p]` (k = 4 effective prototypes)."""
        pid_c = tl.program_id(0)
        t = tl.program_id(1)
        b = tl.program_id(2).to(tl.int64)
        n64 = b * T + t
        offs_c = tl.arange(0, BC)
        cmask = offs_c < C
        f0, f1, f01, f2, f3, f23 = _ic2pm_load_flags(sc_ptr, b)
        G0 = tl.zeros([BC], ACC)
        G1 = tl.zeros([BC], ACC)
        G2 = tl.zeros([BC], ACC)
        G3 = tl.zeros([BC], ACC)
        p_start = pid_c * CHUNK
        for i in range(0, CHUNK, BP):
            offs_p = p_start + i + tl.arange(0, BP)
            pmask = offs_p < P
            tbase = (n64 * P + p_start + i) * C
            phi = tl.load(
                phi_ptr + tbase + (tl.arange(0, BP)[:, None] * C + offs_c[None, :]),
                mask=pmask[:, None] & cmask[None, :],
                other=0.0,
            ).to(ACC)
            g0, g1, g2, g3 = _ic2pm_load_g(daff_ptr, n64, offs_p, pmask, P, f0, f1, f01, f2, f3, f23, ACC)
            G0 += tl.sum(g0[:, None] * phi, axis=0)
            G1 += tl.sum(g1[:, None] * phi, axis=0)
            G2 += tl.sum(g2[:, None] * phi, axis=0)
            G3 += tl.sum(g3[:, None] * phi, axis=0)
        prow = (n64 * NCH + pid_c) * 4
        tl.store(gpart_ptr + prow * BC + offs_c, G0)
        tl.store(gpart_ptr + (prow + 1) * BC + offs_c, G1)
        tl.store(gpart_ptr + (prow + 2) * BC + offs_c, G2)
        tl.store(gpart_ptr + (prow + 3) * BC + offs_c, G3)

    @triton.jit
    def _ic2pm_norm_bwd_vec(G, er_ptr, sc_ptr, eb, sb, k: tl.constexpr, offs_c, BC: tl.constexpr):
        e = tl.load(er_ptr + eb + k * BC + offs_c)
        nrm = tl.load(sc_ptr + sb + k)
        den = tl.load(sc_ptr + sb + 4 + k)
        dot = tl.sum(e * G, axis=0)
        nrm_s = tl.maximum(nrm, 1e-6)
        dv = tl.where(nrm >= 1e-6, (G - e * dot) / nrm_s, G / 1e-6)
        return dv / den

    @triton.jit
    def _ic2pm_finalize_bwd_kernel(
        gpart_ptr, er_ptr, sc_ptr, ds_ptr,
        NROWS,
        HAS_G: tl.constexpr,
        ACC: tl.constexpr,
        RB: tl.constexpr,
        BC: tl.constexpr,
    ):
        """Per-batch fixed-order `G` reduction + fallback routing + `F.normalize` bwd -> `dS (B, 4, C)`."""
        b = tl.program_id(0).to(tl.int64)
        offs_c = tl.arange(0, BC)
        G0 = tl.zeros([BC], ACC)
        G1 = tl.zeros([BC], ACC)
        G2 = tl.zeros([BC], ACC)
        G3 = tl.zeros([BC], ACC)
        if HAS_G:
            base = b * NROWS
            for r0 in range(0, NROWS, RB):
                rows = base + r0 + tl.arange(0, RB).to(tl.int64)
                rm = (r0 + tl.arange(0, RB)) < NROWS
                rp = (rows * 4)[:, None] * BC + offs_c[None, :]
                G0 += tl.sum(tl.load(gpart_ptr + rp, mask=rm[:, None], other=0.0), axis=0)
                G1 += tl.sum(tl.load(gpart_ptr + rp + BC, mask=rm[:, None], other=0.0), axis=0)
                G2 += tl.sum(tl.load(gpart_ptr + rp + 2 * BC, mask=rm[:, None], other=0.0), axis=0)
                G3 += tl.sum(tl.load(gpart_ptr + rp + 3 * BC, mask=rm[:, None], other=0.0), axis=0)
        sb = b * 16
        hfd = tl.load(sc_ptr + sb + 14)
        hbd = tl.load(sc_ptr + sb + 15)
        R0 = G0 + (1.0 - hfd) * G2
        R1 = G1 + (1.0 - hbd) * G3
        R2 = hfd * G2
        R3 = hbd * G3
        eb = b * 4 * BC
        tl.store(ds_ptr + eb + offs_c, _ic2pm_norm_bwd_vec(R0, er_ptr, sc_ptr, eb, sb, 0, offs_c, BC))
        tl.store(ds_ptr + eb + BC + offs_c, _ic2pm_norm_bwd_vec(R1, er_ptr, sc_ptr, eb, sb, 1, offs_c, BC))
        tl.store(ds_ptr + eb + 2 * BC + offs_c, _ic2pm_norm_bwd_vec(R2, er_ptr, sc_ptr, eb, sb, 2, offs_c, BC))
        tl.store(ds_ptr + eb + 3 * BC + offs_c, _ic2pm_norm_bwd_vec(R3, er_ptr, sc_ptr, eb, sb, 3, offs_c, BC))

    @triton.jit
    def _ic2pm_dsem_bwd_kernel(
        sem_ptr, dphi_ptr, daff_ptr, w_ptr,
        e_ptr, sc_ptr, ds_ptr, dsem_ptr,
        T, P, CHUNK, eps_rms, s_scale,
        C: tl.constexpr,
        RMS: tl.constexpr,
        HAS_DPHI: tl.constexpr,
        HAS_DAFF: tl.constexpr,
        ACC: tl.constexpr,
        BP: tl.constexpr,
        BC: tl.constexpr,
    ):
        """`dphi = dphi_in + sum_k g_k E_k + w_a dS_a + w_b dS_b` -> rms_norm / F.normalize backward -> `dsem`."""
        pid_c = tl.program_id(0)
        t = tl.program_id(1)
        b = tl.program_id(2)
        b64 = b.to(tl.int64)
        n64 = b64 * T + t
        offs_c = tl.arange(0, BC)
        cmask = offs_c < C
        eb = b64 * 4 * BC
        E0 = tl.load(e_ptr + eb + offs_c)
        E1 = tl.load(e_ptr + eb + BC + offs_c)
        E2 = tl.load(e_ptr + eb + 2 * BC + offs_c)
        E3 = tl.load(e_ptr + eb + 3 * BC + offs_c)
        if t == 0:
            dSa = tl.load(ds_ptr + eb + offs_c)
            dSb = tl.load(ds_ptr + eb + BC + offs_c)
        else:
            dSa = tl.load(ds_ptr + eb + 2 * BC + offs_c)
            dSb = tl.load(ds_ptr + eb + 3 * BC + offs_c)
        f0, f1, f01, f2, f3, f23 = _ic2pm_load_flags(sc_ptr, b64)
        p_start = pid_c * CHUNK
        for i in range(0, CHUNK, BP):
            offs_p = p_start + i + tl.arange(0, BP)
            pmask = offs_p < P
            m2 = pmask[:, None] & cmask[None, :]
            # scalar int64 tile base + int32 in-tile offsets (keeps 64-bit pointer math out of the [BP, BC] tile)
            tbase = (n64 * P + p_start + i) * C
            ptrs = tbase + (tl.arange(0, BP)[:, None] * C + offs_c[None, :])
            # 1) saved (bmm-rounded) pooling weights
            wrow = n64 * 2 * P + offs_p
            wa = tl.load(w_ptr + wrow, mask=pmask, other=0.0).to(ACC)
            wb = tl.load(w_ptr + wrow + P, mask=pmask, other=0.0).to(ACC)
            # 2) dphi accumulation
            if HAS_DPHI:
                dp = tl.load(dphi_ptr + ptrs, mask=m2, other=0.0).to(ACC)
            else:
                dp = tl.zeros([BP, BC], ACC)
            dp += wa[:, None] * dSa[None, :] + wb[:, None] * dSb[None, :]
            if HAS_DAFF:
                g0, g1, g2, g3 = _ic2pm_load_g(daff_ptr, n64, offs_p, pmask, P, f0, f1, f01, f2, f3, f23, ACC)
                dp += g0[:, None] * E0[None, :] + g1[:, None] * E1[None, :]
                dp += g2[:, None] * E2[None, :] + g3[:, None] * E3[None, :]
            # 3) norm backward
            x = tl.load(sem_ptr + ptrs, mask=m2, other=0.0).to(ACC)
            ss = tl.sum(x * x, axis=1)
            if RMS:
                r = 1.0 / tl.sqrt_rn(ss / C + eps_rms)
                dy = dp * s_scale
                dyx = tl.sum(dy * x, axis=1) / C
                dx = r[:, None] * dy - x * (r * r * r * dyx)[:, None]
            else:
                nrm = tl.sqrt(ss)
                nrm_s = tl.maximum(nrm, 1e-6)
                phi = x / nrm_s[:, None]
                dot = tl.sum(phi * dp, axis=1)
                dx = tl.where((nrm >= 1e-6)[:, None], (dp - phi * dot[:, None]) / nrm_s[:, None], dp / 1e-6)
            tl.store(dsem_ptr + ptrs, dx.to(dsem_ptr.dtype.element_ty), mask=m2)


_TL_DT: dict[torch.dtype, Any] = {}
if _HAS_TRITON:
    _TL_DT = {torch.float32: tl.float32, torch.float64: tl.float64, torch.bfloat16: tl.bfloat16, torch.float16: tl.float16}


def _tile_warps(BC: int) -> int:
    """Warps for the [BP, BC] tile kernels (8 for BC >= 128 keeps the FP32 dsem bwd at 0 spills)."""
    return _NW_TILE if BC <= 64 else max(_NW_TILE, 8)


def _launch_cfg(N: int, P: int, C: int, acc: torch.dtype, device: torch.device) -> tuple[int, int, int, int]:
    """(BP, BC, CHUNK, NCH): pixel tile, padded channels, per-program pixel chunk (>= ~2 CTAs/SM), chunks/frame."""
    BC = max(16, triton.next_power_of_2(C))
    BP = 64 if BC <= 64 else 32
    if acc == torch.float64:
        BP = max(16, BP // 2)
    n_sm = 148
    if device.type == "cuda":
        n_sm = int(torch.cuda.get_device_properties(device).multi_processor_count)
    n_tiles = triton.cdiv(P, BP)
    target_prog = 4 * n_sm
    tiles_per_prog = max(1, min(n_tiles, (N * n_tiles) // max(1, target_prog)))
    tiles_per_prog = min(tiles_per_prog, 16)
    CHUNK = tiles_per_prog * BP
    NCH = triton.cdiv(P, CHUNK)
    return BP, BC, CHUNK, NCH


def _canon_inputs(
    m_fg0: torch.Tensor, m_bg0: torch.Tensor, p1: torch.Tensor, u1: torch.Tensor, occ: torch.Tensor
) -> tuple[torch.Tensor, ...]:
    return tuple(t.detach().contiguous() for t in (m_fg0, m_bg0, p1, u1, occ))


def _ic2pm_fwd_triton(
    sem: torch.Tensor, m_fg0: torch.Tensor, m_bg0: torch.Tensor, p1: torch.Tensor, u1: torch.Tensor,
    occ: torch.Tensor, T: int, rms: bool, out_dt: torch.dtype, rnd: bool | None = None,
) -> tuple[torch.Tensor, ...]:
    rnd = bool(rms) if rnd is None else bool(rnd)
    N, H, W, C = sem.shape
    B = N // T
    P = H * W
    dev = sem.device
    acc = _acc_dtype(sem.dtype, out_dt)
    BP, BC, CHUNK, NCH = _launch_cfg(N, P, C, acc, dev)
    sem_c = sem.contiguous()
    mf, mb, p1c, u1c, occc = _canon_inputs(m_fg0, m_bg0, p1, u1, occ)
    phi = torch.empty((N, H, W, C), device=dev, dtype=out_dt)
    aff = torch.empty((N, 6, H, W), device=dev, dtype=out_dt)
    part = torch.empty((N * NCH * 2 * BC,), device=dev, dtype=acc)
    BLOCK_W = _W_BLOCK if P >= _W_BLOCK else max(16, triton.next_power_of_2(P))
    NBW = triton.cdiv(P, BLOCK_W)
    dpart = torch.empty((N * NBW * 2,), device=dev, dtype=acc)
    E = torch.empty((B, 4, BC), device=dev, dtype=acc)
    ER = torch.empty((B, 4, BC), device=dev, dtype=acc)
    SC = torch.empty((B, _SC_W), device=dev, dtype=acc)
    Wt = torch.empty((N, 2, H, W), device=dev, dtype=acc)
    ACC = _TL_DT[acc]
    eps_rms = 1e-12 / float(C)
    s_scale = float(float(C) ** -0.5)
    nw = _tile_warps(BC)
    ck = _ic2pm_weights_kernel[(NBW, T, B)](
        mf, mb, p1c, u1c, occc, Wt, dpart, T, H, W, NBW,
        ROUND=bool(rnd), W_DT=_TL_DT[out_dt], ACC=ACC, BLOCK=BLOCK_W, num_warps=4,
    )
    _record(f"weights_rnd{int(rnd)}_{out_dt}", ck)
    ck = _ic2pm_pool_fwd_kernel[(NCH, T, B)](
        sem_c, phi, Wt, part, T, P, CHUNK, NCH, eps_rms, s_scale,
        C=C, RMS=bool(rms), ACC=ACC, BP=BP, BC=BC, num_warps=nw,
    )
    _record(f"pool_fwd_rms{int(rms)}_{out_dt}_{BC}", ck)
    ck = _ic2pm_finalize_fwd_kernel[(B,)](
        part, dpart, E, ER, SC, T, NCH, NBW,
        RND=bool(rnd), OUT_DT=_TL_DT[out_dt], ACC=ACC, RB=_FIN_RB, BC=BC, num_warps=_FIN_NW,
    )
    _record(f"finalize_fwd_rnd{int(rnd)}_{out_dt}_{BC}", ck)
    ck = _ic2pm_aff_fwd_kernel[(triton.cdiv(P, BP), N)](
        phi, E, SC, aff, T, P,
        C=C, RND=bool(rnd), ACC=ACC, BP=BP, BC=BC, num_warps=nw,
    )
    _record(f"aff_fwd_rnd{int(rnd)}_{out_dt}_{BC}", ck)
    if BC != C:
        E = E[..., :C].contiguous()
        ER = ER[..., :C].contiguous()
    return phi, aff, E, ER, SC, Wt


def _pad_c(t: torch.Tensor, BC: int) -> torch.Tensor:
    C = int(t.shape[-1])
    if C == BC:
        return t.contiguous()
    return F.pad(t, (0, BC - C)).contiguous()


def _ic2pm_bwd_triton(
    dphi: torch.Tensor | None, daff: torch.Tensor | None, sem: torch.Tensor, Wt: torch.Tensor, E: torch.Tensor,
    ER: torch.Tensor, SC: torch.Tensor, phi: torch.Tensor, T: int, rms: bool,
) -> torch.Tensor:
    N, H, W, C = sem.shape
    B = N // T
    P = H * W
    dev = sem.device
    acc = E.dtype
    BP, BC, CHUNK, NCH = _launch_cfg(N, P, C, acc, dev)
    ACC = _TL_DT[acc]
    sem_c = sem.contiguous()
    Wc = Wt.contiguous()
    Ep = _pad_c(E, BC)
    ERp = _pad_c(ER, BC)
    SCc = SC.contiguous()
    dS = torch.empty((B, 4, BC), device=dev, dtype=acc)
    has_daff = daff is not None
    has_dphi = dphi is not None
    daff_c = daff.contiguous() if has_daff else sem_c
    dphi_c = dphi.contiguous() if has_dphi else sem_c
    phi_c = phi.contiguous()
    nw = _tile_warps(BC)
    if has_daff:
        gpart = torch.empty((N * NCH * 4 * BC,), device=dev, dtype=acc)
        ck = _ic2pm_gpool_bwd_kernel[(NCH, T, B)](
            phi_c, daff_c, SCc, gpart, T, P, CHUNK, NCH, C=C, ACC=ACC, BP=BP, BC=BC, num_warps=nw,
        )
        _record(f"gpool_bwd_{phi.dtype}_{daff_c.dtype}_{BC}", ck)
    else:
        gpart = dS
    ck = _ic2pm_finalize_bwd_kernel[(B,)](
        gpart, ERp, SCc, dS, T * NCH, HAS_G=has_daff, ACC=ACC, RB=_FIN_RB, BC=BC, num_warps=_FIN_NW,
    )
    _record(f"finalize_bwd_{acc}_{BC}", ck)
    dsem = torch.empty((N, H, W, C), device=dev, dtype=sem.dtype)
    # `Wt` already holds the bmm weights exactly as the forward used them (half-rounded only in bb0530a mode).
    ck = _ic2pm_dsem_bwd_kernel[(NCH, T, B)](
        sem_c, dphi_c, daff_c, Wc, Ep, SCc, dS, dsem,
        T, P, CHUNK, 1e-12 / float(C), float(float(C) ** -0.5),
        C=C, RMS=bool(rms), HAS_DPHI=has_dphi, HAS_DAFF=has_daff,
        ACC=ACC, BP=BP, BC=BC, num_warps=nw,
    )
    _record(f"dsem_bwd_rms{int(rms)}_{sem.dtype}_{BC}_dphi{int(has_dphi)}_daff{int(has_daff)}", ck)
    return dsem


# =============================================================================
# 4. Custom ops (exact `register_fake`, no aliasing) + autograd + AutocastCUDA
# =============================================================================


def _empty_fwd_outputs(
    sem: torch.Tensor, B: int, out_dt: torch.dtype, acc: torch.dtype
) -> tuple[torch.Tensor, ...]:
    N, H, W, C = sem.shape
    dev = sem.device
    return (
        torch.empty((N, H, W, C), device=dev, dtype=out_dt),
        torch.empty((N, 6, H, W), device=dev, dtype=out_dt),
        torch.empty((B, 4, C), device=dev, dtype=acc),
        torch.empty((B, 4, C), device=dev, dtype=acc),
        torch.empty((B, _SC_W), device=dev, dtype=acc),
        torch.empty((N, 2, H, W), device=dev, dtype=acc),
    )


def _check_shapes(sem, m_fg0, m_bg0, p1, u1, occ, T: int) -> int:
    if sem.ndim != 4:
        raise ValueError(f"sem must be NHWC 4D, got {tuple(sem.shape)}")
    N, H, W, _C = sem.shape
    if T <= 0 or N % T != 0:
        raise ValueError(f"N={N} not divisible by T={T}")
    B = N // T
    if tuple(m_fg0.shape) != (B, H, W) or tuple(m_bg0.shape) != (B, H, W):
        raise ValueError(f"prompt masks must be (B,H,W)=({B},{H},{W}), got {tuple(m_fg0.shape)}/{tuple(m_bg0.shape)}")
    if tuple(p1.shape) != (B, T, H, W) or tuple(u1.shape) != (B, T, H, W):
        raise ValueError(f"p1/u1 must be (B,T,H,W)=({B},{T},{H},{W}), got {tuple(p1.shape)}/{tuple(u1.shape)}")
    if tuple(occ.shape) != (B, T):
        raise ValueError(f"occ must be (B,T)=({B},{T}), got {tuple(occ.shape)}")
    return B


@torch.library.custom_op("gb300_ic2pm::proto_margin_fwd", mutates_args=())
def _ic2pm_fwd_op(
    sem: torch.Tensor,
    m_fg0: torch.Tensor,
    m_bg0: torch.Tensor,
    p1: torch.Tensor,
    u1: torch.Tensor,
    occ: torch.Tensor,
    T: int,
    rms: bool,
    out_dtype_code: int,
    half_round: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """`sem [N,H,W,C]` -> `(phi, proto_aff_6 [N,6,H,W], E [B,4,C], ER [B,4,C], SC [B,16], Wt [N,2,H,W])`.

    `E`/`ER`/`SC`/`Wt` are non-differentiable backward residuals (effective/raw prototypes, scalar stats + flags,
    bmm-rounded pooling weights).
    """
    B = _check_shapes(sem, m_fg0, m_bg0, p1, u1, occ, int(T))
    out_dt = _CODE_TO_DTYPE[int(out_dtype_code)]
    acc = _acc_dtype(sem.dtype, out_dt)
    N, H, W, C = sem.shape
    if N == 0 or H * W == 0 or C == 0:
        phi, aff, E, ER, SC, Wt = _empty_fwd_outputs(sem, B, out_dt, acc)
        E.zero_()
        ER.zero_()
        SC.zero_()
        SC[:, 4:8] = _DEN_EPS
        Wt.zero_()
        return phi, aff, E, ER, SC, Wt
    rnd = bool(rms) and bool(half_round)
    if _use_triton(sem):
        return _ic2pm_fwd_triton(sem, m_fg0, m_bg0, p1, u1, occ, int(T), bool(rms), out_dt, rnd)
    outs = _ic2pm_fwd_torch(sem, m_fg0, m_bg0, p1, u1, occ, int(T), bool(rms), out_dt, rnd)
    return tuple(o.contiguous() for o in outs)


@_ic2pm_fwd_op.register_fake
def _ic2pm_fwd_fake(sem, m_fg0, m_bg0, p1, u1, occ, T, rms, out_dtype_code, half_round):
    N = sem.shape[0]
    B = N // int(T)
    out_dt = _CODE_TO_DTYPE[int(out_dtype_code)]
    return _empty_fwd_outputs(sem, B, out_dt, _acc_dtype(sem.dtype, out_dt))


@torch.library.custom_op("gb300_ic2pm::proto_margin_bwd", mutates_args=())
def _ic2pm_bwd_op(
    dphi: torch.Tensor | None,
    daff: torch.Tensor | None,
    sem: torch.Tensor,
    Wt: torch.Tensor,
    E: torch.Tensor,
    ER: torch.Tensor,
    SC: torch.Tensor,
    phi: torch.Tensor,
    T: int,
    rms: bool,
) -> torch.Tensor:
    """Fused backward -> `dsem [N,H,W,C]` (sem dtype, contiguous)."""
    N, H, W, C = sem.shape
    if N == 0 or H * W == 0 or C == 0 or (dphi is None and daff is None):
        return torch.zeros((N, H, W, C), device=sem.device, dtype=sem.dtype)
    if _use_triton(sem):
        return _ic2pm_bwd_triton(dphi, daff, sem, Wt, E, ER, SC, phi, int(T), bool(rms))
    return _ic2pm_bwd_torch(dphi, daff, sem, Wt, E, ER, SC, phi, int(T), bool(rms)).contiguous()


@_ic2pm_bwd_op.register_fake
def _ic2pm_bwd_fake(dphi, daff, sem, Wt, E, ER, SC, phi, T, rms):
    return torch.empty(sem.shape, device=sem.device, dtype=sem.dtype)


def _ic2pm_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: Any) -> None:
    sem, _m_fg0, _m_bg0, _p1, _u1, _occ, T, rms, _code, _half_round = inputs
    phi, _aff, E, ER, SC, Wt = output
    ctx.T = int(T)
    ctx.rms = bool(rms)
    ctx.mark_non_differentiable(E, ER, SC, Wt)
    ctx.save_for_backward(sem, Wt, E, ER, SC, phi)


def _ic2pm_autograd_bwd(ctx: Any, dphi, daff, _dE, _dER, _dSC, _dW):
    sem, Wt, E, ER, SC, phi = ctx.saved_tensors
    if not ctx.needs_input_grad[0]:
        return (None,) * 10
    dsem = _ic2pm_bwd_op(
        dphi.contiguous() if dphi is not None else None,
        daff.contiguous() if daff is not None else None,
        sem, Wt, E, ER, SC, phi, ctx.T, ctx.rms,
    )
    return (dsem,) + (None,) * 9


_ic2pm_fwd_op.register_autograd(_ic2pm_autograd_bwd, setup_context=_ic2pm_setup_ctx)

_IC2PM_AUTOCAST_LIB = torch.library.Library("gb300_ic2pm", "IMPL")


def _ic2pm_fwd_ac(sem, m_fg0, m_bg0, p1, u1, occ, T, rms, out_dtype_code, half_round):
    # Dtypes are chosen explicitly by the wrapper from `torch.is_autocast_enabled("cuda")`; run the impl autocast-free.
    with torch.amp.autocast("cuda", enabled=False):
        return _ic2pm_fwd_op(sem, m_fg0, m_bg0, p1, u1, occ, T, rms, out_dtype_code, half_round)


def _ic2pm_bwd_ac(dphi, daff, sem, Wt, E, ER, SC, phi, T, rms):
    with torch.amp.autocast("cuda", enabled=False):
        return _ic2pm_bwd_op(dphi, daff, sem, Wt, E, ER, SC, phi, T, rms)


_IC2PM_AUTOCAST_LIB.impl("proto_margin_fwd", _ic2pm_fwd_ac, "AutocastCUDA")
_IC2PM_AUTOCAST_LIB.impl("proto_margin_bwd", _ic2pm_bwd_ac, "AutocastCUDA")


# =============================================================================
# 5. Public functional drop-in
# =============================================================================


def _compute_dtype_for(x: torch.Tensor) -> torch.dtype:
    """Same rule as upstream `_autocast_compute_dtype`."""
    if x.is_cuda and torch.is_autocast_enabled("cuda"):
        return torch.get_autocast_dtype("cuda")
    return x.dtype


def ic2_fused_proto_margin(
    sem_s8: torch.Tensor,
    m_fg0: torch.Tensor,
    m_bg0: torch.Tensor,
    p1_s8: torch.Tensor,
    u1_s8: torch.Tensor,
    occ_1: torch.Tensor,
    *,
    B: int,
    T: int,
    comp_dtype: torch.dtype | None = None,
    _force_rms: bool | None = None,
    variant: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Drop-in for the upstream proto section: returns `(phi_bhwc [B,T,H8,W8,C], proto_aff_6 [N,6,H8,W8])`.

    `variant` selects the upstream numerics (`None` -> auto-detect the live upstream via `ic2_upstream_variant()`):
    `"bb0530a"` emulates the half `bmm` rounding points, `"b6a1e0c"` keeps prototypes/sims in FP32 (half `phi` only).

    Inputs exactly as in upstream: `sem_s8 [N,C,H8,W8]` (any memory format), `m_fg0/m_bg0 [B,1,H8,W8]`,
    `p1_s8/u1_s8 [B,T,1,H8,W8]`, `occ_1 [B,T,1,1,1]`. `comp_dtype` defaults to the upstream autocast rule.
    """
    if comp_dtype is None:
        comp_dtype = _compute_dtype_for(sem_s8)
    N, C, H8, W8 = sem_s8.shape
    rms = bool(sem_s8.is_cuda and comp_dtype in (torch.bfloat16, torch.float16))
    if _force_rms is not None:
        rms = bool(_force_rms)
    sem_nhwc = sem_s8.permute(0, 2, 3, 1)
    if rms and sem_nhwc.dtype != comp_dtype:
        sem_nhwc = sem_nhwc.to(dtype=comp_dtype)
    sem_nhwc = sem_nhwc.contiguous()
    if variant is None:
        variant = ic2_upstream_variant()
    if variant not in ("bb0530a", "b6a1e0c"):
        raise ValueError(f"unknown upstream variant {variant!r}")
    phi, aff, _E, _ER, _SC, _Wt = _ic2pm_fwd_op(
        sem_nhwc,
        m_fg0.detach().reshape(B, H8, W8),
        m_bg0.detach().reshape(B, H8, W8),
        p1_s8.detach().reshape(B, T, H8, W8),
        u1_s8.detach().reshape(B, T, H8, W8),
        occ_1.detach().reshape(B, T),
        int(T),
        rms,
        _dtype_to_code(comp_dtype),
        bool(rms and variant == "bb0530a"),
    )
    return phi.view(B, T, H8, W8, C), aff


# =============================================================================
# 6. `DecoderIterCorr2Pass.forward` (`fast_v2=True`) with the fused proto section + patch / unpatch
# =============================================================================


def _ic2pm_iter_corr_2pass_forward(
    self: Any,
    f4_1: torch.Tensor,
    prompt_mask: torch.Tensor | None,
    occ_logits: torch.Tensor,
    *,
    B: int,
    T: int,
    ring_proto_fn: Any | None = None,
    query_only_last_n: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Upstream `DecoderIterCorr2Pass.forward` (`fast_v2=True`; bb0530a or b6a1e0c, auto-detected) with the proto section fused.

    Non-`fast_v2` modules (and disabled patches / eval suffix-only mode) defer to the previously bound forward (upstream / Gen 9 / wave-6).
    """
    use_suffix = (query_only_last_n is not None) and (0 < int(query_only_last_n) < T)
    if (
        use_suffix
        or not getattr(self, "fast_v2", False)
        or not _IC2PM_ENABLED
        or getattr(self, "_ic2pm_disabled", False)
        or getattr(self, "adj_s8_conv", None) is None
    ):
        extra: dict[str, Any] = {"ring_proto_fn": ring_proto_fn} if ring_proto_fn is not None else {}
        if query_only_last_n is not None:
            extra["query_only_last_n"] = query_only_last_n
        return self._orig_ic2pm_forward(f4_1, prompt_mask, occ_logits, B=B, T=T, **extra)

    from second_opt.vos.models import (
        _autocast_compute_dtype,
        _bilinear_keep_dtype,
        _corrupt_ic2_pass1_probs,
        _dual_area_max_prompt,
        _extract_s4_fg_bg_masks,
        _get_corr_kernels,
        _get_fused_gn,
        _seq_forward_zero_cat,
        _spatial_grad_mag,
    )

    N, _, H4, W4 = f4_1.shape
    comp_dtype = _autocast_compute_dtype(f4_1)
    f4_1_t = f4_1 if f4_1.dtype == comp_dtype else f4_1.to(dtype=comp_dtype)

    logits_s4_1 = self.pass1_mask_head(f4_1_t)
    p1_raw = torch.sigmoid(logits_s4_1.detach().float())
    p1_ent = p1_raw * (1.0 - p1_raw)
    p1_grad = _spatial_grad_mag(p1_raw)
    p_cues_8 = f4_1_t.new_zeros((N, 8, H4, W4))
    p_cues_8[:, 0:1] = p1_raw.to(dtype=comp_dtype)
    p_cues_8[:, 1:2] = p1_ent.to(dtype=comp_dtype)
    p_cues_8[:, 2:3] = p1_grad.to(dtype=comp_dtype)
    unc_logits_flat = _seq_forward_zero_cat(self.unc_head, f4_1_t, p_cues_8)
    u1_raw = torch.sigmoid(unc_logits_flat.detach().float())

    occ_p = torch.sigmoid(occ_logits.detach().float()).view(B, T, 1, 1, 1)
    occ_1 = torch.cat([torch.ones_like(occ_p[:, :1]), occ_p[:, 1:]], dim=1) if T > 1 else torch.ones_like(occ_p)

    if prompt_mask is not None:
        m0_s4_2ch = _dual_area_max_prompt(prompt_mask, H4, W4).float()
        m0_s4 = m0_s4_2ch[:, 0:1]
    else:
        m0_s4 = p1_raw.view(B, T, 1, H4, W4)[:, 0]

    p1_bt = p1_raw.view(B, T, 1, H4, W4)
    u1_bt = u1_raw.view(B, T, 1, H4, W4)
    if self.training and getattr(self, "_mem_corrupt_enabled", False) and T > 1:
        p1_bt = _corrupt_ic2_pass1_probs(
            p1_bt,
            getattr(self, "_mem_corrupt_prob_buf", None),
            noise_std=float(getattr(self, "_mem_corrupt_noise_std", 1.0)),
        )
    if T > 1:
        p1_eff = torch.cat([m0_s4.unsqueeze(1), p1_bt[:, 1:]], dim=1)
        u1_eff = torch.cat([torch.zeros_like(u1_bt[:, :1]), u1_bt[:, 1:]], dim=1)
    else:
        p1_eff = m0_s4.unsqueeze(1)
        u1_eff = torch.zeros_like(u1_bt)

    sem_s8 = self.s8_sem_proj(f4_1_t)
    H8, W8 = int(sem_s8.shape[-2]), int(sem_s8.shape[-1])

    if prompt_mask is not None:
        m_fg0, m_bg0 = _extract_s4_fg_bg_masks(prompt_mask, H8, W8)
    else:
        m_fg0 = sem_s8.new_zeros((B, 1, H8, W8), dtype=torch.float32)
        m_bg0 = sem_s8.new_ones((B, 1, H8, W8), dtype=torch.float32)

    p1_s8 = F.interpolate(p1_eff.reshape(N, 1, H4, W4), size=(H8, W8), mode="area").view(B, T, 1, H8, W8)
    u1_s8 = F.interpolate(u1_eff.reshape(N, 1, H4, W4), size=(H8, W8), mode="area").view(B, T, 1, H8, W8)

    # >>> fused: upstream proto section (rms_norm/normalize + 3 bmm prototype pools + sims + where masks) <<<
    variant = getattr(self, "_ic2pm_variant", None) or ic2_upstream_variant()
    phi_bhwc, proto_aff_6 = ic2_fused_proto_margin(
        sem_s8, m_fg0, m_bg0, p1_s8, u1_s8, occ_1, B=B, T=T, comp_dtype=comp_dtype, variant=variant
    )
    c_corr = int(phi_bhwc.shape[-1])

    phi_prev = torch.cat([phi_bhwc[:, :1], phi_bhwc[:, :-1]], dim=1).contiguous() if T > 1 else phi_bhwc
    ck = _get_corr_kernels()
    fgn = _get_fused_gn()
    k2 = (2 * self.radius + 1) ** 2
    if fgn is not None and hasattr(fgn, "triton_local_2d_corr_only") and phi_bhwc.is_cuda:
        c2d = fgn.triton_local_2d_corr_only(phi_bhwc, phi_prev, radius=self.radius)
    elif ck is not None and hasattr(ck, "triton_local_4d_corr") and phi_bhwc.is_cuda:
        _, c2d = ck.triton_local_4d_corr(phi_bhwc, phi_prev, radius=self.radius, return_c2d=True)
    else:
        r = self.radius
        ac_ctx = (
            torch.amp.autocast(device_type=phi_bhwc.device.type, enabled=False)
            if variant == "b6a1e0c"
            else contextlib.nullcontext()
        )
        with ac_ctx:
            pa_n = phi_bhwc.reshape(N, H8, W8, c_corr).permute(0, 3, 1, 2).float()
            pb_n = phi_prev.reshape(N, H8, W8, c_corr).permute(0, 3, 1, 2).float()
            pb_u = F.pad(pb_n, (r, r, r, r)).unfold(2, H8, 1).unfold(3, W8, 1)
            c2d_n = torch.einsum("nchw,ncuvhw->nuvhw", pa_n, pb_u).reshape(N, k2, H8, W8).to(dtype=comp_dtype)
        c2d = c2d_n.permute(0, 2, 3, 1).contiguous().reshape(B, T, H8, W8, k2)
    c2d_nchw = c2d.reshape(N, H8, W8, k2).permute(0, 3, 1, 2)
    e_adj = self.adj_s8_conv(c2d_nchw).to(dtype=comp_dtype)

    if ck is not None and hasattr(ck, "triton_ic2_c2d_stats_warp") and c2d.is_cuda:
        stats_3 = ck.triton_ic2_c2d_stats_warp(c2d, p1_s8, radius=self.radius, temp=10.0)
    else:
        r = self.radius
        c2d_nchw = c2d.reshape(N, H8, W8, k2).permute(0, 3, 1, 2).float()
        top2 = torch.topk(c2d_nchw, k=2, dim=1).values
        c2d_max = top2[:, 0:1]
        c2d_margin = top2[:, 0:1] - top2[:, 1:2]
        p1_prev_s8 = (
            torch.cat([p1_s8[:, :1], p1_s8[:, :-1]], dim=1).reshape(N, 1, H8, W8)
            if T > 1
            else p1_s8.reshape(N, 1, H8, W8)
        )
        p1_prev_u = F.pad(p1_prev_s8, (r, r, r, r)).unfold(2, H8, 1).unfold(3, W8, 1).reshape(N, k2, H8, W8)
        w_adj = torch.softmax(10.0 * c2d_nchw, dim=1)
        p1_warp_adj = (w_adj * p1_prev_u).sum(dim=1, keepdim=True)
        stats_3 = torch.cat([p1_warp_adj, c2d_max, c2d_margin], dim=1).to(dtype=comp_dtype)

    cat_s8_41 = torch.cat([e_adj, proto_aff_6.to(dtype=comp_dtype), stats_3.to(dtype=comp_dtype)], dim=1)
    if H4 == H8 * 2 and W4 == W8 * 2 and fgn is not None and hasattr(fgn, "triton_bilinear_2x") and cat_s8_41.is_cuda:
        up_41 = fgn.triton_bilinear_2x(cat_s8_41)
    else:
        up_41 = _bilinear_keep_dtype(cat_s8_41, size=(H4, W4))
    e_adj_s4 = up_41[:, :32]
    aux_s4_9 = up_41[:, 32:]

    p1_eff_flat = p1_eff.reshape(N, 1, H4, W4)
    u1_eff_flat = u1_eff.reshape(N, 1, H4, W4)
    occ_map = occ_1.reshape(N, 1, 1, 1).expand(N, 1, H4, W4)
    s4_cues_5 = torch.cat(
        [
            p1_eff_flat,
            p1_eff_flat * (1.0 - p1_eff_flat),
            u1_eff_flat,
            _spatial_grad_mag(p1_eff_flat),
            occ_map,
        ],
        dim=1,
    ).to(dtype=comp_dtype)
    delta_ring: torch.Tensor | None = None
    if ring_proto_fn is not None:
        ring_2, delta_ring = ring_proto_fn(f4_1_t, p1_eff_flat)
        ring_2 = ring_2.to(dtype=comp_dtype)
    else:
        ring_2 = f4_1_t.new_zeros((N, 2, H4, W4))
    tail_16 = torch.cat([aux_s4_9, s4_cues_5, ring_2], dim=1)
    delta_f4 = _seq_forward_zero_cat(self.iter_fb_s4, e_adj_s4, tail_16)

    gate_map = (0.25 + 0.75 * u1_eff_flat) * self._pass2_gate
    f4_2 = f4_1 + (gate_map.to(dtype=delta_f4.dtype) * delta_f4).to(dtype=f4_1.dtype)
    if delta_ring is not None:
        f4_2 = f4_2 + delta_ring.to(dtype=f4_1.dtype)

    return (
        f4_2,
        logits_s4_1.view(B, T, 1, H4, W4),
        unc_logits_flat.view(B, T, 1, H4, W4),
    )


_IC2PM_ENABLED: bool = True


def set_ic2_fused_proto_margin_enabled(enabled: bool) -> None:
    """Global kill-switch: when False, patched modules defer to their previous forward (bit-identical upstream)."""
    global _IC2PM_ENABLED
    _IC2PM_ENABLED = bool(enabled)


@dataclass
class IC2FusedProtoMarginPatchReport:
    patched: int = 0
    skipped_already_patched: int = 0
    skipped_not_fast_v2: int = 0
    rewrapped: int = 0


# Instance forwards known to route `fast_v2=True` to `type(self).forward` (bypassing any saved forward).
_BYPASSING_FORWARD_NAMES = frozenset({"_wave6_iter_corr_2pass_forward"})


def _is_ic2pm_forward(fn: Any) -> bool:
    return isinstance(fn, types.MethodType) and fn.__func__ is _ic2pm_iter_corr_2pass_forward


def _iter_unique_modules(model: nn.Module):
    raw: nn.Module = model
    while hasattr(raw, "module") or hasattr(raw, "_orig_mod"):
        raw = raw.module if hasattr(raw, "module") else raw._orig_mod
    seen: set[int] = set()
    for mod in raw.modules():
        orig = mod
        while hasattr(orig, "_orig_mod"):
            orig = orig._orig_mod
        if id(orig) in seen:
            continue
        seen.add(id(orig))
        yield orig


def patch_ic2_fused_proto_margin(model: nn.Module) -> IC2FusedProtoMarginPatchReport:
    """Wrap every `fast_v2=True` `DecoderIterCorr2Pass` forward (outermost; composes with Gen 9 / wave-6 patches)."""
    from second_opt.vos.models import DecoderIterCorr2Pass

    rep = IC2FusedProtoMarginPatchReport()
    variant = ic2_upstream_variant()  # prime eagerly at patch time (never first-called under Dynamo tracing)
    for orig in _iter_unique_modules(model):
        if not isinstance(orig, DecoderIterCorr2Pass):
            continue
        orig._ic2pm_variant = variant
        if hasattr(orig, "_orig_ic2pm_forward"):
            cur = orig.__dict__.get("forward", None)
            if (
                not _is_ic2pm_forward(cur)
                and isinstance(cur, types.MethodType)
                and getattr(cur.__func__, "__name__", "") in _BYPASSING_FORWARD_NAMES
            ):
                # A later wave-6 patch bypasses us for fast_v2: re-wrap outermost (wave-6 stays reachable below).
                orig._orig_ic2pm_forward = cur
                orig.forward = types.MethodType(_ic2pm_iter_corr_2pass_forward, orig)
                orig._ic2pm_disabled = False
                rep.rewrapped += 1
            elif getattr(orig, "_ic2pm_disabled", False):
                orig._ic2pm_disabled = False
                rep.patched += 1
            else:
                rep.skipped_already_patched += 1
            continue
        if not getattr(orig, "fast_v2", False):
            rep.skipped_not_fast_v2 += 1
            continue
        orig._orig_ic2pm_forward = orig.forward
        orig.forward = types.MethodType(_ic2pm_iter_corr_2pass_forward, orig)
        rep.patched += 1
    return rep


def unpatch_ic2_fused_proto_margin(model: nn.Module) -> int:
    """Restore the previously bound forward on every patched module; returns the number restored."""
    restored = 0
    for orig in _iter_unique_modules(model):
        if hasattr(orig, "_orig_ic2pm_forward"):
            cur = orig.__dict__.get("forward", None)
            if not _is_ic2pm_forward(cur):
                # Another patch wrapped us afterwards and holds our forward: disable in place (defer to previous).
                orig._ic2pm_disabled = True
                restored += 1
                continue
            prev = orig._orig_ic2pm_forward
            del orig._orig_ic2pm_forward
            if isinstance(prev, types.MethodType) and prev.__func__ is getattr(type(orig), "forward", None):
                if "forward" in orig.__dict__:
                    del orig.__dict__["forward"]
            else:
                orig.forward = prev
            restored += 1
    return restored


__all__ = [
    "IC2FusedProtoMarginPatchReport",
    "ic2_upstream_variant",
    "get_ic2pm_compiled_kernels",
    "ic2_fused_proto_margin",
    "ic2_proto_margin_upstream_reference",
    "patch_ic2_fused_proto_margin",
    "set_ic2_fused_proto_margin_enabled",
    "unpatch_ic2_fused_proto_margin",
]
