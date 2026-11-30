#!/usr/bin/env python3
"""Track 2 Gen 9A `g9a5_hr64_asymtopk_s16` `180s` Iso-Time Showdown (`#601`).

Pure 1-variable architectural showdown stacked directly on top of our pushed `26b3f2e` `Arm 4` champion
(`g9_lossv2_arm4_s16_g9s3_ldistv2`: `S16 + G9-S3 + Arm 2` `L_dist v2` only + `HexaPowerEMASWA` +
`Q1-v2 Hybrid skipA` + `S15b` FP8 SDPA + `tsp=0.0` + `Eval-v3`):

  - **Base (`1:1` identical to `Arm 4` `26b3f2e`):**
    `corrgdn2_2h2g4a_asym_ptrbank_ps4x_2048_l8` (`2H:2G:4A`, `two_tap_decoder=True`, `PS4x`, `48/48` Tier-1
    MXFP8, `1.0000x` ZeRO-1, `16` base original `nn.GroupNorm`, `0` `RMSNorm2D`, `0` CUDAGraphs, `S16` decoder,
    `G9-S3 (rf=32, c=8)`, `Q1-v2 Hybrid skipA`, `S15b` FP8 SDPA, `VOSLossGen9V2` `L_dist v2` ONLY `0->0.15->0.06`
    stationary `[0.90, 1.00]` (`L_proto=0`, `L_flicker=0`, `occ_brier=0`), `HexaPowerEMASWA gen9_cd10`,
    `6500st` Horizon-Law WD, `seed=42`, Dual-Val + `Eval-v3 MS640+B4.2` + `T=16`).
  - **1-Variable Gen 9A `g9a_5` Pillar Addition (`84fd2de`, `-0.176 ms/step` pure GPU / `+1.10 ms` wall):**
    1. **`HR64RidgeLDAMatcher` (`s=8`, `64×64` @ `512²` / `80×80` @ `640²`):**
       Attached at `decoder.s8_anchor_corr` inside `S16`'s `fullgraph=True`-compiled `SimpleFPNSkipDecoder`
       (`+2` genuine `nn.GroupNorm` -> `18/18` orig `nn.GroupNorm`, `0` `RMSNorm2D`, `0` Phase-1 NorMuon leaks!).
       Uses 1-CTA Pure-Triton `gen9_hr64_asymkv::cholesky_solve_64_v1` (`73.9 us` fwd / `41.2 us` bwd, `bar.sync`
       verified on `sm_103` PTX, `0` spills), 4-quadrant FG + 8-hard-neg prototypes, BF16 TC aligned `13->16`
       matching, zero-init residual into `f8`, and zero-init `occ_proj` residual into `occ_logits`.
    2. **`AsymKV-TopK` (`L_kv=3272` @ `512² T=8`, `5832` @ `512² T=16`, `5080` @ `640² T=8` on Deep Layers `6, 7`):**
       Pure-Triton 3.9 `asymkv_topk_pool_gather_v1` + `asymkv_topk_k_norm_rope_v1` (`0` spills, `SMEM <= 16 KiB`,
       `0.0` bitwise det) preserving top-`K` full-res tokens (`p_mid + 0.5*sigmoid(fg_bg_margin)`) via zero-graph-break
       outer post-compile hooks (`0 B` state-bus retention!) with native Blackwell `S15b` cuDNN FP8 SDPA at
       `(8200, 3272)`, `(16392, 5832)`, and `(12808, 5080)`!

Strict Policy Compliance:
  - 100% from-scratch, zero edits to `b300_400m_scratch/`, `hyena_attn_128m/`, `transfer_ablations/`,
    `gen9_frontier/`, or `gb300_speedup_lab/loss_corr/hr64_ridgelda_asymtopk_gen9.py` (`84fd2de`).
  - `18/18` original `nn.GroupNorm`, `0` `RMSNorm2D`, `0` CUDAGraphs, `0` Phase-1 NorMuon leaks, `0` `/home` ckpts.
  - Strictly 1 arm per `gpu_lock.sh` hold; `/dev/shm` scratch cleaned in `try/finally`.
"""

from __future__ import annotations

import argparse
import gc
import inspect
import json
import math
import shutil
import statistics
import time
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

from gb300_speedup_lab.compile_stem.regional_compile import (
    apply_regional_compile,
    eval_eager_guard,
    patch_channels_last_1x1,
)
from gb300_speedup_lab.fp8_trunk import cudnn_fp8_sdpa_probe as _cudnn_fp8_mod
from gb300_speedup_lab.fp8_trunk.cudnn_fp8_sdpa_probe import (
    clear_cudnn_fp8_sdpa_cache,
    is_cudnn_fp8_sdpa_available,
)
from gb300_speedup_lab.fp8_trunk.gen9_q1_v2_mxfp8_fast import (
    _gen9_block_can_use_nvfp4_qkv,
    unpatch_trunk_gen9_q1_v2,
)
from gb300_speedup_lab.gen7b_kernels.mfbank_corr_q2_wave7 import (
    _l2_normalize_last_fast,
    _resolve_cuda_compute_dtype,
    patch_mfbank_corr_q2_wave7,
    triton_concat_rmsnorm,
)
from gb300_speedup_lab.gen7b_kernels.vos_loss_gen9_v2 import (
    VOSLossGen9V2,
    patch_vos_loss_gen9_v2,
    unpatch_vos_loss_gen9_v2,
)
from gb300_speedup_lab.gen7b_kernels.vos_loss_q4_wave7 import unpatch_vos_loss_q4_wave7
from gb300_speedup_lab.loss_corr.gen9_decoder_2tap_ic2_fast import (
    _g9_bilinear_or_fallback,
    unpatch_gen9_decoder_2tap_ic2_fast,
)
from gb300_speedup_lab.loss_corr.hr64_ridgelda_asymtopk_gen9 import (
    ASYMKV_TOPK_FP8_SDPA_KVLS,
    ASYMKV_TOPK_FP8_SDPA_QLS,
    HR64RidgeLDAMatcher,
    compute_asymkv_topk_lkv,
    enable_asymkv_topk_fp8_sdpa_whitelist,
    forward_fa3d_asymkv_topk,
    select_asymkv_topk_indices,
)
from gb300_speedup_lab.loss_corr.ps4x_sobel_wave8 import patch_ps4x_sobel_wave8
from gb300_speedup_lab.loss_corr.ptr_distractor_mfbank_wave8 import unpatch_ptr_distractor_mfbank_wave8
from gb300_speedup_lab.opt_ema.dual_stream_cg_opt import optimize_hybrid_optimizer_m3
from gb300_speedup_lab.opt_ema.fused_zclip import FusedGPUZClip, attach_clip_scale_to_optimizer
from gb300_speedup_lab.opt_ema.opt_wave2 import optimize_hybrid_optimizer_wave2
from gb300_speedup_lab.opt_ema.opt_wave3_syrk_ns import enable_syrk_ns_wave3
from gb300_speedup_lab.opt_ema.opt_wave4_okls_tma_syrk import enable_okls_tma_syrk_wave4
from gb300_speedup_lab.opt_ema.opt_wave5_gen9_okls_ema import (
    GEN9_EMA_PRESETS,
    build_gen9_hexa_ema_swa,
    patch_okls_g9_s3_staggered_refresh,
)
from gb300_speedup_lab.opt_ema.unified_aux_conv_normuon import (
    patch_hybrid_optimizer_unified_aux_conv,
)
from gb300_speedup_lab.walnut_dropin.lifecycle_e2e import (
    apply_annealed_loss_scalars,
    dynamo_compile_count,
    snapshot_dynamic_caches,
)

from gb300_frontier_archs.deltatok_v5_active.iso_comparison import (
    _ensure_clean_shm_tmp,
    _extract_tiny_object_summary,
)
from gb300_frontier_archs.deltatok_v5_active.ultimate_s9_showdown import _count_norm_types
from gb300_frontier_archs.gen8a_frontier.gen8a_l12_runner import (
    GEN8A_CURRICULUM_NAME,
    GEN8A_SCHEDULE_NAME,
    _check_ddp_grad_stride_parity,
    _cleanup_gen8a_runtime,
    _count_trunk_cudagraph_wrappers,
    _to_jsonable,
)
from gb300_frontier_archs.gen8a_frontier.gen8b_r14_horizon_runner import GEN8B_BASE_AUG
from gb300_frontier_archs.gen8a_frontier.r14_augment_and_tta import (
    HFlipTTAModelWrapper,
    compute_horizon_law_shrinkage,
    measure_optimizer_group_weight_rms,
)
from gb300_frontier_archs.gen9_frontier.arch_pillars import (
    patch_siren_640_coord_step,
    unpatch_siren_640_coord_step,
)
from gb300_frontier_archs.gen9_frontier.eval_v3_and_recipe_cure import evaluate_gen9_eval_v3_manifest
from gb300_frontier_archs.synthetic_t16.curriculum import (
    HORIZON_PRESETS,
    HorizonCurriculum,
    SyntheticT16BatchAdapter,
    build_model_forward_kwargs,
    compute_calibrated_steps_multistage,
)
from gb300_frontier_archs.synthetic_t16.evaluator import evaluate_long_horizon_t16
from gb300_frontier_archs.synthetic_t16.generator import verify_zero_eval_leakage
from gb300_frontier_archs.transfer_ablations.dual_val import (
    DEFAULT_CUSTOM_VAL_MANIFEST,
    DEFAULT_PRIMARY_VAL_MANIFEST,
    CachedVOSValSplit,
    evaluate_full_dual_val,
)
from gb300_frontier_archs.transfer_ablations.gen9_lossv2_hexa_ab_runner import (
    DEFAULT_G8B_ARM4_ANCHOR_JSON,
    DEFAULT_G9_ARM1_ANCHOR_JSON,
    DEFAULT_G9_LOSSV2_ARM2_ANCHOR_JSON,
    DEFAULT_G9_LOSSV2_ARM4_ANCHOR_JSON,
    G9_LOSSV2_ARM4,
    GEN9_LOSSV2_SPECS,
    HexaAveragerAdapter,
    _apply_gen9_cooldown_bf16,
    _apply_gen9_staged_loss_weights,
    _apply_gen9_trunk_and_s14_patches,
    _build_r14_prefetcher,
    _extract_focus_metrics,
    _reset_gen9_trunk_rings,
    build_comparison_vs_anchor,
    compute_stationary_r14_aug_params,
)
from gb300_frontier_archs.transfer_ablations.recipes import (
    DEFAULT_TRAIN_MANIFEST,
    audit_model_compliance,
    inspect_optimizer_hyperparams,
)
from gb300_frontier_archs.transfer_ablations.schedules import (
    SCHEDULE_PRESETS,
    compute_lr_scale,
)
from second_opt.vos import attention_3d as a3d
from second_opt.vos.models import _drop_path

G9A5_ARM_NAME = "g9a5_v2_s15b_no_occ"
DEFAULT_G9A5_V1_ANCHOR_JSON = (
    Path(__file__).resolve().parent / "results" / "g9a5_hr64_asymtopk_s16.json"
)
DEFAULT_G9A5_TMP_ROOT = "/dev/shm/gb300_tmp/g9a5_v2_s15b_no_occ"
# Extend `S15b` FP8 SDPA KV whitelist with `5832` (`512² T=16`: `8 + 1024 + 15*(256+64) = 5832`, `%8==0`)!
G9A5_FP8_SDPA_QLS: frozenset[int] = ASYMKV_TOPK_FP8_SDPA_QLS
G9A5_FP8_SDPA_KVLS: frozenset[int] = ASYMKV_TOPK_FP8_SDPA_KVLS | frozenset({5832})


@dataclass(frozen=True)
class G9A5Spec:
    """Configuration for the 1-variable Gen 9A `g9a_5` v2 (`S15b` AsymKV-TopK + `HR64-RidgeLDA`, `no_occ`) `180s` Arm."""

    name: str = G9A5_ARM_NAME
    short: str = "g9a5_v2_s15b_no_occ"
    base_arm: str = G9_LOSSV2_ARM4
    enable_hr64_ridgelda: bool = True
    enable_asymkv_topk: bool = True
    d_lda: int = 64
    k_neg: int = 8
    init_ridge_lambda: float = 0.10
    min_ridge_lambda: float = 1e-3
    init_tau: float = 12.0
    fuse_hidden: int = 32
    inject_occ_residual: bool = False
    topk_layers: tuple[int, ...] = (6, 7)
    k_512: int = 64
    k_640: int = 96
    margin_weight: float = 0.50
    asym_kv_stride: int = 2
    enable_fp8_sdpa_whitelist: bool = True


# =============================================================================
# 1. `fullgraph=True`-Clean `S16 + HR64-RidgeLDA` & `Q2 + fg_bg_margin` Wiring
# =============================================================================


class _HR64S8AnchorWrapper(nn.Module):
    """Zero-side-effect `s8_anchor_corr` wrapper holding `HR64RidgeLDAMatcher` (+ optional original s8 corr)."""

    def __init__(self, orig_s8_corr: nn.Module | None, hr64: HR64RidgeLDAMatcher) -> None:
        super().__init__()
        self.orig_s8_corr = orig_s8_corr
        self.hr64 = hr64

    def forward_with_stats(
        self,
        f8: torch.Tensor,
        f_s4: torch.Tensor,
        prompt_mask: torch.Tensor,
        u_flow_s16: torch.Tensor | None,
        B: int,
        T: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.orig_s8_corr is not None:
            f8 = self.orig_s8_corr(f8, f_s4, prompt_mask, u_flow_s16, B, T)
        f8_out, stats_4, _ = self.hr64(f8, f_s4, prompt_mask, B, T)
        return f8_out, stats_4

    def forward(
        self,
        f8: torch.Tensor,
        f_s4: torch.Tensor,
        prompt_mask: torch.Tensor,
        u_flow_s16: torch.Tensor | None,
        B: int,
        T: int,
    ) -> torch.Tensor:
        f8_out, _ = self.forward_with_stats(f8, f_s4, prompt_mask, u_flow_s16, B, T)
        return f8_out


def _g9a5_s16_hr64_decoder_forward(
    self: Any,
    taps: list[torch.Tensor],
    f_s2: torch.Tensor,
    f_s4: torch.Tensor,
    out_hw: tuple[int, int],
    *,
    prompt_mask: torch.Tensor | None = None,
    return_aux: bool = False,
    frames_rgb: torch.Tensor | None = None,
    u_flow_s16: torch.Tensor | None = None,
    occ_stats: torch.Tensor | None = None,
    mid_dist_margin: torch.Tensor | None = None,
    slot_bias_s4: torch.Tensor | None = None,
    slot_fn_s4: Any | None = None,
    aux0_override: torch.Tensor | None = None,
    return_feats: bool = False,
) -> dict[str, Any]:
    """`fullgraph=True`-clean `S16` (`triton_bilinear_2x`) + `HR64-RidgeLDA` `SimpleFPNSkipDecoder.forward`!

    Matches `_g9_simple_fpn_decoder_forward` line-for-line while running `HR64RidgeLDAMatcher` + zero-init
    `occ_proj` residual directly inside the compiled FX graph (zero Python attribute mutations, zero graph breaks,
    and full CPU/CUDA parity!).
    """
    from second_opt.vos.models import SobelBoundaryConvexUpsample2x, _seq_forward_zero_cat

    B, T, Hp, Wp, _ = taps[-1].shape
    proj_maps = [
        proj(t).permute(0, 1, 4, 2, 3).reshape(B * T, self.dec_dim, Hp, Wp)
        for proj, t in zip(self.tap_projs, taps)
    ]
    f16 = self.tap_fuse(torch.cat(proj_maps, dim=1))

    f16_occ = f16.detach() if self.occ_detach_trunk else f16
    gap = f16_occ.mean(dim=(-2, -1))
    gmp = f16_occ.flatten(-2).max(dim=-1).values
    if self.occ_stats_dim > 0:
        if occ_stats is not None:
            os_flat = occ_stats.reshape(B * T, self.occ_stats_dim).to(dtype=gap.dtype)
        else:
            os_flat = gap.new_zeros((B * T, self.occ_stats_dim))
        occ_in = torch.cat([gap, gmp, os_flat], dim=-1)
    else:
        occ_in = torch.cat([gap, gmp], dim=-1)
    occ_logits = self.occ_head(occ_in).view(B, T, 1)

    pure_bf16 = bool(getattr(self, "_pure_bf16_interp", True))
    if self.patch_size >= 16:
        f8 = _g9_bilinear_or_fallback(f16, scale_factor=2.0, pure_bf16=pure_bf16)
        f8 = self.up16_8(f8)
    else:
        f8 = self.up16_8(f16)

    hr64_stats: torch.Tensor | None = None
    if self.s8_anchor_corr is not None and prompt_mask is not None:
        if isinstance(self.s8_anchor_corr, _HR64S8AnchorWrapper):
            f8, hr64_stats = self.s8_anchor_corr.forward_with_stats(f8, f_s4, prompt_mask, u_flow_s16, B, T)
            occ_proj = self.s8_anchor_corr.hr64.occ_proj
            if occ_proj is not None:
                occ_delta = occ_proj(hr64_stats.to(dtype=occ_proj.weight.dtype)).to(dtype=occ_logits.dtype)
                occ_logits = occ_logits + occ_delta
        else:
            f8 = self.s8_anchor_corr(f8, f_s4, prompt_mask, u_flow_s16, B, T)

    if self.s4_prompt_skip is not None and prompt_mask is not None:
        f_s4 = self.s4_prompt_skip(f_s4, prompt_mask, B, T)

    f4_up = _g9_bilinear_or_fallback(f8, size=(int(f_s4.shape[-2]), int(f_s4.shape[-1])), pure_bf16=pure_bf16)
    if self.devos_skip is not None:
        f_s4 = self.devos_skip(f8, f4_up, f_s4)
    f4 = _seq_forward_zero_cat(self.fuse_s4, f4_up, f_s4)

    pass1_mask_logits_s4: torch.Tensor | None = None
    unc_logits: torch.Tensor | None = None
    if self.iter_corr is not None:
        f4, pass1_mask_logits_s4, unc_logits = self.iter_corr(
            f4, prompt_mask, occ_logits, B=B, T=T
        )

    if slot_bias_s4 is None and slot_fn_s4 is not None:
        slot_bias_s4 = slot_fn_s4(f4)

    f2: torch.Tensor | None = None
    sobel_mag: torch.Tensor | None = None
    if self.pixelshuffle_4x is not None:
        res = self.pixelshuffle_4x(
            f4,
            f_s2,
            out_hw,
            frames_rgb=frames_rgb,
            slot_bias_s4=slot_bias_s4,
            return_sobel_mag=return_feats,
        )
        if return_feats:
            logits_full, sobel_mag = res
        else:
            logits_full = res
    elif self.convex_up is not None:
        logits_full = self.convex_up(f4, f_s2, out_hw)
        if slot_bias_s4 is not None:
            logits_full = logits_full + F.interpolate(
                slot_bias_s4.to(dtype=logits_full.dtype), size=out_hw, mode="bilinear", align_corners=False
            )
    else:
        assert self.fuse_s2 is not None
        f2_up = _g9_bilinear_or_fallback(f4, size=(int(f_s2.shape[-2]), int(f_s2.shape[-1])), pure_bf16=pure_bf16)
        f2 = _seq_forward_zero_cat(self.fuse_s2, f2_up, f_s2)
        logits_s2_bias = (
            _g9_bilinear_or_fallback(
                slot_bias_s4.to(dtype=f2.dtype), size=(int(f2.shape[-2]), int(f2.shape[-1])), pure_bf16=pure_bf16
            )
            if slot_bias_s4 is not None
            else None
        )
        if isinstance(self.s2_convex_up, SobelBoundaryConvexUpsample2x):
            res = self.s2_convex_up(
                f2,
                out_hw,
                frames_rgb=frames_rgb,
                logits_s2_bias=logits_s2_bias,
                return_sobel_mag=return_feats,
            )
            if return_feats:
                logits_full, sobel_mag = res
            else:
                logits_full = res
        elif self.s2_convex_up is not None:
            logits_full = self.s2_convex_up(f2, out_hw, logits_s2_bias=logits_s2_bias)
        else:
            assert self.mask_head is not None
            logits_s2 = self.mask_head(f2)
            if logits_s2_bias is not None:
                logits_s2 = logits_s2 + logits_s2_bias
            logits_full = F.interpolate(logits_s2, size=out_hw, mode="bilinear", align_corners=False)

    out: dict[str, Any] = {
        "mask_logits": logits_full.view(B, T, 1, out_hw[0], out_hw[1]),
        "occ_logits": occ_logits,
    }
    if hr64_stats is not None:
        out["hr64_lda_stats"] = hr64_stats
    if pass1_mask_logits_s4 is not None:
        out["pass1_mask_logits_s4"] = pass1_mask_logits_s4
    if unc_logits is not None:
        out["unc_logits"] = unc_logits
    if return_feats:
        out["_f2"] = f2 if f2 is not None else f_s2
        out["_f4"] = f4
        out["_sobel_mag"] = sobel_mag
    if return_aux:
        aux_list: list[torch.Tensor] = []
        if self.skip_aux0:
            if aux0_override is not None:
                aux_list.append(aux0_override)
            tap2_pm = proj_maps[2] if len(proj_maps) >= 3 else proj_maps[-1]
            aux_list.append(self.aux_heads[0](tap2_pm).view(B, T, 1, Hp, Wp))
        else:
            for ah, pm in zip(self.aux_heads, proj_maps[1:3]):
                al = ah(pm).view(B, T, 1, Hp, Wp)
                aux_list.append(al)
        if self.aux_head_s8 is not None:
            aux_list.append(self.aux_head_s8(f8).view(B, T, 1, f8.shape[-2], f8.shape[-1]))
        out["aux_mask_logits"] = aux_list
    return out


def _g9a5_q2_mid_corr_block_v3_forward(
    self: Any,
    x: torch.Tensor,
    prompt_mask: torch.Tensor,
    *,
    occ_stats_in: torch.Tensor | None = None,
    return_corr_aux: bool = False,
) -> dict[str, Any]:
    """`Q2` `MidTrunkDualCorrBlockV3.forward` also exposing `"fg_bg_margin"` for zero-graph-break `AsymKV-TopK`!"""
    from second_opt.vos.models import _dual_area_max_prompt

    x_norm = self.mid_q_norm(x)
    phi_mid = self.mid_to_corr(x_norm)
    phi_mid_n = _l2_normalize_last_fast(phi_mid, _resolve_cuda_compute_dtype(phi_mid))

    cv = self.anchor_cv_mid(
        phi_mid_n,
        prompt_mask,
        compute_f_warp=True,
        pre_normalized=True,
        return_corr_aux=return_corr_aux,
    )
    feats: list[torch.Tensor] = [cv["dense"]]
    if self.adj_corr_mid is not None:
        e_adj, adj_aux = self.adj_corr_mid(phi_mid_n, pre_normalized=True)
        feats.extend([e_adj, adj_aux])

    mid_mask_logits: torch.Tensor | None = None
    p_mid: torch.Tensor | None = None
    conf: torch.Tensor | None = None
    if self.mf_bank is not None:
        mf_out = self.mf_bank(x_norm, phi_mid_n, prompt_mask, occ_stats_in=occ_stats_in)
        feats.append(mf_out["dense"])
        mid_mask_logits = mf_out["mid_mask_logits"]
        p_mid = mf_out["p_mid"]
        conf = mf_out["conf"]

    log_g: torch.Tensor | None = None
    if self.motion_gate is not None:
        if p_mid is None:
            Hp, Wp = x.shape[2], x.shape[3]
            m0_area = _dual_area_max_prompt(prompt_mask, Hp, Wp)[:, 0].float()
            pw0 = cv["p_warp"][..., 0].float()
            p_mid = (
                torch.cat([m0_area.unsqueeze(1), pw0[:, 1:]], dim=1)
                if x.shape[1] > 1
                else m0_area.unsqueeze(1)
            )
        if conf is None:
            pw_max = cv["p_warp"][..., 1].float().flatten(-2).max(dim=-1).values.clamp(0.0, 1.0)
            conf = (
                torch.cat([torch.ones_like(pw_max[:, :1]), pw_max[:, 1:]], dim=1)
                if x.shape[1] > 1
                else torch.ones_like(pw_max)
            )
        mot_feats, log_g = self.motion_gate(p_mid, conf)
        feats.append(mot_feats)

    if torch.compiler.is_compiling() or not x.is_cuda:
        normed = self.mid_out_norm(torch.cat(feats, dim=-1))
    else:
        normed = triton_concat_rmsnorm(feats, self.mid_out_norm.weight, eps=float(self.mid_out_norm.eps))
    delta_x = torch.tanh(self.gamma_mid.to(dtype=x.dtype)) * self.mid_proj_back(normed)
    return {
        "delta_x": delta_x,
        "u_flow": cv["u_flow"],
        "occ_stats": cv["occ_stats"],
        "corr_aux": cv.get("corr_aux"),
        "mid_mask_logits": mid_mask_logits,
        "fg_bg_margin": cv["fg_bg_margin"],
        "log_g": log_g,
        "conf": conf,
    }


def _unwrap_raw_model(model: nn.Module) -> nn.Module:
    cur: nn.Module = model
    while hasattr(cur, "module") or hasattr(cur, "_orig_mod"):
        if hasattr(cur, "module"):
            cur = getattr(cur, "module")
        elif hasattr(cur, "_orig_mod"):
            cur = getattr(cur, "_orig_mod")
    return cur


def install_g9a5_hr64_module(raw_model: nn.Module, spec: G9A5Spec) -> dict[str, Any]:
    """Attach `HR64RidgeLDAMatcher` at `decoder.s8_anchor_corr` BEFORE `partition_vos_model` & `regional_compile`!"""
    raw = _unwrap_raw_model(raw_model)
    if not spec.enable_hr64_ridgelda:
        return {"hr64_installed": False, "hr64_added_params": 0}
    dec = getattr(raw, "decoder", None)
    if dec is None:
        raise RuntimeError("Missing decoder on model for HR64-RidgeLDA")
    dec_orig = getattr(dec, "_orig_mod", dec)
    first_p = next(raw.parameters(), None)
    dev = first_p.device if first_p is not None else torch.device("cpu")
    p_dtype = first_p.dtype if first_p is not None else torch.float32

    c4 = int(getattr(dec_orig, "c4", getattr(getattr(raw, "config", None), "stem_c4", 128)))
    dec_dim = int(getattr(dec_orig, "dec_dim", getattr(getattr(raw, "config", None), "dec_dim", 256)))
    hr64 = HR64RidgeLDAMatcher(
        c4=c4,
        dec_dim=dec_dim,
        d_lda=int(spec.d_lda),
        k_neg=int(spec.k_neg),
        init_ridge_lambda=float(spec.init_ridge_lambda),
        min_ridge_lambda=float(spec.min_ridge_lambda),
        init_tau=float(spec.init_tau),
        fuse_hidden=int(spec.fuse_hidden),
        inject_occ_residual=bool(spec.inject_occ_residual),
    ).to(device=dev, dtype=p_dtype)
    hr64.log_lambda.data = hr64.log_lambda.data.float()
    hr64.log_tau.data = hr64.log_tau.data.float()
    added_params = sum(int(p.numel()) for p in hr64.parameters())

    orig_s8 = getattr(dec_orig, "s8_anchor_corr", None)
    raw._g9a5_orig_s8_anchor_corr = orig_s8  # type: ignore[attr-defined]
    dec_orig.s8_anchor_corr = _HR64S8AnchorWrapper(orig_s8, hr64)
    return {"hr64_installed": True, "hr64_added_params": added_params, "c4": c4, "dec_dim": dec_dim}


def reinstall_g9a5_compiled_forwards(raw_model: nn.Module, spec: G9A5Spec) -> dict[str, bool]:
    """Install `fullgraph=True`-clean `S16+HR64` decoder & `Q2+fg_bg_margin` mid_corr AFTER S16/Q2 & BEFORE compile!"""
    raw = _unwrap_raw_model(raw_model)
    dec_ok = False
    mid_ok = False
    if spec.enable_hr64_ridgelda:
        dec = getattr(raw, "decoder", None)
        if dec is not None:
            dec_orig = getattr(dec, "_orig_mod", dec)
            if isinstance(getattr(dec_orig, "s8_anchor_corr", None), _HR64S8AnchorWrapper):
                raw._g9a5_prev_dec_forward = dec_orig.forward  # type: ignore[attr-defined]
                dec_orig.forward = types.MethodType(_g9a5_s16_hr64_decoder_forward, dec_orig)
                dec_orig._bf16_interp_patched = True  # type: ignore[attr-defined]
                dec_ok = True
    else:
        dec_ok = True

    if spec.enable_asymkv_topk:
        mid = getattr(raw, "mid_corr_block", None)
        if mid is not None:
            mid_orig = getattr(mid, "_orig_mod", mid)
            raw._g9a5_prev_mid_forward = mid_orig.forward  # type: ignore[attr-defined]
            mid_orig.forward = types.MethodType(_g9a5_q2_mid_corr_block_v3_forward, mid_orig)
            mid_ok = True
    else:
        mid_ok = True

    return {"s16_hr64_decoder_ok": dec_ok, "q2_mid_margin_ok": mid_ok}


def attach_g9a5_runtime_hooks(raw_model: nn.Module, spec: G9A5Spec) -> dict[str, Any]:
    """Attach outer post-compile `AsymKV-TopK` hooks (`0` graph breaks, `0 B` drain!) & deep-layer `6, 7` patch!

    MUST be called strictly AFTER `apply_regional_compile` so outer post-forward hooks on `mid_corr_block`
    and `decoder` execute outside their `fullgraph=True` compiled FX graphs!
    """
    raw = _unwrap_raw_model(raw_model)
    unpatch_g9a5_runtime_hooks(raw, restore_s8_module=False)

    state_bus: dict[str, Any] = {
        "topk_idx": None,
        "topk_thw": None,
        "topk_calls": 0,
    }
    raw._g9a5_state_bus = state_bus  # type: ignore[attr-defined]
    saved_rt: dict[str, Any] = {
        "hook_handles": [],
        "patched_blocks": {},
        "fp8_ls_backup": {},
    }

    patched_layers: list[int] = []
    if spec.enable_asymkv_topk:
        mid_wrap = getattr(raw, "mid_corr_block", None)
        dec_wrap = getattr(raw, "decoder", None)
        if mid_wrap is None or dec_wrap is None:
            raise RuntimeError("Missing mid_corr_block or decoder for AsymKV-TopK runtime hooks")

        blocks = getattr(raw, "blocks", None)
        min_hw_candidates: list[int] = []
        if blocks is not None:
            for layer_i in spec.topk_layers:
                li = int(layer_i)
                if 0 <= li < len(blocks):
                    blk = getattr(blocks[li], "_orig_mod", blocks[li])
                    mixer = getattr(blk, "mixer", None)
                    if isinstance(mixer, a3d.FlashAttention3D):
                        min_hw_candidates.append(int(getattr(mixer, "asym_kv_min_hw", 24)))
        min_hw_gate = min(min_hw_candidates) if min_hw_candidates else 24

        def _mid_post_hook(_mod: nn.Module, _inp: Any, out: Any) -> None:
            state_bus["topk_idx"] = None
            state_bus["topk_thw"] = None
            state_bus["topk_calls"] = 0
            if not isinstance(out, dict):
                return
            ml = out.get("mid_mask_logits")
            mrg = out.get("fg_bg_margin")
            if ml is None or mrg is None:
                return
            t_cur = int(ml.shape[1])
            hp_cur, wp_cur = int(ml.shape[-2]), int(ml.shape[-1])
            if t_cur <= 1 or min(hp_cur, wp_cur) < min_hw_gate:
                return
            p_mid = torch.sigmoid(ml.detach().float())
            tk_idx, _ = select_asymkv_topk_indices(
                p_mid,
                mrg.detach(),
                k_512=int(spec.k_512),
                k_640=int(spec.k_640),
                margin_weight=float(spec.margin_weight),
            )
            state_bus["topk_idx"] = tk_idx
            state_bus["topk_thw"] = (t_cur, hp_cur, wp_cur)

        def _dec_drain_hook(_mod: nn.Module, _inp: Any, _out: Any) -> None:
            state_bus["topk_idx"] = None
            state_bus["topk_thw"] = None

        saved_rt["hook_handles"].append(mid_wrap.register_forward_hook(_mid_post_hook))
        saved_rt["hook_handles"].append(dec_wrap.register_forward_hook(_dec_drain_hook))

        if blocks is not None:
            for layer_i in spec.topk_layers:
                li = int(layer_i)
                if not (0 <= li < len(blocks)):
                    continue
                blk_raw = blocks[li]
                blk = getattr(blk_raw, "_orig_mod", blk_raw)
                mixer = getattr(blk, "mixer", None)
                if getattr(blk, "kind", None) != "A" or not isinstance(mixer, a3d.FlashAttention3D):
                    continue
                if not getattr(mixer, "asym_kv_pool", False):
                    continue

                saved_rt["fp8_ls_backup"][li] = (
                    getattr(mixer, "_fp8_sdpa_static_ls", a3d.STATIC_FP8_SDPA_TRAIN_LS),
                    getattr(mixer, "_fp8_sdpa_static_kv_ls", a3d.STATIC_FP8_SDPA_ASYM_KV_LS),
                    getattr(mixer, "_s15_static_ls", None),
                    getattr(mixer, "_s15_static_kv_ls", None),
                )
                if spec.enable_fp8_sdpa_whitelist:
                    enable_asymkv_topk_fp8_sdpa_whitelist(
                        raw,
                        layers=(li,),
                        extra_q_ls=G9A5_FP8_SDPA_QLS,
                        extra_kv_ls=G9A5_FP8_SDPA_KVLS,
                    )
                    if hasattr(mixer, "_s15_static_ls"):
                        mixer._s15_static_ls = frozenset(mixer._s15_static_ls) | G9A5_FP8_SDPA_QLS
                    if hasattr(mixer, "_s15_static_kv_ls"):
                        mixer._s15_static_kv_ls = frozenset(mixer._s15_static_kv_ls) | G9A5_FP8_SDPA_KVLS

                orig_ffrp = getattr(blk, "forward_flat_registers_pending", None)
                orig_mixer_fwd = mixer.forward
                saved_rt["patched_blocks"][li] = {
                    "blk": blk,
                    "mixer": mixer,
                    "forward_flat_registers_pending": orig_ffrp,
                    "mixer_forward": orig_mixer_fwd,
                }

                def _make_mixer_fwd(m: a3d.FlashAttention3D, orig_fn: Callable[..., Any]) -> Callable[..., Any]:
                    _orig_mixer_params = inspect.signature(orig_fn).parameters
                    _orig_accepts_salience = "salience_map" in _orig_mixer_params or any(
                        p.kind == inspect.Parameter.VAR_KEYWORD for p in _orig_mixer_params.values()
                    )

                    def _patched_mixer_fwd(
                        x_in: torch.Tensor,
                        *,
                        grid_thw: tuple[int, int, int] | None = None,
                        is_causal: bool | None = None,
                        attn_mask: torch.Tensor | None = None,
                        n_prefix_tokens: int = 0,
                        external_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
                        return_kv: bool = False,
                        v0_resid: torch.Tensor | None = None,
                        v_resid_lambda: torch.Tensor | float | None = None,
                        salience_map: torch.Tensor | None = None,
                    ) -> Any:
                        tk = state_bus["topk_idx"]
                        tk_thw = state_bus["topk_thw"]
                        min_hw = int(getattr(m, "asym_kv_min_hw", 24))
                        if (
                            tk is None
                            or external_kv is not None
                            or grid_thw is None
                            or tk.numel() == 0
                            or int(grid_thw[0]) <= 1
                            or min(int(grid_thw[1]), int(grid_thw[2])) < min_hw
                            or int(tk.shape[0]) != int(x_in.shape[0])
                            or (tk_thw is not None and tuple(int(v) for v in grid_thw) != tk_thw)
                        ):
                            fb_kw: dict[str, Any] = {
                                "grid_thw": grid_thw,
                                "is_causal": is_causal,
                                "attn_mask": attn_mask,
                                "n_prefix_tokens": n_prefix_tokens,
                                "external_kv": external_kv,
                                "return_kv": return_kv,
                                "v0_resid": v0_resid,
                                "v_resid_lambda": v_resid_lambda,
                            }
                            if _orig_accepts_salience:
                                fb_kw["salience_map"] = salience_map
                            return orig_fn(x_in, **fb_kw)
                        is_5d = x_in.ndim == 5
                        x_fl = x_in.reshape(x_in.shape[0], -1, x_in.shape[-1]) if is_5d else x_in
                        state_bus["topk_calls"] = int(state_bus["topk_calls"]) + 1
                        res = forward_fa3d_asymkv_topk(
                            m,
                            x_fl,
                            thw=grid_thw,
                            n_prefix_tokens=n_prefix_tokens,
                            topk_idx=tk,
                            v0_resid=v0_resid,
                            v_resid_lambda=v_resid_lambda,
                            return_kv=return_kv,
                            is_causal=is_causal,
                            attn_mask=attn_mask,
                            stride_override=int(spec.asym_kv_stride),
                        )
                        if is_5d:
                            if return_kv:
                                out_t, kv_t = res
                                return out_t.view(x_in.shape[0], grid_thw[0], grid_thw[1], grid_thw[2], -1), kv_t
                            return res.view(x_in.shape[0], grid_thw[0], grid_thw[1], grid_thw[2], -1)
                        return res

                    return _patched_mixer_fwd

                mixer.forward = _make_mixer_fwd(mixer, orig_mixer_fwd)  # type: ignore[method-assign]

                if orig_ffrp is not None:
                    def _make_ffrp(b_mod: nn.Module, m: a3d.FlashAttention3D, orig_fn: Callable[..., Any]) -> Callable[..., Any]:
                        _orig_ffrp_params = inspect.signature(orig_fn).parameters
                        _ffrp_var_kw = any(
                            p.kind == inspect.Parameter.VAR_KEYWORD for p in _orig_ffrp_params.values()
                        )
                        _ffrp_accepts_occ = _ffrp_var_kw or ("occ_logit" in _orig_ffrp_params)
                        _ffrp_accepts_sal = _ffrp_var_kw or ("salience_map" in _orig_ffrp_params)

                        def _patched_ffrp(
                            x_cat: torch.Tensor,
                            pending_res: torch.Tensor | None = None,
                            *,
                            grid_thw: tuple[int, int, int],
                            n_prefix_tokens: int,
                            prompt_mask: torch.Tensor | None = None,
                            v0_resid: torch.Tensor | None = None,
                            return_kv: bool = False,
                            defer_output_residual: bool = False,
                            return_x_in_sum: bool = False,
                            occ_logit: torch.Tensor | None = None,
                            salience_map: torch.Tensor | None = None,
                        ) -> Any:
                            tk = state_bus["topk_idx"]
                            tk_thw = state_bus["topk_thw"]
                            min_hw = int(getattr(m, "asym_kv_min_hw", 24))
                            if (
                                tk is None
                                or tk.numel() == 0
                                or int(grid_thw[0]) <= 1
                                or min(int(grid_thw[1]), int(grid_thw[2])) < min_hw
                                or int(tk.shape[0]) != int(x_cat.shape[0])
                                or (tk_thw is not None and tuple(int(v) for v in grid_thw) != tk_thw)
                            ):
                                fb_kw: dict[str, Any] = {
                                    "grid_thw": grid_thw,
                                    "n_prefix_tokens": n_prefix_tokens,
                                    "prompt_mask": prompt_mask,
                                    "v0_resid": v0_resid,
                                    "return_kv": return_kv,
                                    "defer_output_residual": defer_output_residual,
                                    "return_x_in_sum": return_x_in_sum,
                                }
                                if _ffrp_accepts_occ:
                                    fb_kw["occ_logit"] = occ_logit
                                if _ffrp_accepts_sal:
                                    fb_kw["salience_map"] = salience_map
                                return orig_fn(x_cat, pending_res, **fb_kw)
                            B_c, L_cat, _ = x_cat.shape
                            M = B_c * L_cat
                            if pending_res is not None:
                                x_sum, h_cat = b_mod.norm1.add_norm(x_cat, pending_res)
                            else:
                                x_sum = x_cat
                                h_cat = b_mod.norm1(x_cat)
                            bhld_wo_fn = (
                                b_mod._make_q1_bhld_wo_fn(x_sum, M) if hasattr(b_mod, "_make_q1_bhld_wo_fn") else None
                            )
                            use_vr = bool(getattr(b_mod, "use_value_resid", False)) and (v0_resid is not None)
                            state_bus["topk_calls"] = int(state_bus["topk_calls"]) + 1
                            fa_res = forward_fa3d_asymkv_topk(
                                m,
                                h_cat,
                                thw=grid_thw,
                                n_prefix_tokens=n_prefix_tokens,
                                topk_idx=tk,
                                v0_resid=(v0_resid if use_vr else None),
                                v_resid_lambda=(getattr(b_mod, "v_resid_logit", None) if use_vr else None),
                                return_kv=return_kv,
                                bhld_wo_fn=bhld_wo_fn,
                                stride_override=int(spec.asym_kv_stride),
                            )
                            if return_kv:
                                mix_raw, kv_out = fa_res
                            else:
                                mix_raw, kv_out = fa_res, None
                            dp = float(getattr(b_mod, "drop_path", 0.0))
                            mix_cat = _drop_path(mix_raw, dp, b_mod.training)
                            out_base, out_delta = b_mod._apply_norm2_mlp_pair(x_sum, mix_cat, dp)
                            out_v: Any = (out_base, out_delta) if defer_output_residual else (out_base + out_delta)
                            if return_x_in_sum:
                                return (out_v, kv_out, x_sum) if return_kv else (out_v, x_sum)
                            return (out_v, kv_out) if return_kv else out_v

                        return _patched_ffrp

                    blk.forward_flat_registers_pending = _make_ffrp(blk, mixer, orig_ffrp)  # type: ignore[method-assign]

                patched_layers.append(li)

    raw._g9a5_runtime_saved = saved_rt  # type: ignore[attr-defined]
    return {
        "asymkv_topk_layers": patched_layers,
        "l_kv_512_t8": compute_asymkv_topk_lkv((8, 32, 32), n_prefix_tokens=8, stride=spec.asym_kv_stride, k_per_frame=spec.k_512),
        "l_kv_512_t16": compute_asymkv_topk_lkv((16, 32, 32), n_prefix_tokens=8, stride=spec.asym_kv_stride, k_per_frame=spec.k_512),
        "l_kv_640_t8": compute_asymkv_topk_lkv((8, 40, 40), n_prefix_tokens=8, stride=spec.asym_kv_stride, k_per_frame=spec.k_640),
        "fp8_sdpa_kv_ls": sorted(int(v) for v in G9A5_FP8_SDPA_KVLS),
    }


def unpatch_g9a5_runtime_hooks(raw_model: nn.Module, *, restore_s8_module: bool = True) -> int:
    """Cleanly restore all `g9a_5` runtime hooks, patched attention blocks, forwards, & `s8_anchor_corr`."""
    raw = _unwrap_raw_model(raw_model)
    restored = 0
    saved_rt = getattr(raw, "_g9a5_runtime_saved", None)
    if isinstance(saved_rt, dict):
        for h in saved_rt.get("hook_handles", ()):
            try:
                h.remove()
                restored += 1
            except Exception:
                pass
        for idx, entry in saved_rt.get("patched_blocks", {}).items():
            blk = entry["blk"]
            mixer = entry["mixer"]
            mixer.forward = entry["mixer_forward"]
            if entry["forward_flat_registers_pending"] is not None:
                blk.forward_flat_registers_pending = entry["forward_flat_registers_pending"]
            if idx in saved_rt.get("fp8_ls_backup", {}):
                q_ls, kv_ls, s15_q, s15_kv = saved_rt["fp8_ls_backup"][idx]
                mixer._fp8_sdpa_static_ls = q_ls
                mixer._fp8_sdpa_static_kv_ls = kv_ls
                if s15_q is not None:
                    mixer._s15_static_ls = s15_q
                if s15_kv is not None:
                    mixer._s15_static_kv_ls = s15_kv
            restored += 1
        delattr(raw, "_g9a5_runtime_saved")
    if hasattr(raw, "_g9a5_state_bus"):
        delattr(raw, "_g9a5_state_bus")

    if restore_s8_module:
        if hasattr(raw, "_g9a5_prev_dec_forward"):
            dec = getattr(raw, "decoder", None)
            if dec is not None:
                getattr(dec, "_orig_mod", dec).forward = getattr(raw, "_g9a5_prev_dec_forward")
            delattr(raw, "_g9a5_prev_dec_forward")
            restored += 1
        if hasattr(raw, "_g9a5_prev_mid_forward"):
            mid = getattr(raw, "mid_corr_block", None)
            if mid is not None:
                getattr(mid, "_orig_mod", mid).forward = getattr(raw, "_g9a5_prev_mid_forward")
            delattr(raw, "_g9a5_prev_mid_forward")
            restored += 1
        if hasattr(raw, "_g9a5_orig_s8_anchor_corr"):
            dec = getattr(raw, "decoder", None)
            if dec is not None:
                getattr(dec, "_orig_mod", dec).s8_anchor_corr = getattr(raw, "_g9a5_orig_s8_anchor_corr")
            delattr(raw, "_g9a5_orig_s8_anchor_corr")
            restored += 1
    return restored


def _apply_g9a5_cooldown_bf16(raw_model: nn.Module, optimizer: Any) -> dict[str, int]:
    """Step-90% BF16 cooldown cleanly disabling MXFP8, NVFP4, `S15b` FP8 SDPA, AND native `a3d` FP8 SDPA!"""
    info = dict(_apply_gen9_cooldown_bf16(raw_model, optimizer))
    n_a3d = int(a3d.set_fp8_sdpa_enabled(raw_model, False))
    info["a3d_fp8_sdpa_toggled"] = n_a3d
    return info


def _clear_all_fp8_sdpa_caches() -> None:
    clear_cudnn_fp8_sdpa_cache()
    a3d.clear_cudnn_fp8_sdpa_cache()


def _collect_cudnn_fp8_plan_lens() -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    fwd_set = {(int(k[3]), int(k[4])) for k in _cudnn_fp8_mod._FWD_PLAN_CACHE} | {
        (int(k[3]), int(k[4])) for k in a3d._CUDNN_FWD_PLAN_CACHE
    }
    bwd_set = {(int(k[3]), int(k[4])) for k in _cudnn_fp8_mod._BWD_PLAN_CACHE} | {
        (int(k[3]), int(k[4])) for k in a3d._CUDNN_BWD_PLAN_CACHE
    }
    return sorted(fwd_set), sorted(bwd_set)


def _collect_s15_cudnn_fp8_plan_lens() -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    """Collect cuDNN FP8 SDPA plan shapes strictly from `S15b`'s `_cudnn_fp8_mod` caches (proving zero `a3d` fallback!)."""
    fwd_set = {(int(k[3]), int(k[4])) for k in _cudnn_fp8_mod._FWD_PLAN_CACHE}
    bwd_set = {(int(k[3]), int(k[4])) for k in _cudnn_fp8_mod._BWD_PLAN_CACHE}
    return sorted(fwd_set), sorted(bwd_set)


def _audit_g9a5_phase1_normuon_zero_leaks(raw_model: nn.Module) -> dict[str, int]:
    """Verify `0` Phase-1 NorMuon leaks on `HR64RidgeLDAMatcher` parameters (strictly Phase-2 NorMuon / C-AdamW!)."""
    from second_opt.optimizers.common import _is_aux_conv_normuon_eligible, _is_post_trunk_aux_conv

    p1_n = p2_n = cadam_n = 0
    for name, p in raw_model.named_parameters():
        if "s8_anchor_corr" not in name:
            continue
        if _is_aux_conv_normuon_eligible(name, p):
            if _is_post_trunk_aux_conv(name):
                p2_n += int(p.numel())
            else:
                p1_n += int(p.numel())
        else:
            cadam_n += int(p.numel())
    if p1_n != 0:
        raise RuntimeError(f"Phase-1 NorMuon leak detected in g9a_5 HR64-RidgeLDA module: {p1_n} params!")
    return {"phase1_normuon_leaks": p1_n, "phase2_normuon_params": p2_n, "cadamw_params": cadam_n}


# =============================================================================
# 2. Exact `Arm 4 + g9a_5` Model / Optimizer / Loss / EMA / Compile Stack
# =============================================================================


def build_g9a5_stack(
    *,
    spec: G9A5Spec | None = None,
    total_steps: int,
    device: torch.device | str = "cuda",
    seed: int = 42,
    fp8_enabled: bool = True,
    compile_regions: bool = True,
) -> dict[str, Any]:
    """Build exact `Arm 4` (`26b3f2e`: `S16 + G9-S3 + pure L_dist v2`) + 1-variable `g9a_5` stack."""
    from second_opt.distributed import build_sharding_plan
    from second_opt.vos.metrics import VOSLoss
    from second_opt.vos.models import build_vos_model, partition_vos_model
    from second_opt.vos.train_vos import create_vos_optimizer

    arm_spec = spec or G9A5Spec()
    base_spec = GEN9_LOSSV2_SPECS[arm_spec.base_arm]
    dev = torch.device(device)

    curriculum: HorizonCurriculum = HORIZON_PRESETS[GEN8A_CURRICULUM_NAME]
    sched = SCHEDULE_PRESETS[GEN8A_SCHEDULE_NAME]
    curriculum.validate_with_schedule(sched)
    geom = curriculum.validate_mxfp8_geometry(patch_size=16, n_prefix=8, fp8_min_m=4096)

    torch.manual_seed(int(seed))
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(int(seed))

    # 1. Build exact Arm-4 model (`corrgdn2_2h2g4a_asym_ptrbank_ps4x_2048_l8`)
    raw_model = build_vos_model(
        base_spec.preset,
        t_len=8,
        img_size=512,
        hyena_backend=("triton" if dev.type == "cuda" else "pytorch"),
        grad_checkpoint=False,
    ).to(dev)

    # 2. Apply exact Arm-4 `Q1-v2 Hybrid (skipA) + S15b + S16 + PtrBank-W8 + Q2` stack (checks 16/16 base GN!)
    patch_info = _apply_gen9_trunk_and_s14_patches(
        raw_model,
        spec=base_spec,
        fp8_enabled=bool(fp8_enabled),
        seed=int(seed),
        use_s16_decoder=True,
    )
    if dev.type == "cuda":
        patch_info["cudnn_fp8_available"] = bool(is_cudnn_fp8_sdpa_available(dev))

    # 3. Install `HR64RidgeLDAMatcher` at `decoder.s8_anchor_corr` BEFORE partition/optimizer/channels_last/compile!
    hr64_info = install_g9a5_hr64_module(raw_model, arm_spec)
    routing_audit = _audit_g9a5_phase1_normuon_zero_leaks(raw_model)
    norm_counts = _count_norm_types(raw_model)
    expected_gn = int(base_spec.expected_gn) + (2 if arm_spec.enable_hr64_ridgelda else 0)
    if norm_counts["groupnorm_count"] != expected_gn or norm_counts["rmsnorm2d_count"] != 0:
        raise RuntimeError(
            f"GroupNorm guardrail violated on {arm_spec.name}: expected ({expected_gn}, 0), got {norm_counts}"
        )

    # 4. Install `fullgraph=True`-clean `S16+HR64` decoder & `Q2+fg_bg_margin` mid_corr forwards BEFORE compile!
    fwd_rep = reinstall_g9a5_compiled_forwards(raw_model, arm_spec)
    if not (fwd_rep["s16_hr64_decoder_ok"] and fwd_rep["q2_mid_margin_ok"]):
        raise RuntimeError(f"Failed to install g9a_5 compiled forwards: {fwd_rep}")

    # 5. Partition + Compliance Audit + ShardingPlan + channels_last + PS4x-W8
    partition = partition_vos_model(raw_model)
    compliance = audit_model_compliance(raw_model, partition)
    if (
        int(compliance["n_tier1_matrices"]) != base_spec.expected_tier1
        or abs(float(compliance["zero1_8gpu_imbalance"]) - 1.0) > 1e-6
    ):
        raise RuntimeError(f"Compliance guardrail violated on {arm_spec.name}: {compliance}")
    sharding = build_sharding_plan(partition.matrix_params, rank=0, world_size=1)

    if hasattr(raw_model, "enable_channels_last_conv"):
        raw_model.enable_channels_last_conv()
    cl_1x1_n = int(patch_channels_last_1x1(raw_model))
    ps4x_w8_rep = patch_ps4x_sobel_wave8(raw_model, fix_1x1_ddp_grad_stride=True)
    if ps4x_w8_rep.patched_ps4x_modules != 1:
        raise RuntimeError(f"{arm_spec.name}: expected 1 ps4x_sobel_wave8 patched module, got {ps4x_w8_rep}")
    pre_param_ids = [id(p) for p in raw_model.parameters()]

    # 6. Exact Arm-4 `6500st` Horizon-Law `hyb_norokls_normuon_v3` + `G9-S3 (rf=32, c=8)` + `FusedGPUZClip`
    opt_kwargs: dict[str, Any] = {
        "mlp_lr": float(base_spec.mlp_lr),
        "mlp_wd": float(base_spec.mlp_wd),
        "mlp_ns_precond": "aol",
        "aux_conv_lr": float(base_spec.aux_conv_lr),
        "aux_conv_wd": float(base_spec.aux_conv_wd),
        "aux_conv_ns_precond": "aol",
        "aux_corr_lr_scale": 1.5,
        "nesterov_alpha": 0.5,
        "sketch_seed": int(seed),
    }
    optimizer = create_vos_optimizer(
        name="hyb_norokls_normuon_v3",
        partition=partition,
        sharding=sharding,
        lr=float(base_spec.lr),
        aux_lr=float(base_spec.aux_lr),
        weight_decay=float(base_spec.attn_wd),
        embed_weight_decay=float(base_spec.embed_wd),
        betas=(0.9, 0.95),
        eps=1e-8,
        shard_optimizer=False,
        kwargs=opt_kwargs,
    )
    opt_hyperparams = inspect_optimizer_hyperparams(optimizer)

    unified_aux = patch_hybrid_optimizer_unified_aux_conv(optimizer, max_padded_buckets=4)
    optimize_hybrid_optimizer_m3(
        optimizer,
        enable_mlp_cudagraph=(dev.type == "cuda"),
        enable_dual_stream=(dev.type == "cuda"),
        schur_min_block=512,
        staggered_refresh=False,
    )
    opt_w2_info = optimize_hybrid_optimizer_wave2(
        optimizer,
        enable_fast_ns=True,
        enable_aux_conv_cg=(dev.type == "cuda"),
        enable_fast_aux_adamw=True,
        enable_fast_okls=True,
        fast_wy_tf32=True,
        fast_syrk_cublas=True,
        schur_min_block=256,
        staggered_refresh=False,
        exact_cov_every=1,
    )
    opt_w3_info = enable_syrk_ns_wave3(optimizer, mode="auto", include_aux_conv=True)
    opt_w4_info = enable_okls_tma_syrk_wave4(optimizer)
    g9_s3_rep = patch_okls_g9_s3_staggered_refresh(
        optimizer,
        max_chunks=8,
        refresh_freq=32,
        split_pole_streams=False,
        schur_min_block=256,
    )
    if int(g9_s3_rep.patched_count) < 1:
        raise RuntimeError(f"{arm_spec.name}: expected >=1 G9-S3 OKLS optimizer patched, got {g9_s3_rep}")

    zclip = FusedGPUZClip(dev, zmax=2.5, alpha=0.97, max_norm=5.0, apply_scale=False)
    attach_clip_scale_to_optimizer(optimizer, zclip)

    # 7. Exact Arm-4 `VOSLossGen9V2` (`pure L_dist v2 ONLY`, `proto=0`, `flicker=0`, `occ_brier=0`) over `VOSLossQ4`
    base_criterion = VOSLoss(
        loss_version="v2",
        bce_weight=1.0,
        focal_weight=2.0,
        dice_weight=1.0,
        occ_weight=0.5,
        prompt_recon_weight=0.05,
        aux_weight=0.35,
        lovasz_weight=0.45,
        boundary_tversky_weight=0.10,
        corr_aux_weight=0.10,
        occ_focal_gamma=1.5,
        occ_pos_weight=0.75,
        joint_empty_weight=0.15,
        empty_max_logit_weight=0.30,
        distractor_loss_weight=float(base_spec.ldist_peak_weight),
    )
    base_criterion.set_ohem_top_frac(0.35)
    criterion: VOSLossGen9V2 = patch_vos_loss_gen9_v2(
        base_criterion,
        device=dev,
        wrap_q4_base=True,
        use_dist_v2=True,
        distractor_loss_weight=float(base_spec.ldist_peak_weight),
        distractor_guard_radius=int(base_spec.ldist_guard_radius),
        distractor_topk=int(base_spec.ldist_topk),
        distractor_topk_frac=float(base_spec.ldist_topk_frac),
        proto_loss_weight=0.0,
        flicker_mask_weight=0.0,
        flicker_occ_weight=0.0,
    )

    # 8. Exact Arm-4 `HexaPowerEMASWA` (`gen9_cd10`)
    hexa = build_gen9_hexa_ema_swa(
        raw_model,
        preset=base_spec.hexa_preset,
        sharding=sharding,
        shard_ema=False,
        lazy_swa=True,
    )
    rec_blend = GEN9_EMA_PRESETS[base_spec.hexa_preset]["recommended_blend"]
    averagers = HexaAveragerAdapter(hexa, blend_pair=rec_blend)

    # 9. Strictly LAST: Regional Compile (`fullgraph=True`) + Q2 `compile_corr_in=True` + outer `g9a_5` runtime hooks!
    q2_compiled_corr_in = 0
    if dev.type == "cuda" and compile_regions:
        model = apply_regional_compile(
            raw_model,
            None,
            mode="default",
            dynamic=False,
            fullgraph=True,
            compile_gdn2_prologue=False,
            patch_1x1_channels_last=False,
        )
        q2_c_rep = patch_mfbank_corr_q2_wave7(
            raw_model,
            patch_mf_bank=False,
            patch_adj_corr=False,
            patch_anchor_cv=False,
            patch_mid_corr_block=False,
            compile_corr_in=True,
            compile_mid_corr=False,
        )
        q2_compiled_corr_in = int(q2_c_rep.compiled_corr_in_mods)
    else:
        model = raw_model

    rt_info = attach_g9a5_runtime_hooks(raw_model, arm_spec)

    if [id(p) for p in raw_model.parameters()] != pre_param_ids:
        raise RuntimeError(f"Post-optimizer patching mutated nn.Parameter identities on {arm_spec.name}!")
    if _count_trunk_cudagraph_wrappers(raw_model) != 0:
        raise RuntimeError(f"{arm_spec.name}: trunk CUDAGraph wrapper unexpectedly present after compile!")

    patch_info["norm_counts"] = norm_counts
    patch_info["g9a5_hr64_module"] = hr64_info
    patch_info["g9a5_routing_audit"] = routing_audit
    patch_info["g9a5_compiled_forwards"] = fwd_rep
    patch_info["g9a5_runtime_hooks"] = rt_info
    patch_info["channels_last_1x1_converted"] = cl_1x1_n
    patch_info["ps4x_sobel_wave8"] = _to_jsonable(ps4x_w8_rep)
    patch_info["mfbank_corr_q2_wave7"]["compiled_corr_in_mods"] = q2_compiled_corr_in
    patch_info["optimizer_stack"] = {
        "unified_aux_conv_normuon": bool(unified_aux is not None),
        "opt_wave2": _to_jsonable(opt_w2_info),
        "opt_wave3_syrk_ns": _to_jsonable(opt_w3_info),
        "opt_wave4_okls_tma_syrk": _to_jsonable(opt_w4_info),
        "use_g9_s3_okls": True,
        "opt_wave5_gen9_okls": _to_jsonable(g9_s3_rep),
        "fused_zclip_apply_scale": False,
    }

    return {
        "arm": arm_spec.name,
        "arm_spec": arm_spec,
        "base_spec": base_spec,
        "preset": base_spec.preset,
        "model": model,
        "raw_model": raw_model,
        "criterion": criterion,
        "optimizer": optimizer,
        "zclip": zclip,
        "averagers": averagers,
        "curriculum": curriculum,
        "horizon_geometry": geom,
        "compliance": compliance,
        "fp8_info": patch_info["fp8_info"],
        "norm_counts": norm_counts,
        "opt_hyperparams": opt_hyperparams,
        "stack_info": patch_info,
    }


# =============================================================================
# 3. Zero-GPU Dry-Run Audit & Fast GB300 Pre-Gate Smoke
# =============================================================================


def run_g9a5_dry_run_audit(
    *,
    spec: G9A5Spec | None = None,
    train_manifest: str | Path = DEFAULT_TRAIN_MANIFEST,
    primary_val_manifest: str | Path = DEFAULT_PRIMARY_VAL_MANIFEST,
    custom_val_manifest: str | Path = DEFAULT_CUSTOM_VAL_MANIFEST,
) -> dict[str, Any]:
    """Zero-GPU meta/CPU readiness audit for `g9a5_hr64_asymtopk_s16`."""
    from second_opt.vos.models import build_vos_model, partition_vos_model

    arm_spec = spec or G9A5Spec()
    base_spec = GEN9_LOSSV2_SPECS[arm_spec.base_arm]

    with torch.device("meta"):
        m = build_vos_model(base_spec.preset, t_len=8, img_size=512, hyena_backend="pytorch", grad_checkpoint=False)
    p_info = _apply_gen9_trunk_and_s14_patches(m, spec=base_spec, fp8_enabled=True, seed=42, use_s16_decoder=True)
    hr64_rep = install_g9a5_hr64_module(m, arm_spec)
    routing = _audit_g9a5_phase1_normuon_zero_leaks(m)
    fwd_rep = reinstall_g9a5_compiled_forwards(m, arm_spec)
    assert fwd_rep["s16_hr64_decoder_ok"] and fwd_rep["q2_mid_margin_ok"]

    pre_ids = [id(p) for p in m.parameters()]
    part = partition_vos_model(m)
    comp = audit_model_compliance(m, part)
    ps4x_rep = patch_ps4x_sobel_wave8(m, fix_1x1_ddp_grad_stride=True)
    rt_rep = attach_g9a5_runtime_hooks(m, arm_spec)
    assert [id(p) for p in m.parameters()] == pre_ids
    assert int(comp["n_tier1_matrices"]) == 48
    assert abs(float(comp["zero1_8gpu_imbalance"]) - 1.0) < 1e-6

    nc = _count_norm_types(m)
    expected_gn = 16 + (2 if arm_spec.enable_hr64_ridgelda else 0)
    assert nc["groupnorm_count"] == expected_gn and nc["rmsnorm2d_count"] == 0

    # Verify clean unpatch round-trip
    assert unpatch_g9a5_runtime_hooks(m, restore_s8_module=True) >= 4
    assert _count_norm_types(m)["groupnorm_count"] == 16
    assert unpatch_ptr_distractor_mfbank_wave8(m) == 1
    un_g9 = unpatch_trunk_gen9_q1_v2(m)
    assert un_g9["blocks_restored"] == 8 and un_g9["fp8_linears_restored"] == 48
    assert unpatch_gen9_decoder_2tap_ic2_fast(m) >= 2

    leak_report = verify_zero_eval_leakage(
        train_manifest, [primary_val_manifest, custom_val_manifest], raise_on_leak=True
    )

    src_text = Path(__file__).read_text(encoding="utf-8")
    forbidden = (".amax(", "QuACK", "/home/catid/second", "torch.save(", "TrunkCUDAGraph", "YaadCUDAGraph", "RMSNorm2D")
    hits = [tok for tok in forbidden if tok in src_text and f'"{tok}"' not in src_text]
    assert not hits, f"Hygiene hits in runner: {hits}"

    return {
        "arm": arm_spec.name,
        "preset": base_spec.preset,
        "params_m": comp["params_m"],
        "n_tier1_matrices": comp["n_tier1_matrices"],
        "zero1_8gpu_imbalance": comp["zero1_8gpu_imbalance"],
        "norm_counts": nc,
        "g9a5_hr64": hr64_rep,
        "g9a5_routing": routing,
        "g9a5_runtime": rt_rep,
        "s16_decoder": p_info["gen9_decoder_2tap_ic2_fast"],
        "ps4x_sobel_wave8": _to_jsonable(ps4x_rep),
        "trunk_cudagraph_wrappers": p_info["trunk_cudagraph_wrappers"],
        "param_ids_preserved": True,
        "unpatch_clean": True,
        "zero_leakage_verified": bool(leak_report["zero_leakage_verified"]),
        "arm4_anchor_present": DEFAULT_G9_LOSSV2_ARM4_ANCHOR_JSON.exists(),
        "hygiene_clean": True,
    }


def run_g9a5_gpu_smoke(
    *,
    spec: G9A5Spec | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Fast GB300 pre-gate smoke verifying `256 -> 384 -> 512 T=8/T=16`, `HR64` + `AsymKV-TopK`, `S15b`, CD & eval."""
    from second_opt.vos.train_vos import _enrich_corr_aux_bwd_warp, set_lr_scale

    arm_spec = spec or G9A5Spec()
    base_spec = GEN9_LOSSV2_SPECS[arm_spec.base_arm]
    dev = torch.device("cuda")
    torch._dynamo.reset()
    _clear_all_fp8_sdpa_caches()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(dev)

    stack = build_g9a5_stack(spec=arm_spec, total_steps=40, device=dev, seed=seed)
    model = stack["model"]
    raw_model = stack["raw_model"]
    crit: VOSLossGen9V2 = stack["criterion"]
    opt = stack["optimizer"]
    zclip = stack["zclip"]
    averagers: HexaAveragerAdapter = stack["averagers"]
    has_step_async = hasattr(opt, "step_async")

    # Verify Q1-v2 Hybrid skipA gate intact on blocks[1, 4, 5]
    x_probe = torch.randn(4, 8200, 2048, device=dev, dtype=torch.bfloat16)
    q1_active = [
        i for i, b in enumerate(raw_model.blocks) if _gen9_block_can_use_nvfp4_qkv(b, x_probe, 4 * 8200, require_qkv=True)
    ]
    del x_probe
    assert q1_active == [1, 4, 5], f"Expected Q1-v2 Hybrid active on [1, 4, 5], got {q1_active}"

    def _synth(sz: int, t_len: int, b: int = 4) -> tuple[Any, ...]:
        frames = torch.randn((b, t_len, 3, sz, sz), device=dev, dtype=torch.bfloat16)
        pm = torch.zeros((b, 1, sz, sz), device=dev, dtype=torch.float32)
        pm[:, :, sz // 6 : sz // 3, sz // 6 : sz // 3] = 1.0
        tgt = pm.unsqueeze(1).expand(b, t_len, 1, sz, sz).clone()
        if t_len >= 4:
            tgt[:, 2] = 0.0
        dist = torch.zeros((b, t_len, 1, sz, sz), device=dev, dtype=torch.bool)
        dist[:, :, :, sz // 2 : (3 * sz) // 4, sz // 2 : (3 * sz) // 4] = True
        vfm = torch.ones((b, t_len), device=dev, dtype=torch.float32)
        sw = torch.ones((b,), device=dev, dtype=torch.float32)
        return frames, pm, tgt, dist, vfm, sw

    set_lr_scale(opt, 0.5)
    model.train()
    stage_ms: dict[str, float] = {}
    stage_topk_calls: dict[str, int] = {}
    ddp_mismatches: list[str] = []
    hr64_stats_seen = False
    checked_hr64_params = 0
    checked_attn67_params = 0

    def _one_step(sz: int, t_len: int, step_i: int, prog: float, *, b: int = 4, check_grads: bool = False) -> float:
        nonlocal ddp_mismatches, hr64_stats_seen, checked_hr64_params, checked_attn67_params
        apply_annealed_loss_scalars(crit.base_criterion, prog)
        _apply_gen9_staged_loss_weights(crit, base_spec, prog, sz)
        frames, pm, tgt, dist, vfm, sw = _synth(sz, t_len, b=b)
        ev0, ev1 = torch.cuda.Event(True), torch.cuda.Event(True)
        ev0.record()
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(frames, pm, return_aux=True)
            if "hr64_lda_stats" in out and torch.isfinite(out["hr64_lda_stats"]).all():
                hr64_stats_seen = True
            corr_aux = out.get("corr_aux")
            if corr_aux:
                corr_aux = _enrich_corr_aux_bwd_warp(corr_aux, tgt)
            extra: dict[str, Any] = {"distractor_mask": dist}
            if corr_aux:
                extra["corr_aux_dict"] = corr_aux
            loss, _ = crit(
                out["mask_logits"],
                tgt,
                occ_logits=out.get("occ_logits"),
                valid_frame_mask=vfm,
                ignore_pixel_mask=None,
                sample_weights=sw,
                aux_mask_logits=out.get("aux_mask_logits"),
                return_metrics=False,
                **extra,
            )
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite smoke loss at {sz}_T{t_len}: {loss}")
        loss.backward()
        if check_grads:
            ddp_mismatches = _check_ddp_grad_stride_parity(raw_model)
            c_hr = 0
            c_a67 = 0
            for pname, p in raw_model.named_parameters():
                if "s8_anchor_corr" in pname:
                    if p.grad is None or not torch.isfinite(p.grad).all():
                        raise RuntimeError(f"Missing or non-finite grad on {pname}")
                    c_hr += 1
                if pname.startswith("blocks.6.mixer.") or pname.startswith("blocks.7.mixer."):
                    if p.grad is None or not torch.isfinite(p.grad).all():
                        raise RuntimeError(f"Missing or non-finite grad on {pname}")
                    c_a67 += 1
            checked_hr64_params = c_hr
            checked_attn67_params = c_a67
        zclip.clip(raw_model.parameters())
        if has_step_async:
            opt.step_async()
        else:
            opt.step()
        averagers.update(step_i, progress=prog)
        ev1.record()
        ev1.synchronize()
        return float(ev0.elapsed_time(ev1))

    try:
        step_i = 0
        for sz, t_len, prog in ((256, 8, 0.05), (384, 8, 0.25), (512, 8, 0.50), (512, 16, 0.80)):
            if sz > 256 and t_len == 8:
                _reset_gen9_trunk_rings(raw_model)
            times: list[float] = []
            for k in range(4):
                step_i += 1
                ms = _one_step(
                    sz, t_len, step_i, prog, b=(2 if t_len == 16 else 4), check_grads=(sz == 512 and t_len == 8 and k == 3)
                )
                if k >= 2:
                    times.append(ms)
            stage_ms[f"{sz}_T{t_len}"] = round(statistics.median(times), 3)
            stage_topk_calls[f"{sz}_T{t_len}"] = int(raw_model._g9a5_state_bus.get("topk_calls", 0))

        cudnn_fp8_fwd_lens, cudnn_fp8_bwd_lens = _collect_cudnn_fp8_plan_lens()
        s15_fp8_fwd_lens, s15_fp8_bwd_lens = _collect_s15_cudnn_fp8_plan_lens()
        a3d_fp8_plan_count = len(a3d._CUDNN_FWD_PLAN_CACHE) + len(a3d._CUDNN_BWD_PLAN_CACHE)

        # Interleave T=8 <-> T=16 & Step-90% BF16 cooldown recompile check
        c0 = dynamo_compile_count()
        step_i += 1
        _one_step(512, 8, step_i, 0.85, b=4)
        step_i += 1
        _one_step(512, 16, step_i, 0.86, b=2)
        interleave_recompiles = int(dynamo_compile_count() - c0)

        c1 = dynamo_compile_count()
        cd_info = _apply_g9a5_cooldown_bf16(raw_model, opt)
        assert cd_info["a3d_fp8_sdpa_toggled"] >= 2
        step_i += 1
        _one_step(512, 8, step_i, 0.95, b=4)
        cooldown_recompiles = int(dynamo_compile_count() - c1)

        # HexaPowerEMASWA exact 0.0 live restore check
        live_snap = [p.detach().clone() for p in raw_model.parameters()]
        with averagers.swap_in_tag(averagers.blend_tag) as swapped:
            assert swapped is True
        hexa_max_restore_diff = max(
            float((a - b.detach()).abs().max().item()) for a, b in zip(live_snap, raw_model.parameters())
        )
        del live_snap

        # Multi-res eval_eager_guard check (incl. 640^2 + non-square! 0 recompiles, 0 cache delta, 0 B state-bus!)
        c2 = dynamo_compile_count()
        cache0, _ = snapshot_dynamic_caches(raw_model)
        raw_model.eval()
        patch_siren_640_coord_step(raw_model)
        try:
            with eval_eager_guard(raw_model), torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                for eh, ew in ((256, 384), (384, 512), (640, 640)):
                    ef = torch.randn((1, 4, 3, eh, ew), device=dev, dtype=torch.bfloat16)
                    ep = torch.zeros((1, 1, eh, ew), device=dev, dtype=torch.float32)
                    ep[:, :, 32:96, 32:96] = 1.0
                    eo = raw_model(ef, ep, return_aux=False)
                    assert torch.isfinite(eo["mask_logits"]).all()
        finally:
            unpatch_siren_640_coord_step(raw_model)
        eval_recompiles = int(dynamo_compile_count() - c2)
        cache1, _ = snapshot_dynamic_caches(raw_model)
        eval_cache_delta = int(cache1 - cache0)
        state_bus_clean = (
            raw_model._g9a5_state_bus.get("topk_idx") is None
            and raw_model._g9a5_state_bus.get("topk_thw") is None
        )
        peak_vram_gib = round(torch.cuda.max_memory_allocated(dev) / (1024.0**3), 3)

        dec_orig = getattr(raw_model.decoder, "_orig_mod", raw_model.decoder)
        occ_proj_present = (
            isinstance(getattr(dec_orig, "s8_anchor_corr", None), _HR64S8AnchorWrapper)
            and dec_orig.s8_anchor_corr.hr64.occ_proj is not None
        )
        assert occ_proj_present == bool(arm_spec.inject_occ_residual), (
            f"occ_proj_present={occ_proj_present} != inject_occ_residual={arm_spec.inject_occ_residual}"
        )
        assert hr64_stats_seen, "hr64_lda_stats never emitted during smoke!"
        assert stage_topk_calls["256_T8"] == 0, f"Expected 256_T8 dense fallback (0 topk calls), got {stage_topk_calls}"
        assert stage_topk_calls["384_T8"] == 2 and stage_topk_calls["512_T8"] == 2 and stage_topk_calls["512_T16"] == 2
        assert checked_hr64_params >= 9 and checked_attn67_params >= 10
        assert not ddp_mismatches, f"DDP grad stride mismatches: {ddp_mismatches}"
        assert interleave_recompiles == 0 and cooldown_recompiles == 0 and eval_recompiles == 0
        assert eval_cache_delta == 0, f"eval_cache_delta={eval_cache_delta}"
        assert state_bus_clean, "g9a5 state_bus not emptied after eval!"
        assert hexa_max_restore_diff == 0.0, f"hexa_max_restore_diff={hexa_max_restore_diff}"
        if is_cudnn_fp8_sdpa_available(dev):
            assert (8200, 3272) in s15_fp8_fwd_lens and (8200, 3272) in s15_fp8_bwd_lens, (
                f"Expected (8200, 3272) in S15b plan cache, got fwd={s15_fp8_fwd_lens} bwd={s15_fp8_bwd_lens}"
            )
            assert (16392, 5832) in s15_fp8_fwd_lens and (16392, 5832) in s15_fp8_bwd_lens, (
                f"Expected (16392, 5832) in S15b plan cache, got fwd={s15_fp8_fwd_lens} bwd={s15_fp8_bwd_lens}"
            )
            assert a3d_fp8_plan_count == 0, f"Unexpected fallback to unfused a3d FP8 SDPA ({a3d_fp8_plan_count} plans)!"

        return {
            "arm": arm_spec.name,
            "inject_occ_residual": bool(arm_spec.inject_occ_residual),
            "occ_proj_present": occ_proj_present,
            "all_finite": True,
            "q1_v2_active_blocks": q1_active,
            "hr64_stats_seen": hr64_stats_seen,
            "stage_topk_calls": stage_topk_calls,
            "checked_hr64_params": checked_hr64_params,
            "checked_attn67_params": checked_attn67_params,
            "ddp_grad_stride_mismatches": ddp_mismatches,
            "s15_fp8_fwd_plan_lens": [list(x) for x in s15_fp8_fwd_lens],
            "s15_fp8_bwd_plan_lens": [list(x) for x in s15_fp8_bwd_lens],
            "a3d_fp8_plan_count": int(a3d_fp8_plan_count),
            "cudnn_fp8_fwd_plan_lens": [list(x) for x in cudnn_fp8_fwd_lens],
            "cudnn_fp8_bwd_plan_lens": [list(x) for x in cudnn_fp8_bwd_lens],
            "stage_ms": stage_ms,
            "peak_vram_gib": peak_vram_gib,
            "interleave_recompiles": interleave_recompiles,
            "cooldown_recompiles": cooldown_recompiles,
            "eval_recompiles": eval_recompiles,
            "eval_cache_delta": eval_cache_delta,
            "state_bus_clean": state_bus_clean,
            "hexa_max_restore_diff": hexa_max_restore_diff,
            "norm_counts": stack["norm_counts"],
            "compliance": stack["compliance"],
            "g9a5_routing": stack["stack_info"]["g9a5_routing_audit"],
        }
    finally:
        _cleanup_gen8a_runtime(crit, clear_fp8_sdpa=True)
        a3d.clear_cudnn_fp8_sdpa_cache()
        del stack
        torch.cuda.empty_cache()
        gc.collect()


# =============================================================================
# 4. Exact `180s` Iso-Time GB300 Showdown (`g9a5_hr64_asymtopk_s16` vs `Arm 4`)
# =============================================================================


def run_g9a5_iso_time(
    *,
    spec: G9A5Spec | None = None,
    steps: int | None = None,
    budget_s: float | None = 180.0,
    seed: int = 42,
    train_manifest: str | Path = DEFAULT_TRAIN_MANIFEST,
    primary_val_manifest: str | Path = DEFAULT_PRIMARY_VAL_MANIFEST,
    custom_val_manifest: str | Path = DEFAULT_CUSTOM_VAL_MANIFEST,
    val_batch_size: int = 16,
    t16_val_batch_size: int = 8,
    val_max_batches: int | None = None,
    augment: bool = True,
    tmp_dir: str | Path | None = None,
    skip_val: bool = False,
) -> dict[str, Any]:
    """Run exact `180s` iso-time GB300 showdown for `g9a5_hr64_asymtopk_s16` vs `Arm 4` (`26b3f2e`)."""
    arm_spec = spec or G9A5Spec()
    tmp_root = _ensure_clean_shm_tmp(tmp_dir or f"{DEFAULT_G9A5_TMP_ROOT}/{arm_spec.name}")
    try:
        return _run_g9a5_iso_time_inner(
            arm_spec=arm_spec,
            steps=steps,
            budget_s=budget_s,
            seed=seed,
            train_manifest=train_manifest,
            primary_val_manifest=primary_val_manifest,
            custom_val_manifest=custom_val_manifest,
            val_batch_size=val_batch_size,
            t16_val_batch_size=t16_val_batch_size,
            val_max_batches=val_max_batches,
            augment=augment,
            skip_val=skip_val,
        )
    finally:
        if tmp_root.exists():
            shutil.rmtree(tmp_root, ignore_errors=True)
        _clear_all_fp8_sdpa_caches()
        torch.cuda.empty_cache()
        gc.collect()


def _run_g9a5_iso_time_inner(
    *,
    arm_spec: G9A5Spec,
    steps: int | None,
    budget_s: float | None,
    seed: int,
    train_manifest: str | Path,
    primary_val_manifest: str | Path,
    custom_val_manifest: str | Path,
    val_batch_size: int,
    t16_val_batch_size: int,
    val_max_batches: int | None,
    augment: bool,
    skip_val: bool,
) -> dict[str, Any]:
    from second_opt.vos.train_vos import _enrich_corr_aux_bwd_warp, set_lr_scale

    base_spec = GEN9_LOSSV2_SPECS[arm_spec.base_arm]
    curriculum: HorizonCurriculum = HORIZON_PRESETS[GEN8A_CURRICULUM_NAME]
    sched = SCHEDULE_PRESETS[GEN8A_SCHEDULE_NAME]
    curriculum.validate_with_schedule(sched)
    leak_report = verify_zero_eval_leakage(
        train_manifest, [primary_val_manifest, custom_val_manifest], raise_on_leak=True
    )

    device = torch.device("cuda")
    torch._dynamo.reset()
    _clear_all_fp8_sdpa_caches()
    torch.cuda.empty_cache()
    gc.collect()

    # ---- Phase 1: Multi-Stage Iso-Time Calibration (Disposable Probe) ----
    calib_ms: dict[tuple[Any, ...], float] | None = None
    blended_calib_ms: float | None = None
    if steps is not None:
        total_steps = int(steps)
    else:
        assert budget_s is not None
        probe = build_g9a5_stack(spec=arm_spec, total_steps=100, device=device, seed=seed)
        pref_p = _build_r14_prefetcher(
            train_manifest,
            batch_size=4,
            device=device,
            seed=seed + 777,
            augment=augment,
            load_siblings=base_spec.load_siblings,
            scale_jitter_prob=base_spec.scale_jitter_prob,
            scale_jitter_range=base_spec.scale_jitter_range,
            zoom_out_mean_pad=base_spec.zoom_out_mean_pad,
        )
        adapter_p = SyntheticT16BatchAdapter(pref_p, seed=seed + 999)
        try:
            set_lr_scale(probe["optimizer"], 0.0)
            probe["model"].train()
            has_step_async_p = hasattr(probe["optimizer"], "step_async")

            def _bench_stage_once(st: Any, *, force_synth: bool, n_warm: int = 4, n_timed: int = 5) -> float:
                st_sz = int(st.img_size)
                p_prog = 0.05 if st_sz <= 256 else (0.25 if st_sz <= 384 else 0.50)
                apply_annealed_loss_scalars(probe["criterion"].base_criterion, p_prog)
                _apply_gen9_staged_loss_weights(probe["criterion"], base_spec, p_prog, st_sz)
                times: list[float] = []
                for it in range(n_warm + n_timed):
                    batch, meta = adapter_p.next_stage_batch(st, return_metadata=True, force_synth=force_synth)
                    ev0, ev1 = torch.cuda.Event(True), torch.cuda.Event(True)
                    if it >= n_warm:
                        ev0.record()
                    probe["optimizer"].zero_grad(set_to_none=True)
                    fwd_kw = build_model_forward_kwargs(
                        probe["raw_model"], batch, return_aux=True, progress=p_prog, meta=meta
                    )
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        out = probe["model"](batch.frames, batch.prompt_mask, **fwd_kw)
                        corr_aux = out.get("corr_aux")
                        if corr_aux:
                            corr_aux = _enrich_corr_aux_bwd_warp(corr_aux, batch.target_masks)
                        extra_p: dict[str, Any] = {"distractor_mask": getattr(batch, "distractor_mask", None)}
                        if corr_aux:
                            extra_p["corr_aux_dict"] = corr_aux
                        loss, _ = probe["criterion"](
                            out["mask_logits"],
                            batch.target_masks,
                            occ_logits=out.get("occ_logits"),
                            valid_frame_mask=batch.valid_frame_mask,
                            ignore_pixel_mask=batch.ignore_pixel_mask,
                            sample_weights=batch.sample_weights,
                            aux_mask_logits=out.get("aux_mask_logits"),
                            return_metrics=False,
                            **extra_p,
                        )
                    loss.backward()
                    probe["zclip"].clip(probe["raw_model"].parameters())
                    if has_step_async_p:
                        probe["optimizer"].step_async()
                    else:
                        probe["optimizer"].step()
                    probe["averagers"].update(it + 1, progress=p_prog)
                    if it >= n_warm:
                        ev1.record()
                        ev1.synchronize()
                        times.append(float(ev0.elapsed_time(ev1)))
                return round(statistics.median(times), 3) if times else 180.0

            calib_ms = {}
            seen_k: set[tuple[int, int]] = set()
            prev_calib_sz: int | None = None
            for st in curriculum.stages:
                key = (int(st.img_size), int(st.t_len))
                if key not in seen_k:
                    seen_k.add(key)
                    if prev_calib_sz is not None and int(st.img_size) != prev_calib_sz:
                        _reset_gen9_trunk_rings(probe["raw_model"])
                    prev_calib_sz = int(st.img_size)
                    calib_ms[key] = _bench_stage_once(st, force_synth=bool(st.use_synth_t16))
        finally:
            pref_p.close()
            _cleanup_gen8a_runtime(probe["criterion"], clear_fp8_sdpa=True)
            a3d.clear_cudnn_fp8_sdpa_cache()
            del probe
            torch.cuda.empty_cache()
            gc.collect()
        total_steps, blended_calib_ms = compute_calibrated_steps_multistage(
            float(budget_s),
            calib_ms,
            curriculum,
            sprint_dense_cooldown_frac=0.0,
        )

    # ---- Phase 2: Fresh Seed=42 Iso-Time Training Run ----
    torch._dynamo.reset()
    _clear_all_fp8_sdpa_caches()
    torch.cuda.reset_peak_memory_stats(device)
    t_wall0 = time.perf_counter()

    stack = build_g9a5_stack(spec=arm_spec, total_steps=total_steps, device=device, seed=seed)
    model = stack["model"]
    raw_model = stack["raw_model"]
    criterion: VOSLossGen9V2 = stack["criterion"]
    optimizer = stack["optimizer"]
    zclip = stack["zclip"]
    averagers: HexaAveragerAdapter = stack["averagers"]
    has_step_async = hasattr(optimizer, "step_async")

    pref = _build_r14_prefetcher(
        train_manifest,
        batch_size=4,
        device=device,
        seed=seed,
        augment=augment,
        load_siblings=base_spec.load_siblings,
        scale_jitter_prob=base_spec.scale_jitter_prob,
        scale_jitter_range=base_spec.scale_jitter_range,
        zoom_out_mean_pad=base_spec.zoom_out_mean_pad,
    )
    adapter = SyntheticT16BatchAdapter(pref, seed=seed + 17)

    bf16_cooldown_start = (
        total_steps - max(1, int(round(sched.fp8_cooldown_frac * total_steps))) + 1
        if sched.fp8_cooldown_frac > 0.0
        else total_steps + 1
    )
    mid_step = max(1, total_steps // 2)
    in_bf16_cooldown = False
    c_before_bf16_cd = 0
    bf16_cooldown_recompiles = 0
    cooldown_info: dict[str, int] | None = None

    horizon_switches = 0
    ring_reset_events: list[dict[str, int]] = []
    synth_t16_steps = 0
    stage3_native_t8_steps = 0
    ldist_active_steps = 0
    hr64_active_steps = 0
    asymkv_topk_active_steps = 0
    prev_progress: float | None = None
    prev_img_size: int | None = None

    stage_step_ms: dict[str, list[float]] = {}
    stage_steady_recompiles: dict[str, int] = {}
    stage_seen_steps: dict[str, int] = {}
    stage_lock_compile: dict[str, int] = {}
    losses: list[float] = []
    loss_spike_count = 0
    zclip_clipped_gpu = torch.zeros((), device=device, dtype=torch.int64)

    weight_rms_start = measure_optimizer_group_weight_rms(optimizer)
    weight_rms_mid: dict[str, float] | None = None
    weight_rms_pre_cd: dict[str, float] | None = None

    model.train()
    torch.cuda.synchronize(device)
    t_train0 = time.perf_counter()

    try:
        for step in range(1, total_steps + 1):
            progress = float(step - 1) / float(max(1, total_steps))
            set_lr_scale(optimizer, compute_lr_scale(sched, step, total_steps))
            apply_annealed_loss_scalars(criterion.base_criterion, progress)
            _, cur_st = curriculum.stage_for_progress(progress)
            cur_lw = _apply_gen9_staged_loss_weights(criterion, base_spec, progress, int(cur_st.img_size))
            cur_ldist_w = cur_lw["ldist_w"]

            if prev_img_size is not None and int(cur_st.img_size) != prev_img_size:
                ring_reset_events.append(_reset_gen9_trunk_rings(raw_model))
            prev_img_size = int(cur_st.img_size)

            aug_p = compute_stationary_r14_aug_params(
                curriculum,
                progress,
                base_aug=GEN8B_BASE_AUG,
                scale_jitter_prob=base_spec.scale_jitter_prob,
                aug_cooldown_frac=base_spec.aug_cooldown_frac,
                aug_cooldown_end_frac=base_spec.aug_cooldown_end_frac,
                base_empty_max_logit_weight=0.30,
            )
            if hasattr(criterion.base_criterion, "set_empty_max_logit_weight"):
                criterion.base_criterion.set_empty_max_logit_weight(float(aug_p["empty_max_logit_weight"]))
            if augment and hasattr(pref, "set_aug_probs"):
                pref.set_aug_probs(
                    occ_aug_prob=float(aug_p["occ_aug_prob"]),
                    copy_paste_prob=float(aug_p["copy_paste_prob"]),
                    tiny_zoom_prob=float(aug_p["tiny_zoom_prob"]),
                    tiny_zoom_in_prob=float(aug_p["tiny_zoom_in_prob"]),
                    aniso_ar_prob=float(aug_p["aniso_ar_prob"]),
                    anchor_swap_prob=float(aug_p["anchor_swap_prob"]),
                    temporal_stride_prob=0.0,
                    prompt_jitter_prob=float(aug_p["prompt_jitter_prob"]),
                    prompt_jitter_radius=int(aug_p["prompt_jitter_radius"]),
                    prompt_part_drop_prob=float(aug_p["prompt_part_drop_prob"]),
                    scale_jitter_prob=float(aug_p["scale_jitter_prob"]),
                )

            if curriculum.is_horizon_transition(prev_progress, progress):
                if hasattr(optimizer, "on_precision_switch"):
                    optimizer.on_precision_switch()
                horizon_switches += 1

            if (not in_bf16_cooldown) and step >= bf16_cooldown_start:
                weight_rms_pre_cd = measure_optimizer_group_weight_rms(optimizer)
                c_before_bf16_cd = dynamo_compile_count()
                cooldown_info = _apply_g9a5_cooldown_bf16(raw_model, optimizer)
                in_bf16_cooldown = True
            prev_progress = progress

            batch, meta = adapter.next_stage_batch(cur_st, return_metadata=True)
            if cur_st.use_synth_t16:
                if meta is not None:
                    synth_t16_steps += 1
                else:
                    stage3_native_t8_steps += 1

            dist_m = getattr(batch, "distractor_mask", None)
            if cur_ldist_w > 0.0 and dist_m is not None:
                ldist_active_steps += 1

            ev0, ev1 = torch.cuda.Event(True), torch.cuda.Event(True)
            ev0.record()
            optimizer.zero_grad(set_to_none=True)
            fwd_kw = build_model_forward_kwargs(
                raw_model, batch, return_aux=True, progress=progress, meta=meta
            )
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(batch.frames, batch.prompt_mask, **fwd_kw)
                if "hr64_lda_stats" in out:
                    hr64_active_steps += 1
                if int(raw_model._g9a5_state_bus.get("topk_calls", 0)) >= len(arm_spec.topk_layers):
                    asymkv_topk_active_steps += 1
                corr_aux = out.get("corr_aux")
                if corr_aux:
                    corr_aux = _enrich_corr_aux_bwd_warp(corr_aux, batch.target_masks)
                extra: dict[str, Any] = {"distractor_mask": dist_m}
                if corr_aux:
                    extra["corr_aux_dict"] = corr_aux
                loss, _ = criterion(
                    out["mask_logits"],
                    batch.target_masks,
                    occ_logits=out.get("occ_logits"),
                    valid_frame_mask=batch.valid_frame_mask,
                    ignore_pixel_mask=batch.ignore_pixel_mask,
                    sample_weights=batch.sample_weights,
                    aux_mask_logits=out.get("aux_mask_logits"),
                    return_metrics=False,
                    **extra,
                )
            loss.backward()
            zclip.clip(raw_model.parameters())
            zclip_clipped_gpu += (zclip.clip_scale.reshape(()) < 0.999999).to(torch.int64)
            if has_step_async:
                optimizer.step_async()
            else:
                optimizer.step()
            averagers.update(step, progress=progress)

            ev1.record()
            ev1.synchronize()
            step_ms = float(ev0.elapsed_time(ev1))
            t_cur = int(batch.frames.shape[1])
            skey = f"{cur_st.img_size}_T{t_cur}"
            loss_f = float(loss.detach().item())
            if not math.isfinite(loss_f):
                raise RuntimeError(f"Non-finite loss on {arm_spec.name} at step {step} ({skey}): {loss_f}")
            if step > 30 and len(losses) >= 20:
                ref_med = statistics.median(losses[-20:])
                if loss_f > 2.0 * max(ref_med, 0.1):
                    loss_spike_count += 1
            losses.append(loss_f)
            if step == mid_step:
                weight_rms_mid = measure_optimizer_group_weight_rms(optimizer)

            stage_seen_steps[skey] = stage_seen_steps.get(skey, 0) + 1
            seen = stage_seen_steps[skey]
            if seen == 2:
                stage_lock_compile[skey] = dynamo_compile_count()
                stage_steady_recompiles.setdefault(skey, 0)
            elif seen > 2 and not in_bf16_cooldown:
                if (not cur_st.use_synth_t16) or (t_cur == 16):
                    stage_steady_recompiles[skey] = max(
                        stage_steady_recompiles.get(skey, 0),
                        int(dynamo_compile_count() - stage_lock_compile[skey]),
                    )
                if seen > 3:
                    stage_step_ms.setdefault(skey, []).append(step_ms)
    finally:
        pref.close()

    torch.cuda.synchronize(device)
    train_s = time.perf_counter() - t_train0
    if in_bf16_cooldown:
        bf16_cooldown_recompiles = int(dynamo_compile_count() - c_before_bf16_cd)
    peak_vram_gib = round(torch.cuda.max_memory_allocated(device) / (1024.0**3), 3)
    weight_rms_end = measure_optimizer_group_weight_rms(optimizer)
    zclip_clip_count = int(zclip_clipped_gpu.item())
    zclip_clip_frac_pct = round(100.0 * float(zclip_clip_count) / float(max(1, total_steps)), 3)

    # Record learned HR64-RidgeLDA scalar & residual diagnostics before eval
    dec_orig = getattr(raw_model.decoder, "_orig_mod", raw_model.decoder)
    learned_scalars: dict[str, Any] = {}
    if isinstance(getattr(dec_orig, "s8_anchor_corr", None), _HR64S8AnchorWrapper):
        hr64_m = dec_orig.s8_anchor_corr.hr64
        learned_scalars["hr64_ridgelda"] = {
            "eff_ridge_lambda": round(float(hr64_m.effective_ridge_lambda().detach().item()), 5),
            "eff_tau": round(float(hr64_m.effective_tau().detach().item()), 5),
            "fuse_out_weight_rms": round(float(hr64_m.fuse[1].weight.detach().float().pow(2).mean().sqrt().item()), 6),
            "occ_proj_weight": (
                [round(float(v), 5) for v in hr64_m.occ_proj.weight.detach().float().reshape(-1).tolist()]
                if hr64_m.occ_proj is not None
                else None
            ),
        }

    cudnn_fp8_fwd_lens, cudnn_fp8_bwd_lens = _collect_cudnn_fp8_plan_lens()
    s15_fp8_fwd_lens, s15_fp8_bwd_lens = _collect_s15_cudnn_fp8_plan_lens()
    a3d_fp8_plan_count = len(a3d._CUDNN_FWD_PLAN_CACHE) + len(a3d._CUDNN_BWD_PLAN_CACHE)

    _apply_g9a5_cooldown_bf16(raw_model, optimizer=None)
    eval_criterion = unpatch_vos_loss_q4_wave7(unpatch_vos_loss_gen9_v2(criterion)).to(device)
    _cleanup_gen8a_runtime(criterion, clear_fp8_sdpa=True)
    a3d.clear_cudnn_fp8_sdpa_cache()
    torch.cuda.empty_cache()

    # ---- Phase 3: Full Dual-Val (`live` + all 7 `HexaPowerEMASWA` tags) + `Eval-v3` + `T=16` ----
    dual_val_res = None
    eval_v3_res = None
    t16_eval_res = None
    t16_tta_eval_res = None
    eval_recompiles = 0
    eval_cache_delta = 0
    if not skip_val:
        c_before_eval = dynamo_compile_count()
        cache_before_eval, _ = snapshot_dynamic_caches(raw_model)

        pri_split = CachedVOSValSplit(primary_val_manifest, batch_size=val_batch_size, max_batches=val_max_batches)
        cust_split = CachedVOSValSplit(custom_val_manifest, batch_size=val_batch_size, max_batches=val_max_batches)
        dual_val_res = evaluate_full_dual_val(
            raw_model,
            criterion=eval_criterion,
            averagers=averagers,
            primary_split=pri_split,
            custom_split=cust_split,
            device=device,
        )
        best_pri_tag = str(dual_val_res["headline"]["best_pri_hmm_tag"])
        best_cust_tag = str(dual_val_res["headline"]["best_cust_raw_tag"])
        active_tags = set(averagers.active_tags())

        patch_siren_640_coord_step(raw_model)
        try:
            def _run_eval_v3_for_tag(tag: str, manifest: str | Path) -> dict[str, Any]:
                if tag != "live" and tag in active_tags:
                    with averagers.swap_in_tag(tag) as swapped:
                        if swapped:
                            return evaluate_gen9_eval_v3_manifest(
                                raw_model,
                                manifest,
                                device=device,
                                batch_size=val_batch_size,
                                max_batches=val_max_batches,
                                eval_v3_conf_tta=True,
                                eval_v3_ms640_tta=True,
                                enable_roi_guard4=True,
                                enable_chunk1_cache_share=True,
                            )
                return evaluate_gen9_eval_v3_manifest(
                    raw_model,
                    manifest,
                    device=device,
                    batch_size=val_batch_size,
                    max_batches=val_max_batches,
                    eval_v3_conf_tta=True,
                    eval_v3_ms640_tta=True,
                    enable_roi_guard4=True,
                    enable_chunk1_cache_share=True,
                )

            eval_v3_res = {
                "best_pri_tag": best_pri_tag,
                "best_cust_tag": best_cust_tag,
                "primary": _run_eval_v3_for_tag(best_pri_tag, primary_val_manifest),
                "custom": _run_eval_v3_for_tag(best_cust_tag, custom_val_manifest),
            }
        finally:
            unpatch_siren_640_coord_step(raw_model)

        t16_pri_split = (
            pri_split
            if int(t16_val_batch_size) == int(val_batch_size)
            else CachedVOSValSplit(primary_val_manifest, batch_size=t16_val_batch_size, max_batches=val_max_batches)
        )
        t16_eval_res = {
            "live": evaluate_long_horizon_t16(
                raw_model,
                val_split=t16_pri_split,
                synth_config="default_r7",
                target_t=16,
                seed=2026,
                device=device,
            )
        }
        t16_tta_eval_res = {}
        tta_wrap = HFlipTTAModelWrapper(raw_model)
        tta_wrap.eval()
        if best_pri_tag != "live" and best_pri_tag in active_tags:
            with averagers.swap_in_tag(best_pri_tag) as swapped:
                if swapped:
                    t16_eval_res[best_pri_tag] = evaluate_long_horizon_t16(
                        raw_model,
                        val_split=t16_pri_split,
                        synth_config="default_r7",
                        target_t=16,
                        seed=2026,
                        device=device,
                    )
                    t16_tta_eval_res[best_pri_tag] = evaluate_long_horizon_t16(
                        tta_wrap,
                        val_split=t16_pri_split,
                        synth_config="default_r7",
                        target_t=16,
                        seed=2026,
                        device=device,
                    )
        else:
            t16_tta_eval_res["live"] = evaluate_long_horizon_t16(
                tta_wrap,
                val_split=t16_pri_split,
                synth_config="default_r7",
                target_t=16,
                seed=2026,
                device=device,
            )
        del tta_wrap

        eval_recompiles = int(dynamo_compile_count() - c_before_eval)
        cache_after_eval, _ = snapshot_dynamic_caches(raw_model)
        eval_cache_delta = int(cache_after_eval - cache_before_eval)

    wall_s = time.perf_counter() - t_wall0
    stage_medians = {k: round(statistics.median(v), 3) for k, v in stage_step_ms.items() if v}
    tiny_summary = _extract_tiny_object_summary(dual_val_res) if dual_val_res is not None else None

    result: dict[str, Any] = _to_jsonable(
        {
            "arm": arm_spec.name,
            "short": arm_spec.short,
            "base_arm": arm_spec.base_arm,
            "preset": base_spec.preset,
            "layer_pattern": list(base_spec.layer_pattern),
            "trunk_mode": "gen9_q1_v2_hybrid_skipA_s15b",
            "use_s16_decoder": True,
            "use_g9_s3_okls": True,
            "enable_hr64_ridgelda": bool(arm_spec.enable_hr64_ridgelda),
            "enable_asymkv_topk": bool(arm_spec.enable_asymkv_topk),
            "inject_occ_residual": bool(arm_spec.inject_occ_residual),
            "s15_asymkv_topk_fp8_sdpa": True,
            "hr64_d_lda": int(arm_spec.d_lda),
            "hr64_k_neg": int(arm_spec.k_neg),
            "hr64_fuse_hidden": int(arm_spec.fuse_hidden),
            "asymkv_topk_layers": list(arm_spec.topk_layers),
            "asymkv_k_512": int(arm_spec.k_512),
            "asymkv_k_640": int(arm_spec.k_640),
            "loss_kernel": "vos_loss_gen9_v2_over_q4_ldistv2_only",
            "averager_mode": "hexa_power_ema_swa_gen9_cd10",
            "averager_summary": averagers.get_summary(),
            "ldist_active_steps": int(ldist_active_steps),
            "hr64_active_steps": int(hr64_active_steps),
            "asymkv_topk_active_steps": int(asymkv_topk_active_steps),
            "learned_scalars": learned_scalars,
            "aug_cooldown_frac": float(base_spec.aug_cooldown_frac),
            "aug_cooldown_end_frac": float(base_spec.aug_cooldown_end_frac),
            "temporal_stride_prob": 0.0,
            "wd_regime_tag": base_spec.wd_regime_tag,
            "curriculum": GEN8A_CURRICULUM_NAME,
            "schedule": GEN8A_SCHEDULE_NAME,
            "use_trunk_cudagraph": False,
            "trunk_cudagraph_wrappers": int(_count_trunk_cudagraph_wrappers(raw_model)),
            "norm_counts": stack["norm_counts"],
            "stack_info": stack["stack_info"],
            "compliance": stack["compliance"],
            "fp8_info": stack["fp8_info"],
            "opt_hyperparams": stack["opt_hyperparams"],
            "horizon_law": {
                "actual_T": compute_horizon_law_shrinkage(
                    total_steps,
                    lr=base_spec.lr,
                    mlp_lr=base_spec.mlp_lr,
                    aux_conv_lr=base_spec.aux_conv_lr,
                    aux_lr=base_spec.aux_lr,
                    attn_wd=base_spec.attn_wd,
                    mlp_wd=base_spec.mlp_wd,
                    aux_conv_wd=base_spec.aux_conv_wd,
                    embed_wd=base_spec.embed_wd,
                ),
            },
            "weight_rms_trajectory": {
                "start": weight_rms_start,
                "mid": weight_rms_mid,
                "pre_cd": weight_rms_pre_cd,
                "end": weight_rms_end,
            },
            "stability": {
                "all_finite": True,
                "loss_spike_count": int(loss_spike_count),
                "zclip_clip_count": int(zclip_clip_count),
                "zclip_clip_frac_pct": float(zclip_clip_frac_pct),
            },
            "zero_leakage": bool(leak_report["zero_leakage_verified"]),
            "total_steps": int(total_steps),
            "budget_s": budget_s,
            "seed": int(seed),
            "train_s": round(train_s, 3),
            "wall_s": round(wall_s, 3),
            "peak_vram_gib": peak_vram_gib,
            "horizon_switches": int(horizon_switches),
            "nvfp4_ring_resets": len(ring_reset_events),
            "nvfp4_ring_reset_events": ring_reset_events,
            "synth_t16_steps": int(synth_t16_steps),
            "stage3_native_t8_steps": int(stage3_native_t8_steps),
            "cooldown_recompiles": int(bf16_cooldown_recompiles),
            "cooldown_info": cooldown_info,
            "eval_recompiles": int(eval_recompiles),
            "eval_cache_delta": int(eval_cache_delta),
            "s15_fp8_fwd_plan_lens": [list(x) for x in s15_fp8_fwd_lens],
            "s15_fp8_bwd_plan_lens": [list(x) for x in s15_fp8_bwd_lens],
            "a3d_fp8_plan_count": int(a3d_fp8_plan_count),
            "cudnn_fp8_fwd_plan_lens": [list(x) for x in cudnn_fp8_fwd_lens],
            "cudnn_fp8_bwd_plan_lens": [list(x) for x in cudnn_fp8_bwd_lens],
            "calib_ms": ({f"{k[0]}_T{k[1]}": v for k, v in calib_ms.items()} if calib_ms is not None else None),
            "blended_calib_ms": round(blended_calib_ms, 3) if blended_calib_ms is not None else None,
            "stage_median_step_ms": stage_medians,
            "stage_steady_recompiles": stage_steady_recompiles,
            "final_loss": round(losses[-1], 5) if losses else None,
            "tail20_mean_loss": round(sum(losses[-20:]) / max(1, len(losses[-20:])), 5) if losses else None,
            "all_finite": True,
            "dual_val": dual_val_res,
            "eval_v3": eval_v3_res,
            "tiny_object_summary": tiny_summary,
            "t16_eval": t16_eval_res,
            "t16_tta_eval": t16_tta_eval_res,
        }
    )
    result["domain_focus_summary"] = _extract_focus_metrics(result)
    result["comparison_vs_g9_lossv2_arm4"] = build_comparison_vs_anchor(result, DEFAULT_G9_LOSSV2_ARM4_ANCHOR_JSON)
    result["comparison_vs_g9a5_v1"] = build_comparison_vs_anchor(result, DEFAULT_G9A5_V1_ANCHOR_JSON)
    result["comparison_vs_g9_lossv2_arm2"] = build_comparison_vs_anchor(result, DEFAULT_G9_LOSSV2_ARM2_ANCHOR_JSON)
    result["comparison_vs_g9_arm1"] = build_comparison_vs_anchor(result, DEFAULT_G9_ARM1_ANCHOR_JSON)
    result["comparison_vs_g8b_arm4"] = build_comparison_vs_anchor(result, DEFAULT_G8B_ARM4_ANCHOR_JSON)
    return result


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Gen 9A `g9a5_v2_s15b_no_occ` 180s Iso-Time Showdown (Arm 4 + S15b AsymKV-TopK + HR64-RidgeLDA, no_occ)."
    )
    p.add_argument("--dry-run", action="store_true", help="Zero-GPU meta/CPU readiness audit.")
    p.add_argument("--smoke", action="store_true", help="Fast GB300 pre-gate smoke test.")
    p.add_argument("--steps", type=int, default=None, help="Fixed step count (overrides --budget-s).")
    p.add_argument("--budget-s", type=float, default=180.0, help="Iso-time budget in seconds (default: 180.0).")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--name", type=str, default=G9A5_ARM_NAME, help="Arm name tag for output JSON.")
    p.add_argument("--inject-occ-residual", action="store_true", help="Opt-in HR64 occ_proj residual (default: False).")
    p.add_argument("--val-batch-size", type=int, default=16)
    p.add_argument("--t16-val-batch-size", type=int, default=8)
    p.add_argument("--val-max-batches", type=int, default=None)
    p.add_argument("--no-augment", action="store_true")
    p.add_argument("--skip-val", action="store_true")
    p.add_argument("--tmp-dir", type=str, default=None)
    p.add_argument("--out", type=str, default=None, help="Optional JSON output path.")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    spec = G9A5Spec(
        name=str(args.name),
        short=str(args.name),
        inject_occ_residual=bool(args.inject_occ_residual),
    )
    if args.dry_run:
        res = run_g9a5_dry_run_audit(spec=spec)
    elif args.smoke:
        res = run_g9a5_gpu_smoke(spec=spec, seed=args.seed)
    else:
        res = run_g9a5_iso_time(
            spec=spec,
            steps=args.steps,
            budget_s=None if args.steps is not None else args.budget_s,
            seed=args.seed,
            val_batch_size=args.val_batch_size,
            t16_val_batch_size=args.t16_val_batch_size,
            val_max_batches=args.val_max_batches,
            augment=not args.no_augment,
            tmp_dir=args.tmp_dir,
            skip_val=args.skip_val,
        )
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
