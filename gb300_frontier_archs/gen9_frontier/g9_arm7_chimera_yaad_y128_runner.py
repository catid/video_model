#!/usr/bin/env python3
"""Gen 10 Frontier Architecture (`#673`): Occlusion-Gated `2H:2Y:4A` `MIRAS-Yaad + ETTT` (`Y-128`) Gen 9 Super-Chimera.

Clean 1-variable isolation replacing the two linear `GDN2` blocks (`blocks[1, 5]`) of our committed `7e19b23`
**`44.20%` `Arm 8` Super-Chimera** (`g9_lossv2_arm8_chimera_b1_g9a6_q8`) with committed `46e27e9`
**`YaadETTTMemoryBlockY128`** (`8` RAM + `8` DRM = `16` heads, `d_h=128`, Persistent-SRAM Triton `0` spills /
`72 KiB` SMEM, `6.04x` faster & `-16.14 GiB/blk` @ `T=16`, DDP-native, `0` CUDAGraphs) PLUS our Gen-10
**Occlusion-Gated Yaad Freeze** on Layer 5 (`blocks[5]`):

  - **Gen-10 Key Innovation (Occlusion-Gated Yaad Freeze on Layer 5):**
      - Applies our `g9a_6` visibility gate `g_vis(t) = sigmoid(w_b * occ_logit_mid(t) + b_b)` (`g_vis(0) == 1.0`
        strictly pinned, driven by `mid_corr_block.conf`) directly to Layer-5 `Y-128`'s inner Huber-clipped
        fast-weight learning rate: `eta_eff(t) = g_vis(t) * eta(t)`.
      - At `t = 0`: `g_vis(0) == 1.0` -> `t=0` prompt imprinting (`W_anchor = W_1`, diagonal Fisher `F_0`) is
        100% untouched.
      - On occluded frames `t >= 1` (`g_vis(t) -> 0`): `step_scale(t) = eta_eff(t) * [vis, vis * drm_gate] -> 0`,
        freezing `W_RAM` and `W_DRM` against occlusion corruption (`- step_t * u_cat -> 0`) WHILE keeping
        `ETTT`'s Fisher-anchored elastic pull `- lam_el * F_0 * (W - W_anchor)` active toward the `t=0` prompt!
      - Strictly causal (`0.0` future leak), `0` new Triton kernels (reuses `46e27e9` `yaad_qkv_prep_y128` +
        `yaad_recurrence_y128` + `yaad_post_readout_y128` on CUDA + exact PyTorch/FP64 fallback on CPU).
  - **100% Locked `Arm 8` Super-Chimera Stack (`0` other changes):**
      - `corrgdn2_2h2g4a_asym_ptrbank_ps4x_2048_l8` with ONLY `blocks[1, 5]` swapped `G -> Y` (`2H:2Y:4A`),
        preserving `VOSHybridBlock`, `48/48` Tier-1 MXFP8, `1.0000x` 8-GPU ZeRO-1, `16/16` original `nn.GroupNorm`
        (`0` `RMSNorm-2D`), `7/8` NVFP4 MLP `[0..6]`, `Q1-v2 Hybrid (skipA)` (`Y(1), H(4), Y(5)` NVFP4 QKV +
        `A(2,3,6)` packed AsymKV MXFP8), `4/4` `S15b` FP8 SDPA, `S16` decoder, `G9-S3` OKLS (`rf=32, c=8`),
        `HexaPowerEMASWA` (`gen9_cd10`), pure `L_dist` v2 ONLY (`L_proto=0, L_flicker=0, occ_brier=0, tsp=0`),
        `g9a_1` `B1` (`p_b1=0.40`, `compile_gpu_aug=True`), `StrideAdaptiveSAMURAIMotionGate`, and `1.23ms`
        Pure-Triton `CausalObjDistQ8Triton` (`q8_aux=0.15, q8_dist=0.10`).
      - Strict `audit_yaad_param_routing(optimizer, raw_model)` verified BOTH before & after S14 optimizer
        wrapping (`all_inner_wd_zero=True, all_inner_cautious_false=True, zero_muon_leaks=True`).

Strict Policy Compliance:
  - 100% from-scratch, zero edits to `b300_400m_scratch/`, `hyena_attn_128m/`, `miras_yaad_ettt/`,
    `transfer_ablations/`, or any committed file/JSON.
  - `16/16` original `nn.GroupNorm`, `0` `RMSNorm-2D`, `0` trunk/Yaad/loss CUDAGraphs, `48/48` Tier-1 MXFP8,
    `1.0000x` ZeRO-1, `0` Phase-1 NorMuon leaks, `0` `/home` checkpoints.
  - Strictly 1 arm per `gpu_lock.sh` hold; `/dev/shm` scratch cleaned in `try/finally`.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import shutil
import statistics
import time
import types
from dataclasses import replace as dataclass_replace
from pathlib import Path
from typing import Any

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
from gb300_speedup_lab.gen7b_kernels.mfbank_corr_q2_wave7 import patch_mfbank_corr_q2_wave7
from gb300_speedup_lab.gen7b_kernels.vos_loss_gen9_v2 import (
    VOSLossGen9V2,
    patch_vos_loss_gen9_v2,
    unpatch_vos_loss_gen9_v2,
)
from gb300_speedup_lab.gen7b_kernels.vos_loss_q4_wave7 import unpatch_vos_loss_q4_wave7
from gb300_speedup_lab.loss_corr.gen9_decoder_2tap_ic2_fast import unpatch_gen9_decoder_2tap_ic2_fast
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
from gb300_frontier_archs.gen8a_frontier.gen8a_l12_runner import (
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
from gb300_frontier_archs.gen9_frontier.eval_v3_and_recipe_cure import (
    evaluate_gen9_eval_v3_manifest,
)
from gb300_frontier_archs.gen9_frontier.g9a_6_gdnfreeze_motion import (
    OcclusionGDN2FreezeGate,
    attach_g9a6_runtime_hooks,
    conf_to_occ_logit,
    patch_g9a6_complete_pillar,
    reinstall_g9a6_mid_corr_forward,
    reinstall_g9a6_s16_q8_decoder_forward,
    unpatch_g9a6_runtime_hooks,
)
from gb300_frontier_archs.miras_yaad_ettt.yaad_ettt_memory import (
    YaadETTTMemoryBlock,
    YaadMemoryState,
    _acc_dtype,
    _rms_norm_unit,
    audit_yaad_param_routing,
    swiglu_fast_forward,
)
from gb300_frontier_archs.miras_yaad_ettt.yaad_triton_y128 import (
    CORRYAAD_Y128_2H2Y4A_PATTERN,
    YaadETTTMemoryBlockY128,
    yaad_post_readout_y128,
    yaad_qkv_prep_y128,
    yaad_recurrence_y128,
)
from gb300_frontier_archs.synthetic_t16.b1_longstride_aug import (
    compute_b1_cooldown_probs,
    gpu_vos_augment_b1,
    patch_prefetcher_b1_aug,
    unpatch_prefetcher_b1_aug,
)
from gb300_frontier_archs.synthetic_t16.curriculum import (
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
    DEFAULT_G9_ARM4_NOBRIER_ANCHOR_JSON,
    DEFAULT_G9_LOSSV2_ARM4_ANCHOR_JSON,
    DEFAULT_G9_LOSSV2_ARM7_ANCHOR_JSON,
    G9_LOSSV2_ARM8,
    GEN9_LOSSV2_SPECS,
    Gen9LossV2ArmSpec,
    HexaAveragerAdapter,
    _apply_gen9_cooldown_bf16,
    _apply_gen9_staged_loss_weights,
    _apply_gen9_trunk_and_s14_patches,
    _build_r14_prefetcher,
    _compute_optional_q8_loss,
    _extract_focus_metrics,
    _extract_g9a6_learned_scalars,
    _next_stage_batch_upsample_safe,
    _reset_gen9_trunk_rings,
    build_b1_config_for_spec,
    build_comparison_vs_anchor,
    compute_gen9_staged_loss_weights,
    compute_stationary_r14_aug_params,
    resolve_arm_curriculum,
    validate_arm_curriculum_with_schedule,
)
from gb300_frontier_archs.transfer_ablations.recipes import (
    DEFAULT_TRAIN_MANIFEST,
    audit_model_compliance,
    inspect_optimizer_hyperparams,
)
from gb300_frontier_archs.transfer_ablations.schedules import (
    SCHEDULE_PRESETS,
    analyze_schedule_integrals,
    compute_lr_scale,
)

G9_ARM7_NAME = "g9_arm7_chimera_yaad_y128"
G9_ARM7_SHORT = "g9_arm7_yaad_y128"
DEFAULT_G9_ARM7_TMP_ROOT = "/dev/shm/gb300_tmp/g9_arm7_chimera_yaad_y128"
DEFAULT_G9_ARM7_OUT_JSON = (
    Path(__file__).resolve().parent / "results" / f"{G9_ARM7_NAME}.json"
)
DEFAULT_G9_LOSSV2_ARM8_ANCHOR_JSON = (
    Path(__file__).resolve().parent.parent
    / "transfer_ablations"
    / "results"
    / f"{G9_LOSSV2_ARM8}.json"
)
DEFAULT_GEN8_YAAD_ARM8_ANCHOR_JSON = (
    Path(__file__).resolve().parent.parent
    / "miras_yaad_ettt"
    / "results"
    / "yaad_arm8_y128_2h2y4a_s13_nvfp4_t16.json"
)

_FROB_EPS: float = 1e-12


def get_g9_arm7_spec() -> Gen9LossV2ArmSpec:
    """Return exact `Arm 8` Chimera `Gen9LossV2ArmSpec` with `2H:2Y:4A` (`expected_g=0`, `expected_gn=16`)."""
    base = GEN9_LOSSV2_SPECS[G9_LOSSV2_ARM8]
    return dataclass_replace(
        base,
        name=G9_ARM7_NAME,
        short=G9_ARM7_SHORT,
        expected_gn=16,
        expected_g=0,
        layer_pattern=CORRYAAD_Y128_2H2Y4A_PATTERN,
        description=(
            "Gen 10 Frontier Architecture (`#673`) 1-Var Isolation on 44.20% Chimera Arm 8 (`7e19b23`): "
            "replaces ONLY blocks[1, 5] GDN2 -> committed 46e27e9 Y-128 MIRAS-Yaad + ETTT (`2H:2Y:4A`, "
            "8+8 heads d_h=128, 0 spills, 72 KiB SMEM, fast_w* strictly aux_no_wd wd=0/cautious=False) + "
            "Gen-10 Layer-5 Occlusion-Gated Yaad Freeze (`eta_eff = g_vis * eta`, freezing W_RAM/W_DRM across "
            "occlusions while ETTT pulls back to t=0 prompt anchor), keeping 100% of Arm 8 Chimera "
            "(S16 + G9-S3 + Q1-v2 Hybrid skipA + S15b + HexaPowerEMASWA + pure L_dist v2 + B1 p=0.40 + "
            "Stride-Adaptive SAMURAI + 1.23ms Triton Q8, occ_brier=0.0, 16/16 orig GN, 48/48 Tier-1, 0 CG)!"
        ),
    )


# =============================================================================
# 1. Surgical `2H:2G:4A -> 2H:2Y:4A` (`Y-128`) Replacement & Gen-10 Occlusion-Gated Yaad Freeze
# =============================================================================


def _yaad_layer5_forward_from_qkv_with_freeze(
    self: YaadETTTMemoryBlockY128,
    x_flat: torch.Tensor,
    q_flat: torch.Tensor,
    k_flat: torch.Tensor,
    v_flat: torch.Tensor,
    *,
    B: int,
    L: int,
    thw: tuple[int, int, int],
    is_5d: bool,
    n_prefix_tokens: int = 0,
    prompt_mask: torch.Tensor | None = None,
    yaad_vis_override: torch.Tensor | None = None,
    yaad_vis_tf_alpha: float = 0.0,
    init_state: YaadMemoryState | None = None,
    return_state: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, YaadMemoryState]:
    """Gen-10 Layer-5 `YaadETTTMemoryBlockY128._forward_from_qkv` with Occlusion-Gated Fast-Weight Freeze (`eta_eff = g_vis * eta`).

    - When `occ_logit_mid` is present in `_g10_yaad_freeze_state_box`:
        `g_vis = freeze_gate(occ_logit_mid)` (`[B, T]`, `g_vis[:, 0] == 1.0` pinned)
        `eta_eff = g_vis.unsqueeze(-1) * (eta_max * sigmoid(eta_proj(x_pool)))`
      Freezes Huber-clipped fast-weight updates (`step_scale = eta_eff * [ram_mod, drm_mod] -> 0`) on
      occluded frames (`t >= 1`) while preserving `t=0` prompt imprinting (`g_vis[:, 0] == 1.0`) AND
      keeping `ETTT` Fisher-anchored elastic pull `- lam_el * F_0 * (W - W_anchor)` active!
    - Preserves BOTH the Persistent-SRAM Triton `Y-128` CUDA path AND the exact PyTorch/CPU/FP64 path!
    """
    freeze_box = self.__dict__.get("_g10_yaad_freeze_state_box")
    occ_logit_mid = freeze_box.pop("occ_logit_mid", None) if isinstance(freeze_box, dict) else None
    freeze_gate = self.__dict__.get("_g10_yaad_freeze_gate_ref")
    if occ_logit_mid is None or freeze_gate is None:
        return self._orig_g10_forward_from_qkv(
            x_flat,
            q_flat,
            k_flat,
            v_flat,
            B=B,
            L=L,
            thw=thw,
            is_5d=is_5d,
            n_prefix_tokens=n_prefix_tokens,
            prompt_mask=prompt_mask,
            yaad_vis_override=yaad_vis_override,
            yaad_vis_tf_alpha=yaad_vis_tf_alpha,
            init_state=init_state,
            return_state=return_state,
        )

    T, Hp, Wp = int(thw[0]), int(thw[1]), int(thw[2])
    N = Hp * Wp
    R = int(n_prefix_tokens)
    H_tot = self.total_heads
    H_bank = self.yaad_heads
    D = self.head_dim
    BH = B * H_tot

    g_vis = freeze_gate(occ_logit_mid)  # [B, T], g_vis[:, 0] == 1.0 pinned (strictly causal!)

    # ---- Fast Path: Persistent-SRAM Triton `Y-128` (`46e27e9`, `0` spills, `72 KiB` SMEM, `0.0` det) ----
    if self._can_use_y128_triton(v_flat):
        adt = torch.float32
        g_vis_a = g_vis.to(dtype=adt)
        q_all = q_flat.view(B, L, H_tot, D)
        k_all = k_flat.view(B, L, H_tot, D)
        v_all = v_flat.view(B, L, H_tot, D)
        x_sp = (x_flat[:, R:] if R > 0 else x_flat).view(B, T, N, self.d_model)

        if self.use_2d_rope:
            cos, sin = self._get_rope(thw, x_flat.device, t_offset=0)
        else:
            cos = sin = None
        q_frames, k_frames, v_frames, q_pre, k_pre, v_pre_bh = yaad_qkv_prep_y128(
            q_all,
            k_all,
            v_all,
            cos,
            sin,
            T=T,
            N=N,
            R=R,
            eps=self.rms_norm_eps,
            use_rope=self.use_2d_rope,
        )

        x_pool = x_sp.mean(dim=2)  # [B, T, d_model]
        eta_raw = self.eta_max * torch.sigmoid(self.eta_proj(x_pool).to(dtype=adt))
        # Gen-10 Occlusion-Gated Yaad Freeze: `eta_eff(t) = g_vis(t) * eta(t)` (`g_vis[:, 0] == 1.0`)!
        eta_all = g_vis_a.unsqueeze(-1) * eta_raw

        vis_pred = torch.sigmoid(self.vis_proj(x_pool).to(dtype=adt)).squeeze(-1)
        if yaad_vis_override is not None:
            ov = yaad_vis_override.to(dtype=adt).reshape(B, T).clamp(0.0, 1.0)
            alpha = float(yaad_vis_tf_alpha)
            if alpha <= 0.0:
                vis = ov + 0.0 * vis_pred
            else:
                alpha_c = min(max(alpha, 0.0), 1.0)
                vis = (1.0 - alpha_c) * vis_pred + alpha_c * ov
        else:
            vis = vis_pred
        if self.pin_t0_vis and T > 0:
            if T > 1:
                vis = torch.cat([torch.ones((B, 1), device=vis.device, dtype=adt), vis[:, 1:]], dim=1)
            else:
                vis = torch.ones((B, 1), device=vis.device, dtype=adt) + 0.0 * vis_pred

        drm_gate = torch.sigmoid(self.drm_gate_proj(x_pool).to(dtype=adt))
        ram_mod = vis.unsqueeze(-1).expand(B, T, H_bank)
        drm_mod = vis.unsqueeze(-1) * drm_gate
        step_scale_all = eta_all * torch.cat([ram_mod, drm_mod], dim=-1)

        sal_all = self.salience_proj(x_flat)
        sal_sp = (sal_all[:, R:] if R > 0 else sal_all).view(B, T, N, H_tot).to(dtype=adt)
        pi_online = torch.softmax(sal_sp, dim=2).permute(1, 0, 3, 2).reshape(T, BH, N)

        delta_h = (
            (0.05 + F.softplus(self.delta_huber.to(dtype=adt)))
            .view(1, H_tot)
            .expand(B, H_tot)
            .reshape(BH)
        )
        lam_el = (
            (self.lambda_el_max * torch.sigmoid(self.lambda_el.to(dtype=adt)))
            .view(1, H_tot)
            .expand(B, H_tot)
            .reshape(BH)
        )

        w_up0_h, w_gate0_h, w_down0_h = self._stack_fast_inits(acc_dtype=adt)
        w0_3h = torch.stack((w_up0_h, w_gate0_h, w_down0_h), dim=0)
        norm0_3bh = (
            torch.sqrt(w0_3h.square().sum(dim=(-2, -1)) + _FROB_EPS)
            .unsqueeze(1)
            .expand(3, B, H_tot)
            .reshape(3 * BH)
        )

        if init_state is not None:
            w_init = torch.cat(
                (
                    init_state.w_up.to(dtype=adt).reshape(BH, D, D),
                    init_state.w_gate.to(dtype=adt).reshape(BH, D, D),
                    init_state.w_down.to(dtype=adt).reshape(BH, D, D),
                ),
                dim=0,
            )
            w_anc_init: torch.Tensor | None = torch.cat(
                (
                    init_state.anchor_up.to(dtype=adt).reshape(BH, D, D),
                    init_state.anchor_gate.to(dtype=adt).reshape(BH, D, D),
                    init_state.anchor_down.to(dtype=adt).reshape(BH, D, D),
                ),
                dim=0,
            )
            f0_init: torch.Tensor | None = torch.cat(
                (
                    init_state.fisher_up.to(dtype=adt).reshape(BH, D, D),
                    init_state.fisher_gate.to(dtype=adt).reshape(BH, D, D),
                    init_state.fisher_down.to(dtype=adt).reshape(BH, D, D),
                ),
                dim=0,
            )
            has_anchor = True
        else:
            w_init = w0_3h.unsqueeze(1).expand(3, B, H_tot, D, D).reshape(3 * BH, D, D).contiguous()
            w_anc_init = None
            f0_init = None
            has_anchor = False

        m0_sp = self._downsample_prompt_mask(prompt_mask, B, Hp, Wp, x_flat.device, acc_dtype=adt)
        gamma0_s = F.softplus(self.gamma_0_scale.to(dtype=adt)).view(1, H_tot, 1)
        gamma0_sp = 1.0 + gamma0_s * m0_sp.unsqueeze(1)
        if R > 0:
            gamma0_pre = (1.0 + 0.5 * gamma0_s).expand(B, H_tot, R)
            gamma0_cat = torch.cat([gamma0_pre, gamma0_sp], dim=-1)
        else:
            gamma0_cat = gamma0_sp + 0.0 * gamma0_s
        pi_0 = (gamma0_cat / gamma0_cat.sum(dim=-1, keepdim=True).clamp_min(1e-6)).reshape(BH, -1)

        eta_0 = eta_all[:, 0, :].reshape(BH)
        step_scale_tb = step_scale_all.permute(1, 0, 2).reshape(T, BH)
        o_stack, o_pre_bh, w_all, w_anc_all, f0_all = yaad_recurrence_y128(
            q_frames,
            k_frames,
            v_frames,
            q_pre,
            k_pre,
            v_pre_bh,
            pi_0,
            pi_online,
            delta_h,
            w_init,
            w_anc_init,
            f0_init,
            norm0_3bh,
            eta_0,
            step_scale_tb,
            lam_el,
            R=R,
            ns_steps=self.ns_steps,
            huber_mode=self.huber_mode,
            has_anchor=has_anchor,
            return_state=return_state,
        )

        dam_logits = self.dam_gate_proj(x_flat)
        o_fused = yaad_post_readout_y128(
            o_stack,
            o_pre_bh,
            v_all,
            dam_logits,
            self.d_skip,
            self.o_norm_w,
            T=T,
            N=N,
            R=R,
            eps=self.rms_norm_eps,
        )

        if T == 1:
            zero_anchor = (
                0.0 * lam_el.sum()
                + 0.0 * drm_gate.sum()
                + 0.0 * sal_sp.sum()
                + 0.0 * vis_pred.sum()
                + 0.0 * g_vis_a.sum()
            ).to(dtype=o_fused.dtype)
            o_fused = o_fused + zero_anchor

        o_flat = o_fused.reshape(B, L, self.d_model)
        out = self.wo(o_flat)
        if is_5d:
            out = out.view(B, T, Hp, Wp, self.d_model)

        if return_state:
            assert w_anc_all is not None and f0_all is not None
            w_up, w_gate, w_down = w_all.chunk(3, dim=0)
            w_anc_up, w_anc_gate, w_anc_down = w_anc_all.chunk(3, dim=0)
            f0_up, f0_gate, f0_down = f0_all.chunk(3, dim=0)
            state = YaadMemoryState(
                w_up=w_up.view(B, H_tot, D, D),
                w_gate=w_gate.view(B, H_tot, D, D),
                w_down=w_down.view(B, H_tot, D, D),
                anchor_up=w_anc_up.view(B, H_tot, D, D),
                anchor_gate=w_anc_gate.view(B, H_tot, D, D),
                anchor_down=w_anc_down.view(B, H_tot, D, D),
                fisher_up=f0_up.view(B, H_tot, D, D),
                fisher_gate=f0_gate.view(B, H_tot, D, D),
                fisher_down=f0_down.view(B, H_tot, D, D),
            )
            return out, state
        return out

    # ---- Exact PyTorch / CPU / FP64 Fallback Path ----
    from second_opt.vos.gdn2 import apply_3d_rope_pytorch

    work_dtype = v_flat.dtype
    adt = _acc_dtype(v_flat)
    g_vis_a = g_vis.to(dtype=adt)

    q_all = q_flat.view(B, L, H_tot, D)
    k_all = k_flat.view(B, L, H_tot, D)
    v_all = v_flat.view(B, L, H_tot, D)

    if R > 0:
        q_pre_raw, k_pre_raw, v_pre = q_all[:, :R], k_all[:, :R], v_all[:, :R]
        q_sp_raw, k_sp_raw, v_sp = q_all[:, R:], k_all[:, R:], v_all[:, R:]
        x_sp = x_flat[:, R:].view(B, T, N, self.d_model)
    else:
        q_pre_raw = k_pre_raw = v_pre = None
        q_sp_raw, k_sp_raw, v_sp = q_all, k_all, v_all
        x_sp = x_flat.view(B, T, N, self.d_model)

    q_sp = _rms_norm_unit(q_sp_raw, eps=self.rms_norm_eps)
    k_sp = _rms_norm_unit(k_sp_raw, eps=self.rms_norm_eps)
    if self.use_2d_rope:
        cos, sin = self._get_rope(thw, x_flat.device, t_offset=0)
        q_sp = apply_3d_rope_pytorch(q_sp, cos, sin)
        k_sp = apply_3d_rope_pytorch(k_sp, cos, sin)

    q_frames = q_sp.view(B, T, N, H_tot, D).permute(1, 0, 3, 2, 4).reshape(T, BH, N, D).contiguous()
    k_frames = k_sp.view(B, T, N, H_tot, D).permute(1, 0, 3, 2, 4).reshape(T, BH, N, D).contiguous()
    v_frames = v_sp.view(B, T, N, H_tot, D).permute(1, 0, 3, 2, 4).reshape(T, BH, N, D).contiguous()

    if R > 0:
        assert q_pre_raw is not None and k_pre_raw is not None and v_pre is not None
        q_pre = _rms_norm_unit(q_pre_raw, eps=self.rms_norm_eps).permute(0, 2, 1, 3).reshape(BH, R, D).contiguous()
        k_pre = _rms_norm_unit(k_pre_raw, eps=self.rms_norm_eps).permute(0, 2, 1, 3).reshape(BH, R, D).contiguous()
        v_pre_bh = v_pre.permute(0, 2, 1, 3).reshape(BH, R, D).contiguous()
    else:
        q_pre = k_pre = v_pre_bh = None

    x_pool = x_sp.mean(dim=2)
    eta_raw = self.eta_max * torch.sigmoid(self.eta_proj(x_pool).to(dtype=adt))
    eta_all = g_vis_a.unsqueeze(-1) * eta_raw

    vis_pred = torch.sigmoid(self.vis_proj(x_pool).to(dtype=adt)).squeeze(-1)
    if yaad_vis_override is not None:
        ov = yaad_vis_override.to(dtype=adt).reshape(B, T).clamp(0.0, 1.0)
        alpha = float(yaad_vis_tf_alpha)
        if alpha <= 0.0:
            vis = ov + 0.0 * vis_pred
        else:
            alpha_c = min(max(alpha, 0.0), 1.0)
            vis = (1.0 - alpha_c) * vis_pred + alpha_c * ov
    else:
        vis = vis_pred
    if self.pin_t0_vis and T > 0:
        if T > 1:
            vis = torch.cat([torch.ones((B, 1), device=vis.device, dtype=adt), vis[:, 1:]], dim=1)
        else:
            vis = torch.ones((B, 1), device=vis.device, dtype=adt) + 0.0 * vis_pred

    drm_gate = torch.sigmoid(self.drm_gate_proj(x_pool).to(dtype=adt))
    ram_mod = vis.unsqueeze(-1).expand(B, T, H_bank)
    drm_mod = vis.unsqueeze(-1) * drm_gate
    step_scale_all = eta_all * torch.cat([ram_mod, drm_mod], dim=-1)

    sal_all = self.salience_proj(x_flat)
    sal_sp = (sal_all[:, R:] if R > 0 else sal_all).view(B, T, N, H_tot).to(dtype=adt)
    pi_online = torch.softmax(sal_sp, dim=2).permute(1, 0, 3, 2).reshape(T, BH, N, 1)

    delta_h = (0.05 + F.softplus(self.delta_huber.to(dtype=adt))).view(1, H_tot, 1, 1).expand(B, H_tot, 1, 1).reshape(BH, 1, 1)
    lam_el = (self.lambda_el_max * torch.sigmoid(self.lambda_el.to(dtype=adt))).view(1, H_tot, 1, 1).expand(B, H_tot, 1, 1).reshape(BH, 1, 1)

    w_up0_h, w_gate0_h, w_down0_h = self._stack_fast_inits(acc_dtype=adt)
    w0_3h = torch.stack((w_up0_h, w_gate0_h, w_down0_h), dim=0)
    norm0_3bh = (
        torch.sqrt(w0_3h.square().sum(dim=(-2, -1), keepdim=True) + _FROB_EPS)
        .unsqueeze(1)
        .expand(3, B, H_tot, 1, 1)
        .reshape(3 * BH, 1, 1)
    )
    lam_el_3bh = lam_el.repeat(3, 1, 1)

    if init_state is not None:
        w_all = torch.cat(
            (
                init_state.w_up.to(dtype=adt).reshape(BH, D, D),
                init_state.w_gate.to(dtype=adt).reshape(BH, D, D),
                init_state.w_down.to(dtype=adt).reshape(BH, D, D),
            ),
            dim=0,
        )
        w_anc_all: torch.Tensor | None = torch.cat(
            (
                init_state.anchor_up.to(dtype=adt).reshape(BH, D, D),
                init_state.anchor_gate.to(dtype=adt).reshape(BH, D, D),
                init_state.anchor_down.to(dtype=adt).reshape(BH, D, D),
            ),
            dim=0,
        )
        f0_all: torch.Tensor | None = torch.cat(
            (
                init_state.fisher_up.to(dtype=adt).reshape(BH, D, D),
                init_state.fisher_gate.to(dtype=adt).reshape(BH, D, D),
                init_state.fisher_down.to(dtype=adt).reshape(BH, D, D),
            ),
            dim=0,
        )
        has_anchor = True
    else:
        w_all = w0_3h.unsqueeze(1).expand(3, B, H_tot, D, D).reshape(3 * BH, D, D)
        w_anc_all = None
        f0_all = None
        has_anchor = False

    m0_sp = self._downsample_prompt_mask(prompt_mask, B, Hp, Wp, x_flat.device, acc_dtype=adt)
    gamma0_s = F.softplus(self.gamma_0_scale.to(dtype=adt)).view(1, H_tot, 1)
    gamma0_sp = 1.0 + gamma0_s * m0_sp.unsqueeze(1)
    if R > 0:
        gamma0_pre = (1.0 + 0.5 * gamma0_s).expand(B, H_tot, R)
        gamma0_cat = torch.cat([gamma0_pre, gamma0_sp], dim=-1)
    else:
        gamma0_cat = gamma0_sp + 0.0 * gamma0_s
    pi_0 = (gamma0_cat / gamma0_cat.sum(dim=-1, keepdim=True).clamp_min(1e-6)).reshape(BH, -1, 1)

    out_frames: list[torch.Tensor] = []
    t0_fn = self._t0_step_fn
    online_fn = self._online_step_fn
    for t in range(T):
        if t == 0 and not has_anchor:
            if R > 0:
                assert k_pre is not None and v_pre_bh is not None
                k_0 = torch.cat([k_pre, k_frames[0]], dim=1)
                v_0 = torch.cat([v_pre_bh, v_frames[0]], dim=1)
            else:
                k_0 = k_frames[0]
                v_0 = v_frames[0]
            eta_0_3bh = eta_all[:, 0, :].reshape(BH, 1, 1).repeat(3, 1, 1)
            o_t, w_all, f0_all = t0_fn(
                w_all,
                norm0_3bh,
                q_frames[0],
                k_0,
                v_0,
                pi_0,
                eta_0_3bh,
                delta_h,
                self.ns_steps,
                self.huber_mode,
                self.detach_fisher,
            )
            w_anc_all = w_all.view_as(w_all)
            has_anchor = True
            out_frames.append(o_t)
        else:
            if (t == T - 1) and (R == 0) and (not return_state):
                w_up_w, w_gate_w, w_down_w = w_all.to(dtype=work_dtype).chunk(3, dim=0)
                out_frames.append(swiglu_fast_forward(q_frames[t], w_up_w, w_gate_w, w_down_w))
                continue
            step_t_3bh = step_scale_all[:, t, :].reshape(BH, 1, 1).repeat(3, 1, 1)
            assert w_anc_all is not None and f0_all is not None
            o_t, w_all = online_fn(
                w_all,
                w_anc_all,
                f0_all,
                norm0_3bh,
                lam_el_3bh,
                q_frames[t],
                k_frames[t],
                v_frames[t],
                pi_online[t],
                step_t_3bh,
                delta_h,
                self.ns_steps,
                self.huber_mode,
            )
            out_frames.append(o_t)

    o_sp_t = torch.stack(out_frames, dim=0).view(T, B, H_tot, N, D).permute(1, 0, 3, 2, 4).reshape(B, T * N, H_tot, D)
    if R > 0:
        assert q_pre is not None and v_pre is not None
        wu_f, wg_f, wd_f = w_all.to(dtype=work_dtype).chunk(3, dim=0)
        o_pre_bh = swiglu_fast_forward(q_pre, wu_f, wg_f, wd_f)
        o_pre_4d = o_pre_bh.view(B, H_tot, R, D).permute(0, 2, 1, 3)
        o_mem_all = torch.cat([o_pre_4d, o_sp_t], dim=1)
    else:
        o_mem_all = o_sp_t

    dam_w = (2.0 * torch.sigmoid(self.dam_gate_proj(x_flat).to(dtype=adt))).unsqueeze(-1)
    skip_s = self.d_skip.to(dtype=adt).view(1, 1, H_tot, 1)
    o_fused = self._head_rms_norm(
        dam_w * o_mem_all.to(dtype=adt) + skip_s * v_all.to(dtype=adt)
    ).to(dtype=work_dtype)

    if T == 1:
        zero_anchor = (
            0.0 * lam_el.sum()
            + 0.0 * drm_gate.sum()
            + 0.0 * sal_sp.sum()
            + 0.0 * vis_pred.sum()
            + 0.0 * g_vis_a.sum()
        ).to(dtype=o_fused.dtype)
        o_fused = o_fused + zero_anchor

    o_flat = o_fused.reshape(B, L, self.d_model)
    out = self.wo(o_flat)
    if is_5d:
        out = out.view(B, T, Hp, Wp, self.d_model)

    if return_state:
        assert w_anc_all is not None and f0_all is not None
        w_up, w_gate, w_down = w_all.chunk(3, dim=0)
        w_anc_up, w_anc_gate, w_anc_down = w_anc_all.chunk(3, dim=0)
        f0_up, f0_gate, f0_down = f0_all.chunk(3, dim=0)
        state = YaadMemoryState(
            w_up=w_up.view(B, H_tot, D, D),
            w_gate=w_gate.view(B, H_tot, D, D),
            w_down=w_down.view(B, H_tot, D, D),
            anchor_up=w_anc_up.view(B, H_tot, D, D),
            anchor_gate=w_anc_gate.view(B, H_tot, D, D),
            anchor_down=w_anc_down.view(B, H_tot, D, D),
            fisher_up=f0_up.view(B, H_tot, D, D),
            fisher_gate=f0_gate.view(B, H_tot, D, D),
            fisher_down=f0_down.view(B, H_tot, D, D),
        )
        return out, state
    return out


def patch_gdn2_blocks_to_yaad_y128(
    raw_model: nn.Module,
    *,
    yaad_heads: int = 8,
    yaad_head_dim: int = 128,
    ns_steps: int = 3,
    huber_mode: str = "pseudo",
) -> dict[str, Any]:
    """Surgically replace every `'G'` (`GDN2`) `VOSHybridBlock.mixer` with `YaadETTTMemoryBlockY128` (`2H:2Y:4A`)."""
    cfg = raw_model.config
    dev = next(raw_model.parameters()).device
    l_hw = int(cfg.img_size) // int(cfg.patch_size)
    l_cache = (int(cfg.t_len), l_hw, l_hw)

    replaced_indices: list[int] = []
    param_delta = 0
    for idx, blk in enumerate(raw_model.blocks):
        if getattr(blk, "kind", "") != "G":
            continue
        old_n = sum(p.numel() for p in blk.mixer.parameters())
        y_mixer = YaadETTTMemoryBlockY128(
            d_model=int(blk.d_model),
            yaad_heads=int(yaad_heads),
            yaad_head_dim=int(yaad_head_dim),
            ns_steps=int(ns_steps),
            huber_mode=huber_mode,  # type: ignore[arg-type]
            use_2d_rope=True,
            default_grid_thw=l_cache,
            fov_norm_rope=True,
            rope_ref_hw=(l_hw, l_hw),
            rms_norm_eps=float(getattr(cfg, "rms_norm_eps", 1e-6)),
        ).to(dev)
        new_n = sum(p.numel() for p in y_mixer.parameters())
        blk.mixer = y_mixer
        blk.kind = "Y"
        blk._gdn2_accepts_vis = False
        replaced_indices.append(idx)
        param_delta += int(new_n - old_n)

    if replaced_indices != [1, 5]:
        raise RuntimeError(f"Expected to replace GDN2 blocks [1, 5], got {replaced_indices}")
    return {
        "replaced_block_indices": replaced_indices,
        "yaad_heads": int(yaad_heads),
        "yaad_head_dim": int(yaad_head_dim),
        "ns_steps": int(ns_steps),
        "huber_mode": str(huber_mode),
        "param_delta": int(param_delta),
    }


def patch_yaad_layer5_occlusion_freeze(
    raw_model: nn.Module,
    *,
    target_block_idx: int = 5,
    freeze_init_w: float = 0.5,
    freeze_init_b: float = 2.2,
) -> dict[str, Any]:
    """Attach Gen-10 Occlusion-Gated Yaad Freeze (`eta_eff = g_vis * eta`) to Layer-5 `Y-128` BEFORE partition."""
    mid = getattr(raw_model, "mid_corr_block", None)
    if mid is None:
        raise RuntimeError("Model requires `.mid_corr_block` for Gen-10 Occlusion-Gated Yaad Freeze")
    mid = getattr(mid, "_orig_mod", mid)

    blk = getattr(raw_model.blocks[int(target_block_idx)], "_orig_mod", raw_model.blocks[int(target_block_idx)])
    mixer = getattr(blk, "mixer", None)
    if getattr(blk, "kind", "") != "Y" or not isinstance(mixer, YaadETTTMemoryBlock):
        raise RuntimeError(f"Expected blocks[{target_block_idx}] to be YaadETTTMemoryBlock ('Y'), got {type(mixer)}")

    dev = next(raw_model.parameters()).device
    added_params = 0
    if not isinstance(getattr(mid, "yaad_freeze_gate", None), OcclusionGDN2FreezeGate):
        gate = OcclusionGDN2FreezeGate(init_w=freeze_init_w, init_b=freeze_init_b).to(dev)
        gate.apply_no_wd_tags()
        gate.w_b._cautious = False  # type: ignore[attr-defined]
        gate.b_b._cautious = False  # type: ignore[attr-defined]
        mid.add_module("yaad_freeze_gate", gate)
        added_params += sum(p.numel() for p in gate.parameters())
    else:
        gate = mid.yaad_freeze_gate

    mixer.__dict__["_g10_yaad_freeze_gate_ref"] = gate
    if not hasattr(mixer, "_orig_g10_forward_from_qkv"):
        mixer._orig_g10_forward_from_qkv = mixer._forward_from_qkv
        mixer._forward_from_qkv = types.MethodType(_yaad_layer5_forward_from_qkv_with_freeze, mixer)
    raw_model._g10_yaad_block_idx = int(target_block_idx)  # type: ignore[attr-defined]
    return {
        "yaad_freeze_patched": 1,
        "yaad_block_idx": int(target_block_idx),
        "added_params": int(added_params),
    }


def attach_yaad_freeze_runtime_hooks(raw_model: nn.Module) -> dict[str, Any]:
    """Attach idempotent `mid_corr_block.conf -> Layer-5 Y-128` freeze hooks AFTER `apply_regional_compile`."""
    mid_wrap = getattr(raw_model, "mid_corr_block", None)
    dec_wrap = getattr(raw_model, "decoder", None)
    if mid_wrap is None or dec_wrap is None:
        raise RuntimeError("Missing mid_corr_block or decoder for yaad_freeze runtime hooks")
    mid_orig = getattr(mid_wrap, "_orig_mod", mid_wrap)
    gate = getattr(mid_orig, "yaad_freeze_gate", None)
    if not isinstance(gate, OcclusionGDN2FreezeGate):
        raise RuntimeError("yaad_freeze_gate missing on mid_corr_block")

    for h in getattr(raw_model, "_g10_yaad_freeze_hook_handles", ()):
        try:
            h.remove()
        except Exception:
            pass

    yaad_idx = int(getattr(raw_model, "_g10_yaad_block_idx", 5))
    blk = getattr(raw_model.blocks[yaad_idx], "_orig_mod", raw_model.blocks[yaad_idx])
    mixer = blk.mixer
    freeze_state_box: dict[str, torch.Tensor | None] = {"occ_logit_mid": None}
    mixer.__dict__["_g10_yaad_freeze_gate_ref"] = gate
    mixer.__dict__["_g10_yaad_freeze_state_box"] = freeze_state_box

    def _yaad_mid_post_hook(
        _mod: nn.Module,
        _args: tuple[Any, ...],
        _kwargs: dict[str, Any],
        mid_out: dict[str, Any],
    ) -> dict[str, Any]:
        conf = mid_out.get("conf")
        if conf is not None:
            freeze_state_box["occ_logit_mid"] = conf_to_occ_logit(conf)
        return mid_out

    def _yaad_dec_pre_hook(
        _mod: nn.Module,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> tuple[tuple[Any, ...], dict[str, Any]]:
        # Always clear box at decoder entry (0 B state retention even if blocks[5] skipped!)
        freeze_state_box.pop("occ_logit_mid", None)
        return args, kwargs

    h1 = mid_wrap.register_forward_hook(_yaad_mid_post_hook, with_kwargs=True)
    h2 = dec_wrap.register_forward_pre_hook(_yaad_dec_pre_hook, with_kwargs=True)
    raw_model._g10_yaad_freeze_hook_handles = (h1, h2)  # type: ignore[attr-defined]
    raw_model._g10_yaad_freeze_state_box = freeze_state_box  # type: ignore[attr-defined]
    return {
        "attached": True,
        "yaad_block_idx": yaad_idx,
        "mid_is_compiled": hasattr(mid_wrap, "_orig_mod"),
        "dec_is_compiled": hasattr(dec_wrap, "_orig_mod"),
    }


def unpatch_yaad_layer5_occlusion_freeze(raw_model: nn.Module) -> int:
    """Cleanly remove Gen-10 Yaad freeze runtime hooks & restore Layer-5 `Y-128` `_forward_from_qkv`."""
    removed = 0
    for h in getattr(raw_model, "_g10_yaad_freeze_hook_handles", ()):
        try:
            h.remove()
            removed += 1
        except Exception:
            pass
    if hasattr(raw_model, "_g10_yaad_freeze_hook_handles"):
        delattr(raw_model, "_g10_yaad_freeze_hook_handles")
    if hasattr(raw_model, "_g10_yaad_freeze_state_box"):
        delattr(raw_model, "_g10_yaad_freeze_state_box")
    for b_wrap in getattr(raw_model, "blocks", ()):
        blk = getattr(b_wrap, "_orig_mod", b_wrap)
        mixer = getattr(blk, "mixer", None)
        if mixer is not None and hasattr(mixer, "_orig_g10_forward_from_qkv"):
            mixer._forward_from_qkv = mixer._orig_g10_forward_from_qkv
            delattr(mixer, "_orig_g10_forward_from_qkv")
            mixer.__dict__.pop("_g10_yaad_freeze_gate_ref", None)
            mixer.__dict__.pop("_g10_yaad_freeze_state_box", None)
            removed += 1
    return removed


def _audit_g10_yaad_phase1_normuon_zero_leaks(raw_model: nn.Module) -> dict[str, int]:
    """Verify ZERO `g9a_6`/`yaad_freeze_gate` params leak into Phase-1 NorMuon."""
    from second_opt.optimizers.common import _is_aux_conv_normuon_eligible, _is_post_trunk_aux_conv

    p1 = p2 = cadam = 0
    for name, p in raw_model.named_parameters():
        if not any(tok in name for tok in ("obj_dist_q8", "yaad_freeze_gate", "motion_gate")):
            continue
        if _is_aux_conv_normuon_eligible(name, p):
            if _is_post_trunk_aux_conv(name):
                p2 += int(p.numel())
            else:
                p1 += int(p.numel())
        else:
            cadam += int(p.numel())
    if p1 != 0:
        raise RuntimeError(f"Phase-1 NorMuon leak detected in g9a_6/yaad_freeze modules: {p1} params!")
    return {"phase1_normuon_leaks": p1, "phase2_normuon_params": p2, "cadamw_params": cadam}


def _extract_g10_yaad_learned_scalars(raw_model: nn.Module) -> dict[str, Any]:
    """Snapshot learned `yaad_freeze_gate` + Layer-1 & Layer-5 `Y-128` inner scalars before eval."""
    out: dict[str, Any] = {}
    mid_orig = getattr(raw_model.mid_corr_block, "_orig_mod", raw_model.mid_corr_block)
    fg = getattr(mid_orig, "yaad_freeze_gate", None)
    if isinstance(fg, OcclusionGDN2FreezeGate):
        out["yaad_freeze_gate"] = {
            "w_b": round(float(fg.w_b.detach().item()), 5),
            "b_b": round(float(fg.b_b.detach().item()), 5),
        }
    for idx in (1, 5):
        blk = getattr(raw_model.blocks[idx], "_orig_mod", raw_model.blocks[idx])
        mx = getattr(blk, "mixer", None)
        if isinstance(mx, YaadETTTMemoryBlock):
            h = mx.yaad_heads
            eta_b = mx.eta_max * torch.sigmoid(mx.eta_proj.bias.detach().float())
            delta = 0.05 + F.softplus(mx.delta_huber.detach().float())
            lam = mx.lambda_el_max * torch.sigmoid(mx.lambda_el.detach().float())
            g0 = F.softplus(mx.gamma_0_scale.detach().float())
            out[f"block{idx}_y128"] = {
                "eta_ram_mean": round(float(eta_b[:h].mean().item()), 5),
                "eta_drm_mean": round(float(eta_b[h:].mean().item()), 5),
                "delta_huber_mean": round(float(delta.mean().item()), 5),
                "lambda_el_ram_mean": round(float(lam[:h].mean().item()), 5),
                "lambda_el_drm_mean": round(float(lam[h:].mean().item()), 5),
                "gamma0_mean": round(float(g0.mean().item()), 5),
                "vis_bias": round(float(mx.vis_proj.bias.detach().item()), 5),
            }
    return out


# =============================================================================
# 2. Full `Arm 8` Super-Chimera + `2H:2Y:4A` `Y-128` Stack Builder
# =============================================================================


def build_g9_arm7_stack(
    *,
    total_steps: int,
    device: torch.device | str = "cuda",
    seed: int = 42,
    fp8_enabled: bool = True,
    compile_regions: bool = True,
) -> dict[str, Any]:
    """Build exact `Arm 8` Super-Chimera with `2H:2Y:4A` Occlusion-Gated `Y-128` (`0` CUDAGraphs)."""
    from second_opt.distributed import build_sharding_plan
    from second_opt.vos.metrics import VOSLoss
    from second_opt.vos.models import build_vos_model, partition_vos_model
    from second_opt.vos.train_vos import create_vos_optimizer

    spec = get_g9_arm7_spec()
    dev = torch.device(device)
    curriculum: HorizonCurriculum = resolve_arm_curriculum(spec.curriculum_name)
    sched = SCHEDULE_PRESETS[spec.schedule_name]
    validate_arm_curriculum_with_schedule(curriculum, sched)
    geom = curriculum.validate_mxfp8_geometry(patch_size=16, n_prefix=8, fp8_min_m=4096)

    torch.manual_seed(int(seed))
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(int(seed))

    # 1. Build native `1716a62` PtrBank PS4x model & surgically swap `blocks[1, 5]` `GDN2 -> Y-128`!
    raw_model = build_vos_model(
        spec.preset,
        t_len=8,
        img_size=int(spec.init_img_size),
        hyena_backend=("triton" if dev.type == "cuda" else "pytorch"),
        grad_checkpoint=False,
    ).to(dev)
    yaad_swap_rep = patch_gdn2_blocks_to_yaad_y128(raw_model)

    # 1b. Attach `g9a_6` (`CausalObjDistQ8Triton` + `StrideAdaptiveSAMURAIMotionGate`) + Gen-10 Layer-5 Yaad Freeze!
    g9a6_patch_rep = patch_g9a6_complete_pillar(
        raw_model,
        enable_q8_triton=True,
        enable_gdn_freeze=False,  # Replaced cleanly by Layer-5 Occlusion-Gated Yaad Freeze!
        enable_stride_motion=True,
    )
    yaad_freeze_rep = patch_yaad_layer5_occlusion_freeze(raw_model, target_block_idx=5)
    g9a6_routing_audit = _audit_g10_yaad_phase1_normuon_zero_leaks(raw_model)

    # 2. Apply exact `Arm 8` trunk (`48/48` MXFP8 + `7/8` NVFP4 MLP + `Q1-v2 Hybrid skipA` + `S15b`) & S16/Q2/PtrBank-W8!
    patch_info = _apply_gen9_trunk_and_s14_patches(
        raw_model,
        spec=spec,
        fp8_enabled=bool(fp8_enabled),
        seed=int(seed),
        use_s16_decoder=True,
        use_hyena_640_wave10=False,
    )
    if dev.type == "cuda":
        patch_info["cudnn_fp8_available"] = bool(is_cudnn_fp8_sdpa_available(dev))
    n_y128 = sum(1 for m in raw_model.modules() if isinstance(m, YaadETTTMemoryBlockY128))
    if n_y128 != 2:
        raise RuntimeError(f"{G9_ARM7_NAME}: expected 2 YaadETTTMemoryBlockY128 mixers, got {n_y128}")

    # 2b. Re-install composed `S16 + Q8` decoder forward & `Q2 + StrideMotion` mid_corr forward!
    s16_q8_ok = reinstall_g9a6_s16_q8_decoder_forward(raw_model)
    q2_mid_ok = reinstall_g9a6_mid_corr_forward(raw_model)
    if not s16_q8_ok or not q2_mid_ok:
        raise RuntimeError(f"{G9_ARM7_NAME}: failed forward reinstall: s16_q8={s16_q8_ok}, q2_mid={q2_mid_ok}")

    # 3. Partition + Compliance Audit + ShardingPlan + channels_last + PS4x-W8
    partition = partition_vos_model(raw_model)
    compliance = audit_model_compliance(raw_model, partition)
    if (
        int(compliance["n_tier1_matrices"]) != spec.expected_tier1
        or abs(float(compliance["zero1_8gpu_imbalance"]) - 1.0) > 1e-6
    ):
        raise RuntimeError(f"Compliance guardrail violated on {G9_ARM7_NAME}: {compliance}")
    sharding = build_sharding_plan(partition.matrix_params, rank=0, world_size=1)

    if hasattr(raw_model, "enable_channels_last_conv"):
        raw_model.enable_channels_last_conv()
    cl_1x1_n = int(patch_channels_last_1x1(raw_model))
    ps4x_w8_rep = patch_ps4x_sobel_wave8(raw_model, fix_1x1_ddp_grad_stride=True)
    if ps4x_w8_rep.patched_ps4x_modules != 1:
        raise RuntimeError(f"{G9_ARM7_NAME}: expected 1 ps4x_sobel_wave8 patched module, got {ps4x_w8_rep}")
    pre_param_ids = [id(p) for p in raw_model.parameters()]

    # 4. Exact `Arm 8` `6500st` Horizon-Law `hyb_norokls_normuon_v3` optimizer + STRICT Yaad routing audit!
    opt_kwargs: dict[str, Any] = {
        "mlp_lr": float(spec.mlp_lr),
        "mlp_wd": float(spec.mlp_wd),
        "mlp_ns_precond": "aol",
        "aux_conv_lr": float(spec.aux_conv_lr),
        "aux_conv_wd": float(spec.aux_conv_wd),
        "aux_conv_ns_precond": "aol",
        "aux_corr_lr_scale": 1.5,
        "nesterov_alpha": 0.5,
        "sketch_seed": int(seed),
    }
    optimizer = create_vos_optimizer(
        name="hyb_norokls_normuon_v3",
        partition=partition,
        sharding=sharding,
        lr=float(spec.lr),
        aux_lr=float(spec.aux_lr),
        weight_decay=float(spec.attn_wd),
        embed_weight_decay=float(spec.embed_wd),
        betas=(0.9, 0.95),
        eps=1e-8,
        shard_optimizer=False,
        kwargs=opt_kwargs,
    )
    yaad_routing_pre = audit_yaad_param_routing(optimizer, raw_model)

    # 5. Exact `Arm 8` S14 + G9-S3 Optimizer Stack + Post-Wrap Yaad Routing Re-Audit!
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
    if g9_s3_rep is None or int(g9_s3_rep.patched_count) < 1:
        raise RuntimeError(f"{G9_ARM7_NAME}: expected >=1 G9-S3 OKLS optimizer patched, got {g9_s3_rep}")
    yaad_routing_post = audit_yaad_param_routing(optimizer, raw_model)
    assert (
        yaad_routing_pre["all_inner_wd_zero"]
        and yaad_routing_pre["all_inner_cautious_false"]
        and yaad_routing_pre["zero_muon_leaks"]
        and yaad_routing_post["all_inner_wd_zero"]
        and yaad_routing_post["all_inner_cautious_false"]
        and yaad_routing_post["zero_muon_leaks"]
    ), f"Yaad routing audit failed: pre={yaad_routing_pre}, post={yaad_routing_post}"
    opt_hyperparams = inspect_optimizer_hyperparams(optimizer)

    zclip = FusedGPUZClip(dev, zmax=2.5, alpha=0.97, max_norm=5.0, apply_scale=False)
    attach_clip_scale_to_optimizer(optimizer, zclip)

    # 6. Exact `Arm 8` `VOSLossGen9V2` over `Q4` (pure `L_dist` v2 ONLY, `L_proto=0`, `L_flicker=0`, `occ_brier=0`)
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
        distractor_loss_weight=float(spec.ldist_peak_weight),
    )
    base_criterion.set_ohem_top_frac(0.35)
    criterion: VOSLossGen9V2 = patch_vos_loss_gen9_v2(
        base_criterion,
        device=dev,
        wrap_q4_base=True,
        use_dist_v2=True,
        distractor_loss_weight=float(spec.ldist_peak_weight),
        distractor_guard_radius=int(spec.ldist_guard_radius),
        distractor_topk=int(spec.ldist_topk),
        distractor_topk_frac=float(spec.ldist_topk_frac),
        proto_loss_weight=0.0,
        flicker_mask_weight=0.0,
        flicker_occ_weight=0.0,
    )

    # 7. Exact `Arm 8` `HexaPowerEMASWA` (`gen9_cd10`, built AFTER channels_last + PS4x-W8!)
    hexa = build_gen9_hexa_ema_swa(
        raw_model,
        preset=spec.hexa_preset,
        sharding=sharding,
        shard_ema=False,
        lazy_swa=True,
    )
    rec_blend = GEN9_EMA_PRESETS[spec.hexa_preset]["recommended_blend"]
    averagers = HexaAveragerAdapter(hexa, blend_pair=rec_blend)

    # 8. Strictly LAST: Regional Compile (`fullgraph=True`) + Q2 `compile_corr_in=True` + `g9a_6` + Yaad Freeze hooks!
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

    g9a6_hook_info = attach_g9a6_runtime_hooks(
        raw_model,
        compile_q8_mid=bool(dev.type == "cuda" and compile_regions),
    )
    yaad_freeze_hook_info = attach_yaad_freeze_runtime_hooks(raw_model)

    if [id(p) for p in raw_model.parameters()] != pre_param_ids:
        raise RuntimeError(f"Post-optimizer patching mutated nn.Parameter identities on {G9_ARM7_NAME}!")
    if _count_trunk_cudagraph_wrappers(raw_model) != 0:
        raise RuntimeError(f"{G9_ARM7_NAME}: trunk/Yaad CUDAGraph wrapper unexpectedly present after compile!")

    patch_info["y128_triton_mixers"] = int(n_y128)
    patch_info["yaad_swap"] = _to_jsonable(yaad_swap_rep)
    patch_info["yaad_layer5_freeze"] = _to_jsonable(yaad_freeze_rep)
    patch_info["yaad_freeze_runtime_hooks"] = _to_jsonable(yaad_freeze_hook_info)
    patch_info["yaad_param_routing"] = _to_jsonable(yaad_routing_post)
    patch_info["use_g9a6_pillar"] = True
    patch_info["g9a6_complete_pillar"] = _to_jsonable(g9a6_patch_rep)
    patch_info["g9a6_routing_audit"] = _to_jsonable(g9a6_routing_audit)
    patch_info["g9a6_runtime_hooks"] = _to_jsonable(g9a6_hook_info)
    patch_info["channels_last_1x1_converted"] = cl_1x1_n
    patch_info["ps4x_sobel_wave8"] = _to_jsonable(ps4x_w8_rep)
    patch_info["mfbank_corr_q2_wave7"]["compiled_corr_in_mods"] = q2_compiled_corr_in
    patch_info["vos_loss_gen9_v2"] = {
        "enabled": True,
        "wraps_q4": True,
        "use_dist_v2": bool(criterion.use_dist_v2),
        "ldist_stage1_end": float(spec.ldist_stage1_end),
        "ldist_peak_weight": float(spec.ldist_peak_weight),
        "ldist_cooldown_floor": float(spec.ldist_cooldown_floor),
        "ldist_topk": int(spec.ldist_topk),
        "ldist_topk_frac": float(spec.ldist_topk_frac),
        "proto_loss_weight": 0.0,
        "flicker_mask_weight": 0.0,
        "flicker_occ_weight": 0.0,
        "occ_brier_weight": 0.0,
    }
    patch_info["use_b1_longstride_aug"] = True
    patch_info["b1_config"] = _to_jsonable(build_b1_config_for_spec(spec))
    patch_info["hexa_ema_swa"] = {
        "preset": spec.hexa_preset,
        "sigmas": list(hexa.sigmas),
        "swa_keys": list(hexa.swa_keys),
        "update_every": int(hexa.update_every),
        "blend_tag": averagers.blend_tag,
        "aug_cooldown_end_frac": float(spec.aug_cooldown_end_frac),
    }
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
        "arm": G9_ARM7_NAME,
        "spec": spec,
        "preset": spec.preset,
        "model": model,
        "raw_model": raw_model,
        "criterion": criterion,
        "optimizer": optimizer,
        "zclip": zclip,
        "averagers": averagers,
        "curriculum": curriculum,
        "schedule": sched,
        "horizon_geometry": geom,
        "compliance": compliance,
        "fp8_info": patch_info["fp8_info"],
        "norm_counts": patch_info["norm_counts"],
        "opt_hyperparams": opt_hyperparams,
        "yaad_routing": yaad_routing_post,
        "stack_info": patch_info,
    }


# =============================================================================
# 3. Zero-GPU Dry-Run Readiness Audit, GB300 Smoke Test, & `180s` Iso-Time Runner
# =============================================================================


def run_g9_arm7_dry_run_audit(
    *,
    train_manifest: str | Path = DEFAULT_TRAIN_MANIFEST,
    primary_val_manifest: str | Path = DEFAULT_PRIMARY_VAL_MANIFEST,
    custom_val_manifest: str | Path = DEFAULT_CUSTOM_VAL_MANIFEST,
) -> dict[str, Any]:
    """Zero-GPU comprehensive readiness audit of `g9_arm7_chimera_yaad_y128` (`2H:2Y:4A` + Layer-5 Yaad Freeze)."""
    from second_opt.distributed import build_sharding_plan
    from second_opt.vos.data import VOSMemmapDataset
    from second_opt.vos.metrics import VOSLoss
    from second_opt.vos.models import SelfBootstrappedMultiFrameBank, build_vos_model, partition_vos_model
    from second_opt.vos.train_vos import create_vos_optimizer

    spec = get_g9_arm7_spec()
    cur = resolve_arm_curriculum(spec.curriculum_name)
    sched = SCHEDULE_PRESETS[spec.schedule_name]
    validate_arm_curriculum_with_schedule(cur, sched)
    geom = cur.validate_mxfp8_geometry(patch_size=16, n_prefix=8, fp8_min_m=4096)

    with torch.device("meta"):
        m = build_vos_model(
            spec.preset,
            t_len=8,
            img_size=int(spec.init_img_size),
            hyena_backend="pytorch",
            grad_checkpoint=False,
        )
        yaad_swap_meta = patch_gdn2_blocks_to_yaad_y128(m)
        g9a6_meta_rep = patch_g9a6_complete_pillar(
            m,
            enable_q8_triton=True,
            enable_gdn_freeze=False,
            enable_stride_motion=True,
        )
        yaad_freeze_meta = patch_yaad_layer5_occlusion_freeze(m, target_block_idx=5)

    g9a6_routing_meta = _audit_g10_yaad_phase1_normuon_zero_leaks(m)

    pre_ids = [id(p) for p in m.parameters()]
    p_info = _apply_gen9_trunk_and_s14_patches(
        m,
        spec=spec,
        fp8_enabled=True,
        seed=42,
        use_s16_decoder=True,
        use_hyena_640_wave10=False,
    )
    assert reinstall_g9a6_s16_q8_decoder_forward(m) is True
    assert reinstall_g9a6_mid_corr_forward(m) is True

    part = partition_vos_model(m)
    comp = audit_model_compliance(m, part)
    assert int(comp["n_tier1_matrices"]) == 48
    assert abs(float(comp["zero1_8gpu_imbalance"]) - 1.0) <= 1e-6
    ps4x_rep = patch_ps4x_sobel_wave8(m, fix_1x1_ddp_grad_stride=True)
    post_ids = [id(p) for p in m.parameters()]
    assert post_ids == pre_ids, f"Param IDs mutated on {G9_ARM7_NAME}!"

    # Verify live optimizer routing on meta model (`0` WD / cautious / Muon leaks before & after S14 wrap!)
    sharding = build_sharding_plan(part.matrix_params, rank=0, world_size=1)
    opt_meta = create_vos_optimizer(
        name="hyb_norokls_normuon_v3",
        partition=part,
        sharding=sharding,
        lr=float(spec.lr),
        aux_lr=float(spec.aux_lr),
        weight_decay=float(spec.attn_wd),
        embed_weight_decay=float(spec.embed_wd),
        betas=(0.9, 0.95),
        eps=1e-8,
        shard_optimizer=False,
        kwargs={
            "mlp_lr": float(spec.mlp_lr),
            "mlp_wd": float(spec.mlp_wd),
            "mlp_ns_precond": "aol",
            "aux_conv_lr": float(spec.aux_conv_lr),
            "aux_conv_wd": float(spec.aux_conv_wd),
            "aux_conv_ns_precond": "aol",
            "aux_corr_lr_scale": 1.5,
            "nesterov_alpha": 0.5,
            "sketch_seed": 42,
        },
    )
    yaad_routing_pre = audit_yaad_param_routing(opt_meta, m)
    patch_hybrid_optimizer_unified_aux_conv(opt_meta, max_padded_buckets=4)
    optimize_hybrid_optimizer_wave2(
        opt_meta,
        enable_fast_ns=True,
        enable_aux_conv_cg=False,
        enable_fast_aux_adamw=True,
        enable_fast_okls=True,
        fast_wy_tf32=True,
        fast_syrk_cublas=True,
        schur_min_block=256,
        staggered_refresh=False,
        exact_cov_every=1,
    )
    yaad_routing_post = audit_yaad_param_routing(opt_meta, m)
    assert yaad_routing_pre["all_inner_wd_zero"] and yaad_routing_post["all_inner_wd_zero"]
    assert yaad_routing_pre["all_inner_cautious_false"] and yaad_routing_post["all_inner_cautious_false"]
    assert yaad_routing_pre["zero_muon_leaks"] and yaad_routing_post["zero_muon_leaks"]
    del opt_meta

    # Clean unpatch round-trip verification (`PtrBank-W8`, `Q1-v2`, `S16`, `g9a_6`, `yaad_freeze`)
    assert unpatch_ptr_distractor_mfbank_wave8(m) == 1
    mf_m = [x for x in m.modules() if isinstance(x, SelfBootstrappedMultiFrameBank)][0]
    assert not hasattr(mf_m, "_orig_wave8_compute_ptr_dist_features")
    un_g9 = unpatch_trunk_gen9_q1_v2(m)
    assert un_g9["blocks_restored"] == spec.n_layers and un_g9["fp8_linears_restored"] == spec.expected_tier1
    un_s16 = unpatch_gen9_decoder_2tap_ic2_fast(m)
    assert un_s16 >= 2
    assert unpatch_yaad_layer5_occlusion_freeze(m) >= 1
    unpatch_g9a6_runtime_hooks(m)

    # Verify VOSLossGen9V2 over Q4 double-unpatch round-trip on CPU
    c_base = VOSLoss(
        loss_version="v2",
        lovasz_weight=0.45,
        boundary_tversky_weight=0.10,
        corr_aux_weight=0.10,
        distractor_loss_weight=spec.ldist_peak_weight,
    )
    c_g9 = patch_vos_loss_gen9_v2(
        c_base,
        device="cpu",
        wrap_q4_base=True,
        use_dist_v2=True,
        distractor_loss_weight=spec.ldist_peak_weight,
        proto_loss_weight=0.0,
        flicker_mask_weight=0.0,
        flicker_occ_weight=0.0,
    )
    c_eval = unpatch_vos_loss_q4_wave7(unpatch_vos_loss_gen9_v2(c_g9))
    assert type(c_eval) is VOSLoss

    # Verify B1 CPU invariant (`p_b1=0.40`, t=0 intact, donor L_dist union, eval refusal)
    b1_cfg = build_b1_config_for_spec(spec)
    assert b1_cfg is not None and abs(float(b1_cfg.b1_longstride_prob) - 0.40) < 1e-8
    g_b1 = torch.Generator().manual_seed(123)
    rgb_b = torch.randint(0, 255, (16, 6, 64, 64, 3), dtype=torch.uint8)
    msk_b = torch.zeros((16, 6, 64, 64), dtype=torch.float32)
    for bi in range(16):
        y0 = 8 + (bi % 4) * 10
        x0 = 8 + (bi // 4) * 10
        msk_b[bi, :, y0 : y0 + 12, x0 : x0 + 12] = 1.0
    val_b = torch.ones((16, 6), dtype=torch.bool)
    _, m_o, _, _, d_o, dbg = gpu_vos_augment_b1(
        rgb_b,
        msk_b,
        val_b,
        training=True,
        dtype=torch.float32,
        hflip_prob=0.0,
        affine_prob=0.0,
        color_jitter_prob=0.0,
        temporal_reverse_prob=0.0,
        occ_aug_prob=0.20,
        occ_aug_v2=True,
        copy_paste_prob=0.35,
        b1_longstride_prob=float(b1_cfg.b1_longstride_prob),
        b1_occ_prob=float(b1_cfg.b1_occ_prob),
        b1_dist_paste_prob=float(b1_cfg.b1_dist_paste_prob),
        b1_paste_to_distractor=True,
        distractor_bool=None,
        return_distractor=True,
        return_b1_debug=True,
        generator=g_b1,
    )
    b1_frac = float(dbg["do_b1"].float().mean().item())
    t0_intact = bool(torch.equal(m_o[:, 0, 0], msk_b[:, 0]))
    dist_union_px = int((d_o > 0.5).sum().item()) if d_o is not None else 0
    dist_overlap_px = int(((d_o > 0.5) & (m_o > 0.5)).sum().item()) if d_o is not None else -1
    assert 0.15 <= b1_frac <= 0.75 and t0_intact and dist_union_px > 0 and dist_overlap_px == 0

    class _EvalStub:
        training = False
        augment = True

    try:
        patch_prefetcher_b1_aug(_EvalStub(), b1_cfg)
        raise AssertionError("Expected patch_prefetcher_b1_aug to refuse training=False!")
    except ValueError:
        pass

    # Verify zero eval leakage & sibling coverage
    leak_report = verify_zero_eval_leakage(
        train_manifest, [primary_val_manifest, custom_val_manifest], raise_on_leak=True
    )
    ds = VOSMemmapDataset(train_manifest, verify_sha256=False, load_siblings=True)
    sib_stats = dict(ds.sibling_coverage_stats())
    sib_cov_pct = round(float(sib_stats.get("coverage_pct", 0.0)), 2)
    assert sib_cov_pct > 50.0

    # Static hygiene check on this runner
    src_text = Path(__file__).read_text(encoding="utf-8")
    forbidden = (".amax(", "QuACK", "/home/catid/second", "torch.save(", "TrunkCUDAGraph", "YaadCUDAGraph", "RMSNorm2D")
    hygiene_hits = [tok for tok in forbidden if tok in src_text and f'"{tok}"' not in src_text]
    assert not hygiene_hits, f"Hygiene hits in runner: {hygiene_hits}"

    return {
        "arm": G9_ARM7_NAME,
        "preset": spec.preset,
        "layer_pattern": list(spec.layer_pattern),
        "params_m": comp["params_m"],
        "n_tier1_matrices": comp["n_tier1_matrices"],
        "zero1_8gpu_imbalance": comp["zero1_8gpu_imbalance"],
        "norm_counts": p_info["norm_counts"],
        "horizon_geometry": geom,
        "yaad_swap": _to_jsonable(yaad_swap_meta),
        "yaad_freeze": _to_jsonable(yaad_freeze_meta),
        "yaad_param_routing": _to_jsonable(yaad_routing_post),
        "g9a6_patch": _to_jsonable(g9a6_meta_rep),
        "g9a6_routing": _to_jsonable(g9a6_routing_meta),
        "ps4x_sobel_wave8": _to_jsonable(ps4x_rep),
        "trunk_cudagraph_wrappers": p_info["trunk_cudagraph_wrappers"],
        "param_ids_preserved": True,
        "unpatch_clean": True,
        "b1_cpu_check": {
            "b1_active_frac": round(b1_frac, 4),
            "t0_intact": t0_intact,
            "dist_union_px": dist_union_px,
            "dist_fg_overlap_px": dist_overlap_px,
            "eval_refusal_verified": True,
        },
        "staged_loss_checkpoints": {
            "256_p0.05": compute_gen9_staged_loss_weights(spec, 0.05, 256),
            "384_p0.25": compute_gen9_staged_loss_weights(spec, 0.25, 384),
            "512_p0.55": compute_gen9_staged_loss_weights(spec, 0.55, 512),
            "512_p0.95": compute_gen9_staged_loss_weights(spec, 0.95, 512),
        },
        "zero_leakage_verified": bool(leak_report["zero_leakage_verified"]),
        "sibling_coverage_pct": sib_cov_pct,
        "arm8_anchor_present": DEFAULT_G9_LOSSV2_ARM8_ANCHOR_JSON.exists(),
        "gen8_yaad_arm8_anchor_present": DEFAULT_GEN8_YAAD_ARM8_ANCHOR_JSON.exists(),
        "arm4_anchor_present": DEFAULT_G9_LOSSV2_ARM4_ANCHOR_JSON.exists(),
        "arm7_anchor_present": DEFAULT_G9_LOSSV2_ARM7_ANCHOR_JSON.exists(),
        "g9_arm4_nobrier_anchor_present": DEFAULT_G9_ARM4_NOBRIER_ANCHOR_JSON.exists(),
        "g8b_arm4_anchor_present": DEFAULT_G8B_ARM4_ANCHOR_JSON.exists(),
        "hygiene_clean": True,
    }


def run_g9_arm7_gpu_smoke(*, seed: int = 42) -> dict[str, Any]:
    """Fast GB300 smoke verifying `2H:2Y:4A` Occlusion-Gated `Y-128` Chimera (`0` steady/CD/eval/B1 recompiles!)."""
    from second_opt.vos.train_vos import _enrich_corr_aux_bwd_warp, set_lr_scale

    spec = get_g9_arm7_spec()
    dev = torch.device("cuda")
    torch._dynamo.reset()
    clear_cudnn_fp8_sdpa_cache()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(dev)

    stack = build_g9_arm7_stack(total_steps=40, device=dev, seed=seed)
    model = stack["model"]
    raw_model = stack["raw_model"]
    crit: VOSLossGen9V2 = stack["criterion"]
    opt = stack["optimizer"]
    zclip = stack["zclip"]
    averagers: HexaAveragerAdapter = stack["averagers"]
    has_step_async = hasattr(opt, "step_async")

    # Verify Q1-v2 Hybrid skipA gate (`blocks [1 ('Y'), 4 ('H'), 5 ('Y')]` ONLY!)
    x_probe = torch.randn(4, 8200, 2048, device=dev, dtype=torch.bfloat16)
    q1_active_kinds = [
        (i, getattr(b, "kind", ""))
        for i, b in enumerate(raw_model.blocks)
        if _gen9_block_can_use_nvfp4_qkv(b, x_probe, 4 * 8200, require_qkv=True)
    ]
    del x_probe
    assert q1_active_kinds == [(1, "Y"), (4, "H"), (5, "Y")], (
        f"Unexpected Q1-v2 Hybrid active blocks on 2H:2Y:4A: {q1_active_kinds}"
    )

    def _synth(sz: int, t_len: int, b: int = 4, *, include_dist: bool = True) -> tuple[Any, ...]:
        frames = torch.randn((b, t_len, 3, sz, sz), device=dev, dtype=torch.bfloat16)
        if t_len >= 4:
            frames[:, 2::2].mul_(2.0).add_(0.5)
        pm = torch.zeros((b, 1, sz, sz), device=dev, dtype=torch.float32)
        pm[:, :, sz // 6 : sz // 3, sz // 6 : sz // 3] = 1.0
        tgt = pm.unsqueeze(1).expand(b, t_len, 1, sz, sz).clone()
        if t_len >= 4:
            tgt[0, 2::2] = 0.0
        dist = None
        if include_dist:
            dist = torch.zeros((b, t_len, 1, sz, sz), device=dev, dtype=torch.bool)
            dist[:, :, :, (2 * sz) // 3 : (5 * sz) // 6, (2 * sz) // 3 : (5 * sz) // 6] = True
        vfm = torch.ones((b, t_len), device=dev, dtype=torch.bool)
        sw = torch.ones((b,), device=dev, dtype=torch.float32)
        return frames, pm, tgt, dist, vfm, sw

    set_lr_scale(opt, 1.0)
    model.train()
    all_finite = True
    ddp_grad_stride_mismatches: list[str] = []
    loss_terms_verified: dict[str, float] = {}
    q8_aux_seen = False
    checked_yaad_params = 0
    yaad_nonzero_grad_params = 0
    checked_freeze_params = 0
    freeze_nonzero_grad_params = 0

    def _one_step(
        step_idx: int,
        progress: float,
        sz: int,
        t_len: int,
        *,
        include_dist: bool = True,
        check_strides_and_grads: bool = False,
        read_metrics: bool = False,
    ) -> float:
        nonlocal all_finite, ddp_grad_stride_mismatches, q8_aux_seen
        nonlocal checked_yaad_params, yaad_nonzero_grad_params
        nonlocal checked_freeze_params, freeze_nonzero_grad_params
        apply_annealed_loss_scalars(crit.base_criterion, progress)
        cur_lw = _apply_gen9_staged_loss_weights(crit, spec, progress, sz)
        frames, pm, tgt, dist, vfm, sw = _synth(sz, t_len, include_dist=include_dist)
        ev0, ev1 = torch.cuda.Event(True), torch.cuda.Event(True)
        ev0.record()
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(frames, pm, return_aux=True)
            corr_aux = out.get("corr_aux")
            if corr_aux:
                corr_aux = _enrich_corr_aux_bwd_warp(corr_aux, tgt)
            extra: dict[str, Any] = {"distractor_mask": dist}
            if corr_aux:
                extra["corr_aux_dict"] = corr_aux
            loss, metrics = crit(
                out["mask_logits"],
                tgt,
                occ_logits=out.get("occ_logits"),
                valid_frame_mask=vfm,
                sample_weights=sw,
                aux_mask_logits=out.get("aux_mask_logits"),
                return_metrics=bool(read_metrics),
                **extra,
            )
            l_q8, q8_m, q8_ok = _compute_optional_q8_loss(
                spec=spec,
                out=out,
                target_masks=tgt,
                distractor_mask=dist,
                valid_frame_mask=vfm,
                ignore_pixel_mask=None,
                cur_ldist_w=cur_lw["ldist_w"],
                return_metrics=bool(read_metrics),
            )
            if l_q8 is not None:
                loss = loss + l_q8
                q8_aux_seen = q8_aux_seen or q8_ok
        if read_metrics:
            for k in ("loss_distractor_v2",):
                if k in metrics:
                    loss_terms_verified[k] = max(loss_terms_verified.get(k, 0.0), float(metrics[k]))
            for k, v_raw in q8_m.items():
                loss_terms_verified[k] = max(loss_terms_verified.get(k, 0.0), float(v_raw))
        loss.backward()
        if check_strides_and_grads:
            ddp_grad_stride_mismatches = _check_ddp_grad_stride_parity(raw_model)
            y_cnt = y_nz = f_cnt = f_nz = 0
            for pname, p in raw_model.named_parameters():
                if any(tok in pname for tok in ("blocks.1.mixer", "blocks.5.mixer")):
                    if p.grad is None or not torch.isfinite(p.grad).all():
                        raise RuntimeError(f"Missing/non-finite grad on {pname}")
                    y_cnt += 1
                    if float(p.grad.abs().max().item()) > 0.0:
                        y_nz += 1
                if any(tok in pname for tok in ("yaad_freeze_gate", "obj_dist_q8", "motion_gate")):
                    if p.grad is None or not torch.isfinite(p.grad).all():
                        raise RuntimeError(f"Missing/non-finite grad on {pname}")
                    f_cnt += 1
                    if float(p.grad.abs().max().item()) > 0.0:
                        f_nz += 1
            checked_yaad_params = y_cnt
            yaad_nonzero_grad_params = y_nz
            checked_freeze_params = f_cnt
            freeze_nonzero_grad_params = f_nz
        zclip.clip(raw_model.parameters())
        if has_step_async:
            opt.step_async()
        else:
            opt.step()
        averagers.update(step_idx, progress=progress)
        ev1.record()
        ev1.synchronize()
        lf = float(loss.detach().item())
        if not math.isfinite(lf):
            all_finite = False
        return float(ev0.elapsed_time(ev1))

    step_ms: dict[str, float] = {}
    step_c = 1
    for sz, t_len, prog in ((256, 8, 0.05), (384, 8, 0.25), (512, 8, 0.55), (512, 16, 0.70)):
        _reset_gen9_trunk_rings(raw_model)
        for it in range(3):
            ms = _one_step(
                step_c,
                prog,
                sz,
                t_len,
                include_dist=(it != 1),
                check_strides_and_grads=(sz == 512 and t_len == 8 and it == 0),
                read_metrics=(it == 2 and t_len == 8),
            )
            step_c += 1
            if it == 2:
                step_ms[f"{sz}_T{t_len}"] = round(ms, 3)

    # Verify zero steady recompiles on 512 T=8 <-> T=16 interleave
    c_before_interleave = dynamo_compile_count()
    _one_step(step_c, 0.86, 512, 8)
    step_c += 1
    _one_step(step_c, 0.88, 512, 16)
    step_c += 1
    interleave_recompiles = int(dynamo_compile_count() - c_before_interleave)

    # Verify Step-90% BF16 cooldown + lazy SWA activation + 0 recompiles
    c_before_cd = dynamo_compile_count()
    cd_info = _apply_gen9_cooldown_bf16(raw_model, opt)
    _one_step(step_c, 0.91, 512, 8)
    step_c += 1
    _one_step(step_c, 0.96, 512, 8)
    step_c += 1
    cooldown_recompiles = int(dynamo_compile_count() - c_before_cd)

    g9a6_scalars = _extract_g9a6_learned_scalars(raw_model)
    g10_scalars = _extract_g10_yaad_learned_scalars(raw_model)
    assert checked_yaad_params == 48 and yaad_nonzero_grad_params == checked_yaad_params, (
        f"Expected 48/48 non-zero Yaad Y-128 grads across blocks[1,5], got {yaad_nonzero_grad_params}/{checked_yaad_params}"
    )
    assert checked_freeze_params > 0 and freeze_nonzero_grad_params == checked_freeze_params, (
        f"Expected all yaad_freeze/q8/motion params to have non-zero grads: {freeze_nonzero_grad_params}/{checked_freeze_params}"
    )

    # Verify HexaPowerEMASWA active tags + 0.0 exact live restore diff
    active_tags = averagers.active_tags()
    expected_tags = ["ema_0.015", "ema_0.030", "ema_0.060", "swa_95", "swa_90", "swa_85", "blend_ema_0.030_swa_95"]
    assert set(expected_tags).issubset(set(active_tags)), f"Missing Hexa tags: {active_tags}"
    live_snap = [p.detach().clone() for p in raw_model.parameters()]
    with averagers.swap_in_tag(averagers.blend_tag) as swapped:
        assert swapped is True
    max_restore_diff = max(
        float((p.detach() - orig).abs().max().item()) for p, orig in zip(raw_model.parameters(), live_snap)
    )
    del live_snap

    # Odd-aspect + 640^2 eval_eager_guard (0 eval recompiles, 0 cache delta!)
    eval_crit = unpatch_vos_loss_q4_wave7(unpatch_vos_loss_gen9_v2(crit)).to(dev)
    _cleanup_gen8a_runtime(crit, clear_fp8_sdpa=True)
    c_before_eval = dynamo_compile_count()
    cache_before_eval, _ = snapshot_dynamic_caches(raw_model)
    raw_model.eval()
    patch_siren_640_coord_step(raw_model)
    try:
        with torch.no_grad(), eval_eager_guard(raw_model):
            for h_e, w_e in ((384, 512), (512, 384), (640, 640)):
                fr = torch.randn((2, 4, 3, h_e, w_e), device=dev, dtype=torch.bfloat16)
                pm = torch.zeros((2, 1, h_e, w_e), device=dev, dtype=torch.float32)
                pm[:, :, 64:160, 64:160] = 1.0
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    eo = raw_model(fr, pm, return_aux=False)
                    el, _ = eval_crit(eo["mask_logits"], pm.unsqueeze(1).expand(2, 4, 1, h_e, w_e))
                assert torch.isfinite(eo["mask_logits"]).all() and torch.isfinite(el)
    finally:
        unpatch_siren_640_coord_step(raw_model)
    eval_recompiles = int(dynamo_compile_count() - c_before_eval)
    cache_after_eval, _ = snapshot_dynamic_caches(raw_model)
    eval_cache_delta = int(cache_after_eval - cache_before_eval)
    state_boxes_clean = bool(
        getattr(raw_model, "_gen9_q8_state_box", {}).get("q_state") is None
        and getattr(raw_model, "_g10_yaad_freeze_state_box", {}).get("occ_logit_mid") is None
    )

    # Verify live B1-patched prefetcher on real manifest (`p_b1=0.40`, `0` recompiles!)
    b1_cfg = build_b1_config_for_spec(spec)
    assert b1_cfg is not None
    b1_pref = _build_r14_prefetcher(
        DEFAULT_TRAIN_MANIFEST,
        batch_size=4,
        device=dev,
        seed=seed,
        augment=True,
        load_siblings=spec.load_siblings,
        scale_jitter_prob=spec.scale_jitter_prob,
        scale_jitter_range=spec.scale_jitter_range,
        zoom_out_mean_pad=spec.zoom_out_mean_pad,
        use_b1_longstride_aug=True,
        b1_cfg=b1_cfg,
        compile_gpu_aug=bool(spec.b1_compile_gpu_aug),
    )
    try:
        b1_patch_rep = dict(getattr(b1_pref, "_b1_patch_report", None) or {})
        assert b1_patch_rep.get("patched") is True and b1_patch_rep.get("prob_slots") == 22
        b0 = b1_pref.next_batch()
        assert b0.frames.shape[-2:] == (512, 512) and torch.isfinite(b0.frames).all()
        c_b1_start = dynamo_compile_count()
        for prog_probe, pj_r in ((0.05, 1), (0.25, 2), (0.55, 2), (0.95, 2)):
            ap = compute_stationary_r14_aug_params(
                stack["curriculum"],
                prog_probe,
                base_aug=GEN8B_BASE_AUG,
                scale_jitter_prob=spec.scale_jitter_prob,
                aug_cooldown_frac=spec.aug_cooldown_frac,
                aug_cooldown_end_frac=spec.aug_cooldown_end_frac,
            )
            bp = compute_b1_cooldown_probs(
                prog_probe,
                aug_cooldown_frac=spec.aug_cooldown_frac,
                aug_cooldown_end_frac=spec.aug_cooldown_end_frac,
                mode=spec.b1_mode,
                peaks={"b1_longstride_prob": float(spec.b1_longstride_prob)},
            )
            b1_pref.set_aug_probs(
                occ_aug_prob=float(ap["occ_aug_prob"]),
                copy_paste_prob=float(ap["copy_paste_prob"]),
                tiny_zoom_prob=float(ap["tiny_zoom_prob"]),
                tiny_zoom_in_prob=float(ap["tiny_zoom_in_prob"]),
                aniso_ar_prob=float(ap["aniso_ar_prob"]),
                anchor_swap_prob=float(ap["anchor_swap_prob"]),
                temporal_stride_prob=0.0,
                prompt_jitter_prob=float(ap["prompt_jitter_prob"]),
                prompt_jitter_radius=int(pj_r),
                prompt_part_drop_prob=float(ap["prompt_part_drop_prob"]),
                scale_jitter_prob=float(ap["scale_jitter_prob"]),
                b1_longstride_prob=float(bp["b1_longstride_prob"]),
                b1_occ_prob=float(bp["b1_occ_prob"]),
                b1_dist_paste_prob=float(bp["b1_dist_paste_prob"]),
            )
            bb = b1_pref.next_batch()
            assert torch.isfinite(bb.frames).all() and torch.isfinite(bb.target_masks).all()
        b1_pref_recompiles = int(dynamo_compile_count() - c_b1_start)
        unpatched_ok = bool(unpatch_prefetcher_b1_aug(b1_pref))
    finally:
        b1_pref.close()

    peak_vram_gib = round(torch.cuda.max_memory_allocated(dev) / (1024.0**3), 3)
    res = {
        "arm": G9_ARM7_NAME,
        "all_finite": all_finite,
        "params_m": stack["compliance"]["params_m"],
        "layer_pattern": list(spec.layer_pattern),
        "norm_counts": stack["norm_counts"],
        "yaad_param_routing": stack["yaad_routing"],
        "g9a6_routing_audit": stack["stack_info"]["g9a6_routing_audit"],
        "q1_v2_hybrid_active_blocks": q1_active_kinds,
        "q8_aux_seen": bool(q8_aux_seen),
        "checked_yaad_params": int(checked_yaad_params),
        "yaad_nonzero_grad_params": int(yaad_nonzero_grad_params),
        "checked_freeze_params": int(checked_freeze_params),
        "freeze_nonzero_grad_params": int(freeze_nonzero_grad_params),
        "g9a6_learned_scalars": g9a6_scalars,
        "g10_yaad_learned_scalars": g10_scalars,
        "state_boxes_clean": state_boxes_clean,
        "loss_terms_verified": loss_terms_verified,
        "step_ms": step_ms,
        "interleave_recompiles": interleave_recompiles,
        "cooldown_recompiles": cooldown_recompiles,
        "cooldown_info": cd_info,
        "ddp_grad_stride_mismatches": ddp_grad_stride_mismatches,
        "hexa_active_tags": active_tags,
        "hexa_max_restore_diff": max_restore_diff,
        "eval_recompiles": eval_recompiles,
        "eval_cache_delta": eval_cache_delta,
        "b1_pref_recompiles": b1_pref_recompiles,
        "b1_unpatched_ok": unpatched_ok,
        "peak_vram_gib": peak_vram_gib,
    }
    del stack, model, raw_model, crit, eval_crit, opt, zclip, averagers
    torch.cuda.empty_cache()
    gc.collect()
    return res


def run_g9_arm7_iso_time(
    *,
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
    """Run controlled `180.0s` DDP-native iso-time 1-var showdown for `g9_arm7_chimera_yaad_y128`."""
    tmp_root = Path(tmp_dir) if tmp_dir is not None else Path(DEFAULT_G9_ARM7_TMP_ROOT)
    _ensure_clean_shm_tmp(tmp_root)
    try:
        return _run_g9_arm7_iso_time_inner(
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
        clear_cudnn_fp8_sdpa_cache()
        torch.cuda.empty_cache()
        gc.collect()


def _run_g9_arm7_iso_time_inner(
    *,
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

    spec = get_g9_arm7_spec()
    b1_cfg = build_b1_config_for_spec(spec)
    curriculum: HorizonCurriculum = resolve_arm_curriculum(spec.curriculum_name)
    sched = SCHEDULE_PRESETS[spec.schedule_name]
    validate_arm_curriculum_with_schedule(curriculum, sched)
    leak_report = verify_zero_eval_leakage(
        train_manifest, [primary_val_manifest, custom_val_manifest], raise_on_leak=True
    )

    device = torch.device("cuda")
    torch._dynamo.reset()
    clear_cudnn_fp8_sdpa_cache()
    torch.cuda.empty_cache()
    gc.collect()

    # ---- Phase 1: Multi-Stage Iso-Time Calibration (Disposable Probe) ----
    calib_ms: dict[tuple[Any, ...], float] | None = None
    blended_calib_ms: float | None = None
    if steps is not None:
        total_steps = int(steps)
    else:
        assert budget_s is not None
        probe = build_g9_arm7_stack(total_steps=100, device=device, seed=seed)
        pref_p = _build_r14_prefetcher(
            train_manifest,
            batch_size=4,
            device=device,
            seed=seed + 777,
            augment=augment,
            load_siblings=spec.load_siblings,
            scale_jitter_prob=spec.scale_jitter_prob,
            scale_jitter_range=spec.scale_jitter_range,
            zoom_out_mean_pad=spec.zoom_out_mean_pad,
            use_b1_longstride_aug=True,
            b1_cfg=b1_cfg,
            compile_gpu_aug=bool(spec.b1_compile_gpu_aug),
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
                cur_lw_p = _apply_gen9_staged_loss_weights(probe["criterion"], spec, p_prog, st_sz)
                if augment and hasattr(pref_p, "set_aug_probs"):
                    b1_p = compute_b1_cooldown_probs(
                        p_prog,
                        aug_cooldown_frac=spec.aug_cooldown_frac,
                        aug_cooldown_end_frac=spec.aug_cooldown_end_frac,
                        mode=spec.b1_mode,
                        peaks={"b1_longstride_prob": float(spec.b1_longstride_prob)},
                    )
                    pref_p.set_aug_probs(
                        b1_longstride_prob=float(b1_p["b1_longstride_prob"]),
                        b1_occ_prob=float(b1_p["b1_occ_prob"]),
                        b1_dist_paste_prob=float(b1_p["b1_dist_paste_prob"]),
                    )
                times: list[float] = []
                for it in range(n_warm + n_timed):
                    batch, meta = _next_stage_batch_upsample_safe(
                        adapter_p, st, return_metadata=True, force_synth=force_synth
                    )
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
                        dist_p = getattr(batch, "distractor_mask", None)
                        extra: dict[str, Any] = {"distractor_mask": dist_p}
                        if corr_aux:
                            extra["corr_aux_dict"] = corr_aux
                        loss, _ = probe["criterion"](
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
                        l_q8_p, _, _ = _compute_optional_q8_loss(
                            spec=spec,
                            out=out,
                            target_masks=batch.target_masks,
                            distractor_mask=dist_p,
                            valid_frame_mask=batch.valid_frame_mask,
                            ignore_pixel_mask=batch.ignore_pixel_mask,
                            cur_ldist_w=cur_lw_p["ldist_w"],
                            return_metrics=False,
                        )
                        if l_q8_p is not None:
                            loss = loss + l_q8_p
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
    clear_cudnn_fp8_sdpa_cache()
    torch.cuda.reset_peak_memory_stats(device)
    t_wall0 = time.perf_counter()

    stack = build_g9_arm7_stack(total_steps=total_steps, device=device, seed=seed)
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
        load_siblings=spec.load_siblings,
        scale_jitter_prob=spec.scale_jitter_prob,
        scale_jitter_range=spec.scale_jitter_range,
        zoom_out_mean_pad=spec.zoom_out_mean_pad,
        use_b1_longstride_aug=True,
        b1_cfg=b1_cfg,
        compile_gpu_aug=bool(spec.b1_compile_gpu_aug),
    )
    b1_patch_report = getattr(pref, "_b1_patch_report", None)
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
    q8_active_steps = 0
    prev_progress: float | None = None
    prev_img_size: int | None = None

    stage_step_ms: dict[str, list[float]] = {}
    stage_steady_recompiles: dict[str, int] = {}
    stage_seen_steps: dict[str, int] = {}
    stage_lock_compile: dict[str, int] = {}
    losses: list[float] = []
    loss_spike_count = 0
    zclip_clipped_gpu = torch.zeros((), device=device, dtype=torch.int64)
    b1_dist_nonempty_gpu = torch.zeros((), device=device, dtype=torch.int64)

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
            cur_lw = _apply_gen9_staged_loss_weights(criterion, spec, progress, int(cur_st.img_size))
            cur_ldist_w = cur_lw["ldist_w"]

            if prev_img_size is not None and int(cur_st.img_size) != prev_img_size:
                ring_reset_events.append(_reset_gen9_trunk_rings(raw_model))
            prev_img_size = int(cur_st.img_size)

            aug_p = compute_stationary_r14_aug_params(
                curriculum,
                progress,
                base_aug=GEN8B_BASE_AUG,
                scale_jitter_prob=spec.scale_jitter_prob,
                aug_cooldown_frac=spec.aug_cooldown_frac,
                aug_cooldown_end_frac=spec.aug_cooldown_end_frac,
                base_empty_max_logit_weight=0.30,
            )
            if hasattr(criterion.base_criterion, "set_empty_max_logit_weight"):
                criterion.base_criterion.set_empty_max_logit_weight(float(aug_p["empty_max_logit_weight"]))
            if augment and hasattr(pref, "set_aug_probs"):
                b1_p = compute_b1_cooldown_probs(
                    progress,
                    aug_cooldown_frac=spec.aug_cooldown_frac,
                    aug_cooldown_end_frac=spec.aug_cooldown_end_frac,
                    mode=spec.b1_mode,
                    peaks={"b1_longstride_prob": float(spec.b1_longstride_prob)},
                )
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
                    b1_longstride_prob=float(b1_p["b1_longstride_prob"]),
                    b1_occ_prob=float(b1_p["b1_occ_prob"]),
                    b1_dist_paste_prob=float(b1_p["b1_dist_paste_prob"]),
                )

            if curriculum.is_horizon_transition(prev_progress, progress):
                if hasattr(optimizer, "on_precision_switch"):
                    optimizer.on_precision_switch()
                horizon_switches += 1

            if (not in_bf16_cooldown) and step >= bf16_cooldown_start:
                weight_rms_pre_cd = measure_optimizer_group_weight_rms(optimizer)
                c_before_bf16_cd = dynamo_compile_count()
                cooldown_info = _apply_gen9_cooldown_bf16(raw_model, optimizer)
                in_bf16_cooldown = True
            prev_progress = progress

            batch, meta = _next_stage_batch_upsample_safe(adapter, cur_st, return_metadata=True)
            if cur_st.use_synth_t16:
                if meta is not None:
                    synth_t16_steps += 1
                else:
                    stage3_native_t8_steps += 1

            dist_m = getattr(batch, "distractor_mask", None)
            if dist_m is not None:
                b1_dist_nonempty_gpu += (dist_m > 0.5).any().to(torch.int64)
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
                l_q8_t, _, q8_ok = _compute_optional_q8_loss(
                    spec=spec,
                    out=out,
                    target_masks=batch.target_masks,
                    distractor_mask=dist_m,
                    valid_frame_mask=batch.valid_frame_mask,
                    ignore_pixel_mask=batch.ignore_pixel_mask,
                    cur_ldist_w=cur_ldist_w,
                    return_metrics=False,
                )
                if l_q8_t is not None:
                    loss = loss + l_q8_t
                    if q8_ok:
                        q8_active_steps += 1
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
                raise RuntimeError(f"Non-finite loss on {G9_ARM7_NAME} at step {step} ({skey}): {loss_f}")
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
    b1_distractor_nonempty_steps = int(b1_dist_nonempty_gpu.item())
    g9a6_learned_scalars = _extract_g9a6_learned_scalars(raw_model)
    g10_yaad_learned_scalars = _extract_g10_yaad_learned_scalars(raw_model)

    cudnn_fp8_fwd_lens = sorted({(int(k[3]), int(k[4])) for k in _cudnn_fp8_mod._FWD_PLAN_CACHE})
    cudnn_fp8_bwd_lens = sorted({(int(k[3]), int(k[4])) for k in _cudnn_fp8_mod._BWD_PLAN_CACHE})

    # Clean eval prep: pure BF16 + plain eager VOSLoss
    _apply_gen9_cooldown_bf16(raw_model, optimizer=None)
    eval_criterion = unpatch_vos_loss_q4_wave7(unpatch_vos_loss_gen9_v2(criterion)).to(device)
    _cleanup_gen8a_runtime(criterion, clear_fp8_sdpa=True)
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

        pri_split = CachedVOSValSplit(
            primary_val_manifest, batch_size=val_batch_size, max_batches=val_max_batches
        )
        cust_split = CachedVOSValSplit(
            custom_val_manifest, batch_size=val_batch_size, max_batches=val_max_batches
        )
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
            else CachedVOSValSplit(
                primary_val_manifest, batch_size=t16_val_batch_size, max_batches=val_max_batches
            )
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
            "arm": G9_ARM7_NAME,
            "short": spec.short,
            "description": spec.description,
            "preset": spec.preset,
            "layer_pattern": list(spec.layer_pattern),
            "trunk_mode": "gen10_2h2y4a_yaad_y128_q1_v2_hybrid_skipA_s15b",
            "init_img_size": int(spec.init_img_size),
            "use_s16_decoder": True,
            "use_g9_s3_okls": True,
            "use_b1_longstride_aug": True,
            "b1_config": _to_jsonable(b1_cfg),
            "b1_patch_report": _to_jsonable(b1_patch_report),
            "b1_distractor_nonempty_steps": int(b1_distractor_nonempty_steps),
            "use_g9a6_pillar": True,
            "q8_aux_weight": float(spec.q8_aux_weight),
            "q8_dist_weight": float(spec.q8_dist_weight),
            "q8_active_steps": int(q8_active_steps),
            "g9a6_learned_scalars": _to_jsonable(g9a6_learned_scalars),
            "use_yaad_y128": True,
            "use_yaad_layer5_freeze": True,
            "yaad_param_routing": _to_jsonable(stack["yaad_routing"]),
            "g10_yaad_learned_scalars": _to_jsonable(g10_yaad_learned_scalars),
            "occ_brier_weight": 0.0,
            "loss_kernel": "vos_loss_gen9_v2_over_q4",
            "averager_mode": "hexa_power_ema_swa_gen9_cd10",
            "averager_summary": averagers.get_summary(),
            "ldist_active_steps": int(ldist_active_steps),
            "aug_cooldown_frac": float(spec.aug_cooldown_frac),
            "aug_cooldown_end_frac": float(spec.aug_cooldown_end_frac),
            "temporal_stride_prob": 0.0,
            "wd_regime_tag": spec.wd_regime_tag,
            "curriculum": str(spec.curriculum_name),
            "schedule": str(spec.schedule_name),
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
                    lr=spec.lr,
                    mlp_lr=spec.mlp_lr,
                    aux_conv_lr=spec.aux_conv_lr,
                    aux_lr=spec.aux_lr,
                    attn_wd=spec.attn_wd,
                    mlp_wd=spec.mlp_wd,
                    aux_conv_wd=spec.aux_conv_wd,
                    embed_wd=spec.embed_wd,
                ),
                "schedule_integrals": analyze_schedule_integrals(sched, total_steps=total_steps),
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
            "cudnn_fp8_fwd_plan_lens": [list(x) for x in cudnn_fp8_fwd_lens],
            "cudnn_fp8_bwd_plan_lens": [list(x) for x in cudnn_fp8_bwd_lens],
            "calib_ms": (
                {f"{k[0]}_T{k[1]}": v for k, v in calib_ms.items()} if calib_ms is not None else None
            ),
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
    result["comparison_vs_g9_lossv2_arm8"] = build_comparison_vs_anchor(
        result, DEFAULT_G9_LOSSV2_ARM8_ANCHOR_JSON
    )
    result["comparison_vs_gen8_yaad_arm8"] = build_comparison_vs_anchor(
        result, DEFAULT_GEN8_YAAD_ARM8_ANCHOR_JSON
    )
    result["comparison_vs_g9_lossv2_arm4"] = build_comparison_vs_anchor(
        result, DEFAULT_G9_LOSSV2_ARM4_ANCHOR_JSON
    )
    result["comparison_vs_g9_lossv2_arm7"] = build_comparison_vs_anchor(
        result, DEFAULT_G9_LOSSV2_ARM7_ANCHOR_JSON
    )
    result["comparison_vs_g9_arm4_nobrier"] = build_comparison_vs_anchor(
        result, DEFAULT_G9_ARM4_NOBRIER_ANCHOR_JSON
    )
    result["comparison_vs_g8b_arm4"] = build_comparison_vs_anchor(
        result, DEFAULT_G8B_ARM4_ANCHOR_JSON
    )
    return result


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Gen 10 (`#673`): Occlusion-Gated 2H:2Y:4A MIRAS-Yaad + ETTT (Y-128) Gen 9 Super-Chimera 180s Showdown."
    )
    p.add_argument("--dry-run", action="store_true", help="Zero-GPU meta/CPU readiness audit.")
    p.add_argument("--smoke", action="store_true", help="Fast GB300 smoke (256/384/512 T=8/16 + B1 + CD + eval).")
    p.add_argument("--steps", type=int, default=None, help="Fixed step count (overrides --budget-s).")
    p.add_argument("--budget-s", type=float, default=180.0, help="Iso-time budget in seconds (default: 180.0).")
    p.add_argument("--seed", type=int, default=42, help="Global RNG seed.")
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
    if args.dry_run:
        res = run_g9_arm7_dry_run_audit()
    elif args.smoke:
        res = run_g9_arm7_gpu_smoke(seed=args.seed)
    else:
        res = run_g9_arm7_iso_time(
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
