"""Transfer Ablation Arm Registry, Compliance Auditor, & Uniform S7 Pure-Lossless Stack Builder.

Covers all 5 Track 2 Workstream 1 ablation dimensions (`#88`):
  (a) `cosWSD(0.30, min=0.00)` vs `sqrtWSD(0.22, min=0.02)` (`arm1_coswsd30`),
  (b) Pure-BF16 Philox-SR `Late-Tail SWA_90 / SWA_85` vs EDM2 `Power-EMA` (`arm2_swa_only` + paired readouts),
  (c) Lower `NorOKLS` `attn_wd` (`0.008` vs `0.015`) + higher non-Muon `aux_lr` (`1.35e-3` vs `9e-4`)
      (`arm3_low_wd_aux_lr`, plus isolated `arm3a_low_wd_only` & `arm3b_aux_lr_only`),
  (d) Guarded 3-stage `256^2 -> 384^2 -> 512^2` ProgRes vs 2-stage `384^2 -> 512^2`
      (`arm4_progres3_safe`, `arm4b_progres3_maxsteps`),
  (e) `2H:4GDN2:2A` (`3:1`) + `AsymKV-FA3D` + BF16 `RMSNorm2D` stem/decoder vs `corrgdn2_v2_2048_l8`
      (`arm5_arch_tier1`), plus stacked champion (`arm6_stacked_champion`).

Every arm is uniformly accelerated by the verified **S7 Pure Lossless** stack (`1.429x`, `0` math approximation).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn as nn

from gb300_speedup_lab.integration.stacked_speedups import SpeedupContext, apply_stage

from gb300_frontier_archs.transfer_ablations.schedules import (
    PROGRES_PRESETS,
    SCHEDULE_PRESETS,
    DualAveragerTracker,
    ProgResCurriculum,
    ScheduleConfig,
    validate_progres_geometry,
)

DEFAULT_TRAIN_MANIFEST = "/dev/shm/gb300_vos/manifests/train_manifest_v4_local_subset.json"

# Verified S7 Pure Lossless stack (`f735029`: 143.14 ms blended / 1.429x / 49.84 GiB, ZERO arch change!)
S7_LOSSLESS_CORE_NO_EMA: tuple[str, ...] = (
    "fused_relu2_mxfp8",
    "fused_rmsnorm_qkv_mxfp8",
    "fa3d_fused_prep",
    "gdn2_fast",
    "corr_hyena_fast",
    "gaa_flat_concat",
    "channels_last_1x1",
    "regional_compile",
    "fused_zclip",
    "unified_aux_conv_normuon",
    "dual_stream_cg_opt",
    "opt_wave2",
)

# Verified S8 Pure Lossless Wave-3 + Shared-Pool TrunkCUDAGraph extras (`3d0fb89`: 1.432x + -13.36 GiB VRAM!)
S8_WAVE3_CG_EXTRA: tuple[str, ...] = (
    "hyena_wave3",
    "vos_loss_wave3",
    "trunk_cudagraph",
)

# Locked `R6*` base GPU augmentation probabilities (`docs/gen6_recipe_spec.md` & `docs/speedup_data_eval_curriculum.md`)
R6_STAR_BASE_AUG: dict[str, float] = {
    "occ_aug_prob": 0.40,
    "copy_paste_prob": 0.25,
    "tiny_zoom_prob": 0.15,
    "tiny_zoom_in_prob": 0.20,
    "aniso_ar_prob": 0.15,
    "anchor_swap_prob": 0.15,
    "temporal_stride_prob": 0.15,
    "prompt_jitter_prob": 0.25,
    "prompt_part_drop_prob": 0.10,
}


@dataclass(frozen=True)
class TransferAblationArm:
    """Declarative specification for one Track 2 iso-time Dual-Val ablation arm."""

    name: str
    description: str
    schedule_name: str = "sqrt_wsd_22"
    progres_name: str = "two_stage_40_60"
    averager_mode: str = "paired"  # "paired" (EMA + SWA_85/90), "swa_only", "ema_only"
    # Model / Architecture (e)
    model_preset: str = "corrgdn2_v2_2048_l8"
    use_preset_2h4g2a: bool = False
    use_asymkv_fa3d: bool = False
    asymkv_min_hw: int = 0  # If > 0 (e.g. 24), keep min(H, W) < asymkv_min_hw on dense FlashAttention3D
    use_rmsnorm2d_stem_decoder: bool = False
    # Runtime stack acceleration (False = locked S7 Pure Lossless; True = S8 Pure Lossless + TrunkCUDAGraph)
    use_s8_wave3_cg: bool = False
    # Optimizer hyperparams (c) — exact gen6c_2 control defaults
    attn_lr: float = 0.030
    attn_wd: float = 0.015
    aux_lr: float = 0.0009
    embed_wd: float = 0.020
    mlp_lr: float = 0.00105
    mlp_wd: float = 0.043
    aux_conv_lr: float = 0.001
    aux_conv_wd: float = 0.030
    aux_corr_lr_scale: float = 1.5
    nesterov_alpha: float = 0.5
    gdn2_gate_no_wd: bool = False

    def schedule_cfg(self) -> ScheduleConfig:
        return SCHEDULE_PRESETS[self.schedule_name]

    def progres_cfg(self) -> ProgResCurriculum:
        return PROGRES_PRESETS[self.progres_name]


TRANSFER_ABLATION_ARMS: dict[str, TransferAblationArm] = {
    "arm0_ctrl": TransferAblationArm(
        name="arm0_ctrl",
        description="Control: corrgdn2_v2_2048_l8 + hyb_v3 (attn_wd=0.015, aux_lr=9e-4) + sqrtWSD(0.22, min=0.02) + 2-stage 384->512 + paired EMA/SWA",
    ),
    "arm1_coswsd30": TransferAblationArm(
        name="arm1_coswsd30",
        description="(a) Schedule transfer: cosWSD(0.30, min=0.00) vs sqrtWSD(0.22, min=0.02) (exact E[m^2] parity, 3.55x cooler final 5%)",
        schedule_name="cos_wsd_30_d2z",
    ),
    "arm2_swa_only": TransferAblationArm(
        name="arm2_swa_only",
        description="(b) Averager transfer: pure-BF16 Philox-SR Late-Tail SWA_85/90 ONLY (0 ms & 0 B first 85%, -4.05..-4.65 GiB) + cosWSD(0.30)",
        schedule_name="cos_wsd_30_d2z",
        averager_mode="swa_only",
    ),
    "arm3a_low_wd_only": TransferAblationArm(
        name="arm3a_low_wd_only",
        description="(c1) Isolated Low NorOKLS WD: attn_wd=0.008 (Lambda_eff 0.478->0.255) on control",
        attn_wd=0.008,
    ),
    "arm3b_aux_lr_only": TransferAblationArm(
        name="arm3b_aux_lr_only",
        description="(c2) Isolated Higher non-Muon aux_lr: C-AdamW aux_lr=1.35e-3 (+50%, aux_conv_lr=1e-3 fixed) + GDN2 gate no_wd",
        aux_lr=0.00135,
        gdn2_gate_no_wd=True,
    ),
    "arm3_low_wd_aux_lr": TransferAblationArm(
        name="arm3_low_wd_aux_lr",
        description="(c) Combined Optimizer Transfer: NorOKLS attn_wd=0.008 + non-Muon aux_lr=1.35e-3 + GDN2 gate no_wd",
        attn_wd=0.008,
        aux_lr=0.00135,
        gdn2_gate_no_wd=True,
    ),
    "arm4_progres3_safe": TransferAblationArm(
        name="arm4_progres3_safe",
        description="(d) Guarded 3-stage ProgRes 256^2(15%) -> 384^2(30%) -> 512^2(55%) with all 4 tiny-object guards",
        progres_name="three_stage_safe",
    ),
    "arm4b_progres3_maxsteps": TransferAblationArm(
        name="arm4b_progres3_maxsteps",
        description="(d2) Guarded 3-stage ProgRes 256^2(20%) -> 384^2(30%) -> 512^2(50%) with all 4 tiny-object guards",
        progres_name="three_stage_maxsteps",
    ),
    "arm5_arch_tier1": TransferAblationArm(
        name="arm5_arch_tier1",
        description="(e) Tier-1 Fast Arch: 2H:4GDN2:2A (3:1) + AsymKV-FA3D + BF16 RMSNorm2D stem/decoder (~396.9M, 1.0000x 8-GPU sharding)",
        use_preset_2h4g2a=True,
        use_asymkv_fa3d=True,
        use_rmsnorm2d_stem_decoder=True,
    ),
    "arm6_stacked_champion": TransferAblationArm(
        name="arm6_stacked_champion",
        description="Full Stacked Transfer Champion: Tier-1 Arch (2H:4G:2A+AsymKV+RMSNorm2D) + cosWSD(0.30) + attn_wd=0.008 + aux_lr=1.35e-3 + 3-stage ProgRes(15/30/55) + SWA_85/90",
        schedule_name="cos_wsd_30_d2z",
        progres_name="three_stage_safe",
        averager_mode="swa_only",
        use_preset_2h4g2a=True,
        use_asymkv_fa3d=True,
        use_rmsnorm2d_stem_decoder=True,
        attn_wd=0.008,
        aux_lr=0.00135,
        gdn2_gate_no_wd=True,
    ),
    "arm7_proven_winner_stack": TransferAblationArm(
        name="arm7_proven_winner_stack",
        description="Proven Winner Stack on intact corrgdn2_v2_2048_l8 (original GroupNorm, 2H:2G:4A, dense FA3D): cosWSD(0.30, min=0.00) + attn_wd=0.008 + aux_lr=1.35e-3 + GDN2 gate no_wd + Guarded 3-stage ProgRes(15/30/55) + paired EMA/SWA",
        schedule_name="cos_wsd_30_d2z",
        progres_name="three_stage_safe",
        averager_mode="paired",
        attn_wd=0.008,
        aux_lr=0.00135,
        gdn2_gate_no_wd=True,
    ),
    "arm8_2h4g2a_only": TransferAblationArm(
        name="arm8_2h4g2a_only",
        description="arm5 Bisect A: corrgdn2_2h4g2a_2048_l8 (3:1 H-G-G-A) keeping original GroupNorm + dense FA3D + exact arm0_ctrl recipe",
        use_preset_2h4g2a=True,
    ),
    "arm9_asymkv_only": TransferAblationArm(
        name="arm9_asymkv_only",
        description="arm5 Bisect B: AsymKV-FA3D (4/4 FA3D blocks) keeping intact 2H:2G:4A + original GroupNorm + exact arm0_ctrl recipe",
        use_asymkv_fa3d=True,
    ),
    "arm10_gn_asymkv_w1": TransferAblationArm(
        name="arm10_gn_asymkv_w1",
        description="GroupNorm-Intact Champion (S7): intact corrgdn2_v2_2048_l8 (orig GroupNorm, 2H:2G:4A) + AsymKV-FA3D (4/4) + arm7 proven winner recipe (cosWSD(0.30) + attn_wd=0.008 + aux_lr=1.35e-3 + GDN2 gate no_wd + Guarded 3-stage ProgRes 15/30/55 + paired EMA/SWA)",
        schedule_name="cos_wsd_30_d2z",
        progres_name="three_stage_safe",
        averager_mode="paired",
        use_asymkv_fa3d=True,
        attn_wd=0.008,
        aux_lr=0.00135,
        gdn2_gate_no_wd=True,
    ),
    "arm11_gn_2h4g2a_asymkv_w1": TransferAblationArm(
        name="arm11_gn_2h4g2a_asymkv_w1",
        description="GroupNorm-Intact 3:1 Champion (S7): corrgdn2_2h4g2a_2048_l8 (orig GroupNorm, 2H:4G:2A) + AsymKV-FA3D (2/2) + arm7 proven winner recipe (cosWSD(0.30) + attn_wd=0.008 + aux_lr=1.35e-3 + GDN2 gate no_wd + Guarded 3-stage ProgRes 15/30/55 + paired EMA/SWA)",
        schedule_name="cos_wsd_30_d2z",
        progres_name="three_stage_safe",
        averager_mode="paired",
        use_preset_2h4g2a=True,
        use_asymkv_fa3d=True,
        attn_wd=0.008,
        aux_lr=0.00135,
        gdn2_gate_no_wd=True,
    ),
    "arm12_s8_trunkcg_arm10": TransferAblationArm(
        name="arm12_s8_trunkcg_arm10",
        description="S8 Pure-Lossless + TrunkCUDAGraph Champion: exact arm10_gn_asymkv_w1 recipe accelerated by S8 (S7 + hyena_wave3 + vos_loss_wave3 + trunk_cudagraph)",
        schedule_name="cos_wsd_30_d2z",
        progres_name="three_stage_safe",
        averager_mode="paired",
        use_asymkv_fa3d=True,
        use_s8_wave3_cg=True,
        attn_wd=0.008,
        aux_lr=0.00135,
        gdn2_gate_no_wd=True,
    ),
    "arm13_s8_asymkv_minhw24": TransferAblationArm(
        name="arm13_s8_asymkv_minhw24",
        description="S8 Pure-Lossless + TrunkCUDAGraph + Guarded AsymKV (min_hw=24): keeps Stage-1 256^2 dense 16x16 K/V while 384^2/512^2 use AsymKV (12x12/16x16), orig GroupNorm + W1 winners",
        schedule_name="cos_wsd_30_d2z",
        progres_name="three_stage_safe",
        averager_mode="paired",
        use_asymkv_fa3d=True,
        asymkv_min_hw=24,
        use_s8_wave3_cg=True,
        attn_wd=0.008,
        aux_lr=0.00135,
        gdn2_gate_no_wd=True,
    ),
    "arm14_s8_dense_w1": TransferAblationArm(
        name="arm14_s8_dense_w1",
        description="S8 Pure-Lossless + TrunkCUDAGraph Dense Baseline: exact arm7_proven_winner_stack (orig GroupNorm, dense FA3D across all 3 stages) accelerated by S8",
        schedule_name="cos_wsd_30_d2z",
        progres_name="three_stage_safe",
        averager_mode="paired",
        use_s8_wave3_cg=True,
        attn_wd=0.008,
        aux_lr=0.00135,
        gdn2_gate_no_wd=True,
    ),
}


def apply_asymkv_min_hw_guard(raw_model: nn.Module, *, min_hw: int = 24) -> int:
    """Wrap `AsymKVFlashAttention3D` modules with a `min(H, W) < min_hw` dense fallback guard.

    Prevents Stage-1 `256^2` (`16x16`) + `AsymKV` `2x2` K/V pooling from collapsing propagated K/V
    to an `8x8` grid (`32x` spatial stride, which dropped `SA-V` by `-4.0 pp` in `arm10`/`arm11`).
    At `min(H, W) < min_hw` (e.g. `16x16` or odd narrow eval clips), ALL `AsymKV` blocks fall back
    uniformly to `FlashAttention3D.forward` (dense `L_kv = L_q`, exact `ResFormer v0_resid` shape
    parity), while `384^2` (`24x24 -> 12x12`) and `512^2` (`32x32 -> 16x16`) retain `AsymKV` pooling.

    Strictly self-contained in `gb300_frontier_archs/transfer_ablations/recipes.py` (zero edits to
    `gb300_speedup_lab/` or `b300_400m_scratch/`).
    """
    from gb300_speedup_lab.compile_stem.arch_speedups import AsymKVFlashAttention3D
    from second_opt.vos.attention_3d import FlashAttention3D

    min_hw_int = int(min_hw)
    if min_hw_int <= 0:
        return 0

    class _MinHWAsymKVFlashAttention3D(AsymKVFlashAttention3D):
        def forward(
            self,
            x: torch.Tensor,
            *,
            grid_thw: tuple[int, int, int] | None = None,
            is_causal: bool | None = None,
            attn_mask: torch.Tensor | None = None,
            n_prefix_tokens: int = 0,
            external_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
            return_kv: bool = False,
            v0_resid: torch.Tensor | None = None,
            v_resid_lambda: torch.Tensor | float | None = None,
        ) -> torch.Tensor | tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
            guard_hw = int(getattr(self, "_asymkv_min_hw", 0))
            if guard_hw > 0:
                thw = (
                    (int(x.shape[1]), int(x.shape[2]), int(x.shape[3]))
                    if x.ndim == 5
                    else grid_thw
                )
                if thw is not None and min(int(thw[1]), int(thw[2])) < guard_hw:
                    return FlashAttention3D.forward(
                        self,
                        x,
                        grid_thw=grid_thw,
                        is_causal=is_causal,
                        attn_mask=attn_mask,
                        n_prefix_tokens=n_prefix_tokens,
                        external_kv=external_kv,
                        return_kv=return_kv,
                        v0_resid=v0_resid,
                        v_resid_lambda=v_resid_lambda,
                    )
            return AsymKVFlashAttention3D.forward(
                self,
                x,
                grid_thw=grid_thw,
                is_causal=is_causal,
                attn_mask=attn_mask,
                n_prefix_tokens=n_prefix_tokens,
                external_kv=external_kv,
                return_kv=return_kv,
                v0_resid=v0_resid,
                v_resid_lambda=v_resid_lambda,
            )

    # Reuse a single module-level subclass type so repeated calls preserve class identity & Dynamo guards
    cls = _get_min_hw_asymkv_cls(_MinHWAsymKVFlashAttention3D)
    guarded = 0
    for mod in raw_model.modules():
        if isinstance(mod, AsymKVFlashAttention3D):
            mod._asymkv_min_hw = min_hw_int  # type: ignore[attr-defined]
            if not isinstance(mod, cls):
                mod.__class__ = cls
            guarded += 1
    return guarded


_MIN_HW_ASYMKV_CLS: type[nn.Module] | None = None


def _get_min_hw_asymkv_cls(candidate: type[nn.Module]) -> type[nn.Module]:
    global _MIN_HW_ASYMKV_CLS
    if _MIN_HW_ASYMKV_CLS is None:
        _MIN_HW_ASYMKV_CLS = candidate
    return _MIN_HW_ASYMKV_CLS


def tag_gdn2_gates_no_wd(raw_model: nn.Module) -> int:
    """Ensure zero-init GDN2 dynamic gate projections (`gate_up`, `gate_down`, `salience_proj`) carry `_no_weight_decay=True`.

    Per `docs/transfer_opt_schedule_audit.md §3`: prevents `C-AdamW`'s `embed_wd=0.02` + `cautious=True`
    from damping zero-init GDN2 gate openings while keeping `partition_vos_model` 100% unmodified.
    Idempotent across upstream `second_opt` versions that already set `_no_weight_decay=True`; returns
    the total count of protected GDN2 gate parameters.
    """
    protected = 0
    tokens = ("gate_up", "gate_down", "salience_proj")
    for name, p in raw_model.named_parameters():
        if any(tok in name for tok in tokens):
            if not bool(getattr(p, "_no_weight_decay", False)):
                p._no_weight_decay = True  # type: ignore[attr-defined]
            protected += 1
    return protected


def audit_model_compliance(
    raw_model: nn.Module,
    partition: Any,
    *,
    min_params_m: float = 385.0,
    max_params_m: float = 415.0,
    expected_n_prefix: int = 8,
    max_sharding_imbalance: float = 1.005,
) -> dict[str, Any]:
    """Enforce hard Track 2 architectural compliance (`~400M`, `n_prefix=8`, `1.000x` 8-GPU ZeRO-1 sharding)."""
    from second_opt.distributed import build_sharding_plan

    total_params = int(sum(p.numel() for p in raw_model.parameters()))
    params_m = total_params / 1e6
    if not (min_params_m <= params_m <= max_params_m):
        raise AssertionError(
            f"Param budget violated: {params_m:.2f}M outside [{min_params_m}, {max_params_m}]M"
        )

    # Exact prefix token count = PromptAnchorTokenizer (`num_anchors=4`) + Registers (`num_registers=4`) = 8
    n_anc = 0
    anchor_tok = getattr(raw_model, "anchor_tok", None)
    if anchor_tok is not None:
        orig_at = getattr(anchor_tok, "_orig_mod", anchor_tok)
        n_anc = int(getattr(orig_at, "num_anchors", 0))
    n_reg = 0
    regs = getattr(raw_model, "registers", None)
    if isinstance(regs, torch.Tensor):
        n_reg = int(regs.shape[1]) if regs.ndim >= 2 else int(regs.shape[0])
    else:
        n_reg = int(getattr(getattr(raw_model, "config", None), "num_registers", 0))
    n_prefix = n_anc + n_reg
    if n_prefix != int(expected_n_prefix):
        raise AssertionError(
            f"Expected n_prefix={expected_n_prefix}, got {n_prefix} (n_anc={n_anc}, n_reg={n_reg})"
        )

    mat_specs = list(partition.matrix_params)
    mat_numel = int(sum(s.param.numel() for s in mat_specs))
    tier1_frac = float(mat_numel) / float(max(1, total_params))
    if tier1_frac < 0.95:
        raise AssertionError(f"Tier-1 matrix share {tier1_frac:.4f} < 0.95")

    # Verify exact 8-GPU ZeRO-1 sharding balance (`world_size=8`)
    plan8 = build_sharding_plan(mat_specs, rank=0, world_size=8)
    rank_numels = [
        int(sum(sp.param.numel() for sp in plan8.specs_by_rank[r])) for r in range(8)
    ]
    min_r = max(1, min(rank_numels))
    max_r = max(rank_numels)
    imbalance = float(max_r) / float(min_r)
    if imbalance > float(max_sharding_imbalance):
        raise AssertionError(
            f"8-GPU ZeRO-1 sharding imbalance {imbalance:.4f}x > {max_sharding_imbalance:.4f}x "
            f"(rank_numels={rank_numels})"
        )

    return {
        "params_total": total_params,
        "params_m": round(params_m, 2),
        "n_prefix": n_prefix,
        "n_tier1_matrices": len(mat_specs),
        "tier1_share": round(tier1_frac, 4),
        "zero1_8gpu_imbalance": round(imbalance, 6),
        "zero1_8gpu_rank_numels": rank_numels,
    }


def inspect_optimizer_hyperparams(optimizer: Any) -> dict[str, Any]:
    """Read back exact active LR / WD settings across NorOKLS, NorMuon MLP, aux_conv, & C-AdamW groups."""
    out: dict[str, Any] = {}
    mat_opt = getattr(optimizer, "matrix_opt", None)
    attn_opt = getattr(mat_opt, "attn_opt", None)
    mlp_opt = getattr(mat_opt, "mlp_opt", None)
    if attn_opt is not None and getattr(attn_opt, "param_groups", None):
        g0 = attn_opt.param_groups[0]
        out["attn_lr"] = float(g0.get("lr", 0.0))
        out["attn_wd"] = float(g0.get("weight_decay", 0.0))
    if mlp_opt is not None and getattr(mlp_opt, "param_groups", None):
        g0 = mlp_opt.param_groups[0]
        out["mlp_lr"] = float(g0.get("lr", 0.0))
        out["mlp_wd"] = float(g0.get("weight_decay", 0.0))

    aux_opt = getattr(optimizer, "aux_opt", None)
    aux_subs = list(getattr(aux_opt, "sub_optimizers", [aux_opt] if aux_opt is not None else []))
    cadamw_lrs: list[float] = []
    cadamw_no_wd_count = 0
    aux_conv_lrs: list[float] = []
    aux_conv_wds: list[float] = []
    for sub in aux_subs:
        cls_name = type(sub).__name__
        if "Adam" in cls_name:
            for g in getattr(sub, "param_groups", []):
                lr_g = float(g.get("lr", 0.0))
                wd_g = float(g.get("weight_decay", 0.0))
                cadamw_lrs.append(lr_g)
                if wd_g == 0.0:
                    cadamw_no_wd_count += len(g.get("params", []))
        elif "Muon" in cls_name:
            for g in getattr(sub, "param_groups", []):
                aux_conv_lrs.append(float(g.get("lr", 0.0)))
                aux_conv_wds.append(float(g.get("weight_decay", 0.0)))

    out["cadamw_max_lr"] = max(cadamw_lrs) if cadamw_lrs else 0.0
    out["cadamw_no_wd_params"] = cadamw_no_wd_count
    out["aux_conv_lr"] = aux_conv_lrs[0] if aux_conv_lrs else 0.0
    out["aux_conv_wd"] = aux_conv_wds[0] if aux_conv_wds else 0.0
    return out


@dataclass
class TransferStackBundle:
    """Complete initialized Track 2 ablation stack ready for training & Dual-Val."""

    arm: TransferAblationArm
    model: nn.Module
    raw_model: nn.Module
    criterion: Any
    optimizer: Any
    zclip: Any
    averagers: DualAveragerTracker
    partition: Any
    sharding: Any
    schedule: ScheduleConfig
    curriculum: ProgResCurriculum
    compliance: dict[str, Any]
    geometry: list[dict[str, Any]]
    opt_hyperparams: dict[str, Any]
    features: list[str] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)


def build_ablation_stack(
    arm: TransferAblationArm | str,
    *,
    total_steps: int,
    batch_size: int = 4,
    t_len: int = 8,
    device: torch.device | str = "cuda",
    seed: int = 42,
    use_s7_lossless: bool = True,
    fp8_enabled: bool = True,
    channels_last_2d: bool = True,
) -> TransferStackBundle:
    """Build one Track 2 ablation arm accelerated uniformly by S7 Pure Lossless (`gb300_speedup_lab`)."""
    from second_opt.distributed import build_sharding_plan
    from second_opt.vos.fp8_linear import FP8Config, convert_vos_trunk_to_fp8
    from second_opt.vos.metrics import VOSLoss
    from second_opt.vos.models import build_vos_model, partition_vos_model
    from second_opt.vos.train_vos import GPUZClip, create_vos_optimizer

    arm_cfg = TRANSFER_ABLATION_ARMS[arm] if isinstance(arm, str) else arm
    sched = arm_cfg.schedule_cfg()
    curriculum = arm_cfg.progres_cfg()
    curriculum.validate_with_schedule(sched)
    geom = validate_progres_geometry(curriculum, batch_size=batch_size, t_len=t_len, n_prefix=8)

    dev = torch.device(device)
    torch.manual_seed(int(seed))
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(int(seed))

    # Assemble feature list (uniform S7 Pure Lossless + arm-specific arch features)
    features: list[str] = []
    if arm_cfg.use_preset_2h4g2a:
        features.append("preset_2h4g2a")
    if arm_cfg.use_rmsnorm2d_stem_decoder:
        features.append("rmsnorm2d_stem_decoder")
    if arm_cfg.use_asymkv_fa3d:
        features.append("asymkv_fa3d")
    if use_s7_lossless:
        for f in S7_LOSSLESS_CORE_NO_EMA:
            if f not in features:
                features.append(f)
        if arm_cfg.use_s8_wave3_cg:
            for f in S8_WAVE3_CG_EXTRA:
                if f not in features:
                    features.append(f)

    eff_model_preset = arm_cfg.model_preset
    if arm_cfg.use_preset_2h4g2a:
        from gb300_speedup_lab.compile_stem.arch_speedups import register_arch_speedup_presets

        register_arch_speedup_presets()
        eff_model_preset = "corrgdn2_2h4g2a_2048_l8"

    # 1. Build base model (`fov_norm_rope=True` locked across all ProgRes stages!)
    raw_model = build_vos_model(
        eff_model_preset,
        t_len=int(t_len),
        img_size=512,
        hyena_backend="triton",
        grad_checkpoint=False,
        fov_norm_rope=True,
    ).to(dev)

    ctx = SpeedupContext(enabled=features, model=raw_model)

    # 2. Stage pre_fp8 (RMSNorm2D, AsymKV-FA3D, gaa_flat_concat)
    apply_stage("pre_fp8", ctx)
    raw_model = ctx.model

    if int(arm_cfg.asymkv_min_hw) > 0:
        if not arm_cfg.use_asymkv_fa3d:
            raise ValueError(
                f"Arm {arm_cfg.name!r} sets asymkv_min_hw={arm_cfg.asymkv_min_hw} without use_asymkv_fa3d=True"
            )
        n_guarded = apply_asymkv_min_hw_guard(raw_model, min_hw=int(arm_cfg.asymkv_min_hw))
        ctx.meta["asymkv_min_hw_guard"] = {
            "min_hw": int(arm_cfg.asymkv_min_hw),
            "guarded": n_guarded,
        }

    # 3. MXFP8 trunk conversion (48/48 layers)
    fp8_converted = 0
    if fp8_enabled:
        fp8_cfg = FP8Config(
            enabled=True,
            recipe="mxfp8",
            min_m=4096,
            min_dim=int(getattr(raw_model.config, "min_matrix_dim", 512)),
            grad_dtype="e4m3fn",
            fp8_eval=False,
        )
        conv_info = convert_vos_trunk_to_fp8(raw_model, fp8_cfg)
        fp8_converted = int(conv_info.get("converted", 0))

    # 4. Stage fp8 + post_fp8_pre_partition (P0-K2/K3, FA3D prep, gdn2_fast, corr_hyena_fast)
    apply_stage("fp8", ctx)
    apply_stage("post_fp8_pre_partition", ctx)
    raw_model = ctx.model

    # Optional Transfer Audit §3 GDN2 zero-init gate no_wd tagging BEFORE partition_vos_model
    gdn2_tagged = tag_gdn2_gates_no_wd(raw_model) if arm_cfg.gdn2_gate_no_wd else 0

    # 5. Partition + Compliance Audit + ShardingPlan
    partition = partition_vos_model(raw_model)
    compliance = audit_model_compliance(raw_model, partition)
    sharding = build_sharding_plan(partition.matrix_params, rank=0, world_size=1)
    ctx.partition = partition
    ctx.sharding = sharding

    if channels_last_2d and hasattr(raw_model, "enable_channels_last_conv"):
        raw_model.enable_channels_last_conv()
    apply_stage("post_partition_pre_opt", ctx)

    # 6. Build `hyb_norokls_normuon_v3` with arm's exact WD / aux_lr settings
    opt_kwargs: dict[str, Any] = {
        "mlp_lr": float(arm_cfg.mlp_lr),
        "mlp_wd": float(arm_cfg.mlp_wd),
        "mlp_ns_precond": "aol",
        "aux_conv_lr": float(arm_cfg.aux_conv_lr),
        "aux_conv_wd": float(arm_cfg.aux_conv_wd),
        "aux_conv_ns_precond": "aol",
        "aux_corr_lr_scale": float(arm_cfg.aux_corr_lr_scale),
        "nesterov_alpha": float(arm_cfg.nesterov_alpha),
        "sketch_seed": int(seed),
    }
    ctx.optimizer = create_vos_optimizer(
        name="hyb_norokls_normuon_v3",
        partition=partition,
        sharding=sharding,
        lr=float(arm_cfg.attn_lr),
        aux_lr=float(arm_cfg.aux_lr),
        weight_decay=float(arm_cfg.attn_wd),
        embed_weight_decay=float(arm_cfg.embed_wd),
        betas=(0.9, 0.95),
        eps=1e-8,
        shard_optimizer=False,
        kwargs=opt_kwargs,
    )

    # 7. Exact locked R6* VOSLoss v2
    criterion = VOSLoss(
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
        occ_pos_weight=0.50,
        joint_empty_weight=0.15,
        empty_max_logit_weight=0.30,
    )
    criterion.set_ohem_top_frac(0.35)
    ctx.criterion = criterion
    ctx.zclip = GPUZClip(dev, zmax=2.5, alpha=0.97, max_norm=5.0)

    # 8. Post-opt S7 speedups (unified_aux_conv_normuon -> dual_stream_cg_opt -> opt_wave2 -> fused_zclip)
    apply_stage("post_opt_pre_compile", ctx)

    # 9. Paired EMA + LateTailSWA (or SWA-only) tracker
    averagers = DualAveragerTracker(
        raw_model,
        mode=arm_cfg.averager_mode,
        total_steps=int(total_steps),
        ema_sigmas=(0.025, 0.060, 0.105),
        ema_update_every=4,
        swa_presets=("swa_85", "swa_90"),
        sharding=sharding,
        swa_dtype=torch.bfloat16,
    )

    # 10. Stage compile (regional_compile — strictly LAST!)
    apply_stage("compile", ctx)

    opt_hp = inspect_optimizer_hyperparams(ctx.optimizer)
    ctx.meta["fp8_converted_layers"] = fp8_converted
    ctx.meta["gdn2_gates_no_wd_tagged"] = gdn2_tagged
    ctx.meta["use_s7_lossless"] = bool(use_s7_lossless)

    return TransferStackBundle(
        arm=arm_cfg,
        model=ctx.model,
        raw_model=raw_model,
        criterion=ctx.criterion,
        optimizer=ctx.optimizer,
        zclip=ctx.zclip,
        averagers=averagers,
        partition=partition,
        sharding=sharding,
        schedule=sched,
        curriculum=curriculum,
        compliance=compliance,
        geometry=geom,
        opt_hyperparams=opt_hp,
        features=features,
        meta=ctx.meta,
    )


__all__ = [
    "DEFAULT_TRAIN_MANIFEST",
    "R6_STAR_BASE_AUG",
    "S7_LOSSLESS_CORE_NO_EMA",
    "S8_WAVE3_CG_EXTRA",
    "TRANSFER_ABLATION_ARMS",
    "TransferAblationArm",
    "TransferStackBundle",
    "apply_asymkv_min_hw_guard",
    "audit_model_compliance",
    "build_ablation_stack",
    "inspect_optimizer_hyperparams",
    "tag_gdn2_gates_no_wd",
]
