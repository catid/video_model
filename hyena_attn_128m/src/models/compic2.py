"""Wave-25 Arch #45 `CompIC2`: Competitive Anchor-Verified IC2 Pass-2 + Pre-Pass-2 Presence Gate.

Targets multi-object MOSE lookalike crowding & absent-frame false positives (`absent_FP`) with:
  - `+58,614` params (`+0.059M` over `vid_vit5_s8_sprint_s8corr_128m` -> `~129.02M`),
  - `+0 B` extra streaming carry state (reuses `S8CorrQualityMemAttnState` unchanged),
  - `0` extra prototype `bmm`s, `0` `grid_sample` atomics, `0` `RMSNorm2D`, `0` `use_quack`, `0` Dynamo breaks,
  - Strict FP32 `autocast(enabled=False)` guards on all cosine/pooling/top-2/scalar ops (`0` silent BF16 downcasts),
  - Strictly non-negative monotone straight-through presence suppression gate (`comp_occ_eff >= 0.0` ALWAYS,
    proven `MemQualityHeadV2` pattern — can NEVER flip sign to amplify `absent_FP`!),
  - Exact `0.00e+00` Step-0 warm-start identity from ANY `s8corr` checkpoint, `K == 1` clean, `0.00e+00` padded
    invariance, and full composability with Wave-25 `S1` (`_conv_seq_split_kshared`), `S2`, `M` (`spread`), `P1`, `P2`!
"""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import components as _comp
from .base_vos import compute_other_masks, soft_aggregate_logits
from .components import (
    PS4xS8CorrMaskDecoder,
    _gn_groups,
    _safe_l2_normalize,
    _spatial_grad_mag,
)
from .triton_sm120_ops import FusedGNGELUSequential


def _masked_proto_cosine_multi_fp32(
    emb_b_c_hw: torch.Tensor,
    weights_list: Sequence[torch.Tensor],
    eps_mass: float = 1e-3,
) -> Tuple[torch.Tensor, ...]:
    """Compute `_masked_proto_cosine` for multiple weight masks in ONE shared `emb` layout under strict FP32.

    Matches `_masked_proto_cosine` and Wave-25 `S1` `_masked_proto_cosine_multi` to `0.00e+00` while guaranteeing
    zero silent FP32->BF16 downcasts under `torch.amp.autocast(dtype=torch.bfloat16)`.
    """
    b, c, h, w = emb_b_c_hw.shape
    hw = h * w
    outs: List[torch.Tensor] = []
    with torch.amp.autocast(device_type=emb_b_c_hw.device.type, enabled=False):
        emb_flat = emb_b_c_hw.float().reshape(b, c, hw).contiguous()  # [B, C, HW] FP32
        emb_t = emb_flat.transpose(1, 2).contiguous()                 # [B, HW, C] FP32
        for w_bk_hw in weights_list:
            k = w_bk_hw.shape[1]
            w_flat = w_bk_hw.float().reshape(b, k, hw).contiguous()   # [B, K, HW] FP32
            mass = w_flat.sum(dim=-1, keepdim=True)                   # [B, K, 1]
            has_mass = mass > eps_mass
            denom = mass.clamp_min(1e-4)
            proto = torch.bmm(w_flat, emb_t) / denom                  # [B, K, C] FP32
            proto = _safe_l2_normalize(proto, dim=-1)
            proto = torch.where(has_mass, proto, torch.zeros_like(proto)).contiguous()
            outs.append(torch.bmm(proto, emb_flat).reshape(b * k, 1, h, w))
    return tuple(outs)


def _leave_one_out_other_max_masked(
    vals_bk_hw: torch.Tensor,
    active_bk: torch.Tensor,
    sentinel: float = -2.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact `O(K)` leave-one-out max across active objects `j != k` in strict FP32.

    Returns:
        other_max: `[B, K, H, W]` FP32 (`0.0` wherever object `k` has no active competitor `j != k`)
        has_other: `[B, K, 1, 1]` bool (`True` iff at least one active `j != k` exists)
    """
    b, k, h, w = vals_bk_hw.shape
    if k <= 1:
        z = torch.zeros((b, k, h, w), dtype=torch.float32, device=vals_bk_hw.device)
        return z, torch.zeros((b, k, 1, 1), dtype=torch.bool, device=vals_bk_hw.device)

    act_b = active_bk.to(dtype=torch.bool, device=vals_bk_hw.device)
    act_long = act_b.to(dtype=torch.long)
    other_count = act_long.sum(dim=1, keepdim=True) - act_long
    has_other = (other_count > 0)[:, :, None, None]  # [B, K, 1, 1]

    vals_f = vals_bk_hw.float()
    fill = torch.full_like(vals_f, float(sentinel))
    masked = torch.where(act_b[:, :, None, None], vals_f, fill)
    top2_vals, top2_idx = torch.topk(masked, k=2, dim=1)  # [B, 2, H, W]
    k_idx = torch.arange(k, device=vals_bk_hw.device, dtype=top2_idx.dtype).view(1, k, 1, 1)
    is_top0 = top2_idx[:, 0:1] == k_idx
    raw_other = torch.where(is_top0, top2_vals[:, 1:2], top2_vals[:, 0:1])
    other_max = torch.where(has_other, raw_other, torch.zeros_like(raw_other))
    return other_max, has_other


class PS4xCompIC2MaskDecoder(PS4xS8CorrMaskDecoder):
    """Wave-25 Arch #45 Competitive Anchor-Verified `IC2` + Pre-Pass-2 Presence Gate Mask Decoder.

    Subclasses `PS4xS8CorrMaskDecoder` directly (`0` duplicate keys, `+58,614` params, `+0 B` carry state,
    original `GroupNorm` intact — ZERO `RMSNorm2D`, `0` Muon leaks, `0` Dynamo breaks, `0` silent BF16 downcasts):
      1. **Zero-`bmm` High-Res Competitor Prototype Margins (`s=4` & `s=8`) + Pre-Softmax Collision**:
         Reuses Pass-2's already-computed `sim_fg_4` and `sim_fg_8` via `O(K)` top-2 leave-one-out to extract
         `[sim_comp_4, comp_margin_4, sim_comp_8, comp_margin_8]` (`0` extra `bmm`s!) plus `coarse_comp_margin_4`
         and `overlap_4` (`p_self * p_other`).
      2. **Zero-State Permanent `t=0` Anchor & DiscMF Verification in Pass-2 (`+0 B` carry state)**:
         Upsamples the 8 already-computed `s=16` anchor & leave-one-out discriminator verification channels
         (`corr_2d[:, [0,4,5,7]]`, `disc_2d[:, [1,2,3,5]]`, masked by `has_seen_prev`) directly into `s=4` Pass-2.
      3. **Pre-Pass-2 Anchor-Verified Presence Gate (`vis_pre_mlp`) + `IC2`-Style Gated `x4` & Logit Update**:
         Predicts `p_vis_pre` from 10 FP32 anchor/discriminator/competitor/pointer scalars and applies a strictly
         non-negative monotone straight-through global absence suppression (`-comp_occ_eff * (1 - p_vis_pre)`,
         `comp_occ_eff in [0.0, 6.0]` — NEVER flips sign to amplify `absent_FP`!) alongside uncertainty-gated
         `s=4` dense feature (`x4_eff` feeding `PS4x-GN`) and logit residuals under zero-init gates (`0.00e+00`
         Step-0 warm-start from any `s8corr` checkpoint!).
    """

    supports_comp_ic2: bool = True
    supports_reentry_wakeup: bool = True
    COMP_IC2_CHANNELS: int = 15  # 4 comp_proto + 2 collision + 8 anc/disc + 1 p_vis_pre_map
    VIS_PRE_CUES: int = 10
    REENTRY_CUES: int = 12  # 4 anchor_corr + 4 prev_vis_corr + 4 disc_loo

    def __init__(
        self,
        mem_dim: int = 256,
        p8_dim: int = 256,
        p4_dim: int = 128,
        proto8_dim: int = 64,
        proto4_dim: int = 48,
        unc_dim: int = 32,
        ps4_dim: int = 32,
        s8_corr_hidden: int = 32,
        comp_hidden: int = 48,
        vis_hidden: int = 32,
        use_reentry_wakeup: bool = False,
        reentry_hidden: int = 24,
    ) -> None:
        super().__init__(
            mem_dim=mem_dim,
            p8_dim=p8_dim,
            p4_dim=p4_dim,
            proto8_dim=proto8_dim,
            proto4_dim=proto4_dim,
            unc_dim=unc_dim,
            ps4_dim=ps4_dim,
            s8_corr_hidden=s8_corr_hidden,
        )
        self.comp_hidden = int(comp_hidden)
        self.vis_hidden = int(vis_hidden)
        self.reentry_hidden = int(reentry_hidden)
        self.use_reentry_wakeup = False

        # 1. Pre-Pass-2 Anchor-Verified Presence MLP (10 -> 32 -> 1; bias +2.0 matches ~88% visible frame prior)
        vis_fc1 = nn.Linear(self.VIS_PRE_CUES, self.vis_hidden, bias=True)
        vis_fc2 = nn.Linear(self.vis_hidden, 1, bias=True)
        nn.init.constant_(vis_fc2.bias, 2.0)
        vis_fc1.weight._no_muon = True  # type: ignore[attr-defined]
        vis_fc2.weight._no_muon = True  # type: ignore[attr-defined]
        self.vis_pre_mlp = nn.Sequential(vis_fc1, nn.GELU(), vis_fc2)

        # 2. Competitive Anchor-Verified IC2 s=4 Refinement Block (GroupNorm only — ZERO RMSNorm2D)
        g_comp = _gn_groups(self.comp_hidden, max_groups=8)
        self.comp_ic2_refine_4 = FusedGNGELUSequential(
            nn.Conv2d(64 + self.COMP_IC2_CHANNELS, self.comp_hidden, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(g_comp, self.comp_hidden),
            nn.GELU(),
            nn.Conv2d(self.comp_hidden, self.comp_hidden, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(g_comp, self.comp_hidden),
            nn.GELU(),
        )
        self.comp_gate_head = nn.Conv2d(self.comp_hidden, 1, kernel_size=1, bias=True)
        self.comp_delta_head = nn.Conv2d(self.comp_hidden, 1, kernel_size=1, bias=True)
        self.comp_feat_proj = nn.Conv2d(self.comp_hidden, 64, kernel_size=1, bias=False)
        self.comp_gate_head.weight._no_muon = True   # type: ignore[attr-defined]
        self.comp_delta_head.weight._no_muon = True  # type: ignore[attr-defined]
        self.comp_feat_proj.weight._no_muon = True   # type: ignore[attr-defined]

        # 3. Zero-Init Residual Gates -> exact 0.00e+00 Step-0 warm-start from any s8corr checkpoint!
        self.comp_feat_gamma = nn.Parameter(torch.tensor(0.0))
        self.comp_feat_gamma._no_weight_decay = True  # type: ignore[attr-defined]
        self.comp_feat_gamma._no_muon = True          # type: ignore[attr-defined]
        self.comp_logit_gamma = nn.Parameter(torch.tensor(0.0))
        self.comp_logit_gamma._no_weight_decay = True  # type: ignore[attr-defined]
        self.comp_logit_gamma._no_muon = True          # type: ignore[attr-defined]
        self.comp_occ_gamma = nn.Parameter(torch.tensor(0.0))
        self.comp_occ_gamma._no_weight_decay = True    # type: ignore[attr-defined]
        self.comp_occ_gamma._no_muon = True            # type: ignore[attr-defined]

        # 4. Opt-in Wave-28 P1: Decoupled Spatial Re-Entry Wakeup + Asymmetric Suppression Relief (+364 params, +0B carry)
        self.reentry_conv: Optional[nn.Sequential] = None
        self.reentry_boost_gamma: Optional[nn.Parameter] = None
        self.reentry_relief_gamma: Optional[nn.Parameter] = None
        if bool(use_reentry_wakeup):
            self.set_reentry_wakeup(True)

    def set_reentry_wakeup(self, enabled: bool = True) -> None:
        """Enable/disable Wave-28 P1 decoupled re-entry wakeup (`+364` zero-init params when enabled, `+0B` carry)."""
        flag = bool(enabled)
        if not flag:
            self.use_reentry_wakeup = False
            return
        if self.reentry_conv is None:
            dev = self.comp_occ_gamma.device
            dt = self.comp_occ_gamma.dtype
            c1 = nn.Conv2d(self.REENTRY_CUES, self.reentry_hidden, kernel_size=1, bias=True).to(device=dev, dtype=dt)
            c2 = nn.Conv2d(self.reentry_hidden, 2, kernel_size=1, bias=True).to(device=dev, dtype=dt)
            # Wave-29 P2 Zero-Conv saddle-point fix: zero-init final projection `c2` while initializing
            # positive `reentry_{boost,relief}_gamma` -> exact `0.00e+00` Step-0 forward delta AND full
            # non-zero Step-0 gradient into `c2` (plus Step-1 gradient into `c1` and both gammas!).
            nn.init.zeros_(c2.weight)
            nn.init.zeros_(c2.bias)
            c1.weight._no_muon = True  # type: ignore[attr-defined]
            c2.weight._no_muon = True  # type: ignore[attr-defined]
            self.reentry_conv = nn.Sequential(c1, nn.GELU(), c2)
            self.reentry_boost_gamma = nn.Parameter(torch.tensor(0.5, device=dev, dtype=dt))
            self.reentry_boost_gamma._no_weight_decay = True  # type: ignore[attr-defined]
            self.reentry_boost_gamma._no_muon = True          # type: ignore[attr-defined]
            self.reentry_relief_gamma = nn.Parameter(torch.tensor(0.25, device=dev, dtype=dt))
            self.reentry_relief_gamma._no_weight_decay = True  # type: ignore[attr-defined]
            self.reentry_relief_gamma._no_muon = True          # type: ignore[attr-defined]
        self.use_reentry_wakeup = True

    @staticmethod
    def _monotone_nonneg_st(param: torch.Tensor, scale: float) -> torch.Tensor:
        """Strictly non-negative monotone straight-through gate in `[0.0, scale]` (exact `0.0` at `param <= 0.0`)."""
        raw = float(scale) * torch.tanh(param.float() / float(scale))
        st = torch.where(raw >= 0.0, raw, 0.25 * raw)
        return raw.clamp_min(0.0).detach() + (st - st.detach())

    def _compute_comp_occ_eff(self) -> torch.Tensor:
        """Strictly non-negative monotone straight-through absence suppression scale in `[0.0, 6.0]`.

        - Forward: `exact 0.0` for all `comp_occ_gamma <= 0.0` (exact `0.00e+00` Step-0 warm-start AND
          mathematically impossible to flip sign and amplify `absent_FP`!).
        - Backward: unit slope `1.0` at `theta == 0.0` (`0.25` leaky recovery at `theta < 0.0`).
        """
        return self._monotone_nonneg_st(self.comp_occ_gamma, 6.0)

    def forward(
        self,
        readout: torch.Tensor,
        f16: torch.Tensor,
        p8: torch.Tensor,
        p4: torch.Tensor,
        out_hw: Tuple[int, int],
        return_aux: bool = False,
        valid_objects: Optional[torch.Tensor] = None,
        seen_objects: Optional[torch.Tensor] = None,
        warped_prev_s8: Optional[torch.Tensor] = None,
        prev_flow_conf_s8: Optional[torch.Tensor] = None,
        return_pass1: bool = False,
        local_corr_s8: Optional[torch.Tensor] = None,
        corr_2d: Optional[torch.Tensor] = None,
        disc_2d: Optional[torch.Tensor] = None,
        prompt_ptr: Optional[torch.Tensor] = None,
        has_seen_prev: Optional[torch.Tensor] = None,
        extra_2d: Optional[torch.Tensor] = None,
        prev_vis_age: Optional[torch.Tensor] = None,
        return_reentry_aux: bool = False,
    ) -> Union[
        Tuple[torch.Tensor, Optional[torch.Tensor]],
        Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor],
        Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]],
        Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor, Optional[torch.Tensor]],
    ]:
        b, k, c16, h16, w16 = readout.shape
        bk = b * k
        split_kshared = getattr(_comp, "_conv_seq_split_kshared", None)

        # --- Pass 1: Standard s16 -> s8 (+ LocalCorrS8) -> s4 High-Res Decode (inherits S1 hoist if stacked!) ---
        r_flat = readout.reshape(bk, c16, h16, w16).contiguous()
        if split_kshared is not None:
            x = split_kshared(self.in_fuse, r_flat, f16, b=b, k=k)
        else:
            f16_exp = f16.unsqueeze(1).expand(b, k, c16, h16, w16).reshape(bk, c16, h16, w16).contiguous()
            x = self.in_fuse(torch.cat([r_flat, f16_exp], dim=1))

        h8, w8 = p8.shape[-2:]
        x = F.interpolate(x, size=(h8, w8), mode="bilinear", align_corners=False)
        if split_kshared is not None:
            x = split_kshared(self.up8_conv, x, p8, b=b, k=k)
        else:
            p8_exp = p8.unsqueeze(1).expand(b, k, p8.shape[1], h8, w8).reshape(bk, p8.shape[1], h8, w8).contiguous()
            x = self.up8_conv(torch.cat([x, p8_exp], dim=1))

        eff_warped_prev_s8 = warped_prev_s8
        eff_prev_flow_conf_s8 = prev_flow_conf_s8
        if local_corr_s8 is not None:
            if local_corr_s8.shape[-2:] != (h8, w8):
                lc_s8 = F.interpolate(
                    local_corr_s8.float(), size=(h8, w8), mode="bilinear", align_corners=False
                ).to(dtype=x.dtype)
            else:
                lc_s8 = local_corr_s8.to(dtype=x.dtype)
            x = x + self.s8_corr_gamma.to(dtype=x.dtype) * self.s8_corr_fuse(lc_s8)

            blend = torch.tanh(self.s8_corr_gamma.float().abs() * 2.0).detach()
            lc_w = lc_s8[:, 0:1].float().clamp(0.0, 1.0)
            lc_c = lc_s8[:, 3:4].float().clamp(0.0, 1.0)
            if eff_warped_prev_s8 is not None:
                eff_warped_prev_s8 = (1.0 - blend) * eff_warped_prev_s8.float() + blend * lc_w
                if eff_prev_flow_conf_s8 is not None:
                    eff_prev_flow_conf_s8 = (1.0 - blend) * eff_prev_flow_conf_s8.float() + blend * lc_c
                else:
                    eff_prev_flow_conf_s8 = lc_c

        aux8 = self.aux_head_8(x).reshape(b, k, h8, w8) if return_aux else None

        h4, w4 = p4.shape[-2:]
        x = F.interpolate(x, size=(h4, w4), mode="bilinear", align_corners=False)
        if split_kshared is not None:
            x4 = split_kshared(self.up4_conv, x, p4, b=b, k=k)
        else:
            p4_exp = p4.unsqueeze(1).expand(b, k, p4.shape[1], h4, w4).reshape(bk, p4.shape[1], h4, w4).contiguous()
            x4 = self.up4_conv(torch.cat([x, p4_exp], dim=1))
        coarse_4 = self.out_head(x4)  # [BK, 1, H4, W4]

        # --- Pass 2 Base: Multi-Object Soft-Agg + Self/BG/Ring Prototypes + Unc/Flow Refinement ---
        coarse_bk4 = coarse_4.reshape(b, k, h4, w4)
        if valid_objects is None:
            valid_obj = torch.ones((b, k), dtype=torch.bool, device=readout.device)
        else:
            valid_obj = valid_objects.to(dtype=torch.bool, device=readout.device)
        if seen_objects is None:
            seen_obj = valid_obj
        else:
            seen_obj = seen_objects.to(dtype=torch.bool, device=readout.device) & valid_obj

        agg_4 = soft_aggregate_logits(coarse_bk4.float(), valid_objects=valid_obj, seen_objects=seen_obj)
        probs_full = torch.softmax(agg_4, dim=1)
        probs_4 = probs_full[:, 1:]
        other_4 = compute_other_masks(probs_4, seen_obj)

        p_self_bk = probs_4.reshape(bk, 1, h4, w4)
        p_other_bk = other_4.reshape(bk, 1, h4, w4)
        ent_4 = 4.0 * p_self_bk * (1.0 - p_self_bk)
        norm_coarse = coarse_4.float().clamp(-8.0, 8.0) / 8.0

        e4 = _safe_l2_normalize(self.proto_proj_4(p4).float(), dim=1).contiguous()
        bg_pure_4 = (1.0 - probs_4 - other_4).clamp(0.0, 1.0)
        dilated_4 = F.max_pool2d(p_self_bk, kernel_size=5, stride=1, padding=2).reshape(b, k, h4, w4)
        ring_bg_4 = (dilated_4 - probs_4).clamp(0.0, 1.0) * (1.0 - other_4).clamp(0.0, 1.0)

        sim_fg_4, sim_bg_4, sim_ring_4 = _masked_proto_cosine_multi_fp32(e4, (probs_4, bg_pure_4, ring_bg_4))
        margin_4 = sim_fg_4 - sim_ring_4

        e8 = _safe_l2_normalize(self.proto_proj_8(p8).float(), dim=1).contiguous()
        probs_8 = F.interpolate(p_self_bk, size=(h8, w8), mode="area").reshape(b, k, h8, w8)
        other_8 = F.interpolate(p_other_bk, size=(h8, w8), mode="area").reshape(b, k, h8, w8)
        bg_pure_8 = (1.0 - probs_8 - other_8).clamp(0.0, 1.0)

        sim_fg_8_raw, sim_bg_8_raw = _masked_proto_cosine_multi_fp32(e8, (probs_8, bg_pure_8))
        sim_fg_8 = F.interpolate(sim_fg_8_raw, size=(h4, w4), mode="bilinear", align_corners=False)
        sim_bg_8 = F.interpolate(sim_bg_8_raw, size=(h4, w4), mode="bilinear", align_corners=False)
        margin_8 = sim_fg_8 - sim_bg_8

        proto_edge = torch.cat(
            [
                sim_fg_8,
                sim_bg_8,
                margin_8,
                sim_fg_4,
                sim_bg_4,
                sim_ring_4,
                margin_4,
                p_self_bk,
                p_other_bk,
                ent_4,
                norm_coarse,
            ],
            dim=1,
        ).to(dtype=x4.dtype)

        ref_feat = self.refiner_4(torch.cat([x4, proto_edge], dim=1))
        base_delta_4 = self.refine_head(ref_feat)

        top2_vals = torch.topk(probs_full, k=2, dim=1).values
        u_margin_b = (1.0 - (top2_vals[:, 0:1] - top2_vals[:, 1:2])).clamp(0.0, 1.0)
        u_margin_bk = u_margin_b.unsqueeze(1).expand(b, k, 1, h4, w4).reshape(bk, 1, h4, w4).contiguous()
        grad_p_bk = _spatial_grad_mag(p_self_bk)

        seen_bk = seen_obj.float().reshape(bk, 1, 1, 1)
        if eff_warped_prev_s8 is not None:
            warped_prev_4 = (
                F.interpolate(eff_warped_prev_s8.float(), size=(h4, w4), mode="bilinear", align_corners=False).clamp(0.0, 1.0)
                * seen_bk
            )
            if eff_prev_flow_conf_s8 is not None:
                flow_conf_4 = (
                    F.interpolate(eff_prev_flow_conf_s8.float(), size=(h4, w4), mode="bilinear", align_corners=False).clamp(0.0, 1.0)
                    * seen_bk
                )
            else:
                flow_conf_4 = torch.ones_like(warped_prev_4) * seen_bk
            warped_diff_4 = (warped_prev_4 - p_self_bk) * flow_conf_4
        else:
            warped_prev_4 = torch.zeros_like(p_self_bk)
            flow_conf_4 = torch.zeros_like(p_self_bk)
            warped_diff_4 = torch.zeros_like(p_self_bk)

        unc_flow_in = torch.cat(
            [u_margin_bk, grad_p_bk, warped_prev_4, warped_diff_4, flow_conf_4],
            dim=1,
        ).to(dtype=x4.dtype)
        u_feat = self.unc_refiner_4(torch.cat([x4, unc_flow_in], dim=1))
        u_gate = (0.5 + u_margin_bk.to(dtype=x4.dtype)) * torch.sigmoid(self.unc_gate_head(u_feat))
        u_delta_4 = u_gate * self.unc_delta_head(u_feat)

        # --- Arch #45 CompIC2: Zero-bmm Competitor Prototypes + Anchor/Disc Verification + Presence Gate ---
        if has_seen_prev is None:
            seen_prev = torch.zeros((b, k), dtype=torch.bool, device=readout.device)
        else:
            seen_prev = has_seen_prev.to(dtype=torch.bool, device=readout.device) & seen_obj
        seen_prev_bk = seen_prev.float().reshape(bk, 1, 1, 1)
        seen_prev_2d = seen_prev.float().reshape(bk, 1)
        seen_2d = seen_obj.float().reshape(bk, 1)

        with torch.amp.autocast(device_type=readout.device.type, enabled=False):
            # A. Exact O(K) leave-one-out competitor FG prototype similarity & margin at s=4 and s=8 (0 extra bmm!)
            seen_4d = seen_obj[:, :, None, None]
            has_mass_4 = (probs_4.float().sum(dim=(-2, -1)) > 1e-3) & seen_obj
            sim_fg_4_bk = sim_fg_4.reshape(b, k, h4, w4)
            sim_comp_4_bk, has_other_4 = _leave_one_out_other_max_masked(sim_fg_4_bk, has_mass_4, sentinel=-2.0)
            sim_comp_4 = torch.where(
                has_other_4 & seen_4d, sim_comp_4_bk, torch.zeros_like(sim_comp_4_bk)
            ).reshape(bk, 1, h4, w4)
            comp_margin_4 = torch.where(
                has_other_4 & has_mass_4[:, :, None, None],
                (sim_fg_4_bk - sim_comp_4_bk).clamp(-2.0, 2.0),
                torch.zeros_like(sim_comp_4_bk),
            ).reshape(bk, 1, h4, w4)

            has_mass_8 = (probs_8.float().sum(dim=(-2, -1)) > 1e-3) & seen_obj
            sim_fg_8_bk = sim_fg_8_raw.reshape(b, k, h8, w8)
            sim_comp_8_bk, has_other_8 = _leave_one_out_other_max_masked(sim_fg_8_bk, has_mass_8, sentinel=-2.0)
            sim_comp_8_raw = torch.where(
                has_other_8 & seen_4d, sim_comp_8_bk, torch.zeros_like(sim_comp_8_bk)
            ).reshape(bk, 1, h8, w8)
            comp_margin_8_raw = torch.where(
                has_other_8 & has_mass_8[:, :, None, None],
                (sim_fg_8_bk - sim_comp_8_bk).clamp(-2.0, 2.0),
                torch.zeros_like(sim_comp_8_bk),
            ).reshape(bk, 1, h8, w8)
            comp_s8_up = F.interpolate(
                torch.cat([sim_comp_8_raw, comp_margin_8_raw], dim=1),
                size=(h4, w4),
                mode="bilinear",
                align_corners=False,
            )
            sim_comp_8 = comp_s8_up[:, 0:1]
            comp_margin_8 = comp_s8_up[:, 1:2]

            # Pre-softmax coarse collision margin (clamped [-8, 8] with sentinel -16 so valid logits always win)
            coarse_clamped = coarse_bk4.float().clamp(-8.0, 8.0)
            other_coarse_4, has_other_c = _leave_one_out_other_max_masked(coarse_clamped, seen_obj, sentinel=-16.0)
            coarse_comp_margin_4 = torch.where(
                has_other_c & seen_4d,
                torch.tanh((coarse_clamped - other_coarse_4) * 0.25),
                torch.zeros_like(coarse_clamped),
            ).reshape(bk, 1, h4, w4)
            overlap_4 = (p_self_bk.float() * p_other_bk.float()).clamp(0.0, 1.0) * seen_bk

            # B. Zero-State Permanent t=0 Anchor & DiscMF Verification at s=16 -> upsample to s=4 (+0 B state!)
            if corr_2d is not None:
                c_f = corr_2d.float()
                if c_f.shape[-2:] != (h16, w16):
                    c_f = F.interpolate(c_f, size=(h16, w16), mode="bilinear", align_corners=False)
                # [p_warp_a_area (0), margin_a (4), s_fg_a (5), p_dust_a (7)]
                anc_corr_4 = torch.cat([c_f[:, 0:1], c_f[:, 4:6], c_f[:, 7:8]], dim=1) * seen_prev_bk
            else:
                anc_corr_4 = torch.zeros((bk, 4, h16, w16), device=readout.device, dtype=torch.float32)

            if disc_2d is not None:
                d_f = disc_2d.float()
                if d_f.shape[-2:] != (h16, w16):
                    d_f = F.interpolate(d_f, size=(h16, w16), mode="bilinear", align_corners=False)
                # [s_anc_tanh (1), m_cur_tanh (2), m_anc_tanh (3), agree (5)]
                anc_disc_4 = torch.cat([d_f[:, 1:4], d_f[:, 5:6]], dim=1) * seen_prev_bk
            else:
                anc_disc_4 = torch.zeros((bk, 4, h16, w16), device=readout.device, dtype=torch.float32)

            anc_s16 = torch.cat([anc_corr_4, anc_disc_4], dim=1)  # [BK, 8, H16, W16] FP32
            anc_s4 = F.interpolate(anc_s16, size=(h4, w4), mode="bilinear", align_corners=False)

            # C. Pre-Pass-2 Anchor-Verified Presence Cues (10 FP32 scalars pooled inside Pass-1 mask)
            p1_s16 = F.interpolate(p_self_bk.float(), size=(h16, w16), mode="area").clamp(0.0, 1.0)
            n16 = h16 * w16
            w16 = p1_s16.reshape(bk, n16)
            mass16 = w16.sum(dim=-1, keepdim=True)
            has_m16 = (mass16 > 1e-3).float()
            w16_norm = w16 / mass16.clamp_min(1e-3)

            max_p1 = p_self_bk.float().amax(dim=(-2, -1))                      # [BK, 1]
            log_area1 = torch.log1p(mass16) / 6.0                              # [BK, 1]
            anc_margin_p1 = (anc_s16[:, 1].reshape(bk, n16) * w16_norm).sum(dim=-1, keepdim=True) * has_m16
            anc_fg_p1 = (anc_s16[:, 2].reshape(bk, n16) * w16_norm).sum(dim=-1, keepdim=True) * has_m16
            anc_dust_p1 = (anc_s16[:, 3].reshape(bk, n16) * w16_norm).sum(dim=-1, keepdim=True) * has_m16
            disc_s_anc_p1 = (anc_s16[:, 4].reshape(bk, n16) * w16_norm).sum(dim=-1, keepdim=True) * has_m16
            disc_m_anc_p1 = (anc_s16[:, 6].reshape(bk, n16) * w16_norm).sum(dim=-1, keepdim=True) * has_m16
            disc_agree_p1 = (anc_s16[:, 7].reshape(bk, n16) * w16_norm).sum(dim=-1, keepdim=True) * has_m16

            w4_flat = p_self_bk.float().reshape(bk, h4 * w4)
            mass4 = w4_flat.sum(dim=-1, keepdim=True)
            has_m4 = (mass4 > 1e-3).float()
            w4_norm = w4_flat / mass4.clamp_min(1e-3)
            comp_margin_p1 = (comp_margin_4.reshape(bk, h4 * w4) * w4_norm).sum(dim=-1, keepdim=True) * has_m4

            if prompt_ptr is not None:
                r_tok_fp32 = r_flat.float().reshape(bk, c16, n16).transpose(1, 2).contiguous()  # [BK, N16, D]
                fg_vec = torch.bmm(w16_norm.unsqueeze(1).contiguous(), r_tok_fp32).squeeze(1)   # [BK, D] FP32
                fg_norm = _safe_l2_normalize(fg_vec, dim=-1)
                ptr_norm = _safe_l2_normalize(prompt_ptr.float().reshape(bk, c16), dim=-1)
                ptr_cos_pre = (fg_norm * ptr_norm).sum(dim=-1, keepdim=True) * has_m16 * seen_prev_2d
            else:
                ptr_cos_pre = torch.zeros((bk, 1), device=readout.device, dtype=torch.float32)

            vis_cues_fp32 = (
                torch.cat(
                    [
                        max_p1,
                        log_area1,
                        anc_fg_p1,
                        anc_margin_p1,
                        anc_dust_p1,
                        disc_s_anc_p1,
                        disc_m_anc_p1,
                        disc_agree_p1,
                        comp_margin_p1,
                        ptr_cos_pre,
                    ],
                    dim=-1,
                )
                * seen_2d
            )

        # Compute vis_pre_logit in x4.dtype (bf16 under autocast -> 0 silent FP32->BF16 downcasts!) then cast FP32
        vis_pre_logit = self.vis_pre_mlp(vis_cues_fp32.to(dtype=x4.dtype)).float()  # [BK, 1]
        # Prompt frame (`seen_prev == False`): p_vis_pre == 1.0 (never suppresses prompted objects!)
        p_vis_pre = torch.where(seen_prev_2d > 0.5, torch.sigmoid(vis_pre_logit), torch.ones_like(vis_pre_logit))
        p_vis_pre_map = (p_vis_pre * seen_2d).view(bk, 1, 1, 1).expand(bk, 1, h4, w4)

        comp_ic2_in = torch.cat(
            [
                sim_comp_4,
                comp_margin_4,
                sim_comp_8,
                comp_margin_8,
                coarse_comp_margin_4,
                overlap_4,
                anc_s4,
                p_vis_pre_map,
            ],
            dim=1,
        ).to(dtype=x4.dtype)

        comp_feat = self.comp_ic2_refine_4(torch.cat([x4, comp_ic2_in], dim=1))
        c_gate = (0.25 + 0.75 * u_margin_bk.to(dtype=x4.dtype)) * torch.sigmoid(self.comp_gate_head(comp_feat))
        seen_x4 = seen_bk.to(dtype=x4.dtype)

        # IC2-style uncertainty-gated dense s=4 feature update (feeds PS4x-GN directly with 0 channel mismatch!)
        x4_eff = x4 + self.comp_feat_gamma.to(dtype=x4.dtype) * (c_gate * self.comp_feat_proj(comp_feat) * seen_x4)
        comp_delta_4 = c_gate * self.comp_delta_head(comp_feat) * seen_x4

        # Strictly non-negative monotone absence suppression (`comp_occ_eff >= 0.0` ALWAYS!)
        comp_occ_eff = self._compute_comp_occ_eff()

        # Opt-in Wave-28/29 Decoupled Spatial Re-Entry Wakeup + Asymmetric Suppression Relief
        # Strictly `0.0` when `prev_vis_age == 0` (continuous tracking) or `~seen_prev` (prompt frame)
        # and exact `0.00e+00` at Step 0 (`c2 == 0 -> re_raw == 0 -> _monotone_nonneg_st(0) == 0.0`).
        reentry_boost_4: Optional[torch.Tensor] = None
        reentry_zero_term: Optional[torch.Tensor] = None
        reentry_logits_16: Optional[torch.Tensor] = None
        if (
            self.use_reentry_wakeup
            and self.reentry_conv is not None
            and self.reentry_boost_gamma is not None
            and self.reentry_relief_gamma is not None
        ):
            h16_sz, w16_sz = readout.shape[-2], readout.shape[-1]
            with torch.amp.autocast(device_type=readout.device.type, enabled=False):
                if corr_2d is not None:
                    anc_re_4 = (
                        torch.cat(
                            [anc_corr_4[:, 0:3], (1.0 - anc_corr_4[:, 3:4]).clamp(0.0, 1.0)],
                            dim=1,
                        )
                        * seen_prev_bk
                    )
                else:
                    anc_re_4 = torch.zeros((bk, 4, h16_sz, w16_sz), device=readout.device, dtype=torch.float32)

                if extra_2d is not None:
                    e_f = extra_2d.float()
                    if e_f.shape[-2:] != (h16_sz, w16_sz):
                        e_f = F.interpolate(e_f, size=(h16_sz, w16_sz), mode="bilinear", align_corners=False)
                    # Branch C occlusion-frozen `t_prev_vis`: [p_warp_v_area (0), margin_v (4), s_fg_v (5), 1 - p_dust_v (7)]
                    vis_re_4 = (
                        torch.cat(
                            [e_f[:, 0:1], e_f[:, 4:6], (1.0 - e_f[:, 7:8]).clamp(0.0, 1.0)],
                            dim=1,
                        )
                        * seen_prev_bk
                    )
                else:
                    vis_re_4 = torch.zeros((bk, 4, h16_sz, w16_sz), device=readout.device, dtype=torch.float32)

                re_in_16 = torch.cat([anc_re_4, vis_re_4, anc_disc_4], dim=1)  # [BK, 12, H16, W16] FP32

            # Compute 1x1 conv in x4.dtype (bf16 under autocast -> 0 silent FP32->BF16 downcasts!) then cast FP32
            re_raw = self.reentry_conv(re_in_16.to(dtype=x4.dtype)).float()  # [BK, 2, H16, W16]
            if return_reentry_aux:
                reentry_logits_16 = re_raw[:, 0].reshape(b, k, h16_sz, w16_sz)
            with torch.amp.autocast(device_type=readout.device.type, enabled=False):
                # Wave-29 P2: monotone non-negative ST activation centered at 0.0:
                # - Exact `0.0` at `re_raw <= 0.0` (exact Step-0 identity AND zero absent-frame FP boost!)
                # - Unit backward slope `1.0` at `re_raw == 0.0` -> immediate Step-0 grad into `c2`!
                re_ev_16 = self._monotone_nonneg_st(re_raw[:, 0:1], 2.0) * seen_prev_bk
                re_relief_16 = (
                    0.5 * re_ev_16 + self._monotone_nonneg_st(re_raw[:, 1:2], 1.0)
                ).clamp_max(1.0) * seen_prev_bk
                k_peak = min(4, n16)
                re_peak_ev = torch.topk(re_relief_16.reshape(bk, n16), k=k_peak, dim=-1).values.mean(
                    dim=-1, keepdim=True
                )  # [BK, 1] coherent cluster evidence

                if prev_vis_age is not None:
                    age_bk = prev_vis_age.to(device=readout.device, dtype=torch.float32).reshape(bk, 1, 1, 1).clamp_min(0.0)
                    is_reentry_bk = (age_bk >= 0.5).float() * seen_prev_bk
                    age_gate = (0.5 + 0.5 * (1.0 - torch.exp(-age_bk / 4.0))) * is_reentry_bk
                else:
                    age_gate = torch.zeros((bk, 1, 1, 1), device=readout.device, dtype=torch.float32)

                reentry_relief_eff = self._monotone_nonneg_st(self.reentry_relief_gamma, 1.0)
                reentry_boost_eff = self._monotone_nonneg_st(self.reentry_boost_gamma, 4.0)

                # All three factors are in [0, 1], so `1 - product <= 1.0` identically; `.clamp_min(0.0)`
                # (NOT `.clamp(0.0, 1.0)`) avoids zeroing PyTorch `clamp_backward` at Step-0 boundary `1.0`!
                occ_relief = (
                    1.0 - reentry_relief_eff * age_gate * re_peak_ev.view(bk, 1, 1, 1)
                ).clamp_min(0.0)
                occ_suppress_4 = -(comp_occ_eff * (1.0 - p_vis_pre.view(bk, 1, 1, 1)) * occ_relief * seen_prev_bk)

                re_ev_4 = F.interpolate(
                    re_ev_16, size=(h4, w4), mode="bilinear", align_corners=False
                )
                reentry_boost_4 = (
                    reentry_boost_eff
                    * age_gate
                    * re_ev_4
                    * (1.0 - p_self_bk.float()).clamp(0.0, 1.0)
                    * seen_prev_bk
                )
                reentry_zero_term = re_raw.sum() + reentry_boost_eff.sum() + reentry_relief_eff.sum()
        else:
            occ_suppress_4 = -(comp_occ_eff * (1.0 - p_vis_pre.view(bk, 1, 1, 1)) * seen_prev_bk)

        logits_4 = (
            coarse_4
            + self.refine_gamma.to(dtype=coarse_4.dtype) * base_delta_4
            + self.unc_refine_gamma.to(dtype=coarse_4.dtype) * u_delta_4
            + self.comp_logit_gamma.to(dtype=coarse_4.dtype) * comp_delta_4.to(dtype=coarse_4.dtype)
            + occ_suppress_4.to(dtype=coarse_4.dtype)
        )
        if reentry_boost_4 is not None:
            logits_4 = logits_4 + reentry_boost_4.to(dtype=coarse_4.dtype)
        if torch.is_grad_enabled():
            # Guarantee 0 unused DDP parameters even on 1-frame / all-prompt / K=1 / age==0 clips (exact +0.0 numerical effect)
            zero_anchor = 0.0 * (vis_pre_logit.sum() + comp_occ_eff.sum())
            if reentry_zero_term is not None:
                zero_anchor = zero_anchor + 0.0 * reentry_zero_term
            logits_4 = logits_4 + zero_anchor.to(dtype=logits_4.dtype)

        logits_full_base = F.interpolate(logits_4, size=out_hw, mode="bilinear", align_corners=False)

        norm_l4 = (logits_4.float().clamp(-8.0, 8.0) / 8.0).to(dtype=x4_eff.dtype)
        grad_l4 = _spatial_grad_mag(torch.sigmoid(logits_4.float())).to(dtype=x4_eff.dtype)
        ps4_feat = self.ps4_proj(torch.cat([x4_eff, u_feat, norm_l4, grad_l4], dim=1))
        ps4_sub = F.pixel_shuffle(self.ps4_subpix(ps4_feat), upscale_factor=4)
        ps4_gate = torch.sigmoid(F.pixel_shuffle(self.ps4_edge_gate(ps4_feat), upscale_factor=4))
        delta_ps4 = (ps4_gate * ps4_sub).to(dtype=logits_full_base.dtype)
        if delta_ps4.shape[-2:] != out_hw:
            if delta_ps4.shape[-2] >= out_hw[0] and delta_ps4.shape[-1] >= out_hw[1]:
                delta_ps4 = delta_ps4[..., : out_hw[0], : out_hw[1]]
            else:
                delta_ps4 = F.interpolate(delta_ps4, size=out_hw, mode="bilinear", align_corners=False)

        logits_full = (
            logits_full_base + self.ps4_gamma.to(dtype=logits_full_base.dtype) * delta_ps4
        ).reshape(b, k, out_hw[0], out_hw[1])

        if return_pass1:
            if return_reentry_aux:
                return logits_full, aux8, coarse_bk4, reentry_logits_16
            return logits_full, aux8, coarse_bk4
        if return_reentry_aux:
            return logits_full, aux8, reentry_logits_16
        return logits_full, aux8


__all__ = [
    "PS4xCompIC2MaskDecoder",
]
