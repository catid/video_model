"""Attention Latent Feedback (ALF, arXiv:2611.31154) for Walnut-Aligned 128M `CorrHyena4DV3` (SlimB+IC2).

Faithfully implements `arXiv:2611.31154` (and its official reference `xjxyys/ALF` `StdResTransformer`)
for causal frame-to-frame latent feedback in streaming / chunked Video Object Segmentation:
  - Path 1 (Input Injection, Eq. 3.4 & §A.2):
      `x_{t,1} = e_t + 1[t > 0] * c_E * RMSNorm(z_{t-1}) @ W_E`
      (`RMSNorm` parameter-free, `W_E` zero-initialized `[D, D]`, `c_E = kappa / D`, AdamW `wd = 0.0`)
  - Path 2 (Per-Sublayer Feedback, Eq. 3.1, 3.5, 3.6 & §6.2):
      For each sublayer `j in {0..2L-1}` (`2b` = Mixer, `2b+1` = MLP):
        - Per-source residual low-rank map (applied once per pass on `t = 0..T-2`):
            `M_s(v) = v + (v @ D_s) @ U_s` (`U_s = 0` init, rank `r = 64`)
        - Eligible sources `s in [j, s_end)` (`s_end = 2L` for `"whole"`, `min(j + win, 2L)` for `"win4"`)
        - Tied-KV depth softmax `beta_{t, s->j} = softmax_s(u_j . RMSNorm(M_s v_{t-1, s}) / sqrt(D))`
          (or uniform mean for §6.2 Fixed nearest-4)
        - Stream-scale matching `c_{t,j} = sqrt((||x_{t,j}||^2 + D*eps) / (||n_{t,j}||^2 + D*eps))`
        - Local mixing `h_{t,j} = (1 - rho_j) x_{t,j} + (rho_j * c_{t,j}) n_{t,j}`,
          with `rho_j = sigmoid(a_j) * 1[t > 0]`, `a_j = log(p / (1 - p))`, `p = 0.01`.
          The residual accumulator `x_{t,j+1} = x_{t,j} + Sublayer_j(RMSNorm_j(h_{t,j}))` stays untouched!
  - Two-pass Jacobi parallel training (Eq. 3.7–3.8):
      - Pre-trunk (`stem + patch_embed + corr_enc + anchor_cv_in + adj_corr_in`) runs ONCE and is shared!
      - Pass 1 runs the plain trunk (feedback disabled), producing `slots^{(1)}`, `z_top^{(1)}`, and optional `out^{(1)}`.
      - Pass 2 shifts `(slots^{(1)}, z_top^{(1)})` by `t -> t - 1` (strictly masked at `t = 0`) and runs the trunk
        with ALF enabled, producing `out^{(2)}`.
      - Loss: `w1 * L^{(1)} + w2 * L^{(2)}` (full backprop through Pass 1 by default; optional `pass1_detach=True`).
  - Single-pass causal streaming equivalence:
      When `causal_temporal=True`, running `K = T` Jacobi passes matches exact frame-by-frame single-pass
      streaming inference (caching previous frame's `2L` sublayer outputs + `z_{t-1}`) to numerical precision!

Zero edits to `b300_400m_scratch/` or `hyena_attn_128m/`. Mounts cleanly onto `CorrHyena4DV3` via
`patch_corrgdn2_with_alf(model, alf_cfg)`, preserving `NVFP4 MLP`, `NVFP4 QKV`, `MXFP8 Linear`,
`cuDNN FP8 SDPA`, `Gluon GDN2`, `sm103_loss_corr_pack`, `partition_vos_model` (all ALF leaves route to AdamW,
never NorMuon!), `HexaPowerEMASWA`, and `DualVal`/`Eval-v3`/`T=16` evaluators.
"""

from __future__ import annotations

import math
import types
from dataclasses import asdict, dataclass
from typing import Any, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

from .alf_triton_sm103 import (
    _ref_alf_mix_rmsnorm,
    _ref_slot_scores,
    fused_alf_mix_rmsnorm_sm103,
    fused_alf_slot_scores_sm103,
)

SLIMB_IC2_128M_BASE_PRESET = "corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_slimb_hprefp8_ic2_2048_l8"
ALF_EPS = 1e-6


@dataclass
class ALFConfig:
    """Configuration for Attention Latent Feedback (`arXiv:2611.31154`)."""

    mode: Literal[
        "none",
        "alf_full",
        "alf_win4",
        "alf_win4_attn",
        "alf_sublayer_only",
        "alf_inject_only",
    ] = "alf_full"
    proj_rank: int = 64
    init_share: float = 0.01
    embed_inject_kappa: float = 7.68  # §A.2: c_E = kappa / D (7.68 / 1024 = 0.0075)
    embed_inject_scale: float | None = None  # optional explicit override for c_E
    train_passes: int = 2
    eval_passes: int = 2
    pass1_detach: bool = False  # False = exact paper full BPTT through Pass 1
    pass1_loss_weight: float = 0.5
    pass2_loss_weight: float = 0.5
    win_size: int = 4  # §6.2 fixed nearest-4 window
    use_triton: bool = True
    alf_lr_scale: float = 1.0  # optional multiplier on AdamW aux_lr for ALF params
    active: bool = True  # runtime toggle (False => exact 1-pass plain backbone for late-branching!)

    def use_sublayer_feedback(self) -> bool:
        return self.mode in ("alf_full", "alf_win4", "alf_win4_attn", "alf_sublayer_only")

    def use_embed_inject(self) -> bool:
        return self.mode in ("alf_full", "alf_win4", "alf_win4_attn", "alf_inject_only")

    def use_depth_softmax(self) -> bool:
        return self.mode in ("alf_full", "alf_win4_attn", "alf_sublayer_only")

    def window_for_sublayer(self, j: int, n_slots: int) -> int:
        if self.mode in ("alf_win4", "alf_win4_attn"):
            return min(n_slots, j + int(self.win_size))
        return n_slots

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class AttentionLatentFeedback(nn.Module):
    """Parameter container and fused compute primitives for Attention Latent Feedback (`arXiv:2611.31154`).

    All parameters live in FP32 master precision and are tagged with `_no_muon=True` (and `_no_weight_decay=True`
    on `frontier_logit`, `frontier_query`, `embed_inject_proj`) so `partition_vos_model` routes 100% of them
    strictly to AdamW (never NorMuon/OKLS, which would freeze zero-initialized matrices!).
    """

    def __init__(self, d_model: int, n_layers: int, cfg: ALFConfig) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.n_layers = int(n_layers)
        self.n_slots = 2 * self.n_layers
        self.cfg = cfg
        self.active: bool = bool(cfg.active) and (cfg.mode != "none")
        self.eps_d: float = float(self.d_model) * ALF_EPS
        self.embed_inject_scale: float = (
            float(cfg.embed_inject_scale)
            if cfg.embed_inject_scale is not None
            else (float(cfg.embed_inject_kappa) / float(self.d_model))
        )

        # Sublayer feedback parameters (Path 2)
        if cfg.use_sublayer_feedback():
            p = float(cfg.init_share)
            if not (0.0 < p < 1.0):
                raise ValueError(f"ALF init_share must be in (0, 1), got {p}")
            init_logit = math.log(p / (1.0 - p))
            self.frontier_logit: nn.Parameter | None = nn.Parameter(
                torch.full((self.n_slots,), init_logit, dtype=torch.float32)
            )
            if cfg.use_depth_softmax():
                self.frontier_query: nn.Parameter | None = nn.Parameter(
                    torch.zeros((self.n_slots, self.d_model), dtype=torch.float32)
                )
            else:
                self.register_parameter("frontier_query", None)

            r = int(cfg.proj_rank)
            if r > 0:
                down_std = 0.5 / math.sqrt(float(self.d_model))
                self.frontier_proj_down: nn.Parameter | None = nn.Parameter(
                    torch.randn((self.n_slots, self.d_model, r), dtype=torch.float32) * down_std
                )
                self.frontier_proj_up: nn.Parameter | None = nn.Parameter(
                    torch.zeros((self.n_slots, r, self.d_model), dtype=torch.float32)
                )
            else:
                self.register_parameter("frontier_proj_down", None)
                self.register_parameter("frontier_proj_up", None)
        else:
            self.register_parameter("frontier_logit", None)
            self.register_parameter("frontier_query", None)
            self.register_parameter("frontier_proj_down", None)
            self.register_parameter("frontier_proj_up", None)

        # Input injection parameter (Path 1, §A.2: bias-free zero-init D x D, Adam wd=0)
        if cfg.use_embed_inject():
            self.embed_inject_proj: nn.Parameter | None = nn.Parameter(
                torch.zeros((self.d_model, self.d_model), dtype=torch.float32)
            )
        else:
            self.register_parameter("embed_inject_proj", None)

        self._retag_params()

    def _retag_params(self) -> None:
        lr_s = float(self.cfg.alf_lr_scale)
        for p in (self.frontier_logit, self.frontier_query, self.embed_inject_proj):
            if p is not None:
                p._no_weight_decay = True  # type: ignore[attr-defined]
                p._no_muon = True  # type: ignore[attr-defined]
                if lr_s != 1.0:
                    p._lr_scale = lr_s  # type: ignore[attr-defined]
        for p in (self.frontier_proj_down, self.frontier_proj_up):
            if p is not None:
                p._no_muon = True  # type: ignore[attr-defined]
                if lr_s != 1.0:
                    p._lr_scale = lr_s  # type: ignore[attr-defined]

    def _apply(self, fn: Any) -> "AttentionLatentFeedback":
        res = super()._apply(fn)
        self._retag_params()
        return res

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def prepare_feedback_inputs(
        self,
        slots: list[torch.Tensor],  # 2L tensors of [B, T, N, D]
        z_top: torch.Tensor,        # [B, T, N, D] pre-norm_f final residual stream
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        """Build shifted (`t = 0..T-2` -> feeds `t = 1..T-1`) mapped source bank, depth scores, and input delta.

        Returns `(pv, ps, dx_embed)`:
          - `pv`: `[2L, M_prev, D]` (compute dtype) or `None` if sublayer feedback disabled / `T <= 1`
          - `ps`: `[2L, M_prev, 2L]` (FP32) or `None` if uniform window / sublayer feedback disabled / `T <= 1`
          - `dx_embed`: `[B, T-1, N, D]` (compute dtype) or `None` if embed_inject disabled / `T <= 1`
        """
        B, T, N, D = z_top.shape
        if T <= 1:
            return None, None, None
        dtype = z_top.dtype
        M_prev = B * (T - 1) * N
        detach = bool(self.cfg.pass1_detach)

        # Path 1: Input injection `c_E * RMSNorm(z_{t-1}) @ W_E` for frames `t = 1..T-1`
        dx_embed: torch.Tensor | None = None
        if self.embed_inject_proj is not None:
            z_prev = z_top[:, :-1]  # [B, T-1, N, D]
            if detach:
                z_prev = z_prev.detach()
            z32 = z_prev.float()
            z_norm = (z32 * torch.rsqrt((z32 * z32).mean(dim=-1, keepdim=True) + ALF_EPS)).to(dtype)
            w_e = self.embed_inject_proj.to(dtype)
            u = torch.matmul(z_norm.reshape(M_prev, D), w_e).view(B, T - 1, N, D)
            dx_embed = (u.float() * self.embed_inject_scale).to(dtype)

        # Path 2: Per-sublayer feedback source bank `M_s(v_{t-1, s})` and scores `ps`
        pv: torch.Tensor | None = None
        ps: torch.Tensor | None = None
        if self.frontier_logit is not None:
            # Stack only `t = 0..T-2` (skipping `t = T-1` which has no consumer in [0..T-1], saving 1/T compute!)
            prev_list = [
                (s[:, :-1].detach() if detach else s[:, :-1]).reshape(M_prev, D)
                for s in slots
            ]
            pv = torch.stack(prev_list, dim=0).contiguous()  # [2L, M_prev, D]
            if self.frontier_proj_down is not None and self.frontier_proj_up is not None:
                # 2 batched Tensor Core GEMMs across all 2L slots at once!
                d_w = self.frontier_proj_down.to(dtype)  # [2L, D, r]
                u_w = self.frontier_proj_up.to(dtype)    # [2L, r, D]
                z_low = torch.bmm(pv, d_w)               # [2L, M_prev, r]
                pv = pv + torch.bmm(z_low, u_w)          # [2L, M_prev, D]
            if self.frontier_query is not None:
                if self.cfg.use_triton and pv.is_cuda:
                    ps = fused_alf_slot_scores_sm103(pv, self.frontier_query, self.eps_d)
                else:
                    ps = _ref_slot_scores(pv, self.frontier_query, self.eps_d)

        return pv, ps, dx_embed

    def prepare_single_frame_state(
        self,
        slots_t: list[torch.Tensor],  # 2L tensors of [B, 1, N, D] from frame t-1
        z_top_t: torch.Tensor,        # [B, 1, N, D] from frame t-1
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        """Prepare cached single-frame ALF feedback state from frame `t-1` for single-pass streaming decoding."""
        B, _one, N, D = z_top_t.shape
        dtype = z_top_t.dtype
        M_prev = B * N

        dx_embed: torch.Tensor | None = None
        if self.embed_inject_proj is not None:
            z32 = z_top_t.float()
            z_norm = (z32 * torch.rsqrt((z32 * z32).mean(dim=-1, keepdim=True) + ALF_EPS)).to(dtype)
            u = torch.matmul(z_norm.reshape(M_prev, D), self.embed_inject_proj.to(dtype)).view(B, 1, N, D)
            dx_embed = (u.float() * self.embed_inject_scale).to(dtype)

        pv: torch.Tensor | None = None
        ps: torch.Tensor | None = None
        if self.frontier_logit is not None:
            pv = torch.stack([s.reshape(M_prev, D) for s in slots_t], dim=0).contiguous()
            if self.frontier_proj_down is not None and self.frontier_proj_up is not None:
                z_low = torch.bmm(pv, self.frontier_proj_down.to(dtype))
                pv = pv + torch.bmm(z_low, self.frontier_proj_up.to(dtype))
            if self.frontier_query is not None:
                if self.cfg.use_triton and pv.is_cuda:
                    ps = fused_alf_slot_scores_sm103(pv, self.frontier_query, self.eps_d)
                else:
                    ps = _ref_slot_scores(pv, self.frontier_query, self.eps_d)
        return pv, ps, dx_embed

    def mix_sublayer(
        self,
        j: int,
        x: torch.Tensor,                      # [B, T, N, D]
        pv: torch.Tensor | None,              # [2L, M_prev, D]
        ps: torch.Tensor | None,              # [2L, M_prev, 2L] or None
        *,
        norm_weight: torch.Tensor | None = None,
        norm_eps: float = 1e-6,
    ) -> torch.Tensor:
        """Apply ALF sublayer mixing (+ optional consumer Pre-RMSNorm) for sublayer `j`."""
        if pv is None or self.frontier_logit is None or x.shape[1] <= 1:
            if norm_weight is not None:
                x32 = x.float()
                return (x32 * torch.rsqrt((x32 * x32).mean(dim=-1, keepdim=True) + float(norm_eps)) * norm_weight.float()).to(x.dtype)
            return x
        s_end = self.cfg.window_for_sublayer(j, self.n_slots)
        pv_slice = pv[j:s_end]
        ps_col = ps[j:s_end, :, j] if ps is not None else None
        return fused_alf_mix_rmsnorm_sm103(
            x,
            pv_slice,
            ps_col,
            self.frontier_logit[j],
            norm_weight=norm_weight,
            norm_eps=norm_eps,
            eps_d=self.eps_d,
            use_triton=bool(self.cfg.use_triton),
        )

    def mix_single_frame_sublayer(
        self,
        j: int,
        x_frame: torch.Tensor,                # [B, 1, N, D]
        pv_frame: torch.Tensor | None,        # [2L, B*N, D]
        ps_frame: torch.Tensor | None,        # [2L, B*N, 2L] or None
        *,
        norm_weight: torch.Tensor | None = None,
        norm_eps: float = 1e-6,
    ) -> torch.Tensor:
        """Exact single-frame ALF sublayer mix for 1-pass streaming inference (`t >= 1`)."""
        if pv_frame is None or self.frontier_logit is None:
            if norm_weight is not None:
                x32 = x_frame.float()
                return (x32 * torch.rsqrt((x32 * x32).mean(dim=-1, keepdim=True) + float(norm_eps)) * norm_weight.float()).to(x_frame.dtype)
            return x_frame
        B, _one, N, D = x_frame.shape
        s_end = self.cfg.window_for_sublayer(j, self.n_slots)
        pv_f = pv_frame[j:s_end].float()
        if ps_frame is None:
            n = pv_f.mean(dim=0).view(B, 1, N, D)
        else:
            w = torch.softmax(ps_frame[j:s_end, :, j].float(), dim=0)
            n = (w.unsqueeze(-1) * pv_f).sum(dim=0).view(B, 1, N, D)
        x32 = x_frame.float()
        sq_x = (x32 * x32).sum(dim=-1, keepdim=True)
        sq_n = (n * n).sum(dim=-1, keepdim=True)
        rho = torch.sigmoid(self.frontier_logit[j].float())
        c = torch.sqrt((sq_x + self.eps_d) / (sq_n + self.eps_d))
        h = ((1.0 - rho) * x32 + (rho * c) * n).to(x_frame.dtype)
        if norm_weight is not None:
            h32 = h.float()
            return (h32 * torch.rsqrt((h32 * h32).mean(dim=-1, keepdim=True) + float(norm_eps)) * norm_weight.float()).to(x_frame.dtype)
        return h

    def collect_diagnostics(self) -> dict[str, Any]:
        """Return lightweight ALF parameter telemetry (learned shares rho_l, W_E norm, map delta norms)."""
        diag: dict[str, Any] = {
            "mode": self.cfg.mode,
            "active": bool(self.active),
            "param_count": self.param_count(),
        }
        with torch.no_grad():
            if self.frontier_logit is not None:
                rhos = torch.sigmoid(self.frontier_logit.float()).cpu().tolist()
                diag["rho_per_sublayer"] = [round(r, 5) for r in rhos]
                diag["rho_mean"] = round(sum(rhos) / max(len(rhos), 1), 5)
                diag["rho_lower_half_mean"] = round(sum(rhos[: self.n_slots // 2]) / max(self.n_slots // 2, 1), 5)
                diag["rho_upper_half_mean"] = round(sum(rhos[self.n_slots // 2 :]) / max(self.n_slots // 2, 1), 5)
            if self.frontier_query is not None:
                diag["query_rms"] = round(float(self.frontier_query.float().pow(2).mean().sqrt().item()), 5)
            if self.frontier_proj_up is not None:
                diag["proj_up_rms"] = round(float(self.frontier_proj_up.float().pow(2).mean().sqrt().item()), 5)
            if self.embed_inject_proj is not None:
                diag["embed_inject_eff_rms"] = round(
                    float(self.embed_inject_proj.float().pow(2).mean().sqrt().item()) * self.embed_inject_scale,
                    6,
                )
        return diag


# =============================================================================
# 3. Clean Non-Invasive Patch onto `CorrHyena4DV3` (Zero edits to `b300_400m_scratch/`)
# =============================================================================


def _run_corrgdn2_trunk_pass(
    model: Any,
    x_init: torch.Tensor,           # [B, T, Hp, Wp, D]
    regs_init: torch.Tensor | None, # [B, R, D] or None
    pre: dict[str, Any],
    prompt_mask: torch.Tensor,
    *,
    return_aux: bool,
    alf: AttentionLatentFeedback,
    prev: tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None] | None,
    collect_slots: bool,
    run_decoder: bool,
    frames_rgb: torch.Tensor,
    H: int,
    W: int,
) -> tuple[dict[str, Any] | None, list[torch.Tensor], torch.Tensor]:
    """Run one complete trunk pass of `CorrHyena4DV3` (Pass 1 with `prev=None`, or Pass >= 2 with ALF feedback).

    Uses `VOSHybridBlock`'s native `forward_mixer_delta_5d`, `forward_mixer_delta_flat_registers`, and
    `forward_mlp_delta_normed`, preserving 100% of `NVFP4 MLP`, `NVFP4 QKV`, `MXFP8`, `cuDNN FP8 SDPA`,
    `Gluon GDN2`, `Hyena Toeplitz`, `v0_resid`, and `MidPointRequery` (`MFBank + MotionGate`).
    """
    B, T, Hp, Wp, C_dim = x_init.shape
    N_sp = Hp * Wp
    L_tok = T * N_sp
    R = int(regs_init.shape[1]) if regs_init is not None else 0
    K_obj = int(prompt_mask.shape[1]) if prompt_mask.ndim == 4 else 1

    f_s2 = pre["f_s2"]
    f_s4 = pre["f_s4"]
    cv_in = pre["cv_in"]
    eff_valid = pre["eff_valid"]
    id_embs = pre["id_embs"]
    id_emb_mid = id_embs["mid"] if id_embs is not None else None
    id_emb_dec = id_embs["dec"] if id_embs is not None else None

    u_flow_s16 = cv_in["u_flow"]
    occ_stats_in = cv_in["occ_stats"]
    occ_stats_mid: torch.Tensor | None = None
    mid_mask_logits: torch.Tensor | None = None
    drm_slots: torch.Tensor | None = None
    mid_vis_gate: torch.Tensor | None = None
    mid_occ_logit: torch.Tensor | None = None
    mid_salience_map: torch.Tensor | None = None
    mid_dist_margin: torch.Tensor | None = None
    mid_q8_state: torch.Tensor | None = None
    mid_readout_k: torch.Tensor | None = None
    mid_pred_iou: torch.Tensor | None = None
    mid_pred_occ: torch.Tensor | None = None
    mid_write_scale: torch.Tensor | None = None
    mid_qual_ok: torch.Tensor | None = None
    corr_aux_list: list[dict[str, Any]] = []
    if return_aux and "corr_aux" in cv_in:
        corr_aux_list.append(cv_in["corr_aux"])

    pv, ps, dx_embed = prev if prev is not None else (None, None, None)

    # Spatial stream `[B, T, N_sp, D]`
    x_sp = x_init.reshape(B, T, N_sp, C_dim)
    if dx_embed is not None and T > 1:
        # Strict causal input injection: t=0 untouched, t=1..T-1 adds dx_embed
        x_sp = torch.cat([x_sp[:, :1], x_sp[:, 1:] + dx_embed], dim=1)
    regs = regs_init

    taps: list[torch.Tensor] = []
    tap_set = set(model.tap_indices)
    n_blocks = len(model.blocks)
    v0: torch.Tensor | None = None
    slots: list[torch.Tensor] = []

    for b_idx, blk in enumerate(model.blocks):
        orig_blk = getattr(blk, "_orig_mod", blk)
        blk_kind = getattr(orig_blk, "kind", "H")
        need_v0 = bool(model.use_value_resid and (b_idx == model.first_a_idx))
        pass_vis = mid_vis_gate is not None and getattr(orig_blk, "_gdn2_accepts_vis", False)
        pass_occ = mid_occ_logit is not None and getattr(orig_blk, "_gdn2_accepts_occ_freeze", False)
        pass_sal = mid_salience_map is not None and getattr(orig_blk, "_fa_accepts_salience", False)

        # ---- Sublayer 2*b_idx: Mixer ----
        j_mix = 2 * b_idx
        h_mix_sp = alf.mix_sublayer(j_mix, x_sp, pv, ps, norm_weight=None) if prev is not None else x_sp

        use_regs_here = regs is not None and blk_kind != "H" and not getattr(orig_blk, "causal_temporal", False)
        if use_regs_here:
            assert regs is not None
            h_cat = torch.cat([regs, h_mix_sp.reshape(B, L_tok, C_dim)], dim=1)
            res_m = orig_blk.forward_mixer_delta_flat_registers(
                h_cat,
                grid_thw=(T, Hp, Wp),
                n_prefix_tokens=R,
                prompt_mask=(prompt_mask if blk_kind == "Y" else None),
                v0_resid=v0,
                vis_gate=(mid_vis_gate if pass_vis else None),
                occ_logit=(mid_occ_logit if pass_occ else None),
                salience_map=(mid_salience_map if pass_sal else None),
                return_kv=need_v0,
            )
            if need_v0:
                mix_cat, kv_m = res_m
                if kv_m is not None:
                    v0 = kv_m[1]
            else:
                mix_cat = res_m
            mix_r, mix_sp_flat = mix_cat.split([R, L_tok], dim=1)
            regs = regs + mix_r
            f_mix = mix_sp_flat.reshape(B, T, N_sp, C_dim)
        else:
            res_m = orig_blk.forward_mixer_delta_5d(
                h_mix_sp.reshape(B, T, Hp, Wp, C_dim),
                prompt_mask=prompt_mask,
                v0_resid=v0,
                vis_gate=(mid_vis_gate if pass_vis else None),
                occ_logit=(mid_occ_logit if pass_occ else None),
                salience_map=(mid_salience_map if pass_sal else None),
                return_kv=need_v0,
            )
            if need_v0:
                mix_5d, kv_m = res_m
                if kv_m is not None:
                    v0 = kv_m[1]
            else:
                mix_5d = res_m
            f_mix = mix_5d.reshape(B, T, N_sp, C_dim)

        x_sp = x_sp + f_mix
        if collect_slots:
            slots.append(f_mix)

        # ---- Sublayer 2*b_idx + 1: MLP (fuses ALF mix + scale-match + Pre-RMSNorm2!) ----
        j_mlp = 2 * b_idx + 1
        raw_n2_eps = getattr(orig_blk.norm2, "eps", 1e-6)
        norm2_eps_f = 1e-6 if raw_n2_eps is None else float(raw_n2_eps)

        if prev is not None:
            h_sp_norm = alf.mix_sublayer(
                j_mlp,
                x_sp,
                pv,
                ps,
                norm_weight=orig_blk.norm2.weight,
                norm_eps=norm2_eps_f,
            )
        else:
            h_sp_norm = orig_blk.norm2(x_sp)

        if use_regs_here:
            assert regs is not None
            h_reg_norm = orig_blk.norm2(regs)
            h_mlp_in = torch.cat([h_reg_norm, h_sp_norm.reshape(B, L_tok, C_dim)], dim=1)
            mlp_cat = orig_blk.forward_mlp_delta_normed(h_mlp_in)
            mlp_r, mlp_sp_flat = mlp_cat.split([R, L_tok], dim=1)
            regs = regs + mlp_r
            f_mlp = mlp_sp_flat.reshape(B, T, N_sp, C_dim)
        else:
            f_mlp = orig_blk.forward_mlp_delta_normed(h_sp_norm.reshape(B, L_tok, C_dim)).reshape(B, T, N_sp, C_dim)

        x_sp = x_sp + f_mlp
        if collect_slots:
            slots.append(f_mlp)

        # ---- MidPointRequery (after block mid_requery_idx = 3) ----
        if b_idx == model.mid_requery_idx and (model.mid_corr_block is not None or model.cutie_drm is not None):
            x_5d = x_sp.reshape(B, T, Hp, Wp, C_dim)
            log_g_d: torch.Tensor | None = None
            if model.mid_corr_block is not None:
                mid_out = model.mid_corr_block(
                    x_5d,
                    prompt_mask,
                    occ_stats_in=occ_stats_in,
                    return_corr_aux=return_aux,
                    valid_objects=eff_valid,
                    id_emb_mid=id_emb_mid,
                )
                x_5d = x_5d + mid_out["delta_x"]
                u_flow_s16 = mid_out["u_flow"]
                occ_stats_mid = mid_out["occ_stats"]
                mid_mask_logits = mid_out["mid_mask_logits"]
                log_g_d = mid_out["log_g"]
                mid_vis_gate = mid_out["conf"]
                mid_occ_logit = mid_out.get("occ_logit_mid")
                mid_salience_map = mid_out.get("salience_map")
                mid_dist_margin = mid_out.get("dist_margin")
                mid_q8_state = mid_out.get("q8_state")
                mid_readout_k = mid_out.get("mid_readout_k")
                mid_pred_iou = mid_out.get("pred_iou")
                mid_pred_occ = mid_out.get("pred_occ")
                mid_write_scale = mid_out.get("write_scale")
                mid_qual_ok = mid_out.get("qual_ok")
                delta_pref = mid_out.get("delta_prefix")
                if delta_pref is not None and regs is not None and R > 0:
                    n_a_r = min(int(delta_pref.shape[1]), R)
                    regs = torch.cat(
                        [regs[:, :n_a_r] + delta_pref[:, :n_a_r].to(dtype=regs.dtype), regs[:, n_a_r:]],
                        dim=1,
                    )
                if return_aux and mid_out["corr_aux"] is not None:
                    corr_aux_list.append(mid_out["corr_aux"])
            if model.cutie_drm is not None:
                dx_drm, drm_slots = model.cutie_drm(x_5d, prompt_mask, log_g=log_g_d)
                x_5d = x_5d + dx_drm
            x_sp = x_5d.reshape(B, T, N_sp, C_dim)

        if b_idx in tap_set:
            x_tap_5d = x_sp.reshape(B, T, Hp, Wp, C_dim)
            taps.append(model.norm_f(x_tap_5d) if b_idx == n_blocks - 1 else x_tap_5d)

    # Pre-norm_f final residual state `z_top` (exact §A.2: state after last block before final norm)
    z_top = x_sp

    if not run_decoder:
        return None, slots, z_top

    occ_stats = torch.cat([occ_stats_in, occ_stats_mid], dim=-1) if occ_stats_mid is not None else occ_stats_in
    need_feats = (model.roi_refiner is not None) or (model.pointrend_head is not None)
    slot_fn_s4 = (
        (lambda f4_in, sl=drm_slots: model.cutie_drm.compute_s4_competition(f4_in, sl))
        if (model.cutie_drm is not None and drm_slots is not None)
        else None
    )
    mid_corr_orig = (
        getattr(model.mid_corr_block, "_orig_mod", model.mid_corr_block)
        if model.mid_corr_block is not None
        else None
    )
    q8_mod = getattr(mid_corr_orig, "obj_dist_q8", None) if mid_corr_orig is not None else None
    q8_readout_fn = (
        q8_mod.compute_s4_readout
        if (q8_mod is not None and mid_q8_state is not None and hasattr(q8_mod, "compute_s4_readout"))
        else None
    )
    aux0_eff = mid_mask_logits
    if aux0_eff is not None and K_obj > 1 and aux0_eff.shape[0] == B * K_obj:
        aux0_eff = aux0_eff.view(B, K_obj, T, aux0_eff.shape[-2], aux0_eff.shape[-1]).permute(0, 2, 1, 3, 4).contiguous()

    out = model.decoder(
        taps,
        f_s2,
        f_s4,
        (H, W),
        prompt_mask=prompt_mask,
        return_aux=return_aux,
        frames_rgb=frames_rgb,
        u_flow_s16=u_flow_s16,
        occ_stats=occ_stats,
        mid_dist_margin=mid_dist_margin,
        slot_fn_s4=slot_fn_s4,
        q8_state=mid_q8_state,
        q8_readout_fn=q8_readout_fn,
        aux0_override=aux0_eff,
        return_feats=need_feats,
        valid_objects=eff_valid,
        id_emb_dec=id_emb_dec,
        mid_readout_k=mid_readout_k,
        s8_write_scale=mid_write_scale,
        s8_qual_ok=mid_qual_ok,
    )
    if mid_pred_iou is not None:
        out["pred_iou"] = mid_pred_iou.permute(0, 2, 1).contiguous()
    if mid_pred_occ is not None:
        out["pred_occ"] = mid_pred_occ.permute(0, 2, 1).contiguous()
    if eff_valid is not None:
        out["valid_objects"] = eff_valid
    if return_aux and corr_aux_list:
        out["corr_aux"] = corr_aux_list
    return out, slots, z_top


def _alf_corrgdn2_forward(
    self: Any,
    frames_rgb: torch.Tensor,
    prompt_mask: torch.Tensor,
    *,
    return_aux: bool = False,
    valid_objects: torch.Tensor | None = None,
    id_perm: torch.Tensor | None = None,
    eval_passes_override: int | None = None,
) -> dict[str, Any]:
    """Patched `CorrHyena4DV3.forward` with Attention Latent Feedback (`arXiv:2611.31154`)."""
    alf: AttentionLatentFeedback | None = getattr(self, "alf", None)
    if alf is None or not alf.active or alf.cfg.mode == "none":
        orig_fwd = getattr(self, "_alf_orig_forward")
        return orig_fwd(
            frames_rgb,
            prompt_mask,
            return_aux=return_aux,
            valid_objects=valid_objects,
            id_perm=id_perm,
        )

    H, W = int(frames_rgb.shape[-2]), int(frames_rgb.shape[-1])
    T = int(frames_rgb.shape[1])

    # 1. Pre-trunk runs ONCE and is 100% shared across Pass 1 and Pass 2..K!
    pre = self._forward_pre_trunk(
        frames_rgb,
        prompt_mask,
        return_aux=return_aux,
        valid_objects=valid_objects,
        id_perm=id_perm,
    )
    if self._pre_trunk_wait_fn is not None:
        self._pre_trunk_wait_fn()

    x_init = pre["x"] + pre["corr_delta"]
    regs_init = pre["regs"]

    n_passes = int(alf.cfg.train_passes) if self.training else int(
        eval_passes_override if eval_passes_override is not None else alf.cfg.eval_passes
    )
    if T <= 1:
        n_passes = 1
    n_passes = max(1, n_passes)

    # Pass 1: plain backbone (feedback disabled)
    need_p1_dec = (n_passes == 1) or (self.training and float(alf.cfg.pass1_loss_weight) > 0.0)
    p1_no_grad = bool(self.training and n_passes > 1 and alf.cfg.pass1_detach and (not need_p1_dec))
    if p1_no_grad:
        with torch.no_grad():
            out_p1, slots, z_top = _run_corrgdn2_trunk_pass(
                self,
                x_init.detach(),
                regs_init.detach() if regs_init is not None else None,
                pre,
                prompt_mask,
                return_aux=False,
                alf=alf,
                prev=None,
                collect_slots=True,
                run_decoder=False,
                frames_rgb=frames_rgb,
                H=H,
                W=W,
            )
    else:
        out_p1, slots, z_top = _run_corrgdn2_trunk_pass(
            self,
            x_init,
            regs_init,
            pre,
            prompt_mask,
            return_aux=return_aux,
            alf=alf,
            prev=None,
            collect_slots=(n_passes > 1),
            run_decoder=need_p1_dec,
            frames_rgb=frames_rgb,
            H=H,
            W=W,
        )
    if n_passes == 1:
        assert out_p1 is not None
        return out_p1

    # Passes 2..K: Jacobi parallel latent feedback from Pass k-1 shifted by t -> t - 1
    out_final: dict[str, Any] | None = None
    for pass_idx in range(1, n_passes):
        is_last_pass = (pass_idx == n_passes - 1)
        prev = alf.prepare_feedback_inputs(slots, z_top)
        out_k, slots, z_top = _run_corrgdn2_trunk_pass(
            self,
            x_init,
            regs_init,
            pre,
            prompt_mask,
            return_aux=(return_aux and is_last_pass),
            alf=alf,
            prev=prev,
            collect_slots=(not is_last_pass),
            run_decoder=is_last_pass,
            frames_rgb=frames_rgb,
            H=H,
            W=W,
        )
        if is_last_pass:
            out_final = out_k

    assert out_final is not None
    if self.training and out_p1 is not None:
        out_final["alf_pass1_out"] = out_p1
    return out_final


def patch_corrgdn2_with_alf(model: nn.Module, alf_cfg: ALFConfig) -> AttentionLatentFeedback:
    """Attach `AttentionLatentFeedback` cleanly onto a `CorrHyena4DV3` instance (idempotent & reversible)."""
    if hasattr(model, "_alf_orig_forward"):
        unpatch_corrgdn2_with_alf(model)
    cfg = model.config
    alf = AttentionLatentFeedback(
        d_model=int(cfg.d_model),
        n_layers=int(cfg.n_layers),
        cfg=alf_cfg,
    )
    ref_param = next(model.parameters())
    if ref_param.device.type != "meta":
        alf = alf.to(device=ref_param.device)
    else:
        alf = alf.to(device="meta")
    model.alf = alf  # type: ignore[attr-defined]
    model._alf_orig_forward = model.forward  # type: ignore[attr-defined]
    model.forward = types.MethodType(_alf_corrgdn2_forward, model)  # type: ignore[method-assign]
    return alf


def unpatch_corrgdn2_with_alf(model: nn.Module) -> bool:
    """Remove ALF patch and restore exact original `CorrHyena4DV3.forward`."""
    if not hasattr(model, "_alf_orig_forward"):
        return False
    model.forward = model._alf_orig_forward  # type: ignore[method-assign]
    delattr(model, "_alf_orig_forward")
    if hasattr(model, "alf"):
        delattr(model, "alf")
    return True


def build_slimb_ic2_128m(
    *,
    d_model: int = 1024,
    d_ff: int = 5120,
    kernel_groups: int = 128,
    img_size: int = 512,
    t_len: int = 8,
    causal_temporal: bool = False,
    alf_cfg: ALFConfig | None = None,
    device: str | torch.device = "cuda",
    extra_model_kwargs: dict[str, Any] | None = None,
) -> nn.Module:
    """Build Walnut-aligned `SlimB+IC2-128M` (`2H:2G:4A`, `D=1024`, `d_ff=5120`, `127.08M` base) + optional ALF."""
    from second_opt.vos.models import build_vos_model

    dev = torch.device(device)
    kw: dict[str, Any] = {
        "img_size": int(img_size),
        "t_len": int(t_len),
        "d_model": int(d_model),
        "d_ff": int(d_ff),
        "kernel_groups": int(kernel_groups),
        "causal_temporal": bool(causal_temporal),
    }
    if causal_temporal:
        kw["spatial_temporal_mode"] = "2d_plus_1d_causal"
    if extra_model_kwargs:
        kw.update(extra_model_kwargs)

    if dev.type == "meta":
        with torch.device("meta"):
            model = build_vos_model(SLIMB_IC2_128M_BASE_PRESET, **kw)
    else:
        model = build_vos_model(SLIMB_IC2_128M_BASE_PRESET, **kw).to(dev)

    if alf_cfg is not None and alf_cfg.mode != "none":
        patch_corrgdn2_with_alf(model, alf_cfg)
    return model


def compute_alf_losses(
    criterion: Any,
    out: dict[str, Any],
    target_masks: torch.Tensor,
    *,
    ignore_pixel_mask: torch.Tensor | None = None,
    distractor_mask: torch.Tensor | None = None,
    valid_frame_mask: torch.Tensor | None = None,
    sample_weights: torch.Tensor | None = None,
    pass1_weight: float = 0.5,
    pass2_weight: float = 0.5,
    return_metrics: bool = False,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Compute ALF two-pass loss `w1 * L^(1) + w2 * L^(2)` (or standard `L` when single-pass).

    Forwards full Walnut auxiliary supervision (`corr_aux_dict`, `pass1_mask_logits_s4`,
    `unc_logits`, `aux_mask_logits`, `occ_logits`) on both passes so `L_proto`, `L_dist v2`,
    `corr_aux`, and `joint_empty` are 100% live!
    """
    loss_p2, metrics = criterion(
        out["mask_logits"],
        target_masks,
        occ_logits=out.get("occ_logits"),
        aux_mask_logits=out.get("aux_mask_logits"),
        corr_aux_dict=out.get("corr_aux"),
        pass1_mask_logits_s4=out.get("pass1_mask_logits_s4"),
        unc_logits=out.get("unc_logits"),
        ignore_pixel_mask=ignore_pixel_mask,
        distractor_mask=distractor_mask,
        valid_frame_mask=valid_frame_mask,
        sample_weights=sample_weights,
        return_metrics=return_metrics,
    )
    out_p1 = out.get("alf_pass1_out")
    if out_p1 is None or float(pass1_weight) <= 0.0:
        return loss_p2, metrics

    loss_p1, _ = criterion(
        out_p1["mask_logits"],
        target_masks,
        occ_logits=out_p1.get("occ_logits"),
        aux_mask_logits=out_p1.get("aux_mask_logits"),
        corr_aux_dict=out_p1.get("corr_aux"),
        pass1_mask_logits_s4=out_p1.get("pass1_mask_logits_s4"),
        unc_logits=out_p1.get("unc_logits"),
        ignore_pixel_mask=ignore_pixel_mask,
        distractor_mask=distractor_mask,
        valid_frame_mask=valid_frame_mask,
        sample_weights=sample_weights,
        return_metrics=False,
    )
    total = float(pass1_weight) * loss_p1 + float(pass2_weight) * loss_p2
    return total, metrics
