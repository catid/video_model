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
    fused_alf_win_mean_sm103,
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
    use_cmm_sink: bool = False  # arXiv:2610.07907 CMM occlusion sink gate: rho_eff = rho * (1 - beta_sink)
    sink_init_logit: float = -2.5  # initial sink logit (small beta_sink at init, learns sharp occlusion drop)
    sink_init_scale: float = 2.0  # initial cosine-match sharpness for uniform win-k (alf_win4) sink gate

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

            if cfg.use_cmm_sink:
                self.sink_logit: nn.Parameter | None = nn.Parameter(
                    torch.full((self.n_slots,), float(cfg.sink_init_logit), dtype=torch.float32)
                )
                if not cfg.use_depth_softmax():
                    self.sink_scale: nn.Parameter | None = nn.Parameter(
                        torch.full((self.n_slots,), float(cfg.sink_init_scale), dtype=torch.float32)
                    )
                else:
                    self.register_parameter("sink_scale", None)
            else:
                self.register_parameter("sink_logit", None)
                self.register_parameter("sink_scale", None)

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
            self.register_parameter("sink_logit", None)
            self.register_parameter("sink_scale", None)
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
        # Paper §A.2 + Walnut Gen-20A fix (b):
        # - Scalar gates / queries / sink params / zero-init embed_inject_proj strictly use wd=0 (+ optional lr_scale).
        # - Low-rank projection matrices `frontier_proj_{down,up}` MUST NOT carry `_lr_scale` (which would cause
        #   `partition_vos_model` to shunt them into `aux_siren_pos`, stripping weight decay & cautious AdamW!);
        #   tagging ONLY `_no_muon=True` routes them cleanly into decayed cautious `aux_decay`!
        for p in (
            self.frontier_logit,
            self.frontier_query,
            self.sink_logit,
            self.sink_scale,
            self.embed_inject_proj,
        ):
            if p is not None:
                p._no_weight_decay = True  # type: ignore[attr-defined]
                p._no_muon = True  # type: ignore[attr-defined]
                if lr_s != 1.0:
                    p._lr_scale = lr_s  # type: ignore[attr-defined]
        for p in (self.frontier_proj_down, self.frontier_proj_up):
            if p is not None:
                p._no_muon = True  # type: ignore[attr-defined]
                if hasattr(p, "_lr_scale"):
                    delattr(p, "_lr_scale")
                if hasattr(p, "_no_weight_decay"):
                    delattr(p, "_no_weight_decay")

    def zero_touch_for_ddp(
        self, *, dtype: torch.dtype | None = None, device: torch.device | None = None
    ) -> torch.Tensor:
        """Exact `0.0 * sum(p)` autograd-connected zero tensor for `DDP(static_graph=True)` during Start25 inactive steps."""
        zero: torch.Tensor | None = None
        for p in self.parameters():
            if p.requires_grad:
                term = p.sum() * 0.0
                zero = term if zero is None else (zero + term)
        if zero is None:
            return torch.zeros((), dtype=(dtype or torch.float32), device=device)
        return zero.to(dtype=dtype) if dtype is not None else zero

    def _apply(self, fn: Any) -> "AttentionLatentFeedback":
        res = super()._apply(fn)
        self._retag_params()
        return res

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def prepare_feedback_inputs(
        self,
        slots: list[torch.Tensor],  # 2L tensors of [B, T, N, D] (or [B, T-1, N, D] if already_shifted)
        z_top: torch.Tensor,        # [B, T, N, D] (or [B, T-1, N, D] if already_shifted)
        *,
        already_shifted: bool = False,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        """Build shifted (`t = 0..T-2` -> feeds `t = 1..T-1`) mapped source bank, depth scores, and input delta.

        When `already_shifted=True` (1-pass streaming carry cache), `slots` and `z_top` already contain
        the `T - 1` predecessor frames `[B, T-1, N, D]` aligned with window positions `1..T-1`.
        """
        B, T_in, N, D = z_top.shape
        T_prev = T_in if already_shifted else (T_in - 1)
        if T_prev <= 0:
            return None, None, None
        dtype = z_top.dtype
        M_prev = B * T_prev * N
        detach = bool(self.cfg.pass1_detach) and (not already_shifted)

        # Path 1: Input injection `c_E * RMSNorm(z_{t-1}) @ W_E` for frames `t = 1..T-1`
        dx_embed: torch.Tensor | None = None
        if self.embed_inject_proj is not None:
            z_prev = z_top if already_shifted else z_top[:, :-1]  # [B, T_prev, N, D]
            if detach:
                z_prev = z_prev.detach()
            z32 = z_prev.float()
            z_norm = (z32 * torch.rsqrt((z32 * z32).mean(dim=-1, keepdim=True) + ALF_EPS)).to(dtype)
            w_e = self.embed_inject_proj.to(dtype)
            u = torch.matmul(z_norm.reshape(M_prev, D), w_e).view(B, T_prev, N, D)
            dx_embed = (u.float() * self.embed_inject_scale).to(dtype)

        # Path 2: Per-sublayer feedback source bank `M_s(v_{t-1, s})` and scores `ps`
        pv: torch.Tensor | None = None
        ps: torch.Tensor | None = None
        if self.frontier_logit is not None:
            prev_list = [
                ((s if already_shifted else s[:, :-1]).detach() if detach else (s if already_shifted else s[:, :-1])).reshape(M_prev, D)
                for s in slots
            ]
            pv = torch.stack(prev_list, dim=0).contiguous()  # [2L, M_prev, D]
            if self.frontier_proj_down is not None and self.frontier_proj_up is not None:
                # Fused cuBLASLt baddbmm epilogue (`pv + (pv @ D_s) @ U_s` with ZERO extra [2L, M_prev, D] tensor!)
                d_w = self.frontier_proj_down.to(dtype)  # [2L, D, r]
                u_w = self.frontier_proj_up.to(dtype)    # [2L, r, D]
                z_low = torch.bmm(pv, d_w)               # [2L, M_prev, r]
                pv = torch.baddbmm(pv, z_low, u_w)       # [2L, M_prev, D]
            if self.frontier_query is not None:
                if self.cfg.use_triton and pv.is_cuda:
                    ps = fused_alf_slot_scores_sm103(pv, self.frontier_query, self.eps_d)
                else:
                    ps = _ref_slot_scores(pv, self.frontier_query, self.eps_d)
            elif self.cfg.mode == "alf_win4":
                # Single-read L1-resident window mean collapses 16x 4-slot mix_rmsnorm reads/writes to S_ELIG=1!
                pv_mean = fused_alf_win_mean_sm103(pv, win_size=int(self.cfg.win_size), use_triton=bool(self.cfg.use_triton))
                # Split `[2L, M_prev, D]` via `_SplitSlotsFn` when grad-enabled so autograd runs ONE `torch.cat(grads, dim=0)`
                # instead of 16x 3.76 GB `SliceBackward0` zero-memsets + 15x `aten::add_` (~-35 ms/step at D=2048!).
                pv = _SplitSlotsFn.apply(pv_mean) if pv_mean.requires_grad else pv_mean  # type: ignore[assignment]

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
        x: torch.Tensor,                      # [B, T, N, D] if prefix_r==0 else [B, R + T*N, D]
        pv: torch.Tensor | None,              # [2L, M_prev, D]
        ps: torch.Tensor | None,              # [2L, M_prev, 2L] or None
        *,
        norm_weight: torch.Tensor | None = None,
        norm_eps: float = 1e-6,
        prefix_r: int = 0,
        spatial_tn: tuple[int, int] | None = None,
    ) -> torch.Tensor:
        """Apply ALF sublayer mixing (+ optional consumer Pre-RMSNorm) for sublayer `j`."""
        t_eff = int(spatial_tn[0]) if (prefix_r > 0 and spatial_tn is not None) else int(x.shape[1])
        if pv is None or self.frontier_logit is None or t_eff <= 1:
            if norm_weight is not None:
                x32 = x.float()
                return (x32 * torch.rsqrt((x32 * x32).mean(dim=-1, keepdim=True) + float(norm_eps)) * norm_weight.float()).to(x.dtype)
            return x
        # For `alf_win4` (uniform window, `ps is None`), `prepare_feedback_inputs` already pre-averaged
        # `pv[j] = mean(pv_raw[j:s_end])` in 1 single-read L1-resident Triton kernel -> `S_ELIG=1`!
        if ps is None and self.cfg.mode == "alf_win4":
            pv_slice = pv[j] if isinstance(pv, tuple) else pv[j : j + 1]
            ps_col = None
        else:
            s_end = self.cfg.window_for_sublayer(j, self.n_slots)
            pv_slice = pv[j:s_end]
            ps_col = ps[j:s_end, :, j] if ps is not None else None
        sink_logit_j = self.sink_logit[j] if self.sink_logit is not None else None
        sink_scale_j = self.sink_scale[j] if self.sink_scale is not None else None
        return fused_alf_mix_rmsnorm_sm103(
            x,
            pv_slice,
            ps_col,
            self.frontier_logit[j],
            norm_weight=norm_weight,
            norm_eps=norm_eps,
            eps_d=self.eps_d,
            sink_logit_j=sink_logit_j,
            sink_scale_j=sink_scale_j,
            prefix_r=int(prefix_r),
            spatial_tn=spatial_tn,
            use_triton=bool(self.cfg.use_triton),
        )

    def mix_query_slot_only(
        self,
        j: int,
        x: torch.Tensor,                      # [B, T, N, D] (slots 0..T-2 untouched, ONLY slot T-1 mixed!)
        pv_q: torch.Tensor | None,            # [2L, B*N, D] from true frame t-1
        ps_q: torch.Tensor | None,            # [2L, B*N, 2L] or None
        *,
        norm_weight: torch.Tensor | None = None,
        norm_eps: float = 1e-6,
    ) -> torch.Tensor:
        """Walnut Gen-20A Fix (c): 1-pass streaming `f_{t-1} -> query slot W-1` ALF mix for `--mem-policy spread`.

        Leaves non-adjacent memory slots `0..T-2` (`dt ~ 20`) strictly untouched (applying optional RMSNorm only)
        and injects true `t-1 -> t` ALF feedback solely into the final query slot `T-1` (`~1/W` compute cost!).
        """
        T = int(x.shape[1])
        if pv_q is None or self.frontier_logit is None or T <= 1:
            if norm_weight is not None:
                x32 = x.float()
                return (x32 * torch.rsqrt((x32 * x32).mean(dim=-1, keepdim=True) + float(norm_eps)) * norm_weight.float()).to(x.dtype)
            return x
        x_mem = x[:, :-1]
        if norm_weight is not None:
            xm32 = x_mem.float()
            x_mem_out = (xm32 * torch.rsqrt((xm32 * xm32).mean(dim=-1, keepdim=True) + float(norm_eps)) * norm_weight.float()).to(x.dtype)
        else:
            x_mem_out = x_mem
        x_q_out = self.mix_single_frame_sublayer(
            j,
            x[:, -1:],
            pv_q,
            ps_q,
            norm_weight=norm_weight,
            norm_eps=norm_eps,
        )
        return torch.cat([x_mem_out, x_q_out], dim=1)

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
        x32 = x_frame.float()
        sq_x = (x32 * x32).sum(dim=-1, keepdim=True)
        if ps_frame is None:
            n = pv_f.mean(dim=0).view(B, 1, N, D)
            sq_n = (n * n).sum(dim=-1, keepdim=True)
            if self.sink_logit is not None:
                dot_xn = (x32 * n).sum(dim=-1, keepdim=True)
                cos_xn = dot_xn * torch.rsqrt((sq_x + self.eps_d) * (sq_n + self.eps_d))
                s_scale = self.sink_scale[j].float() if self.sink_scale is not None else 1.0
                non_sink = torch.sigmoid(s_scale * cos_xn - self.sink_logit[j].float())
            else:
                non_sink = 1.0
        else:
            ps_f = ps_frame[j:s_end, :, j].float()
            w = torch.softmax(ps_f, dim=0)
            n = (w.unsqueeze(-1) * pv_f).sum(dim=0).view(B, 1, N, D)
            sq_n = (n * n).sum(dim=-1, keepdim=True)
            if self.sink_logit is not None:
                lse_slots = torch.logsumexp(ps_f, dim=0).view(B, 1, N, 1)
                non_sink = torch.sigmoid(lse_slots - self.sink_logit[j].float())
            else:
                non_sink = 1.0
        rho = torch.sigmoid(self.frontier_logit[j].float())
        rho_eff = rho * non_sink
        c = torch.sqrt((sq_x + self.eps_d) / (sq_n + self.eps_d))
        h = ((1.0 - rho_eff) * x32 + (rho_eff * c) * n).to(x_frame.dtype)
        if norm_weight is not None:
            h32 = h.float()
            return (h32 * torch.rsqrt((h32 * h32).mean(dim=-1, keepdim=True) + float(norm_eps)) * norm_weight.float()).to(x_frame.dtype)
        return h

    def collect_diagnostics(self) -> dict[str, Any]:
        """Return lightweight ALF parameter telemetry (learned shares rho_l, sink gate, W_E norm, map delta norms)."""
        diag: dict[str, Any] = {
            "mode": self.cfg.mode,
            "active": bool(self.active),
            "use_cmm_sink": bool(self.cfg.use_cmm_sink),
            "param_count": self.param_count(),
        }
        with torch.no_grad():
            if self.frontier_logit is not None:
                rhos = torch.sigmoid(self.frontier_logit.float()).cpu().tolist()
                diag["rho_per_sublayer"] = [round(r, 5) for r in rhos]
                diag["rho_mean"] = round(sum(rhos) / max(len(rhos), 1), 5)
                diag["rho_lower_half_mean"] = round(sum(rhos[: self.n_slots // 2]) / max(self.n_slots // 2, 1), 5)
                diag["rho_upper_half_mean"] = round(sum(rhos[self.n_slots // 2 :]) / max(self.n_slots // 2, 1), 5)
            if self.sink_logit is not None:
                sl = self.sink_logit.float().cpu().tolist()
                diag["sink_logit_per_sublayer"] = [round(v, 4) for v in sl]
                diag["sink_logit_mean"] = round(sum(sl) / max(len(sl), 1), 4)
            if self.sink_scale is not None:
                ss = self.sink_scale.float().cpu().tolist()
                diag["sink_scale_per_sublayer"] = [round(v, 4) for v in ss]
                diag["sink_scale_mean"] = round(sum(ss) / max(len(ss), 1), 4)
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


class _SplitSlotsFn(torch.autograd.Function):
    """Split `[S, M_prev, D]` pre-averaged ALF-WinK `pv` into `S` disjoint `[1, M_prev, D]` tensors.

    Replaces `S=16` separate `pv[j:j+1]` `SliceBackward0` nodes (which allocate 16x 3.76 GB zero-memsets
    + 15x 3.76 GB `aten::add_` = ~36.5 ms/step wasted on D=2048!) with ONE single `torch.cat(grads, dim=0)`!
    """

    @staticmethod
    def forward(ctx: Any, pv: torch.Tensor) -> tuple[torch.Tensor, ...]:
        ctx.S = int(pv.shape[0])
        ctx.shape = tuple(pv.shape)
        ctx.dtype = pv.dtype
        ctx.device = pv.device
        return tuple(pv[j : j + 1] for j in range(ctx.S))

    @staticmethod
    def backward(ctx: Any, *grads: torch.Tensor | None):
        if all(g is None for g in grads):
            return None
        parts = [
            g if g is not None else torch.zeros((1, ctx.shape[1], ctx.shape[2]), device=ctx.device, dtype=ctx.dtype)
            for g in grads
        ]
        return torch.cat(parts, dim=0)


class _CausalInputInjectFn(torch.autograd.Function):
    """Add `dx_embed` to `x_sp[:, 1:]` (or `[:, -1:]` when `query_slot_only`) with ZERO `SliceBackward0`."""

    @staticmethod
    def forward(ctx: Any, x_sp: torch.Tensor, dx_embed: torch.Tensor, query_slot_only: bool) -> torch.Tensor:
        ctx.query_slot_only = bool(query_slot_only)
        out = x_sp.clone()
        if query_slot_only:
            out[:, -1:].add_(dx_embed)
        else:
            out[:, 1:].add_(dx_embed)
        return out

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor):
        g_x = grad_out if ctx.needs_input_grad[0] else None
        if ctx.needs_input_grad[1]:
            g_dx = grad_out[:, -1:] if ctx.query_slot_only else grad_out[:, 1:]
        else:
            g_dx = None
        return g_x, g_dx, None


class _CatPrefixFn(torch.autograd.Function):
    """Concatenate `[regs, x_sp_flat]` along dim=1 with ZERO `SliceBackward0`."""

    @staticmethod
    def forward(ctx: Any, regs: torch.Tensor, x_sp_flat: torch.Tensor) -> torch.Tensor:
        ctx.prefix_r = int(regs.shape[1])
        return torch.cat([regs, x_sp_flat], dim=1)

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor):
        r = ctx.prefix_r
        g_r = grad_out[:, :r].contiguous() if ctx.needs_input_grad[0] else None
        g_sp = grad_out[:, r:].contiguous() if ctx.needs_input_grad[1] else None
        return g_r, g_sp


class _SplitPrefixFn(torch.autograd.Function):
    """Split unified `x_flat [B, R + L, D]` into `(regs, x_sp_flat)` with ZERO `SliceBackward0` zero-memsets."""

    @staticmethod
    def forward(ctx: Any, x_flat: torch.Tensor, prefix_r: int) -> tuple[torch.Tensor, torch.Tensor]:
        r = int(prefix_r)
        ctx.prefix_r = r
        ctx.shape = tuple(x_flat.shape)
        ctx.dtype = x_flat.dtype
        ctx.device = x_flat.device
        return x_flat[:, :r].contiguous(), x_flat[:, r:].contiguous()

    @staticmethod
    def backward(ctx: Any, g_r: torch.Tensor | None, g_sp: torch.Tensor | None):
        r = ctx.prefix_r
        B, L_tot, D = ctx.shape
        if g_r is None and g_sp is None:
            return None, None
        if g_r is None:
            g_r = torch.zeros((B, r, D), device=ctx.device, dtype=ctx.dtype)
        if g_sp is None:
            g_sp = torch.zeros((B, L_tot - r, D), device=ctx.device, dtype=ctx.dtype)
        return torch.cat([g_r, g_sp], dim=1), None


class _DropPrefixFn(torch.autograd.Function):
    """Extract spatial slice `x_flat[:, R:]` cleanly (allocates only `B*R*D` zeros in bwd, never `B*(R+L)*D`!)."""

    @staticmethod
    def forward(ctx: Any, x_flat: torch.Tensor, prefix_r: int) -> torch.Tensor:
        r = int(prefix_r)
        ctx.prefix_r = r
        return x_flat[:, r:].contiguous()

    @staticmethod
    def backward(ctx: Any, g_sp: torch.Tensor):
        zeros_r = torch.zeros((g_sp.shape[0], ctx.prefix_r, g_sp.shape[2]), device=g_sp.device, dtype=g_sp.dtype)
        return torch.cat([zeros_r, g_sp], dim=1), None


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
    query_slot_only: bool = False,
) -> tuple[dict[str, Any] | None, list[torch.Tensor], torch.Tensor]:
    """Run one complete trunk pass of `CorrHyena4DV3` (Pass 1 with `prev=None`, or Pass >= 2 with ALF feedback).

    - When `prev is None` (Pass 1): preserves `VOSHybridBlock.forward_5d_pending(..., defer_output_residual=True,
      return_x_in_sum=True)` (`S14 L2` cross-block deferred residual + `Gluon v2` + `Opt2 FP8 h_pre` +
      `Wave-13 TMA MXFP8` + `NVFP4 QKV` + `fused_add_cat_prefix` 100% intact!), extracting exact
      `f_mix = out_base - x_in_5d` and `f_mlp = out_delta` slots with zero extra trunk fusion breaks!
    - When `prev is not None` (Pass >= 2 or 1-pass streaming carry): uses fused `sm_103` ALF kernels
      (`S_ELIG=1` pre-averaged `alf_win4` + `ALF-CMM-Sink` + optional `query_slot_only` `f_{t-1} -> W-1` carry
      for `--mem-policy spread`).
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

    taps: list[torch.Tensor] = []
    tap_set = set(model.tap_indices)
    n_blocks = len(model.blocks)
    v0: torch.Tensor | None = None
    slots: list[torch.Tensor] = []

    # ---- Fast Pass-1 path (`prev is None`): preserve full `forward_5d_pending` (`S14 L2` + Gluon/Opt2/Wave13)! ----
    if prev is None:
        x_5d = x_init
        pending_res: torch.Tensor | None = None
        regs = regs_init

        for b_idx, blk in enumerate(model.blocks):
            orig_blk = getattr(blk, "_orig_mod", blk)
            blk_kind = getattr(orig_blk, "kind", "H")
            need_v0 = bool(model.use_value_resid and (b_idx == model.first_a_idx))
            pass_vis = mid_vis_gate is not None and getattr(orig_blk, "_gdn2_accepts_vis", False)
            pass_occ = mid_occ_logit is not None and getattr(orig_blk, "_gdn2_accepts_occ_freeze", False)
            pass_sal = mid_salience_map is not None and getattr(orig_blk, "_fa_accepts_salience", False)
            use_regs_here = regs is not None and blk_kind != "H" and not getattr(orig_blk, "causal_temporal", False)

            if hasattr(orig_blk, "forward_5d_pending"):
                regs_arg = regs if use_regs_here else None
                res_p = orig_blk.forward_5d_pending(
                    x_5d,
                    pending_res,
                    prompt_mask=(prompt_mask if blk_kind in ("H", "Y") else None),
                    registers=regs_arg,
                    v0_resid=v0,
                    vis_gate=(mid_vis_gate if pass_vis else None),
                    occ_logit=(mid_occ_logit if pass_occ else None),
                    salience_map=(mid_salience_map if pass_sal else None),
                    return_kv=need_v0,
                    defer_output_residual=True,
                    return_x_in_sum=True,
                )
                if regs_arg is not None:
                    if need_v0:
                        out_pair, regs, kv_m, x_in_5d = res_p
                        if kv_m is not None:
                            v0 = kv_m[1]
                    else:
                        out_pair, regs, x_in_5d = res_p
                else:
                    if need_v0:
                        out_pair, kv_m, x_in_5d = res_p
                        if kv_m is not None:
                            v0 = kv_m[1]
                    else:
                        out_pair, x_in_5d = res_p
                out_base_5d, out_delta_5d = out_pair
                if collect_slots:
                    slots.append((out_base_5d - x_in_5d).reshape(B, T, N_sp, C_dim))
                    slots.append(out_delta_5d.reshape(B, T, N_sp, C_dim))
                x_5d = out_base_5d
                pending_res = out_delta_5d
            else:
                if pending_res is not None:
                    x_5d = x_5d + pending_res
                    pending_res = None
                x_sp_tmp = x_5d.reshape(B, T, N_sp, C_dim)
                res_m = orig_blk.forward_mixer_delta_5d(
                    x_5d,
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
                x_sp_tmp = x_sp_tmp + f_mix
                if collect_slots:
                    slots.append(f_mix)
                h_sp_norm = orig_blk.norm2(x_sp_tmp)
                f_mlp = orig_blk.forward_mlp_delta_normed(h_sp_norm.reshape(B, L_tok, C_dim)).reshape(B, T, N_sp, C_dim)
                if collect_slots:
                    slots.append(f_mlp)
                x_5d = (x_sp_tmp + f_mlp).reshape(B, T, Hp, Wp, C_dim)

            # Flush deferred residual only when needed by MidPointRequery, taps, or final block!
            need_mid = b_idx == model.mid_requery_idx and (model.mid_corr_block is not None or model.cutie_drm is not None)
            if need_mid or (b_idx in tap_set) or (b_idx == n_blocks - 1):
                if pending_res is not None:
                    x_5d = x_5d + pending_res
                    pending_res = None

            if need_mid:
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

            if b_idx in tap_set:
                taps.append(model.norm_f(x_5d) if b_idx == n_blocks - 1 else x_5d)

        z_top = x_5d.reshape(B, T, N_sp, C_dim)
    else:
        # ---- Pass >= 2 / Streaming ALF-injected trunk path (ZERO `cat`/`split`/`SliceBackward0` across register blocks!) ----
        x_sp: torch.Tensor | None = x_init.reshape(B, T, N_sp, C_dim)
        if dx_embed is not None and T > 1:
            x_sp = _CausalInputInjectFn.apply(x_sp, dx_embed, bool(query_slot_only))
        regs = regs_init
        x_flat: torch.Tensor | None = None
        last_x_sp_for_ztop: torch.Tensor | None = None

        for b_idx, blk in enumerate(model.blocks):
            orig_blk = getattr(blk, "_orig_mod", blk)
            blk_kind = getattr(orig_blk, "kind", "H")
            need_v0 = bool(model.use_value_resid and (b_idx == model.first_a_idx))
            pass_vis = mid_vis_gate is not None and getattr(orig_blk, "_gdn2_accepts_vis", False)
            pass_occ = mid_occ_logit is not None and getattr(orig_blk, "_gdn2_accepts_occ_freeze", False)
            pass_sal = mid_salience_map is not None and getattr(orig_blk, "_fa_accepts_salience", False)

            j_mix = 2 * b_idx
            j_mlp = 2 * b_idx + 1
            raw_n2_eps = getattr(orig_blk.norm2, "eps", 1e-6)
            norm2_eps_f = 1e-6 if raw_n2_eps is None else float(raw_n2_eps)

            has_regs = (x_flat is not None) or (regs is not None and R > 0)
            use_regs_here = has_regs and blk_kind != "H" and not getattr(orig_blk, "causal_temporal", False)

            if use_regs_here and (not query_slot_only):
                # Unified `[B, R + L_tok, D]` fast path: ZERO per-block `torch.cat`/`split` (`SliceBackward0`)!
                if x_flat is None:
                    assert regs is not None and x_sp is not None
                    x_flat = _CatPrefixFn.apply(regs, x_sp.reshape(B, L_tok, C_dim))
                    regs = None
                    x_sp = None

                # ---- Sublayer 2*b_idx: Mixer ----
                h_flat = alf.mix_sublayer(
                    j_mix,
                    x_flat,
                    pv,
                    ps,
                    norm_weight=None,
                    prefix_r=R,
                    spatial_tn=(T, N_sp),
                )
                res_m = orig_blk.forward_mixer_delta_flat_registers(
                    h_flat,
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
                x_flat = x_flat + mix_cat
                if collect_slots:
                    slots.append(mix_cat[:, R:].reshape(B, T, N_sp, C_dim))

                # ---- Sublayer 2*b_idx + 1: MLP (fuses ALF mix + CMM-Sink + Pre-RMSNorm2 across [regs | spatial]!) ----
                h_flat_norm = alf.mix_sublayer(
                    j_mlp,
                    x_flat,
                    pv,
                    ps,
                    norm_weight=orig_blk.norm2.weight,
                    norm_eps=norm2_eps_f,
                    prefix_r=R,
                    spatial_tn=(T, N_sp),
                )
                mlp_cat = orig_blk.forward_mlp_delta_normed(h_flat_norm)
                x_flat = x_flat + mlp_cat
                if collect_slots:
                    slots.append(mlp_cat[:, R:].reshape(B, T, N_sp, C_dim))
            else:
                # Unpack if transitioning from unified register blocks into a spatial-only (`H` or `query_slot_only`) block
                if x_flat is not None:
                    regs, x_sp_flat_u = _SplitPrefixFn.apply(x_flat, R)
                    x_sp = x_sp_flat_u.reshape(B, T, N_sp, C_dim)
                    x_flat = None
                assert x_sp is not None

                # ---- Sublayer 2*b_idx: Mixer ----
                if query_slot_only:
                    h_mix_sp = alf.mix_query_slot_only(j_mix, x_sp, pv, ps, norm_weight=None)
                else:
                    h_mix_sp = alf.mix_sublayer(j_mix, x_sp, pv, ps, norm_weight=None)

                if use_regs_here:
                    assert regs is not None
                    h_cat = _CatPrefixFn.apply(regs, h_mix_sp.reshape(B, L_tok, C_dim))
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
                    mix_r, mix_sp_flat = _SplitPrefixFn.apply(mix_cat, R)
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

                # ---- Sublayer 2*b_idx + 1: MLP ----
                if query_slot_only:
                    h_sp_norm = alf.mix_query_slot_only(
                        j_mlp,
                        x_sp,
                        pv,
                        ps,
                        norm_weight=orig_blk.norm2.weight,
                        norm_eps=norm2_eps_f,
                    )
                else:
                    h_sp_norm = alf.mix_sublayer(
                        j_mlp,
                        x_sp,
                        pv,
                        ps,
                        norm_weight=orig_blk.norm2.weight,
                        norm_eps=norm2_eps_f,
                    )

                if use_regs_here:
                    assert regs is not None
                    h_reg_norm = orig_blk.norm2(regs)
                    h_mlp_in = _CatPrefixFn.apply(h_reg_norm, h_sp_norm.reshape(B, L_tok, C_dim))
                    mlp_cat = orig_blk.forward_mlp_delta_normed(h_mlp_in)
                    mlp_r, mlp_sp_flat = _SplitPrefixFn.apply(mlp_cat, R)
                    regs = regs + mlp_r
                    f_mlp = mlp_sp_flat.reshape(B, T, N_sp, C_dim)
                else:
                    f_mlp = orig_blk.forward_mlp_delta_normed(h_sp_norm.reshape(B, L_tok, C_dim)).reshape(B, T, N_sp, C_dim)

                x_sp = x_sp + f_mlp
                if collect_slots:
                    slots.append(f_mlp)

            # ---- MidPointRequery (after block mid_requery_idx = 3) ----
            if b_idx == model.mid_requery_idx and (model.mid_corr_block is not None or model.cutie_drm is not None):
                if x_flat is not None:
                    regs, x_sp_flat_m = _SplitPrefixFn.apply(x_flat, R)
                    x_sp = x_sp_flat_m.reshape(B, T, N_sp, C_dim)
                    x_flat = None
                assert x_sp is not None
                x_5d = x_sp.reshape(B, T, Hp, Wp, C_dim)
                log_g_d = None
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
                if x_flat is not None:
                    x_sp_tap = _DropPrefixFn.apply(x_flat, R).reshape(B, T, N_sp, C_dim)
                    if b_idx == n_blocks - 1:
                        last_x_sp_for_ztop = x_sp_tap
                else:
                    assert x_sp is not None
                    x_sp_tap = x_sp
                x_tap_5d = x_sp_tap.reshape(B, T, Hp, Wp, C_dim)
                taps.append(model.norm_f(x_tap_5d) if b_idx == n_blocks - 1 else x_tap_5d)

        # Pre-norm_f final residual state `z_top` (exact §A.2: state after last block before final norm)
        if last_x_sp_for_ztop is not None:
            z_top = last_x_sp_for_ztop
        elif x_flat is not None:
            z_top = _DropPrefixFn.apply(x_flat, R).reshape(B, T, N_sp, C_dim)
        else:
            assert x_sp is not None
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
    alf_external_prev: tuple[list[torch.Tensor], torch.Tensor] | None = None,
    alf_query_prev: tuple[list[torch.Tensor], torch.Tensor] | None = None,
    alf_return_slots: bool = False,
) -> dict[str, Any]:
    """Patched `CorrHyena4DV3.forward` with Attention Latent Feedback (`arXiv:2611.31154`).

    Walnut Gen-20A integration features:
      - **(a) `DDP(static_graph=True)` Start25 dummy touch:** When `alf.active == False` during training,
        adds exact `0.0 * sum(p)` into `out['mask_logits']` so all ALF params stay in the static graph!
      - **(c) 1-pass streaming `f_{t-1} -> query slot W-1` carry (`--mem-policy spread`):** Pass
        `alf_query_prev=(slots_{t-1}, z_top_{t-1})` (`[B, 1, N, D]`) and `alf_return_slots=True` to
        inject true `t-1 -> t` strictly into query slot `W-1` at `~1–3%` eval cost without touching
        non-adjacent `dt ~ 20` memory slots or paying `1.8x` for `eval_passes=2`!
      - **Full-window 1-pass carry:** Pass `alf_external_prev=(prev_slots [B, T-1, N, D], prev_z_top)`
        for consecutive sliding windows.
    """
    alf: AttentionLatentFeedback | None = getattr(self, "alf", None)
    if alf is None or not alf.active or alf.cfg.mode == "none":
        orig_fwd = getattr(self, "_alf_orig_forward")
        out_plain = orig_fwd(
            frames_rgb,
            prompt_mask,
            return_aux=return_aux,
            valid_objects=valid_objects,
            id_perm=id_perm,
        )
        # Walnut Gen-20A Fix (a): keep every ALF parameter in the autograd graph during Start25
        # inactive steps so `8-GPU DDP(static_graph=True)` never trips on unused parameters!
        if alf is not None and self.training and torch.is_grad_enabled() and isinstance(out_plain, dict):
            ml = out_plain.get("mask_logits")
            if isinstance(ml, torch.Tensor):
                out_plain["mask_logits"] = ml + alf.zero_touch_for_ddp(dtype=ml.dtype, device=ml.device)
        return out_plain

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

    # Walnut Gen-20A Fix (c): 1-pass streaming `f_{t-1} -> query slot W-1` carry (`--mem-policy spread`)!
    if alf_query_prev is not None and not self.training:
        q_slots, q_z_top = alf_query_prev
        prev_q = alf.prepare_single_frame_state(q_slots, q_z_top) if T > 1 else None
        out_q, slots_out, z_top_out = _run_corrgdn2_trunk_pass(
            self,
            x_init,
            regs_init,
            pre,
            prompt_mask,
            return_aux=return_aux,
            alf=alf,
            prev=prev_q,
            collect_slots=bool(alf_return_slots),
            run_decoder=True,
            frames_rgb=frames_rgb,
            H=H,
            W=W,
            query_slot_only=True,
        )
        assert out_q is not None
        if alf_return_slots:
            out_q["alf_slots"] = slots_out
            out_q["alf_z_top"] = z_top_out
        return out_q

    # Fast 1-pass streaming eval path using externally carried full-window predecessor slots!
    if alf_external_prev is not None and not self.training:
        prev_slots, prev_z_top = alf_external_prev
        prev = alf.prepare_feedback_inputs(prev_slots, prev_z_top, already_shifted=True) if T > 1 else None
        out_stream, slots_out, z_top_out = _run_corrgdn2_trunk_pass(
            self,
            x_init,
            regs_init,
            pre,
            prompt_mask,
            return_aux=return_aux,
            alf=alf,
            prev=prev,
            collect_slots=bool(alf_return_slots),
            run_decoder=True,
            frames_rgb=frames_rgb,
            H=H,
            W=W,
            query_slot_only=False,
        )
        assert out_stream is not None
        if alf_return_slots:
            out_stream["alf_slots"] = slots_out
            out_stream["alf_z_top"] = z_top_out
        return out_stream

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
            collect_slots=(n_passes > 1 or bool(alf_return_slots)),
            run_decoder=need_p1_dec,
            frames_rgb=frames_rgb,
            H=H,
            W=W,
        )
    if n_passes == 1:
        assert out_p1 is not None
        if alf_return_slots:
            out_p1["alf_slots"] = slots
            out_p1["alf_z_top"] = z_top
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
            collect_slots=(not is_last_pass or bool(alf_return_slots)),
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
    if alf_return_slots:
        out_final["alf_slots"] = slots
        out_final["alf_z_top"] = z_top
    return out_final


class ALFWindowCarryCache:
    """Zero-2x-overhead 1-pass ALF causal slot-carry cache for `eval_vos_streaming.py`.

    Works identically for:
      - **Mode A (`W=8`/`W=16` sliding window):** Given window frame indices `[idx_0, ..., idx_{T'-1}]`,
        fetches cached `(slots, z_top)` for every predecessor `idx_0 .. idx_{T'-2}` and passes them via
        `alf_external_prev` so each tick runs **1x single forward pass** (`0%` 2-pass overhead!).
        Stores per-view caches keyed by `(view_tag, frame_idx)` so `hflip` / `ms640` TTA views never cross-leak.
      - **Mode B (true frame-by-frame `causal_temporal=True`):** Keeps strictly the previous frame's
        `(slots_{t-1}, z_top_{t-1})` (`max_entries=1`), achieving exact `O(1)` memory & 1x frame encode/tick!
    """

    def __init__(self, *, max_entries_per_view: int | None = 64, store_on_cpu: bool = False) -> None:
        self.max_entries_per_view = max_entries_per_view
        self.store_on_cpu = bool(store_on_cpu)
        # view_tag -> {frame_idx: (list[Tensor (N, D)], Tensor (N, D))}
        self._views: dict[str, dict[int, tuple[list[torch.Tensor], torch.Tensor]]] = {}
        self._order: dict[str, list[int]] = {}
        self.hits: int = 0
        self.misses: int = 0

    def reset(self) -> None:
        self._views.clear()
        self._order.clear()
        self.hits = 0
        self.misses = 0

    def build_prev_for_window(
        self,
        window_frame_indices: list[list[int]],  # B lists of T' frame indices
        *,
        view_tag: str = "orig",
        device: torch.device | str = "cuda",
        dtype: torch.dtype | None = None,
    ) -> tuple[list[torch.Tensor], torch.Tensor] | None:
        """Assemble `(prev_slots [2L x (B, T'-1, N, D)], prev_z_top [B, T'-1, N, D])` if 100% cached, else `None`."""
        B = len(window_frame_indices)
        if B == 0:
            return None
        T_win = len(window_frame_indices[0])
        if T_win <= 1:
            return None
        vmap = self._views.get(view_tag)
        if not vmap:
            self.misses += 1
            return None

        # Verify 100% predecessor hit rate across all B windows & slots 0..T'-2
        for b in range(B):
            if len(window_frame_indices[b]) != T_win:
                self.misses += 1
                return None
            for k in range(T_win - 1):
                if window_frame_indices[b][k] not in vmap:
                    self.misses += 1
                    return None

        n_slots = len(vmap[window_frame_indices[0][0]][0])
        slot_batches: list[list[torch.Tensor]] = [[] for _ in range(n_slots)]
        z_batches: list[torch.Tensor] = []
        for b in range(B):
            per_s: list[list[torch.Tensor]] = [[] for _ in range(n_slots)]
            per_z: list[torch.Tensor] = []
            for k in range(T_win - 1):
                s_k, z_k = vmap[window_frame_indices[b][k]]
                for j in range(n_slots):
                    per_s[j].append(s_k[j])
                per_z.append(z_k)
            for j in range(n_slots):
                slot_batches[j].append(torch.stack(per_s[j], dim=0))  # [T'-1, N, D]
            z_batches.append(torch.stack(per_z, dim=0))  # [T'-1, N, D]

        prev_slots = [
            torch.stack(slot_batches[j], dim=0).to(device=device, dtype=dtype, non_blocking=True)
            for j in range(n_slots)
        ]
        prev_z = torch.stack(z_batches, dim=0).to(device=device, dtype=dtype, non_blocking=True)
        self.hits += 1
        return prev_slots, prev_z

    def build_query_prev(
        self,
        prev_frame_indices: list[int],  # B true t-1 frame indices for query slot W-1 (`--mem-policy spread`)
        *,
        view_tag: str = "orig",
        device: torch.device | str = "cuda",
        dtype: torch.dtype | None = None,
    ) -> tuple[list[torch.Tensor], torch.Tensor] | None:
        """Walnut Gen-20A Fix (c): assemble true `f_{t-1}` `[B, 1, N, D]` state solely for query slot `W-1`."""
        vmap = self._views.get(view_tag)
        if not vmap or not prev_frame_indices:
            self.misses += 1
            return None
        for fid in prev_frame_indices:
            if int(fid) not in vmap:
                self.misses += 1
                return None
        n_slots = len(vmap[int(prev_frame_indices[0])][0])
        q_slots = [
            torch.stack([vmap[int(fid)][0][j] for fid in prev_frame_indices], dim=0)
            .unsqueeze(1)
            .to(device=device, dtype=dtype, non_blocking=True)
            for j in range(n_slots)
        ]
        q_z = (
            torch.stack([vmap[int(fid)][1] for fid in prev_frame_indices], dim=0)
            .unsqueeze(1)
            .to(device=device, dtype=dtype, non_blocking=True)
        )
        self.hits += 1
        return q_slots, q_z

    def update_from_window_out(
        self,
        window_frame_indices: list[list[int]],  # B lists of T' frame indices
        out: dict[str, Any],
        *,
        view_tag: str = "orig",
        pinned_frame_idx: int | None = None,
        store_slots_positions: list[int] | None = None,
    ) -> None:
        """Cache `(slots, z_top)` for newly scored frame(s) from `out['alf_slots']` / `out['alf_z_top']`."""
        slots_out = out.get("alf_slots")
        z_out = out.get("alf_z_top")
        if slots_out is None or z_out is None:
            return
        vmap = self._views.setdefault(view_tag, {})
        order = self._order.setdefault(view_tag, [])
        T_win = int(z_out.shape[1])
        pos_list = store_slots_positions if store_slots_positions is not None else [T_win - 1]
        for b, fids in enumerate(window_frame_indices):
            for pos in pos_list:
                fid = int(fids[pos])
                s_entry = [
                    (s[b, pos].detach().to("cpu") if self.store_on_cpu else s[b, pos].detach().clone())
                    for s in slots_out
                ]
                z_entry = z_out[b, pos].detach().to("cpu") if self.store_on_cpu else z_out[b, pos].detach().clone()
                if fid not in vmap:
                    order.append(fid)
                vmap[fid] = (s_entry, z_entry)
        if self.max_entries_per_view is not None and len(vmap) > self.max_entries_per_view:
            while len(vmap) > self.max_entries_per_view and order:
                evict_fid = order.pop(0)
                if pinned_frame_idx is not None and evict_fid == pinned_frame_idx:
                    order.append(evict_fid)
                    if len(order) == 1:
                        break
                    continue
                vmap.pop(evict_fid, None)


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
