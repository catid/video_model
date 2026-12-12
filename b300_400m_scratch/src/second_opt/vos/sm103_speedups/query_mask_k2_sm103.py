"""Cleanroom Blackwell (`sm_103`) isolated Query/Mask K=2 iterative refiner drop-in for `H4-K4`.

Ported verbatim from `gemini1` (`6b0bd38` + `looped_moe_128m.py`) into `second_opt.vos.sm103_speedups`
with zero external/lab dependencies. Composes cleanly with `sm103_loss_corr_pack`, `sm103_trunk_pack`
(including Priority 5b root scope), `hyena_a_to_h_and_seam_fusions` (G1), `gmoe_bf16_align128_bwd_dw` (G4),
`apply_regional_compile`, `compile_walnut_h4k4_g3_regions(cudagraphs=True)`, and `VOSLossQ4Gen20D`.
"""

from __future__ import annotations

import contextlib
from dataclasses import asdict, dataclass
import math
import types
from typing import Any, Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

from second_opt.vos import models as _so_models
from second_opt.vos.models import RMSNorm
from second_opt.vos.sm103_speedups import hyena_a_to_h_and_seam_fusions as _g1



@dataclass
class QueryMaskRefinerConfig:
    """Configuration for Walnut Request #4 lightweight `K=2..3` Query/Mask-Token Iterative Refinement (`CutieDRMLayer`/`IC2` style)."""

    arm: str = "h4k4_query_mask_k3"
    num_queries: int = 16  # Q=16 (8 FG/object + 8 distractor/background)
    n_fg: int | None = None  # Defaults to num_queries // 2
    d_q: int = 256  # Query & key dim (auto-clamped <= d_model on mini CPU models)
    num_heads: int = 4  # Attention heads in cross-attn, self-attn, and spatial read-back
    ffn_mult: int = 2  # SwiGLU FFN expansion: D_q=256 -> 512 -> 256
    loop_k: int = 3  # Configurable K in {1, 2, 3}
    out_gate_init: float = 0.0  # Exact 0.0 => 0.00e+00 Step-0 identity vs h4k4_untied_8l!
    delta_gate_init: float = 0.0  # Zero-init per-iter residual output gate for saddle-point-free convergence!
    coarse_loss_weight: float = 0.15  # Lightweight BCE+Dice aux supervision on qm_coarse_logits
    eps: float = 1e-6

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _disable_autocast_ctx(device: torch.device) -> contextlib.AbstractContextManager[Any]:
    """Return `autocast(enabled=False)` for real compute devices, or `nullcontext()` for `meta`."""
    if device.type in ("cuda", "cpu", "xpu", "mps"):
        return torch.amp.autocast(device_type=device.type, enabled=False)
    return contextlib.nullcontext()


class QueryMaskRefinerLoop(nn.Module):
    """Lightweight weight-tied `K=2..3` query/mask iterative refiner (`CutieDRMLayer`/`IC2` style) + `O(1)` online video state.

    Attached cleanly onto `CorrHyena4DV3` as `model.qm_refiner` (after `norm_f`, before `decoder`):
      - Maintains `Q = 16` learnable queries (`8` FG/object + `8` distractor/background, dim `D_q = 256`)
        seeded via prompt-conditioned `t=0` FG readout + hard-negative BG readout.
      - Doubles as a fixed-size `O(1)` online video object+distractor state (`online_state: [B, Q, D_q]`)
        via causal per-frame recurrent gated state carry: `q_t = (1 - g_t) * q_{t-1} + g_t * q_t_refined`.
      - Pre-projects spatial trunk features ONCE outside the loop (`k_sp, v_sp: [B, T, Hp*Wp, D_q]`).
      - Runs weight-tied `K in {1, 2, 3}` iterations with untied per-iter `RMSNorm[k]`, `step_embed[k]`,
        and zero-init per-iter residual gate `delta_gate[k]`:
          1. Mask-guided Cross-Attention (`Q=16` queries <- `Hp*Wp` spatial tokens weighted by `sigmoid(coarse_mask_logits)`),
          2. Query-to-Query Self-Attention (`16 x 16` object vs distractor competition),
          3. Query SwiGLU FFN (`D_q=256 -> 512 -> 256`),
          4. Coarse Mask Logit Refinement (`coarse_mask_logits += scale[k] * mask_head(q_fg, q_bg, k_sp)`).
      - Writes a zero-initialized channel-gated spatial residual `x_top_refined = x_top + out_gate * proj_out(readout)`
        so Step-0 output is BIT-EXACT (`0.00e+00`) vs `h4k4_untied_8l`, while returning `qm_coarse_logits`
        (`[B, T, 1, Hp, Wp]`) for lightweight BCE+Dice supervision and `qm_online_state` (`[B, Q, D_q]`).
    """

    def __init__(
        self,
        d_model: int,
        cfg: QueryMaskRefinerConfig,
        *,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        q_total = int(cfg.num_queries)
        if q_total < 2:
            raise ValueError(f"QueryMaskRefinerLoop requires num_queries >= 2, got {q_total}")
        n_fg = int(cfg.n_fg) if cfg.n_fg is not None else (q_total // 2)
        n_bg = q_total - n_fg
        if n_fg < 1 or n_bg < 1:
            raise ValueError(f"QueryMaskRefinerLoop requires n_fg >= 1 and n_bg >= 1, got ({n_fg}, {n_bg})")
        loop_k = int(cfg.loop_k)
        if loop_k < 1:
            raise ValueError(f"QueryMaskRefinerLoop requires loop_k >= 1, got {loop_k}")

        self.cfg = cfg
        self.d_model = int(d_model)
        self.num_queries = q_total
        self.n_fg = n_fg
        self.n_bg = n_bg
        self.d_q = min(int(cfg.d_q), self.d_model)
        # Largest head count <= cfg.num_heads that divides d_q cleanly
        eff_heads = max(1, min(int(cfg.num_heads), self.d_q))
        while eff_heads > 1 and (self.d_q % eff_heads) != 0:
            eff_heads -= 1
        self.num_heads = eff_heads
        self.head_dim = self.d_q // self.num_heads
        self.ffn_hidden = max(self.d_q, int(cfg.ffn_mult) * self.d_q)
        self.num_step_slots = loop_k
        self.active_loop_k = loop_k
        self.coarse_loss_weight = float(cfg.coarse_loss_weight)
        eps = float(cfg.eps)

        dev_ctx = torch.device(device) if device is not None else contextlib.nullcontext()
        with dev_ctx:
            # 1. Pre-loop spatial projections (run ONCE outside the K-loop!)
            self.sp_k_proj = nn.Linear(self.d_model, self.d_q, bias=False)
            self.sp_k_norm = RMSNorm(self.d_q, eps=eps)
            self.sp_v_proj = nn.Linear(self.d_model, self.d_q, bias=False)

            # 2. Learnable base queries `[1, Q, D_q]` + distractor hard-negative similarity bias
            self.base_queries = nn.Parameter(torch.empty((1, self.num_queries, self.d_q), dtype=torch.float32))
            self.bg_sim_bias = nn.Parameter(torch.tensor(2.0, dtype=torch.float32))

            # 3. Weight-tied shared loop layers (cross-attn, self-attn, SwiGLU FFN)
            self.ca_q = nn.Linear(self.d_q, self.d_q, bias=False)
            self.ca_o = nn.Linear(self.d_q, self.d_q, bias=False)
            self.mask_attn_bias_scale = nn.Parameter(torch.ones((2,), dtype=torch.float32))

            self.sa_q = nn.Linear(self.d_q, self.d_q, bias=False)
            self.sa_k = nn.Linear(self.d_q, self.d_q, bias=False)
            self.sa_v = nn.Linear(self.d_q, self.d_q, bias=False)
            self.sa_o = nn.Linear(self.d_q, self.d_q, bias=False)

            self.ffn_w1 = nn.Linear(self.d_q, self.ffn_hidden, bias=False)
            self.ffn_w3 = nn.Linear(self.d_q, self.ffn_hidden, bias=False)
            self.ffn_w2 = nn.Linear(self.ffn_hidden, self.d_q, bias=False)

            # 4. Untied per-iteration norms, step embeddings, zero-init delta_gate, and mask delta scales
            self.step_embeds = nn.Parameter(
                torch.empty((self.num_step_slots, 1, self.num_queries, self.d_q), dtype=torch.float32)
            )
            self.norm_ca_q = nn.ModuleList([RMSNorm(self.d_q, eps=eps) for _ in range(self.num_step_slots)])
            self.norm_sa = nn.ModuleList([RMSNorm(self.d_q, eps=eps) for _ in range(self.num_step_slots)])
            self.norm_ffn = nn.ModuleList([RMSNorm(self.d_q, eps=eps) for _ in range(self.num_step_slots)])
            self.delta_gates = nn.Parameter(
                torch.full((self.num_step_slots, self.d_q), float(cfg.delta_gate_init), dtype=torch.float32)
            )
            self.mask_step_scales = nn.Parameter(
                torch.full((self.num_step_slots,), 0.5 / float(max(1, self.num_step_slots)), dtype=torch.float32)
            )

            # 5. Coarse mask logit head (exclusive FG vs Distractor margin)
            self.mask_q_norm = RMSNorm(self.d_q, eps=eps)
            self.mask_q_proj = nn.Linear(self.d_q, self.d_q, bias=False)
            slot_w_init = torch.cat(
                [
                    torch.full((self.n_fg,), 1.0 / float(self.n_fg), dtype=torch.float32),
                    torch.full((self.n_bg,), -1.0 / float(self.n_bg), dtype=torch.float32),
                ],
                dim=0,
            )
            self.mask_slot_weights = nn.Parameter(slot_w_init)
            self.mask_scale = nn.Parameter(torch.tensor(1.0, dtype=torch.float32))
            self.mask_bias = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
            self.mask_out_scale = nn.Parameter(torch.tensor(0.5, dtype=torch.float32))

            # 6. Causal per-frame recurrent gated state update: `q_t = (1 - g_t) * q_{t-1} + g_t * q_t_refined`
            self.state_norm_prev = RMSNorm(self.d_q, eps=eps)
            self.state_norm_new = RMSNorm(self.d_q, eps=eps)
            self.state_gate_proj = nn.Linear(2 * self.d_q, self.d_q, bias=True)

            # 7. Spatial read-back (`pixels <- queries` + refined mask prob) & zero-init output gate
            self.p2q_norm = RMSNorm(self.d_q, eps=eps)
            self.p2q_k_proj = nn.Linear(self.d_q, self.d_q, bias=False)
            self.p2q_v_proj = nn.Linear(self.d_q, self.d_q, bias=False)
            self.mask_to_readout = nn.Linear(1, self.d_q, bias=True)
            self.p2q_out_norm = RMSNorm(self.d_q, eps=eps)
            self.sp_out_proj = nn.Linear(self.d_q, self.d_model, bias=False)
            self.out_gate = nn.Parameter(
                torch.full((self.d_model,), float(cfg.out_gate_init), dtype=torch.float32)
            )

        self._init_weights()
        self._retag_params()

    def _init_weights(self) -> None:
        if self.sp_k_proj.weight.is_meta:
            return
        with torch.no_grad():
            std_sp = min(0.02, 1.0 / math.sqrt(float(self.d_model)))
            std_q = min(0.02, 1.0 / math.sqrt(float(self.d_q)))
            nn.init.normal_(self.sp_k_proj.weight, std=std_sp)
            nn.init.normal_(self.sp_v_proj.weight, std=std_sp)
            nn.init.normal_(self.base_queries, std=0.02)
            nn.init.normal_(self.step_embeds, std=0.02)

            for lin in (self.ca_q, self.ca_o, self.sa_q, self.sa_k, self.sa_v, self.sa_o, self.mask_q_proj, self.p2q_k_proj, self.p2q_v_proj):
                nn.init.normal_(lin.weight, std=std_q)
            nn.init.normal_(self.ffn_w1.weight, std=std_q)
            nn.init.normal_(self.ffn_w3.weight, std=std_q)
            nn.init.normal_(self.ffn_w2.weight, std=min(0.02, 1.0 / math.sqrt(float(self.ffn_hidden))))
            nn.init.normal_(self.state_gate_proj.weight, std=0.02)
            nn.init.zeros_(self.state_gate_proj.bias)
            nn.init.normal_(self.mask_to_readout.weight, std=0.02)
            nn.init.zeros_(self.mask_to_readout.bias)
            nn.init.normal_(self.sp_out_proj.weight, std=std_q)

    def _retag_params(self) -> None:
        """Tag all norms/gates/queries/1D/step_embeds/recurrent-gate with `_no_weight_decay=True` & `_no_muon=True`.

        Survives `.to()` / `.to_empty()` via `_apply()`, guaranteeing 100% clean `partition_vos_model`
        routing (ZERO leaks into trunk `matrix_params`; norms/gates/queries strictly on C-AdamW `wd=0.0`).
        """
        no_muon_no_wd: list[nn.Parameter] = [
            self.base_queries,
            self.bg_sim_bias,
            self.mask_attn_bias_scale,
            self.step_embeds,
            self.delta_gates,
            self.mask_step_scales,
            self.mask_slot_weights,
            self.mask_scale,
            self.mask_bias,
            self.mask_out_scale,
            self.out_gate,
            self.sp_k_norm.weight,
            self.mask_q_norm.weight,
            self.state_norm_prev.weight,
            self.state_norm_new.weight,
            self.state_gate_proj.weight,
            self.state_gate_proj.bias,
            self.p2q_norm.weight,
            self.mask_to_readout.weight,
            self.mask_to_readout.bias,
            self.p2q_out_norm.weight,
        ]
        for norm_list in (self.norm_ca_q, self.norm_sa, self.norm_ffn):
            for nm in norm_list:
                no_muon_no_wd.append(nm.weight)
        for p in no_muon_no_wd:
            p._no_weight_decay = True  # type: ignore[attr-defined]
            p._no_muon = True  # type: ignore[attr-defined]
            p._qm_refiner_param = True  # type: ignore[attr-defined]

        for p in self.parameters():
            p._qm_refiner_param = True  # type: ignore[attr-defined]

    def _apply(self, fn: Any, recurse: bool = True) -> "QueryMaskRefinerLoop":
        res = super()._apply(fn, recurse=recurse)
        self._retag_params()
        return res

    def reset_state(self) -> None:
        """Explicit no-op helper returning `None` to reset online video state (`online_state=None`)."""
        return None

    @contextlib.contextmanager
    def loop_k_context(self, k: int) -> Iterator[None]:
        """Exception-safe context manager to temporarily evaluate at loop depth `k in {1, 2, 3}`."""
        prev_k = int(self.active_loop_k)
        self.active_loop_k = int(k)
        try:
            yield
        finally:
            self.active_loop_k = prev_k

    def param_count(self) -> int:
        return sum(int(p.numel()) for p in self.parameters())

    def estimate_flops(self, T: int, Hp: int, Wp: int, loop_k: int | None = None) -> int:
        """Exact forward multiply-add (`2*M*N*K`) FLOPs for `B=1`, `T` frames, `(Hp, Wp)` spatial grid."""
        T_i = int(T)
        N = int(Hp) * int(Wp)
        D = self.d_model
        Dq = self.d_q
        Q = self.num_queries
        Ff = self.ffn_hidden
        K = self.active_loop_k if loop_k is None else int(loop_k)

        # 1. Pre-loop spatial K/V projections (`sp_k_proj`, `sp_v_proj`)
        flops = 2 * (2 * T_i * N * D * Dq)
        # 2. t=0 prompt init readout (`Q x N x Dq` logits + attn@V)
        flops += 2 * (2 * Q * N * Dq)
        # 3. Coarse mask head calls: init + K loop steps + 1 post-gate readout = (K + 2) calls per frame
        flops += (K + 2) * T_i * (2 * Q * Dq * Dq + 2 * Q * N * Dq)
        # 4. K weight-tied refinement iterations per frame
        #    (a) Cross-attn: ca_q + Q@K^T + P@V + ca_o
        ca_flops = 2 * (2 * Q * Dq * Dq) + 2 * (2 * Q * N * Dq)
        #    (b) Self-attn: sa_q/k/v/o + Q@K^T + P@V
        sa_flops = 4 * (2 * Q * Dq * Dq) + 2 * (2 * Q * Q * Dq)
        #    (c) SwiGLU FFN: w1, w3, w2
        ffn_flops = 3 * (2 * Q * Dq * Ff)
        flops += K * T_i * (ca_flops + sa_flops + ffn_flops)
        # 5. Causal temporal recurrent state gate (`2*Dq -> Dq` on `Q` queries per frame)
        flops += T_i * (2 * Q * (2 * Dq) * Dq)
        # 6. Spatial read-back (`p2q_k/v`, `N x Q` attn, `mask_to_readout`, `sp_out_proj`)
        flops += T_i * (2 * (2 * Q * Dq * Dq) + 2 * (2 * N * Q * Dq) + 2 * N * 1 * Dq + 2 * N * Dq * D)
        return int(flops)

    def _seed_queries_from_prompt(
        self,
        k0: torch.Tensor,
        v0: torch.Tensor,
        prompt_mask: torch.Tensor,
        Hp: int,
        Wp: int,
    ) -> torch.Tensor:
        """Seed `Q = n_fg + n_bg` initial queries from frame `t=0` `prompt_mask` and `(k0, v0)` (1px/empty/full safe)."""
        B, N, _ = k0.shape
        if prompt_mask.ndim == 3:
            pm = prompt_mask.unsqueeze(1)
        elif prompt_mask.ndim == 4 and prompt_mask.shape[1] > 1:
            pm = prompt_mask.amax(dim=1, keepdim=True)
        else:
            pm = prompt_mask

        with _disable_autocast_ctx(k0.device):
            pm_f = pm.float()
            if pm_f.shape[-2:] != (Hp, Wp):
                m0_max = F.adaptive_max_pool2d(pm_f, (Hp, Wp)).reshape(B, N)
            else:
                m0_max = pm_f.reshape(B, N)
            m0_fg = m0_max > 0.05
            has_fg = m0_fg.any(dim=-1, keepdim=True)  # [B, 1]
            has_bg = (~m0_fg).any(dim=-1, keepdim=True)  # [B, 1]

            k0_f = k0.float()
            v0_f = v0.float()
            q_base = self.base_queries.float().expand(B, -1, -1)
            q_fg_b = q_base[:, : self.n_fg]
            q_bg_b = q_base[:, self.n_fg :]
            sc = self.d_q ** -0.5

            # FG queries attend preferentially inside prompt FG region
            fg_logits = torch.bmm(q_fg_b, k0_f.transpose(1, 2)) * sc  # [B, n_fg, N]
            fg_logits = torch.where(has_fg.unsqueeze(1), fg_logits.masked_fill(~m0_fg.unsqueeze(1), -1e4), fg_logits)
            fg_attn = torch.softmax(fg_logits, dim=-1)
            q_fg_0 = q_fg_b + torch.bmm(fg_attn, v0_f) * has_fg.float().unsqueeze(-1)

            # Distractor/BG queries attend to high-similarity hard-negative BG tokens
            k0_n = F.normalize(k0_f, p=2.0, dim=-1, eps=1e-6)
            fg_w = m0_fg.float().unsqueeze(-1)
            fg_proto = F.normalize(
                (k0_n * fg_w).sum(dim=1, keepdim=True) / fg_w.sum(dim=1, keepdim=True).clamp_min(1e-4),
                p=2.0,
                dim=-1,
                eps=1e-6,
            )
            sim_bg = (k0_n * fg_proto).sum(dim=-1)  # [B, N]
            sim_bg = torch.where(has_fg, sim_bg, torch.zeros_like(sim_bg))
            bg_logits = (
                torch.bmm(q_bg_b, k0_f.transpose(1, 2)) * sc
                + self.bg_sim_bias.float() * sim_bg.unsqueeze(1)
            )
            bg_logits = torch.where(has_bg.unsqueeze(1), bg_logits.masked_fill(m0_fg.unsqueeze(1), -1e4), bg_logits)
            bg_attn = torch.softmax(bg_logits, dim=-1)
            q_bg_0 = q_bg_b + torch.bmm(bg_attn, v0_f) * has_bg.float().unsqueeze(-1)

            return torch.cat([q_fg_0, q_bg_0], dim=1)

    def _compute_mask_logits(self, q: torch.Tensor, k_sp_t: torch.Tensor) -> torch.Tensor:
        """Compute exclusive FG-vs-Distractor coarse mask logits `[B, 1, N]` from `(q [B,Q,Dq], k_sp_t [B,N,Dq])`."""
        m_q = self.mask_q_proj(self.mask_q_norm(q))  # [B, Q, Dq]
        with _disable_autocast_ctx(q.device):
            sc = self.d_q ** -0.5
            sim = torch.bmm(m_q.float(), k_sp_t.float().transpose(1, 2)) * sc  # [B, Q, N]
            sim_fg = sim[:, : self.n_fg, :]
            sim_bg = sim[:, self.n_fg :, :]
            fg_score = torch.logsumexp(sim_fg, dim=1) - math.log(float(self.n_fg))
            bg_score = torch.logsumexp(sim_bg, dim=1) - math.log(float(self.n_bg))
            sim_lin = (sim * self.mask_slot_weights.float().view(1, self.num_queries, 1)).sum(dim=1)
            logits = self.mask_scale.float() * (fg_score - bg_score) + sim_lin + self.mask_bias.float()
            return logits.unsqueeze(1)  # [B, 1, N] FP32

    def _cross_attn(
        self,
        q_normed: torch.Tensor,
        k_sp_t: torch.Tensor,
        v_sp_t: torch.Tensor,
        coarse_logits: torch.Tensor,
    ) -> torch.Tensor:
        """Mask-guided Cross-Attention (`Q=16` queries <- `N` pre-projected spatial tokens)."""
        B, Q, C = q_normed.shape
        N = k_sp_t.shape[1]
        H, Dh = self.num_heads, self.head_dim

        q_h = self.ca_q(q_normed).view(B, Q, H, Dh).transpose(1, 2)  # [B, H, Q, Dh]
        k_h = k_sp_t.view(B, N, H, Dh).transpose(1, 2)
        v_h = v_sp_t.view(B, N, H, Dh).transpose(1, 2)

        with _disable_autocast_ctx(q_normed.device):
            p_fg = torch.sigmoid(coarse_logits.float())  # [B, 1, N]
            bias_fg = torch.log(p_fg.clamp_min(1e-3)).expand(B, self.n_fg, N)
            bias_bg = torch.log((1.0 - p_fg).clamp_min(1e-3)).expand(B, self.n_bg, N)
            s_fg = self.mask_attn_bias_scale[0].float()
            s_bg = self.mask_attn_bias_scale[1].float()
            attn_bias = torch.cat([s_fg * bias_fg, s_bg * bias_bg], dim=1).unsqueeze(1)  # [B, 1, Q, N]

        y = F.scaled_dot_product_attention(
            q_h, k_h, v_h, attn_mask=attn_bias.to(dtype=q_h.dtype)
        )
        return self.ca_o(y.transpose(1, 2).reshape(B, Q, C))

    def _self_attn(self, q_normed: torch.Tensor) -> torch.Tensor:
        """Query-to-Query Self-Attention (`16 x 16` object vs distractor competition)."""
        B, Q, C = q_normed.shape
        H, Dh = self.num_heads, self.head_dim
        q_h = self.sa_q(q_normed).view(B, Q, H, Dh).transpose(1, 2)
        k_h = self.sa_k(q_normed).view(B, Q, H, Dh).transpose(1, 2)
        v_h = self.sa_v(q_normed).view(B, Q, H, Dh).transpose(1, 2)
        y = F.scaled_dot_product_attention(q_h, k_h, v_h)
        return self.sa_o(y.transpose(1, 2).reshape(B, Q, C))

    def _step_single_frame(
        self,
        q_prev: torch.Tensor,
        k_sp_t: torch.Tensor,
        v_sp_t: torch.Tensor,
        *,
        loop_k: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run `K` weight-tied refinement iterations + causal gated state update for ONE frame `t`."""
        q_cur = q_prev
        coarse_logits = self._compute_mask_logits(q_cur, k_sp_t)  # [B, 1, N] FP32

        for k in range(loop_k):
            slot_k = min(k, self.num_step_slots - 1)
            step_emb = self.step_embeds[slot_k].to(dtype=q_cur.dtype)  # [1, Q, Dq]
            q_work = q_cur + step_emb
            # 1. Mask-guided cross-attention (`Q <- spatial`)
            q_work = q_work + self._cross_attn(self.norm_ca_q[slot_k](q_work), k_sp_t, v_sp_t, coarse_logits)
            # 2. Query-to-query self-attention (`16 x 16` competition)
            q_work = q_work + self._self_attn(self.norm_sa[slot_k](q_work))
            # 3. Query SwiGLU FFN (`Dq -> 2*Dq -> Dq`)
            h_ffn = self.norm_ffn[slot_k](q_work)
            q_work = q_work + self.ffn_w2(F.silu(self.ffn_w1(h_ffn)) * self.ffn_w3(h_ffn))
            # Zero-init per-iter residual output gate for saddle-point-free stable convergence
            dg = self.delta_gates[slot_k].to(dtype=q_cur.dtype).view(1, 1, self.d_q)
            q_cur = q_cur + dg * (q_work - q_cur)
            # 4. Coarse mask logit refinement
            ms = self.mask_step_scales[slot_k].float()
            coarse_logits = coarse_logits + ms * self._compute_mask_logits(q_cur, k_sp_t)

        # Causal temporal recurrent gated state update (`O(1)` online video state!)
        gate_in = torch.cat([self.state_norm_prev(q_prev), self.state_norm_new(q_cur)], dim=-1)
        g_t = torch.sigmoid(self.state_gate_proj(gate_in).float()).to(dtype=q_cur.dtype)
        q_t = q_prev + g_t * (q_cur - q_prev)
        coarse_logits = coarse_logits + self.mask_out_scale.float() * self._compute_mask_logits(q_t, k_sp_t)
        return q_t, coarse_logits

    def forward(
        self,
        x_top: torch.Tensor,
        prompt_mask: torch.Tensor,
        *,
        online_state: torch.Tensor | None = None,
        loop_k: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Refine `x_top: [B, T, Hp, Wp, D]` via `K` query/mask iterations.

        Returns:
          - `x_top_refined`: `[B, T, Hp, Wp, D]` (bit-exact `x_top` at Step 0 when `out_gate == 0.0`!)
          - `qm_coarse_logits`: `[B, T, 1, Hp, Wp]` FP32 coarse mask logits for lightweight BCE+Dice supervision
          - `q_state_last`: `[B, Q, D_q]` fixed-size `O(1)` online video object+distractor state after frame `T-1`
        """
        B, T, Hp, Wp, D = x_top.shape
        N = Hp * Wp
        eff_k = self.active_loop_k if loop_k is None else int(loop_k)
        if eff_k < 0:
            raise ValueError(f"QueryMaskRefinerLoop loop_k must be >= 0, got {eff_k}")

        x_flat = x_top.reshape(B, T, N, D)
        # Pre-project spatial trunk top features ONCE outside the loop!
        k_sp = self.sp_k_norm(self.sp_k_proj(x_flat))  # [B, T, N, Dq]
        v_sp = self.sp_v_proj(x_flat)  # [B, T, N, Dq]

        if online_state is None:
            q_prev = self._seed_queries_from_prompt(k_sp[:, 0], v_sp[:, 0], prompt_mask, Hp, Wp).to(dtype=k_sp.dtype)
        else:
            if online_state.shape != (B, self.num_queries, self.d_q):
                raise ValueError(
                    f"QueryMaskRefinerLoop online_state expected shape {(B, self.num_queries, self.d_q)}, "
                    f"got {tuple(online_state.shape)}"
                )
            q_prev = online_state.to(device=k_sp.device, dtype=k_sp.dtype)
            if self.training and torch.is_grad_enabled():
                q_prev = q_prev + ((self.base_queries.sum() + self.bg_sim_bias) * 0.0).to(dtype=q_prev.dtype)

        q_seq: list[torch.Tensor] = []
        coarse_seq: list[torch.Tensor] = []
        for t in range(T):
            q_prev, coarse_t = self._step_single_frame(q_prev, k_sp[:, t], v_sp[:, t], loop_k=eff_k)
            q_seq.append(q_prev)
            coarse_seq.append(coarse_t)

        q_all = torch.stack(q_seq, dim=1)  # [B, T, Q, Dq]
        coarse_all = torch.stack(coarse_seq, dim=1)  # [B, T, 1, N] FP32
        qm_coarse_logits = coarse_all.view(B, T, 1, Hp, Wp)

        # Vectorized spatial read-back (`pixels <- refined queries` + refined mask prob)
        BT = B * T
        H, Dh = self.num_heads, self.head_dim
        q_bt = self.p2q_norm(q_all.reshape(BT, self.num_queries, self.d_q))
        rk = self.p2q_k_proj(q_bt).view(BT, self.num_queries, H, Dh).transpose(1, 2)  # [BT, H, Q, Dh]
        rv = self.p2q_v_proj(q_bt).view(BT, self.num_queries, H, Dh).transpose(1, 2)  # [BT, H, Q, Dh]
        rq = k_sp.reshape(BT, N, H, Dh).transpose(1, 2)  # [BT, H, N, Dh]
        readout = F.scaled_dot_product_attention(rq, rk, rv).transpose(1, 2).reshape(BT, N, self.d_q)
        coarse_prob = torch.sigmoid(coarse_all.reshape(BT, N, 1)).to(dtype=readout.dtype)
        readout = readout + self.mask_to_readout(coarse_prob)
        delta_x = self.sp_out_proj(self.p2q_out_norm(readout)).view(B, T, Hp, Wp, D)

        # Zero-initialized channel-wise output gate -> exact 0.00e+00 Step-0 identity vs h4k4_untied_8l!
        og = self.out_gate.to(dtype=x_top.dtype).view(1, 1, 1, 1, D)
        x_top_refined = x_top + og * delta_x.to(dtype=x_top.dtype)
        return x_top_refined, qm_coarse_logits, q_prev

    @torch.no_grad()
    def collect_diagnostics(self) -> dict[str, Any]:
        og = self.out_gate.detach().float()
        dg = self.delta_gates.detach().float()
        ms = self.mask_step_scales.detach().float()
        return {
            "arm": self.cfg.arm,
            "num_queries": self.num_queries,
            "n_fg": self.n_fg,
            "n_bg": self.n_bg,
            "d_q": self.d_q,
            "num_heads": self.num_heads,
            "ffn_hidden": self.ffn_hidden,
            "loop_k": int(self.active_loop_k),
            "num_step_slots": int(self.num_step_slots),
            "qm_params": self.param_count(),
            "qm_params_m": round(self.param_count() / 1e6, 4),
            "coarse_loss_weight": self.coarse_loss_weight,
            "out_gate_rms": round(float(og.pow(2).mean().sqrt().item()), 5),
            "out_gate_absmax": round(float(og.abs().max().item()), 5),
            "delta_gate_rms": round(float(dg.pow(2).mean().sqrt().item()), 5),
            "delta_gate_per_k_rms": [round(float(dg[k].pow(2).mean().sqrt().item()), 5) for k in range(self.num_step_slots)],
            "mask_step_scales": [round(float(ms[k].item()), 5) for k in range(self.num_step_slots)],
        }


def compute_qm_coarse_mask_loss(
    qm_coarse_logits: torch.Tensor,
    target_masks: torch.Tensor,
    *,
    ignore_pixel_mask: torch.Tensor | None = None,
    valid_frame_mask: torch.Tensor | None = None,
    sample_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Lightweight FP32 BCE + Soft Dice auxiliary supervision on `qm_coarse_logits: [B, T, 1, Hp, Wp]`."""
    B, T, C, Hp, Wp = qm_coarse_logits.shape
    logits = qm_coarse_logits.float()

    tgt = target_masks.float()
    if tgt.ndim == 4:
        tgt = tgt.unsqueeze(2)
    if tgt.shape[2] > C:
        tgt = tgt.amax(dim=2, keepdim=True)
    if tgt.shape[-2:] != (Hp, Wp):
        tgt = F.adaptive_avg_pool2d(tgt.reshape(B * T, C, tgt.shape[-2], tgt.shape[-1]), (Hp, Wp)).view(B, T, C, Hp, Wp)
    tgt = tgt.clamp(0.0, 1.0)

    valid = torch.ones((B, T, 1, Hp, Wp), device=logits.device, dtype=torch.float32)
    if ignore_pixel_mask is not None:
        ign = ignore_pixel_mask.float()
        if ign.ndim == 4:
            ign = ign.unsqueeze(2)
        if ign.shape[2] > 1:
            ign = ign.amax(dim=2, keepdim=True)
        if ign.shape[-2:] != (Hp, Wp):
            ign = F.adaptive_max_pool2d(ign.reshape(B * T, 1, ign.shape[-2], ign.shape[-1]), (Hp, Wp)).view(B, T, 1, Hp, Wp)
        valid = valid * (ign <= 0.5).float()
    if valid_frame_mask is not None:
        valid = valid * valid_frame_mask.float().view(B, T, 1, 1, 1)

    # Masked per-sample BCE
    bce_map = F.binary_cross_entropy_with_logits(logits, tgt, reduction="none") * valid
    bce_per = bce_map.sum(dim=(1, 2, 3, 4)) / valid.sum(dim=(1, 2, 3, 4)).clamp_min(1.0)

    # Masked per-sample Soft Dice
    probs = torch.sigmoid(logits) * valid
    tgt_v = tgt * valid
    inter = (probs * tgt_v).sum(dim=(1, 2, 3, 4))
    denom = probs.sum(dim=(1, 2, 3, 4)) + tgt_v.sum(dim=(1, 2, 3, 4))
    dice_per = 1.0 - (2.0 * inter + 1.0) / (denom + 1.0)

    loss_per = 0.5 * bce_per + 0.5 * dice_per
    if sample_weights is not None:
        sw = sample_weights.float().to(device=logits.device).view(B)
        return (loss_per * sw).sum() / sw.sum().clamp_min(1e-6)
    return loss_per.mean()


G3_ALF_FRONTIER_GROUP = "aux_g3_alf_frontier_proj"
G3_QM_OUT_GATE_GROUP = "aux_g3_qm_out_gate"
_QM_TAG = "_g3_bm_qm_forward"
_DICT_MISSING = object()


# =============================================================================
# 0. Small helpers
# =============================================================================


def _unwrap(model: nn.Module) -> nn.Module:
    cur: Any = model
    for _ in range(8):
        if isinstance(cur, nn.parallel.DistributedDataParallel) or (
            hasattr(cur, "module") and isinstance(getattr(cur, "module"), nn.Module)
        ):
            cur = cur.module
            continue
        if hasattr(cur, "_orig_mod") and isinstance(getattr(cur, "_orig_mod"), nn.Module):
            cur = cur._orig_mod
            continue
        break
    return cur


def _layer_pattern(raw: nn.Module) -> str:
    kinds = []
    for blk in getattr(raw, "blocks", []):
        orig = getattr(blk, "_orig_mod", blk)
        kinds.append(str(getattr(orig, "kind", "?")))
    return "".join(kinds)


def _check_h_a_pattern(raw: nn.Module, strict: bool) -> str:
    pat = _layer_pattern(raw)
    if strict:
        if not pat or set(pat) - {"H", "A"} or pat.count("H") != pat.count("A"):
            raise ValueError(f"G3 drop-ins expect a locked nH:nA (e.g. 4H:4A) layer pattern, got {pat!r}")
    return pat


def _require_corrgdn2(raw: nn.Module) -> None:
    if not isinstance(raw, _so_models.CorrHyena4DV3):
        raise TypeError(f"G3 drop-ins require CorrHyena4DV3, got {type(raw).__name__}")


def _is_qm_bm(obj: Any) -> bool:
    return isinstance(obj, _g1._G1BoundMethod) and obj.fn is _g3_qm_forward


def _is_alf_method(obj: Any) -> bool:
    """Upstream ALF forward, or any ALF-contract forward tagged `_g3_alf_like` (e.g. G5 slim tail-only ALF)."""
    return isinstance(obj, types.MethodType) and (
        getattr(obj.__func__, "__name__", "") == "_alf_corrgdn2_forward"
        or bool(getattr(obj.__func__, "_g3_alf_like", False))
    )


def _unpatch_alf_raw(raw: nn.Module) -> bool:
    if not getattr(raw, "_g3_alf_installed", False):
        return False
    _extract(raw, _is_alf_method)
    _pop_classbound_forward(raw)
    if "alf" in raw._modules:
        del raw._modules["alf"]
    for a in ("_alf_orig_forward", "_g3_alf_installed", "_g3_alf_mode", "_alf_slim_cfg"):
        raw.__dict__.pop(a, None)
    return True


def unpatch_walnut_h4k4_alf(model: nn.Module) -> dict[str, Any]:
    return {"unpatched_alf": _unpatch_alf_raw(_unwrap(model))}


def set_walnut_h4k4_alf_active(model: nn.Module, active: bool) -> bool:
    """Toggle `model.alf.active` in-place (for `Start25` zero-touch warmup)."""
    raw = _unwrap(model)
    alf = getattr(raw, "alf", None)
    if alf is None:
        return False
    alf.active = bool(active)
    return bool(alf.active)


def _is_classbound_forward(raw: nn.Module, v: Any) -> bool:
    return isinstance(v, types.MethodType) and v.__self__ is raw and v.__func__ is type(raw).forward


def _pop_classbound_forward(raw: nn.Module) -> None:
    """Remove a leftover instance-level `forward` that merely re-binds the class method (exact clean state)."""
    cur = raw.__dict__.get("forward", None)
    if isinstance(cur, types.MethodType) and cur.__self__ is raw and cur.__func__ is type(raw).forward:
        raw.__dict__.pop("forward", None)


class G3QueryMaskRefinerLoop(QueryMaskRefinerLoop):
    """`QueryMaskRefinerLoop` with an optional iter-1 coarse-logit tap (identical parameters & state_dict).

    `forward(..., return_iter1=True)` additionally returns the coarse logits after refinement iteration 1
    (`[B, T, 1, Hp, Wp]`) for deep supervision; `return_iter1=False` is bit-identical to the base class.
    """

    def _step_single_frame_g3(
        self,
        q_prev: torch.Tensor,
        k_sp_t: torch.Tensor,
        v_sp_t: torch.Tensor,
        *,
        loop_k: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        q_cur = q_prev
        coarse_logits = self._compute_mask_logits(q_cur, k_sp_t)
        coarse_iter1 = coarse_logits
        for k in range(loop_k):
            slot_k = min(k, self.num_step_slots - 1)
            step_emb = self.step_embeds[slot_k].to(dtype=q_cur.dtype)
            q_work = q_cur + step_emb
            q_work = q_work + self._cross_attn(self.norm_ca_q[slot_k](q_work), k_sp_t, v_sp_t, coarse_logits)
            q_work = q_work + self._self_attn(self.norm_sa[slot_k](q_work))
            h_ffn = self.norm_ffn[slot_k](q_work)
            q_work = q_work + self.ffn_w2(F.silu(self.ffn_w1(h_ffn)) * self.ffn_w3(h_ffn))
            dg = self.delta_gates[slot_k].to(dtype=q_cur.dtype).view(1, 1, self.d_q)
            q_cur = q_cur + dg * (q_work - q_cur)
            ms = self.mask_step_scales[slot_k].float()
            coarse_logits = coarse_logits + ms * self._compute_mask_logits(q_cur, k_sp_t)
            if k == 0:
                coarse_iter1 = coarse_logits
        gate_in = torch.cat([self.state_norm_prev(q_prev), self.state_norm_new(q_cur)], dim=-1)
        g_t = torch.sigmoid(self.state_gate_proj(gate_in).float()).to(dtype=q_cur.dtype)
        q_t = q_prev + g_t * (q_cur - q_prev)
        coarse_logits = coarse_logits + self.mask_out_scale.float() * self._compute_mask_logits(q_t, k_sp_t)
        return q_t, coarse_logits, coarse_iter1

    def forward(  # type: ignore[override]
        self,
        x_top: torch.Tensor,
        prompt_mask: torch.Tensor,
        *,
        online_state: torch.Tensor | None = None,
        loop_k: int | None = None,
        return_iter1: bool = False,
    ) -> tuple[torch.Tensor, ...]:
        if not return_iter1:
            return super().forward(x_top, prompt_mask, online_state=online_state, loop_k=loop_k)
        B, T, Hp, Wp, D = x_top.shape
        N = Hp * Wp
        eff_k = self.active_loop_k if loop_k is None else int(loop_k)
        if eff_k < 0:
            raise ValueError(f"QueryMaskRefinerLoop loop_k must be >= 0, got {eff_k}")
        x_flat = x_top.reshape(B, T, N, D)
        k_sp = self.sp_k_norm(self.sp_k_proj(x_flat))
        v_sp = self.sp_v_proj(x_flat)
        if online_state is None:
            q_prev = self._seed_queries_from_prompt(k_sp[:, 0], v_sp[:, 0], prompt_mask, Hp, Wp).to(dtype=k_sp.dtype)
        else:
            if online_state.shape != (B, self.num_queries, self.d_q):
                raise ValueError(
                    f"QueryMaskRefinerLoop online_state expected shape {(B, self.num_queries, self.d_q)}, "
                    f"got {tuple(online_state.shape)}"
                )
            q_prev = online_state.to(device=k_sp.device, dtype=k_sp.dtype)
            if self.training and torch.is_grad_enabled():
                q_prev = q_prev + ((self.base_queries.sum() + self.bg_sim_bias) * 0.0).to(dtype=q_prev.dtype)
        q_seq: list[torch.Tensor] = []
        coarse_seq: list[torch.Tensor] = []
        it1_seq: list[torch.Tensor] = []
        for t in range(T):
            q_prev, coarse_t, it1_t = self._step_single_frame_g3(q_prev, k_sp[:, t], v_sp[:, t], loop_k=eff_k)
            q_seq.append(q_prev)
            coarse_seq.append(coarse_t)
            it1_seq.append(it1_t)
        q_all = torch.stack(q_seq, dim=1)
        coarse_all = torch.stack(coarse_seq, dim=1)
        qm_coarse_logits = coarse_all.view(B, T, 1, Hp, Wp)
        qm_iter1_logits = torch.stack(it1_seq, dim=1).view(B, T, 1, Hp, Wp)
        BT = B * T
        H, Dh = self.num_heads, self.head_dim
        q_bt = self.p2q_norm(q_all.reshape(BT, self.num_queries, self.d_q))
        rk = self.p2q_k_proj(q_bt).view(BT, self.num_queries, H, Dh).transpose(1, 2)
        rv = self.p2q_v_proj(q_bt).view(BT, self.num_queries, H, Dh).transpose(1, 2)
        rq = k_sp.reshape(BT, N, H, Dh).transpose(1, 2)
        readout = F.scaled_dot_product_attention(rq, rk, rv).transpose(1, 2).reshape(BT, N, self.d_q)
        coarse_prob = torch.sigmoid(coarse_all.reshape(BT, N, 1)).to(dtype=readout.dtype)
        readout = readout + self.mask_to_readout(coarse_prob)
        delta_x = self.sp_out_proj(self.p2q_out_norm(readout)).view(B, T, Hp, Wp, D)
        og = self.out_gate.to(dtype=x_top.dtype).view(1, 1, 1, 1, D)
        x_top_refined = x_top + og * delta_x.to(dtype=x_top.dtype)
        return x_top_refined, qm_coarse_logits, q_prev, qm_iter1_logits


def make_walnut_h4k4_qm_k2_config(**overrides: Any) -> QueryMaskRefinerConfig:
    base: dict[str, Any] = dict(
        arm="h4k4_query_mask_k2",
        num_queries=16,
        n_fg=8,
        d_q=256,
        num_heads=4,
        ffn_mult=2,
        loop_k=2,
        out_gate_init=0.0,
        delta_gate_init=0.0,
        coarse_loss_weight=0.15,
    )
    base.update(overrides)
    return QueryMaskRefinerConfig(**base)


def _g3_qm_forward(
    self: Any,
    frames_rgb: torch.Tensor,
    prompt_mask: torch.Tensor,
    *args: Any,
    online_state: torch.Tensor | None = None,
    qm_loop_k: int | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Outer `CorrHyena4DV3.forward` running `qm_refiner` on `taps[-1]` right before the decoder.

    Transparent to every inner layer (ALF `alf_*` / `eval_passes_override` kwargs, G1 trunk, upstream).
    """
    bm = self.__dict__.get(_QM_TAG, None)
    inner = bm.orig_callable if isinstance(bm, _g1._G1BoundMethod) else types.MethodType(type(self).forward, self)
    refiner: G3QueryMaskRefinerLoop | None = getattr(self, "qm_refiner", None)
    if refiner is None:
        return inner(frames_rgb, prompt_mask, *args, **kwargs)
    want_it1 = bool(getattr(self, "_g3_qm_return_iter1", False)) and refiner.training
    if getattr(refiner, "_g3_compile_mode", "") == "reduce-overhead" and refiner.training and torch.is_grad_enabled():
        live = [n for n, p in refiner.named_parameters() if p.grad is not None]
        if live:  # bug-hunter #2121: CUDA-graph-tree outputs (incl. stolen .grad) are overwritten by the next replay
            raise RuntimeError(
                "QM refiner is a CUDA-graph (reduce-overhead) region but refiner .grad tensors are alive "
                f"({live[:3]}...): call zero_grad(set_to_none=True) before every forward, or compile the region "
                "with compile_walnut_h4k4_g3_regions(cudagraphs=False) for grad accumulation / aux-only zeroing"
            )
    real_decoder = self._modules["decoder"]
    captured: dict[str, torch.Tensor] = {}

    def _decoder_bridge(*dec_args: Any, **dec_kwargs: Any) -> Any:
        if dec_args:
            taps_in, rest = dec_args[0], dec_args[1:]
        else:
            taps_in, rest = dec_kwargs["taps"], ()
        res = refiner(taps_in[-1], prompt_mask, online_state=online_state, loop_k=qm_loop_k, return_iter1=want_it1)
        new_taps = [*taps_in[:-1], res[0]]
        if dec_args:
            dec_out = real_decoder(new_taps, *rest, **dec_kwargs)
        else:
            nk = dict(dec_kwargs)
            nk["taps"] = new_taps
            dec_out = real_decoder(**nk)
        captured["qm_coarse_logits"] = res[1]
        captured["qm_online_state"] = res[2]
        if want_it1:
            captured["qm_coarse_logits_iter1"] = res[3]
        if isinstance(dec_out, dict):
            dec_out.update(captured)
        return dec_out

    prev = self.__dict__.get("decoder", _DICT_MISSING)
    self.__dict__["decoder"] = _decoder_bridge
    try:
        out = inner(frames_rgb, prompt_mask, *args, **kwargs)
    finally:
        if prev is _DICT_MISSING:
            self.__dict__.pop("decoder", None)
        else:
            self.__dict__["decoder"] = prev
    if isinstance(out, dict):
        for k, v in captured.items():
            out.setdefault(k, v)
    return out


def _is_5b_root_scope(obj: Any) -> bool:
    """`compile_stem` 5b root `_patched_root_forward_reset_slab` wrapper: a transparent execution scope."""
    fn = getattr(obj, "_fn", None)
    return type(obj).__name__ == "_BoundPatchedMethod" and getattr(fn, "__name__", "") == "_patched_root_forward_reset_slab"


Slot = tuple[Callable[[Any], None], Any]


def _forward_slot_walk(raw: nn.Module) -> list[Slot]:
    """Walk the root `forward` wrapper chain as `(setter, node)` slots.

    Understands `_G1BoundMethod.orig_callable` (G1 / G3-QM), ALF (`_alf_orig_forward`) and the transparent 5b
    root scope (`_gb300_5b_orig_methods['forward']` + `_prev_orig`), so layers can be spliced at any depth.
    """
    slots: list[Slot] = []
    node = raw.__dict__.get("forward", None)
    setter: Callable[[Any], None] = lambda v: setattr(raw, "forward", v)  # noqa: E731
    seen: set[int] = set()
    while node is not None and id(node) not in seen:
        seen.add(id(node))
        slots.append((setter, node))
        if hasattr(node, "orig_callable"):
            setter = (lambda n: (lambda v: setattr(n, "orig_callable", v)))(node)
            node = node.orig_callable
        elif _is_alf_method(node):
            setter = lambda v: setattr(raw, "_alf_orig_forward", v)  # noqa: E731
            node = raw.__dict__.get("_alf_orig_forward", None)
        elif _is_5b_root_scope(node):
            saved = raw.__dict__.get("_gb300_5b_orig_methods", None)
            if not (isinstance(saved, dict) and "forward" in saved):
                break

            def _set5b(v: Any, d: dict = saved, bm: Any = node) -> None:
                # `None` == "no instance override" (5b falls back to the class forward and restores by popping).
                old = d.get("forward", None)
                nv = None if _is_classbound_forward(raw, v) else v
                d["forward"] = nv
                if getattr(bm, "_prev_orig", None) is old:
                    bm._prev_orig = nv

            setter = _set5b
            prev = saved["forward"]
            node = prev if callable(prev) else types.MethodType(type(raw).forward, raw)
        else:
            break
    return slots


def _chain_labels(raw: nn.Module) -> list[str]:
    out = []
    for _s, n in _forward_slot_walk(raw):
        if _is_qm_bm(n):
            out.append("QM")
        elif _is_alf_method(n):
            out.append("ALF")
        elif _is_5b_root_scope(n):
            out.append("5B_SCOPE")
        elif isinstance(n, _g1._G1BoundMethod) and n.fn is _g1._g1_corrgdn2_forward:
            out.append("G1")
        elif isinstance(n, types.MethodType) and n.__func__ is type(raw).forward:
            out.append("BASE")
        else:
            out.append(type(n).__name__)
    return out


def _next_of(raw: nn.Module, node: Any) -> Any:
    if hasattr(node, "orig_callable"):
        return node.orig_callable
    if _is_alf_method(node):
        return raw.__dict__.get("_alf_orig_forward", None)
    raise TypeError(type(node).__name__)


def _extract(raw: nn.Module, pred: Callable[[Any], bool]) -> Any | None:
    """Splice the first node matching `pred` out of the chain (its successor takes its slot)."""
    for setter, node in _forward_slot_walk(raw):
        if pred(node):
            setter(_next_of(raw, node))
            return node
    return None


def _insert_below_scopes(raw: nn.Module, node: Any) -> None:
    """Insert `node` (QM bm or ALF method) right below any leading transparent 5b root scopes."""
    slots = _forward_slot_walk(raw)
    i = 0
    while i < len(slots) and _is_5b_root_scope(slots[i][1]):
        i += 1
    if i >= len(slots):
        raise RuntimeError("malformed forward chain: 5b root scope without a saved 'forward' entry")
    setter, cur = slots[i]
    if hasattr(node, "orig_callable"):
        node.orig_callable = cur
    elif _is_alf_method(node):
        raw._alf_orig_forward = cur  # type: ignore[attr-defined]
    else:
        raise TypeError(type(node).__name__)
    setter(node)


def _is_g1_trunk(obj: Any) -> bool:
    return isinstance(obj, _g1._G1BoundMethod) and obj.fn is _g1._g1_corrgdn2_forward


def canonicalize_walnut_h4k4_forward_chain(model: nn.Module) -> bool:
    """Re-layer the root forward chain to `[5b scope(s)] -> QM -> ALF -> G1 -> BASE`. Returns True if it changed.

    Every present semantic layer (G3 QM, ALF, G1 trunk) is spliced out and re-inserted directly below the leading
    transparent 5b root scope(s), so any patch order (G1 / upstream `patch_corrgdn2_with_alf` / 5b applied after
    or before the G3 layers, including `stack(5b) -> G1 -> ALF -> QM`) converges to one state, and the 5b
    `_module_execution_scope` (slab reset + root cfg) brackets the whole forward instead of being bypassed by a
    G1 / ALF trunk installed above it.  Equivalent to having applied G1 -> ALF -> QM before 5b.

    Unpatching: once G1's trunk sits below a 5b scope, upstream `unpatch_walnut_h4k4_g1_fusions` alone cannot
    splice it out (it only follows `orig_callable`).  Use `unpatch_walnut_h4k4_g3_stack`, or unpatch 5b first
    (LIFO), to restore the exact pre-patch forward.
    """
    raw = _unwrap(model)
    before = _chain_labels(raw)
    if getattr(raw, "_g3_qm_installed", False) and "QM" not in before:
        raise RuntimeError("QM refiner is installed but its forward wrapper is missing from the forward chain")
    if getattr(raw, "_g3_alf_installed", False) and "ALF" not in before:
        raise RuntimeError("ALF is installed but missing from the forward chain")
    want = [lb for lb in ("QM", "ALF", "G1") if lb in before]
    lead = 0
    while lead < len(before) and before[lead] == "5B_SCOPE":
        lead += 1
    rest = [lb for lb in before[lead:] if lb in ("QM", "ALF", "G1")]
    if before[lead : lead + len(want)] == want and rest == want and before.count("5B_SCOPE") == lead:
        return False
    nodes: dict[str, Any] = {}
    for lb, pred in (("QM", _is_qm_bm), ("ALF", _is_alf_method), ("G1", _is_g1_trunk)):
        if lb in want:
            nodes[lb] = _extract(raw, pred)
    for lb in ("G1", "ALF", "QM"):
        if lb in nodes:
            _insert_below_scopes(raw, nodes[lb])
    _pop_classbound_forward(raw)
    return _chain_labels(raw) != before


def ensure_walnut_h4k4_g3_qm_outermost(model: nn.Module) -> bool:
    """Back-compat alias of `canonicalize_walnut_h4k4_forward_chain` (QM ends up the outermost semantic layer)."""
    return canonicalize_walnut_h4k4_forward_chain(model)


def validate_walnut_h4k4_g3_stack(model: nn.Module) -> dict[str, Any]:
    """Assert canonical layering `[5b scope] -> QM -> ALF -> G1 trunk -> BASE` and lossless QM precision."""
    raw = _unwrap(model)
    chain = _chain_labels(raw)
    rep: dict[str, Any] = {"pattern": _layer_pattern(raw), "forward_chain": chain}
    lead = 0
    while lead < len(chain) and chain[lead] == "5B_SCOPE":
        lead += 1
    present = [lb for lb in ("QM", "ALF", "G1") if lb in chain]
    if chain[lead : lead + len(present)] != present or chain.count("5B_SCOPE") != lead:
        raise AssertionError(f"forward chain must be [5B_SCOPE*] -> QM -> ALF -> G1 -> BASE, got {chain}")
    if getattr(raw, "_g3_qm_installed", False):
        if "QM" not in chain:
            raise AssertionError(f"QM installed but missing from forward chain {chain}")
        from second_opt.vos.fp8_linear import FP8Linear

        bad = [n for n, m in raw.qm_refiner.named_modules() if isinstance(m, FP8Linear)]
        if bad:
            raise AssertionError(f"QM refiner linears converted to FP8Linear: {bad}")
    if getattr(raw, "_g3_alf_installed", False) and "ALF" not in chain:
        raise AssertionError(f"ALF installed but missing from forward chain {chain}")
    return rep


def patch_walnut_h4k4_query_mask_k2(
    model: nn.Module,
    cfg: QueryMaskRefinerConfig | None = None,
    *,
    iter1_aux: bool = True,
    compile_refiner: bool = False,
    fullgraph: bool = True,
    strict_pattern: bool = True,
) -> dict[str, Any]:
    """Mount `QueryMaskRefinerLoop(Q=16, K=2)` as the outermost, kwargs-transparent forward layer."""
    raw = _unwrap(model)
    _require_corrgdn2(raw)
    pat = _check_h_a_pattern(raw, strict_pattern)
    _g1._g1_warm_upstream_lazy_inits()
    qm_cfg = cfg if cfg is not None else make_walnut_h4k4_qm_k2_config()
    if hasattr(raw, "_qm_orig_forward"):
        raise RuntimeError("Upstream patch_corrgdn2_with_query_mask_refiner is installed; unpatch it first")
    if getattr(raw, "_g3_qm_installed", False):
        unpatch_walnut_h4k4_query_mask_k2(raw)
    ref_p = next(raw.parameters())
    refiner = G3QueryMaskRefinerLoop(int(raw.config.d_model), qm_cfg, device=ref_p.device)
    refiner.train(raw.training)  # a freshly attached submodule must follow the host's train/eval mode
    raw.qm_refiner = refiner  # type: ignore[attr-defined]
    bm = _g1._G1BoundMethod(_g3_qm_forward, raw, None)
    raw.__dict__[_QM_TAG] = bm
    if raw.__dict__.get("forward", None) is None:  # plain model: wrap the class-bound forward
        bm.orig_callable = getattr(raw, "forward")
        raw.forward = bm  # type: ignore[method-assign]
    else:
        _insert_below_scopes(raw, bm)
    raw._g3_qm_installed = True  # type: ignore[attr-defined]
    raw._g3_qm_return_iter1 = bool(iter1_aux)  # type: ignore[attr-defined]
    ensure_walnut_h4k4_g3_qm_outermost(raw)
    if compile_refiner:
        compile_walnut_h4k4_g3_regions(raw, fullgraph=fullgraph)
    return {
        "pattern": pat,
        "num_queries": int(refiner.num_queries),
        "n_fg": int(refiner.n_fg),
        "n_bg": int(refiner.n_bg),
        "d_q": int(refiner.d_q),
        "loop_k": int(refiner.active_loop_k),
        "qm_params": int(refiner.param_count()),
        "iter1_aux": bool(iter1_aux),
        "compiled_refiner": bool(compile_refiner),
    }


def unpatch_walnut_h4k4_query_mask_k2(model: nn.Module) -> dict[str, Any]:
    """Remove the QM layer exactly (refiner params + forward wrapper), preserving ALF / G1 layers."""
    raw = _unwrap(model)
    if not getattr(raw, "_g3_qm_installed", False):
        return {"unpatched_qm": False}
    ok = _extract(raw, _is_qm_bm) is not None
    raw.__dict__.pop(_QM_TAG, None)
    _pop_classbound_forward(raw)
    if "qm_refiner" in raw._modules:
        del raw._modules["qm_refiner"]
    for a in ("_g3_qm_installed", "_g3_qm_return_iter1"):
        raw.__dict__.pop(a, None)
    return {"unpatched_qm": bool(ok)}


def compile_walnut_h4k4_g3_regions(
    model: nn.Module,
    *,
    cudagraphs: bool = False,
    mode: str | None = None,
    dynamic: bool = False,
    fullgraph: bool = True,
) -> list[str]:
    """Compile the pure-PyTorch QM refiner region (`mod.compile`, same policy as `apply_regional_compile`).

    The refiner is a strictly sequential `T x K` recurrence over tiny `[B, 16, 256]` query tensors: ~1.7k (T=8) /
    ~3.1k (T=16) kernels per fwd+bwd, so with `mode="default"` it is CPU-launch bound (GB300, D=2048, K=2:
    47 / 116 ms wall vs 9 / 14 ms of GPU kernels).  `cudagraphs=True` (`mode="reduce-overhead"`, CUDA-graph
    trees, fullgraph) replays it at 8.7 / 13.6 ms.  It is opt-in because CUDA-graph trees require every refiner
    `.grad` to be `None` before each forward/backward (`zero_grad(set_to_none=True)` every step).  NOT compatible
    with `train_vos.py --grad-accum > 1` (no_sync micro-batches) or the `trunk_opt_pending` aux-only zero path;
    `_g3_qm_forward` raises loudly if a refiner `.grad` is alive.  `qm_coarse_logits*` / `qm_online_state` are
    CUDA-graph outputs overwritten by the next replay: `.clone()` anything kept across forward calls.
    """
    raw = _unwrap(model)
    out: list[str] = []
    ref = getattr(raw, "qm_refiner", None)
    eff_mode = mode if mode is not None else ("reduce-overhead" if cudagraphs else "default")
    if isinstance(ref, nn.Module) and getattr(ref, "_compiled_call_impl", None) is None:
        ref.compile(mode=eff_mode, dynamic=bool(dynamic), fullgraph=bool(fullgraph))
        ref._g3_compile_mode = eff_mode  # type: ignore[attr-defined]
        out.append("qm_refiner")
    return out


def apply_g1_fusions_preserving_g3_order(model: nn.Module, **g1_kwargs: Any) -> dict[str, Any]:
    """Apply `patch_walnut_h4k4_g1_fusions` and restore `QM -> ALF -> G1` layering."""
    rep = _g1.patch_walnut_h4k4_g1_fusions(model, **g1_kwargs)
    rep["g3_qm_relayered"] = ensure_walnut_h4k4_g3_qm_outermost(model)
    return rep



def _iter_opt_children(opt: Any) -> list[Any]:
    out: list[Any] = []
    stack = [opt]
    seen: set[int] = set()
    while stack:
        o = stack.pop()
        if o is None or id(o) in seen:
            continue
        seen.add(id(o))
        out.append(o)
        for a in ("matrix_opt", "aux_opt", "aux_adam_opt", "pre_aux_conv_opt", "post_aux_conv_opt", "aux_conv_opt"):
            stack.append(getattr(o, a, None))
        for s in getattr(o, "sub_optimizers", None) or []:
            stack.append(s)
    return out


def _refresh(opt: Any) -> None:
    for o in _iter_opt_children(opt):
        fn = getattr(o, "_refresh_param_groups", None)
        if callable(fn):
            fn()


def g3_aux_lr_targets(
    model: nn.Module, *, frontier_proj_lr_mult: float = 4.0, out_gate_lr_mult: float = 3.0
) -> dict[str, tuple[str, float, list[tuple[str, nn.Parameter]]]]:
    """Return `{group_name: (kind, lr_mult, [(name, param)])}` for present G3 aux-lr targets."""
    raw = _unwrap(model)
    out: dict[str, tuple[str, float, list[tuple[str, nn.Parameter]]]] = {}
    alf = getattr(raw, "alf", None)
    if alf is not None and type(alf).__name__ == 'AttentionLatentFeedback':
        ps = [
            (f"alf.{n}", p)
            for n in ("frontier_proj_down", "frontier_proj_up")
            if isinstance((p := getattr(alf, n, None)), nn.Parameter) and p.requires_grad
        ]
        if ps:
            out[G3_ALF_FRONTIER_GROUP] = ("alf_frontier_proj", float(frontier_proj_lr_mult), ps)
    qm = getattr(raw, "qm_refiner", None)
    if isinstance(qm, QueryMaskRefinerLoop) and qm.out_gate.requires_grad:
        out[G3_QM_OUT_GATE_GROUP] = ("qm_out_gate", float(out_gate_lr_mult), [("qm_refiner.out_gate", qm.out_gate)])
    return out


def split_g3_aux_lr_param_groups(
    optimizer: Any,
    model: nn.Module,
    *,
    aux_lr: float,
    frontier_proj_lr_mult: float = 4.0,
    frontier_proj_weight_decay: float = 0.027,
    out_gate_lr_mult: float = 3.0,
    out_gate_weight_decay: float = 0.027,
) -> dict[str, Any]:
    """Move ALF `frontier_proj_{down,up}` / QM `out_gate` into dedicated decayed cautious AdamW groups.

    Works on any `hyb_norokls_normuon_v3` `HybridOptimizer` (or plain `torch.optim.Optimizer`) BEFORE the
    first `step()`: each target param is removed from the C-AdamW group it was partitioned into and re-added
    as `{lr: mult * aux_lr, weight_decay: wd > 0, cautious: True, cautious_wd: True}` on the SAME child
    optimizer (so `set_lr_scale` / ZClip / OptW6 see a normal aux group). Idempotent.
    """
    if not (2.0 <= float(out_gate_lr_mult) <= 4.0):
        raise ValueError(f"out_gate_lr_mult must be in [2, 4], got {out_gate_lr_mult}")
    if float(frontier_proj_lr_mult) <= 0.0 or float(aux_lr) <= 0.0:
        raise ValueError("aux_lr and frontier_proj_lr_mult must be > 0")
    if float(frontier_proj_weight_decay) <= 0.0 or float(out_gate_weight_decay) <= 0.0:
        raise ValueError("G3 aux groups must be decayed (weight_decay > 0)")
    targets = g3_aux_lr_targets(model, frontier_proj_lr_mult=frontier_proj_lr_mult, out_gate_lr_mult=out_gate_lr_mult)
    pre_seen_ids = {id(p) for g in optimizer.param_groups for p in g["params"]}
    wds = {G3_ALF_FRONTIER_GROUP: float(frontier_proj_weight_decay), G3_QM_OUT_GATE_GROUP: float(out_gate_weight_decay)}
    torch_opts = [o for o in _iter_opt_children(optimizer) if isinstance(o, torch.optim.Optimizer)]
    report: dict[str, Any] = {"groups": {}}
    for gname, (_kind, mult, named) in targets.items():
        tgt_ids = {id(p) for _, p in named}
        owner: torch.optim.Optimizer | None = None
        src_groups: list[dict[str, Any]] = []
        existing: dict[str, Any] | None = None
        for o in torch_opts:
            for g in o.param_groups:
                hit = [p for p in g["params"] if id(p) in tgt_ids]
                if not hit:
                    continue
                if owner is not None and o is not owner:
                    raise AssertionError(f"{gname}: target params spread over multiple child optimizers")
                owner = o
                if g.get("group_name") == gname:
                    existing = g
                else:
                    src_groups.append(g)
        if owner is None:
            raise AssertionError(f"{gname}: target params {[n for n, _ in named]} not found in optimizer")
        if src_groups:
            for o_p in [p for _, p in named]:
                st = owner.state.get(o_p, None)
                if st:
                    raise RuntimeError(f"{gname}: split must run before the first optimizer step")
            if getattr(owner, "_g3_frozen_layout", False):
                raise RuntimeError(f"{gname}: owner optimizer layout frozen")
            tmpl = dict(src_groups[0])
            for g in src_groups:
                g["params"] = [p for p in g["params"] if id(p) not in tgt_ids]
            owner.param_groups[:] = [g for g in owner.param_groups if len(g["params"]) > 0]
            if existing is not None:
                existing["params"].extend(p for _, p in named if all(p is not q for q in existing["params"]))
            else:
                new_g = {k: v for k, v in tmpl.items() if k != "params"}
                lr = float(aux_lr) * float(mult)
                new_g.update(
                    params=[p for _, p in named],
                    lr=lr,
                    base_lr=lr,
                    initial_lr=lr,
                    weight_decay=wds[gname],
                    group_name=gname,
                    is_aux=True,
                    cautious=True,
                    cautious_wd=True,
                )
                if "initial_lr" not in tmpl:
                    new_g.pop("initial_lr", None)
                owner.add_param_group(new_g)
        report["groups"][gname] = {
            "params": [n for n, _ in named],
            "lr": float(aux_lr) * float(mult),
            "lr_mult": float(mult),
            "weight_decay": wds[gname],
            "owner": type(owner).__name__,
        }
    _refresh(optimizer)
    verify_g3_optimizer_groups(
        optimizer,
        model,
        aux_lr=aux_lr,
        frontier_proj_lr_mult=frontier_proj_lr_mult,
        out_gate_lr_mult=out_gate_lr_mult,
        expected_param_ids=pre_seen_ids,
    )
    return report


def verify_g3_optimizer_groups(
    optimizer: Any,
    model: nn.Module,
    *,
    aux_lr: float,
    frontier_proj_lr_mult: float = 4.0,
    out_gate_lr_mult: float = 3.0,
    expected_param_ids: set[int] | None = None,
) -> dict[str, Any]:
    """Hard invariants: 0 duplicate / 0 dropped params; dedicated decayed cautious G3 groups at `mult * aux_lr`."""
    raw = _unwrap(model)
    groups = list(optimizer.param_groups)
    seen: dict[int, str] = {}
    for g in groups:
        gname = str(g.get("group_name", ""))
        for p in g["params"]:
            if id(p) in seen:
                raise AssertionError(f"duplicate param in groups {seen[id(p)]!r} and {gname!r}")
            seen[id(p)] = gname
    trainable = {id(p) for p in raw.parameters() if p.requires_grad}
    is_dist_sharded = (
        torch.distributed.is_available()
        and torch.distributed.is_initialized()
        and torch.distributed.get_world_size() > 1
    )
    if expected_param_ids is not None:
        if set(seen) != expected_param_ids:
            raise AssertionError(
                f"optimizer coverage drift across G3 split: dropped={len(expected_param_ids - set(seen))} "
                f"extra={len(set(seen) - expected_param_ids)}"
            )
    if not is_dist_sharded and set(seen) != trainable:
        raise AssertionError(
            f"optimizer coverage mismatch: dropped={len(trainable - set(seen))} extra={len(set(seen) - trainable)}"
        )
    qm = getattr(raw, "qm_refiner", None)
    if isinstance(qm, nn.Module):
        by_id = {id(p): g for g in groups for p in g["params"]}
        missing_qm = [n for n, p in qm.named_parameters() if p.requires_grad and id(p) not in by_id]
        if missing_qm:
            raise AssertionError(f"QM refiner params missing from optimizer: {missing_qm[:4]}")
        bad = [n for n, p in qm.named_parameters() if p.requires_grad and (
            not bool(by_id[id(p)].get("is_aux", False)) or str(by_id[id(p)].get("group_name", "")).startswith("matrix_"))]
        if bad:
            raise AssertionError(f"QM refiner params must stay out of the trunk matrix optimizer: {bad[:4]}")
    targets = g3_aux_lr_targets(raw, frontier_proj_lr_mult=frontier_proj_lr_mult, out_gate_lr_mult=out_gate_lr_mult)
    out: dict[str, Any] = {"n_groups": len(groups), "n_params": len(seen)}
    if isinstance(qm, nn.Module):
        owner: dict[str, int] = {}
        for _n, p in qm.named_parameters():
            gname = str(by_id[id(p)].get("group_name", "?"))
            owner[gname] = owner.get(gname, 0) + 1
        out["qm_refiner_param_groups"] = owner  # trunk_opt_pending compat: all aux-child groups
    for gname, (_kind, mult, named) in targets.items():
        gs = [g for g in groups if g.get("group_name") == gname]
        if len(gs) != 1:
            raise AssertionError(f"expected exactly 1 {gname!r} group, got {len(gs)}")
        g = gs[0]
        ids = {id(p) for p in g["params"]}
        if ids != {id(p) for _, p in named}:
            raise AssertionError(f"{gname!r} must contain exactly {[n for n, _ in named]}")
        if not math.isclose(float(g["lr"]), float(aux_lr) * mult, rel_tol=1e-9):
            raise AssertionError(f"{gname!r} lr={g['lr']} != {mult} x aux_lr={aux_lr}")
        if float(g.get("weight_decay", 0.0)) <= 0.0:
            raise AssertionError(f"{gname!r} must be decayed")
        if not (bool(g.get("cautious", False)) and bool(g.get("cautious_wd", False))):
            raise AssertionError(f"{gname!r} must be cautious AdamW + cautious WD")
        if not bool(g.get("is_aux", False)) or str(g.get("group_name", "")).startswith("matrix_"):
            raise AssertionError(f"{gname!r} must be an aux (AdamW) group")
        out[gname] = {"lr": float(g["lr"]), "weight_decay": float(g["weight_decay"]), "n": len(ids)}
    return out


class VOSLossQ4Gen20DWithQMAux(nn.Module):
    """`(loss, metrics) = criterion(...)` + `w_c * L_qm(coarse) + w_1 * L_qm(iter-1)` (BCE+Dice @ s16).

    Masks (`ignore_pixel_mask`, `valid_frame_mask`, `sample_weights`) are shared with the main criterion.
    Absent QM tensors (plain model / eval) => exact passthrough of the wrapped criterion.
    """

    def __init__(self, criterion: nn.Module, *, coarse_weight: float = 0.15, iter1_weight: float = 0.075) -> None:
        super().__init__()
        self.criterion = criterion
        self.coarse_weight = float(coarse_weight)
        self.iter1_weight = float(iter1_weight)

    def forward(
        self,
        mask_logits: torch.Tensor,
        target_masks: torch.Tensor,
        *,
        qm_coarse_logits: torch.Tensor | None = None,
        qm_coarse_logits_iter1: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        loss, metrics = self.criterion(mask_logits, target_masks, **kwargs)
        common = dict(
            ignore_pixel_mask=kwargs.get("ignore_pixel_mask"),
            valid_frame_mask=kwargs.get("valid_frame_mask"),
            sample_weights=kwargs.get("sample_weights"),
        )
        extra: dict[str, torch.Tensor] = {}
        if qm_coarse_logits is not None and self.coarse_weight > 0.0:
            extra["loss_qm_coarse"] = compute_qm_coarse_mask_loss(qm_coarse_logits, target_masks, **common)
            loss = loss + self.coarse_weight * extra["loss_qm_coarse"]
        if qm_coarse_logits_iter1 is not None and self.iter1_weight > 0.0:
            extra["loss_qm_iter1"] = compute_qm_coarse_mask_loss(qm_coarse_logits_iter1, target_masks, **common)
            loss = loss + self.iter1_weight * extra["loss_qm_iter1"]
        if kwargs.get("return_metrics", True) and isinstance(metrics, dict):
            metrics = dict(metrics)
            for k, v in extra.items():
                metrics[k] = float(v.detach())
        return loss, metrics


def qm_aux_loss_kwargs(out: dict[str, Any]) -> dict[str, torch.Tensor]:
    """Pick QM aux tensors from a model output dict (empty for non-QM models)."""
    return {k: out[k] for k in ("qm_coarse_logits", "qm_coarse_logits_iter1") if isinstance(out.get(k), torch.Tensor)}


def patch_vos_loss_gen20d_qm_aux(criterion: nn.Module, **kw: Any) -> VOSLossQ4Gen20DWithQMAux:
    return VOSLossQ4Gen20DWithQMAux(criterion, **kw)


def unpatch_vos_loss_gen20d_qm_aux(criterion: nn.Module) -> nn.Module:
    return criterion.criterion if isinstance(criterion, VOSLossQ4Gen20DWithQMAux) else criterion


class WalnutH4K4G3StreamingModel(nn.Module):
    """Drop-in 1-pass `f_{t-1}` streaming carry wrapper for `SlidingWindowStreamingAdapter` (`W=8`/`W=16`, `N=1`)."""

    def __init__(
        self, model: nn.Module, *, alf_query_carry: bool = True, n_new_per_tick: int = 1, max_views: int = 16
    ) -> None:
        super().__init__()
        self.model = model
        self.alf_query_carry = bool(alf_query_carry)
        self.n_new_per_tick = int(n_new_per_tick)
        self.max_views = int(max_views)
        self._entries: list[dict[str, Any]] = []
        self.stats = {"carry_ticks": 0, "fresh_ticks": 0, "passthrough_ticks": 0, "evictions": 0}

    @property
    def config(self) -> Any:
        return getattr(_unwrap(self.model), "config", None)

    @property
    def cfg(self) -> Any:
        return getattr(_unwrap(self.model), "cfg", None)

    def reset(self) -> None:
        self._entries.clear()

    def _match(self, key: tuple[Any, ...], prompt: torch.Tensor, frame0: torch.Tensor) -> dict[str, Any] | None:
        for e in self._entries:
            if (
                e["key"] == key
                and e["prompt"].shape == prompt.shape
                and torch.equal(e["prompt"], prompt)
                and torch.equal(e["frame0"], frame0)
            ):
                return e
        return None

    def forward(self, frames_rgb: torch.Tensor, prompt_mask: torch.Tensor, **kwargs: Any) -> dict[str, Any]:
        raw = _unwrap(self.model)
        alf = getattr(raw, "alf", None)
        T = int(frames_rgb.shape[1])
        use = (
            self.alf_query_carry
            and self.n_new_per_tick == 1
            and alf is not None
            and type(alf).__name__ == "AttentionLatentFeedback"
            and bool(getattr(alf, "active", False))
            and not raw.training
            and T > 1
            and "alf_query_prev" not in kwargs
            and "alf_external_prev" not in kwargs
            and "eval_passes_override" not in kwargs
        )
        if not use:
            self.stats["passthrough_ticks"] += 1
            return self.model(frames_rgb, prompt_mask, **kwargs)
        key = (tuple(frames_rgb.shape[:1]) + tuple(frames_rgb.shape[2:]), frames_rgb.device, frames_rgb.dtype)
        frame0 = frames_rgb[:, 0]
        ent = self._match(key, prompt_mask, frame0)
        kw = dict(kwargs)
        kw["alf_return_slots"] = True
        if ent is not None:
            kw["alf_query_prev"] = ent["prev"]
            self.stats["carry_ticks"] += 1
        else:
            kw["eval_passes_override"] = 1
            self.stats["fresh_ticks"] += 1
        out = self.model(frames_rgb, prompt_mask, **kw)
        slots = out.pop("alf_slots")
        z_top = out.pop("alf_z_top")
        prev = ([s[:, -1:].detach().clone() for s in slots], z_top[:, -1:].detach().clone())
        if ent is None:
            ent = {"key": key, "prompt": prompt_mask.detach().clone(), "frame0": frame0.detach().clone()}
            self._entries.append(ent)
            while len(self._entries) > self.max_views:
                self._entries.pop(0)
                self.stats["evictions"] += 1
        else:
            for _i, _e in enumerate(self._entries):
                if _e is ent:
                    self._entries.pop(_i)
                    break
            self._entries.append(ent)
        ent["prev"] = prev
        return out




__all__ = [
    "G3_ALF_FRONTIER_GROUP",
    "G3_QM_OUT_GATE_GROUP",
    "QueryMaskRefinerConfig",
    "QueryMaskRefinerLoop",
    "G3QueryMaskRefinerLoop",
    "compute_qm_coarse_mask_loss",
    "make_walnut_h4k4_qm_k2_config",
    "patch_walnut_h4k4_query_mask_k2",
    "unpatch_walnut_h4k4_query_mask_k2",
    "compile_walnut_h4k4_g3_regions",
    "apply_g1_fusions_preserving_g3_order",
    "canonicalize_walnut_h4k4_forward_chain",
    "ensure_walnut_h4k4_g3_qm_outermost",
    "validate_walnut_h4k4_g3_stack",
    "g3_aux_lr_targets",
    "split_g3_aux_lr_param_groups",
    "verify_g3_optimizer_groups",
    "VOSLossQ4Gen20DWithQMAux",
    "qm_aux_loss_kwargs",
    "patch_vos_loss_gen20d_qm_aux",
    "unpatch_vos_loss_gen20d_qm_aux",
]
