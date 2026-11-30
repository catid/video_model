"""Gen 9 Frontier Architecture Pillars (`gb300_frontier_archs/gen9_frontier/arch_pillars.py`).

Implements all 3 Gen 9 structural pillars from:
  - `b300_400m_scratch/docs/gen9_frontier_architecture_vision.md` (§2, §3, §4)
  - `b300_400m_scratch/docs/gen9_optimizer_schedule_and_swa_frontier.md` (§3.3)

Strict Policy Compliance:
  - 100% from-scratch (zero pretrained backbones/teachers).
  - Zero edits to `b300_400m_scratch/` or `hyena_attn_128m/`.
  - 100% `nn.GroupNorm` on all 2D spatial convs (zero non-GN 2D norms, zero CUDAGraphs).
  - Preserves exact `48/48` Tier-1 MXFP8 & `1.0000x` 8-GPU ZeRO-1 imbalance (`0` new trunk blocks).
  - Mounts `CausalObjDistQ8` strictly at `mid_corr_block.obj_dist_q8` and `S8WindowFusion`
    strictly at `decoder.s8_win_fusion` so ALL hidden `>=64`-dim weights route to Phase-2
    `aux_conv_normuon` (`0.00 ms` exposed `opt_p50`) while gates/scalars are shielded on `C-AdamW`!
"""

from __future__ import annotations

import math
import types
from dataclasses import dataclass
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# 1. Pillar 3A Prerequisite: `640^2` SIREN `coord_step = 1/31` Fix (R15 #20)
# ---------------------------------------------------------------------------


def _siren_slice_coords_extrap(
    self: Any,
    grid_thw: tuple[int, int, int],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact R15 Lesson #20 `coord_step = 1/(ref-1)` spatial/temporal extrapolation (`0.0000` lag shift!).

    - When `T <= LT, H <= LH, W <= LW`: returns the EXACT original slice of `(coord_t, coord_h, coord_w)`
      (`0.0000` ULP parity at `256^2`, `384^2`, `512^2`!).
    - When `H > LH` or `W > LW` (e.g. `640^2` -> `H=40 > 32`, `768^2` -> `H=48 > 32`):
      extrapolates at exact pinned physical token step `1.0 / max(LH - 1, 1)` (`1/31`) so every
      overlapping spatial lag `|dy|, |dx| <= 31` has `0.0000` coordinate shift!
    """
    T, H, W = int(grid_thw[0]), int(grid_thw[1]), int(grid_thw[2])
    LT, LH, LW = (int(self.l_cache[0]), int(self.l_cache[1]), int(self.l_cache[2]))
    dev = self.coord_h.device

    if T <= LT:
        ct = self.coord_t[LT - T : LT + T - 1]
    else:
        step_t = float(getattr(self, "coord_step_t", 1.0 / max(LT - 1, 1)))
        ct = torch.arange(-(T - 1), T, device=dev, dtype=torch.float32) * step_t

    if H <= LH:
        ch = self.coord_h[LH - H : LH + H - 1]
    else:
        step_h = float(getattr(self, "coord_step_h", 1.0 / max(LH - 1, 1)))
        ch = torch.arange(-(H - 1), H, device=dev, dtype=torch.float32) * step_h

    if W <= LW:
        cw = self.coord_w[LW - W : LW + W - 1]
    else:
        step_w = float(getattr(self, "coord_step_w", 1.0 / max(LW - 1, 1)))
        cw = torch.arange(-(W - 1), W, device=dev, dtype=torch.float32) * step_w

    return ct, ch, cw


def patch_siren_640_coord_step(model: nn.Module) -> dict[str, int]:
    """Patch every `BlockDiagonalLearnableOmegaSIREN3D` in `model` for zero-shock `640^2`/`768^2` extrapolation."""
    from second_opt.vos.hyena_nd import BlockDiagonalLearnableOmegaSIREN3D

    patched = 0
    skipped = 0
    for mod in model.modules():
        if isinstance(mod, BlockDiagonalLearnableOmegaSIREN3D):
            if getattr(mod, "_gen9_siren_640_patched", False):
                skipped += 1
                continue
            LT, LH, LW = (int(mod.l_cache[0]), int(mod.l_cache[1]), int(mod.l_cache[2]))
            mod.coord_step_t = 1.0 / max(LT - 1, 1)
            mod.coord_step_h = 1.0 / max(LH - 1, 1)
            mod.coord_step_w = 1.0 / max(LW - 1, 1)
            mod._orig_gen9_slice_coords = mod.slice_coords
            mod.slice_coords = types.MethodType(_siren_slice_coords_extrap, mod)
            mod._gen9_siren_640_patched = True
            patched += 1
    return {"patched_siren_modules": patched, "skipped_already_patched": skipped}


def unpatch_siren_640_coord_step(model: nn.Module) -> int:
    """Restore original `slice_coords` on every patched `BlockDiagonalLearnableOmegaSIREN3D`."""
    from second_opt.vos.hyena_nd import BlockDiagonalLearnableOmegaSIREN3D

    restored = 0
    for mod in model.modules():
        if isinstance(mod, BlockDiagonalLearnableOmegaSIREN3D) and getattr(
            mod, "_gen9_siren_640_patched", False
        ):
            mod.slice_coords = mod._orig_gen9_slice_coords
            delattr(mod, "_orig_gen9_slice_coords")
            delattr(mod, "_gen9_siren_640_patched")
            restored += 1
    return restored


# ---------------------------------------------------------------------------
# 2. Pillar 1: From-Scratch Learned `Q=8` Causal Object + Distractor Queries
#    (`CausalObjDistQ8`, mounted strictly at `mid_corr_block.obj_dist_q8`)
# ---------------------------------------------------------------------------


def _tag_no_wd(module_or_param: nn.Module | nn.Parameter) -> None:
    if isinstance(module_or_param, nn.Parameter):
        module_or_param._no_weight_decay = True  # type: ignore[attr-defined]
    else:
        for p in module_or_param.parameters():
            p._no_weight_decay = True  # type: ignore[attr-defined]


def _make_2d_sin_pos(hp: int, wp: int, dim: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Pure functional 2D sinusoidal positional encoding `[1, Hp*Wp, dim]` (zero cache mutation!)."""
    half = dim // 2
    q = half // 2
    ys = torch.linspace(-1.0, 1.0, hp, device=device, dtype=torch.float32)
    xs = torch.linspace(-1.0, 1.0, wp, device=device, dtype=torch.float32)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    freqs = torch.exp(
        torch.arange(q, device=device, dtype=torch.float32) * (-math.log(100.0) / max(1, q - 1))
    )
    ay = yy.reshape(-1, 1) * freqs.view(1, q) * math.pi
    ax = xx.reshape(-1, 1) * freqs.view(1, q) * math.pi
    pe = torch.cat([torch.sin(ay), torch.cos(ay), torch.sin(ax), torch.cos(ax)], dim=-1)  # [N, 4*q]
    if pe.shape[-1] < dim:
        pe = F.pad(pe, (0, dim - pe.shape[-1]))
    return pe.unsqueeze(0).to(dtype=dtype)


class CausalObjDistQ8(nn.Module):
    """Gen 9 Pillar 1: Learned `Q=8` (`4` FG w/ pinned `Q_fg[0]` + `4` Distractor) Causal Object Queries.

    Exact blueprint from `gen9_frontier_architecture_vision.md` §2.2–2.3 and
    `gen9_optimizer_schedule_and_swa_frontier.md` §3.3:
      - Mounted under `mid_corr_block.obj_dist_q8` -> Phase-2 `aux_conv_normuon` (`0.00 ms` exposed `opt_p50`),
        with `base_queries`, `gate_fg`, `gate_bg`, `gamma_q`, `alpha_q`, and norms shielded on `C-AdamW`!
      - Strictly causal scan (`t=0` init -> `t=1..T-1` occlusion-gated update) with zero D2H syncs.
      - Dual readout: (A) mid-trunk `s=16` zero-init Q-to-Spatial residual, (B) decoder `s=4`
        competitive LogSumExp mask bias (`bias_s4 = LSE(Q_fg) - LSE(Q_bg)` + `bg_lse` for `L_q_dist`).
    """

    def __init__(
        self,
        d_model: int = 2048,
        c_f4: int = 128,
        d_q: int = 256,
        n_fg: int = 4,
        n_bg: int = 4,
        n_heads: int = 4,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.c_f4 = int(c_f4)
        self.d_q = int(d_q)
        self.n_fg = int(n_fg)
        self.n_bg = int(n_bg)
        self.n_q = self.n_fg + self.n_bg
        self.n_heads = int(n_heads)
        self.head_dim = self.d_q // self.n_heads
        self.eps = float(eps)
        if self.n_heads * self.head_dim != self.d_q:
            raise ValueError(f"d_q={d_q} must be divisible by n_heads={n_heads}")

        # Base learned queries (`[8, 256]`: min=8<64 -> auto-safe on C-AdamW, tagged no-WD)
        self.base_queries = nn.Parameter(torch.randn(self.n_q, self.d_q) * 0.02)
        _tag_no_wd(self.base_queries)

        # Mid-trunk input/output projections (hidden 2D matrices -> Phase-2 aux_conv_normuon!)
        self.f_in_proj = nn.Linear(self.d_model, self.d_q, bias=False)
        self.mid_out_proj = nn.Linear(self.d_q, self.d_model, bias=False)
        nn.init.normal_(self.f_in_proj.weight, std=min(0.02, 1.0 / math.sqrt(float(self.d_model))))
        nn.init.normal_(self.mid_out_proj.weight, std=min(0.02, 1.0 / math.sqrt(float(self.d_q))))

        # Spatial-to-Query Cross-Attention (`d_q=256`, `4x64` heads)
        self.s2q_q = nn.Linear(self.d_q, self.d_q, bias=False)
        self.s2q_k = nn.Linear(self.d_q, self.d_q, bias=False)
        self.s2q_v = nn.Linear(self.d_q, self.d_q, bias=False)
        self.s2q_o = nn.Linear(self.d_q, self.d_q, bias=False)

        # Query-to-Query Competition Self-Attention + FFN (`256 -> 512 -> 256`)
        self.q2q_q = nn.Linear(self.d_q, self.d_q, bias=False)
        self.q2q_k = nn.Linear(self.d_q, self.d_q, bias=False)
        self.q2q_v = nn.Linear(self.d_q, self.d_q, bias=False)
        self.q2q_o = nn.Linear(self.d_q, self.d_q, bias=False)
        self.q_ffn_up = nn.Linear(self.d_q, 2 * self.d_q, bias=False)
        self.q_ffn_down = nn.Linear(2 * self.d_q, self.d_q, bias=False)

        # Mid-trunk Query-to-Spatial Readout Cross-Attention
        self.q2s_q = nn.Linear(self.d_q, self.d_q, bias=False)
        self.q2s_k = nn.Linear(self.d_q, self.d_q, bias=False)
        self.q2s_v = nn.Linear(self.d_q, self.d_q, bias=False)
        self.q2s_o = nn.Linear(self.d_q, self.d_q, bias=False)

        # Occlusion-gated causal update MLPs (explicitly shielded on C-AdamW via _no_weight_decay!)
        self.gate_fg = nn.Linear(2 * self.d_q + 1, self.d_q, bias=True)
        self.gate_bg = nn.Linear(2 * self.d_q, self.d_q, bias=True)
        nn.init.zeros_(self.gate_fg.weight)
        nn.init.constant_(self.gate_fg.bias, -1.0)
        nn.init.zeros_(self.gate_bg.weight)
        nn.init.constant_(self.gate_bg.bias, -1.0)
        _tag_no_wd(self.gate_fg)
        _tag_no_wd(self.gate_bg)

        # RMSNorm scale parameters (1D -> C-AdamW, tagged no-WD)
        self.norm_f_w = nn.Parameter(torch.ones(self.d_q))
        self.norm_q_w = nn.Parameter(torch.ones(self.d_q))
        self.norm_self_w = nn.Parameter(torch.ones(self.d_q))
        self.norm_ffn_w = nn.Parameter(torch.ones(self.d_q))
        for nw in (self.norm_f_w, self.norm_q_w, self.norm_self_w, self.norm_ffn_w):
            _tag_no_wd(nw)

        # Decoder s=4 bilinear readout projection (`d_q=256 -> c_f4=128` applied to Q=8 queries instead of
        # 524,288 s=4 pixels: mathematically identical q^T W f4, 2048x fewer FLOPs, -268 MB HBM, Phase-2 NorMuon!)
        self.q_to_f4 = nn.Linear(self.d_q, self.c_f4, bias=False)
        nn.init.normal_(self.q_to_f4.weight, std=min(0.02, 1.0 / math.sqrt(float(self.d_q))))

        # Zero-init residual gates (exact identity at step 0!)
        self.gamma_q = nn.Parameter(torch.zeros(1))
        self.alpha_q = nn.Parameter(torch.zeros(1))
        self.apply_no_wd_tags()

    def apply_no_wd_tags(self) -> None:
        """Tag gate/query/norm/scalar params `_no_weight_decay=True` (must re-apply after `.to(meta)`!)."""
        _tag_no_wd(self.base_queries)
        _tag_no_wd(self.gate_fg)
        _tag_no_wd(self.gate_bg)
        for nw in (self.norm_f_w, self.norm_q_w, self.norm_self_w, self.norm_ffn_w):
            _tag_no_wd(nw)
        _tag_no_wd(self.gamma_q)
        _tag_no_wd(self.alpha_q)

    def _rms_norm(self, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(x, (x.shape[-1],), weight.to(dtype=x.dtype), self.eps)

    def _mha(
        self,
        q_in: torch.Tensor,
        kv_in: torch.Tensor,
        wq: nn.Linear,
        wk: nn.Linear,
        wv: nn.Linear,
        wo: nn.Linear,
        *,
        attn_bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # q_in: [B, Lq, D], kv_in: [B, Lkv, D]
        B, Lq, D = q_in.shape
        Lkv = kv_in.shape[1]
        H, hd = self.n_heads, self.head_dim
        q = wq(q_in).view(B, Lq, H, hd).transpose(1, 2)
        k = wk(kv_in).view(B, Lkv, H, hd).transpose(1, 2)
        v = wv(kv_in).view(B, Lkv, H, hd).transpose(1, 2)
        bias = attn_bias.to(dtype=q.dtype) if attn_bias is not None else None
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        return wo(out.transpose(1, 2).reshape(B, Lq, D))

    def _s2q_masked_read_kv(
        self,
        q_prev: torch.Tensor,
        k_t: torch.Tensor,
        v_t: torch.Tensor,
        fg_prob_t: torch.Tensor,
        bg_allow_t: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Spatial-to-Query read with pre-projected `[B, H, N, hd]` K/V + FG overlap guard."""
        B, N = fg_prob_t.shape
        H, hd = self.n_heads, self.head_dim
        fg_bias = torch.log(fg_prob_t.clamp_min(1e-4)).unsqueeze(1).expand(B, self.n_fg, N)
        bg_bias = torch.log(bg_allow_t.clamp_min(1e-4)).unsqueeze(1).expand(B, self.n_bg, N)
        attn_bias = torch.cat([fg_bias, bg_bias], dim=1).unsqueeze(1).to(dtype=v_t.dtype)  # [B, 1, Q, N]

        q_n = self._rms_norm(q_prev, self.norm_q_w)
        q = self.s2q_q(q_n).view(B, self.n_q, H, hd).transpose(1, 2)  # [B, H, Q, hd]
        out = F.scaled_dot_product_attention(q, k_t, v_t, attn_mask=attn_bias)
        dq = self.s2q_o(out.transpose(1, 2).reshape(B, self.n_q, self.d_q))

        bg_w = bg_allow_t / bg_allow_t.sum(dim=-1, keepdim=True).clamp_min(1e-4)
        fg_overlap_guard = (bg_w * fg_prob_t).sum(dim=-1).clamp(0.0, 1.0)  # [B]
        return dq, fg_overlap_guard

    def _q2q_compete(self, q_in: torch.Tensor) -> torch.Tensor:
        """Query-to-Query Self-Attention + FFN (FG queries repel Distractor queries!)."""
        qn = self._rms_norm(q_in, self.norm_self_w)
        q_h = q_in + self._mha(qn, qn, self.q2q_q, self.q2q_k, self.q2q_v, self.q2q_o)
        qf = self._rms_norm(q_h, self.norm_ffn_w)
        return q_h + self.q_ffn_down(F.silu(self.q_ffn_up(qf)))

    def _scan_one_step(
        self,
        q_cur: torch.Tensor,
        q_fg0_pinned: torch.Tensor,
        k_t: torch.Tensor,
        v_t: torch.Tensor,
        fg_t: torch.Tensor,
        bg_t: torch.Tensor,
        occ_t_scalar: torch.Tensor,
    ) -> torch.Tensor:
        """Single strictly-causal recurrent step (`t-1 -> t`): compiles ONCE and shares across ALL T=8/16!"""
        B = q_cur.shape[0]
        dq_t, fg_ov = self._s2q_masked_read_kv(q_cur, k_t, v_t, fg_t, bg_t)
        dq_t = self._q2q_compete(dq_t)

        occ_t = occ_t_scalar.view(B, 1, 1).to(dtype=q_cur.dtype)
        q_fg_prev = q_cur[:, 1 : self.n_fg]
        dq_fg = dq_t[:, 1 : self.n_fg]
        occ_exp = occ_t.expand(B, self.n_fg - 1, 1)
        g_fg = torch.sigmoid(self.gate_fg(torch.cat([q_fg_prev, dq_fg, occ_exp], dim=-1))) * (occ_t * occ_t)
        q_fg_new = (1.0 - g_fg) * q_fg_prev + g_fg * dq_fg

        q_bg_prev = q_cur[:, self.n_fg :]
        dq_bg = dq_t[:, self.n_fg :]
        bg_guard = (1.0 - fg_ov).view(B, 1, 1).to(dtype=q_cur.dtype)
        g_bg = torch.sigmoid(self.gate_bg(torch.cat([q_bg_prev, dq_bg], dim=-1))) * bg_guard
        q_bg_new = (1.0 - g_bg) * q_bg_prev + g_bg * dq_bg

        q_next_unnorm = torch.cat([q_fg0_pinned, q_fg_new, q_bg_new], dim=1)
        q_next = self._rms_norm(q_next_unnorm, self.norm_q_w)
        return torch.cat([q_fg0_pinned, q_next[:, 1:]], dim=1)

    def forward(
        self,
        x_norm: torch.Tensor,
        prompt_mask: torch.Tensor,
        p_mid: torch.Tensor,
        conf: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """a077ac9 compat: upstream `MidTrunkDualCorrBlockV3.forward` now calls `self.obj_dist_q8(x_norm,
        prompt_mask, p_mid, conf)` whenever the slot is non-None. Gen9 applies Q8 through `forward_mid` hooks
        (decoder-level `q8_state`), so the native call MUST be an exact no-op: zero delta and a zero margin
        (`dist_margin + 0` keeps legacy `salience_map` bit-exact when `fg_bg_margin` exists; when it is None the
        salience shifts by a constant 0.25 which cannot change any top-k ordering).
        """
        zero = p_mid.new_zeros((), dtype=torch.float32)
        return zero.to(dtype=x_norm.dtype), torch.zeros(p_mid.shape, device=p_mid.device, dtype=torch.float32)

    def forward_mid(
        self,
        x_mid: torch.Tensor,
        prompt_mask: torch.Tensor,
        *,
        mid_mask_logits: torch.Tensor | None = None,
        conf: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Strictly causal mid-trunk scan returning `(dx_mid [B,T,Hp,Wp,D], q_state [B,T,Q,d_q])`."""
        B, T, Hp, Wp, D = x_mid.shape
        N = Hp * Wp
        H, hd = self.n_heads, self.head_dim
        dev = x_mid.device
        dtype = x_mid.dtype

        # Project mid-trunk features + S2Q K/V ONCE across all B*T frames (eliminates 14 loop GEMMs!)
        f_proj = self._rms_norm(self.f_in_proj(x_mid.reshape(B * T, N, D)), self.norm_f_w).view(
            B, T, N, self.d_q
        )
        pos_2d = _make_2d_sin_pos(Hp, Wp, self.d_q, dev, f_proj.dtype)  # [1, N, d_q]
        f_pos = f_proj + pos_2d.unsqueeze(1)
        f_pos_flat = f_pos.reshape(B * T, N, self.d_q)
        k_all = self.s2q_k(f_pos_flat).view(B, T, N, H, hd).permute(0, 1, 3, 2, 4)  # [B, T, H, N, hd]
        v_all = self.s2q_v(f_pos_flat).view(B, T, N, H, hd).permute(0, 1, 3, 2, 4)  # [B, T, H, N, hd]

        # t=0 GT prompt mask at (Hp, Wp) + 3x3 dilation guard for BG queries
        pm4 = prompt_mask.unsqueeze(1) if prompt_mask.ndim == 3 else prompt_mask
        m0_avg = F.interpolate(pm4.float(), size=(Hp, Wp), mode="area")
        m0_max = F.adaptive_max_pool2d(pm4.float(), (Hp, Wp))
        m0_fg = torch.maximum(m0_avg, 0.25 * m0_max).clamp(0.0, 1.0)  # [B, 1, Hp, Wp]
        m0_dil = F.max_pool2d((m0_fg > 0.05).float(), kernel_size=3, stride=1, padding=1)
        m0_bg = (1.0 - m0_dil).clamp(0.0, 1.0)
        fg0 = m0_fg.reshape(B, N)
        bg0 = m0_bg.reshape(B, N)

        # ---- Step t=0: Masked Cross-Attn Init (Q_fg[0] PINNED read-only!) ----
        q_base = self.base_queries.to(dtype=f_proj.dtype).unsqueeze(0).expand(B, self.n_q, self.d_q)
        dq0, _ = self._s2q_masked_read_kv(q_base, k_all[:, 0], v_all[:, 0], fg0, bg0)
        q_cur = self._rms_norm(self._q2q_compete(q_base + dq0), self.norm_q_w)
        q_fg0_pinned = q_cur[:, 0:1]  # NEVER overwritten!

        q_steps: list[torch.Tensor] = [q_cur]

        # Precompute strictly-causal per-frame spatial priors for t >= 1 ONCE in 1 batched max_pool2d!
        if mid_mask_logits is not None:
            ml_f = mid_mask_logits.detach().float()
            if ml_f.ndim == 5:
                ml_f = ml_f[:, :, 0]  # [B, T, Hp, Wp]
            if ml_f.shape[-2] != Hp or ml_f.shape[-1] != Wp:
                ml_f = F.interpolate(
                    ml_f.reshape(B * T, 1, ml_f.shape[-2], ml_f.shape[-1]),
                    size=(Hp, Wp),
                    mode="bilinear",
                    align_corners=False,
                ).view(B, T, Hp, Wp)
            p_mid_all = torch.sigmoid(ml_f)  # [B, T, Hp, Wp]
            p_dil_all = F.max_pool2d(
                (p_mid_all > 0.20).float().reshape(B * T, 1, Hp, Wp), kernel_size=3, stride=1, padding=1
            ).view(B, T, N)
            fg_all = p_mid_all.reshape(B, T, N)
            bg_all = (1.0 - p_dil_all).clamp(0.0, 1.0)
        else:
            p_mid_all = None
            fg_all = None
            bg_all = None

        if conf is not None:
            occ_all = conf.detach().float().clamp(0.0, 1.0)  # [B, T]
        elif p_mid_all is not None:
            occ_all = p_mid_all.flatten(-2).max(dim=-1).values.clamp(0.0, 1.0)
        else:
            occ_all = torch.ones((B, T), device=dev, dtype=torch.float32)

        step_fn = self.__dict__.get("_compiled_scan_step") or self._scan_one_step

        # ---- Strictly Causal Scan t = 1 .. T-1 ----
        for t in range(1, T):
            if fg_all is not None and bg_all is not None:
                fg_t = fg_all[:, t]
                bg_t = bg_all[:, t]
            else:
                sim = torch.bmm(f_proj[:, t].float(), q_cur.float().transpose(1, 2)) * (self.d_q ** -0.5)
                fg_t = torch.sigmoid(
                    torch.logsumexp(sim[:, :, : self.n_fg], dim=-1) - torch.logsumexp(sim[:, :, self.n_fg :], dim=-1)
                )
                bg_t = (1.0 - fg_t).clamp(0.0, 1.0)

            q_cur = step_fn(q_cur, q_fg0_pinned, k_all[:, t], v_all[:, t], fg_t, bg_t, occ_all[:, t])
            q_steps.append(q_cur)

        q_state = torch.stack(q_steps, dim=1)  # [B, T, Q, d_q]

        # ---- (A) Mid-Trunk Q-to-Spatial Readout (zero-init tanh(gamma_q) residual!) ----
        f_flat = f_proj.reshape(B * T, N, self.d_q)
        q_flat = q_state.reshape(B * T, self.n_q, self.d_q)
        read_mid = self._mha(f_flat, q_flat, self.q2s_q, self.q2s_k, self.q2s_v, self.q2s_o)
        dx_mid = (
            torch.tanh(self.gamma_q.to(dtype=dtype))
            * self.mid_out_proj(read_mid).view(B, T, Hp, Wp, D).to(dtype=dtype)
        )
        return dx_mid, q_state

    def compute_s4_readout(
        self,
        f4: torch.Tensor,
        q_state: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Decoder `s=4` competitive LogSumExp readout (`§2.2` (B)) via associative `(q @ W) @ f4` (`2048x` faster!)."""
        B, T, Q, dq = q_state.shape
        BT, c4, H4, W4 = f4.shape
        # Project ONLY the Q=8 queries (`[B*T, Q, d_q] -> [B*T, Q, c4]`) instead of 524,288 s=4 pixels!
        q_f4 = self.q_to_f4(q_state.reshape(BT, Q, dq).to(dtype=f4.dtype))  # [BT, Q, c4]
        scale = float(c4) ** -0.5
        mq = torch.bmm(q_f4, f4.reshape(BT, c4, H4 * W4)).float() * scale  # [BT, Q, H4*W4]
        fg_lse = torch.logsumexp(mq[:, : self.n_fg], dim=1, keepdim=True).view(BT, 1, H4, W4)
        bg_lse = torch.logsumexp(mq[:, self.n_fg :], dim=1, keepdim=True).view(BT, 1, H4, W4)
        bias_s4 = fg_lse - bg_lse  # [BT, 1, H4, W4] FP32
        slot_bias_s4 = (self.alpha_q.float() * bias_s4).to(dtype=f4.dtype)
        return slot_bias_s4, bias_s4.view(B, T, 1, H4, W4), bg_lse.view(B, T, 1, H4, W4)


def compute_causal_obj_dist_q8_loss(
    q8_bias_s4: torch.Tensor,
    q8_bg_lse_s4: torch.Tensor,
    target_masks: torch.Tensor,
    *,
    distractor_mask: torch.Tensor | None = None,
    valid_frame_mask: torch.Tensor | None = None,
    ignore_pixel_mask: torch.Tensor | None = None,
    aux_weight: float = 0.15,
    dist_weight: float = 0.10,
    return_metrics: bool = False,
) -> tuple[torch.Tensor, dict[str, float]]:
    """End-to-end `s=4` supervision for `CausalObjDistQ8` (`L_q_aux=0.15*BCE_Dice + L_q_dist=0.10*BCE`)."""
    B, T, _, H4, W4 = q8_bias_s4.shape
    dev = q8_bias_s4.device
    zero = torch.zeros((), device=dev, dtype=torch.float32)
    if T <= 1:
        return zero, {"loss_q8_aux": 0.0, "loss_q8_dist": 0.0}

    with torch.amp.autocast(device_type=dev.type, enabled=False):
        t_prop = target_masks[:, 1:].float()  # [B, T-1, 1, H, W]
        t_s4 = F.interpolate(
            t_prop.reshape(B * (T - 1), 1, t_prop.shape[-2], t_prop.shape[-1]),
            size=(H4, W4),
            mode="area",
        )
        t_s4 = (t_s4 >= 0.25).float()

        b_prop = q8_bias_s4[:, 1:].float().reshape(B * (T - 1), 1, H4, W4)
        bg_prop = q8_bg_lse_s4[:, 1:].float().reshape(B * (T - 1), 1, H4, W4)

        if valid_frame_mask is not None:
            vf = valid_frame_mask[:, 1:].reshape(B * (T - 1), 1, 1, 1).float()
        else:
            vf = torch.ones((B * (T - 1), 1, 1, 1), device=dev, dtype=torch.float32)

        if ignore_pixel_mask is not None:
            ign_p = ignore_pixel_mask[:, 1:].float().reshape(B * (T - 1), 1, ignore_pixel_mask.shape[-2], ignore_pixel_mask.shape[-1])
            ign_s4 = (F.adaptive_max_pool2d(ign_p, (H4, W4)) > 0.5).float()
            pix_ok = vf * (1.0 - ign_s4)
        else:
            pix_ok = vf.expand_as(t_s4)

        pix_den = pix_ok.sum().clamp_min(1.0)
        bce = (F.binary_cross_entropy_with_logits(b_prop, t_s4, reduction="none") * pix_ok).sum() / pix_den

        probs = torch.sigmoid(b_prop) * pix_ok
        tgt_m = t_s4 * pix_ok
        inter = (probs * tgt_m).sum(dim=(1, 2, 3))
        denom = probs.sum(dim=(1, 2, 3)) + tgt_m.sum(dim=(1, 2, 3)) + 1.0
        vf_1d = vf.reshape(-1)
        dice_per = 1.0 - (2.0 * inter + 1.0) / denom
        dice = (dice_per * vf_1d).sum() / vf_1d.sum().clamp_min(1.0)
        l_q_aux = 0.5 * bce + 0.5 * dice

        # Explicit Distractor Supervision (`L_q_dist`): teaches Q_bg[0..3] to lock onto same-video siblings!
        if distractor_mask is not None and float(dist_weight) > 0.0:
            d_prop = distractor_mask[:, 1:].float()
            if d_prop.ndim == 4:
                d_prop = d_prop.unsqueeze(2)
            d_s4 = (
                F.adaptive_max_pool2d(
                    d_prop.reshape(B * (T - 1), 1, d_prop.shape[-2], d_prop.shape[-1]),
                    (H4, W4),
                )
                > 0.5
            ).float()
            # Guard target pixels so sibling supervision never penalizes true target!
            t_dil = F.max_pool2d(t_s4, kernel_size=3, stride=1, padding=1)
            d_clean = d_s4 * (1.0 - t_dil)
            has_sib = (d_clean.flatten(-2).sum(dim=-1) > 0.5).float() * vf.reshape(-1, 1)  # [BT', 1]
            # Balanced BCE on sibling-present frames: positive = clean sibling pixels, negative = target pixels
            pos_w = d_clean * pix_ok
            neg_w = t_s4 * pix_ok * has_sib.view(-1, 1, 1, 1)
            pair_w = pos_w + neg_w
            pair_tgt = pos_w.clamp(0.0, 1.0)
            l_q_dist = (
                F.binary_cross_entropy_with_logits(bg_prop, pair_tgt, reduction="none") * pair_w
            ).sum() / pair_w.sum().clamp_min(1.0)
        else:
            l_q_dist = zero

        total = float(aux_weight) * l_q_aux + float(dist_weight) * l_q_dist
        if return_metrics and not torch.compiler.is_compiling():
            return total, {
                "loss_q8_aux": float(l_q_aux.detach().item()),
                "loss_q8_dist": float(l_q_dist.detach().item()),
            }
        return total, {}


# ---------------------------------------------------------------------------
# 3. Pillar 2: Fine-Resolution `s=8` Stem Skip + 3D/2D Window FlashAttention
#    (`S8WindowFusion`, mounted strictly at `decoder.s8_win_fusion`, 100% GN!)
# ---------------------------------------------------------------------------


class S8WindowFusion(nn.Module):
    """Gen 9 Pillar 2: Near-free `s=8` stem skip + 2-stage `(Tx4x4)` 3D & shifted `(8x8)` Window FlashAttn.

    Exact blueprint from `gen9_frontier_architecture_vision.md` §3.2–3.3 and
    `gen9_optimizer_schedule_and_swa_frontier.md` §3.3:
      - Mounted strictly under `decoder.s8_win_fusion` -> Phase-2 `aux_conv_normuon` (`0.00 ms` opt!).
      - 100% `nn.GroupNorm` on spatial 2D convs (`ConvGNAct(..., norm_type="gn")`), `F.rms_norm` strictly
        on flat 1D attention tokens (ZERO non-GN 2D norms!).
      - Dynamic pad/unpad to multiples of `8` with explicit attention validity mask -> handles arbitrary
        val aspect ratios cleanly (`0` cache mutation, `0` padding overhead at `512^2` `64x64` & `640^2` `80x80`!).
    """

    def __init__(
        self,
        dec_dim: int = 256,
        c4: int = 128,
        c8: int = 128,
        c_w: int = 128,
        n_heads: int = 2,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        from second_opt.vos.models import ConvGNAct

        self.dec_dim = int(dec_dim)
        self.c4 = int(c4)
        self.c8 = int(c8)
        self.c_w = int(c_w)
        self.n_heads = int(n_heads)
        self.head_dim = self.c_w // self.n_heads
        self.eps = float(eps)
        if self.n_heads * self.head_dim != self.c_w:
            raise ValueError(f"c_w={c_w} must be divisible by n_heads={n_heads}")

        # 1. Near-free s=8 stem skip from already-computed f_s4 (`100%` orig GroupNorm!)
        self.f_s4_to_s8 = ConvGNAct(self.c4, self.c8, k=3, stride=2, padding=1, norm_type="gn")
        self.m0_s8_gate = nn.Conv2d(1, self.c8, kernel_size=1, bias=False)
        nn.init.zeros_(self.m0_s8_gate.weight)
        _tag_no_wd(self.m0_s8_gate)

        # Zero-cat fusion `[f8 (dec_dim), f_s8 (c8)] -> dec_dim` (`100%` orig GroupNorm!)
        self.fuse_s8 = ConvGNAct(self.dec_dim + self.c8, self.dec_dim, k=3, stride=1, padding=1, norm_type="gn")

        # 2. 2-Stage Window FlashAttention (`c_w=128`, `2x64` heads -> Phase-2 aux_conv_normuon!)
        self.proj_in = nn.Conv2d(self.dec_dim, self.c_w, kernel_size=1, bias=False)
        self.proj_out = nn.Conv2d(self.c_w, self.dec_dim, kernel_size=1, bias=False)
        nn.init.normal_(self.proj_in.weight, std=min(0.02, 1.0 / math.sqrt(float(self.dec_dim))))
        nn.init.normal_(self.proj_out.weight, std=min(0.02, 1.0 / math.sqrt(float(self.c_w))))

        # Stage A: `(T x 4 x 4)` 3D Spatio-Temporal Window Self-Attention + FFN
        self.win3d_qkv = nn.Linear(self.c_w, 3 * self.c_w, bias=False)
        self.win3d_o = nn.Linear(self.c_w, self.c_w, bias=False)
        self.win3d_ffn_up = nn.Linear(self.c_w, 2 * self.c_w, bias=False)
        self.win3d_ffn_down = nn.Linear(2 * self.c_w, self.c_w, bias=False)

        # Stage B: Shifted `(-2, -2)` `(8 x 8)` 2D Spatial Window Self-Attention + FFN
        self.win2d_qkv = nn.Linear(self.c_w, 3 * self.c_w, bias=False)
        self.win2d_o = nn.Linear(self.c_w, self.c_w, bias=False)
        self.win2d_ffn_up = nn.Linear(self.c_w, 2 * self.c_w, bias=False)
        self.win2d_ffn_down = nn.Linear(2 * self.c_w, self.c_w, bias=False)

        self.norm_a1 = nn.Parameter(torch.ones(self.c_w))
        self.norm_a2 = nn.Parameter(torch.ones(self.c_w))
        self.norm_b1 = nn.Parameter(torch.ones(self.c_w))
        self.norm_b2 = nn.Parameter(torch.ones(self.c_w))
        for nw in (self.norm_a1, self.norm_a2, self.norm_b1, self.norm_b2):
            _tag_no_wd(nw)

        # Zero-init residual gate (`0.0` at step 0 -> exact zero-shock warm stability!)
        self.gamma_s8 = nn.Parameter(torch.zeros(1))
        self.apply_no_wd_tags()

    def apply_no_wd_tags(self) -> None:
        """Tag prompt-gate/norm/scalar params `_no_weight_decay=True` (survives `.to(meta)`!)."""
        _tag_no_wd(self.m0_s8_gate)
        for nw in (self.norm_a1, self.norm_a2, self.norm_b1, self.norm_b2):
            _tag_no_wd(nw)
        _tag_no_wd(self.gamma_s8)

    def _win_attn(
        self,
        x: torch.Tensor,
        qkv_lin: nn.Linear,
        o_lin: nn.Linear,
        *,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # x: [N_win, Seq, c_w]
        Nw, S, C = x.shape
        H, hd = self.n_heads, self.head_dim
        qkv = qkv_lin(x).view(Nw, S, 3, H, hd)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)  # [Nw, H, S, hd]
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        return o_lin(out.transpose(1, 2).reshape(Nw, S, C))

    def forward(
        self,
        f8: torch.Tensor,
        f_s4: torch.Tensor,
        prompt_mask: torch.Tensor,
        B: int,
        T: int,
    ) -> torch.Tensor:
        """Fuse `f_s4 -> f_s8` skip + `m0_s8` prompt cue + `(Tx4x4)` & shifted `(8x8)` Window FlashAttn."""
        BT, C_dec, H8, W8 = f8.shape
        # 1. Near-free s=8 stem skip (`f_s4`: [BT, c4, H4, W4] -> [BT, c8, H8, W8])
        f_s8 = self.f_s4_to_s8(f_s4)
        if f_s8.shape[-2] != H8 or f_s8.shape[-1] != W8:
            f_s8 = F.interpolate(f_s8, size=(H8, W8), mode="bilinear", align_corners=False)

        # Inject t=0 prompt mask into t=0 frame ONLY via zero-init 1x1 gate!
        pm4 = prompt_mask.unsqueeze(1) if prompt_mask.ndim == 3 else prompt_mask  # [B, 1, H, W]
        m0_s8 = F.interpolate(pm4.float(), size=(H8, W8), mode="area").to(dtype=f_s8.dtype)
        m0_cue = self.m0_s8_gate(m0_s8)  # [B, c8, H8, W8]
        # Pure functional scatter into t=0 (compile-safe, zero in-place autograd hazard!)
        f_s8_5d = f_s8.view(B, T, self.c8, H8, W8)
        if T > 1:
            f_s8_5d = torch.cat([f_s8_5d[:, 0:1] + m0_cue.unsqueeze(1), f_s8_5d[:, 1:]], dim=1)
        else:
            f_s8_5d = f_s8_5d + m0_cue.unsqueeze(1)
        f_s8 = f_s8_5d.reshape(BT, self.c8, H8, W8)

        # Native zero-cat fusion `[f8, f_s8] -> f8_fused` (`100%` orig GroupNorm!)
        if hasattr(self.fuse_s8, "forward_zero_cat"):
            f8_fused = self.fuse_s8.forward_zero_cat(f8, f_s8)
        else:
            f8_fused = self.fuse_s8(torch.cat([f8, f_s8], dim=1))

        # 2. Project to `c_w=128` & dynamic pad to multiple of 8 (0 pad @ 512^2 `64x64` & 640^2 `80x80`!)
        h = self.proj_in(f8_fused)  # [BT, c_w, H8, W8]
        pad_h = (8 - (H8 % 8)) % 8
        pad_w = (8 - (W8 % 8)) % 8
        if pad_h > 0 or pad_w > 0:
            h = F.pad(h, (0, pad_w, 0, pad_h))
        Hp8, Wp8 = H8 + pad_h, W8 + pad_w
        h_bhwc = h.view(B, T, self.c_w, Hp8, Wp8).permute(0, 1, 3, 4, 2).contiguous()  # [B, T, Hp8, Wp8, c_w]

        # ---- Stage A: `(T x 4 x 4)` 3D Spatio-Temporal Window Self-Attention ----
        nh4, nw4 = Hp8 // 4, Wp8 // 4
        # [B, T, nh4, 4, nw4, 4, c_w] -> [B*nh4*nw4, T*16, c_w]
        w3 = (
            h_bhwc.view(B, T, nh4, 4, nw4, 4, self.c_w)
            .permute(0, 2, 4, 1, 3, 5, 6)
            .reshape(B * nh4 * nw4, T * 16, self.c_w)
        )
        w3_n = F.rms_norm(w3, (self.c_w,), self.norm_a1.to(dtype=w3.dtype), self.eps)
        w3 = w3 + self._win_attn(w3_n, self.win3d_qkv, self.win3d_o)
        w3_fn = F.rms_norm(w3, (self.c_w,), self.norm_a2.to(dtype=w3.dtype), self.eps)
        w3 = w3 + self.win3d_ffn_down(F.silu(self.win3d_ffn_up(w3_fn)))
        h_bhwc = (
            w3.view(B, nh4, nw4, T, 4, 4, self.c_w)
            .permute(0, 3, 1, 4, 2, 5, 6)
            .reshape(B, T, Hp8, Wp8, self.c_w)
        )

        # ---- Stage B: Shifted `(-2, -2)` `(8 x 8)` Spatial Window Self-Attention ----
        h_sh = torch.roll(h_bhwc, shifts=(-2, -2), dims=(2, 3))
        nh8, nw8 = Hp8 // 8, Wp8 // 8
        w2 = (
            h_sh.view(B * T, nh8, 8, nw8, 8, self.c_w)
            .permute(0, 1, 3, 2, 4, 5)
            .reshape(B * T * nh8 * nw8, 64, self.c_w)
        )
        w2_n = F.rms_norm(w2, (self.c_w,), self.norm_b1.to(dtype=w2.dtype), self.eps)
        w2 = w2 + self._win_attn(w2_n, self.win2d_qkv, self.win2d_o)
        w2_fn = F.rms_norm(w2, (self.c_w,), self.norm_b2.to(dtype=w2.dtype), self.eps)
        w2 = w2 + self.win2d_ffn_down(F.silu(self.win2d_ffn_up(w2_fn)))
        h_sh = (
            w2.view(B, T, nh8, nw8, 8, 8, self.c_w)
            .permute(0, 1, 2, 4, 3, 5, 6)
            .reshape(B, T, Hp8, Wp8, self.c_w)
        )
        h_out = torch.roll(h_sh, shifts=(2, 2), dims=(2, 3))
        if pad_h > 0 or pad_w > 0:
            h_out = h_out[:, :, :H8, :W8, :]
        h_chw = h_out.permute(0, 1, 4, 2, 3).reshape(BT, self.c_w, H8, W8).contiguous()

        delta = torch.tanh(self.gamma_s8.to(dtype=f8_fused.dtype)) * self.proj_out(h_chw)
        return f8_fused + delta


# ---------------------------------------------------------------------------
# 4. Zero-Edit Clean Attachment Helpers (Compile-Safe `fullgraph=True`!)
# ---------------------------------------------------------------------------


def _gen9_decoder_forward_with_q8(
    self: Any,
    taps: Sequence[torch.Tensor],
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
    q8_state: torch.Tensor | None = None,
) -> dict[str, Any]:
    """Wave 5 pure-BF16 `SimpleFPNSkipDecoderV2.forward` + `q8_state` `s=4` competitive readout (`fullgraph=True`)."""
    from gb300_speedup_lab.loss_corr.stem_decoder_lossless_wave5 import (
        _bilinear_keep_dtype,
        _seq_conv_gn_act_zero_cat_2,
    )
    from second_opt.vos.models import SobelBoundaryConvexUpsample2x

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

    if self.patch_size >= 16:
        f8 = _bilinear_keep_dtype(f16, scale_factor=2.0)
        f8 = self.up16_8(f8)
    else:
        f8 = self.up16_8(f16)

    if self.s8_anchor_corr is not None and prompt_mask is not None:
        f8 = self.s8_anchor_corr(f8, f_s4, prompt_mask, u_flow_s16, B, T)

    if self.s4_prompt_skip is not None and prompt_mask is not None:
        f_s4 = self.s4_prompt_skip(f_s4, prompt_mask, B, T)

    f4_up = _bilinear_keep_dtype(f8, size=f_s4.shape[-2:])
    devos_skip = getattr(self, "devos_skip", None)
    if devos_skip is not None:
        f_s4 = devos_skip(f8, f4_up, f_s4)
    f4 = _seq_conv_gn_act_zero_cat_2(self.fuse_s4, f4_up, f_s4)

    pass1_mask_logits_s4: torch.Tensor | None = None
    unc_logits: torch.Tensor | None = None
    iter_corr = getattr(self, "iter_corr", None)
    if iter_corr is not None:
        f4, pass1_mask_logits_s4, unc_logits = iter_corr(
            f4, prompt_mask, occ_logits, B=B, T=T
        )

    # Gen 9 Pillar 1: `CausalObjDistQ8` decoder `s=4` competitive mask readout!
    q8_bias_s4: torch.Tensor | None = None
    q8_bg_lse_s4: torch.Tensor | None = None
    obj_q8_ref = self.__dict__.get("_gen9_obj_dist_q8_ref")
    if q8_state is not None and obj_q8_ref is not None:
        q8_slot_bias, q8_bias_s4, q8_bg_lse_s4 = obj_q8_ref.compute_s4_readout(f4, q8_state)
        slot_bias_s4 = q8_slot_bias if slot_bias_s4 is None else (slot_bias_s4 + q8_slot_bias)

    if slot_bias_s4 is None and slot_fn_s4 is not None:
        slot_bias_s4 = slot_fn_s4(f4)

    f2: torch.Tensor | None = None
    sobel_mag: torch.Tensor | None = None
    pixelshuffle_4x = getattr(self, "pixelshuffle_4x", None)
    if pixelshuffle_4x is not None:
        res = pixelshuffle_4x(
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
            logits_full = logits_full + _bilinear_keep_dtype(
                slot_bias_s4.to(dtype=logits_full.dtype), size=out_hw
            )
    else:
        assert self.fuse_s2 is not None
        f2_up = _bilinear_keep_dtype(f4, size=f_s2.shape[-2:])
        f2 = _seq_conv_gn_act_zero_cat_2(self.fuse_s2, f2_up, f_s2)
        logits_s2_bias = (
            _bilinear_keep_dtype(slot_bias_s4.to(dtype=f2.dtype), size=f2.shape[-2:])
            if slot_bias_s4 is not None
            else None
        )
        if isinstance(self.s2_convex_up, SobelBoundaryConvexUpsample2x):
            res = self.s2_convex_up(
                f2, out_hw, frames_rgb=frames_rgb, logits_s2_bias=logits_s2_bias, return_sobel_mag=return_feats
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
            logits_full = _bilinear_keep_dtype(logits_s2, size=out_hw)

    out: dict[str, Any] = {
        "mask_logits": logits_full.view(B, T, 1, out_hw[0], out_hw[1]),
        "occ_logits": occ_logits,
    }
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
                aux_list.append(ah(pm).view(B, T, 1, Hp, Wp))
        if self.aux_head_s8 is not None:
            aux_list.append(self.aux_head_s8(f8).view(B, T, 1, f8.shape[-2], f8.shape[-1]))
        out["aux_mask_logits"] = aux_list
        if q8_bias_s4 is not None:
            out["q8_bias_s4"] = q8_bias_s4
        if q8_bg_lse_s4 is not None:
            out["q8_bg_lse_s4"] = q8_bg_lse_s4
    return out


def patch_s8_window_fusion(
    raw_model: nn.Module,
    *,
    c8: int = 128,
    c_w: int = 128,
    n_heads: int = 2,
) -> dict[str, Any]:
    """Attach `S8WindowFusion` strictly at `raw_model.decoder.s8_win_fusion` BEFORE `partition_vos_model`!

    Zero parameter duplication (`s8_anchor_corr` stored as non-Module callable in `decoder.__dict__`),
    exact `decoder.s8_win_fusion.*` naming -> Phase-2 `aux_conv_normuon`, `100%` original `GroupNorm`!
    """
    dec = getattr(raw_model, "decoder", None)
    if dec is None:
        raise RuntimeError("Model has no `.decoder` attribute for S8WindowFusion")
    if hasattr(dec, "s8_win_fusion") and isinstance(dec.s8_win_fusion, S8WindowFusion):
        return {"patched": 0, "skipped": 1, "added_params": 0}

    dev = next(raw_model.parameters()).device
    dec_dim = int(getattr(dec, "dec_dim", 256))
    c4 = int(getattr(raw_model.config, "stem_c4", 128))
    mod = S8WindowFusion(dec_dim=dec_dim, c4=c4, c8=c8, c_w=c_w, n_heads=n_heads).to(dev)
    mod.apply_no_wd_tags()
    # a077ac9: upstream decoder pre-declares `self.s8_win_fusion = None` as a plain attr -> KeyError on add_module
    if "s8_win_fusion" in dec.__dict__ and "s8_win_fusion" not in dec._modules:
        del dec.__dict__["s8_win_fusion"]
    dec.add_module("s8_win_fusion", mod)
    # Remove `None` placeholder from `_modules` so `s8_anchor_corr` is a pure non-Module callable hook
    if "s8_anchor_corr" in dec._modules:
        del dec._modules["s8_anchor_corr"]
    dec.__dict__["s8_anchor_corr"] = lambda f8, f_s4, pm, uf, B, T, _d=dec: _d.s8_win_fusion(f8, f_s4, pm, B, T)
    n_params = sum(p.numel() for p in mod.parameters())
    return {"patched": 1, "skipped": 0, "added_params": int(n_params)}


def assert_pre_chimera_decoder(raw_model: nn.Module, who: str) -> None:
    """a077ac9 Chimera decoders (`use_occ_head_v2` / `use_fast_2tap_v2` / `hr64_ridgelda`) add OccHead-v2 inputs,
    fast-2tap taps and HR64 RidgeLDA to the decoder/mid forward. The Gen9 decoder/mid forward replacements in this
    package were written against the pre-Chimera forward and would crash (OccHead-v2 `[*, 86]` vs `[*, 80]`) or
    silently drop those features, so fail fast at patch time instead."""
    dec = getattr(raw_model, "decoder", None)
    if dec is None:
        return
    bad = [n for n in ("use_occ_head_v2", "use_fast_2tap_v2") if bool(getattr(dec, n, False))]
    if getattr(dec, "hr64_ridgelda", None) is not None:
        bad.append("hr64_ridgelda")
    if bad:
        raise RuntimeError(
            f"{who}: a077ac9 Chimera decoder features {bad} are not supported by the Gen9 Q8/S8/RingProto/g9a6 "
            "forward replacements (they predate OccHead-v2 / fast-2tap-v2 / HR64 RidgeLDA). Use a pre-Chimera "
            "model preset or port the new decoder forward first."
        )



def _a077ac9_clear_plain_q8_slot(mid: nn.Module) -> None:
    """a077ac9 `MidTrunkDualCorrBlockV3` sets `self.obj_dist_q8 = None` as a plain attr (not in `_modules`),
    which makes `mid.add_module("obj_dist_q8", ...)` raise KeyError. Drop the plain None slot first."""
    if "obj_dist_q8" in mid.__dict__ and "obj_dist_q8" not in mid._modules:
        del mid.__dict__["obj_dist_q8"]


def patch_causal_obj_dist_q8(
    raw_model: nn.Module,
    *,
    d_q: int = 256,
    n_fg: int = 4,
    n_bg: int = 4,
    n_heads: int = 4,
) -> dict[str, Any]:
    """Attach `CausalObjDistQ8` strictly at `raw_model.mid_corr_block.obj_dist_q8` BEFORE `partition_vos_model`!

    NOTE: After `apply_regional_compile`, call `attach_causal_obj_dist_q8_runtime_hooks(raw_model)` so
    the eager hooks bridge `mid_corr_block` -> `decoder(q8_state=...)` cleanly outside compiled graphs!
    """
    assert_pre_chimera_decoder(raw_model, "patch_causal_obj_dist_q8")
    mid = getattr(raw_model, "mid_corr_block", None)
    dec = getattr(raw_model, "decoder", None)
    if mid is None or dec is None:
        raise RuntimeError("Model requires both `.mid_corr_block` and `.decoder` for CausalObjDistQ8")
    if hasattr(mid, "obj_dist_q8") and isinstance(mid.obj_dist_q8, CausalObjDistQ8):
        return {"patched": 0, "skipped": 1, "added_params": 0}

    dev = next(raw_model.parameters()).device
    d_model = int(getattr(raw_model.config, "d_model", 2048))
    c_f4 = int(getattr(raw_model.config, "stem_c4", 128))
    q8 = CausalObjDistQ8(
        d_model=d_model, c_f4=c_f4, d_q=d_q, n_fg=n_fg, n_bg=n_bg, n_heads=n_heads
    ).to(dev)
    q8.apply_no_wd_tags()
    _a077ac9_clear_plain_q8_slot(mid)
    mid.add_module("obj_dist_q8", q8)

    # Store non-Module reference on decoder (`__dict__`, NOT `_modules` -> 0 duplicate params/state_dict!)
    dec.__dict__["_gen9_obj_dist_q8_ref"] = q8
    dec._orig_gen9_q8_forward = dec.forward
    dec.forward = types.MethodType(_gen9_decoder_forward_with_q8, dec)
    n_params = sum(p.numel() for p in q8.parameters())
    return {"patched": 1, "skipped": 0, "added_params": int(n_params)}


def reinstall_gen9_q8_decoder_forward(raw_model: nn.Module) -> bool:
    """Re-install `_gen9_decoder_forward_with_q8` AFTER `patch_stem_decoder_lossless_wave5` & BEFORE `apply_regional_compile`!"""
    dec = getattr(raw_model, "decoder", None)
    if dec is None or "_gen9_obj_dist_q8_ref" not in dec.__dict__:
        return False
    dec.forward = types.MethodType(_gen9_decoder_forward_with_q8, dec)
    return True


def attach_causal_obj_dist_q8_runtime_hooks(
    raw_model: nn.Module,
    *,
    compile_mid: bool = True,
) -> dict[str, Any]:
    """Register `mid_corr_block` -> `decoder(q8_state=...)` runtime hooks AFTER `apply_regional_compile`!

    Compiles `obj_dist_q8.forward_mid` with `torch.compile(fullgraph=True)` on CUDA (eliminating ~25 ms/step
    of eager Python loop dispatch while automatically running eager inside `eval_eager_guard` with `0` eval
    recompiles!), and passes `q8_state` as a plain `torch.Tensor` kwarg into `decoder` (`state_box` popped
    immediately on every decoder entry -> `0 B` persistent tensor retention)!
    """
    mid_wrap = getattr(raw_model, "mid_corr_block", None)
    dec_wrap = getattr(raw_model, "decoder", None)
    if mid_wrap is None or dec_wrap is None:
        raise RuntimeError("Missing mid_corr_block or decoder on model")
    mid_orig = getattr(mid_wrap, "_orig_mod", mid_wrap)
    q8 = getattr(mid_orig, "obj_dist_q8", None)
    if not isinstance(q8, CausalObjDistQ8):
        return {"attached": False}

    # Remove any prior Gen 9 hook handles (idempotent!)
    for h in getattr(raw_model, "_gen9_q8_hook_handles", ()):
        try:
            h.remove()
        except Exception:
            pass

    use_compiled_mid = bool(compile_mid) and next(q8.parameters()).is_cuda
    q8.__dict__.pop("_compiled_scan_step", None)
    q8_mid_fn = (
        torch.compile(q8.forward_mid, mode="default", dynamic=False, fullgraph=True)
        if use_compiled_mid
        else q8.forward_mid
    )
    state_box: dict[str, torch.Tensor | None] = {"q_state": None}

    def _mid_post_hook(
        _mod: nn.Module,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        mid_out: dict[str, Any],
    ) -> dict[str, Any]:
        x_in = args[0]
        pm_in = args[1] if len(args) > 1 else kwargs.get("prompt_mask")
        dx_prev = mid_out["delta_x"]
        dx_q, q_state = q8_mid_fn(
            x_in + dx_prev,
            pm_in,
            mid_mask_logits=mid_out.get("mid_mask_logits"),
            conf=mid_out.get("conf"),
        )
        state_box["q_state"] = q_state
        new_out = dict(mid_out)
        new_out["delta_x"] = dx_prev + dx_q
        return new_out

    def _dec_pre_hook(
        _mod: nn.Module,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> tuple[tuple[Any, ...], dict[str, Any]]:
        q_state = state_box.pop("q_state", None)
        if q_state is not None:
            new_kw = dict(kwargs)
            new_kw["q8_state"] = q_state
            return args, new_kw
        return args, kwargs

    h1 = mid_wrap.register_forward_hook(_mid_post_hook, with_kwargs=True)
    h2 = dec_wrap.register_forward_pre_hook(_dec_pre_hook, with_kwargs=True)
    raw_model._gen9_q8_hook_handles = (h1, h2)  # type: ignore[attr-defined]
    raw_model._gen9_q8_state_box = state_box  # type: ignore[attr-defined]
    return {
        "attached": True,
        "mid_is_compiled": hasattr(mid_wrap, "_orig_mod"),
        "dec_is_compiled": hasattr(dec_wrap, "_orig_mod"),
        "q8_mid_compiled": bool(use_compiled_mid),
    }
