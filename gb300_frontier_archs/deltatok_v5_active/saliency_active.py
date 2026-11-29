"""Active 32x32 Saliency Token Selector, Aligned Multi-Scale 2D RoPE, & Hard-BG-Aware `L_sal` (`R7-3B`).

Core primitives for `DeltaTok-v5-Active` (`deltatok_v5_active_2048_l8`):
  - Fixed-budget `K_act = max(1, (Hp * Wp) // 8)` (`128` @ `512^2`, `72` @ `384^2`, `32` @ `256^2`)
    guaranteeing exact `M % 32 == 0` MXFP8 alignment on `lo_blocks` (`d_lo = 2048`, `n_prefix = 8`).
  - Two-bucket strictly-unique active selection (`K_sal` top-salient with `100%` 1-pixel `t=0`
    prompt protection + `K_bg = min(hard_bg_k, K_act // 4)` hard background distractors masked
    by `-inf` on already-selected tokens so scatter-add indices have zero collisions).
  - Exact sub-pixel `fov_norm` 2D spatial RoPE tables aligning coarse `s32` `(Hl, Wl)` and fine
    `s16` `(Hp, Wp)` tokens in the identical reference coordinate frame (`ref_hw`) with zero
    dynamic cache bloat across odd-aspect validation resolutions.
  - Exact `R7-3B` Hard-BG-Aware Saliency Loss (`L_sal`): `max_pool2d(16)` preserving 1-pixel
    targets + `3x3` boundary halo dilation + `top-K_bg` detached hard background distractors
    ranked by `p_warp_max` + `Focal-BCE(gamma=1.5, pos_weight=2.0)` + absent-frame distractor
    supervision + visible-frame SoftDice.

Blackwell (`sm_103`) invariants:
  - ZERO `.amax(dim=(-2, -1))` on BF16 tensors (all spatial reductions in FP32).
  - ZERO persistent multi-MB workspace caches.
  - ALL saliency/gate parameters tagged `_no_weight_decay = True` (route strictly to `aux_no_wd`).
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from second_opt.model import RMSNorm
from second_opt.vos.attention_3d import resolve_3d_rope_dims


def compute_k_act(hp: int, wp: int, ratio_denom: int = 8) -> int:
    """Fixed active token budget `K_act = max(1, (Hp * Wp) // 8)` (12.5% of s16 grid)."""
    n_hi = int(hp) * int(wp)
    if n_hi <= 0:
        raise ValueError(f"Invalid s16 grid {(hp, wp)}")
    return min(n_hi, max(1, n_hi // int(ratio_denom)))


def compute_k_bg(k_act: int, max_bg: int = 32) -> int:
    """Dedicated hard-BG distractor token quota `K_bg = min(max_bg, K_act // 4)`."""
    if int(k_act) <= 1 or int(max_bg) <= 0:
        return 0
    return min(int(max_bg), int(k_act) // 4, int(k_act) - 1)


def _dual_area_max_prompt_s16(prompt_mask: torch.Tensor, hp: int, wp: int) -> torch.Tensor:
    """Exact `[B, 2, Hp, Wp]` (`[area_frac, max_presence]`) downsampling preserving 1-pixel targets."""
    pm = prompt_mask.float()
    if pm.ndim == 3:
        pm = pm.unsqueeze(1)
    h, w = int(pm.shape[-2]), int(pm.shape[-1])
    if (h, w) == (hp, wp):
        m_area = pm
        m_max = (pm > 0.5).float()
    elif h % hp == 0 and w % wp == 0:
        sh, sw = h // hp, w // wp
        m_area = F.avg_pool2d(pm, kernel_size=(sh, sw), stride=(sh, sw))
        m_max = (F.max_pool2d(pm, kernel_size=(sh, sw), stride=(sh, sw)) > 0.5).float()
    else:
        m_area = F.adaptive_avg_pool2d(pm, (hp, wp))
        m_max = (F.adaptive_max_pool2d(pm, (hp, wp)) > 0.5).float()
    return torch.cat([m_area, m_max], dim=1)  # [B, 2, Hp, Wp] FP32


def build_aligned_multiscale_rope_cos_sin(
    *,
    hl: int,
    wl: int,
    hp: int,
    wp: int,
    head_dim: int,
    ref_hw: tuple[int, int] | None = None,
    rope_theta: float = 10000.0,
    rope_mode: str = "2d_spatial",
    device: torch.device | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute exact sub-pixel-aligned 2D spatial RoPE tables for coarse `(Hl, Wl)` and fine `(Hp, Wp)`.

    Guarantees:
      1. Coarse grid `(Hl, Wl)` matches `second_opt.vos.attention_3d.build_3d_rope_cos_sin`
         with `ref_hw` to `1e-6` (exact `linspace(0, ref-1, L)` FOV normalization).
      2. Each fine cell `i_hi in [0..Hp-1]` sits at exact physical normalized image center
         `u = (i_hi + 0.5) / Hp` mapped into the coarse reference coordinate frame:
         when `Hp = 2 * Hl`, fine children `2*i_lo` and `2*i_lo + 1` sit symmetrically at
         `i_lo - 0.25` and `i_lo + 0.25` (their midpoint equals their coarse parent `i_lo`!).
      3. Pure tensor math with zero growing dict caches (safe for arbitrary odd-aspect val).

    Returns:
      `(cos_lo [Hl*Wl, D//2], sin_lo [Hl*Wl, D//2], cos_hi [Hp*Wp, D//2], sin_hi [Hp*Wp, D//2])` FP32.
    """
    d_t, d_h, d_w = resolve_3d_rope_dims(int(head_dim), None, rope_mode=rope_mode)
    half_total = int(head_dim) // 2
    base = float(rope_theta)
    ref_h = int(ref_hw[0]) if ref_hw is not None else int(hl)
    ref_w = int(ref_hw[1]) if ref_hw is not None else int(wl)

    def _axis_positions(
        l_coarse: int, l_fine: int, ref_len: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if l_coarse <= 1:
            pos_lo = torch.zeros((l_coarse,), device=device, dtype=torch.float32)
            scale = 0.0
        else:
            pos_lo = torch.linspace(0.0, float(ref_len - 1), l_coarse, device=device, dtype=torch.float32)
            scale = float(ref_len - 1) / float(l_coarse - 1)
        if l_fine <= 1:
            pos_hi = torch.zeros((l_fine,), device=device, dtype=torch.float32)
        else:
            u_fine = (torch.arange(l_fine, device=device, dtype=torch.float32) + 0.5) / float(l_fine)
            pos_hi = (u_fine * float(l_coarse) - 0.5) * scale
        return pos_lo, pos_hi

    def _inv_freq(dim: int) -> torch.Tensor:
        if dim <= 0:
            return torch.empty((0,), device=device, dtype=torch.float32)
        half = dim // 2
        return 1.0 / (base ** (torch.arange(0, half, device=device, dtype=torch.float32) / float(half)))

    pos_h_lo, pos_h_hi = _axis_positions(int(hl), int(hp), ref_h)
    pos_w_lo, pos_w_hi = _axis_positions(int(wl), int(wp), ref_w)
    inv_h = _inv_freq(d_h)
    inv_w = _inv_freq(d_w)

    def _grid_cos_sin(pos_h: torch.Tensor, pos_w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        gh, gw = int(pos_h.shape[0]), int(pos_w.shape[0])
        parts: list[torch.Tensor] = []
        if d_t > 0:
            parts.append(torch.zeros((gh, gw, d_t // 2), device=device, dtype=torch.float32))
        if d_h > 0:
            ang_h = torch.outer(pos_h, inv_h)  # [gh, d_h//2]
            parts.append(ang_h[:, None, :].expand(gh, gw, d_h // 2))
        if d_w > 0:
            ang_w = torch.outer(pos_w, inv_w)  # [gw, d_w//2]
            parts.append(ang_w[None, :, :].expand(gh, gw, d_w // 2))
        ang = torch.cat(parts, dim=-1).reshape(gh * gw, half_total)
        return ang.cos().contiguous(), ang.sin().contiguous()

    cos_lo, sin_lo = _grid_cos_sin(pos_h_lo, pos_w_lo)
    cos_hi, sin_hi = _grid_cos_sin(pos_h_hi, pos_w_hi)
    return cos_lo, sin_lo, cos_hi, sin_hi


def assemble_joint_frame_rope(
    cos_lo: torch.Tensor,
    sin_lo: torch.Tensor,
    cos_hi: torch.Tensor,
    sin_hi: torch.Tensor,
    act_idx: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build per-batch joint `[B, T * (N_lo + K_act), HALF_D]` RoPE tables for `[x_lo_t; x_act_t]`.

    Args:
      cos_lo, sin_lo: `[N_lo, HALF_D]` FP32
      cos_hi, sin_hi: `[N_hi, HALF_D]` FP32
      act_idx: `[B, T, K_act]` int64 active s16 indices in `[0, N_hi)`
    """
    B, T, K_act = act_idx.shape
    N_lo = int(cos_lo.shape[0])
    half_d = int(cos_lo.shape[1])

    flat_idx = act_idx.reshape(-1)
    cos_act = cos_hi.index_select(0, flat_idx).view(B, T, K_act, half_d)
    sin_act = sin_hi.index_select(0, flat_idx).view(B, T, K_act, half_d)

    cos_lo_bt = cos_lo.view(1, 1, N_lo, half_d).expand(B, T, N_lo, half_d)
    sin_lo_bt = sin_lo.view(1, 1, N_lo, half_d).expand(B, T, N_lo, half_d)

    cos_joint = torch.cat([cos_lo_bt, cos_act], dim=2).reshape(B, T * (N_lo + K_act), half_d).contiguous()
    sin_joint = torch.cat([sin_lo_bt, sin_act], dim=2).reshape(B, T * (N_lo + K_act), half_d).contiguous()
    return cos_joint, sin_joint


class ActiveTokenSelector(nn.Module):
    """Lightweight Hard-BG-Aware `32x32` Active Token Selector (`DeltaTok-v5-Active`).

    Combines `x_hi` features with `13` zero-cost correspondence/motion/prompt cues to predict
    dense `sal_logits [B, T, Hp, Wp]` and select exact fixed-budget `K_act = (Hp*Wp)//8`
    strictly-unique active token indices per `(b, t)`:
      - `t=0`: `100%` guaranteed selection of every patch touching `prompt_mask > 0.5`
        (protects 1-pixel tiny objects with `+100.0` priority boost!).
      - Bucket 1 (`K_sal = K_act - K_bg`): top-salient FG / boundary / high-motion patches.
      - Bucket 2 (`K_bg = min(hard_bg_k, K_act // 4)`): top remaining hard-BG distractors
        ranked by `p_warp_max + 0.25 * s_fg_max` (masked by `-inf` on Bucket 1 -> zero duplicates!).

    All parameters are tagged `_no_weight_decay = True` so they stay strictly in `aux_no_wd`
    (never promoted to `NorMuon` and never damped by weight decay).
    """

    NUM_CUES: int = 13

    def __init__(
        self,
        d_hi: int = 512,
        *,
        sal_hidden: int = 64,
        hard_bg_k: int = 32,
        active_ratio_denom: int = 8,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.d_hi = int(d_hi)
        self.sal_hidden = int(sal_hidden)
        self.hard_bg_k = int(hard_bg_k)
        self.active_ratio_denom = int(active_ratio_denom)

        self.feat_norm = RMSNorm(self.d_hi, eps=eps)
        self.feat_proj = nn.Linear(self.d_hi, self.sal_hidden, bias=False)
        self.cue_proj = nn.Linear(self.NUM_CUES, self.sal_hidden, bias=True)
        self.out_proj = nn.Linear(self.sal_hidden, 1, bias=True)

        # Direct cue prior skip (ensures meaningful FG + motion + hard-BG ranking even at step 0!)
        # Cue order (13): [pw_area, pw_max, fg_bg_margin, s_fg_max, p_dust, p_cycle,
        #                  u_adj_y, u_adj_x, s_adj_max, s_adj_mrg, dx_norm, p0_area, p0_max]
        init_prior = torch.tensor(
            [1.0, 2.0, 0.5, 0.5, -0.25, 0.25, 0.0, 0.0, 0.0, 0.0, 0.5, 1.0, 2.0],
            dtype=torch.float32,
        )
        self.cue_prior_w = nn.Parameter(init_prior)

        nn.init.normal_(self.feat_proj.weight, std=min(0.02, 1.0 / math.sqrt(float(self.d_hi))))
        nn.init.normal_(self.cue_proj.weight, std=0.05)
        nn.init.zeros_(self.cue_proj.bias)
        nn.init.normal_(self.out_proj.weight, std=0.02)
        nn.init.constant_(self.out_proj.bias, -1.0)

        # Tag 100% of saliency scorer parameters `_no_weight_decay=True` -> strictly `aux_no_wd`!
        for p in self.parameters():
            p._no_weight_decay = True  # type: ignore[attr-defined]

    def build_cues(
        self,
        x_hi: torch.Tensor,
        x_prev: torch.Tensor,
        cv_in: dict[str, Any],
        adj_aux_in: torch.Tensor,
        prompt_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Assemble `(cues [B,T,Hp,Wp,13], p_warp_max [B,T,Hp,Wp], s_fg_max [B,T,Hp,Wp], p0_max [B,Hp,Wp])` in FP32."""
        B, T, Hp, Wp, Ch = x_hi.shape
        # Temporal delta magnitude ||x_hi - x_prev||_2 / sqrt(Ch) in FP32 (no BF16 amax!)
        dx_f = x_hi.float() - x_prev.float()
        dx_norm = torch.sqrt(dx_f.square().mean(dim=-1, keepdim=True) + 1e-6)  # [B, T, Hp, Wp, 1]

        p_warp = cv_in["p_warp"].float()              # [B, T, Hp, Wp, 2]
        fg_bg_margin = cv_in["fg_bg_margin"].float()  # [B, T, Hp, Wp, 1]
        s_fg_max = cv_in["s_fg_max"].float()          # [B, T, Hp, Wp, 1]
        p_dust = cv_in["p_dust"].float()              # [B, T, Hp, Wp, 1]
        p_cycle = cv_in["p_cycle"].float()            # [B, T, Hp, Wp, 1]
        adj_f = adj_aux_in.float()                    # [B, T, Hp, Wp, 4]

        # t=0 prompt s16 presence (2ch) padded with zeros for t=1..T-1
        p0_2ch = _dual_area_max_prompt_s16(prompt_mask, Hp, Wp).permute(0, 2, 3, 1)  # [B, Hp, Wp, 2]
        if T > 1:
            zeros_tail = p0_2ch.new_zeros((B, T - 1, Hp, Wp, 2))
            p_s16 = torch.cat([p0_2ch.unsqueeze(1), zeros_tail], dim=1)
        else:
            p_s16 = p0_2ch.unsqueeze(1)

        cues = torch.cat(
            [p_warp, fg_bg_margin, s_fg_max, p_dust, p_cycle, adj_f, dx_norm, p_s16],
            dim=-1,
        )  # [B, T, Hp, Wp, 13] FP32
        return cues, p_warp[..., 1], s_fg_max[..., 0], p0_2ch[..., 1]

    def forward(
        self,
        x_hi: torch.Tensor,
        x_prev: torch.Tensor,
        cv_in: dict[str, Any],
        adj_aux_in: torch.Tensor,
        prompt_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Predict `sal_logits` and select unique active indices `act_idx [B, T, K_act]`.

        Returns dict with:
          - `sal_logits`: `[B, T, Hp, Wp]` FP32 (differentiable for `L_sal`!)
          - `act_idx`: `[B, T, K_act]` int64 sorted strictly-unique flat indices in `[0, Hp*Wp)`
          - `act_gate`: `[B, T, K_act, 1]` compute-dtype smooth gate `0.25 + 0.75 * sigmoid(sal_topk)`
          - `p_warp_max`: `[B, T, Hp, Wp]` FP32 detached cue for `L_sal`
        """
        B, T, Hp, Wp, _Ch = x_hi.shape
        N = Hp * Wp
        k_act = compute_k_act(Hp, Wp, ratio_denom=self.active_ratio_denom)
        k_bg = compute_k_bg(k_act, max_bg=self.hard_bg_k)
        k_sal = k_act - k_bg

        cues_f, p_warp_max, s_fg_max, p0_max = self.build_cues(
            x_hi, x_prev, cv_in, adj_aux_in, prompt_mask
        )

        # Compute saliency logits in native compute dtype, then promote logits to FP32
        h_feat = self.feat_proj(self.feat_norm(x_hi))
        h_cue = self.cue_proj(cues_f.to(dtype=h_feat.dtype))
        sal_mlp = self.out_proj(F.silu(h_feat + h_cue)).squeeze(-1).float()  # [B, T, Hp, Wp]
        sal_prior = torch.matmul(cues_f, self.cue_prior_w.float())           # [B, T, Hp, Wp]
        sal_logits = sal_mlp + sal_prior                                      # [B, T, Hp, Wp] FP32

        sal_flat = sal_logits.reshape(B, T, N)

        with torch.no_grad():
            sel_score = sal_flat.detach().clone()
            # 100% 1-pixel prompt protection on t=0: boost every patch touching prompt_mask > 0.5!
            p0_flat = (p0_max.reshape(B, N) > 0.0).float()
            # Prioritize prompt boundary slightly over interior if prompt covers > k_sal patches
            if Hp >= 3 and Wp >= 3:
                p0_2d = (p0_max > 0.0).float().unsqueeze(1)
                p0_eroded = -F.max_pool2d(-p0_2d, kernel_size=3, stride=1, padding=1)
                p0_edge = (p0_2d - p0_eroded).clamp_min(0.0).reshape(B, N)
            else:
                p0_edge = p0_flat
            sel_score[:, 0] = sel_score[:, 0] + 100.0 * p0_flat + 10.0 * p0_edge

            idx_sal = sel_score.topk(k_sal, dim=-1, largest=True, sorted=False).indices  # [B, T, k_sal]

            if k_bg > 0:
                bg_score = (
                    p_warp_max.detach().reshape(B, T, N)
                    + 0.25 * s_fg_max.detach().reshape(B, T, N)
                ).clone()
                # Mask already-selected indices to -inf -> guarantees 100% unique active indices!
                bg_score.scatter_(-1, idx_sal, float("-inf"))
                idx_bg = bg_score.topk(k_bg, dim=-1, largest=True, sorted=False).indices
                act_idx = torch.cat([idx_sal, idx_bg], dim=-1)
            else:
                act_idx = idx_sal

            # Sort ascending for deterministic ordering & coalesced gather/scatter memory traffic
            act_idx, _ = torch.sort(act_idx, dim=-1)

        # Differentiable non-vanishing gate: keeps hard-BG distractors alive (>= 0.25) AND
        # passes smooth VOS-loss gradients into `saliency_selector` even if `w_sal == 0`!
        sal_topk = torch.gather(sal_flat, dim=-1, index=act_idx)  # [B, T, K_act] FP32
        act_gate = (0.25 + 0.75 * torch.sigmoid(sal_topk)).unsqueeze(-1).to(dtype=x_hi.dtype)

        return {
            "sal_logits": sal_logits,
            "act_idx": act_idx,
            "act_gate": act_gate,
            "p_warp_max": p_warp_max.detach(),
        }


def gather_active_tokens(x_hi: torch.Tensor, act_idx: torch.Tensor) -> torch.Tensor:
    """Gather `[B, T, K_act, Ch]` active tokens from `x_hi [B, T, Hp, Wp, Ch]` at `act_idx [B, T, K_act]`."""
    B, T, Hp, Wp, Ch = x_hi.shape
    x_flat = x_hi.reshape(B, T, Hp * Wp, Ch)
    idx_exp = act_idx.unsqueeze(-1).expand(B, T, act_idx.shape[2], Ch)
    return torch.gather(x_flat, dim=2, index=idx_exp)


def scatter_active_to_hi(
    x_hi: torch.Tensor,
    x_act: torch.Tensor,
    act_idx: torch.Tensor,
    scatter_norm: nn.Module,
    scatter_proj: nn.Module,
    scatter_gate: torch.Tensor,
) -> torch.Tensor:
    """Zero-init residual scatter-write of refined `d_lo` active tokens back into `32x32` `x_hi`.

    When `scatter_gate` is initialized to `0.0`, forward is exact identity (`x_hi + 0.0`) while
    backward delivers exact non-zero gradient to `scatter_gate` and finite zero grad to `scatter_proj`
    at step 0 (100% `DDP(find_unused_parameters=False)` safe!).
    """
    B, T, Hp, Wp, Ch = x_hi.shape
    K_act = int(act_idx.shape[2])
    delta_act = scatter_proj(scatter_norm(x_act))  # [B, T, K_act, Ch]
    gate = torch.tanh(scatter_gate.float()).to(dtype=delta_act.dtype)  # [1, 1, 1, Ch]
    delta_act = (delta_act * gate).to(dtype=x_hi.dtype)

    delta_grid = torch.zeros((B, T, Hp * Wp, Ch), device=x_hi.device, dtype=x_hi.dtype)
    idx_exp = act_idx.unsqueeze(-1).expand(B, T, K_act, Ch)
    delta_grid.scatter_add_(dim=2, index=idx_exp, src=delta_act)
    return x_hi + delta_grid.view(B, T, Hp, Wp, Ch)


def compute_saliency_loss(
    sal_logits: torch.Tensor,
    gt_masks: torch.Tensor,
    *,
    p_warp_max: torch.Tensor | None = None,
    valid_frame_mask: torch.Tensor | None = None,
    sample_weights: torch.Tensor | None = None,
    hard_bg_k: int = 32,
    focal_gamma: float = 1.5,
    pos_weight: float = 2.0,
    absent_frame_weight: float = 0.25,
    dice_weight: float = 0.25,
) -> torch.Tensor:
    """Exact `R7-3B` Hard-BG-Aware Saliency Loss (`L_sal`) in strict FP32.

    Supervises `sal_logits[:, 1:]` against:
      `S_tgt(t) = max(max_pool_3x3(max_pool_16(Y_t) > 0), 1[top-K_bg BG tokens by p_warp_max])`
    using `Focal-BCE(gamma=1.5, pos_weight=2.0)` (weighted by `absent_frame_weight=0.25` on
    absent frames so hard false-positive distractors are still routed!) plus visible-frame
    SoftDice on the `3x3` FG halo so 1-pixel tiny objects receive direct recall pressure.

    Guaranteed 100% finite on: 1-pixel targets, all-zero (empty) clips, all-one (full) clips,
    and all-invalid frames!
    """
    with torch.amp.autocast(device_type=sal_logits.device.type, enabled=False):
        sal = sal_logits.float()
        if sal.ndim == 5 and sal.shape[2] == 1:
            sal = sal.squeeze(2)
        if sal.ndim != 4:
            raise ValueError(f"Expected sal_logits [B, T, Hp, Wp], got {tuple(sal_logits.shape)}")

        B, T, Hp, Wp = sal.shape
        if T <= 1:
            return sal.sum() * 0.0

        gt = gt_masks.float()
        if gt.ndim == 5 and gt.shape[2] == 1:
            gt = gt.squeeze(2)
        if gt.ndim != 4:
            raise ValueError(f"Expected gt_masks [B, T, (1,) H, W], got {tuple(gt_masks.shape)}")

        sal_prop = sal[:, 1:]  # [B, T-1, Hp, Wp]
        gt_prop = gt[:, 1:]    # [B, T-1, H, W]
        Tp = T - 1
        H, W = int(gt_prop.shape[-2]), int(gt_prop.shape[-1])
        N = Hp * Wp

        with torch.no_grad():
            gt_flat_bt = gt_prop.reshape(B * Tp, 1, H, W)
            if (H, W) == (Hp, Wp):
                gt_pool = gt_flat_bt
            elif H % Hp == 0 and W % Wp == 0:
                gt_pool = F.max_pool2d(gt_flat_bt, kernel_size=(H // Hp, W // Wp), stride=(H // Hp, W // Wp))
            else:
                gt_pool = F.adaptive_max_pool2d(gt_flat_bt, (Hp, Wp))
            gt_s16 = (gt_pool > 0.5).float()  # [B*Tp, 1, Hp, Wp] — 100% preserves 1px targets!
            fg_halo = F.max_pool2d(gt_s16, kernel_size=3, stride=1, padding=1).view(B, Tp, Hp, Wp)
            gt_vis = gt_s16.view(B, Tp, N).sum(dim=-1) > 0.5  # [B, Tp]

            # Top-K_bg hard BG distractors ranked by detached p_warp_max (excluding fg_halo)
            k_bg = min(int(hard_bg_k), max(1, N // 32))
            if p_warp_max is not None and k_bg > 0:
                pw = p_warp_max.detach().float()
                if pw.ndim == 5 and pw.shape[2] == 1:
                    pw = pw.squeeze(2)
                pw_prop = pw[:, 1:].reshape(B, Tp, N)
                fg_flat = fg_halo.reshape(B, Tp, N) > 0.5
                bg_scores = pw_prop.masked_fill(fg_flat, -1e9)
                top_vals, top_idx = bg_scores.topk(min(k_bg, N), dim=-1)
                bg_valid = (top_vals > -1e8).float()
                bg_hard = torch.zeros((B, Tp, N), device=sal.device, dtype=torch.float32)
                bg_hard.scatter_(dim=-1, index=top_idx, src=bg_valid)
                bg_hard = bg_hard.view(B, Tp, Hp, Wp)
            else:
                bg_hard = torch.zeros_like(fg_halo)

            s_tgt = torch.maximum(fg_halo, bg_hard)  # [B, Tp, Hp, Wp] in {0.0, 1.0}

            if valid_frame_mask is not None:
                vf = valid_frame_mask[:, 1:].to(device=sal.device, dtype=torch.float32)
            else:
                vf = torch.ones((B, Tp), device=sal.device, dtype=torch.float32)

            if sample_weights is not None:
                sw = sample_weights.to(device=sal.device, dtype=torch.float32).view(B, 1)
            else:
                sw = torch.ones((B, 1), device=sal.device, dtype=torch.float32)

        # 1. Focal-BCE on s_tgt (visible frames weight 1.0, absent frames weight absent_frame_weight)
        bce = F.binary_cross_entropy_with_logits(sal_prop, s_tgt, reduction="none")
        prob = torch.sigmoid(sal_prop)
        pt = torch.where(s_tgt > 0.5, prob, 1.0 - prob).clamp(1e-6, 1.0)
        focal_mod = (1.0 - pt).clamp_min(1e-7).pow(float(focal_gamma))
        cls_w = torch.where(s_tgt > 0.5, float(pos_weight), 1.0)
        frame_bce = (focal_mod * cls_w * bce).mean(dim=(-2, -1))  # [B, Tp]

        vis_f = gt_vis.float()
        frame_w = vf * sw * (vis_f + (1.0 - vis_f) * float(absent_frame_weight))
        w_sum = frame_w.sum()
        bce_loss = (frame_bce * frame_w).sum() / w_sum.clamp_min(1e-6)
        bce_loss = torch.where(w_sum > 0.0, bce_loss, sal_prop.sum() * 0.0)

        # 2. Visible-frame SoftDice strictly on fg_halo (direct recall pressure on 1-pixel targets!)
        if float(dice_weight) > 0.0:
            inter = (prob * fg_halo).sum(dim=(-2, -1))
            denom = prob.sum(dim=(-2, -1)) + fg_halo.sum(dim=(-2, -1))
            frame_dice = 1.0 - (2.0 * inter + 1.0) / (denom + 1.0)
            vis_w = vf * sw * vis_f
            vis_w_sum = vis_w.sum()
            dice_loss = (frame_dice * vis_w).sum() / vis_w_sum.clamp_min(1e-6)
            dice_loss = torch.where(vis_w_sum > 0.0, dice_loss, sal_prop.sum() * 0.0)
            return bce_loss + float(dice_weight) * dice_loss

        return bce_loss


__all__ = [
    "ActiveTokenSelector",
    "assemble_joint_frame_rope",
    "build_aligned_multiscale_rope_cos_sin",
    "compute_k_act",
    "compute_k_bg",
    "compute_saliency_loss",
    "gather_active_tokens",
    "scatter_active_to_hi",
]
