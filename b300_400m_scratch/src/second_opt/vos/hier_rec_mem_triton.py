"""Gen 10A Pillar 2 (`G10-M2`): Hierarchical `s=16 + s=8` Recurrent Memory & Multi-Object Helpers.

Self-contained, 100% from-scratch Pure-Triton 3.9 + PyTorch module hosting all four
Gen 10A hierarchical memory engines:
  1. `DiscMFTriton`: Diagonal Ridge-LDA + 2-step damped Pseudo-Huber imprint at `t=0` +
     quality-gated Yaad-ETTT online step (`t=1..T-1`) in a fused causal Triton scan
     (`second_opt::discmf_scan_fwd` / `second_opt::discmf_scan_bwd`, `0` Cholesky, `0` spills,
     `0.0` bitwise determinism, exact PyTorch CPU fallback).
  2. `ObjPtrCrossAttnMid`: Causal clip-parallel spatial-to-pointer SDPA (`t' < t & qual_ok` +
     `t'=0` prompt + `no_obj_ptr`) + masked `K`-object `ObjCrossAttn` (`(act_i & act_j) | eye_k`) +
     `O(NK)` `topk(2)` LOO competitive affinity + zero-init FiLM/add gates (plus `M=16` streaming
     state helpers for long-video eval).
  3. `MemQualityHead`: Mask-weighted foreground feature (`mem_dim`) + `14` geometric/correspondence/
     discriminative cues -> `pred_iou` + `pred_occ` + sign-safe Step-0 identity `tanh` write gate
     (`write_scale == 1.0`, `eff_thresh == 0.0` at Step 0).
  4. `S8RecMemBlock`: Primitive A (`s16->s8` `F.grid_sample` flow-warp prior), Primitive B
     (regular `8x8` + half-shifted `roll(-4,-4)` `8x8` temporal window SDPA), and Primitive C
     (`LiVOS`-style `O(1)` `S8-GLM` via pure-Triton `second_opt::s8_glm_scan_fwd` /
     `second_opt::s8_glm_scan_bwd`, permanent `M_0` anchor + causal `M_{t-1}`, `0` spills, `0.0` det).

Strict `walnut` compliance:
  - Strictly original `nn.GroupNorm` on all 2D convolutions.
  - All custom ops registered via `@torch.library.custom_op("second_opt::*", mutates_args=())` +
    `.register_fake` + `.register_autograd` + public `torch.library.Library("second_opt", "IMPL")`
    `AutocastCUDA` registrations.
  - Every module declaring `_no_weight_decay=True` / `_no_muon=True` tags implements
    `_retag_no_wd_params()` called from BOTH `__init__` AND `_apply()`.
  - Explicit `0.0 * sum(...)` autograd DDP anchors whenever `torch.is_grad_enabled()`.
  - Exact `K=1` (`valid=[[True]]`) vs padded `K=3` (`valid=[[True, False, False]]`) invariance.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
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


NEG_INF_LOGIT: float = -1e4

# Public AutocastCUDA registration library (public torch.library API only)
_SECOND_OPT_HIER_AUTOCAST_LIB = torch.library.Library("second_opt", "IMPL")

# Compiled-kernel audit registry (for 0-spill / SMEM verification)
_HIER_COMPILED_KERNELS: dict[str, Any] = {}


def _record_compiled_kernel(name: str, ck: Any) -> None:
    if ck is not None:
        _HIER_COMPILED_KERNELS[name] = ck


def get_hier_mem_compiled_kernels() -> dict[str, dict[str, int]]:
    """Return `{name: {n_spills, shared_bytes, n_regs}}` for all compiled Triton kernels."""
    out: dict[str, dict[str, int]] = {}
    for kname, ck in _HIER_COMPILED_KERNELS.items():
        meta = getattr(ck, "metadata", None)
        n_spills = int(getattr(ck, "n_spills", 0))
        shared = int(
            getattr(meta, "shared", getattr(ck, "shared", 0))
            if meta is not None
            else getattr(ck, "shared", 0)
        )
        n_regs = int(getattr(ck, "n_regs", 0))
        out[kname] = {"n_spills": n_spills, "shared_bytes": shared, "n_regs": n_regs}
    return out


# ---------------------------------------------------------------------------
# 0. Shared Multi-Object & Normalization Helpers
# ---------------------------------------------------------------------------


def _gn_groups(channels: int, max_groups: int = 8) -> int:
    c = int(channels)
    for g in range(min(int(max_groups), c), 0, -1):
        if c % g == 0:
            return g
    return 1


class _SafeFP32Cast(torch.autograd.Function):
    """Cast input tensor to FP32 while bounding FP16 backward grads so opposite-signed spatial pixels cannot overflow FP16 to ±inf -> NaN (`Astra Pass-7 P0 #3`)."""

    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, max_fp16_grad: float) -> torch.Tensor:
        ctx.orig_dtype = x.dtype
        ctx.max_fp16_grad = float(max_fp16_grad)
        return x.float()

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[torch.Tensor, None]:
        g = torch.where(torch.isfinite(grad_out), grad_out, torch.zeros_like(grad_out))
        if ctx.orig_dtype == torch.float16:
            lim = ctx.max_fp16_grad
            g = g.clamp(-lim, lim)
        elif ctx.orig_dtype == torch.bfloat16:
            g = g.clamp(-1e18, 1e18)
        return g.to(dtype=ctx.orig_dtype), None


def _safe_l2_normalize(
    x: torch.Tensor,
    dim: int = -1,
    eps: float = 1e-12,
    *,
    min_norm: float | None = None,
) -> torch.Tensor:
    x_f = x.float()
    eff_min = float(min_norm) if min_norm is not None else (1e-3 if x.dtype == torch.float16 else max(float(eps) ** 0.5, 1e-6))
    max_abs = x_f.detach().abs().amax(dim=dim, keepdim=True)
    has_pos = torch.isfinite(max_abs) & (max_abs > 0.0)
    safe_scale = torch.where(has_pos, max_abs, torch.ones_like(max_abs))
    x_scaled = torch.where(has_pos, x_f / safe_scale, torch.zeros_like(x_f))
    nsq = x_scaled.square().sum(dim=dim, keepdim=True)
    scaled_norm = nsq.clamp_min(1e-12).sqrt()
    # Threshold on true L2 norm `||x||_2 = scaled_norm * max_abs`, NOT on `max_abs` alone (`Astra Pass-7 P1 #24`).
    true_norm = scaled_norm.detach() * max_abs
    valid = has_pos & torch.isfinite(nsq) & (true_norm >= eff_min)
    x_valid = torch.where(valid, x_scaled, torch.zeros_like(x_scaled))
    inv = torch.where(valid, torch.rsqrt(nsq.clamp_min(1e-12)), torch.zeros_like(nsq))
    return (x_valid * inv).to(dtype=x.dtype)


def _downsample_prompt_mask(prompt_masks_k: torch.Tensor, hp: int, wp: int) -> torch.Tensor:
    """Downsample `[B, K, H, W]` prompt masks to `[B, K, Hp, Wp]` FP32 preserving tiny objects."""
    pm = prompt_masks_k.squeeze(2) if prompt_masks_k.ndim == 5 else prompt_masks_k
    b, k, h, w = pm.shape
    pm_f = pm.float().clamp(0.0, 1.0)
    if (h, w) == (hp, wp):
        return pm_f
    flat = pm_f.reshape(b * k, 1, h, w)
    if h >= hp and w >= wp and (h % hp == 0) and (w % wp == 0):
        kh, kw = h // hp, w // wp
        m_avg = F.avg_pool2d(flat, kernel_size=(kh, kw), stride=(kh, kw))
        m_max = F.max_pool2d(flat, kernel_size=(kh, kw), stride=(kh, kw))
    else:
        m_avg = F.interpolate(flat, size=(hp, wp), mode="area")
        m_max = F.adaptive_max_pool2d(flat, (hp, wp))
    return torch.maximum(m_avg, 0.25 * m_max).clamp(0.0, 1.0).reshape(b, k, hp, wp)


def _make_norm_coords(h: int, w: int, device: torch.device) -> torch.Tensor:
    """Pure functional normalized `[-1, 1]` `(y, x)` grid `[1, H*W, 2]` FP32."""
    ys = (2.0 * (torch.arange(h, device=device, dtype=torch.float32) + 0.5) / float(max(h, 1))) - 1.0
    xs = (2.0 * (torch.arange(w, device=device, dtype=torch.float32) + 0.5) / float(max(w, 1))) - 1.0
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    return torch.stack([yy.reshape(-1), xx.reshape(-1)], dim=-1).unsqueeze(0).contiguous()


def soft_aggregate_logits(
    obj_logits: torch.Tensor,
    valid_objects: torch.Tensor | None = None,
    neg_fill: float = NEG_INF_LOGIT,
    *,
    seen_objects: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact log-space Bayes soft-aggregation for multi-object VOS.

    Accepts `[B, T, K, H, W]` (or `[B, K, H, W]`) independent foreground log-odds `l_k`
    and returns `[..., K+1, H, W] = [BG=0, l_1, ..., l_K]` with exact `K=1` binary sigmoid
    equivalence and exact invariance to padded/unseen object slots.
    """
    masked = obj_logits
    active: torch.Tensor | None = None

    if valid_objects is not None:
        v = valid_objects.to(dtype=torch.bool, device=obj_logits.device)
        while v.ndim < obj_logits.ndim - 2:
            v = v.unsqueeze(1)
        active = v

    if seen_objects is not None:
        s = seen_objects.to(dtype=torch.bool, device=obj_logits.device)
        while s.ndim < obj_logits.ndim - 2:
            s = s.unsqueeze(1)
        active = s if active is None else (active & s)

    if active is not None:
        active_spatial = active.unsqueeze(-1).unsqueeze(-1)
        masked = torch.where(active_spatial, masked, masked.new_full((), float(neg_fill)))

    bg_zeros = torch.zeros_like(masked[..., :1, :, :])
    return torch.cat([bg_zeros, masked], dim=-3)


def compute_other_masks(
    masks: torch.Tensor,
    valid_objects: torch.Tensor | None = None,
    *,
    k_dim: int = -3,
) -> torch.Tensor:
    """Compute clamped sum/union of all OTHER valid objects' masks per object slot.

    Default `k_dim=-3` handles `[B, K, H, W]` and `[B, T, K, H, W]` identically to `base_vos.py`.
    Pass `k_dim=1` for `[B, K, T, H, W]` layouts.
    """
    kd = k_dim if k_dim >= 0 else masks.ndim + k_dim
    if valid_objects is not None:
        v = valid_objects.to(dtype=masks.dtype, device=masks.device)
        shape = [1] * masks.ndim
        shape[0] = int(v.shape[0])
        shape[kd] = int(v.shape[1])
        m = masks * v.reshape(shape)
    else:
        m = masks

    if int(m.shape[kd]) <= 1:
        return torch.zeros_like(m)

    total = m.sum(dim=kd, keepdim=True)
    return (total - m).clamp(0.0, 1.0)


def _tag_param(p: nn.Parameter, *, no_wd: bool = True, no_muon: bool = True) -> None:
    if no_wd:
        p._no_weight_decay = True  # type: ignore[attr-defined]
    if no_muon:
        p._no_muon = True  # type: ignore[attr-defined]


class _TokenRMSNorm(nn.Module):
    """1D channel-last RMSNorm over token dimension with `_apply()` tag preservation."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.dim = int(dim)
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(self.dim))
        self._retag_no_wd_params()

    def _retag_no_wd_params(self) -> None:
        _tag_param(self.weight, no_wd=True, no_muon=True)

    def _apply(self, fn: Any, recurse: bool = True) -> "_TokenRMSNorm":
        res = super()._apply(fn, recurse=recurse)
        self._retag_no_wd_params()
        return res

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(x, (self.dim,), self.weight.to(dtype=x.dtype), self.eps)


# ---------------------------------------------------------------------------
# 1. `DiscMF-Triton`: Pure-Triton Causal Diagonal Ridge-LDA + Huber + Yaad-ETTT
# ---------------------------------------------------------------------------


def discmf_scan_pytorch_ref(
    z: torch.Tensor,          # [B, T, N, D_p] FP32 unit-L2
    m_fg: torch.Tensor,       # [B, K, T, N] FP32
    w_bg_base: torch.Tensor,  # [B, K, T, N] FP32
    g_qual: torch.Tensor,     # [B, K, T] FP32
    valid_obj: torch.Tensor,  # [B, K] bool/float32
    scale: torch.Tensor,      # 0-D FP32
    ridge: torch.Tensor,      # 0-D FP32
    eta: torch.Tensor,        # 0-D FP32
    el: torch.Tensor,         # 0-D FP32
    delta: torch.Tensor,      # 0-D FP32
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact pure-PyTorch FP32 reference for `second_opt::discmf_scan_fwd` (CPU fallback & parity oracle)."""
    B, T, N, D = z.shape
    K = m_fg.shape[1]
    z_f = z.float()
    m_f = m_fg.float()
    wb_f = w_bg_base.float()
    gq_f = g_qual.float()
    valid_b = valid_obj.to(dtype=torch.bool, device=z.device)
    sc = scale.float()
    rg = ridge.float()
    et = eta.float()
    el_v = el.float()
    dl = delta.float()

    # t = 0 Imprint: closed-form diagonal Ridge-LDA + 2 damped Pseudo-Huber hard-negative steps
    z0 = z_f[:, 0]  # [B, N, D]
    z0_t = z0.transpose(1, 2).contiguous()  # [B, D, N]
    z0_sq = z0.square()
    m0 = m_f[:, :, 0]    # [B, K, N]
    wb0 = wb_f[:, :, 0]  # [B, K, N]

    fg_mass0 = m0.sum(dim=-1, keepdim=True)  # [B, K, 1]
    bg_mass0 = wb0.sum(dim=-1, keepdim=True)  # [B, K, 1]
    has_both0 = valid_b & (fg_mass0.squeeze(-1) > 1e-4) & (bg_mass0.squeeze(-1) > 1e-4)  # [B, K]
    hb0_f = has_both0.float().unsqueeze(-1)  # [B, K, 1]

    m0_norm = m0 / fg_mass0.clamp_min(1e-4)
    wb0_norm = wb0 / bg_mass0.clamp_min(1e-4)

    mu_fg = torch.bmm(m0_norm, z0)                                    # [B, K, D]
    mu_bg = torch.bmm(wb0_norm, z0)                                   # [B, K, D]
    var_fg = (torch.bmm(m0_norm, z0_sq) - mu_fg.square()).clamp_min(0.0)
    var_bg = (torch.bmm(wb0_norm, z0_sq) - mu_bg.square()).clamp_min(0.0)
    var_pool = 0.5 * (var_fg + var_bg) + rg
    inv_var_raw = 1.0 / var_pool
    inv_var = (inv_var_raw / inv_var_raw.mean(dim=-1, keepdim=True).clamp_min(1e-4)).clamp(0.1, 10.0)

    w0 = _safe_l2_normalize((mu_fg - mu_bg) * inv_var, dim=-1, eps=1e-12)
    b0 = (-0.5 * ((mu_fg + mu_bg) * w0).sum(dim=-1, keepdim=True)).clamp(-2.0, 2.0)

    y0 = 2.0 * m0 - 1.0
    for _ in range(2):
        dots0 = torch.bmm(w0, z0_t)
        p0 = sc * (dots0 + b0)
        h_fg = m0 * torch.sigmoid(-p0 + 1.0)
        h_bg = wb0 * torch.sigmoid(p0 + 1.0).square()
        pi_fg = h_fg / h_fg.sum(dim=-1, keepdim=True).clamp_min(1e-4)
        pi_bg = h_bg / h_bg.sum(dim=-1, keepdim=True).clamp_min(1e-4)
        r0 = torch.tanh(0.5 * p0) - y0
        hyp0 = torch.sqrt(r0.square() + dl.square()).clamp_min(1e-6)
        g0 = dl * r0 / hyp0
        wg0 = (0.5 * pi_fg + 0.5 * pi_bg) * g0
        gw0 = torch.bmm(wg0, z0) * inv_var
        gw0_step = gw0 * torch.rsqrt(gw0.square().sum(dim=-1, keepdim=True) + 0.0625)
        w0 = _safe_l2_normalize(w0 - 0.60 * gw0_step, dim=-1, eps=1e-12)
        mu_hbg = torch.bmm(pi_bg, z0)
        b0 = (-0.5 * ((mu_fg + mu_hbg) * w0).sum(dim=-1, keepdim=True)).clamp(-2.0, 2.0)

    w0 = w0 * hb0_f
    b0 = b0 * hb0_f
    inv_var = torch.where(has_both0.unsqueeze(-1), inv_var, torch.ones_like(inv_var))

    w_cur = w0
    b_cur = b0

    s_cur_list: list[torch.Tensor] = [torch.zeros((B, K, N), device=z.device, dtype=torch.float32)]
    s_anc_list: list[torch.Tensor] = [torch.zeros((B, K, N), device=z.device, dtype=torch.float32)]

    for t in range(1, T):
        zt = z_f[:, t]  # [B, N, D]
        zt_t = zt.transpose(1, 2).contiguous()
        s_cur_t = sc * (torch.bmm(w_cur, zt_t) + b_cur) * hb0_f
        s_anc_t = sc * (torch.bmm(w0, zt_t) + b0) * hb0_f
        s_cur_list.append(s_cur_t)
        s_anc_list.append(s_anc_t)

        if t < T - 1:
            mt = m_f[:, :, t]
            p_disc_det = torch.sigmoid(s_cur_t.detach())
            wbt = wb_f[:, :, t] + 1.5 * (1.0 - mt).clamp_min(0.0) * p_disc_det
            fg_mt = mt.sum(dim=-1, keepdim=True)
            bg_mt = wbt.sum(dim=-1, keepdim=True)
            gqt = gq_f[:, :, t]
            do_upd = has_both0 & (fg_mt.squeeze(-1) > 1e-4) & (bg_mt.squeeze(-1) > 1e-4) & (gqt > 0.0)
            yt = 2.0 * mt - 1.0
            rt = torch.tanh(0.5 * s_cur_t) - yt
            hypt = torch.sqrt(rt.square() + dl.square()).clamp_min(1e-6)
            gt = dl * rt / hypt
            oh_fg = mt * torch.sigmoid(-s_cur_t + 1.0)
            oh_bg = wbt * torch.sigmoid(s_cur_t + 1.0).square()
            pi_t = (
                0.5 * oh_fg / oh_fg.sum(dim=-1, keepdim=True).clamp_min(1e-4)
                + 0.5 * oh_bg / oh_bg.sum(dim=-1, keepdim=True).clamp_min(1e-4)
            )
            wgt = pi_t * gt
            gwt = torch.bmm(wgt, zt) * inv_var
            gwt_step = gwt * torch.rsqrt(gwt.square().sum(dim=-1, keepdim=True) + 0.0625)
            gbt = wgt.sum(dim=-1, keepdim=True)

            eta_eff = et * gqt.unsqueeze(-1)
            el_eff = el_v * gqt.unsqueeze(-1)
            w_next = _safe_l2_normalize(w_cur - eta_eff * gwt_step - el_eff * (w_cur - w0), dim=-1, eps=1e-12)
            b_next = (b_cur - eta_eff * gbt - el_eff * (b_cur - b0)).clamp(-2.0, 2.0)

            upd_3d = do_upd.unsqueeze(-1)
            w_cur = torch.where(upd_3d, w_next, w_cur)
            b_cur = torch.where(upd_3d, b_next, b_cur)

    s_cur = torch.stack(s_cur_list, dim=2)  # [B, K, T, N]
    s_anc = torch.stack(s_anc_list, dim=2)  # [B, K, T, N]
    return s_cur, s_anc, has_both0


if _HAS_TRITON:

    @triton.jit
    def _discmf_causal_scan_fwd_kernel(
        z_ptr,            # [B, T, N, D_P] fp32
        m_fg_ptr,         # [B, K, T, N] fp32
        wb_base_ptr,      # [B, K, T, N] fp32
        g_qual_ptr,       # [B, K, T] fp32
        valid_ptr,        # [B, K] uint8/bool
        scale_ptr,        # [1] fp32
        ridge_ptr,        # [1] fp32
        eta_ptr,          # [1] fp32
        el_ptr,           # [1] fp32
        delta_ptr,        # [1] fp32
        s_cur_ptr,        # [B, K, T, N] fp32 (out)
        s_anc_ptr,        # [B, K, T, N] fp32 (out)
        has_both0_ptr,    # [B, K] uint8 (out)
        w_traj_ptr,       # [B, K, T, D_P] fp32 (saved: [0]=w_init, [t>=1]=w_cur[t])
        b_traj_ptr,       # [B, K, T] fp32
        w_imp_ptr,        # [B, K, 3, D_P] fp32 (saved: [0]=w_lda, [1]=w_after_s0, [2]=w0_final)
        b_imp_ptr,        # [B, K, 3] fp32
        inv_var_ptr,      # [B, K, D_P] fp32 (saved)
        aux_t0_ptr,       # [B, K, 6, D_P] fp32 (mu_fg, mu_bg, var_fg_raw, var_bg_raw, gw_imp0, gw_imp1)
        aux_imp_s_ptr,    # [B, K, 6] fp32 (fg_m0, bg_m0, shfg0, shbg0, shfg1, shbg1)
        aux_hbg_ptr,      # [B, K, 2, D_P] fp32 (mu_hbg0, mu_hbg1)
        gw_u_traj_ptr,    # [B, K, T, D_P] fp32
        upd_meta_ptr,     # [B, K, T, 4] fp32 (do_upd, gb, sum_oh_fg, sum_oh_bg)
        K,
        T,
        N,
        D_P: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        bk = tl.program_id(0).to(tl.int64)
        k_i64 = tl.full((), 0, tl.int64) + K
        t_i64 = tl.full((), 0, tl.int64) + T
        n_i64 = tl.full((), 0, tl.int64) + N
        d_i64 = tl.full((), 0, tl.int64) + D_P
        b = bk // k_i64

        valid_u8 = tl.load(valid_ptr + bk).to(tl.int32)
        sc = tl.load(scale_ptr)
        rg = tl.load(ridge_ptr)
        et = tl.load(eta_ptr)
        el_v = tl.load(el_ptr)
        dl = tl.load(delta_ptr)
        dl2 = dl * dl

        offs_d = tl.arange(0, D_P)
        z0_base = (b * t_i64) * n_i64 * d_i64
        m0_base = (bk * t_i64) * n_i64

        # --- t = 0 Pass 1: Diagonal Ridge-LDA moments ---
        fg_mass0 = tl.zeros((), dtype=tl.float32)
        bg_mass0 = tl.zeros((), dtype=tl.float32)
        sum_fg_z = tl.zeros((D_P,), dtype=tl.float32)
        sum_bg_z = tl.zeros((D_P,), dtype=tl.float32)
        sum_fg_z2 = tl.zeros((D_P,), dtype=tl.float32)
        sum_bg_z2 = tl.zeros((D_P,), dtype=tl.float32)

        for n0 in range(0, N, BLOCK_N):
            offs_n = n0 + tl.arange(0, BLOCK_N)
            mask_n = offs_n < N
            m0 = tl.load(m_fg_ptr + m0_base + offs_n.to(tl.int64), mask=mask_n, other=0.0)
            wb0 = tl.load(wb_base_ptr + m0_base + offs_n.to(tl.int64), mask=mask_n, other=0.0)
            z_tile = tl.load(
                z_ptr + z0_base + offs_n.to(tl.int64)[:, None] * d_i64 + offs_d[None, :],
                mask=mask_n[:, None],
                other=0.0,
            )
            fg_mass0 += tl.sum(m0, axis=0)
            bg_mass0 += tl.sum(wb0, axis=0)
            sum_fg_z += tl.sum(m0[:, None] * z_tile, axis=0)
            sum_bg_z += tl.sum(wb0[:, None] * z_tile, axis=0)
            z2 = z_tile * z_tile
            sum_fg_z2 += tl.sum(m0[:, None] * z2, axis=0)
            sum_bg_z2 += tl.sum(wb0[:, None] * z2, axis=0)

            # Strictly causal t=0 readout == 0.0
            tl.store(s_cur_ptr + m0_base + offs_n.to(tl.int64), tl.zeros((BLOCK_N,), dtype=tl.float32), mask=mask_n)
            tl.store(s_anc_ptr + m0_base + offs_n.to(tl.int64), tl.zeros((BLOCK_N,), dtype=tl.float32), mask=mask_n)

        has_both0 = (valid_u8 != 0) & (fg_mass0 > 1e-4) & (bg_mass0 > 1e-4)
        hb0_f = tl.where(has_both0, 1.0, 0.0)
        tl.store(has_both0_ptr + bk, tl.where(has_both0, 1, 0).to(tl.uint8))

        inv_fg0 = 1.0 / tl.maximum(fg_mass0, 1e-4)
        inv_bg0 = 1.0 / tl.maximum(bg_mass0, 1e-4)
        mu_fg = sum_fg_z * inv_fg0
        mu_bg = sum_bg_z * inv_bg0
        var_fg_raw = sum_fg_z2 * inv_fg0 - mu_fg * mu_fg
        var_bg_raw = sum_bg_z2 * inv_bg0 - mu_bg * mu_bg
        var_fg = tl.maximum(var_fg_raw, 0.0)
        var_bg = tl.maximum(var_bg_raw, 0.0)
        var_pool = 0.5 * (var_fg + var_bg) + rg
        inv_var_raw = 1.0 / var_pool
        inv_var_mean = tl.maximum(tl.sum(inv_var_raw, axis=0) * (1.0 / D_P), 1e-4)
        inv_var = tl.minimum(tl.maximum(inv_var_raw / inv_var_mean, 0.1), 10.0)

        u_init = (mu_fg - mu_bg) * inv_var
        w0 = u_init * tl.rsqrt(tl.sum(u_init * u_init, axis=0) + 1e-12)
        b0 = tl.minimum(tl.maximum(-0.5 * tl.sum((mu_fg + mu_bg) * w0, axis=0), -2.0), 2.0)

        # Save LDA intermediates for exact analytical backward
        tl.store(aux_t0_ptr + (bk * 6 + 0) * d_i64 + offs_d, mu_fg)
        tl.store(aux_t0_ptr + (bk * 6 + 1) * d_i64 + offs_d, mu_bg)
        tl.store(aux_t0_ptr + (bk * 6 + 2) * d_i64 + offs_d, var_fg_raw)
        tl.store(aux_t0_ptr + (bk * 6 + 3) * d_i64 + offs_d, var_bg_raw)
        tl.store(aux_imp_s_ptr + bk * 6 + 0, fg_mass0)
        tl.store(aux_imp_s_ptr + bk * 6 + 1, bg_mass0)
        tl.store(w_imp_ptr + (bk * 3 + 0) * d_i64 + offs_d, w0)
        tl.store(b_imp_ptr + bk * 3 + 0, b0)

        # --- t = 0: 2 Damped Pseudo-Huber Hard-Negative Imprint Steps (Single-Pass Algebraic Fusion) ---
        for s_idx in tl.static_range(0, 2):
            sh_fg = tl.zeros((), dtype=tl.float32)
            sh_bg = tl.zeros((), dtype=tl.float32)
            gw_fg = tl.zeros((D_P,), dtype=tl.float32)
            gw_bg = tl.zeros((D_P,), dtype=tl.float32)
            sum_hbg_z = tl.zeros((D_P,), dtype=tl.float32)
            for n0 in range(0, N, BLOCK_N):
                offs_n = n0 + tl.arange(0, BLOCK_N)
                mask_n = offs_n < N
                m0 = tl.load(m_fg_ptr + m0_base + offs_n.to(tl.int64), mask=mask_n, other=0.0)
                wb0 = tl.load(wb_base_ptr + m0_base + offs_n.to(tl.int64), mask=mask_n, other=0.0)
                z_tile = tl.load(
                    z_ptr + z0_base + offs_n.to(tl.int64)[:, None] * d_i64 + offs_d[None, :],
                    mask=mask_n[:, None],
                    other=0.0,
                )
                dots = tl.sum(z_tile * w0[None, :], axis=1)
                p0 = sc * (dots + b0)
                h_fg_m = tl.where(mask_n, m0 * tl.sigmoid(-p0 + 1.0), 0.0)
                q_bg = tl.sigmoid(p0 + 1.0)
                h_bg_m = tl.where(mask_n, wb0 * (q_bg * q_bg), 0.0)
                sh_fg += tl.sum(h_fg_m, axis=0)
                sh_bg += tl.sum(h_bg_m, axis=0)
                y0 = 2.0 * m0 - 1.0
                r0 = (2.0 * tl.sigmoid(p0) - 1.0) - y0
                hyp0 = tl.maximum(tl.sqrt(r0 * r0 + dl2), 1e-6)
                g0 = dl * r0 / hyp0
                gw_fg += tl.sum((h_fg_m * g0)[:, None] * z_tile, axis=0)
                gw_bg += tl.sum((h_bg_m * g0)[:, None] * z_tile, axis=0)
                sum_hbg_z += tl.sum(h_bg_m[:, None] * z_tile, axis=0)

            inv_hfg = 1.0 / tl.maximum(sh_fg, 1e-4)
            inv_hbg = 1.0 / tl.maximum(sh_bg, 1e-4)
            gw_u = (0.5 * inv_hfg) * gw_fg + (0.5 * inv_hbg) * gw_bg
            mu_hbg = inv_hbg * sum_hbg_z

            tl.store(aux_t0_ptr + (bk * 6 + 4 + s_idx) * d_i64 + offs_d, gw_u)
            tl.store(aux_hbg_ptr + (bk * 2 + s_idx) * d_i64 + offs_d, mu_hbg)
            tl.store(aux_imp_s_ptr + bk * 6 + 2 + 2 * s_idx, sh_fg)
            tl.store(aux_imp_s_ptr + bk * 6 + 3 + 2 * s_idx, sh_bg)

            gw = gw_u * inv_var
            gw_step = gw * tl.rsqrt(tl.sum(gw * gw, axis=0) + 0.0625)
            w_tilde = w0 - 0.60 * gw_step
            w0 = w_tilde * tl.rsqrt(tl.sum(w_tilde * w_tilde, axis=0) + 1e-12)
            b0 = tl.minimum(tl.maximum(-0.5 * tl.sum((mu_fg + mu_hbg) * w0, axis=0), -2.0), 2.0)

            tl.store(w_imp_ptr + (bk * 3 + 1 + s_idx) * d_i64 + offs_d, w0)
            tl.store(b_imp_ptr + bk * 3 + 1 + s_idx, b0)

        w0 = w0 * hb0_f
        b0 = b0 * hb0_f
        inv_var_eff = tl.where(has_both0, inv_var, tl.full((D_P,), 1.0, dtype=tl.float32))
        tl.store(inv_var_ptr + bk * d_i64 + offs_d, inv_var_eff)
        tl.store(w_traj_ptr + (bk * t_i64 + 0) * d_i64 + offs_d, w0)
        tl.store(b_traj_ptr + bk * t_i64 + 0, b0)
        tl.store(upd_meta_ptr + (bk * t_i64 + 0) * 4 + 0, 0.0)
        tl.store(upd_meta_ptr + (bk * t_i64 + 0) * 4 + 1, 0.0)
        tl.store(upd_meta_ptr + (bk * t_i64 + 0) * 4 + 2, 0.0)
        tl.store(upd_meta_ptr + (bk * t_i64 + 0) * 4 + 3, 0.0)

        w_cur = w0
        b_cur = b0

        # --- t = 1..T-1: Causal Read + Quality-Gated Yaad-ETTT Online Step (Single-Pass Fusion) ---
        for t in range(1, T):
            t_idx = tl.full((), 0, tl.int64) + t
            zt_base = (b * t_i64 + t_idx) * n_i64 * d_i64
            mt_base = (bk * t_i64 + t_idx) * n_i64

            tl.store(w_traj_ptr + (bk * t_i64 + t_idx) * d_i64 + offs_d, w_cur)
            tl.store(b_traj_ptr + bk * t_i64 + t_idx, b_cur)

            gqt = tl.load(g_qual_ptr + bk * t_i64 + t_idx)
            can_upd = (t < T - 1) & has_both0 & (gqt > 0.0)

            fg_mt = tl.zeros((), dtype=tl.float32)
            bg_mt = tl.zeros((), dtype=tl.float32)
            soh_fg = tl.zeros((), dtype=tl.float32)
            soh_bg = tl.zeros((), dtype=tl.float32)
            gw_fg = tl.zeros((D_P,), dtype=tl.float32)
            gw_bg = tl.zeros((D_P,), dtype=tl.float32)
            gb_fg = tl.zeros((), dtype=tl.float32)
            gb_bg = tl.zeros((), dtype=tl.float32)

            if can_upd:
                for n0 in range(0, N, BLOCK_N):
                    offs_n = n0 + tl.arange(0, BLOCK_N)
                    mask_n = offs_n < N
                    z_tile = tl.load(
                        z_ptr + zt_base + offs_n.to(tl.int64)[:, None] * d_i64 + offs_d[None, :],
                        mask=mask_n[:, None],
                        other=0.0,
                    )
                    dot_c = tl.sum(z_tile * w_cur[None, :], axis=1)
                    dot_a = tl.sum(z_tile * w0[None, :], axis=1)
                    s_c = sc * (dot_c + b_cur) * hb0_f
                    s_a = sc * (dot_a + b0) * hb0_f
                    tl.store(s_cur_ptr + mt_base + offs_n.to(tl.int64), s_c, mask=mask_n)
                    tl.store(s_anc_ptr + mt_base + offs_n.to(tl.int64), s_a, mask=mask_n)

                    mt = tl.load(m_fg_ptr + mt_base + offs_n.to(tl.int64), mask=mask_n, other=0.0)
                    wbt_base = tl.load(wb_base_ptr + mt_base + offs_n.to(tl.int64), mask=mask_n, other=0.0)
                    p_disc = tl.sigmoid(s_c)
                    wbt = wbt_base + 1.5 * tl.maximum(1.0 - mt, 0.0) * p_disc
                    fg_mt += tl.sum(tl.where(mask_n, mt, 0.0), axis=0)
                    bg_mt += tl.sum(tl.where(mask_n, wbt, 0.0), axis=0)
                    oh_fg_m = tl.where(mask_n, mt * tl.sigmoid(-s_c + 1.0), 0.0)
                    q_bg = tl.sigmoid(s_c + 1.0)
                    oh_bg_m = tl.where(mask_n, wbt * (q_bg * q_bg), 0.0)
                    soh_fg += tl.sum(oh_fg_m, axis=0)
                    soh_bg += tl.sum(oh_bg_m, axis=0)
                    yt = 2.0 * mt - 1.0
                    rt = (2.0 * p_disc - 1.0) - yt
                    hypt = tl.maximum(tl.sqrt(rt * rt + dl2), 1e-6)
                    gt = dl * rt / hypt
                    fg_gt = oh_fg_m * gt
                    bg_gt = oh_bg_m * gt
                    gw_fg += tl.sum(fg_gt[:, None] * z_tile, axis=0)
                    gw_bg += tl.sum(bg_gt[:, None] * z_tile, axis=0)
                    gb_fg += tl.sum(fg_gt, axis=0)
                    gb_bg += tl.sum(bg_gt, axis=0)
            else:
                for n0 in range(0, N, BLOCK_N):
                    offs_n = n0 + tl.arange(0, BLOCK_N)
                    mask_n = offs_n < N
                    z_tile = tl.load(
                        z_ptr + zt_base + offs_n.to(tl.int64)[:, None] * d_i64 + offs_d[None, :],
                        mask=mask_n[:, None],
                        other=0.0,
                    )
                    dot_c = tl.sum(z_tile * w_cur[None, :], axis=1)
                    dot_a = tl.sum(z_tile * w0[None, :], axis=1)
                    s_c = sc * (dot_c + b_cur) * hb0_f
                    s_a = sc * (dot_a + b0) * hb0_f
                    tl.store(s_cur_ptr + mt_base + offs_n.to(tl.int64), s_c, mask=mask_n)
                    tl.store(s_anc_ptr + mt_base + offs_n.to(tl.int64), s_a, mask=mask_n)

            do_upd = can_upd & (fg_mt > 1e-4) & (bg_mt > 1e-4)

            if do_upd:
                inv_oh_fg = 1.0 / tl.maximum(soh_fg, 1e-4)
                inv_oh_bg = 1.0 / tl.maximum(soh_bg, 1e-4)
                gw_u = (0.5 * inv_oh_fg) * gw_fg + (0.5 * inv_oh_bg) * gw_bg
                gb = (0.5 * inv_oh_fg) * gb_fg + (0.5 * inv_oh_bg) * gb_bg

                tl.store(gw_u_traj_ptr + (bk * t_i64 + t_idx) * d_i64 + offs_d, gw_u)
                tl.store(upd_meta_ptr + (bk * t_i64 + t_idx) * 4 + 0, 1.0)
                tl.store(upd_meta_ptr + (bk * t_i64 + t_idx) * 4 + 1, gb)
                tl.store(upd_meta_ptr + (bk * t_i64 + t_idx) * 4 + 2, soh_fg)
                tl.store(upd_meta_ptr + (bk * t_i64 + t_idx) * 4 + 3, soh_bg)

                gw = gw_u * inv_var_eff
                gw_step = gw * tl.rsqrt(tl.sum(gw * gw, axis=0) + 0.0625)
                eta_eff = et * gqt
                el_eff = el_v * gqt
                w_tilde = w_cur - eta_eff * gw_step - el_eff * (w_cur - w0)
                w_cur = w_tilde * tl.rsqrt(tl.sum(w_tilde * w_tilde, axis=0) + 1e-12)
                b_cur = tl.minimum(tl.maximum(b_cur - eta_eff * gb - el_eff * (b_cur - b0), -2.0), 2.0)
            else:
                tl.store(upd_meta_ptr + (bk * t_i64 + t_idx) * 4 + 0, 0.0)
                tl.store(upd_meta_ptr + (bk * t_i64 + t_idx) * 4 + 1, 0.0)
                tl.store(upd_meta_ptr + (bk * t_i64 + t_idx) * 4 + 2, 0.0)
                tl.store(upd_meta_ptr + (bk * t_i64 + t_idx) * 4 + 3, 0.0)

    @triton.jit
    def _discmf_causal_scan_bwd_kernel(
        ds_cur_ptr,        # [B, K, T, N] fp32
        ds_anc_ptr,        # [B, K, T, N] fp32
        z_ptr,             # [B, T, N, D_P] fp32
        m_fg_ptr,          # [B, K, T, N] fp32
        wb_base_ptr,       # [B, K, T, N] fp32
        g_qual_ptr,        # [B, K, T] fp32
        scale_ptr,         # [1] fp32
        ridge_ptr,         # [1] fp32
        eta_ptr,           # [1] fp32
        el_ptr,            # [1] fp32
        delta_ptr,         # [1] fp32
        has_both0_ptr,     # [B, K] uint8
        w_traj_ptr,        # [B, K, T, D_P] fp32
        b_traj_ptr,        # [B, K, T] fp32
        w_imp_ptr,         # [B, K, 3, D_P] fp32
        b_imp_ptr,         # [B, K, 3] fp32
        inv_var_ptr,       # [B, K, D_P] fp32
        aux_t0_ptr,        # [B, K, 6, D_P] fp32
        aux_imp_s_ptr,     # [B, K, 6] fp32
        aux_hbg_ptr,       # [B, K, 2, D_P] fp32
        gw_u_traj_ptr,     # [B, K, T, D_P] fp32
        upd_meta_ptr,      # [B, K, T, 4] fp32
        dz_t_coeff_ptr,    # [B, K, T, 5, N] fp32 (out: wgt, g_c_loc, g_a, u_fg, u_bg)
        dz_t_vec_ptr,      # [B, K, T, D_P] fp32 (out: d_gw_u)
        dz_t_ceff_ptr,     # [B, K, T, 2] fp32 (out: sc*c_fg_eff, -sc*c_bg_eff)
        dz_imp_coeff_ptr,  # [B, K, 2, 5, N] fp32 (out: wg0, pi_bg, g_p_loc, u_fg, u_bg)
        dz_imp_vec_ptr,    # [B, K, 2, 2, D_P] fp32 (out: d_gw_u, d_mu_hbg)
        dz_imp_ceff_ptr,   # [B, K, 2, 2] fp32 (out: sc*c_fg_eff, -sc*c_bg_eff)
        dz_lda_vec_ptr,    # [B, K, 4, D_P] fp32 (out: d_mu_fg*inv_fg0, 2*d_var_fg*inv_fg0, d_mu_bg*inv_bg0, 2*d_var_bg*inv_bg0)
        dg_qual_ptr,       # [B, K, T] fp32 (out)
        dscalars_bk_ptr,   # [B*K, 5] fp32 (out: scale, ridge, eta, el, delta)
        K,
        T,
        N,
        D_P: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        bk = tl.program_id(0).to(tl.int64)
        k_i64 = tl.full((), 0, tl.int64) + K
        t_i64 = tl.full((), 0, tl.int64) + T
        n_i64 = tl.full((), 0, tl.int64) + N
        d_i64 = tl.full((), 0, tl.int64) + D_P
        b = bk // k_i64

        offs_d = tl.arange(0, D_P)
        hb0_u8 = tl.load(has_both0_ptr + bk).to(tl.int32)
        has_both0 = hb0_u8 != 0

        if not has_both0:
            for t in range(0, T):
                t_idx = tl.full((), 0, tl.int64) + t
                tl.store(dg_qual_ptr + bk * t_i64 + t_idx, 0.0)
            for si in tl.static_range(0, 5):
                tl.store(dscalars_bk_ptr + bk * 5 + si, 0.0)
            return

        sc = tl.load(scale_ptr)
        rg = tl.load(ridge_ptr)
        et = tl.load(eta_ptr)
        el_v = tl.load(el_ptr)
        dl = tl.load(delta_ptr)
        dl2 = dl * dl
        dl3 = dl2 * dl

        w0 = tl.load(w_traj_ptr + (bk * t_i64 + 0) * d_i64 + offs_d)
        b0 = tl.load(b_traj_ptr + bk * t_i64 + 0)
        inv_var = tl.load(inv_var_ptr + bk * d_i64 + offs_d)

        dw_cur = tl.zeros((D_P,), dtype=tl.float32)
        db_cur = tl.zeros((), dtype=tl.float32)
        dw0 = tl.zeros((D_P,), dtype=tl.float32)
        db0 = tl.zeros((), dtype=tl.float32)
        d_inv_var = tl.zeros((D_P,), dtype=tl.float32)

        d_scale = tl.zeros((), dtype=tl.float32)
        d_ridge = tl.zeros((), dtype=tl.float32)
        d_eta = tl.zeros((), dtype=tl.float32)
        d_el = tl.zeros((), dtype=tl.float32)
        d_delta = tl.zeros((), dtype=tl.float32)

        # --- Reverse BPTT across t = T-1 .. 1 (Single-Pass Rank-3 Factorized) ---
        for rev_i in range(0, T - 1):
            t = (T - 1) - rev_i
            t_idx = tl.full((), 0, tl.int64) + t
            zt_base = (b * t_i64 + t_idx) * n_i64 * d_i64
            mt_base = (bk * t_i64 + t_idx) * n_i64
            tc_base = (bk * t_i64 + t_idx) * (5 * n_i64)

            w_cur = tl.load(w_traj_ptr + (bk * t_i64 + t_idx) * d_i64 + offs_d)
            b_cur = tl.load(b_traj_ptr + bk * t_i64 + t_idx)
            do_upd = tl.load(upd_meta_ptr + (bk * t_i64 + t_idx) * 4 + 0) > 0.5

            if do_upd:
                gb = tl.load(upd_meta_ptr + (bk * t_i64 + t_idx) * 4 + 1)
                soh_fg = tl.load(upd_meta_ptr + (bk * t_i64 + t_idx) * 4 + 2)
                soh_bg = tl.load(upd_meta_ptr + (bk * t_i64 + t_idx) * 4 + 3)
                gw_u = tl.load(gw_u_traj_ptr + (bk * t_i64 + t_idx) * d_i64 + offs_d)
                gqt = tl.load(g_qual_ptr + bk * t_i64 + t_idx)

                gw = gw_u * inv_var
                r_gw = tl.rsqrt(tl.sum(gw * gw, axis=0) + 0.0625)
                gw_step = gw * r_gw

                eta_eff = et * gqt
                el_eff = el_v * gqt
                w_tilde = w_cur - eta_eff * gw_step - el_eff * (w_cur - w0)
                r_wt = tl.rsqrt(tl.sum(w_tilde * w_tilde, axis=0) + 1e-12)
                w_next = w_tilde * r_wt

                d_w_tilde = (dw_cur - w_next * tl.sum(dw_cur * w_next, axis=0)) * r_wt
                b_tilde = b_cur - eta_eff * gb - el_eff * (b_cur - b0)
                d_b_tilde = tl.where((b_tilde > -2.0) & (b_tilde < 2.0), db_cur, 0.0)

                d_eta_eff = -tl.sum(d_w_tilde * gw_step, axis=0) - d_b_tilde * gb
                d_el_eff = -tl.sum(d_w_tilde * (w_cur - w0), axis=0) - d_b_tilde * (b_cur - b0)
                d_eta += d_eta_eff * gqt
                d_el += d_el_eff * gqt
                tl.store(dg_qual_ptr + bk * t_i64 + t_idx, d_eta_eff * et + d_el_eff * el_v)

                dw0 += el_eff * d_w_tilde
                db0 += el_eff * d_b_tilde
                dw_cur_prev = (1.0 - el_eff) * d_w_tilde
                db_cur_prev = (1.0 - el_eff) * d_b_tilde

                d_gw_step = -eta_eff * d_w_tilde
                d_gb = -eta_eff * d_b_tilde
                d_gw = (d_gw_step - gw_step * tl.sum(d_gw_step * gw_step, axis=0)) * r_gw
                d_inv_var += d_gw * gw_u
                d_gw_u = d_gw * inv_var
                tl.store(dz_t_vec_ptr + (bk * t_i64 + t_idx) * d_i64 + offs_d, d_gw_u)

                inv_oh_fg = 1.0 / tl.maximum(soh_fg, 1e-4)
                inv_oh_bg = 1.0 / tl.maximum(soh_bg, 1e-4)

                c_fg = tl.zeros((), dtype=tl.float32)
                c_bg = tl.zeros((), dtype=tl.float32)
                dw_ufg = tl.zeros((D_P,), dtype=tl.float32)
                dw_ubg = tl.zeros((D_P,), dtype=tl.float32)
                db_ufg = tl.zeros((), dtype=tl.float32)
                db_ubg = tl.zeros((), dtype=tl.float32)
                dsc_ufg = tl.zeros((), dtype=tl.float32)
                dsc_ubg = tl.zeros((), dtype=tl.float32)

                for n0 in range(0, N, BLOCK_N):
                    offs_n = n0 + tl.arange(0, BLOCK_N)
                    mask_n = offs_n < N
                    n_i = offs_n.to(tl.int64)
                    z_tile = tl.load(
                        z_ptr + zt_base + n_i[:, None] * d_i64 + offs_d[None, :],
                        mask=mask_n[:, None],
                        other=0.0,
                    )
                    mt = tl.load(m_fg_ptr + mt_base + n_i, mask=mask_n, other=0.0)
                    wbt_base = tl.load(wb_base_ptr + mt_base + n_i, mask=mask_n, other=0.0)
                    ds_c_ext = tl.load(ds_cur_ptr + mt_base + n_i, mask=mask_n, other=0.0)
                    ds_a_ext = tl.load(ds_anc_ptr + mt_base + n_i, mask=mask_n, other=0.0)

                    dot_c = tl.sum(z_tile * w_cur[None, :], axis=1)
                    dot_a = tl.sum(z_tile * w0[None, :], axis=1)
                    s_c = sc * (dot_c + b_cur)
                    p_disc = tl.sigmoid(s_c)
                    wbt = wbt_base + 1.5 * tl.maximum(1.0 - mt, 0.0) * p_disc
                    q_fg = tl.sigmoid(-s_c + 1.0)
                    q_bg = tl.sigmoid(s_c + 1.0)
                    oh_fg = mt * q_fg
                    oh_bg = wbt * (q_bg * q_bg)
                    pi_t = 0.5 * oh_fg * inv_oh_fg + 0.5 * oh_bg * inv_oh_bg
                    th = 2.0 * p_disc - 1.0
                    yt = 2.0 * mt - 1.0
                    rt = th - yt
                    hypt = tl.maximum(tl.sqrt(rt * rt + dl2), 1e-6)
                    inv_hyp3 = 1.0 / (hypt * hypt * hypt)
                    gt = dl * rt / hypt
                    wgt = tl.where(mask_n, pi_t * gt, 0.0)

                    d_wgt = tl.where(mask_n, tl.sum(z_tile * d_gw_u[None, :], axis=1) + d_gb, 0.0)
                    d_gt = d_wgt * pi_t
                    d_delta += tl.sum(d_gt * (rt * rt * rt) * inv_hyp3, axis=0)
                    d_sc_huber = (d_gt * dl3 * inv_hyp3) * 0.5 * (1.0 - th * th)

                    d_pi = d_wgt * gt
                    c_fg += tl.sum(tl.where(mask_n, 0.5 * d_pi * oh_fg * inv_oh_fg, 0.0), axis=0)
                    c_bg += tl.sum(tl.where(mask_n, 0.5 * d_pi * oh_bg * inv_oh_bg, 0.0), axis=0)

                    u_fg_m = tl.where(mask_n, oh_fg * (1.0 - q_fg), 0.0)
                    u_bg_m = tl.where(mask_n, 2.0 * oh_bg * (1.0 - q_bg), 0.0)
                    ds_c_loc = tl.where(
                        mask_n,
                        ds_c_ext + d_sc_huber - (0.5 * d_pi * inv_oh_fg) * u_fg_m + (0.5 * d_pi * inv_oh_bg) * u_bg_m,
                        0.0,
                    )
                    ds_a_tot = tl.where(mask_n, ds_a_ext, 0.0)

                    cb_c = dot_c + b_cur
                    d_scale += tl.sum(ds_c_loc * cb_c + ds_a_tot * (dot_a + b0), axis=0)
                    dsc_ufg += tl.sum(u_fg_m * cb_c, axis=0)
                    dsc_ubg += tl.sum(u_bg_m * cb_c, axis=0)

                    g_c_loc = ds_c_loc * sc
                    g_a = ds_a_tot * sc
                    dw_cur_prev += tl.sum(g_c_loc[:, None] * z_tile, axis=0)
                    db_cur_prev += tl.sum(g_c_loc, axis=0)
                    dw_ufg += tl.sum(u_fg_m[:, None] * z_tile, axis=0)
                    dw_ubg += tl.sum(u_bg_m[:, None] * z_tile, axis=0)
                    db_ufg += tl.sum(u_fg_m, axis=0)
                    db_ubg += tl.sum(u_bg_m, axis=0)
                    dw0 += tl.sum(g_a[:, None] * z_tile, axis=0)
                    db0 += tl.sum(g_a, axis=0)

                    tl.store(dz_t_coeff_ptr + tc_base + 0 * n_i64 + n_i, wgt, mask=mask_n)
                    tl.store(dz_t_coeff_ptr + tc_base + 1 * n_i64 + n_i, g_c_loc, mask=mask_n)
                    tl.store(dz_t_coeff_ptr + tc_base + 2 * n_i64 + n_i, g_a, mask=mask_n)
                    tl.store(dz_t_coeff_ptr + tc_base + 3 * n_i64 + n_i, u_fg_m, mask=mask_n)
                    tl.store(dz_t_coeff_ptr + tc_base + 4 * n_i64 + n_i, u_bg_m, mask=mask_n)

                c_fg_eff = tl.where(soh_fg > 1e-4, c_fg * inv_oh_fg, 0.0)
                c_bg_eff = tl.where(soh_bg > 1e-4, c_bg * inv_oh_bg, 0.0)
                cf_sc = sc * c_fg_eff
                cb_sc = -sc * c_bg_eff
                d_scale += c_fg_eff * dsc_ufg - c_bg_eff * dsc_ubg
                dw_cur = dw_cur_prev + cf_sc * dw_ufg + cb_sc * dw_ubg
                db_cur = db_cur_prev + cf_sc * db_ufg + cb_sc * db_ubg
                tl.store(dz_t_ceff_ptr + (bk * t_i64 + t_idx) * 2 + 0, cf_sc)
                tl.store(dz_t_ceff_ptr + (bk * t_i64 + t_idx) * 2 + 1, cb_sc)
            else:
                tl.store(dg_qual_ptr + bk * t_i64 + t_idx, 0.0)
                tl.store(dz_t_ceff_ptr + (bk * t_i64 + t_idx) * 2 + 0, 0.0)
                tl.store(dz_t_ceff_ptr + (bk * t_i64 + t_idx) * 2 + 1, 0.0)
                tl.store(dz_t_vec_ptr + (bk * t_i64 + t_idx) * d_i64 + offs_d, tl.zeros((D_P,), dtype=tl.float32))
                for n0 in range(0, N, BLOCK_N):
                    offs_n = n0 + tl.arange(0, BLOCK_N)
                    mask_n = offs_n < N
                    n_i = offs_n.to(tl.int64)
                    z_tile = tl.load(
                        z_ptr + zt_base + n_i[:, None] * d_i64 + offs_d[None, :],
                        mask=mask_n[:, None],
                        other=0.0,
                    )
                    ds_c_ext = tl.load(ds_cur_ptr + mt_base + n_i, mask=mask_n, other=0.0)
                    ds_a_ext = tl.load(ds_anc_ptr + mt_base + n_i, mask=mask_n, other=0.0)
                    dot_c = tl.sum(z_tile * w_cur[None, :], axis=1)
                    dot_a = tl.sum(z_tile * w0[None, :], axis=1)
                    ds_c_tot = tl.where(mask_n, ds_c_ext, 0.0)
                    ds_a_tot = tl.where(mask_n, ds_a_ext, 0.0)
                    d_scale += tl.sum(ds_c_tot * (dot_c + b_cur) + ds_a_tot * (dot_a + b0), axis=0)
                    g_c = ds_c_tot * sc
                    g_a = ds_a_tot * sc
                    dw_cur += tl.sum(g_c[:, None] * z_tile, axis=0)
                    db_cur += tl.sum(g_c, axis=0)
                    dw0 += tl.sum(g_a[:, None] * z_tile, axis=0)
                    db0 += tl.sum(g_a, axis=0)
                    z_zero = tl.zeros((BLOCK_N,), dtype=tl.float32)
                    tl.store(dz_t_coeff_ptr + tc_base + 0 * n_i64 + n_i, z_zero, mask=mask_n)
                    tl.store(dz_t_coeff_ptr + tc_base + 1 * n_i64 + n_i, g_c, mask=mask_n)
                    tl.store(dz_t_coeff_ptr + tc_base + 2 * n_i64 + n_i, g_a, mask=mask_n)
                    tl.store(dz_t_coeff_ptr + tc_base + 3 * n_i64 + n_i, z_zero, mask=mask_n)
                    tl.store(dz_t_coeff_ptr + tc_base + 4 * n_i64 + n_i, z_zero, mask=mask_n)

        # --- t = 0 Imprint Backward (s = 1 -> s = 0 -> Diagonal Ridge-LDA, Single-Pass Factorized) ---
        tl.store(dg_qual_ptr + bk * t_i64 + 0, 0.0)
        dw0 += dw_cur
        db0 += db_cur

        z0_base = (b * t_i64) * n_i64 * d_i64
        m0_base = (bk * t_i64) * n_i64

        mu_fg = tl.load(aux_t0_ptr + (bk * 6 + 0) * d_i64 + offs_d)
        mu_bg = tl.load(aux_t0_ptr + (bk * 6 + 1) * d_i64 + offs_d)
        var_fg_raw = tl.load(aux_t0_ptr + (bk * 6 + 2) * d_i64 + offs_d)
        var_bg_raw = tl.load(aux_t0_ptr + (bk * 6 + 3) * d_i64 + offs_d)
        fg_mass0 = tl.load(aux_imp_s_ptr + bk * 6 + 0)
        bg_mass0 = tl.load(aux_imp_s_ptr + bk * 6 + 1)

        d_mu_fg = tl.zeros((D_P,), dtype=tl.float32)
        d_mu_bg = tl.zeros((D_P,), dtype=tl.float32)

        for rev_s in tl.static_range(0, 2):
            s_idx = 1 - rev_s
            ic_base = (bk * 2 + s_idx) * (5 * n_i64)
            w_prev = tl.load(w_imp_ptr + (bk * 3 + s_idx) * d_i64 + offs_d)
            b_prev = tl.load(b_imp_ptr + bk * 3 + s_idx)
            w_after = tl.load(w_imp_ptr + (bk * 3 + s_idx + 1) * d_i64 + offs_d)
            gw_u = tl.load(aux_t0_ptr + (bk * 6 + 4 + s_idx) * d_i64 + offs_d)
            mu_hbg = tl.load(aux_hbg_ptr + (bk * 2 + s_idx) * d_i64 + offs_d)
            sh_fg = tl.load(aux_imp_s_ptr + bk * 6 + 2 + 2 * s_idx)
            sh_bg = tl.load(aux_imp_s_ptr + bk * 6 + 3 + 2 * s_idx)

            b_uncl = -0.5 * tl.sum((mu_fg + mu_hbg) * w_after, axis=0)
            d_b_in = tl.where((b_uncl > -2.0) & (b_uncl < 2.0), db0, 0.0)
            dw0 += -0.5 * d_b_in * (mu_fg + mu_hbg)
            d_mu_fg += -0.5 * d_b_in * w_after
            d_mu_hbg = -0.5 * d_b_in * w_after

            gw = gw_u * inv_var
            r_gw = tl.rsqrt(tl.sum(gw * gw, axis=0) + 0.0625)
            gw_step = gw * r_gw
            w_tilde = w_prev - 0.60 * gw_step
            r_wt = tl.rsqrt(tl.sum(w_tilde * w_tilde, axis=0) + 1e-12)
            d_w_tilde = (dw0 - w_after * tl.sum(dw0 * w_after, axis=0)) * r_wt

            dw_prev = d_w_tilde
            db_prev = tl.zeros((), dtype=tl.float32)

            d_gw_step = -0.60 * d_w_tilde
            d_gw = (d_gw_step - gw_step * tl.sum(d_gw_step * gw_step, axis=0)) * r_gw
            d_inv_var += d_gw * gw_u
            d_gw_u = d_gw * inv_var

            tl.store(dz_imp_vec_ptr + ((bk * 2 + s_idx) * 2 + 0) * d_i64 + offs_d, d_gw_u)
            tl.store(dz_imp_vec_ptr + ((bk * 2 + s_idx) * 2 + 1) * d_i64 + offs_d, d_mu_hbg)

            inv_hfg = 1.0 / tl.maximum(sh_fg, 1e-4)
            inv_hbg = 1.0 / tl.maximum(sh_bg, 1e-4)

            c_fg = tl.zeros((), dtype=tl.float32)
            c_bg = tl.zeros((), dtype=tl.float32)
            dw_ufg = tl.zeros((D_P,), dtype=tl.float32)
            dw_ubg = tl.zeros((D_P,), dtype=tl.float32)
            db_ufg = tl.zeros((), dtype=tl.float32)
            db_ubg = tl.zeros((), dtype=tl.float32)
            dsc_ufg = tl.zeros((), dtype=tl.float32)
            dsc_ubg = tl.zeros((), dtype=tl.float32)

            for n0 in range(0, N, BLOCK_N):
                offs_n = n0 + tl.arange(0, BLOCK_N)
                mask_n = offs_n < N
                n_i = offs_n.to(tl.int64)
                z_tile = tl.load(
                    z_ptr + z0_base + n_i[:, None] * d_i64 + offs_d[None, :],
                    mask=mask_n[:, None],
                    other=0.0,
                )
                m0 = tl.load(m_fg_ptr + m0_base + n_i, mask=mask_n, other=0.0)
                wb0 = tl.load(wb_base_ptr + m0_base + n_i, mask=mask_n, other=0.0)
                dots = tl.sum(z_tile * w_prev[None, :], axis=1)
                p0 = sc * (dots + b_prev)
                q_fg = tl.sigmoid(-p0 + 1.0)
                q_bg = tl.sigmoid(p0 + 1.0)
                h_fg = m0 * q_fg
                h_bg = wb0 * (q_bg * q_bg)
                pi_fg = tl.where(mask_n, h_fg * inv_hfg, 0.0)
                pi_bg = tl.where(mask_n, h_bg * inv_hbg, 0.0)
                pi_mix = 0.5 * pi_fg + 0.5 * pi_bg
                th = 2.0 * tl.sigmoid(p0) - 1.0
                y0 = 2.0 * m0 - 1.0
                r0 = th - y0
                hyp0 = tl.maximum(tl.sqrt(r0 * r0 + dl2), 1e-6)
                inv_hyp3 = 1.0 / (hyp0 * hyp0 * hyp0)
                g0 = dl * r0 / hyp0
                wg0 = pi_mix * g0

                d_wg0 = tl.where(mask_n, tl.sum(z_tile * d_gw_u[None, :], axis=1), 0.0)
                d_pi_bg_hbg = tl.where(mask_n, tl.sum(z_tile * d_mu_hbg[None, :], axis=1), 0.0)
                d_g0 = d_wg0 * pi_mix
                d_delta += tl.sum(d_g0 * (r0 * r0 * r0) * inv_hyp3, axis=0)
                d_p0_huber = (d_g0 * dl3 * inv_hyp3) * 0.5 * (1.0 - th * th)

                c_fg += tl.sum(tl.where(mask_n, 0.5 * d_wg0 * g0 * h_fg * inv_hfg, 0.0), axis=0)
                c_bg += tl.sum(tl.where(mask_n, (0.5 * d_wg0 * g0 + d_pi_bg_hbg) * h_bg * inv_hbg, 0.0), axis=0)

                u_fg_m = tl.where(mask_n, h_fg * (1.0 - q_fg), 0.0)
                u_bg_m = tl.where(mask_n, 2.0 * h_bg * (1.0 - q_bg), 0.0)
                d_p0_loc = tl.where(
                    mask_n,
                    d_p0_huber
                    - (0.5 * d_wg0 * g0 * inv_hfg) * u_fg_m
                    + ((0.5 * d_wg0 * g0 + d_pi_bg_hbg) * inv_hbg) * u_bg_m,
                    0.0,
                )
                cb0 = dots + b_prev
                d_scale += tl.sum(d_p0_loc * cb0, axis=0)
                dsc_ufg += tl.sum(u_fg_m * cb0, axis=0)
                dsc_ubg += tl.sum(u_bg_m * cb0, axis=0)

                g_p_loc = d_p0_loc * sc
                dw_prev += tl.sum(g_p_loc[:, None] * z_tile, axis=0)
                db_prev += tl.sum(g_p_loc, axis=0)
                dw_ufg += tl.sum(u_fg_m[:, None] * z_tile, axis=0)
                dw_ubg += tl.sum(u_bg_m[:, None] * z_tile, axis=0)
                db_ufg += tl.sum(u_fg_m, axis=0)
                db_ubg += tl.sum(u_bg_m, axis=0)

                tl.store(dz_imp_coeff_ptr + ic_base + 0 * n_i64 + n_i, wg0, mask=mask_n)
                tl.store(dz_imp_coeff_ptr + ic_base + 1 * n_i64 + n_i, pi_bg, mask=mask_n)
                tl.store(dz_imp_coeff_ptr + ic_base + 2 * n_i64 + n_i, g_p_loc, mask=mask_n)
                tl.store(dz_imp_coeff_ptr + ic_base + 3 * n_i64 + n_i, u_fg_m, mask=mask_n)
                tl.store(dz_imp_coeff_ptr + ic_base + 4 * n_i64 + n_i, u_bg_m, mask=mask_n)

            c_fg_eff = tl.where(sh_fg > 1e-4, c_fg * inv_hfg, 0.0)
            c_bg_eff = tl.where(sh_bg > 1e-4, c_bg * inv_hbg, 0.0)
            cf_sc = sc * c_fg_eff
            cb_sc = -sc * c_bg_eff
            d_scale += c_fg_eff * dsc_ufg - c_bg_eff * dsc_ubg
            dw0 = dw_prev + cf_sc * dw_ufg + cb_sc * dw_ubg
            db0 = db_prev + cf_sc * db_ufg + cb_sc * db_ubg
            tl.store(dz_imp_ceff_ptr + (bk * 2 + s_idx) * 2 + 0, cf_sc)
            tl.store(dz_imp_ceff_ptr + (bk * 2 + s_idx) * 2 + 1, cb_sc)

        # --- Closed-form Diagonal Ridge-LDA Backward (0 loops over N; materialized in parallel!) ---
        w_lda = tl.load(w_imp_ptr + (bk * 3 + 0) * d_i64 + offs_d)
        b_lda_uncl = -0.5 * tl.sum((mu_fg + mu_bg) * w_lda, axis=0)
        d_b_lda = tl.where((b_lda_uncl > -2.0) & (b_lda_uncl < 2.0), db0, 0.0)
        dw0 += -0.5 * d_b_lda * (mu_fg + mu_bg)
        d_mu_fg += -0.5 * d_b_lda * w_lda
        d_mu_bg += -0.5 * d_b_lda * w_lda

        u_init = (mu_fg - mu_bg) * inv_var
        r_u = tl.rsqrt(tl.sum(u_init * u_init, axis=0) + 1e-12)
        d_u = (dw0 - w_lda * tl.sum(dw0 * w_lda, axis=0)) * r_u
        d_mu_fg += d_u * inv_var
        d_mu_bg -= d_u * inv_var
        d_inv_var += d_u * (mu_fg - mu_bg)

        var_fg = tl.maximum(var_fg_raw, 0.0)
        var_bg = tl.maximum(var_bg_raw, 0.0)
        var_pool = 0.5 * (var_fg + var_bg) + rg
        inv_var_raw = 1.0 / var_pool
        raw_mean = tl.sum(inv_var_raw, axis=0) * (1.0 / D_P)
        inv_var_mean = tl.maximum(raw_mean, 1e-4)
        iv_uncl = inv_var_raw / inv_var_mean
        d_iv_uncl = tl.where((iv_uncl > 0.1) & (iv_uncl < 10.0), d_inv_var, 0.0)
        d_iv_raw = d_iv_uncl / inv_var_mean
        d_iv_mean = tl.where(
            raw_mean > 1e-4,
            -tl.sum(d_iv_uncl * inv_var_raw, axis=0) / (inv_var_mean * inv_var_mean),
            0.0,
        )
        d_iv_raw += d_iv_mean * (1.0 / D_P)

        d_var_pool = -d_iv_raw * (inv_var_raw * inv_var_raw)
        d_ridge = tl.sum(d_var_pool, axis=0)
        d_var_fg = tl.where(var_fg_raw > 0.0, 0.5 * d_var_pool, 0.0)
        d_var_bg = tl.where(var_bg_raw > 0.0, 0.5 * d_var_pool, 0.0)

        d_mu_fg += -2.0 * d_var_fg * mu_fg
        d_mu_bg += -2.0 * d_var_bg * mu_bg

        inv_fg0 = 1.0 / tl.maximum(fg_mass0, 1e-4)
        inv_bg0 = 1.0 / tl.maximum(bg_mass0, 1e-4)
        tl.store(dz_lda_vec_ptr + (bk * 4 + 0) * d_i64 + offs_d, d_mu_fg * inv_fg0)
        tl.store(dz_lda_vec_ptr + (bk * 4 + 1) * d_i64 + offs_d, (2.0 * d_var_fg) * inv_fg0)
        tl.store(dz_lda_vec_ptr + (bk * 4 + 2) * d_i64 + offs_d, d_mu_bg * inv_bg0)
        tl.store(dz_lda_vec_ptr + (bk * 4 + 3) * d_i64 + offs_d, (2.0 * d_var_bg) * inv_bg0)

        tl.store(dscalars_bk_ptr + bk * 5 + 0, d_scale)
        tl.store(dscalars_bk_ptr + bk * 5 + 1, d_ridge)
        tl.store(dscalars_bk_ptr + bk * 5 + 2, d_eta)
        tl.store(dscalars_bk_ptr + bk * 5 + 3, d_el)
        tl.store(dscalars_bk_ptr + bk * 5 + 4, d_delta)

    @triton.jit
    def _discmf_dz_materialize_kernel(
        z_ptr,             # [B, T, N, D_P] fp32
        m_fg_ptr,          # [B, K, T, N] fp32
        wb_base_ptr,       # [B, K, T, N] fp32
        has_both0_ptr,     # [B, K] uint8
        w_traj_ptr,        # [B, K, T, D_P] fp32
        w_imp_ptr,         # [B, K, 3, D_P] fp32
        dz_t_coeff_ptr,    # [B, K, T, 5, N] fp32
        dz_t_vec_ptr,      # [B, K, T, D_P] fp32
        dz_t_ceff_ptr,     # [B, K, T, 2] fp32
        dz_imp_coeff_ptr,  # [B, K, 2, 5, N] fp32
        dz_imp_vec_ptr,    # [B, K, 2, 2, D_P] fp32
        dz_imp_ceff_ptr,   # [B, K, 2, 2] fp32
        dz_lda_vec_ptr,    # [B, K, 4, D_P] fp32
        dz_out_ptr,        # [B, T, N, D_P] fp32 (out, direct sum over K, zero atomics!)
        K,
        T,
        N,
        D_P: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        bt = tl.program_id(0).to(tl.int64)
        n_blk = tl.program_id(1).to(tl.int64)
        k_i64 = tl.full((), 0, tl.int64) + K
        t_i64 = tl.full((), 0, tl.int64) + T
        n_i64 = tl.full((), 0, tl.int64) + N
        d_i64 = tl.full((), 0, tl.int64) + D_P

        b = bt // t_i64
        t = bt - b * t_i64

        offs_n = n_blk * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N
        n_i = offs_n.to(tl.int64)
        offs_d = tl.arange(0, D_P)

        dz_acc = tl.zeros((BLOCK_N, D_P), dtype=tl.float32)

        if t > 0:
            for k in range(0, K):
                bk = b * k_i64 + k
                if tl.load(has_both0_ptr + bk).to(tl.int32) != 0:
                    tc_base = (bk * t_i64 + t) * (5 * n_i64)
                    wgt = tl.load(dz_t_coeff_ptr + tc_base + 0 * n_i64 + n_i, mask=mask_n, other=0.0)
                    g_c_loc = tl.load(dz_t_coeff_ptr + tc_base + 1 * n_i64 + n_i, mask=mask_n, other=0.0)
                    g_a = tl.load(dz_t_coeff_ptr + tc_base + 2 * n_i64 + n_i, mask=mask_n, other=0.0)
                    u_fg = tl.load(dz_t_coeff_ptr + tc_base + 3 * n_i64 + n_i, mask=mask_n, other=0.0)
                    u_bg = tl.load(dz_t_coeff_ptr + tc_base + 4 * n_i64 + n_i, mask=mask_n, other=0.0)
                    cf_sc = tl.load(dz_t_ceff_ptr + (bk * t_i64 + t) * 2 + 0)
                    cb_sc = tl.load(dz_t_ceff_ptr + (bk * t_i64 + t) * 2 + 1)
                    g_c = g_c_loc + cf_sc * u_fg + cb_sc * u_bg

                    d_gw_u = tl.load(dz_t_vec_ptr + (bk * t_i64 + t) * d_i64 + offs_d)
                    w_cur = tl.load(w_traj_ptr + (bk * t_i64 + t) * d_i64 + offs_d)
                    w0 = tl.load(w_traj_ptr + (bk * t_i64 + 0) * d_i64 + offs_d)

                    dz_acc += (
                        wgt[:, None] * d_gw_u[None, :]
                        + g_c[:, None] * w_cur[None, :]
                        + g_a[:, None] * w0[None, :]
                    )
        else:
            z0_base = (b * t_i64) * n_i64 * d_i64
            z_tile = tl.load(
                z_ptr + z0_base + n_i[:, None] * d_i64 + offs_d[None, :],
                mask=mask_n[:, None],
                other=0.0,
            )
            for k in range(0, K):
                bk = b * k_i64 + k
                if tl.load(has_both0_ptr + bk).to(tl.int32) != 0:
                    for s_idx in tl.static_range(0, 2):
                        ic_base = (bk * 2 + s_idx) * (5 * n_i64)
                        wg0 = tl.load(dz_imp_coeff_ptr + ic_base + 0 * n_i64 + n_i, mask=mask_n, other=0.0)
                        pi_bg = tl.load(dz_imp_coeff_ptr + ic_base + 1 * n_i64 + n_i, mask=mask_n, other=0.0)
                        g_p_loc = tl.load(dz_imp_coeff_ptr + ic_base + 2 * n_i64 + n_i, mask=mask_n, other=0.0)
                        u_fg = tl.load(dz_imp_coeff_ptr + ic_base + 3 * n_i64 + n_i, mask=mask_n, other=0.0)
                        u_bg = tl.load(dz_imp_coeff_ptr + ic_base + 4 * n_i64 + n_i, mask=mask_n, other=0.0)
                        cf_sc = tl.load(dz_imp_ceff_ptr + (bk * 2 + s_idx) * 2 + 0)
                        cb_sc = tl.load(dz_imp_ceff_ptr + (bk * 2 + s_idx) * 2 + 1)
                        g_p = g_p_loc + cf_sc * u_fg + cb_sc * u_bg

                        d_gw_u = tl.load(dz_imp_vec_ptr + ((bk * 2 + s_idx) * 2 + 0) * d_i64 + offs_d)
                        d_mu_hbg = tl.load(dz_imp_vec_ptr + ((bk * 2 + s_idx) * 2 + 1) * d_i64 + offs_d)
                        w_prev = tl.load(w_imp_ptr + (bk * 3 + s_idx) * d_i64 + offs_d)

                        dz_acc += (
                            wg0[:, None] * d_gw_u[None, :]
                            + pi_bg[:, None] * d_mu_hbg[None, :]
                            + g_p[:, None] * w_prev[None, :]
                        )

                    m0_base = (bk * t_i64) * n_i64
                    m0 = tl.load(m_fg_ptr + m0_base + n_i, mask=mask_n, other=0.0)
                    wb0 = tl.load(wb_base_ptr + m0_base + n_i, mask=mask_n, other=0.0)
                    lda_fg0 = tl.load(dz_lda_vec_ptr + (bk * 4 + 0) * d_i64 + offs_d)
                    lda_fg1 = tl.load(dz_lda_vec_ptr + (bk * 4 + 1) * d_i64 + offs_d)
                    lda_bg0 = tl.load(dz_lda_vec_ptr + (bk * 4 + 2) * d_i64 + offs_d)
                    lda_bg1 = tl.load(dz_lda_vec_ptr + (bk * 4 + 3) * d_i64 + offs_d)
                    dz_acc += (
                        m0[:, None] * (lda_fg0[None, :] + lda_fg1[None, :] * z_tile)
                        + wb0[:, None] * (lda_bg0[None, :] + lda_bg1[None, :] * z_tile)
                    )

        tl.store(
            dz_out_ptr + bt * n_i64 * d_i64 + n_i[:, None] * d_i64 + offs_d[None, :],
            dz_acc,
            mask=mask_n[:, None],
        )


def _use_triton_discmf(z: torch.Tensor) -> bool:
    if not _HAS_TRITON or not z.is_cuda or z.numel() == 0:
        return False
    d_p = int(z.shape[-1])
    return d_p in (32, 64, 128)


@torch.library.custom_op("second_opt::discmf_scan_fwd", mutates_args=())
def _discmf_scan_fwd_op(
    z: torch.Tensor,
    m_fg: torch.Tensor,
    w_bg_base: torch.Tensor,
    g_qual: torch.Tensor,
    valid_obj: torch.Tensor,
    scale: torch.Tensor,
    ridge: torch.Tensor,
    eta: torch.Tensor,
    el: torch.Tensor,
    delta: torch.Tensor,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    B, T, N, D_P = z.shape
    K = m_fg.shape[1]
    dev = z.device

    if not _use_triton_discmf(z):
        s_cur, s_anc, has_both0 = discmf_scan_pytorch_ref(
            z, m_fg, w_bg_base, g_qual, valid_obj, scale, ridge, eta, el, delta
        )
        return (
            s_cur,
            s_anc,
            has_both0.to(dtype=torch.uint8),
            torch.zeros((1,), device=dev, dtype=torch.float32),
            torch.zeros((1,), device=dev, dtype=torch.float32),
            torch.zeros((1,), device=dev, dtype=torch.float32),
            torch.zeros((1,), device=dev, dtype=torch.float32),
            torch.zeros((1,), device=dev, dtype=torch.float32),
            torch.zeros((1,), device=dev, dtype=torch.float32),
            torch.zeros((1,), device=dev, dtype=torch.float32),
            torch.zeros((1,), device=dev, dtype=torch.float32),
            torch.zeros((1,), device=dev, dtype=torch.float32),
            torch.zeros((1,), device=dev, dtype=torch.float32),
        )

    z_c = z.float().contiguous()
    m_c = m_fg.float().contiguous()
    wb_c = w_bg_base.float().contiguous()
    gq_c = g_qual.float().contiguous()
    val_u8 = valid_obj.to(device=dev, dtype=torch.uint8).contiguous()
    sc_c = scale.float().reshape(1).contiguous()
    rg_c = ridge.float().reshape(1).contiguous()
    et_c = eta.float().reshape(1).contiguous()
    el_c = el.float().reshape(1).contiguous()
    dl_c = delta.float().reshape(1).contiguous()

    s_cur = torch.empty((B, K, T, N), device=dev, dtype=torch.float32)
    s_anc = torch.empty((B, K, T, N), device=dev, dtype=torch.float32)
    has_both0 = torch.empty((B, K), device=dev, dtype=torch.uint8)
    w_traj = torch.empty((B, K, T, D_P), device=dev, dtype=torch.float32)
    b_traj = torch.empty((B, K, T), device=dev, dtype=torch.float32)
    w_imp = torch.empty((B, K, 3, D_P), device=dev, dtype=torch.float32)
    b_imp = torch.empty((B, K, 3), device=dev, dtype=torch.float32)
    inv_var = torch.empty((B, K, D_P), device=dev, dtype=torch.float32)
    aux_t0 = torch.empty((B, K, 6, D_P), device=dev, dtype=torch.float32)
    aux_imp_s = torch.empty((B, K, 6), device=dev, dtype=torch.float32)
    aux_hbg = torch.empty((B, K, 2, D_P), device=dev, dtype=torch.float32)
    gw_u_traj = torch.empty((B, K, T, D_P), device=dev, dtype=torch.float32)
    upd_meta = torch.empty((B, K, T, 4), device=dev, dtype=torch.float32)

    block_n = 128 if D_P <= 64 else 64
    ck = _discmf_causal_scan_fwd_kernel[(B * K,)](
        z_c,
        m_c,
        wb_c,
        gq_c,
        val_u8,
        sc_c,
        rg_c,
        et_c,
        el_c,
        dl_c,
        s_cur,
        s_anc,
        has_both0,
        w_traj,
        b_traj,
        w_imp,
        b_imp,
        inv_var,
        aux_t0,
        aux_imp_s,
        aux_hbg,
        gw_u_traj,
        upd_meta,
        K,
        T,
        N,
        D_P=D_P,
        BLOCK_N=block_n,
        num_warps=8,
    )
    _record_compiled_kernel(f"discmf_scan_fwd_d{D_P}_bn{block_n}", ck)
    return (
        s_cur,
        s_anc,
        has_both0,
        w_traj,
        b_traj,
        w_imp,
        b_imp,
        inv_var,
        aux_t0,
        aux_imp_s,
        aux_hbg,
        gw_u_traj,
        upd_meta,
    )


@torch.library.custom_op("second_opt::discmf_scan_bwd", mutates_args=())
def _discmf_scan_bwd_op(
    ds_cur: torch.Tensor,
    ds_anc: torch.Tensor,
    z: torch.Tensor,
    m_fg: torch.Tensor,
    w_bg_base: torch.Tensor,
    g_qual: torch.Tensor,
    valid_obj: torch.Tensor,
    scale: torch.Tensor,
    ridge: torch.Tensor,
    eta: torch.Tensor,
    el: torch.Tensor,
    delta: torch.Tensor,
    has_both0: torch.Tensor,
    w_traj: torch.Tensor,
    b_traj: torch.Tensor,
    w_imp: torch.Tensor,
    b_imp: torch.Tensor,
    inv_var: torch.Tensor,
    aux_t0: torch.Tensor,
    aux_imp_s: torch.Tensor,
    aux_hbg: torch.Tensor,
    gw_u_traj: torch.Tensor,
    upd_meta: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if not _use_triton_discmf(z):
        with torch.enable_grad():
            z_ = z.detach().float().requires_grad_(True)
            gq_ = g_qual.detach().float().requires_grad_(True)
            sc_ = scale.detach().float().requires_grad_(True)
            rg_ = ridge.detach().float().requires_grad_(True)
            et_ = eta.detach().float().requires_grad_(True)
            el_ = el.detach().float().requires_grad_(True)
            dl_ = delta.detach().float().requires_grad_(True)
            sc_out, sa_out, _ = discmf_scan_pytorch_ref(
                z_, m_fg.detach(), w_bg_base.detach(), gq_, valid_obj, sc_, rg_, et_, el_, dl_
            )
            gs = torch.autograd.grad(
                (sc_out, sa_out),
                (z_, gq_, sc_, rg_, et_, el_, dl_),
                (ds_cur.float(), ds_anc.float()),
                allow_unused=True,
            )
            return tuple(
                (g if g is not None else torch.zeros_like(t)).to(dtype=orig.dtype)
                for g, t, orig in zip(
                    gs,
                    (z_, gq_, sc_, rg_, et_, el_, dl_),
                    (z, g_qual, scale, ridge, eta, el, delta),
                )
            )  # type: ignore[return-value]

    B, T, N, D_P = z.shape
    K = m_fg.shape[1]
    dev = z.device

    ds_c = ds_cur.float().contiguous()
    ds_a = ds_anc.float().contiguous()
    z_c = z.float().contiguous()
    m_c = m_fg.float().contiguous()
    wb_c = w_bg_base.float().contiguous()
    gq_c = g_qual.float().contiguous()
    sc_c = scale.float().reshape(1).contiguous()
    rg_c = ridge.float().reshape(1).contiguous()
    et_c = eta.float().reshape(1).contiguous()
    el_c = el.float().reshape(1).contiguous()
    dl_c = delta.float().reshape(1).contiguous()

    dz_t_coeff = torch.empty((B, K, T, 5, N), device=dev, dtype=torch.float32)
    dz_t_vec = torch.empty((B, K, T, D_P), device=dev, dtype=torch.float32)
    dz_t_ceff = torch.empty((B, K, T, 2), device=dev, dtype=torch.float32)
    dz_imp_coeff = torch.empty((B, K, 2, 5, N), device=dev, dtype=torch.float32)
    dz_imp_vec = torch.empty((B, K, 2, 2, D_P), device=dev, dtype=torch.float32)
    dz_imp_ceff = torch.empty((B, K, 2, 2), device=dev, dtype=torch.float32)
    dz_lda_vec = torch.empty((B, K, 4, D_P), device=dev, dtype=torch.float32)
    dg_qual = torch.empty((B, K, T), device=dev, dtype=torch.float32)
    dscalars_bk = torch.empty((B * K, 5), device=dev, dtype=torch.float32)

    hb0_c = has_both0.contiguous()
    wt_c = w_traj.contiguous()
    wi_c = w_imp.contiguous()

    block_n = 128 if D_P <= 64 else 64
    ck = _discmf_causal_scan_bwd_kernel[(B * K,)](
        ds_c,
        ds_a,
        z_c,
        m_c,
        wb_c,
        gq_c,
        sc_c,
        rg_c,
        et_c,
        el_c,
        dl_c,
        hb0_c,
        wt_c,
        b_traj.contiguous(),
        wi_c,
        b_imp.contiguous(),
        inv_var.contiguous(),
        aux_t0.contiguous(),
        aux_imp_s.contiguous(),
        aux_hbg.contiguous(),
        gw_u_traj.contiguous(),
        upd_meta.contiguous(),
        dz_t_coeff,
        dz_t_vec,
        dz_t_ceff,
        dz_imp_coeff,
        dz_imp_vec,
        dz_imp_ceff,
        dz_lda_vec,
        dg_qual,
        dscalars_bk,
        K,
        T,
        N,
        D_P=D_P,
        BLOCK_N=block_n,
        num_warps=8,
    )
    _record_compiled_kernel(f"discmf_scan_bwd_d{D_P}_bn{block_n}", ck)

    dz = torch.empty((B, T, N, D_P), device=dev, dtype=torch.float32)
    mat_bn = 32
    ck_mat = _discmf_dz_materialize_kernel[(B * T, triton.cdiv(N, mat_bn))](
        z_c,
        m_c,
        wb_c,
        hb0_c,
        wt_c,
        wi_c,
        dz_t_coeff,
        dz_t_vec,
        dz_t_ceff,
        dz_imp_coeff,
        dz_imp_vec,
        dz_imp_ceff,
        dz_lda_vec,
        dz,
        K,
        T,
        N,
        D_P=D_P,
        BLOCK_N=mat_bn,
        num_warps=8,
    )
    _record_compiled_kernel(f"discmf_dz_mat_d{D_P}_bn{mat_bn}", ck_mat)

    dscalars = dscalars_bk[0] if (B * K) == 1 else dscalars_bk.sum(dim=0)
    return (
        dz.to(dtype=z.dtype),
        dg_qual.to(dtype=g_qual.dtype),
        dscalars[0].reshape(scale.shape).to(dtype=scale.dtype).clone(),
        dscalars[1].reshape(ridge.shape).to(dtype=ridge.dtype).clone(),
        dscalars[2].reshape(eta.shape).to(dtype=eta.dtype).clone(),
        dscalars[3].reshape(el.shape).to(dtype=el.dtype).clone(),
        dscalars[4].reshape(delta.shape).to(dtype=delta.dtype).clone(),
    )


def _discmf_scan_fwd_fake(
    z: torch.Tensor,
    m_fg: torch.Tensor,
    w_bg_base: torch.Tensor,
    g_qual: torch.Tensor,
    valid_obj: torch.Tensor,
    scale: torch.Tensor,
    ridge: torch.Tensor,
    eta: torch.Tensor,
    el: torch.Tensor,
    delta: torch.Tensor,
) -> tuple[torch.Tensor, ...]:
    B, T, N, D_P = z.shape
    K = m_fg.shape[1]
    return (
        z.new_empty((B, K, T, N), dtype=torch.float32),
        z.new_empty((B, K, T, N), dtype=torch.float32),
        z.new_empty((B, K), dtype=torch.uint8),
        z.new_empty((B, K, T, D_P), dtype=torch.float32),
        z.new_empty((B, K, T), dtype=torch.float32),
        z.new_empty((B, K, 3, D_P), dtype=torch.float32),
        z.new_empty((B, K, 3), dtype=torch.float32),
        z.new_empty((B, K, D_P), dtype=torch.float32),
        z.new_empty((B, K, 6, D_P), dtype=torch.float32),
        z.new_empty((B, K, 6), dtype=torch.float32),
        z.new_empty((B, K, 2, D_P), dtype=torch.float32),
        z.new_empty((B, K, T, D_P), dtype=torch.float32),
        z.new_empty((B, K, T, 4), dtype=torch.float32),
    )


def _discmf_scan_bwd_fake(
    ds_cur: torch.Tensor,
    ds_anc: torch.Tensor,
    z: torch.Tensor,
    m_fg: torch.Tensor,
    w_bg_base: torch.Tensor,
    g_qual: torch.Tensor,
    valid_obj: torch.Tensor,
    scale: torch.Tensor,
    ridge: torch.Tensor,
    eta: torch.Tensor,
    el: torch.Tensor,
    delta: torch.Tensor,
    has_both0: torch.Tensor,
    w_traj: torch.Tensor,
    b_traj: torch.Tensor,
    w_imp: torch.Tensor,
    b_imp: torch.Tensor,
    inv_var: torch.Tensor,
    aux_t0: torch.Tensor,
    aux_imp_s: torch.Tensor,
    aux_hbg: torch.Tensor,
    gw_u_traj: torch.Tensor,
    upd_meta: torch.Tensor,
) -> tuple[torch.Tensor, ...]:
    return (
        z.new_empty(z.shape),
        g_qual.new_empty(g_qual.shape),
        scale.new_empty(scale.shape),
        ridge.new_empty(ridge.shape),
        eta.new_empty(eta.shape),
        el.new_empty(el.shape),
        delta.new_empty(delta.shape),
    )


def _discmf_scan_setup_context(ctx: Any, inputs: tuple[Any, ...], output: tuple[torch.Tensor, ...]) -> None:
    z, m_fg, w_bg_base, g_qual, valid_obj, scale, ridge, eta, el, delta = inputs
    (
        _s_cur,
        _s_anc,
        has_both0,
        w_traj,
        b_traj,
        w_imp,
        b_imp,
        inv_var,
        aux_t0,
        aux_imp_s,
        aux_hbg,
        gw_u_traj,
        upd_meta,
    ) = output
    ctx.save_for_backward(
        z,
        m_fg,
        w_bg_base,
        g_qual,
        valid_obj,
        scale,
        ridge,
        eta,
        el,
        delta,
        has_both0,
        w_traj,
        b_traj,
        w_imp,
        b_imp,
        inv_var,
        aux_t0,
        aux_imp_s,
        aux_hbg,
        gw_u_traj,
        upd_meta,
    )


def _discmf_scan_autograd_bwd(ctx: Any, *grad_outputs: torch.Tensor | None) -> tuple[Any, ...]:
    ds_cur = grad_outputs[0]
    ds_anc = grad_outputs[1]
    saved = ctx.saved_tensors
    z, m_fg, w_bg_base, g_qual, valid_obj, scale, ridge, eta, el, delta = saved[:10]
    if ds_cur is None and ds_anc is None:
        return (None,) * 10
    B, T, N, _ = z.shape
    K = m_fg.shape[1]
    if ds_cur is None:
        ds_cur = torch.zeros((B, K, T, N), device=z.device, dtype=torch.float32)
    if ds_anc is None:
        ds_anc = torch.zeros((B, K, T, N), device=z.device, dtype=torch.float32)
    if not _use_triton_discmf(z):
        with torch.enable_grad():
            z_ = z.detach().float().requires_grad_(True)
            gq_ = g_qual.detach().float().requires_grad_(True)
            sc_ = scale.detach().float().requires_grad_(True)
            rg_ = ridge.detach().float().requires_grad_(True)
            et_ = eta.detach().float().requires_grad_(True)
            el_ = el.detach().float().requires_grad_(True)
            dl_ = delta.detach().float().requires_grad_(True)
            sc_out, sa_out, _ = discmf_scan_pytorch_ref(
                z_, m_fg.detach(), w_bg_base.detach(), gq_, valid_obj, sc_, rg_, et_, el_, dl_
            )
            gs = torch.autograd.grad(
                (sc_out, sa_out),
                (z_, gq_, sc_, rg_, et_, el_, dl_),
                (ds_cur.float(), ds_anc.float()),
                allow_unused=True,
            )
            dz, dg_qual, d_scale, d_ridge, d_eta, d_el, d_delta = (
                (g if g is not None else torch.zeros_like(t)).to(dtype=orig.dtype)
                for g, t, orig in zip(
                    gs,
                    (z_, gq_, sc_, rg_, et_, el_, dl_),
                    (z, g_qual, scale, ridge, eta, el, delta),
                )
            )
        return dz, None, None, dg_qual, None, d_scale, d_ridge, d_eta, d_el, d_delta
    dz, dg_qual, d_scale, d_ridge, d_eta, d_el, d_delta = torch.ops.second_opt.discmf_scan_bwd(
        ds_cur, ds_anc, *saved
    )
    return dz, None, None, dg_qual, None, d_scale, d_ridge, d_eta, d_el, d_delta


def _discmf_scan_autocast(
    z: torch.Tensor,
    m_fg: torch.Tensor,
    w_bg_base: torch.Tensor,
    g_qual: torch.Tensor,
    valid_obj: torch.Tensor,
    scale: torch.Tensor,
    ridge: torch.Tensor,
    eta: torch.Tensor,
    el: torch.Tensor,
    delta: torch.Tensor,
) -> tuple[torch.Tensor, ...]:
    with torch.amp.autocast("cuda", enabled=False):
        return torch.ops.second_opt.discmf_scan_fwd(
            z.float(),
            m_fg.float(),
            w_bg_base.float(),
            g_qual.float(),
            valid_obj,
            scale.float(),
            ridge.float(),
            eta.float(),
            el.float(),
            delta.float(),
        )


_discmf_scan_fwd_op.register_fake(_discmf_scan_fwd_fake)
_discmf_scan_fwd_op.register_autograd(_discmf_scan_autograd_bwd, setup_context=_discmf_scan_setup_context)
_SECOND_OPT_HIER_AUTOCAST_LIB.impl("discmf_scan_fwd", _discmf_scan_autocast, "AutocastCUDA")
_discmf_scan_bwd_op.register_fake(_discmf_scan_bwd_fake)


def triton_discmf_scan(
    z: torch.Tensor,
    m_fg: torch.Tensor,
    w_bg_base: torch.Tensor,
    g_qual: torch.Tensor,
    valid_obj: torch.Tensor,
    scale: torch.Tensor,
    ridge: torch.Tensor,
    eta: torch.Tensor,
    el: torch.Tensor,
    delta: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run causal `DiscMF-Triton` scan (`second_opt::discmf_scan_fwd`) with exact PyTorch CPU fallback."""
    out = torch.ops.second_opt.discmf_scan_fwd(z, m_fg, w_bg_base, g_qual, valid_obj, scale, ridge, eta, el, delta)
    return out[0], out[1], out[2].to(dtype=torch.bool)


class DiscMFTriton(nn.Module):
    """Gen 10A `DiscMF-Triton`: Pure-Triton Diagonal Ridge-LDA + 2-Step Huber Imprint + Yaad-ETTT Matcher."""

    DISC_CHANNELS: int = 6

    def __init__(
        self,
        d_in: int,
        disc_dim: int = 64,
        out_dim: int = 128,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.d_in = int(d_in)
        self.disc_dim = int(disc_dim)
        self.out_dim = int(out_dim)
        self.eps = float(eps)

        self.disc_proj = nn.Linear(self.d_in, self.disc_dim, bias=False)
        self.disc_norm = _TokenRMSNorm(self.disc_dim, eps=self.eps)

        # Learnable fast-weight hyperparameters (ALL _no_weight_decay=True, _no_muon=True, _apply() preserved!)
        self.disc_logit_scale = nn.Parameter(torch.tensor(math.log(10.0)))
        self.disc_ridge_raw = nn.Parameter(torch.tensor(-2.0))
        self.disc_eta_raw = nn.Parameter(torch.tensor(-1.4))
        self.disc_el_raw = nn.Parameter(torch.tensor(-1.4))
        self.disc_huber_raw = nn.Parameter(torch.tensor(0.0))
        self.disc_out_gamma = nn.Parameter(torch.tensor(0.0))

        # Strictly original nn.GroupNorm on 2D conv!
        self.disc_out_proj = nn.Sequential(
            nn.Conv2d(self.DISC_CHANNELS, 32, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(_gn_groups(32), 32),
            nn.GELU(),
            nn.Conv2d(32, self.out_dim, kernel_size=1, bias=False),
        )
        self._retag_no_wd_params()

    def _retag_no_wd_params(self) -> None:
        self.disc_norm._retag_no_wd_params()
        for p in (
            self.disc_logit_scale,
            self.disc_ridge_raw,
            self.disc_eta_raw,
            self.disc_el_raw,
            self.disc_huber_raw,
            self.disc_out_gamma,
        ):
            _tag_param(p, no_wd=True, no_muon=True)

    def _apply(self, fn: Any, recurse: bool = True) -> "DiscMFTriton":
        res = super()._apply(fn, recurse=recurse)
        self._retag_no_wd_params()
        return res

    @staticmethod
    def _leave_one_out_margin(scores: torch.Tensor, has_vis: torch.Tensor) -> torch.Tensor:
        """Compute `O(NK)` `scores - max_{j != k, vis} scores_j` on `[B, K, T, N]` with exact padded invariance."""
        B, K, T, N = scores.shape
        if K <= 1:
            return scores
        vis4 = has_vis.unsqueeze(-1)  # [B, K, T, 1]
        s_masked = torch.where(vis4, scores, scores.new_full((), NEG_INF_LOGIT))
        top2_v, top2_i = torch.topk(s_masked, k=2, dim=1)  # [B, 2, T, N]
        obj_idx = torch.arange(K, device=scores.device).view(1, K, 1, 1)
        other_max = torch.where(obj_idx == top2_i[:, 0:1], top2_v[:, 1:2], top2_v[:, 0:1])
        seen_cnt = has_vis.to(dtype=torch.int32).sum(dim=1, keepdim=True)  # [B, 1, T]
        has_other = ((seen_cnt - has_vis.to(dtype=torch.int32)) > 0).unsqueeze(-1)  # [B, K, T, 1]
        other_max = torch.where(has_other, other_max, torch.zeros_like(other_max))
        return scores - other_max

    def forward(
        self,
        x_norm: torch.Tensor,                      # [B, T, Hp, Wp, d_in]
        prompt_masks_k: torch.Tensor,              # [B, K, H, W]
        p_mid_k: torch.Tensor,                     # [B, K, T, Hp, Wp]
        valid_objects: torch.Tensor | None = None, # [B, K] bool
        write_scale: torch.Tensor | None = None,   # [B, K, T] float
        qual_ok: torch.Tensor | None = None,       # [B, K, T] bool
    ) -> dict[str, torch.Tensor]:
        B, T, Hp, Wp, D_in = x_norm.shape
        K = int(prompt_masks_k.shape[1])
        N = Hp * Wp
        dev = x_norm.device
        out_dtype = x_norm.dtype

        if valid_objects is None:
            valid_b = torch.ones((B, K), dtype=torch.bool, device=dev)
        else:
            valid_b = valid_objects.to(dtype=torch.bool, device=dev)
        valid_f = valid_b.float()

        # 1. Shared RGB projection computed ONCE (`1x` across `K`!)
        z_raw = self.disc_norm(self.disc_proj(x_norm))  # [B, T, Hp, Wp, D_p]
        z = _safe_l2_normalize(z_raw.float().reshape(B, T, N, self.disc_dim), dim=-1, eps=1e-12).contiguous()

        # 2. Causal foreground masks + hard-negative BG base weights (`2.0*other + 1.5*ring5x5 + 0.5*global_bg`)
        m0_s16 = _downsample_prompt_mask(prompt_masks_k, Hp, Wp) * valid_f[:, :, None, None]  # [B, K, Hp, Wp]
        if T > 1:
            p_prop = p_mid_k[:, :, 1:].detach().float().clamp(0.0, 1.0) * valid_f[:, :, None, None, None]
            m_fg_2d = torch.cat([m0_s16.unsqueeze(2), p_prop], dim=2)  # [B, K, T, Hp, Wp]
        else:
            m_fg_2d = m0_s16.unsqueeze(2)

        other_2d = compute_other_masks(m_fg_2d, valid_b, k_dim=1)
        dilated = F.max_pool2d(
            m_fg_2d.reshape(B * K * T, 1, Hp, Wp), kernel_size=5, stride=1, padding=2
        ).reshape(B, K, T, Hp, Wp)
        ring_bg = (dilated - m_fg_2d).clamp(0.0, 1.0) * (1.0 - other_2d).clamp(0.0, 1.0)
        global_bg = (1.0 - m_fg_2d - other_2d).clamp(0.0, 1.0)
        w_bg_base = (2.0 * other_2d + 1.5 * ring_bg + 0.5 * global_bg).clamp_min(0.0).reshape(B, K, T, N).contiguous()
        m_fg = m_fg_2d.reshape(B, K, T, N).contiguous()

        # 3. Quality write gate `g_qual [B, K, T]`
        if write_scale is not None:
            ws = write_scale.float()
        else:
            ws = torch.ones((B, K, T), device=dev, dtype=torch.float32)
        if qual_ok is not None:
            qk = qual_ok.to(dtype=torch.float32, device=dev)
        else:
            qk = torch.ones((B, K, T), device=dev, dtype=torch.float32)
        g_qual = (ws * qk * valid_f[:, :, None]).clamp_min(0.0).contiguous()

        # 4. Scalar hyperparameters & fused Triton causal scan
        scale = self.disc_logit_scale.float().exp().clamp(1.0, 25.0)
        ridge = (F.softplus(self.disc_ridge_raw.float()) + 0.02) / float(self.disc_dim)
        eta = 0.5 * torch.sigmoid(self.disc_eta_raw.float())
        el = 0.5 * torch.sigmoid(self.disc_el_raw.float())
        delta = F.softplus(self.disc_huber_raw.float()) + 0.1

        s_cur, s_anc, has_both0 = triton_discmf_scan(z, m_fg, w_bg_base, g_qual, valid_b, scale, ridge, eta, el, delta)

        # 5. Strictly causal visibility mask (`t=0` masked out; `t>=1` active iff valid & has_both0)
        t_pos = torch.arange(T, device=dev) > 0  # [T]
        has_vis_t = has_both0.unsqueeze(-1) & t_pos.view(1, 1, T)  # [B, K, T]
        vis_f = has_vis_t.float().unsqueeze(-1)  # [B, K, T, 1]

        m_cur = self._leave_one_out_margin(s_cur, has_vis_t)
        m_anc = self._leave_one_out_margin(s_anc, has_vis_t)

        p_cur = torch.sigmoid(s_cur) * vis_f
        p_anc = torch.sigmoid(s_anc) * vis_f
        agree = p_cur * p_anc

        disc_6ch_f = torch.stack(
            [
                torch.tanh(0.25 * s_cur),
                torch.tanh(0.25 * s_anc),
                torch.tanh(0.25 * m_cur),
                torch.tanh(0.25 * m_anc),
                p_cur,
                agree,
            ],
            dim=3,
        ) * vis_f.unsqueeze(3)  # [B, K, T, 6, N]
        disc_6ch = disc_6ch_f.reshape(B, K, T, self.DISC_CHANNELS, Hp, Wp).to(dtype=out_dtype)

        # 6. Project 6-ch map through original GroupNorm conv head scaled by tanh(disc_out_gamma)
        feat_raw = self.disc_out_proj(disc_6ch.reshape(B * K * T, self.DISC_CHANNELS, Hp, Wp))
        gamma_s = torch.tanh(self.disc_out_gamma.to(dtype=feat_raw.dtype))
        feat_2d = (feat_raw * gamma_s).reshape(B, K, T, self.out_dim, Hp, Wp)
        feat_2d = feat_2d * valid_b.to(dtype=feat_2d.dtype)[:, :, None, None, None, None]

        if torch.is_grad_enabled():
            # Explicit DDP(static_graph=True) anchor -> 0 unused grads even on K=1 / T=1 / all-occluded clips
            zero_anchor = 0.0 * (
                self.disc_logit_scale
                + self.disc_ridge_raw
                + self.disc_eta_raw
                + self.disc_el_raw
                + self.disc_huber_raw
                + self.disc_out_gamma
                + z.sum()
                + g_qual.sum()
            )
            feat_2d = feat_2d + zero_anchor.to(dtype=feat_2d.dtype)

        return {
            "feat_2d": feat_2d.to(dtype=out_dtype),
            "disc_6ch": disc_6ch,
            "disc_margin": (m_cur * vis_f).reshape(B, K, T, Hp, Wp).to(dtype=out_dtype),
            "disc_prob": p_cur.reshape(B, K, T, Hp, Wp).to(dtype=out_dtype),
            "disc_agree": agree.reshape(B, K, T, Hp, Wp).to(dtype=out_dtype),
        }


# ---------------------------------------------------------------------------
# 2. `ObjPtrCrossAttnMid`: Causal Pointer Bank (`M=16`) + Masked `ObjCrossAttn`
# ---------------------------------------------------------------------------


@dataclass
class ObjPtrStreamState:
    """Compact `M=16` (`6` recent + `10` long stride-8) + permanent `t=0` prompt pointer state (`0.0084 MB/obj`)."""

    prompt_ptr: torch.Tensor      # [B, K, 1, D]
    hist_ptr: torch.Tensor        # [B, K, M, D]
    prompt_centroid: torch.Tensor # [B, K, 1, 2]
    hist_centroid: torch.Tensor   # [B, K, M, 2]
    hist_valid: torch.Tensor      # [B, K, M] bool
    vis_write_count: torch.Tensor # [B, K] int32


class ObjPtrCrossAttnMid(nn.Module):
    """Gen 10A Clip-Parallel Causal Object-Pointer Cross-Attn (`M=16`) + Masked `K`-Object `ObjCrossAttn`."""

    def __init__(
        self,
        mem_dim: int = 256,
        num_heads: int = 8,
        num_recent_ptrs: int = 6,
        num_long_ptrs: int = 10,
        long_ptr_stride: int = 8,
        ptr_attn_dim: int = 128,
        inst_sim_dim: int = 64,
    ) -> None:
        super().__init__()
        self.mem_dim = int(mem_dim)
        self.num_heads = int(num_heads)
        self.head_dim = self.mem_dim // self.num_heads
        if self.head_dim * self.num_heads != self.mem_dim:
            raise ValueError(f"mem_dim={mem_dim} must be divisible by num_heads={num_heads}")
        self.ptr_attn_dim = int(ptr_attn_dim)
        self.ptr_attn_heads = max(self.ptr_attn_dim // self.head_dim, 1)
        if self.ptr_attn_heads * self.head_dim != self.ptr_attn_dim:
            raise ValueError(f"ptr_attn_dim={ptr_attn_dim} must be divisible by head_dim={self.head_dim}")
        self.num_recent_ptrs = max(int(num_recent_ptrs), 1)
        self.num_long_ptrs = max(int(num_long_ptrs), 1)
        self.max_ptr_history = self.num_recent_ptrs + self.num_long_ptrs
        self.num_ptr_slots = 1 + self.max_ptr_history  # prompt + recent + long
        self.long_ptr_stride = max(int(long_ptr_stride), 1)
        self.inst_sim_dim = int(inst_sim_dim)

        # Shared pointer extractor & spatial centroid positional encoder
        self.ptr_extract = nn.Sequential(
            nn.LayerNorm(self.mem_dim),
            nn.Linear(self.mem_dim, 128),
            nn.GELU(),
            nn.Linear(128, self.mem_dim),
        )
        self.ptr_pos_enc = nn.Linear(2, self.mem_dim)
        self.ptr_time_emb = nn.Parameter(torch.randn(1, 1, self.num_ptr_slots, self.mem_dim) * 0.02)
        self.no_obj_ptr = nn.Parameter(torch.randn(1, 1, 1, self.mem_dim) * 0.02)

        # Spatial-to-Pointer cross-attention
        self.ptr_q_norm = nn.LayerNorm(self.mem_dim)
        self.ptr_kv_norm = nn.LayerNorm(self.mem_dim)
        self.ptr_q_proj = nn.Linear(self.mem_dim, self.ptr_attn_dim, bias=False)
        self.ptr_kv_proj = nn.Linear(self.mem_dim, self.ptr_attn_dim * 2, bias=False)
        self.ptr_out_proj = nn.Linear(self.ptr_attn_dim, self.mem_dim, bias=False)

        # Masked K-Object Cross-Instance Attention (`ObjCrossAttn`)
        self.cur_sal_proj = nn.Linear(self.mem_dim, 1)
        self.cross_norm1 = nn.LayerNorm(self.mem_dim)
        self.cross_qkv = nn.Linear(self.mem_dim, self.mem_dim * 3, bias=False)
        self.cross_out = nn.Linear(self.mem_dim, self.mem_dim, bias=False)
        self.cross_norm2 = nn.LayerNorm(self.mem_dim)
        self.cross_fc1 = nn.Linear(self.mem_dim, self.mem_dim)
        self.cross_fc2 = nn.Linear(self.mem_dim, self.mem_dim)

        # Spatially-competitive O(NK) leave-one-out affinity + FiLM/additive broadcast
        self.inst_q_proj = nn.Linear(self.mem_dim, self.inst_sim_dim, bias=False)
        self.pix_k_proj = nn.Linear(self.mem_dim, self.inst_sim_dim, bias=False)
        self.cross_film = nn.Linear(self.mem_dim, self.mem_dim)
        self.cross_add = nn.Linear(self.mem_dim, self.mem_dim)
        self.cross_margin_proj = nn.Linear(3, self.mem_dim)

        # Zero-init residual gates + logit scale
        self.ptr_spatial_gamma = nn.Parameter(torch.tensor(0.0))
        self.obj_cross_gamma = nn.Parameter(torch.tensor(0.0))
        self.inst_logit_scale = nn.Parameter(torch.tensor(math.log(8.0)))

        self._retag_no_wd_params()

    def _retag_no_wd_params(self) -> None:
        for p in (
            self.ptr_time_emb,
            self.no_obj_ptr,
            self.ptr_spatial_gamma,
            self.obj_cross_gamma,
            self.inst_logit_scale,
        ):
            _tag_param(p, no_wd=True, no_muon=True)
        for lin in (self.ptr_pos_enc, self.cur_sal_proj, self.cross_margin_proj):
            _tag_param(lin.weight, no_wd=False, no_muon=True)

    def _apply(self, fn: Any, recurse: bool = True) -> "ObjPtrCrossAttnMid":
        res = super()._apply(fn, recurse=recurse)
        self._retag_no_wd_params()
        return res

    def init_stream_state(
        self, batch_size: int, num_objects: int, device: torch.device, dtype: torch.dtype
    ) -> ObjPtrStreamState:
        """Allocate fixed-size `M=16` streaming pointer state (`0.0084 MB/obj` in BF16)."""
        return ObjPtrStreamState(
            prompt_ptr=torch.zeros((batch_size, num_objects, 1, self.mem_dim), device=device, dtype=dtype),
            hist_ptr=torch.zeros(
                (batch_size, num_objects, self.max_ptr_history, self.mem_dim), device=device, dtype=dtype
            ),
            prompt_centroid=torch.zeros((batch_size, num_objects, 1, 2), device=device, dtype=dtype),
            hist_centroid=torch.zeros((batch_size, num_objects, self.max_ptr_history, 2), device=device, dtype=dtype),
            hist_valid=torch.zeros((batch_size, num_objects, self.max_ptr_history), device=device, dtype=torch.bool),
            vis_write_count=torch.zeros((batch_size, num_objects), device=device, dtype=torch.int32),
        )

    @staticmethod
    def _leave_one_out_other_max(sim_all: torch.Tensor, active: torch.Tensor) -> torch.Tensor:
        """Exact `O(NK)` max similarity among OTHER active objects (`j != k`); exact `0.0` when `<= 1` active."""
        bt, k, n = sim_all.shape
        if k <= 1:
            return torch.zeros_like(sim_all)
        act_3d = active.unsqueeze(-1)  # [BT, K, 1]
        masked = sim_all.masked_fill(~act_3d, NEG_INF_LOGIT)
        top2_v, top2_i = torch.topk(masked, k=2, dim=1)  # [BT, 2, N]
        k_ids = torch.arange(k, device=sim_all.device, dtype=top2_i.dtype).view(1, k, 1)
        is_top1 = k_ids == top2_i[:, 0:1, :]
        other_max = torch.where(is_top1, top2_v[:, 1:2, :].expand(bt, k, n), top2_v[:, 0:1, :].expand(bt, k, n))
        has_other = (active.sum(dim=1, keepdim=True) > 1).unsqueeze(-1)  # [BT, 1, 1]
        return torch.where(has_other & act_3d, other_max, torch.zeros_like(sim_all))

    def forward(
        self,
        readout_k: torch.Tensor,                   # [B, K, T, mem_dim, Hp, Wp]
        f16_shared: torch.Tensor,                  # [B, T, mem_dim, Hp, Wp]
        p_mid_k: torch.Tensor,                     # [B, K, T, Hp, Wp]
        prompt_masks_k: torch.Tensor,              # [B, K, H, W]
        valid_objects: torch.Tensor | None = None, # [B, K] bool
        qual_ok: torch.Tensor | None = None,       # [B, K, T] bool
        *,
        causal_summary: bool = False,
    ) -> dict[str, torch.Tensor]:
        B, K, T, D, Hp, Wp = readout_k.shape
        N = Hp * Wp
        BK = B * K
        BKT = BK * T
        BT = B * T
        dev = readout_k.device
        st_dtype = readout_k.dtype

        if valid_objects is None:
            valid_b = torch.ones((B, K), dtype=torch.bool, device=dev)
        else:
            valid_b = valid_objects.to(dtype=torch.bool, device=dev)
        if qual_ok is None:
            qual_b = torch.ones((B, K, T), dtype=torch.bool, device=dev)
        else:
            qual_b = qual_ok.to(dtype=torch.bool, device=dev)

        valid_f = valid_b.to(dtype=st_dtype)

        # 1. Extract ALL T frame pointers & centroids in ONE batched bmm
        m0_s16 = _downsample_prompt_mask(prompt_masks_k, Hp, Wp) * valid_b.float()[:, :, None, None]
        if T > 1:
            p_prop = p_mid_k[:, :, 1:].detach().float().clamp(0.0, 1.0) * valid_b.float()[:, :, None, None, None]
            m_all = torch.cat([m0_s16.unsqueeze(2), p_prop], dim=2)  # [B, K, T, Hp, Wp]
        else:
            m_all = m0_s16.unsqueeze(2)

        w = m_all.reshape(BKT, 1, N)
        w_sum = w.sum(dim=-1, keepdim=True)
        has_m = (w_sum > 1e-4).float()
        w_norm = (w / w_sum.clamp_min(1e-4)).contiguous()  # [BKT, 1, N]

        # Single `[BKT, N, D]` layout hoisted ONCE across Steps 1-4 (deletes 8 full-tensor transposes!)
        r_tok = readout_k.reshape(BKT, D, N).transpose(1, 2).contiguous()  # [BKT, N, D]
        # [AMP-P1-5]: disable autocast so explicit FP32 pointer & coordinate bmms are never silently downcast to BF16.
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            fg_vec = torch.bmm(w_norm, r_tok.float()).squeeze(1) * has_m.squeeze(-1)  # [BKT, D] FP32
            coords = _make_norm_coords(Hp, Wp, dev).expand(BKT, N, 2)
            cent_all = (torch.bmm(w_norm, coords).squeeze(1) * has_m.squeeze(-1)).clamp(-1.0, 1.0).reshape(B, K, T, 2)
        ptrs_all = self.ptr_extract(fg_vec.to(dtype=st_dtype)).reshape(B, K, T, D).to(dtype=st_dtype)
        ptrs_all = ptrs_all * valid_f[:, :, None, None]

        prompt_ptr = ptrs_all[:, :, 0]  # [B, K, D]

        # 2. Strictly Causal Clip-Parallel Spatial-to-Pointer Cross-Attention (`S = T + 1` with `no_obj_ptr`)
        t_idx = torch.arange(T, device=dev)
        if T <= self.num_ptr_slots:
            time_emb_t = self.ptr_time_emb[:, :, :T, :].to(dtype=st_dtype)  # [1, 1, T, D]
        else:
            pad_t = self.ptr_time_emb[:, :, -1:, :].expand(1, 1, T - self.num_ptr_slots, D)
            time_emb_t = torch.cat([self.ptr_time_emb, pad_t], dim=2).to(dtype=st_dtype)
        cent_emb = self.ptr_pos_enc(cent_all.reshape(BKT, 2).to(dtype=st_dtype)).reshape(B, K, T, D).to(dtype=st_dtype)
        ptrs_emb = ptrs_all + time_emb_t + cent_emb  # [B, K, T, D]

        no_obj = self.no_obj_ptr.to(dtype=st_dtype).expand(B, K, 1, D)
        ptr_bank = torch.cat([no_obj, ptrs_emb], dim=2).reshape(BK, T + 1, D)  # [BK, T+1, D]

        # Build causal mask [BK, 1, T_q, 1, T_k + 1]: slot 0 = no_obj_ptr (always True), slot s>=1 = frame t'=s-1 < t
        t_q = t_idx.view(1, 1, T, 1)
        t_k = t_idx.view(1, 1, 1, T)
        causal_past = t_k < t_q  # [1, 1, T, T]
        src_admit = ((t_idx == 0).view(1, 1, T) | qual_b) & valid_b.unsqueeze(-1)  # [B, K, T]
        allow_hist = causal_past & src_admit.unsqueeze(2)  # [B, K, T, T]
        allow_no_obj = torch.ones((B, K, T, 1), dtype=torch.bool, device=dev)
        ptr_attn_mask = torch.cat([allow_no_obj, allow_hist], dim=-1).reshape(BK, 1, T, 1, T + 1)

        # Explicit zero-copy `S_kv = T + 1` FP32 attention (eliminates bool-mask Flash fallback + BF16 logit drift!)
        hp_n = self.ptr_attn_heads
        hd = self.head_dim
        q_sp = (
            self.ptr_q_proj(self.ptr_q_norm(r_tok).reshape(BKT * N, D))
            .reshape(BK, T * N, hp_n, hd)
            .transpose(1, 2)
        )  # [BK, hp_n, T*N, hd]
        kv_p = self.ptr_kv_proj(self.ptr_kv_norm(ptr_bank).reshape(BK * (T + 1), D)).reshape(
            BK, T + 1, 2, hp_n, hd
        )
        k_p = kv_p[:, :, 0].transpose(1, 2)  # [BK, hp_n, T+1, hd] (no T-expand copy!)
        v_p = kv_p[:, :, 1].transpose(1, 2)  # [BK, hp_n, T+1, hd] (no T-expand copy!)

        with torch.amp.autocast(device_type=dev.type, enabled=False):
            sp_logits = torch.matmul(q_sp.float(), k_p.float().transpose(-2, -1)) * (hd ** -0.5)  # [BK, hp_n, T*N, T+1]
            sp_logits = sp_logits.reshape(BK, hp_n, T, N, T + 1).masked_fill(~ptr_attn_mask, -1e4)
            sp_w = torch.softmax(sp_logits, dim=-1).reshape(BK, hp_n, T * N, T + 1)
            sp_attn = torch.matmul(sp_w, v_p.float()).to(dtype=q_sp.dtype)  # [BK, hp_n, T*N, hd]

        sp_out_tok = (
            self.ptr_out_proj(sp_attn.transpose(1, 2).reshape(BKT * N, self.ptr_attn_dim))
            .reshape(B, K, T, N, D)
            .to(dtype=st_dtype)
        )
        has_seen_prev_t = (t_idx > 0).view(1, 1, T) & valid_b.unsqueeze(-1)  # [B, K, T]
        sp_out_tok = sp_out_tok * has_seen_prev_t.to(dtype=st_dtype)[:, :, :, None, None]
        rp_tok_5d = r_tok.reshape(B, K, T, N, D) + torch.tanh(self.ptr_spatial_gamma.to(dtype=st_dtype)) * sp_out_tok

        # Compute causal `ptr_sim_max [B, K, T]` & `ptr_summary [B, K, D]`
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            u_ptr = _safe_l2_normalize(ptrs_all.float(), dim=-1, eps=1e-12)  # [B, K, T, D]
            sim_tt = torch.matmul(u_ptr, u_ptr.transpose(-2, -1))            # [B, K, T, T]
        has_any_hist = allow_hist.any(dim=-1)                                # [B, K, T]
        ptr_sim_max = torch.where(
            has_any_hist,
            sim_tt.masked_fill(~allow_hist, -1.0).max(dim=-1).values,
            torch.zeros((B, K, T), device=dev, dtype=torch.float32),
        ).to(dtype=st_dtype)

        src_w = src_admit.float()  # [B, K, T]
        if causal_summary:
            # Inclusive, quality-gated mean. Only the prompt is admitted at t=0.
            total = (ptrs_all.float() * src_w.unsqueeze(-1)).cumsum(dim=2)
            count = src_w.cumsum(dim=2).clamp_min(1.0).unsqueeze(-1)
            ptr_summary = (total / count).to(dtype=st_dtype)
        else:
            ptr_summary = (
                (ptrs_all.float() * src_w.unsqueeze(-1)).sum(dim=2) / src_w.sum(dim=2, keepdim=True).clamp_min(1.0)
            ).to(dtype=st_dtype) * valid_f.unsqueeze(-1)

        # 3. Masked `K`-Object Cross-Instance Attention (`ObjCrossAttn`, strictly per-frame `t`)
        rp_tok = rp_tok_5d.reshape(BKT, N, D)
        sal_logits = self.cur_sal_proj(rp_tok.reshape(BKT * N, D)).reshape(BKT, N).float()
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            sal_w = torch.softmax(sal_logits, dim=-1).unsqueeze(1)
            cur_pool = torch.bmm(sal_w, rp_tok.float()).squeeze(1)  # [BKT, D] FP32
            # Causal historical pointer mean per frame t (vectorized, 0 Python loops!)
            hist_w = allow_hist.float()  # [B, K, T_q, T_k]
            hist_w_norm = (hist_w / hist_w.sum(dim=-1, keepdim=True).clamp_min(1.0)).reshape(BK, T, T)
            hist_mean = torch.bmm(hist_w_norm, ptrs_all.float().reshape(BK, T, D)).reshape(B, K, T, D).to(dtype=st_dtype)
        cur_tok = self.ptr_extract(cur_pool.to(dtype=st_dtype)).reshape(B, K, T, D).to(dtype=st_dtype)

        cand_idx = (t_k + 1) * allow_hist.to(dtype=t_idx.dtype)  # [B, K, T_q, T_k]
        last_idx = (cand_idx.argmax(dim=-1)).clamp(0, T - 1)     # [B, K, T_q]; 0 when no past
        last_c = torch.gather(cent_all, 2, last_idx.unsqueeze(-1).expand(B, K, T, 2))
        last_c_emb = self.ptr_pos_enc(last_c.reshape(BKT, 2).to(dtype=st_dtype)).reshape(B, K, T, D).to(dtype=st_dtype)

        inst_in_bkt = (cur_tok + hist_mean + last_c_emb) * valid_f[:, :, None, None]  # [B, K, T, D]
        inst_in = inst_in_bkt.permute(0, 2, 1, 3).reshape(BT, K, D)                   # [BT, K, D]

        act_bt = valid_b.unsqueeze(1).expand(B, T, K).reshape(BT, K)
        eye_k = torch.eye(K, dtype=torch.bool, device=dev).unsqueeze(0)  # [1, K, K]
        cross_mask = ((act_bt[:, :, None] & act_bt[:, None, :]) | eye_k).unsqueeze(1)  # [BT, 1, K, K]

        h = self.num_heads
        qkv_c = self.cross_qkv(self.cross_norm1(inst_in).reshape(BT * K, D)).reshape(BT, K, 3, h, hd)
        qc = qkv_c[:, :, 0].transpose(1, 2)
        kc = qkv_c[:, :, 1].transpose(1, 2)
        vc = qkv_c[:, :, 2].transpose(1, 2)
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            c_logits = (torch.matmul(qc.float(), kc.float().transpose(-2, -1)) * (hd ** -0.5)).masked_fill(
                ~cross_mask, -1e4
            )
            c_attn = torch.matmul(torch.softmax(c_logits, dim=-1), vc.float()).to(dtype=qc.dtype)
        inst_mid = inst_in + self.cross_out(c_attn.transpose(1, 2).reshape(BT * K, D)).reshape(BT, K, D)
        ffn_h = F.gelu(self.cross_fc1(self.cross_norm2(inst_mid).reshape(BT * K, D)))
        act_bt_f = act_bt.to(dtype=st_dtype).unsqueeze(-1)
        inst_out = (inst_mid + self.cross_fc2(ffn_h).reshape(BT, K, D)).to(dtype=st_dtype) * act_bt_f  # [BT, K, D]

        # 4. Spatially-Competitive `O(NK)` Leave-One-Out Affinity + FiLM/Add Broadcast (stays in `[B, K, T, N, D]`!)
        f16_tok = f16_shared.reshape(BT, D, N).transpose(1, 2)  # [BT, N, D]
        pix_k = _safe_l2_normalize(
            self.pix_k_proj(f16_tok.reshape(BT * N, D)).reshape(BT, N, self.inst_sim_dim).float(), dim=-1, eps=1e-12
        )  # [BT, N, D_sim]
        inst_q = _safe_l2_normalize(
            self.inst_q_proj(inst_out.reshape(BT * K, D)).reshape(BT, K, self.inst_sim_dim).float(), dim=-1, eps=1e-12
        )  # [BT, K, D_sim]

        with torch.amp.autocast(device_type=dev.type, enabled=False):
            scale_i = self.inst_logit_scale.float().exp().clamp(1.0, 25.0)
            sim_all = scale_i * torch.bmm(inst_q, pix_k.transpose(1, 2))  # [BT, K, N] FP32
            sim_other = self._leave_one_out_other_max(sim_all, act_bt)
            sim_margin = sim_all - sim_other
            margin_feats = torch.stack(
                [
                    torch.tanh(0.25 * sim_all),
                    torch.tanh(0.25 * sim_other),
                    torch.tanh(0.25 * sim_margin),
                ],
                dim=-1,
            ).to(dtype=st_dtype)  # [BT, K, N, 3]
        margin_res_tok = (
            self.cross_margin_proj(margin_feats.reshape(BT * K * N, 3))
            .reshape(B, T, K, N, D)
            .permute(0, 2, 1, 3, 4)
            .to(dtype=st_dtype)
        )

        inst_bkt = inst_out.reshape(B, T, K, D).permute(0, 2, 1, 3).reshape(BKT, D)
        film = torch.tanh(self.cross_film(inst_bkt)).reshape(B, K, T, 1, D).to(dtype=st_dtype)
        add = self.cross_add(inst_bkt).reshape(B, K, T, 1, D).to(dtype=st_dtype)
        cross_res_tok = (rp_tok_5d * film + add + margin_res_tok) * valid_f[:, :, None, None, None]

        out_tok_5d = (rp_tok_5d + torch.tanh(self.obj_cross_gamma.to(dtype=st_dtype)) * cross_res_tok).to(dtype=st_dtype)
        # ONE single final transpose back to `[B, K, T, D, Hp, Wp]`
        readout_out = out_tok_5d.transpose(-2, -1).reshape(B, K, T, D, Hp, Wp).contiguous()

        if torch.is_grad_enabled():
            zero_anchor = 0.0 * (
                self.ptr_spatial_gamma
                + self.obj_cross_gamma
                + self.inst_logit_scale
                + self.no_obj_ptr.sum()
                + self.ptr_time_emb.sum()
            )
            readout_out = readout_out + zero_anchor.to(dtype=readout_out.dtype)

        inst_margin = (
            (sim_margin * act_bt.float().unsqueeze(-1))
            .reshape(B, T, K, Hp, Wp)
            .permute(0, 2, 1, 3, 4)
            .to(dtype=st_dtype)
        )
        return {
            "readout_k": readout_out,
            "prompt_ptr": prompt_ptr,
            "ptr_summary": ptr_summary,
            "ptr_sim_max": ptr_sim_max,
            "inst_margin": inst_margin,
        }


# ---------------------------------------------------------------------------
# 3. `MemQualityHead`: Unified 4-Bank Learned Mask-Quality & Visibility Gate
# ---------------------------------------------------------------------------


class MemQualityHead(nn.Module):
    """Gen 10A SAM-2.1-Style Learned Mask-Quality (`pred_iou`) & Visibility (`pred_occ`) Write Gate.

    `mem_dim + 14 -> hidden_dim -> bottleneck_dim -> (iou_head, occ_head)` + zero-init
    `mem_qual_gate` with sign-safe `tanh` modulation (`Step-0 write_scale == 1.0, eff_thresh == 0.0`).
    """

    NUM_SCALAR_CUES: int = 14
    MEM_QUAL_GATE_LEAK: float = 0.25  # backward slope of the write gate for tanh(g) < 0 (forward is exactly 0 there)

    def __init__(
        self,
        mem_dim: int = 256,
        hidden_dim: int = 128,
        bottleneck_dim: int = 64,
        qual_write_thresh: float = 0.35,
    ) -> None:
        super().__init__()
        self.mem_dim = int(mem_dim)
        self.in_dim = self.mem_dim + self.NUM_SCALAR_CUES
        self.qual_write_thresh = float(qual_write_thresh)

        self.norm = nn.LayerNorm(self.in_dim)
        self.fc1 = nn.Linear(self.in_dim, int(hidden_dim))
        self.fc2 = nn.Linear(int(hidden_dim), int(bottleneck_dim))
        self.iou_head = nn.Linear(int(bottleneck_dim), 1)
        self.occ_head = nn.Linear(int(bottleneck_dim), 1)
        nn.init.constant_(self.iou_head.bias, 0.0)
        nn.init.constant_(self.occ_head.bias, 1.0)

        self.mem_qual_gate = nn.Parameter(torch.tensor(0.0))
        self._retag_no_wd_params()

    def _retag_no_wd_params(self) -> None:
        _tag_param(self.mem_qual_gate, no_wd=True, no_muon=True)
        for head in (self.iou_head, self.occ_head):
            _tag_param(head.weight, no_wd=True, no_muon=True)
            if head.bias is not None:
                _tag_param(head.bias, no_wd=True, no_muon=True)

    def _apply(self, fn: Any, recurse: bool = True) -> "MemQualityHead":
        res = super()._apply(fn, recurse=recurse)
        self._retag_no_wd_params()
        return res

    @staticmethod
    def _extract_cue(
        corr_cues: dict[str, torch.Tensor] | None,
        key: str,
        w_norm: torch.Tensor,  # [B, K, T, N]
        has_m: torch.Tensor,   # [B, K, T]
        B: int,
        K: int,
        T: int,
        N: int,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if corr_cues is None or key not in corr_cues or corr_cues[key] is None:
            return (
                torch.zeros((B, K, T), device=device, dtype=torch.float32),
                torch.ones((B, K, T), device=device, dtype=torch.bool),
            )
        val = corr_cues[key].float()
        if val.ndim == 3 and val.shape == (B, K, T):
            c_fin = torch.isfinite(val)
            return torch.where(c_fin, val, torch.zeros_like(val)), c_fin
        if val.ndim == 5:
            val_flat = val.reshape(B, K, T, N)
            c_fin = torch.isfinite(val_flat).all(dim=-1)
            val_safe = torch.where(c_fin.unsqueeze(-1), val_flat, torch.zeros_like(val_flat))
            out = (val_safe * w_norm).sum(dim=-1) * has_m
            return torch.where(torch.isfinite(out), out, torch.zeros_like(out)), (c_fin & torch.isfinite(out))
        if val.ndim == 4 and val.shape[-1] == N:
            c_fin = torch.isfinite(val).all(dim=-1)
            val_safe = torch.where(c_fin.unsqueeze(-1), val, torch.zeros_like(val))
            out = (val_safe * w_norm).sum(dim=-1) * has_m
            return torch.where(torch.isfinite(out), out, torch.zeros_like(out)), (c_fin & torch.isfinite(out))
        val_r = val.reshape(B, K, T)
        c_fin = torch.isfinite(val_r)
        return torch.where(c_fin, val_r, torch.zeros_like(val_r)), c_fin

    def forward(
        self,
        readout_k: torch.Tensor,                         # [B, K, T, mem_dim, Hp, Wp]
        probs_s16_k: torch.Tensor,                       # [B, K, T, Hp, Wp]
        prompt_ptr: torch.Tensor | None = None,          # [B, K, mem_dim]
        corr_cues: dict[str, torch.Tensor] | None = None,
        valid_objects: torch.Tensor | None = None,       # [B, K] bool
    ) -> dict[str, torch.Tensor]:
        B, K, T, D, Hp, Wp = readout_k.shape
        N = Hp * Wp
        BKT = B * K * T
        dev = readout_k.device
        out_dtype = readout_k.dtype

        if valid_objects is None:
            valid_b = torch.ones((B, K), dtype=torch.bool, device=dev)
        else:
            valid_b = valid_objects.to(dtype=torch.bool, device=dev)
        valid_bkt = valid_b.unsqueeze(-1).expand(B, K, T)
        valid_bkt_f = valid_bkt.float()

        # Sanitize all differentiable inputs per (B, K, T) BEFORE bmm / anchor broadcast / cue reductions so an
        # invalid frame's NaN/Inf/finfo.max readout never poisons valid t=0 anchor grads, readout_k.grad, or probs_s16_k.grad!
        # Guard magnitude <= 1e18 (1e18^2 = 1e36 < fp32.max) so bmm/square never overflow to Inf in FP32 (`Astra Pass-6 P0 #1`).
        ro_fin = (
            torch.isfinite(readout_k).flatten(3).all(dim=-1)
            & (readout_k.detach().float().abs().flatten(3).amax(dim=-1) <= 1e18)
        )  # [B, K, T]
        pr_fin = torch.isfinite(probs_s16_k).flatten(3).all(dim=-1)  # [B, K, T]
        ro_safe = torch.where(ro_fin[..., None, None, None], readout_k, torch.zeros_like(readout_k))
        pr_safe = torch.where(pr_fin[..., None, None], probs_s16_k, torch.zeros_like(probs_s16_k))
        if prompt_ptr is not None:
            pp_fin = (
                torch.isfinite(prompt_ptr).all(dim=-1)
                & (prompt_ptr.detach().float().abs().amax(dim=-1) <= 1e18)
            )  # [B, K]
            pp_safe = torch.where(pp_fin.unsqueeze(-1), prompt_ptr, torch.zeros_like(prompt_ptr))
            anc_fin = pp_fin.unsqueeze(-1).expand(B, K, T)
        else:
            pp_safe = None
            anc_fin = ro_fin[:, :, 0:1].expand(B, K, T) & pr_fin[:, :, 0:1].expand(B, K, T)

        pr_fp16_lim = 32768.0 / float(max(4, N * max(1, T)))
        ro_fp16_lim = 32768.0 / float(max(4, D * N))
        pr_safe_f32 = _SafeFP32Cast.apply(pr_safe, pr_fp16_lim)
        ro_safe_f32 = _SafeFP32Cast.apply(ro_safe, ro_fp16_lim)
        w = pr_safe_f32.clamp(0.0, 1.0).reshape(B, K, T, N) * valid_bkt_f.unsqueeze(-1)
        w_sum = w.sum(dim=-1, keepdim=True)                  # [B, K, T, 1]
        has_m_4d = (w_sum > 1e-4).float()                    # [B, K, T, 1]
        has_m = has_m_4d.squeeze(-1)                         # [B, K, T]
        w_norm = (w / w_sum.clamp_min(1e-4)).contiguous()    # [B, K, T, N]

        # Mask-weighted foreground feature vector [B, K, T, D] (`[AMP-P1-5]`: FP32 bmm outside autocast).
        # Keep `r_tok` unscaled so `fg_vec` preserves exact foreground magnitude for LayerNorm/MLP checkpoints (`Astra Pass-8 P1 #19`);
        # FP16 backward stability for extreme ±64000 activations is enforced by `_SafeFP32Cast` above.
        r_tok = ro_safe_f32.reshape(BKT, D, N).transpose(1, 2).contiguous()
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            fg_vec = (
                torch.bmm(w_norm.reshape(BKT, 1, N), r_tok).squeeze(1).reshape(B, K, T, D) * has_m_4d
            )
            fg_fin = torch.isfinite(fg_vec).all(dim=-1) & torch.isfinite(fg_vec.detach().square().sum(dim=-1))
            fg_vec = torch.where(fg_fin.unsqueeze(-1), fg_vec, torch.zeros_like(fg_vec))

        # Appearance consistency vs permanent t=0 prompt pointer
        if pp_safe is not None:
            anc_ref = pp_safe.float().unsqueeze(2).expand(B, K, T, D)
        else:
            anc_ref = fg_vec[:, :, 0:1, :].expand(B, K, T, D)
            anc_fin = anc_fin & fg_fin[:, :, 0:1].expand(B, K, T)
        seen_prev_f = (torch.arange(T, device=dev) > 0).float().view(1, 1, T)
        min_norm_l2 = 1e-3 if out_dtype == torch.float16 else 1e-6
        fg_u = _safe_l2_normalize(fg_vec, dim=-1, eps=1e-12, min_norm=min_norm_l2)
        anc_u = _safe_l2_normalize(anc_ref, dim=-1, eps=1e-12, min_norm=min_norm_l2)
        ptr_cos = (fg_u * anc_u).sum(dim=-1) * seen_prev_f * has_m
        ptr_l2 = (fg_u - anc_u).square().sum(dim=-1).clamp_min(1e-8).sqrt() * seen_prev_f * has_m

        # Mask confidence, support, entropy, & boundary gradient cues
        max_p = w.max(dim=-1).values.clamp(0.0, 1.0)
        mean_p_fg = ((w * w).sum(dim=-1) / w_sum.squeeze(-1).clamp_min(1e-4)) * has_m
        log_area = torch.log1p(w_sum.squeeze(-1).clamp_min(0.0)) / 6.0
        frac_high = (w > 0.5).float().mean(dim=-1)
        ent_fg = ((4.0 * w * (1.0 - w)) * w_norm).sum(dim=-1) * has_m

        p2d = w.reshape(B, K, T, Hp, Wp)
        dx = F.pad((p2d[..., :, 1:] - p2d[..., :, :-1]).abs(), (0, 1, 0, 0)) if Wp > 1 else torch.zeros_like(p2d)
        dy = F.pad((p2d[..., 1:, :] - p2d[..., :-1, :]).abs(), (0, 0, 0, 1)) if Hp > 1 else torch.zeros_like(p2d)
        grad_fg = ((dx + dy).clamp(0.0, 2.0).reshape(B, K, T, N) * w_norm).sum(dim=-1) * has_m

        # Optional correspondence & DiscMF cues (auto-extracts from disc_6ch if provided)
        eff_cues = dict(corr_cues) if corr_cues is not None else {}
        if "disc_6ch" in eff_cues and eff_cues["disc_6ch"] is not None:
            d6 = eff_cues["disc_6ch"]
            eff_cues.setdefault("disc_margin", d6[:, :, :, 2])
            eff_cues.setdefault("disc_prob", d6[:, :, :, 4])
            eff_cues.setdefault("disc_agree", d6[:, :, :, 5])

        anc_fg_cos, f_c1 = self._extract_cue(eff_cues, "anc_fg_cos", w_norm, has_m, B, K, T, N, dev)
        anc_dust, f_c2 = self._extract_cue(eff_cues, "anc_dust", w_norm, has_m, B, K, T, N, dev)
        prev_dust, f_c3 = self._extract_cue(eff_cues, "prev_dust", w_norm, has_m, B, K, T, N, dev)
        disc_prob, f_c4 = self._extract_cue(eff_cues, "disc_prob", w_norm, has_m, B, K, T, N, dev)
        disc_margin, f_c5 = self._extract_cue(eff_cues, "disc_margin", w_norm, has_m, B, K, T, N, dev)
        disc_agree, f_c6 = self._extract_cue(eff_cues, "disc_agree", w_norm, has_m, B, K, T, N, dev)
        in_fin_bkt = ro_fin & pr_fin & anc_fin & fg_fin & f_c1 & f_c2 & f_c3 & f_c4 & f_c5 & f_c6

        cues = torch.stack(
            [
                ptr_cos,
                ptr_l2,
                max_p,
                mean_p_fg,
                log_area,
                frac_high,
                ent_fg,
                grad_fg,
                anc_fg_cos,
                anc_dust,
                prev_dust,
                disc_prob,
                disc_margin,
                disc_agree,
            ],
            dim=-1,
        )  # [B, K, T, 14] FP32

        # Isolate non-finite or dtype-overflowing (B, K, T) rows in BOTH `out_dtype` and `compute_dt` BEFORE
        # LayerNorm/Linear/GELU/sigmoid so an invalid frame never produces `0 * NaN = NaN` in parameter grads!
        compute_dt = (
            torch.get_autocast_dtype(dev.type)
            if torch.is_autocast_enabled(dev.type)
            else out_dtype
        )
        raw_feat = torch.cat([fg_vec, cues], dim=-1)  # [B, K, T, in_dim] FP32
        feat_valid = torch.where(valid_bkt.unsqueeze(-1), raw_feat, torch.zeros_like(raw_feat))
        feat_out = feat_valid.to(dtype=out_dtype)
        feat_cast = feat_valid.to(dtype=compute_dt)
        feat_sq_fin = torch.isfinite(feat_valid.square().sum(dim=-1))
        row_fin_bkt = (
            in_fin_bkt
            & torch.isfinite(feat_valid).all(dim=-1)
            & feat_sq_fin
            & torch.isfinite(feat_out).all(dim=-1)
            & torch.isfinite(feat_cast).all(dim=-1)
        )
        feat_in = torch.where(row_fin_bkt.unsqueeze(-1), feat_out, torch.zeros_like(feat_out)).reshape(BKT, self.in_dim).contiguous()

        h0 = self.norm(feat_in)
        h0_fin = torch.isfinite(h0).all(dim=-1) & torch.isfinite(h0.to(dtype=compute_dt)).all(dim=-1)
        h0_safe = torch.where(h0_fin.unsqueeze(-1), h0, torch.zeros_like(h0))
        h1_pre = self.fc1(h0_safe)
        h1_fin = h0_fin & torch.isfinite(h1_pre).all(dim=-1) & torch.isfinite(h1_pre.to(dtype=compute_dt)).all(dim=-1)
        h1 = F.gelu(torch.where(h1_fin.unsqueeze(-1), h1_pre, torch.zeros_like(h1_pre)))
        h2_pre = self.fc2(h1)
        h2_fin = h1_fin & torch.isfinite(h2_pre).all(dim=-1) & torch.isfinite(h2_pre.to(dtype=compute_dt)).all(dim=-1)
        h2 = F.gelu(torch.where(h2_fin.unsqueeze(-1), h2_pre, torch.zeros_like(h2_pre)))
        raw_iou = self.iou_head(h2).reshape(B, K, T).float()
        raw_occ = self.occ_head(h2).reshape(B, K, T).float()

        out_ok = (
            row_fin_bkt
            & h2_fin.reshape(B, K, T)
            & torch.isfinite(raw_iou)
            & torch.isfinite(raw_occ)
        )
        raw_iou_safe = torch.where(out_ok, raw_iou, torch.zeros_like(raw_iou))
        raw_occ_safe = torch.where(out_ok, raw_occ, torch.zeros_like(raw_occ))
        pred_iou_clean = torch.sigmoid(raw_iou_safe) * valid_bkt_f
        pred_occ_clean = torch.where(valid_bkt, raw_occ_safe, raw_occ_safe.new_full((), -10.0))
        nan_val = raw_iou.new_full((), float("nan"))
        pred_iou = torch.where(out_ok | (~valid_bkt), pred_iou_clean, nan_val)
        pred_occ = torch.where(out_ok | (~valid_bkt), pred_occ_clean, nan_val)

        # Compute write_scale from clean tensors BEFORE re-injecting NaN so masked clean-frame write_scale
        # reductions never poison `mem_qual_gate.grad` via `0 * NaN` on invalid frames!
        q_score_clean = (pred_iou_clean * torch.sigmoid(pred_occ_clean)).clamp(0.0, 1.0) * valid_bkt_f
        gate_raw = torch.tanh(self.mem_qual_gate.float())
        gate_st = torch.where(gate_raw >= 0.0, gate_raw, self.MEM_QUAL_GATE_LEAK * gate_raw)
        gate_s = gate_raw.clamp_min(0.0).detach() + (gate_st - gate_st.detach())
        gate_pos = gate_s.clamp_max(1.0)
        write_scale_clean = (1.0 - gate_pos * (1.0 - q_score_clean)).clamp_min(0.2)
        q_score = torch.where(out_ok | (~valid_bkt), q_score_clean, nan_val)
        write_scale = torch.where(out_ok | (~valid_bkt), write_scale_clean, nan_val)
        eff_thresh = (self.qual_write_thresh * gate_pos).detach()
        qual_ok = (q_score.detach() >= eff_thresh) & valid_bkt
        qual_logit = torch.logit(q_score.clamp(1e-4, 1.0 - 1e-4))

        if torch.is_grad_enabled():
            # Anchor mem_qual_gate into pred_iou / pred_occ so DDP never sees unused params even if write_scale isn't differentiated
            pred_iou = pred_iou + 0.0 * self.mem_qual_gate.float()
            pred_occ = pred_occ + 0.0 * self.mem_qual_gate.float()

        return {
            "pred_iou": pred_iou,
            "pred_occ": pred_occ,
            "q_score": q_score,
            "write_scale": write_scale,
            "qual_ok": qual_ok,
            "qual_logit": qual_logit,
        }


# ---------------------------------------------------------------------------
# 4. `S8-RecMem`: Flow-Warp + `S8Win2-Shift` + Pure-Triton `S8-GLM`
# ---------------------------------------------------------------------------


def s8_glm_scan_pytorch_ref(
    phi_q: torch.Tensor,      # [B, K, T, N8, H, D]
    phi_k: torch.Tensor,      # [B, K, T, N8, H, D]
    val: torch.Tensor,        # [B, K, T, N8, H, D]
    w_gate: torch.Tensor,     # [B, K, T]
    alpha: torch.Tensor,      # [H]
    valid_obj: torch.Tensor,  # [B, K] bool
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact pure-PyTorch FP32 reference for `second_opt::s8_glm_scan_fwd` (CPU fallback & parity oracle)."""
    B, K, T, N8, H, D = phi_q.shape
    pq = phi_q.float()
    pk = phi_k.float()
    v = val.float()
    wg = w_gate.float()
    al = alpha.float().view(1, 1, H, 1, 1)
    al_z = alpha.float().view(1, 1, H, 1)
    vf = valid_obj.to(dtype=torch.float32, device=phi_q.device).view(B, K, 1, 1, 1)
    vf_z = vf.squeeze(-1)  # [B, K, 1, 1]

    # t = 0: accumulate permanent anchor state M_0, Z_0
    pk0 = pk[:, :, 0].permute(0, 1, 3, 2, 4).contiguous()  # [B, K, H, N8, D]
    v0 = v[:, :, 0].permute(0, 1, 3, 2, 4).contiguous()    # [B, K, H, N8, D]
    M_0 = torch.matmul(pk0.transpose(-2, -1), v0) * vf     # [B, K, H, D, D]
    Z_0 = pk0.sum(dim=-2) * vf_z                           # [B, K, H, D]

    M_cur = M_0
    Z_cur = Z_0

    r_cur_list: list[torch.Tensor] = [torch.zeros((B, K, N8, H, D), device=phi_q.device, dtype=torch.float32)]
    r_anc_list: list[torch.Tensor] = [torch.zeros((B, K, N8, H, D), device=phi_q.device, dtype=torch.float32)]

    for t in range(1, T):
        pqt = pq[:, :, t].permute(0, 1, 3, 2, 4).contiguous()  # [B, K, H, N8, D]
        num_c = torch.matmul(pqt, M_cur)                       # [B, K, H, N8, D]
        den_c = (pqt * Z_cur.unsqueeze(-2)).sum(dim=-1, keepdim=True).clamp_min(1e-4)
        rc = (num_c / den_c) * vf                              # [B, K, H, N8, D]

        num_a = torch.matmul(pqt, M_0)
        den_a = (pqt * Z_0.unsqueeze(-2)).sum(dim=-1, keepdim=True).clamp_min(1e-4)
        ra = (num_a / den_a) * vf

        r_cur_list.append(rc.permute(0, 1, 3, 2, 4).contiguous())
        r_anc_list.append(ra.permute(0, 1, 3, 2, 4).contiguous())

        if t < T - 1:
            pkt = pk[:, :, t].permute(0, 1, 3, 2, 4).contiguous()
            vt = v[:, :, t].permute(0, 1, 3, 2, 4).contiguous()
            wt = wg[:, :, t].view(B, K, 1, 1, 1)
            wt_z = wg[:, :, t].view(B, K, 1, 1)
            M_cur = al * M_cur + wt * torch.matmul(pkt.transpose(-2, -1), vt)
            Z_cur = al_z * Z_cur + wt_z * pkt.sum(dim=-2)

    return torch.stack(r_cur_list, dim=2).to(dtype=phi_q.dtype), torch.stack(r_anc_list, dim=2).to(dtype=phi_q.dtype)


if _HAS_TRITON:

    @triton.jit
    def _s8_glm_scan_fwd_kernel(
        pq_ptr,        # [BKH, T, N8, D] fp16/bf16/fp32
        pk_ptr,        # [BKH, T, N8, D]
        v_ptr,         # [BKH, T, N8, D]
        w_gate_ptr,    # [B*K, T] fp32
        alpha_ptr,     # [H] fp32
        valid_ptr,     # [B*K] uint8
        r_cur_ptr,     # [BKH, T, N8, D] (out)
        r_anc_ptr,     # [BKH, T, N8, D] (out)
        m_traj_ptr,    # [BKH, T, D, D] fp32 (saved)
        z_traj_ptr,    # [BKH, T, D] fp32 (saved)
        H,
        T,
        N8,
        D_H: tl.constexpr,
        BLOCK_N: tl.constexpr,
        USE_BF16_DOT: tl.constexpr,
    ):
        bkh = tl.program_id(0).to(tl.int64)
        h_i64 = tl.full((), 0, tl.int64) + H
        t_i64 = tl.full((), 0, tl.int64) + T
        n_i64 = tl.full((), 0, tl.int64) + N8
        d_i64 = tl.full((), 0, tl.int64) + D_H

        bk = bkh // h_i64
        h_idx = bkh - bk * h_i64
        valid_f = tl.where(tl.load(valid_ptr + bk).to(tl.int32) != 0, 1.0, 0.0)
        al_h = tl.load(alpha_ptr + h_idx)

        offs_d = tl.arange(0, D_H)
        base_seq = bkh * t_i64 * n_i64 * d_i64
        m_seq_base = bkh * t_i64 * d_i64 * d_i64
        z_seq_base = bkh * t_i64 * d_i64

        # --- t = 0: accumulate permanent anchor M_0 [D_H, D_H] & Z_0 [D_H] ---
        M0 = tl.zeros((D_H, D_H), dtype=tl.float32)
        Z0 = tl.zeros((D_H,), dtype=tl.float32)

        for n0 in range(0, N8, BLOCK_N):
            offs_n = n0 + tl.arange(0, BLOCK_N)
            mask_n = offs_n < N8
            tile_off = offs_n.to(tl.int64)[:, None] * d_i64 + offs_d[None, :]
            pk0 = tl.load(pk_ptr + base_seq + tile_off, mask=mask_n[:, None], other=0.0).to(tl.float32)
            v0 = tl.load(v_ptr + base_seq + tile_off, mask=mask_n[:, None], other=0.0).to(tl.float32)
            if USE_BF16_DOT:
                M0 += tl.dot(tl.trans(pk0.to(tl.bfloat16)), v0.to(tl.bfloat16))
            else:
                M0 += tl.dot(tl.trans(pk0), v0, input_precision="ieee")
            Z0 += tl.sum(pk0, axis=0)

            zeros_tile = tl.zeros((BLOCK_N, D_H), dtype=tl.float32)
            tl.store(r_cur_ptr + base_seq + tile_off, zeros_tile, mask=mask_n[:, None])
            tl.store(r_anc_ptr + base_seq + tile_off, zeros_tile, mask=mask_n[:, None])

        M0 = M0 * valid_f
        Z0 = Z0 * valid_f
        M_cur = M0
        Z_cur = Z0

        # Save M_0, Z_0 at slot 0
        m_off_dd = offs_d[:, None] * d_i64 + offs_d[None, :]
        tl.store(m_traj_ptr + m_seq_base + m_off_dd, M0)
        tl.store(z_traj_ptr + z_seq_base + offs_d, Z0)

        # --- t = 1..T-1: Causal Dual Readout + Quality-Gated Update in 1 pass over N8 ---
        for t in range(1, T):
            t_idx = tl.full((), 0, tl.int64) + t
            t_base = base_seq + t_idx * n_i64 * d_i64

            tl.store(m_traj_ptr + m_seq_base + t_idx * d_i64 * d_i64 + m_off_dd, M_cur)
            tl.store(z_traj_ptr + z_seq_base + t_idx * d_i64 + offs_d, Z_cur)

            dM = tl.zeros((D_H, D_H), dtype=tl.float32)
            dZ = tl.zeros((D_H,), dtype=tl.float32)

            for n0 in range(0, N8, BLOCK_N):
                offs_n = n0 + tl.arange(0, BLOCK_N)
                mask_n = offs_n < N8
                tile_off = offs_n.to(tl.int64)[:, None] * d_i64 + offs_d[None, :]

                pqt = tl.load(pq_ptr + t_base + tile_off, mask=mask_n[:, None], other=0.0).to(tl.float32)
                if USE_BF16_DOT:
                    pqt_bf = pqt.to(tl.bfloat16)
                    num_c = tl.dot(pqt_bf, M_cur.to(tl.bfloat16))
                    num_a = tl.dot(pqt_bf, M0.to(tl.bfloat16))
                else:
                    num_c = tl.dot(pqt, M_cur, input_precision="ieee")
                    num_a = tl.dot(pqt, M0, input_precision="ieee")
                den_c = tl.maximum(tl.sum(pqt * Z_cur[None, :], axis=1), 1e-4)
                rc = (num_c / den_c[:, None]) * valid_f
                den_a = tl.maximum(tl.sum(pqt * Z0[None, :], axis=1), 1e-4)
                ra = (num_a / den_a[:, None]) * valid_f

                tl.store(r_cur_ptr + t_base + tile_off, rc, mask=mask_n[:, None])
                tl.store(r_anc_ptr + t_base + tile_off, ra, mask=mask_n[:, None])

                if t < T - 1:
                    pkt = tl.load(pk_ptr + t_base + tile_off, mask=mask_n[:, None], other=0.0).to(tl.float32)
                    vt = tl.load(v_ptr + t_base + tile_off, mask=mask_n[:, None], other=0.0).to(tl.float32)
                    if USE_BF16_DOT:
                        dM += tl.dot(tl.trans(pkt.to(tl.bfloat16)), vt.to(tl.bfloat16))
                    else:
                        dM += tl.dot(tl.trans(pkt), vt, input_precision="ieee")
                    dZ += tl.sum(pkt, axis=0)

            if t < T - 1:
                wt = tl.load(w_gate_ptr + bk * t_i64 + t_idx)
                M_cur = al_h * M_cur + wt * dM
                Z_cur = al_h * Z_cur + wt * dZ

    @triton.jit
    def _s8_glm_scan_bwd_kernel(
        drc_ptr,          # [BKH, T, N8, D]
        dra_ptr,          # [BKH, T, N8, D]
        pq_ptr,           # [BKH, T, N8, D]
        pk_ptr,           # [BKH, T, N8, D]
        v_ptr,            # [BKH, T, N8, D]
        w_gate_ptr,       # [B*K, T] fp32
        alpha_ptr,        # [H] fp32
        valid_ptr,        # [B*K] uint8
        m_traj_ptr,       # [BKH, T, D, D] fp32
        z_traj_ptr,       # [BKH, T, D] fp32
        dpq_ptr,          # [BKH, T, N8, D] (out)
        dpk_ptr,          # [BKH, T, N8, D] (out)
        dv_ptr,           # [BKH, T, N8, D] (out)
        dw_gate_bkh_ptr,  # [BKH, T] fp32 (out, zero atomics!)
        dalpha_bkh_ptr,   # [BKH] fp32 (out, zero atomics!)
        H,
        T,
        N8,
        D_H: tl.constexpr,
        BLOCK_N: tl.constexpr,
        USE_BF16_DOT: tl.constexpr,
    ):
        bkh = tl.program_id(0).to(tl.int64)
        h_i64 = tl.full((), 0, tl.int64) + H
        t_i64 = tl.full((), 0, tl.int64) + T
        n_i64 = tl.full((), 0, tl.int64) + N8
        d_i64 = tl.full((), 0, tl.int64) + D_H

        bk = bkh // h_i64
        h_idx = bkh - bk * h_i64
        valid_f = tl.where(tl.load(valid_ptr + bk).to(tl.int32) != 0, 1.0, 0.0)
        al_h = tl.load(alpha_ptr + h_idx)

        offs_d = tl.arange(0, D_H)
        base_seq = bkh * t_i64 * n_i64 * d_i64
        m_seq_base = bkh * t_i64 * d_i64 * d_i64
        z_seq_base = bkh * t_i64 * d_i64
        m_off_dd = offs_d[:, None] * d_i64 + offs_d[None, :]

        M0 = tl.load(m_traj_ptr + m_seq_base + m_off_dd)
        Z0 = tl.load(z_traj_ptr + z_seq_base + offs_d)

        dM_cur = tl.zeros((D_H, D_H), dtype=tl.float32)
        dZ_cur = tl.zeros((D_H,), dtype=tl.float32)
        dM0 = tl.zeros((D_H, D_H), dtype=tl.float32)
        dZ0 = tl.zeros((D_H,), dtype=tl.float32)
        d_alpha = tl.zeros((), dtype=tl.float32)

        # --- Reverse scan t = T-1 .. 1 (split Write-grad & Read-grad subpasses -> 0 register spills!) ---
        for rev_i in range(0, T - 1):
            t = (T - 1) - rev_i
            t_idx = tl.full((), 0, tl.int64) + t
            t_base = base_seq + t_idx * n_i64 * d_i64

            # Subpass A: State-write backward (t < T - 1) — only dM_w & dZ_w live!
            if t < T - 1:
                M_cur_w = tl.load(m_traj_ptr + m_seq_base + t_idx * d_i64 * d_i64 + m_off_dd)
                Z_cur_w = tl.load(z_traj_ptr + z_seq_base + t_idx * d_i64 + offs_d)
                d_alpha += tl.sum(dM_cur * M_cur_w) + tl.sum(dZ_cur * Z_cur_w)
                dM_w = dM_cur
                dZ_w = dZ_cur
                dM_cur = al_h * dM_cur
                dZ_cur = al_h * dZ_cur
                wt = tl.load(w_gate_ptr + bk * t_i64 + t_idx)

                d_wt_acc = tl.zeros((), dtype=tl.float32)
                for n0 in range(0, N8, BLOCK_N):
                    offs_n = n0 + tl.arange(0, BLOCK_N)
                    mask_n = offs_n < N8
                    tile_off = offs_n.to(tl.int64)[:, None] * d_i64 + offs_d[None, :]
                    pkt = tl.load(pk_ptr + t_base + tile_off, mask=mask_n[:, None], other=0.0).to(tl.float32)
                    vt = tl.load(v_ptr + t_base + tile_off, mask=mask_n[:, None], other=0.0).to(tl.float32)
                    if USE_BF16_DOT:
                        dM_w_bf = dM_w.to(tl.bfloat16)
                        v_dmT = tl.dot(vt.to(tl.bfloat16), tl.trans(dM_w_bf))
                        dv = wt * tl.dot(pkt.to(tl.bfloat16), dM_w_bf)
                    else:
                        v_dmT = tl.dot(vt, tl.trans(dM_w), input_precision="ieee")
                        dv = wt * tl.dot(pkt, dM_w, input_precision="ieee")
                    dpk = wt * (v_dmT + dZ_w[None, :])
                    d_wt_acc += tl.sum(tl.where(mask_n[:, None], pkt * (v_dmT + dZ_w[None, :]), 0.0))
                    tl.store(dpk_ptr + t_base + tile_off, dpk, mask=mask_n[:, None])
                    tl.store(dv_ptr + t_base + tile_off, dv, mask=mask_n[:, None])
                tl.store(dw_gate_bkh_ptr + bkh * t_i64 + t_idx, d_wt_acc)
            else:
                for n0 in range(0, N8, BLOCK_N):
                    offs_n = n0 + tl.arange(0, BLOCK_N)
                    mask_n = offs_n < N8
                    tile_off = offs_n.to(tl.int64)[:, None] * d_i64 + offs_d[None, :]
                    zeros_tile = tl.zeros((BLOCK_N, D_H), dtype=tl.float32)
                    tl.store(dpk_ptr + t_base + tile_off, zeros_tile, mask=mask_n[:, None])
                    tl.store(dv_ptr + t_base + tile_off, zeros_tile, mask=mask_n[:, None])
                tl.store(dw_gate_bkh_ptr + bkh * t_i64 + t_idx, 0.0)

            # Subpass B: Readout backward (current + anchor) — dM_w & dZ_w already dead!
            M_cur = tl.load(m_traj_ptr + m_seq_base + t_idx * d_i64 * d_i64 + m_off_dd)
            Z_cur = tl.load(z_traj_ptr + z_seq_base + t_idx * d_i64 + offs_d)
            for n0 in range(0, N8, BLOCK_N):
                offs_n = n0 + tl.arange(0, BLOCK_N)
                mask_n = offs_n < N8
                tile_off = offs_n.to(tl.int64)[:, None] * d_i64 + offs_d[None, :]

                pqt = tl.load(pq_ptr + t_base + tile_off, mask=mask_n[:, None], other=0.0).to(tl.float32)
                drc = tl.load(drc_ptr + t_base + tile_off, mask=mask_n[:, None], other=0.0).to(tl.float32) * valid_f
                raw_dc = tl.sum(pqt * Z_cur[None, :], axis=1)
                inv_dc = 1.0 / tl.maximum(raw_dc, 1e-4)
                drc_s = drc * inv_dc[:, None]
                if USE_BF16_DOT:
                    pqt_bf = pqt.to(tl.bfloat16)
                    M_cur_bf = M_cur.to(tl.bfloat16)
                    drc_s_bf = drc_s.to(tl.bfloat16)
                    rc_val = tl.dot(pqt_bf, M_cur_bf) * inv_dc[:, None]
                    dM_cur += tl.dot(tl.trans(pqt_bf), drc_s_bf)
                    d_dc = tl.where(mask_n & (raw_dc > 1e-4), -tl.sum(drc_s * rc_val, axis=1), 0.0)
                    dZ_cur += tl.sum(d_dc[:, None] * pqt, axis=0)
                    dpq = tl.dot(drc_s_bf, tl.trans(M_cur_bf)) + d_dc[:, None] * Z_cur[None, :]
                else:
                    rc_val = tl.dot(pqt, M_cur, input_precision="ieee") * inv_dc[:, None]
                    dM_cur += tl.dot(tl.trans(pqt), drc_s, input_precision="ieee")
                    d_dc = tl.where(mask_n & (raw_dc > 1e-4), -tl.sum(drc_s * rc_val, axis=1), 0.0)
                    dZ_cur += tl.sum(d_dc[:, None] * pqt, axis=0)
                    dpq = tl.dot(drc_s, tl.trans(M_cur), input_precision="ieee") + d_dc[:, None] * Z_cur[None, :]

                dra = tl.load(dra_ptr + t_base + tile_off, mask=mask_n[:, None], other=0.0).to(tl.float32) * valid_f
                raw_da = tl.sum(pqt * Z0[None, :], axis=1)
                inv_da = 1.0 / tl.maximum(raw_da, 1e-4)
                dra_s = dra * inv_da[:, None]
                if USE_BF16_DOT:
                    pqt_bf = pqt.to(tl.bfloat16)
                    M0_bf = M0.to(tl.bfloat16)
                    dra_s_bf = dra_s.to(tl.bfloat16)
                    ra_val = tl.dot(pqt_bf, M0_bf) * inv_da[:, None]
                    dM0 += tl.dot(tl.trans(pqt_bf), dra_s_bf)
                    d_da = tl.where(mask_n & (raw_da > 1e-4), -tl.sum(dra_s * ra_val, axis=1), 0.0)
                    dZ0 += tl.sum(d_da[:, None] * pqt, axis=0)
                    dpq += tl.dot(dra_s_bf, tl.trans(M0_bf)) + d_da[:, None] * Z0[None, :]
                else:
                    ra_val = tl.dot(pqt, M0, input_precision="ieee") * inv_da[:, None]
                    dM0 += tl.dot(tl.trans(pqt), dra_s, input_precision="ieee")
                    d_da = tl.where(mask_n & (raw_da > 1e-4), -tl.sum(dra_s * ra_val, axis=1), 0.0)
                    dZ0 += tl.sum(d_da[:, None] * pqt, axis=0)
                    dpq += tl.dot(dra_s, tl.trans(M0), input_precision="ieee") + d_da[:, None] * Z0[None, :]

                tl.store(dpq_ptr + t_base + tile_off, dpq, mask=mask_n[:, None])

        # --- t = 0: accumulate into pk[0], v[0] ---
        dM0_tot = (dM0 + dM_cur) * valid_f
        dZ0_tot = (dZ0 + dZ_cur) * valid_f
        for n0 in range(0, N8, BLOCK_N):
            offs_n = n0 + tl.arange(0, BLOCK_N)
            mask_n = offs_n < N8
            tile_off = offs_n.to(tl.int64)[:, None] * d_i64 + offs_d[None, :]
            pk0 = tl.load(pk_ptr + base_seq + tile_off, mask=mask_n[:, None], other=0.0).to(tl.float32)
            v0 = tl.load(v_ptr + base_seq + tile_off, mask=mask_n[:, None], other=0.0).to(tl.float32)
            if USE_BF16_DOT:
                dM0_bf = dM0_tot.to(tl.bfloat16)
                dpk0 = tl.dot(v0.to(tl.bfloat16), tl.trans(dM0_bf)) + dZ0_tot[None, :]
                dv0 = tl.dot(pk0.to(tl.bfloat16), dM0_bf)
            else:
                dpk0 = tl.dot(v0, tl.trans(dM0_tot), input_precision="ieee") + dZ0_tot[None, :]
                dv0 = tl.dot(pk0, dM0_tot, input_precision="ieee")
            tl.store(dpq_ptr + base_seq + tile_off, tl.zeros((BLOCK_N, D_H), dtype=tl.float32), mask=mask_n[:, None])
            tl.store(dpk_ptr + base_seq + tile_off, dpk0, mask=mask_n[:, None])
            tl.store(dv_ptr + base_seq + tile_off, dv0, mask=mask_n[:, None])

        tl.store(dw_gate_bkh_ptr + bkh * t_i64 + 0, 0.0)
        tl.store(dalpha_bkh_ptr + bkh, d_alpha)


def _use_triton_s8_glm(phi_q: torch.Tensor) -> bool:
    if not _HAS_TRITON or not phi_q.is_cuda or phi_q.numel() == 0:
        return False
    d_h = int(phi_q.shape[-1])
    return d_h in (16, 32)


@torch.library.custom_op("second_opt::s8_glm_scan_fwd", mutates_args=())
def _s8_glm_scan_fwd_op(
    phi_q: torch.Tensor,
    phi_k: torch.Tensor,
    val: torch.Tensor,
    w_gate: torch.Tensor,
    alpha: torch.Tensor,
    valid_obj: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    B, K, T, N8, H, D = phi_q.shape
    dev = phi_q.device

    if not _use_triton_s8_glm(phi_q):
        rc, ra = s8_glm_scan_pytorch_ref(phi_q, phi_k, val, w_gate, alpha, valid_obj)
        return (
            rc,
            ra,
            torch.zeros((1,), device=dev, dtype=torch.float32),
            torch.zeros((1,), device=dev, dtype=torch.float32),
        )

    BKH = B * K * H
    # Permute [B, K, T, N8, H, D] -> [B*K*H, T, N8, D] contiguous for 100% coalesced N8 tiles
    pq_c = phi_q.permute(0, 1, 4, 2, 3, 5).reshape(BKH, T, N8, D).contiguous()
    pk_c = phi_k.to(dtype=pq_c.dtype).permute(0, 1, 4, 2, 3, 5).reshape(BKH, T, N8, D).contiguous()
    v_c = val.to(dtype=pq_c.dtype).permute(0, 1, 4, 2, 3, 5).reshape(BKH, T, N8, D).contiguous()
    wg_c = w_gate.float().reshape(B * K, T).contiguous()
    al_c = alpha.float().reshape(H).contiguous()
    val_u8 = valid_obj.to(device=dev, dtype=torch.uint8).reshape(B * K).contiguous()

    rc_bkh = torch.empty((BKH, T, N8, D), device=dev, dtype=pq_c.dtype)
    ra_bkh = torch.empty((BKH, T, N8, D), device=dev, dtype=pq_c.dtype)
    m_traj = torch.empty((BKH, T, D, D), device=dev, dtype=torch.float32)
    z_traj = torch.empty((BKH, T, D), device=dev, dtype=torch.float32)

    block_n = 64 if D == 16 else 32
    use_bf16_dot = pq_c.dtype == torch.bfloat16
    ck = _s8_glm_scan_fwd_kernel[(BKH,)](
        pq_c,
        pk_c,
        v_c,
        wg_c,
        al_c,
        val_u8,
        rc_bkh,
        ra_bkh,
        m_traj,
        z_traj,
        H,
        T,
        N8,
        D_H=D,
        BLOCK_N=block_n,
        USE_BF16_DOT=use_bf16_dot,
        num_warps=4,
        num_stages=1,
    )
    _record_compiled_kernel(f"s8_glm_scan_fwd_d{D}_bn{block_n}_bf{int(use_bf16_dot)}", ck)

    rc = rc_bkh.reshape(B, K, H, T, N8, D).permute(0, 1, 3, 4, 2, 5).contiguous()
    ra = ra_bkh.reshape(B, K, H, T, N8, D).permute(0, 1, 3, 4, 2, 5).contiguous()
    return rc, ra, m_traj, z_traj


@torch.library.custom_op("second_opt::s8_glm_scan_bwd", mutates_args=())
def _s8_glm_scan_bwd_op(
    dr_cur: torch.Tensor,
    dr_anc: torch.Tensor,
    phi_q: torch.Tensor,
    phi_k: torch.Tensor,
    val: torch.Tensor,
    w_gate: torch.Tensor,
    alpha: torch.Tensor,
    valid_obj: torch.Tensor,
    m_traj: torch.Tensor,
    z_traj: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if not _use_triton_s8_glm(phi_q):
        with torch.enable_grad():
            pq_ = phi_q.detach().float().requires_grad_(True)
            pk_ = phi_k.detach().float().requires_grad_(True)
            v_ = val.detach().float().requires_grad_(True)
            wg_ = w_gate.detach().float().requires_grad_(True)
            al_ = alpha.detach().float().requires_grad_(True)
            rc, ra = s8_glm_scan_pytorch_ref(pq_, pk_, v_, wg_, al_, valid_obj)
            gs = torch.autograd.grad(
                (rc, ra), (pq_, pk_, v_, wg_, al_), (dr_cur.float(), dr_anc.float()), allow_unused=True
            )
            return tuple(
                (g if g is not None else torch.zeros_like(t)).to(dtype=orig.dtype)
                for g, t, orig in zip(gs, (pq_, pk_, v_, wg_, al_), (phi_q, phi_k, val, w_gate, alpha))
            )  # type: ignore[return-value]

    B, K, T, N8, H, D = phi_q.shape
    BKH = B * K * H
    dev = phi_q.device

    pq_c = phi_q.permute(0, 1, 4, 2, 3, 5).reshape(BKH, T, N8, D).contiguous()
    pk_c = phi_k.to(dtype=pq_c.dtype).permute(0, 1, 4, 2, 3, 5).reshape(BKH, T, N8, D).contiguous()
    v_c = val.to(dtype=pq_c.dtype).permute(0, 1, 4, 2, 3, 5).reshape(BKH, T, N8, D).contiguous()
    drc_c = dr_cur.to(dtype=pq_c.dtype).permute(0, 1, 4, 2, 3, 5).reshape(BKH, T, N8, D).contiguous()
    dra_c = dr_anc.to(dtype=pq_c.dtype).permute(0, 1, 4, 2, 3, 5).reshape(BKH, T, N8, D).contiguous()
    wg_c = w_gate.float().reshape(B * K, T).contiguous()
    al_c = alpha.float().reshape(H).contiguous()
    val_u8 = valid_obj.to(device=dev, dtype=torch.uint8).reshape(B * K).contiguous()

    dpq_bkh = torch.empty((BKH, T, N8, D), device=dev, dtype=pq_c.dtype)
    dpk_bkh = torch.empty((BKH, T, N8, D), device=dev, dtype=pq_c.dtype)
    dv_bkh = torch.empty((BKH, T, N8, D), device=dev, dtype=pq_c.dtype)
    dw_gate_bkh = torch.empty((BKH, T), device=dev, dtype=torch.float32)
    dalpha_bkh = torch.empty((BKH,), device=dev, dtype=torch.float32)

    use_bf16_dot = pq_c.dtype == torch.bfloat16
    block_n = 64 if (D == 16 and use_bf16_dot) else (32 if D == 16 else 16)
    ck = _s8_glm_scan_bwd_kernel[(BKH,)](
        drc_c,
        dra_c,
        pq_c,
        pk_c,
        v_c,
        wg_c,
        al_c,
        val_u8,
        m_traj.contiguous(),
        z_traj.contiguous(),
        dpq_bkh,
        dpk_bkh,
        dv_bkh,
        dw_gate_bkh,
        dalpha_bkh,
        H,
        T,
        N8,
        D_H=D,
        BLOCK_N=block_n,
        USE_BF16_DOT=use_bf16_dot,
        num_warps=4,
        num_stages=1,
    )
    _record_compiled_kernel(f"s8_glm_scan_bwd_d{D}_bn{block_n}_bf{int(use_bf16_dot)}", ck)

    dpq = dpq_bkh.reshape(B, K, H, T, N8, D).permute(0, 1, 3, 4, 2, 5).contiguous().to(dtype=phi_q.dtype)
    dpk = dpk_bkh.reshape(B, K, H, T, N8, D).permute(0, 1, 3, 4, 2, 5).contiguous().to(dtype=phi_k.dtype)
    dv = dv_bkh.reshape(B, K, H, T, N8, D).permute(0, 1, 3, 4, 2, 5).contiguous().to(dtype=val.dtype)
    dw_gate = dw_gate_bkh.reshape(B, K, H, T).sum(dim=2).to(dtype=w_gate.dtype)
    dalpha = dalpha_bkh.reshape(B * K, H).sum(dim=0).to(dtype=alpha.dtype)
    return dpq, dpk, dv, dw_gate, dalpha


def _s8_glm_scan_fwd_fake(
    phi_q: torch.Tensor,
    phi_k: torch.Tensor,
    val: torch.Tensor,
    w_gate: torch.Tensor,
    alpha: torch.Tensor,
    valid_obj: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    B, K, T, N8, H, D = phi_q.shape
    BKH = B * K * H
    return (
        phi_q.new_empty((B, K, T, N8, H, D)),
        phi_q.new_empty((B, K, T, N8, H, D)),
        phi_q.new_empty((BKH, T, D, D), dtype=torch.float32),
        phi_q.new_empty((BKH, T, D), dtype=torch.float32),
    )


def _s8_glm_scan_bwd_fake(
    dr_cur: torch.Tensor,
    dr_anc: torch.Tensor,
    phi_q: torch.Tensor,
    phi_k: torch.Tensor,
    val: torch.Tensor,
    w_gate: torch.Tensor,
    alpha: torch.Tensor,
    valid_obj: torch.Tensor,
    m_traj: torch.Tensor,
    z_traj: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        phi_q.new_empty(phi_q.shape),
        phi_k.new_empty(phi_k.shape),
        val.new_empty(val.shape),
        w_gate.new_empty(w_gate.shape),
        alpha.new_empty(alpha.shape),
    )


def _s8_glm_scan_setup_context(ctx: Any, inputs: tuple[Any, ...], output: tuple[torch.Tensor, ...]) -> None:
    phi_q, phi_k, val, w_gate, alpha, valid_obj = inputs
    _rc, _ra, m_traj, z_traj = output
    ctx.save_for_backward(phi_q, phi_k, val, w_gate, alpha, valid_obj, m_traj, z_traj)


def _s8_glm_scan_autograd_bwd(
    ctx: Any,
    dr_cur: torch.Tensor | None,
    dr_anc: torch.Tensor | None,
    _dm: torch.Tensor | None = None,
    _dz: torch.Tensor | None = None,
) -> tuple[Any, ...]:
    if dr_cur is None and dr_anc is None:
        return None, None, None, None, None, None
    phi_q, phi_k, val, w_gate, alpha, valid_obj, m_traj, z_traj = ctx.saved_tensors
    if dr_cur is None:
        dr_cur = torch.zeros_like(phi_q)
    if dr_anc is None:
        dr_anc = torch.zeros_like(phi_q)
    if not _use_triton_s8_glm(phi_q):
        with torch.enable_grad():
            pq_ = phi_q.detach().float().requires_grad_(True)
            pk_ = phi_k.detach().float().requires_grad_(True)
            v_ = val.detach().float().requires_grad_(True)
            wg_ = w_gate.detach().float().requires_grad_(True)
            al_ = alpha.detach().float().requires_grad_(True)
            rc, ra = s8_glm_scan_pytorch_ref(pq_, pk_, v_, wg_, al_, valid_obj)
            gs = torch.autograd.grad(
                (rc, ra), (pq_, pk_, v_, wg_, al_), (dr_cur.float(), dr_anc.float()), allow_unused=True
            )
            dpq, dpk, dv, dwg, dal = (
                (g if g is not None else torch.zeros_like(t)).to(dtype=orig.dtype)
                for g, t, orig in zip(gs, (pq_, pk_, v_, wg_, al_), (phi_q, phi_k, val, w_gate, alpha))
            )
        return dpq, dpk, dv, dwg, dal, None
    dpq, dpk, dv, dwg, dal = torch.ops.second_opt.s8_glm_scan_bwd(
        dr_cur, dr_anc, phi_q, phi_k, val, w_gate, alpha, valid_obj, m_traj, z_traj
    )
    return dpq, dpk, dv, dwg, dal, None


def _s8_glm_scan_autocast(
    phi_q: torch.Tensor,
    phi_k: torch.Tensor,
    val: torch.Tensor,
    w_gate: torch.Tensor,
    alpha: torch.Tensor,
    valid_obj: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    dt = torch.get_autocast_dtype("cuda") if phi_q.is_cuda else phi_q.dtype
    if phi_q.dtype == torch.float64:
        dt = torch.float64
    with torch.amp.autocast("cuda", enabled=False):
        return torch.ops.second_opt.s8_glm_scan_fwd(
            phi_q.to(dt), phi_k.to(dt), val.to(dt), w_gate.float(), alpha.float(), valid_obj
        )


_s8_glm_scan_fwd_op.register_fake(_s8_glm_scan_fwd_fake)
_s8_glm_scan_fwd_op.register_autograd(_s8_glm_scan_autograd_bwd, setup_context=_s8_glm_scan_setup_context)
_SECOND_OPT_HIER_AUTOCAST_LIB.impl("s8_glm_scan_fwd", _s8_glm_scan_autocast, "AutocastCUDA")
_s8_glm_scan_bwd_op.register_fake(_s8_glm_scan_bwd_fake)


def triton_s8_glm_scan(
    phi_q: torch.Tensor,
    phi_k: torch.Tensor,
    val: torch.Tensor,
    w_gate: torch.Tensor,
    alpha: torch.Tensor,
    valid_obj: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run `LiVOS`-style `O(1)` causal `S8-GLM` scan (`second_opt::s8_glm_scan_fwd`) with CPU fallback."""
    rc, ra, _, _ = torch.ops.second_opt.s8_glm_scan_fwd(phi_q, phi_k, val, w_gate, alpha, valid_obj)
    return rc, ra


class S8RecMemBlock(nn.Module):
    """Gen 10A Hierarchical `s=8` (`64x64`) Dual-Scale Recurrent Memory Block.

    Combines:
      - Primitive A: `O(HW)` `s16->s8` `F.grid_sample` flow-warped mask & confidence prior (`s8_warp_gamma=0`)
      - Primitive B: Regular `8x8` + half-shifted `roll(-4, -4)` `8x8` temporal window SDPA (`s8_shift_gamma=0`)
      - Primitive C: `LiVOS`-style `O(1)` `S8-GLM` via pure-Triton `second_opt::s8_glm_scan_fwd/bwd`
        (`s8_glm_gamma=0`, `s8_glm_alpha_logit=-1.5`).
    """

    def __init__(
        self,
        dec_dim: int = 256,
        c_f4: int = 128,
        win_dim: int = 128,
        shift_dim: int = 96,
        glm_heads: int = 4,
        glm_head_dim: int = 16,
        norm_type: str = "gn",
    ) -> None:
        super().__init__()
        if str(norm_type).strip().lower() not in ("gn", "groupnorm", "group_norm"):
            raise ValueError(f"S8RecMemBlock strictly requires original nn.GroupNorm (got norm_type={norm_type!r})")
        self.dec_dim = int(dec_dim)
        self.c_f4 = int(c_f4)
        self.win_dim = int(win_dim)
        self.shift_dim = int(shift_dim)
        self.win_size: int = 8
        self.glm_heads = int(glm_heads)
        self.glm_head_dim = int(glm_head_dim)
        self.glm_dim = self.glm_heads * self.glm_head_dim
        if self.glm_head_dim < 4:
            raise ValueError(f"glm_head_dim={glm_head_dim} must be >= 4 to pack [m, 1-m, other, v_ctx]")

        self.win_heads = max(1, self.win_dim // 32)
        self.win_head_dim = self.win_dim // self.win_heads
        self.shift_heads = max(1, self.shift_dim // 32)
        self.shift_head_dim = self.shift_dim // self.shift_heads

        # Shared s=4 -> s=8 + per-object f8 stem (strictly original nn.GroupNorm!)
        self.proj_f8 = nn.Conv2d(self.dec_dim, self.win_dim, kernel_size=1, bias=False)
        self.proj_s4 = nn.Conv2d(self.c_f4, self.win_dim, kernel_size=3, stride=2, padding=1, bias=False)
        self.fuse_norm = nn.GroupNorm(_gn_groups(self.win_dim), self.win_dim)
        self.fuse_act = nn.GELU()

        self.coarse_s8_head = nn.Conv2d(self.win_dim, 1, kernel_size=1, bias=True)
        self.mask_fuse = nn.Conv2d(3, self.win_dim, kernel_size=1, bias=False)

        # Primitive A: flow-warp prior projection (zero-init gate)
        self.warp_proj = nn.Conv2d(2, self.dec_dim, kernel_size=1, bias=False)
        self.s8_warp_gamma = nn.Parameter(torch.tensor(0.0))

        # Primitive B Layer 1: Regular 8x8 temporal window SDPA (zero-init out_proj)
        self.win_attn_norm = _TokenRMSNorm(self.win_dim)
        self.win_qkv = nn.Linear(self.win_dim, 3 * self.win_dim, bias=False)
        self.win_q_norm = _TokenRMSNorm(self.win_head_dim)
        self.win_k_norm = _TokenRMSNorm(self.win_head_dim)
        self.win_out_proj = nn.Linear(self.win_dim, self.dec_dim, bias=False)
        nn.init.zeros_(self.win_out_proj.weight)

        # Primitive B Layer 2: Half-shifted roll(-4, -4) 8x8 temporal window SDPA (zero-init gate)
        self.shift_in_proj = nn.Conv2d(self.win_dim, self.shift_dim, kernel_size=1, bias=False)
        self.shift_attn_norm = _TokenRMSNorm(self.shift_dim)
        self.shift_qkv = nn.Linear(self.shift_dim, 3 * self.shift_dim, bias=False)
        self.shift_q_norm = _TokenRMSNorm(self.shift_head_dim)
        self.shift_k_norm = _TokenRMSNorm(self.shift_head_dim)
        self.shift_out_proj = nn.Linear(self.shift_dim, self.dec_dim, bias=False)
        self.s8_shift_gamma = nn.Parameter(torch.tensor(0.0))

        # Primitive C: LiVOS-style O(1) S8-GLM projections + decay + zero-init gate
        self.glm_wk = nn.Conv2d(self.dec_dim, self.glm_dim, kernel_size=1, bias=False)
        self.glm_wq = nn.Conv2d(self.dec_dim, self.glm_dim, kernel_size=1, bias=False)
        self.glm_v_ctx = nn.Conv2d(self.win_dim, self.glm_heads * (self.glm_head_dim - 3), kernel_size=1, bias=False)
        self.glm_out_proj = nn.Conv2d(2 * self.glm_dim, self.dec_dim, kernel_size=1, bias=False)
        self.s8_glm_alpha_logit = nn.Parameter(torch.full((self.glm_heads,), -1.5))
        self.s8_glm_gamma = nn.Parameter(torch.tensor(0.0))

        self._retag_no_wd_params()

    def _retag_no_wd_params(self) -> None:
        for mod in (
            self.win_attn_norm,
            self.win_q_norm,
            self.win_k_norm,
            self.shift_attn_norm,
            self.shift_q_norm,
            self.shift_k_norm,
        ):
            mod._retag_no_wd_params()
        for p in (
            self.s8_warp_gamma,
            self.s8_shift_gamma,
            self.s8_glm_gamma,
            self.s8_glm_alpha_logit,
        ):
            _tag_param(p, no_wd=True, no_muon=True)

    def _apply(self, fn: Any, recurse: bool = True) -> "S8RecMemBlock":
        res = super()._apply(fn, recurse=recurse)
        self._retag_no_wd_params()
        return res

    @staticmethod
    def _window_temporal_sdpa(
        feat_bktchw: torch.Tensor,  # [B*K, T, C, H8, W8]
        attn_norm: _TokenRMSNorm,
        qkv_lin: nn.Linear,
        q_norm: _TokenRMSNorm,
        k_norm: _TokenRMSNorm,
        out_lin: nn.Linear,
        n_heads: int,
        head_dim: int,
        dec_dim: int,
        ws: int = 8,
        shift: int = 0,
    ) -> torch.Tensor:
        BK, T, C, H8, W8 = feat_bktchw.shape
        comp_dt = feat_bktchw.dtype
        x = feat_bktchw
        if shift != 0:
            x = torch.roll(x, shifts=(-shift, -shift), dims=(-2, -1))
        pad_h = (ws - (H8 % ws)) % ws
        pad_w = (ws - (W8 % ws)) % ws
        if pad_h > 0 or pad_w > 0:
            x = F.pad(x.reshape(BK * T, C, H8, W8), (0, pad_w, 0, pad_h)).reshape(BK, T, C, H8 + pad_h, W8 + pad_w)
        Hp_w, Wp_w = H8 + pad_h, W8 + pad_w
        nH, nW = Hp_w // ws, Wp_w // ws

        tok = (
            x.view(BK, T, C, nH, ws, nW, ws)
            .permute(0, 3, 5, 1, 4, 6, 2)
            .reshape(BK * nH * nW, T * ws * ws, C)
        )
        tok_n = attn_norm(tok)
        qkv = qkv_lin(tok_n).view(BK * nH * nW, T * ws * ws, 3, n_heads, head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q_norm(q).to(dtype=comp_dt).transpose(1, 2).contiguous()
        k = k_norm(k).to(dtype=comp_dt).transpose(1, 2).contiguous()
        v = v.to(dtype=comp_dt).transpose(1, 2).contiguous()
        attn_out = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(BK * nH * nW, T * ws * ws, C)
        delta_tok = out_lin(attn_out)
        delta_pad = (
            delta_tok.view(BK, nH, nW, T, ws, ws, dec_dim)
            .permute(0, 3, 6, 1, 4, 2, 5)
            .reshape(BK, T, dec_dim, Hp_w, Wp_w)
        )
        delta = delta_pad[..., :H8, :W8] if (pad_h > 0 or pad_w > 0) else delta_pad
        if shift != 0:
            delta = torch.roll(delta, shifts=(shift, shift), dims=(-2, -1))
        return delta

    @staticmethod
    def _warp_prev_mask_s8(
        p_for_warp: torch.Tensor,         # [B, K, T, H8, W8] fp32
        u_flow_s16_k: torch.Tensor | None,# [B, K, T, 2, H16, W16]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, K, T, H8, W8 = p_for_warp.shape
        dev = p_for_warp.device
        p_prev = torch.cat([p_for_warp[:, :, :1], p_for_warp[:, :, :-1]], dim=2)  # [B, K, T, H8, W8]
        if u_flow_s16_k is None or T <= 1:
            return p_prev, torch.ones_like(p_prev)

        BKT = B * K * T
        flow_raw = u_flow_s16_k.detach().float()
        if flow_raw.ndim == 6 and flow_raw.shape[3] == 2:
            flow_4d = flow_raw.reshape(BKT, 2, flow_raw.shape[-2], flow_raw.shape[-1])
        else:
            # Handle [B, K, T, H16, W16, 2] defensively
            flow_4d = flow_raw.permute(0, 1, 2, 5, 3, 4).reshape(BKT, 2, flow_raw.shape[-3], flow_raw.shape[-2])
        flow_s8 = F.interpolate(flow_4d, size=(H8, W8), mode="bilinear", align_corners=False) * 2.0
        flow_mag = flow_s8.square().sum(dim=1, keepdim=True).sqrt()
        flow_conf = torch.exp(-flow_mag).reshape(B, K, T, H8, W8)

        ys = (2.0 * (torch.arange(H8, device=dev, dtype=torch.float32) + 0.5) / float(max(H8, 1))) - 1.0
        xs = (2.0 * (torch.arange(W8, device=dev, dtype=torch.float32) + 0.5) / float(max(W8, 1))) - 1.0
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")
        base = torch.stack([xx, yy], dim=-1).unsqueeze(0)  # [1, H8, W8, 2]
        dx_norm = (flow_s8[:, 0] * (2.0 / float(max(W8, 1)))).clamp(-1.0, 1.0)
        dy_norm = (flow_s8[:, 1] * (2.0 / float(max(H8, 1)))).clamp(-1.0, 1.0)
        grid = base + torch.stack([dx_norm, dy_norm], dim=-1)

        warped = F.grid_sample(
            p_prev.reshape(BKT, 1, H8, W8), grid, mode="bilinear", padding_mode="border", align_corners=False
        ).reshape(B, K, T, H8, W8)
        # Keep t=0 exact prompt mask & unit confidence
        warped = torch.cat([p_for_warp[:, :, :1], warped[:, :, 1:]], dim=2)
        flow_conf = torch.cat([torch.ones_like(flow_conf[:, :, :1]), flow_conf[:, :, 1:]], dim=2)
        return warped, flow_conf

    def forward(
        self,
        f8_k: torch.Tensor,                        # [B, K, T, dec_dim, H8, W8]
        f_s4_shared: torch.Tensor,                 # [B, T, c_f4, H4, W4]
        prompt_masks_k: torch.Tensor,              # [B, K, H, W]
        u_flow_s16_k: torch.Tensor | None = None,  # [B, K, T, 2, H16, W16]
        valid_objects: torch.Tensor | None = None, # [B, K] bool
        write_scale: torch.Tensor | None = None,   # [B, K, T] float
        qual_ok: torch.Tensor | None = None,       # [B, K, T] bool
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, K, T, D, H8, W8 = f8_k.shape
        N8 = H8 * W8
        BK = B * K
        BKT = BK * T
        dev = f8_k.device
        out_dtype = f8_k.dtype

        if valid_objects is None:
            valid_b = torch.ones((B, K), dtype=torch.bool, device=dev)
        else:
            valid_b = valid_objects.to(dtype=torch.bool, device=dev)
        valid_f = valid_b.float()

        # 1. Shared s=4 projection computed ONCE (`1x`), fused with per-object f8 via original nn.GroupNorm
        fs4_t = f_s4_shared.to(dtype=out_dtype).reshape(B * T, self.c_f4, f_s4_shared.shape[-2], f_s4_shared.shape[-1])
        h_s4 = self.proj_s4(fs4_t)
        if h_s4.shape[-2:] != (H8, W8):
            h_s4 = F.interpolate(h_s4.float(), size=(H8, W8), mode="bilinear", align_corners=False).to(dtype=out_dtype)
        h_s4 = h_s4.reshape(B, 1, T, self.win_dim, H8, W8)

        h_f8 = self.proj_f8(f8_k.reshape(BKT, D, H8, W8)).reshape(B, K, T, self.win_dim, H8, W8)
        h = self.fuse_act(self.fuse_norm((h_f8 + h_s4).reshape(BKT, self.win_dim, H8, W8)))  # [BKT, win_dim, H8, W8]

        # 2. Coarse s=8 mask probe + Primitive A (`s16->s8` flow-warped mask & confidence prior)
        logits_s8 = self.coarse_s8_head(h).reshape(B, K, T, H8, W8)
        p_s8_live = torch.sigmoid(logits_s8.float()) * valid_f[:, :, None, None, None]
        s8_coarse_max = (
            logits_s8.detach().float().flatten(-2).max(dim=-1).values.unsqueeze(-1) * valid_f[:, :, None, None]
        )  # [B, K, T, 1]

        m0_s8 = _downsample_prompt_mask(prompt_masks_k, H8, W8) * valid_f[:, :, None, None]
        if T > 1:
            p_for_warp = torch.cat([m0_s8.unsqueeze(2), p_s8_live[:, :, 1:].detach()], dim=2)
        else:
            p_for_warp = m0_s8.unsqueeze(2)
        warped_p_s8, flow_conf_s8 = self._warp_prev_mask_s8(p_for_warp, u_flow_s16_k)
        warped_p_s8 = warped_p_s8 * valid_f[:, :, None, None, None]
        flow_conf_s8 = flow_conf_s8 * valid_f[:, :, None, None, None]

        mask_cues = torch.stack([warped_p_s8, p_s8_live, p_s8_live - warped_p_s8], dim=3).reshape(BKT, 3, H8, W8)
        h = h + self.mask_fuse(mask_cues.to(dtype=out_dtype))

        warp_in = torch.stack([warped_p_s8, flow_conf_s8], dim=3).reshape(BKT, 2, H8, W8).to(dtype=out_dtype)
        delta_warp = self.warp_proj(warp_in).reshape(B, K, T, D, H8, W8)

        # 3. Primitive B: Regular 8x8 + Half-Shifted roll(-4, -4) 8x8 Temporal Window SDPA
        h_bkt = h.reshape(BK, T, self.win_dim, H8, W8)
        delta_win = self._window_temporal_sdpa(
            h_bkt,
            self.win_attn_norm,
            self.win_qkv,
            self.win_q_norm,
            self.win_k_norm,
            self.win_out_proj,
            self.win_heads,
            self.win_head_dim,
            self.dec_dim,
            ws=self.win_size,
            shift=0,
        ).reshape(B, K, T, D, H8, W8)

        h_shift = self.shift_in_proj(h).reshape(BK, T, self.shift_dim, H8, W8)
        delta_shift = self._window_temporal_sdpa(
            h_shift,
            self.shift_attn_norm,
            self.shift_qkv,
            self.shift_q_norm,
            self.shift_k_norm,
            self.shift_out_proj,
            self.shift_heads,
            self.shift_head_dim,
            self.dec_dim,
            ws=self.win_size,
            shift=self.win_size // 2,
        ).reshape(B, K, T, D, H8, W8)

        # 4. Primitive C: LiVOS-style O(1) S8-GLM via Pure-Triton `second_opt::s8_glm_scan_fwd/bwd`
        f8_flat = f8_k.reshape(BKT, D, H8, W8)
        phi_k_raw = self.glm_wk(f8_flat)  # [BKT, glm_dim, H8, W8]
        phi_q_raw = self.glm_wq(f8_flat)
        phi_k = (F.elu(phi_k_raw.float()) + 1.0).to(dtype=out_dtype)
        phi_q = (F.elu(phi_q_raw.float()) + 1.0).to(dtype=out_dtype)
        phi_k = phi_k.reshape(B, K, T, self.glm_heads, self.glm_head_dim, N8).permute(0, 1, 2, 5, 3, 4).contiguous()
        phi_q = phi_q.reshape(B, K, T, self.glm_heads, self.glm_head_dim, N8).permute(0, 1, 2, 5, 3, 4).contiguous()

        # Value map packs [m, 1 - m, other, v_ctx (D_h - 3 ch)] per head
        if T > 1:
            m_glm = torch.cat([m0_s8.unsqueeze(2), p_s8_live[:, :, 1:]], dim=2)
        else:
            m_glm = m0_s8.unsqueeze(2)
        other_glm = compute_other_masks(m_glm, valid_b, k_dim=1)
        m3 = torch.stack([m_glm, (1.0 - m_glm).clamp(0.0, 1.0), other_glm], dim=3).to(dtype=out_dtype)  # [B, K, T, 3, H8, W8]
        m3_h = m3.reshape(B, K, T, 1, 3, N8).expand(B, K, T, self.glm_heads, 3, N8)
        v_ctx = self.glm_v_ctx(h).reshape(B, K, T, self.glm_heads, self.glm_head_dim - 3, N8)
        val = torch.cat([m3_h, v_ctx], dim=4).permute(0, 1, 2, 5, 3, 4).contiguous()  # [B, K, T, N8, H, D_h]

        ws = write_scale.float() if write_scale is not None else torch.ones((B, K, T), device=dev, dtype=torch.float32)
        qk = qual_ok.to(dtype=torch.float32, device=dev) if qual_ok is not None else torch.ones((B, K, T), device=dev, dtype=torch.float32)
        w_gate = (ws * qk * valid_f[:, :, None]).clamp_min(0.0).contiguous()
        alpha = 1.0 - torch.sigmoid(self.s8_glm_alpha_logit.float())  # init -1.5 -> retention ~0.818

        r_cur, r_anc = triton_s8_glm_scan(phi_q, phi_k, val, w_gate, alpha, valid_b)
        r_cat = (
            torch.cat([r_cur, r_anc], dim=-1)  # [B, K, T, N8, H, 2*D_h]
            .permute(0, 1, 2, 4, 5, 3)
            .reshape(BKT, 2 * self.glm_dim, H8, W8)
            .to(dtype=out_dtype)
        )
        delta_glm = self.glm_out_proj(r_cat).reshape(B, K, T, D, H8, W8)

        # Combine residuals with zero-init gates and strict invalid-slot masking
        g_warp = torch.tanh(self.s8_warp_gamma.to(dtype=out_dtype))
        g_shift = torch.tanh(self.s8_shift_gamma.to(dtype=out_dtype))
        g_glm = torch.tanh(self.s8_glm_gamma.to(dtype=out_dtype))
        delta_total = (delta_win + g_shift * delta_shift + g_glm * delta_glm + g_warp * delta_warp)
        delta_total = delta_total * valid_b.to(dtype=out_dtype)[:, :, None, None, None, None]
        f8_out = f8_k + delta_total

        if torch.is_grad_enabled():
            zero_anchor = 0.0 * (
                self.s8_warp_gamma
                + self.s8_shift_gamma
                + self.s8_glm_gamma
                + self.s8_glm_alpha_logit.sum()
            )
            f8_out = f8_out + zero_anchor.to(dtype=f8_out.dtype)

        return f8_out, s8_coarse_max


__all__ = [
    "NEG_INF_LOGIT",
    "DiscMFTriton",
    "MemQualityHead",
    "ObjPtrCrossAttnMid",
    "ObjPtrStreamState",
    "S8RecMemBlock",
    "compute_other_masks",
    "discmf_scan_pytorch_ref",
    "get_hier_mem_compiled_kernels",
    "s8_glm_scan_pytorch_ref",
    "soft_aggregate_logits",
    "triton_discmf_scan",
    "triton_s8_glm_scan",
]
