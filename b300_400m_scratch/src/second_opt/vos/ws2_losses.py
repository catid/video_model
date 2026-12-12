"""Flagship v3 WS2 losses: visible-transition temporal consistency & K=1 distractor competition.

Both losses are strictly opt-in (default weight 0.0 = zero overhead), run in FP32 outside BF16 autocast,
avoid all D2H syncs / dynamic Python branches on tensors, isolate NaN/Inf void pixels before every op,
and perform unconditional DDP denominator synchronization (`sync_ddp_denoms=True`) so ranks with zero
valid pairs or zero distractor pixels never deadlock or bias global gradients.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.distributed as dist
import torch.nn.functional as F

_TEMP_CONSIST_EPS: float = 1e-3


def _ddp_sync_denom_vec(
    denom_vec: torch.Tensor,
    *,
    sync_ddp_denoms: bool,
    ddp_group: Any = None,
    ddp_world_size_override: int | None = None,
) -> tuple[torch.Tensor, int]:
    """Unconditionally all-reduce a 1-D FP32/FP64 denom vector across active DDP ranks.

    Returns ``(global_denom_vec, world_size)``. When DDP is active and ``sync_ddp_denoms=True`` and
    gradients are enabled, EVERY rank calls ``dist.all_reduce`` unconditionally (preventing deadlocks
    when some ranks have zero valid pairs/distractors). Dividing local weighted sums by
    ``(global_denom / world_size)`` matches DDP's ``1 / world_size`` gradient averaging for an exact
    unbiased global mean.
    """
    if ddp_world_size_override is not None and int(ddp_world_size_override) > 1:
        # Hook for deterministic CPU unit testing of multi-rank scaling math without launching NCCL/Gloo.
        return denom_vec, int(ddp_world_size_override)
    if (
        sync_ddp_denoms
        and torch.is_grad_enabled()
        and dist.is_available()
        and dist.is_initialized()
    ):
        ws = int(dist.get_world_size(group=ddp_group))
        if ws > 1:
            g = denom_vec.detach().clone()
            dist.all_reduce(g, op=dist.ReduceOp.SUM, group=ddp_group)
            return g, ws
    return denom_vec, 1


def _sanitize_frame_weights(
    bsz: int,
    t_len: int,
    device: torch.device,
    *,
    valid_frame_mask: torch.Tensor | None,
    supervise_frame_mask: torch.Tensor | None,
    sample_weights: torch.Tensor | None,
    unknown_void_frames: Any = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return sanitized ``(vf [B, T], sw [B])`` in FP32 with non-finite/negative/void entries zeroed."""
    if valid_frame_mask is None:
        vf = torch.ones((bsz, t_len), dtype=torch.float32, device=device)
    else:
        vf_raw = valid_frame_mask.to(device=device, dtype=torch.float32).reshape(bsz, t_len)
        vf = torch.where(torch.isfinite(vf_raw), vf_raw.clamp(0.0, 1.0), torch.zeros_like(vf_raw))
    if supervise_frame_mask is not None:
        sf_raw = supervise_frame_mask.to(device=device, dtype=torch.float32).reshape(bsz, t_len)
        sf = torch.where(torch.isfinite(sf_raw), sf_raw.clamp(0.0, 1.0), torch.zeros_like(sf_raw))
        vf = vf * sf
    if unknown_void_frames is not None:
        from second_opt.vos.pre_mem_vis import unknown_void_to_flags

        uv_flags = unknown_void_to_flags(unknown_void_frames, bsz, t_len, device)
        if uv_flags is not None:
            uv_f = uv_flags.to(device=device, dtype=torch.float32).reshape(bsz, t_len)
            is_void = (~torch.isfinite(uv_f)) | (uv_f > 0.5)
            vf = torch.where(is_void, torch.zeros_like(vf), vf)
    if sample_weights is None:
        sw = torch.ones((bsz,), dtype=torch.float32, device=device)
    else:
        sw_raw = sample_weights.to(device=device, dtype=torch.float32).reshape(bsz)
        sw = torch.where(torch.isfinite(sw_raw) & (sw_raw > 0.0), sw_raw, torch.zeros_like(sw_raw))
    return vf, sw


def _sanitize_ignore_mask(
    ignore_pixel_mask: torch.Tensor | None,
    bsz: int,
    t_len: int,
    h: int,
    w: int,
    device: torch.device,
) -> torch.Tensor | None:
    """Return sanitized ``ign [B, T, 1, H, W]`` in ``[0, 1]`` (non-finite -> 1.0 = ignored)."""
    if ignore_pixel_mask is None:
        return None
    ign = ignore_pixel_mask.to(device=device, dtype=torch.float32)
    if ign.ndim == 4:
        ign = ign.unsqueeze(2)
    ign = torch.where(torch.isfinite(ign), ign.clamp(0.0, 1.0), torch.ones_like(ign))
    if ign.shape[-2:] != (h, w):
        ign = F.interpolate(
            ign.reshape(bsz * t_len, 1, ign.shape[-2], ign.shape[-1]),
            size=(h, w),
            mode="nearest",
        ).reshape(bsz, t_len, 1, h, w)
    return ign


def _static_zero_anchor(t: torch.Tensor) -> torch.Tensor:
    """Return scalar FP32 0.0 attached to ``t`` (safe even if ``t`` contains non-finite values)."""
    el = t.reshape(-1)[:1].float()
    safe_el = torch.where(torch.isfinite(el), el, torch.zeros_like(el))
    return safe_el.sum() * 0.0


def compute_temp_consist_loss(
    mask_logits: torch.Tensor,
    target_masks: torch.Tensor,
    *,
    occ_logits: torch.Tensor | None = None,
    valid_objects: torch.Tensor | None = None,
    valid_frame_mask: torch.Tensor | None = None,
    supervise_frame_mask: torch.Tensor | None = None,
    ignore_pixel_mask: torch.Tensor | None = None,
    sample_weights: torch.Tensor | None = None,
    unknown_void_frames: Any = None,
    iou_min: float = 0.50,
    iou_full: float = 0.85,
    guard_radius: int | None = None,
    roi_radius: int | None = None,
    ds_stride: int = 0,
    eps: float = _TEMP_CONSIST_EPS,
    slice_prop: bool = True,
    sync_ddp_denoms: bool = True,
    ddp_group: Any = None,
    ddp_denom_override: torch.Tensor | None = None,
    ddp_world_size_override: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Visible-transition, GT-IoU stability-gated temporal consistency loss ``(loss_mask, loss_occ)``.

    Fold (B, T, K, H, W) into B*K independent tracks before computing a single global mean.
    Operates strictly on adjacent propagation frame pairs ``(t-1, t)`` for ``t = 2..T-1`` (when
    ``slice_prop=True``) where BOTH frames are GT-visible, valid, supervised, and have positive
    ``sample_weights``.

    - **GT-visible gate:** Exact zero gradient on absent-absent, vanish ``(1->0)``, and reappear ``(0->1)``
      transitions (never fights ``empty_max_logit`` or slows ``reapp@1``).
    - **GT mask stability (IoU) gate:** ``g_stab = clamp((iou_gt - iou_min) / (iou_full - iou_min), 0, 1)``
      so fast motion, camera cuts, and long-window spread jumps receive exact zero penalty.
    - **FP32 probability pooling + ROI focus:** When ``ds_stride == 0`` (auto), uses ``s = 4`` for
      ``min(H, W) >= 512`` (pooling FP32 probabilities ``avg_pool2d(sigmoid(z.float()), 4)`` for smooth
      non-zero gradients everywhere without hard-clamp gradient death or logit-shift boundary artifacts)
      and ``s = 1`` for smaller grids. Static-support mask excludes dilated moving pixels (``r_guard``)
      and focuses strictly on the dilated target-union ROI (``r_roi``), eliminating 97% background dilution.
    - **Unconditional DDP denom sync:** When ``sync_ddp_denoms=True``, calls ``dist.all_reduce`` on a
      2-element ``[mask_denom, occ_denom]`` vector unconditionally on EVERY rank (even when ``T < 3`` or
      no pairs are valid) to prevent deadlocks and compute an exact unbiased global mean.
    """
    with torch.amp.autocast(device_type=mask_logits.device.type, enabled=False):
        z_in = mask_logits.float()
        y_in = target_masks.float()
        if z_in.ndim == 4:
            z_in = z_in.unsqueeze(2)
        if y_in.ndim == 4:
            y_in = y_in.unsqueeze(2)
        bsz, t_full, k, h_z, w_z = z_in.shape
        dev = z_in.device
        zero_mask = _static_zero_anchor(mask_logits)
        zero_occ = _static_zero_anchor(occ_logits) if occ_logits is not None else zero_mask
        if y_in.shape[:3] != (bsz, t_full, k):
            raise ValueError("Temporal targets must match mask logits in (B, T, K)")

        t_start = 1 if slice_prop else 0
        t_prop = t_full - t_start
        if t_prop <= 1:
            # Unconditional DDP collective even when a rank sees T < 3!
            if ddp_denom_override is not None:
                _ = ddp_denom_override
            else:
                _ddp_sync_denom_vec(
                    torch.zeros((2,), dtype=torch.float64, device=dev),
                    sync_ddp_denoms=sync_ddp_denoms,
                    ddp_group=ddp_group,
                    ddp_world_size_override=ddp_world_size_override,
                )
            return zero_mask, zero_occ

        vf_all, sw = _sanitize_frame_weights(
            bsz,
            t_full,
            dev,
            valid_frame_mask=valid_frame_mask,
            supervise_frame_mask=supervise_frame_mask,
            sample_weights=sample_weights,
            unknown_void_frames=unknown_void_frames,
        )
        def tracks(x: torch.Tensor) -> torch.Tensor:
            return x.transpose(1, 2).reshape(bsz * k, t_full, 1, *x.shape[-2:])

        z_in, y_in = tracks(z_in), tracks(y_in)
        if ignore_pixel_mask is not None:
            ig = ignore_pixel_mask
            if ig.ndim == 4:
                ig = ig.unsqueeze(2)
            ignore_pixel_mask = tracks(ig.expand(bsz, t_full, k, -1, -1))
        if occ_logits is not None:
            o = occ_logits.unsqueeze(-1) if occ_logits.ndim == 2 else occ_logits
            if o.shape[:2] != (bsz, t_full) or o.ndim != 3 or o.shape[2] not in (1, k):
                raise ValueError("Expected occ_logits [B,T] or [B,T,K]")
            occ_logits = o.expand(-1, -1, k).transpose(1, 2).reshape(bsz * k, t_full)
        vf_all = vf_all.repeat_interleave(k, dim=0) if k > 1 else vf_all
        sw = sw.repeat_interleave(k) if k > 1 else sw
        if valid_objects is not None:
            vo = valid_objects.to(device=dev, dtype=torch.float32).reshape(bsz * k)
            sw = sw * (torch.isfinite(vo) & (vo > 0.5))
        bsz *= k
        ign_all = _sanitize_ignore_mask(ignore_pixel_mask, bsz, t_full, h_z, w_z, dev)
        if y_in.shape[-2:] != (h_z, w_z):
            y_in = F.interpolate(
                y_in.flatten(0, 1), size=(h_z, w_z), mode="nearest",
            ).reshape(bsz, t_full, 1, h_z, w_z)

        z_prop = z_in[:, t_start:].contiguous()
        y_prop = y_in[:, t_start:].contiguous()
        vf_prop = vf_all[:, t_start:].contiguous()
        ign_prop = None if ign_all is None else ign_all[:, t_start:].contiguous()
        p_sub = t_prop - 1

        occ_sub = None if occ_logits is None else occ_logits.float()[:, t_start:]

        # Determine effective downsample stride and guard/ROI radii
        if int(ds_stride) > 0:
            s = int(ds_stride)
        else:
            s = 4 if min(h_z, w_z) >= 512 else 1
        if s > 1 and (h_z % s != 0 or w_z % s != 0):
            s = 1
        r_guard = (1 if s >= 4 else 2) if guard_radius is None else max(0, int(guard_radius))
        r_roi = (6 if s >= 4 else 8) if roi_radius is None else max(0, int(roi_radius))

        with torch.no_grad():
            y_fin = torch.isfinite(y_prop)
            z_fin = torch.isfinite(z_prop.detach())
            if ign_prop is not None:
                y_pix_valid_full = (ign_prop < 0.5) & y_fin
            else:
                y_pix_valid_full = y_fin
            frame_ok = (vf_prop > 0.0) & (sw.view(bsz, 1) > 0.0)
            y_pix_valid_full = y_pix_valid_full & frame_ok.view(bsz, t_prop, 1, 1, 1)
            pix_valid_full = y_pix_valid_full & z_fin

            y_bin_full = torch.where(y_pix_valid_full, (y_prop > 0.5).float(), torch.zeros_like(y_prop))
            fg_area_full = y_bin_full.sum(dim=(2, 3, 4))  # (B, t_prop)
            gt_vis = fg_area_full > 0.5  # (B, t_prop)

            pair_vis = (
                gt_vis[:, :-1]
                & gt_vis[:, 1:]
                & (vf_prop[:, :-1] > 0.0)
                & (vf_prop[:, 1:] > 0.0)
                & (sw.view(bsz, 1) > 0.0)
            )  # (B, p_sub)

            # Exact full-res GT IoU over mutually valid non-ignored pixels
            both_y_ok = y_pix_valid_full[:, :-1] & y_pix_valid_full[:, 1:]
            both_pix_ok = pix_valid_full[:, :-1] & pix_valid_full[:, 1:]
            y0_v = torch.where(both_y_ok, y_bin_full[:, :-1], torch.zeros_like(y_bin_full[:, :-1]))
            y1_v = torch.where(both_y_ok, y_bin_full[:, 1:], torch.zeros_like(y_bin_full[:, 1:]))
            inter = (y0_v * y1_v).sum(dim=(2, 3, 4))
            union = torch.maximum(y0_v, y1_v).sum(dim=(2, 3, 4))
            iou_gt = torch.where(union > 0.5, inter / union.clamp_min(1.0), torch.zeros_like(inter))

            lo = float(iou_min)
            hi = max(lo + 1e-6, float(iou_full))
            g_stab = ((iou_gt - lo) / (hi - lo)).clamp(0.0, 1.0)
            g_stab = torch.where(pair_vis, g_stab, torch.zeros_like(g_stab))

            # Build pooled moving-boundary exclusion & target-union ROI mask (preserving tiny objects/edges!)
            diff_full = torch.where(
                both_y_ok,
                (torch.abs(y1_v - y0_v) > 0.5).float(),
                torch.zeros_like(y0_v),
            )
            union_full = torch.maximum(y0_v, y1_v)
            if s > 1:
                diff_s = F.max_pool2d(
                    diff_full.reshape(bsz * p_sub, 1, h_z, w_z),
                    kernel_size=s,
                    stride=s,
                ).reshape(bsz, p_sub, 1, h_z // s, w_z // s)
                union_s = F.max_pool2d(
                    union_full.reshape(bsz * p_sub, 1, h_z, w_z),
                    kernel_size=s,
                    stride=s,
                ).reshape(bsz, p_sub, 1, h_z // s, w_z // s)
                # Cell is valid only if ZERO ignored/non-finite pixels fall inside it on BOTH t-1 and t
                inv_full = (~pix_valid_full).float()
                inv_s = F.max_pool2d(
                    inv_full.reshape(bsz * t_prop, 1, h_z, w_z),
                    kernel_size=s,
                    stride=s,
                ).reshape(bsz, t_prop, 1, h_z // s, w_z // s)
                cell_valid_pair = (inv_s[:, :-1] < 0.5) & (inv_s[:, 1:] < 0.5)
                hs, ws_sp = h_z // s, w_z // s
            else:
                diff_s = diff_full
                union_s = union_full
                cell_valid_pair = both_pix_ok
                hs, ws_sp = h_z, w_z

            if r_guard > 0:
                b_move_s = F.max_pool2d(
                    diff_s.reshape(bsz * p_sub, 1, hs, ws_sp),
                    kernel_size=2 * r_guard + 1,
                    stride=1,
                    padding=r_guard,
                ).reshape(bsz, p_sub, 1, hs, ws_sp)
            else:
                b_move_s = diff_s

            if r_roi > 0:
                roi_s = F.max_pool2d(
                    union_s.reshape(bsz * p_sub, 1, hs, ws_sp),
                    kernel_size=2 * r_roi + 1,
                    stride=1,
                    padding=r_roi,
                ).reshape(bsz, p_sub, 1, hs, ws_sp)
            else:
                roi_s = union_s

            pair_act = pair_vis & (g_stab > 0.0)
            m_static_roi = (1.0 - b_move_s).clamp(0.0, 1.0) * roi_s * cell_valid_pair.float()
            m_static_roi = torch.where(
                pair_act.view(bsz, p_sub, 1, 1, 1),
                m_static_roi,
                torch.zeros_like(m_static_roi),
            )
            m_sum = m_static_roi.sum(dim=(2, 3, 4))  # (B, p_sub)
            has_static = m_sum > 0.5
            pix_pair_act = (m_static_roi > 0.0) & has_static.view(bsz, p_sub, 1, 1, 1)

            pw_mask = (
                vf_prop[:, :-1]
                * vf_prop[:, 1:]
                * g_stab
                * has_static.float()
                * sw.view(bsz, 1)
            )
            if occ_sub is not None:
                occ_fin_pair = torch.isfinite(occ_sub[:, :-1].detach()) & torch.isfinite(occ_sub[:, 1:].detach())
                pw_occ = torch.where(
                    occ_fin_pair,
                    vf_prop[:, :-1] * vf_prop[:, 1:] * g_stab * sw.view(bsz, 1),
                    torch.zeros_like(pw_mask),
                )
            else:
                pw_occ = torch.zeros_like(pw_mask)

        # Unconditional DDP synchronization of [mask_denom, occ_denom]
        local_denoms = torch.stack(
            [pw_mask.sum().to(torch.float64), pw_occ.sum().to(torch.float64)],
            dim=0,
        )
        if ddp_denom_override is not None:
            global_denoms = ddp_denom_override.to(device=dev, dtype=torch.float64)
            ddp_ws = max(1, int(ddp_world_size_override or 1))
        else:
            global_denoms, ddp_ws = _ddp_sync_denom_vec(
                local_denoms,
                sync_ddp_denoms=sync_ddp_denoms,
                ddp_group=ddp_group,
                ddp_world_size_override=ddp_world_size_override,
            )

        # Mask probability pooling in FP32 (Carbon & Astra Q2 ruling: zero hard-clamp death!)
        z_safe = torch.where(pix_valid_full, z_prop, torch.zeros_like(z_prop))
        p_full = torch.sigmoid(z_safe)
        if s > 1:
            p_s = F.avg_pool2d(
                p_full.reshape(bsz * t_prop, 1, h_z, w_z),
                kernel_size=s,
                stride=s,
            ).reshape(bsz, t_prop, 1, hs, ws_sp)
        else:
            p_s = p_full

        p0_safe = torch.where(pix_pair_act, p_s[:, :-1], torch.zeros_like(p_s[:, :-1]))
        p1_safe = torch.where(pix_pair_act, p_s[:, 1:], torch.zeros_like(p_s[:, 1:]))
        dp = p1_safe - p0_safe
        eps_f = max(1e-6, float(eps))
        charb = torch.where(
            pix_pair_act,
            torch.sqrt(dp * dp + eps_f * eps_f) - eps_f,
            torch.zeros_like(dp),
        )
        pair_loss = (
            torch.where(pix_pair_act, m_static_roi * charb, torch.zeros_like(charb)).sum(dim=(2, 3, 4))
            / m_sum.clamp_min(1.0)
        )
        num_mask = torch.where(pw_mask > 0.0, pair_loss * pw_mask, torch.zeros_like(pair_loss)).sum()
        g_mask_d = global_denoms[0]
        eff_mask_d = (g_mask_d.clamp_min(1.0) / float(ddp_ws)).to(torch.float32)
        loss_mask = torch.where(g_mask_d > 0.0, num_mask / eff_mask_d, zero_mask)

        # Optional visible-stable occ_logits consistency (occ_sub pre-sliced & finiteness-gated in pw_occ)
        if occ_sub is not None:
            occ_act = pw_occ > 0.0
            o0_safe = torch.where(occ_act, occ_sub[:, :-1], torch.zeros_like(occ_sub[:, :-1]))
            o1_safe = torch.where(occ_act, occ_sub[:, 1:], torch.zeros_like(occ_sub[:, 1:]))
            dp_o = torch.where(occ_act, torch.sigmoid(o1_safe) - torch.sigmoid(o0_safe), torch.zeros_like(pw_occ))
            num_occ = torch.where(occ_act, pw_occ * dp_o.square(), torch.zeros_like(dp_o)).sum()
            g_occ_d = global_denoms[1]
            eff_occ_d = (g_occ_d.clamp_min(1.0) / float(ddp_ws)).to(torch.float32)
            loss_occ = torch.where(g_occ_d > 0.0, num_occ / eff_occ_d, zero_occ)
        else:
            loss_occ = zero_occ

        return loss_mask, loss_occ


def compute_distractor_compete_loss(
    mask_logits: torch.Tensor,
    target_masks: torch.Tensor,
    distractor_mask: torch.Tensor | None,
    *,
    valid_frame_mask: torch.Tensor | None = None,
    supervise_frame_mask: torch.Tensor | None = None,
    ignore_pixel_mask: torch.Tensor | None = None,
    sample_weights: torch.Tensor | None = None,
    unknown_void_frames: Any = None,
    margin_vis: float = 2.0,
    abs_weight: float = 1.5,
    margin_abs: float = 1.0,
    beta: float = 2.0,
    topk_cells: int = 24,
    softcap_tau: float = 4.5,
    guard_radius: int = 2,
    min_pixels: float = 4.0,
    ds_stride: int = 0,
    slice_prop: bool = True,
    sync_ddp_denoms: bool = True,
    ddp_group: Any = None,
    ddp_denom_override: torch.Tensor | None = None,
    ddp_world_size_override: int | None = None,
    void_absent_guard: bool = True,
) -> torch.Tensor:
    """K=1-native hard-distractor Top-K Log-Mean-Exp competition loss (zero K=2 throughput/VRAM penalty).

    Emulates ``(K+1)``-way multi-object competition on ``K=1`` using ``distractor_mask`` with a target
    dilation guard ``r = guard_radius``:

    1. **Area-invariant Top-K Log-Mean-Exp peak (`z_dist_peak`):** Pools guarded distractor cells with
       ``max_pool2d_with_indices`` (stride 4 at ``>=512``, stride 1 below) using ``-inf`` keys on
       non-distractor pixels (never overwriting negative logits!), gathers top ``k_eff = min(topk_cells, n_d)``
       valid distractor cells, and computes:
       ``z_dist_peak = m_det + (1/beta) * log(mean_{j < k_eff} exp(beta * (z_j - m_det)))``
       guaranteeing ``mean(z_top_k) <= z_dist_peak <= z_max`` with **zero ``+(1/beta)*ln(N_d)`` area bias**.
    2. **Visible frames (``gt_vis == 1 & has_dist``):** ``softplus(margin_vis - (z_fg_ref - z_dist_peak))``
       with detached ``z_fg_ref = z_fg_mean.detach().clamp(0.0, 4.0)`` (never inflates target logits!).
    3. **Absent frames (``gt_vis == 0 & has_dist``):** ``abs_weight * softplus(softcap(z_dist_peak, tau) + margin_abs)``
       (default ``abs_weight=1.5, tau=4.5, margin_abs=1.0``) to crush sibling takeover during occlusions.
    4. **Unconditional DDP denom sync:** Calls ``dist.all_reduce`` on ALL ranks even when
       ``distractor_mask is None`` or ``T <= 1`` so DDP never deadlocks.
    """
    with torch.amp.autocast(device_type=mask_logits.device.type, enabled=False):
        z_in = mask_logits.float()
        y_in = target_masks.float()
        if z_in.ndim == 4:
            z_in = z_in.unsqueeze(2)
        if y_in.ndim == 4:
            y_in = y_in.unsqueeze(2)
        bsz, t_full, _, h_z, w_z = z_in.shape
        dev = z_in.device
        zero = _static_zero_anchor(mask_logits)

        t_start = 1 if slice_prop else 0
        t_prop = t_full - t_start

        if t_prop <= 0:
            if ddp_denom_override is None:
                _ddp_sync_denom_vec(
                    torch.zeros(1, dtype=torch.float64, device=dev),
                    sync_ddp_denoms=sync_ddp_denoms,
                    ddp_group=ddp_group,
                    ddp_world_size_override=ddp_world_size_override,
                )
            return zero

        with torch.no_grad():
            if y_in.shape[-2:] != (h_z, w_z):
                y_in = F.interpolate(
                    y_in.reshape(bsz * t_full, 1, y_in.shape[-2], y_in.shape[-1]),
                    size=(h_z, w_z),
                    mode="nearest",
                ).reshape(bsz, t_full, 1, h_z, w_z)

        vf_all, sw = _sanitize_frame_weights(
            bsz,
            t_full,
            dev,
            valid_frame_mask=valid_frame_mask,
            supervise_frame_mask=supervise_frame_mask,
            sample_weights=sample_weights,
            unknown_void_frames=unknown_void_frames,
        )
        ign_all = _sanitize_ignore_mask(ignore_pixel_mask, bsz, t_full, h_z, w_z, dev)

        z_prop = z_in[:, t_start:].contiguous()
        y_prop = y_in[:, t_start:].contiguous()
        vf_prop = vf_all[:, t_start:].contiguous()
        ign_prop = None if ign_all is None else ign_all[:, t_start:].contiguous()

        if int(ds_stride) > 0:
            s = int(ds_stride)
        else:
            s = 4 if min(h_z, w_z) >= 512 else 1
        if s > 1 and (h_z % s != 0 or w_z % s != 0):
            s = 1

        with torch.no_grad():
            frame_ok = (vf_prop > 0.0) & (sw.view(bsz, 1) > 0.0)
            pix_valid = (y_prop >= -0.5) & (y_prop <= 1.5)
            if ign_prop is not None:
                pix_valid = pix_valid & (ign_prop < 0.5)
            no_void_f = pix_valid.all(dim=(2, 3, 4))
            pix_valid = pix_valid & frame_ok.view(bsz, t_prop, 1, 1, 1)
            y_fg_bool = pix_valid & (y_prop > 0.5)
            gt_vis = y_fg_bool.any(dim=(2, 3, 4))
            known_abs = (~gt_vis) & (no_void_f if void_absent_guard else torch.ones_like(gt_vis))
            has_vp = pix_valid.any(dim=(2, 3, 4)) & (gt_vis | known_abs)
            fw = has_vp * vf_prop * sw.view(bsz, 1)

        # Even a rank without distractors contributes its known frames to the global denominator.
        if distractor_mask is None:
            if ddp_denom_override is None:
                _ddp_sync_denom_vec(
                    fw.sum().to(torch.float64).unsqueeze(0),
                    sync_ddp_denoms=sync_ddp_denoms,
                    ddp_group=ddp_group,
                    ddp_world_size_override=ddp_world_size_override,
                )
            return zero

        with torch.no_grad():
            d_in = distractor_mask.float()
            if d_in.ndim == 4:
                d_in = d_in.unsqueeze(2)
            if d_in.shape[-2:] != (h_z, w_z):
                d_in = F.interpolate(
                    d_in.flatten(0, 1), size=(h_z, w_z), mode="nearest",
                ).reshape(bsz, t_full, 1, h_z, w_z)
            d_prop = d_in[:, t_start:]
            d_fin = torch.isfinite(d_prop)
            z_fin = torch.isfinite(z_prop.detach())
            y_fg_f = y_fg_bool.float()
            r = max(0, int(guard_radius))
            if r > 0:
                y_guard = F.max_pool2d(
                    y_fg_f.reshape(bsz * t_prop, 1, h_z, w_z),
                    kernel_size=2 * r + 1,
                    stride=1,
                    padding=r,
                ).reshape(bsz, t_prop, 1, h_z, w_z) > 0.5
            else:
                y_guard = y_fg_bool

            # Fold `z_fin` so every active distractor pixel is strictly finite (> -inf) and can NEVER tie
            # `-inf` non-distractor slots inside `max_pool2d_with_indices` / `topk` (Carbon P1-1)!
            d_clean_bool = pix_valid & d_fin & z_fin & (d_prop > 0.5) & (~y_guard)
            d_area_full = d_clean_bool.float().sum(dim=(2, 3, 4))  # (B, t_prop)
            min_px = max(1.0, float(min_pixels))
            has_dist = (d_area_full >= min_px) & frame_ok  # (B, t_prop)

            # Detached target FG reference mean clamped to [0, 4] (never inflates z_fg or leaks NaN!)
            y_fg_fin = y_fg_bool & z_fin
            fg_fin_area = y_fg_fin.float().sum(dim=(2, 3, 4))
            z_fg_safe = torch.where(y_fg_fin, z_prop.detach(), torch.zeros_like(z_prop))
            z_fg_mean = torch.where(fg_fin_area > 0.5, z_fg_safe.sum(dim=(2, 3, 4)) / fg_fin_area.clamp_min(1.0), torch.zeros_like(fg_fin_area))
            z_fg_ref = torch.where(gt_vis, z_fg_mean.clamp(0.0, 4.0), torch.zeros_like(z_fg_mean))

        # Unconditional DDP synchronization of total valid-frame weight denominator
        local_fw_sum = fw.sum().to(torch.float64).unsqueeze(0)
        if ddp_denom_override is not None:
            global_fw_sum = ddp_denom_override.to(device=dev, dtype=torch.float64).reshape(-1)[0]
            ddp_ws = max(1, int(ddp_world_size_override or 1))
        else:
            g_vec, ddp_ws = _ddp_sync_denom_vec(
                local_fw_sum,
                sync_ddp_denoms=sync_ddp_denoms,
                ddp_group=ddp_group,
                ddp_world_size_override=ddp_world_size_override,
            )
            global_fw_sum = g_vec[0]

        # Masked max-pooling over guarded distractor pixels via max_pool2d_with_indices + gather
        # (never replaces negative logits with 0.0!)
        n_frames = bsz * t_prop
        z_dist_safe_full = torch.where(d_clean_bool, z_prop, torch.zeros_like(z_prop))
        if s > 1:
            hs, ws_sp = h_z // s, w_z // s
            hw_p = hs * ws_sp
            with torch.no_grad():
                z_key_full = torch.where(
                    d_clean_bool,
                    z_prop.detach(),
                    torch.full_like(z_prop, float("-inf")),
                ).reshape(n_frames, 1, h_z, w_z)
                _, pool_idx = F.max_pool2d_with_indices(z_key_full, kernel_size=s, stride=s)
                d_cell_valid = (
                    F.max_pool2d(
                        d_clean_bool.float().reshape(n_frames, 1, h_z, w_z),
                        kernel_size=s,
                        stride=s,
                    ).reshape(bsz, t_prop, hw_p)
                    > 0.5
                )
            z_flat_full = z_dist_safe_full.reshape(n_frames, h_z * w_z)
            z_pool = torch.gather(z_flat_full, 1, pool_idx.reshape(n_frames, hw_p)).reshape(bsz, t_prop, hw_p)
        else:
            hw_p = h_z * w_z
            z_pool = z_dist_safe_full.reshape(bsz, t_prop, hw_p)
            d_cell_valid = d_clean_bool.reshape(bsz, t_prop, hw_p)

        # Carbon P0 area-invariant Top-K Log-Mean-Exp peak (`mean(top-K) <= z_dist_peak <= z_max`)
        k_sel = max(1, min(int(topk_cells), int(hw_p)))
        with torch.no_grad():
            n_d_cells = d_cell_valid.sum(dim=-1)  # (B, t_prop)
            has_dist = has_dist & (n_d_cells > 0)
            z_key_p = torch.where(
                d_cell_valid,
                z_pool.detach(),
                torch.full_like(z_pool, float("-inf")),
            )
            _, top_idx = torch.topk(z_key_p, k=k_sel, dim=-1, largest=True, sorted=True)
            ranks = torch.arange(k_sel, device=dev).view(1, 1, k_sel)
            slot_valid = (ranks < n_d_cells.unsqueeze(-1)) & has_dist.unsqueeze(-1)
            k_eff = n_d_cells.clamp(min=1, max=k_sel).to(torch.float32)

        z_pool_safe = torch.where(d_cell_valid, z_pool, torch.zeros_like(z_pool))
        top_vals = torch.gather(z_pool_safe, -1, top_idx)  # (B, t_prop, k_sel)
        m_raw = torch.where(
            has_dist.unsqueeze(-1),
            top_vals[:, :, :1].detach(),
            torch.zeros_like(top_vals[:, :, :1]),
        )
        m_det = torch.where(torch.isfinite(m_raw), m_raw, torch.zeros_like(m_raw))
        top_vals_safe = torch.where(slot_valid, top_vals, m_det.expand_as(top_vals))
        beta_f = max(1e-3, float(beta))
        delta_scaled = torch.where(
            slot_valid,
            beta_f * (top_vals_safe - m_det),
            torch.zeros_like(top_vals_safe),
        )
        exp_terms = torch.where(
            slot_valid,
            torch.exp(delta_scaled),
            torch.zeros_like(delta_scaled),
        )
        z_dist_peak = m_det.squeeze(-1) + (1.0 / beta_f) * torch.log(
            exp_terms.sum(dim=-1).clamp_min(1e-12) / k_eff
        )
        z_dist_peak = torch.where(has_dist, z_dist_peak, torch.zeros_like(z_dist_peak))

        # Visible pairwise ranking margin vs absent softcapped sibling-peak suppression
        loss_vis_f = F.softplus(float(margin_vis) - (z_fg_ref - z_dist_peak))
        tau_f = float(softcap_tau)
        z_peak_abs = (tau_f * torch.tanh(z_dist_peak / tau_f)) if tau_f > 0.0 else z_dist_peak
        loss_abs_f = float(max(0.0, abs_weight)) * F.softplus(z_peak_abs + float(margin_abs))

        frame_loss = torch.where(gt_vis, loss_vis_f, torch.where(known_abs, loss_abs_f, torch.zeros_like(loss_abs_f)))
        active_dist_frame = has_dist & (fw > 0.0) & (gt_vis | known_abs)
        num = torch.where(active_dist_frame, frame_loss * fw, torch.zeros_like(frame_loss)).sum()
        eff_denom = (global_fw_sum.clamp_min(1.0) / float(ddp_ws)).to(torch.float32)
        return torch.where(global_fw_sum > 0.0, num / eff_denom, zero)


__all__ = [
    "compute_temp_consist_loss",
    "compute_distractor_compete_loss",
]
