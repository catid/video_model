"""Track 1/2 Gen 9 Loss Frontier (`vos_loss_gen9_v2.py`): Pure-Triton 3.9 Fused `L_dist v2` + `L_proto` + `L_flicker`.

Implements all 3 near-zero-cost Gen 9 losses from `b300_400m_scratch/docs/gen9_mevisv2_coco_and_loss_frontier.md`
§3.1–§3.3 & `gen9_scale_jitter_and_decoder_forensics.md` §2.2 on NVIDIA GB300 (`sm_103`, PyTorch `2.15+cu132`,
Triton `3.9.0`) with ZERO edits to `b300_400m_scratch/`:

1. **`L_dist` v2 (`triton_distractor_loss_v2`, `gb300_vos_gen9::dist_v2_{fwd,bwd}`):**
   - Boundary-guarded separable `(2r+1)` target dilation (`r_guard=2` or `3` px -> compact `uint8` mask)
     + native-dtype BF16/FP16/FP32 on-the-fly focal softplus `p^gamma * softplus(z + margin)`.
   - **Hybrid `(1 - topk_frac) * Mean + topk_frac * TopK(k=512)` Hard-Sibling Mining** via 2-stage
     per-frame SMEM `tl.histogram(..., 1024)` 20-bit radix-select (`SMEM <= 8 KiB`, ZERO full-res
     `torch.topk([N, H*W], 512)` buffer, ZERO FP atomics, **`0.0` exact bitwise determinism**!).
   - Stage-1 ramp-in + WSD cosine cooldown schedule (`0.0 -> 0.15 -> 0.06`, 0-D FP32 GPU buffers!).

2. **`L_flicker` (`triton_temporal_flicker_loss`, `gb300_vos_gen9::flicker_{fwd,bwd}`):**
   - GT-gated static-support temporal probability consistency strictly on pixels where `y_t == y_{t-1}`
     inside the `7x7` object+3px halo (`same_gt * roi * pv_t * pv_{t-1}`) + coupled static-visibility
     `occ_head` anti-blink term (`same_vis * (p_occ_t - p_occ_{t-1})^2`).
   - Separable `7x7` halo (`uint8`) + on-the-fly native-dtype forward & single-pass **zero-atomic**
     2-neighbor backward (each frame `t` accumulates `(t-1, t)` and `(t, t+1)` in registers ->
     `0.0` exact bitwise determinism, ZERO `[B, T-2, 1, H, W]` FP32 activations!).

3. **`L_proto` (`triton_sibling_proto_loss`, `gb300_vos_gen9::proto_{fwd,bwd}`):**
   - Free `s=16` target-vs-sibling & `t=0` anchor-to-sibling dual-margin squared hinge repulsion
     directly on existing L2-normalized `corr_aux["q"]` `(B, T, N, C)` & `corr_aux["k"]` `(B, 1, N, C)`
     (`0` new layers, tiny-preserving `<16 px` max-pool rescue, zero-atomic Triton fwd+bwd, `~0.06 ms`!).

4. **Drop-In Wrapper (`VOSLossGen9V2`, `patch_vos_loss_gen9_v2`):**
   - Composes seamlessly with `VOSLossQ4` (`1c1e3da`, `0` Loss CUDAGraphs!) OR plain `VOSLoss`,
     keeping `L_dist` strictly single-counted, cloning per-call override weight buffers for safe
     multi-microbatch gradient accumulation, supporting `N_frames > 1024` via `MULTI_PASS_F`,
     registering public `torch.library.Library("gb300_vos_gen9", "IMPL")` `AutocastCUDA` +
     non-aliasing `register_fake` (`torch.compile(fullgraph=True)` clean!), and `0` spills /
     `SMEM <= 99 KiB` across every kernel.
"""

from __future__ import annotations

import contextlib
import inspect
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


# =============================================================================
# 0. Public Autocast Library, Fast-Launcher, Hook Guard, & Kernel Registry
# =============================================================================

_GEN9_LOSS_LIB = torch.library.Library("gb300_vos_gen9", "IMPL")
_NBINS: int = 1024
_NBINS_C: Any = tl.constexpr(1024) if _HAS_TRITON else 1024
_COMPILED_KERNELS: dict[str, Any] = {}
_TRITON_CK_CACHE: dict[Any, tuple[Any, ...]] = {}


def get_vos_loss_gen9_compiled_kernels() -> dict[str, Any]:
    """Return captured Triton compiled kernels for programmatic SMEM & spill audits."""
    return dict(_COMPILED_KERNELS)


def _has_triton_hooks() -> bool:
    if not _HAS_TRITON:
        return True
    rt = triton.knobs.runtime
    if rt.debug or getattr(rt, "interpret", False):
        return True
    eh = rt.launch_enter_hook
    if eh is not None and bool(getattr(eh, "calls", True)):
        return True
    xh = rt.launch_exit_hook
    if xh is not None and bool(getattr(xh, "calls", True)):
        return True
    return False


def _tensors_16b_aligned(runtime_args: tuple[Any, ...]) -> bool:
    for a in runtime_args:
        if isinstance(a, torch.Tensor) and (a.data_ptr() & 15) != 0:
            return False
    return True


def _fast_triton_launch(
    jit_fn: Any,
    ck_name: str,
    cache_key: Any,
    grid: tuple[int, ...],
    runtime_args: tuple[Any, ...],
    constexpr_kwargs: dict[str, Any],
    device: torch.device,
) -> None:
    """Triton 3.9 safe zero-overhead C-launcher matching `vos_loss_q4_wave7` ABI (`sig_tuple` + hooks!)."""
    g0 = int(grid[0])
    g1 = int(grid[1]) if len(grid) > 1 else 1
    g2 = int(grid[2]) if len(grid) > 2 else 1
    grid3 = (g0, g1, g2)

    if _has_triton_hooks() or torch.cuda.is_current_stream_capturing():
        ck = jit_fn[grid3](*runtime_args, **constexpr_kwargs)
        if ck is not None:
            _COMPILED_KERNELS[ck_name] = ck
        return

    sig_list: list[Any] = []
    for a in runtime_args:
        if isinstance(a, torch.Tensor):
            if (a.data_ptr() & 15) != 0:
                ck = jit_fn[grid3](*runtime_args, **constexpr_kwargs)
                if ck is not None:
                    _COMPILED_KERNELS[ck_name] = ck
                return
            sig_list.append(a.dtype)
        elif isinstance(a, int) and (not isinstance(a, bool)):
            sig_list.append(1 if a == 1 else (16 if (a & 15) == 0 else 0))

    full_key = (cache_key, tuple(sig_list))
    entry = _TRITON_CK_CACHE.get(full_key)
    if entry is not None:
        c_launch, fn_handle, coop, pdl, packed_meta, arg_ann, k_sig, tail_vals = entry
        try:
            c_launch(
                g0,
                g1,
                g2,
                torch.cuda.current_stream(device).cuda_stream,
                fn_handle,
                coop,
                pdl,
                packed_meta,
                None,
                None,
                None,
                None,
                None,
                arg_ann,
                k_sig,
                runtime_args + tail_vals,
            )
            return
        except Exception:
            _TRITON_CK_CACHE.pop(full_key, None)

    ck = jit_fn[grid3](*runtime_args, **constexpr_kwargs)
    if ck is not None:
        _COMPILED_KERNELS[ck_name] = ck
        runner = getattr(ck, "run", None)
        params = getattr(jit_fn, "params", None)
        arg_ann = getattr(runner, "arg_annotations", None)
        k_sig = getattr(runner, "kernel_signature", None)
        c_launch = getattr(runner, "launch", None)
        if (
            runner is not None
            and params is not None
            and arg_ann is not None
            and k_sig is not None
            and c_launch is not None
            and hasattr(ck, "function")
            and hasattr(ck, "packed_metadata")
            and getattr(runner, "global_scratch_size", 0) == 0
            and getattr(runner, "profile_scratch_size", 0) == 0
            and (not getattr(runner, "gsan_enabled", False))
        ):
            tail_names = tuple(p.name for p in params[len(runtime_args) :])
            if all(n in constexpr_kwargs for n in tail_names):
                tail_vals = tuple(constexpr_kwargs[n] for n in tail_names)
                if len(runtime_args) + len(tail_vals) == len(arg_ann):
                    _TRITON_CK_CACHE[full_key] = (
                        c_launch,
                        ck.function,
                        bool(getattr(runner, "launch_cooperative_grid", False)),
                        bool(getattr(runner, "launch_pdl", False)),
                        ck.packed_metadata,
                        arg_ann,
                        k_sig,
                        tail_vals,
                    )


def _norm_5d_prop(x: torch.Tensor) -> torch.Tensor:
    return x.unsqueeze(2) if x.ndim == 4 else x


def _prepare_vf_sw(
    bsz: int,
    t_full: int,
    t_sub: int,
    slice_prop: bool,
    valid_frame_mask: torch.Tensor | None,
    sample_weights: torch.Tensor | None,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    if valid_frame_mask is None:
        vf = torch.ones((bsz, t_sub), dtype=torch.float32, device=device)
    else:
        vf_in = valid_frame_mask.to(device=device, dtype=torch.float32)
        vf = vf_in[:, 1:] if (slice_prop and vf_in.shape[1] == t_full) else vf_in[:, :t_sub]
        vf = vf.contiguous()
    if sample_weights is None:
        sw = torch.ones((bsz,), dtype=torch.float32, device=device)
    else:
        sw = sample_weights.to(device=device, dtype=torch.float32).reshape(bsz).contiguous()
    return vf, sw


# =============================================================================
# 1. Exact Gen 9 `L_dist` v2 Schedule Helper (`0.0 -> 0.15 -> 0.06`)
# =============================================================================


def compute_ldist_v2_weight(
    progress: float,
    *,
    stage1_end: float = 0.15,
    cooldown_start: float = 0.75,
    peak_weight: float = 0.15,
    cooldown_floor: float = 0.06,
) -> float:
    """Compute exact Gen 9 `L_dist` v2 weight at fractional progress `in [0, 1]`:
      - Stage 1 (`0 <= progress < stage1_end`): `0.0` (clean 256^2 localization & recall!)
      - Stage 2-3 (`stage1_end <= progress < cooldown_start`): `peak_weight` (`0.15`)
      - WSD Cooldown (`cooldown_start <= progress <= 1.0`): cosine decay `peak_weight -> cooldown_floor` (`0.06`)!
    """
    p = min(1.0, max(0.0, float(progress)))
    if p < float(stage1_end):
        return 0.0
    if p < float(cooldown_start) or float(cooldown_start) >= 1.0:
        return float(peak_weight)
    u = min(1.0, max(0.0, (p - float(cooldown_start)) / max(1e-9, 1.0 - float(cooldown_start))))
    cos_f = 0.5 * (1.0 + math.cos(math.pi * u))
    return float(cooldown_floor) + (float(peak_weight) - float(cooldown_floor)) * cos_f


# =============================================================================
# 2. Exact PyTorch References (CPU/FP64-Safe for Parity & Gradcheck)
# =============================================================================


def distractor_loss_v2_pytorch(
    mask_logits: torch.Tensor,
    target_masks: torch.Tensor,
    distractor_mask: torch.Tensor,
    *,
    valid_frame_mask: torch.Tensor | None = None,
    ignore_pixel_mask: torch.Tensor | None = None,
    sample_weights: torch.Tensor | None = None,
    margin: float = 0.5,
    gamma: float = 1.0,
    guard_radius: int = 2,
    min_pixels: float = 4.0,
    topk: int = 512,
    topk_frac: float = 0.5,
    slice_prop: bool = True,
) -> torch.Tensor:
    """Exact PyTorch reference for Gen 9 `L_dist` v2 (`(1-topk_frac)*Mean + topk_frac*TopK(k=512)`)."""
    dt = torch.float64 if mask_logits.dtype == torch.float64 else torch.float32
    z = _norm_5d_prop(mask_logits).to(dt)
    y = _norm_5d_prop(target_masks).float()
    s = _norm_5d_prop(distractor_mask).float()

    bsz, t_full, _, h, w = z.shape
    if slice_prop:
        if t_full <= 1:
            return z.sum() * 0.0
        z = z[:, 1:].contiguous()
        y = y[:, 1:].contiguous()
        s = s[:, 1:].contiguous()
    t_sub = int(z.shape[1])
    if t_sub == 0:
        return z.sum() * 0.0
    dev = z.device

    if y.shape[-2:] != (h, w):
        y = F.interpolate(y.reshape(bsz * t_sub, 1, y.shape[-2], y.shape[-1]), size=(h, w), mode="nearest").reshape(bsz, t_sub, 1, h, w)
    if s.shape[-2:] != (h, w):
        s = F.interpolate(s.reshape(bsz * t_sub, 1, s.shape[-2], s.shape[-1]), size=(h, w), mode="nearest").reshape(bsz, t_sub, 1, h, w)

    vf, sw = _prepare_vf_sw(bsz, t_full, t_sub, slice_prop, valid_frame_mask, sample_weights, dev)
    vf = vf.to(dt)
    sw = sw.to(dt)
    with torch.no_grad():
        r = max(0, int(guard_radius))
        if r > 0:
            y_guard = F.max_pool2d(
                (y > 0.5).float().reshape(bsz * t_sub, 1, h, w),
                kernel_size=2 * r + 1,
                stride=1,
                padding=r,
            ).reshape(bsz, t_sub, 1, h, w)
        else:
            y_guard = (y > 0.5).float()
        d_clean = (s > 0.5).float() * (1.0 - y_guard)
        if ignore_pixel_mask is not None:
            ign = _norm_5d_prop(ignore_pixel_mask).to(device=dev, dtype=torch.float32)
            if slice_prop and ign.shape[1] == t_full:
                ign = ign[:, 1:]
            elif ign.shape[1] > t_sub:
                ign = ign[:, :t_sub]
            if ign.shape[-2:] != (h, w):
                ign = F.interpolate(
                    ign.reshape(bsz * t_sub, 1, ign.shape[-2], ign.shape[-1]),
                    size=(h, w),
                    mode="nearest",
                ).reshape(bsz, t_sub, 1, h, w)
            v_pix = 1.0 - ign.clamp(0.0, 1.0)
            d_clean = d_clean * (v_pix > 0.5).float()
            has_valid_pix = (v_pix.sum(dim=(2, 3, 4)) > 0.0).to(dt) * vf
        else:
            has_valid_pix = vf
        d_clean = d_clean.to(dt)
        d_area = d_clean.sum(dim=(2, 3, 4))  # (B, t_sub)
        min_px = max(1.0, float(min_pixels))
        has_dist = (d_area >= min_px).to(dt)

    probs = torch.sigmoid(z)
    ell_pix = probs.pow(float(gamma)) * F.softplus(z + float(margin))
    frame_mean = (d_clean * ell_pix).sum(dim=(2, 3, 4)) / d_area.clamp(min=min_px)

    tf_w = float(topk_frac)
    k_val = int(topk)
    if tf_w > 0.0 and k_val > 0:
        hw = h * w
        k_eff = min(k_val, hw)
        ell_flat = ell_pix.reshape(bsz, t_sub, hw)
        d_flat = d_clean.reshape(bsz, t_sub, hw)
        masked_ell = ell_flat.masked_fill(d_flat <= 0.5, -1.0)
        top_vals, _ = torch.topk(masked_ell, k=k_eff, dim=-1)
        top_vals_pos = top_vals.clamp_min(0.0)
        topk_den = d_area.clamp(min=min_px, max=float(k_eff))
        frame_topk = top_vals_pos.sum(dim=-1) / topk_den
        frame_dist = (1.0 - tf_w) * frame_mean + tf_w * frame_topk
    else:
        frame_dist = frame_mean

    fw = has_valid_pix * sw.view(bsz, 1)
    w_tot = fw.sum().clamp(min=1.0)
    any_valid = (fw.sum() > 0.0).to(dt)
    return ((frame_dist * has_dist * fw).sum() / w_tot) * any_valid


def temporal_flicker_loss_pytorch(
    mask_logits: torch.Tensor,
    target_masks: torch.Tensor,
    *,
    occ_logits: torch.Tensor | None = None,
    valid_frame_mask: torch.Tensor | None = None,
    ignore_pixel_mask: torch.Tensor | None = None,
    sample_weights: torch.Tensor | None = None,
    halo_radius: int = 3,
    min_pair_pixels: float = 16.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact PyTorch reference for Gen 9 `L_flicker` (`mask_flicker`, `occ_flicker`) on `t = 2..T-1`."""
    dt = torch.float64 if mask_logits.dtype == torch.float64 else torch.float32
    z = _norm_5d_prop(mask_logits).to(dt)
    y = _norm_5d_prop(target_masks).float()
    bsz, t_full, _, h, w = z.shape
    zero = z.sum() * 0.0
    if t_full <= 2:
        return zero, (occ_logits.to(dt).sum() * 0.0 if occ_logits is not None else zero)

    dev = z.device
    z_prop = z[:, 1:]  # (B, T-1, 1, H, W)
    y_prop = y[:, 1:]
    if y_prop.shape[-2:] != (h, w):
        y_prop = F.interpolate(
            y_prop.reshape(bsz * (t_full - 1), 1, y_prop.shape[-2], y_prop.shape[-1]),
            size=(h, w),
            mode="nearest",
        ).reshape(bsz, t_full - 1, 1, h, w)

    if valid_frame_mask is None:
        vf = torch.ones((bsz, t_full - 1), dtype=dt, device=dev)
    else:
        vf_in = valid_frame_mask.to(device=dev, dtype=dt)
        vf = vf_in[:, 1:] if vf_in.shape[1] == t_full else vf_in[:, : t_full - 1]
    sw = (
        torch.ones((bsz,), dtype=dt, device=dev)
        if sample_weights is None
        else sample_weights.to(device=dev, dtype=dt).reshape(bsz)
    )

    with torch.no_grad():
        y_bin = (y_prop > 0.5).float()
        y_prev = y_bin[:, :-1]
        y_curr = y_bin[:, 1:]
        same_gt = (y_curr == y_prev).float()
        y_union = torch.maximum(y_curr, y_prev)
        r = max(0, int(halo_radius))
        if r > 0:
            roi = F.max_pool2d(
                y_union.reshape(bsz * (t_full - 2), 1, h, w),
                kernel_size=2 * r + 1,
                stride=1,
                padding=r,
            ).reshape(bsz, t_full - 2, 1, h, w)
        else:
            roi = y_union

        if ignore_pixel_mask is not None:
            ign = _norm_5d_prop(ignore_pixel_mask).to(device=dev, dtype=torch.float32)
            ign_prop = ign[:, 1:] if ign.shape[1] == t_full else ign[:, : t_full - 1]
            if ign_prop.shape[-2:] != (h, w):
                ign_prop = F.interpolate(
                    ign_prop.reshape(bsz * (t_full - 1), 1, ign_prop.shape[-2], ign_prop.shape[-1]),
                    size=(h, w),
                    mode="nearest",
                ).reshape(bsz, t_full - 1, 1, h, w)
            pv = 1.0 - ign_prop.clamp(0.0, 1.0)
            pv_pair = (pv[:, 1:] > 0.5).float() * (pv[:, :-1] > 0.5).float()
        else:
            pv_pair = torch.ones_like(same_gt)

        m_pair = (same_gt * roi * pv_pair).to(dt)
        pair_cnt = m_pair.sum(dim=(2, 3, 4))  # (B, T-2)
        min_px = max(1.0, float(min_pair_pixels))
        v_pair = vf[:, 1:] * vf[:, :-1] * sw.view(bsz, 1)
        w_pair = v_pair * (pair_cnt >= min_px).to(dt)

    p_prop = torch.sigmoid(z_prop)
    diff_sq = (p_prop[:, 1:] - p_prop[:, :-1]).square()
    frame_flick = (m_pair * diff_sq).sum(dim=(2, 3, 4)) / pair_cnt.clamp(min=min_px)
    w_sum = w_pair.sum()
    mask_flicker = ((frame_flick * w_pair).sum() / w_sum.clamp(min=1.0)) * (w_sum > 0.0).to(dt)

    if occ_logits is None:
        occ_flicker = zero
    else:
        dt_o = torch.float64 if occ_logits.dtype == torch.float64 else dt
        occ_f = occ_logits.to(dt_o).reshape(bsz, t_full)[:, 1:]
        with torch.no_grad():
            gt_vis = (y_bin.sum(dim=(2, 3, 4)) > 0.5).to(dt_o)  # (B, T-1)
            same_vis = (gt_vis[:, 1:] == gt_vis[:, :-1]).to(dt_o)
            v_pair_o = v_pair.to(dt_o)
        p_occ = torch.sigmoid(occ_f)
        occ_diff_sq = (p_occ[:, 1:] - p_occ[:, :-1]).square()
        v_sum = v_pair_o.sum()
        occ_flicker = ((v_pair_o * same_vis * occ_diff_sq).sum() / v_sum.clamp(min=1.0)) * (v_sum > 0.0).to(dt_o)

    return mask_flicker, occ_flicker


def _downsample_s16_tiny_safe(
    mask_5d: torch.Tensor,
    hp: int,
    wp: int,
    *,
    rescue_min_px: float = 4.0,
) -> torch.Tensor:
    """Tiny-preserving `s=16` downsample (`area` + `max_pool` rescue when full-res sum >= 4)."""
    bsz, t_len, _, h, w = mask_5d.shape
    m_bin = (mask_5d.float() > 0.5).float()
    flat = m_bin.reshape(bsz * t_len, 1, h, w)
    if (h, w) == (hp, wp):
        return flat.reshape(bsz, t_len, hp * wp)
    area_s16 = F.interpolate(flat, size=(hp, wp), mode="area")
    max_s16 = F.adaptive_max_pool2d(flat, output_size=(hp, wp))
    full_sum = flat.sum(dim=(2, 3), keepdim=True)
    area_sum = area_s16.sum(dim=(2, 3), keepdim=True)
    need_rescue = (full_sum >= float(rescue_min_px)) & (area_sum < 1e-4)
    out = torch.where(need_rescue, max_s16, area_s16)
    return out.reshape(bsz, t_len, hp * wp)


def _align_ignore_5d_full(ignore_pixel_mask: torch.Tensor, t_full: int, device: torch.device) -> torch.Tensor:
    ign_5d = _norm_5d_prop(ignore_pixel_mask).to(device=device, dtype=torch.float32)
    if ign_5d.shape[1] == t_full:
        return ign_5d
    if ign_5d.shape[1] == t_full - 1:
        z0 = torch.zeros_like(ign_5d[:, :1])
        return torch.cat([z0, ign_5d], dim=1)
    return ign_5d[:, :t_full]


def sibling_proto_loss_pytorch(
    q: torch.Tensor,
    k: torch.Tensor,
    target_masks: torch.Tensor,
    distractor_mask: torch.Tensor,
    *,
    hw: tuple[int, int] | None = None,
    valid_frame_mask: torch.Tensor | None = None,
    ignore_pixel_mask: torch.Tensor | None = None,
    sample_weights: torch.Tensor | None = None,
    tau_same: float = 0.25,
    tau_anc: float = 0.20,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Exact PyTorch reference for Gen 9 `L_proto` (`gen9_mevisv2_coco_and_loss_frontier.md` §3.1)."""
    dt = torch.float64 if (q.dtype == torch.float64 or k.dtype == torch.float64) else torch.float32
    qf = q.to(dt)
    kf = k.to(dt)
    bsz, t_full, n_tok, c_dim = qf.shape
    if kf.ndim == 3:
        kf = kf.unsqueeze(1)
    if t_full <= 1:
        return qf.sum() * 0.0 + kf.sum() * 0.0

    dev = qf.device
    if hw is not None:
        hp, wp = int(hw[0]), int(hw[1])
    else:
        s = int(round(math.sqrt(n_tok)))
        assert s * s == n_tok, f"Non-square N={n_tok} requires explicit hw=(Hp, Wp)"
        hp, wp = s, s
    assert hp * wp == n_tok

    y_5d = _norm_5d_prop(target_masks).to(device=dev)
    d_5d = _norm_5d_prop(distractor_mask).to(device=dev)
    vf, sw = _prepare_vf_sw(bsz, t_full, t_full - 1, True, valid_frame_mask, sample_weights, dev)
    vf = vf.to(dt)
    sw = sw.to(dt)

    with torch.no_grad():
        y_s16 = _downsample_s16_tiny_safe(y_5d, hp, wp)  # (B, T, N)
        d_s16 = _downsample_s16_tiny_safe(d_5d, hp, wp)  # (B, T, N)
        if ignore_pixel_mask is not None:
            ign_5d = _align_ignore_5d_full(ignore_pixel_mask, t_full, dev)
            ign_s16 = F.interpolate(
                ign_5d.reshape(bsz * t_full, 1, ign_5d.shape[-2], ign_5d.shape[-1]),
                size=(hp, wp),
                mode="area",
            ).reshape(bsz, t_full, n_tok)
            valid_cell = (ign_s16 < 0.5).float()
            y_s16 = y_s16 * valid_cell
            d_s16 = d_s16 * valid_cell
        d_s16 = d_s16 * (y_s16 < 0.25).float()

        y0 = y_s16[:, 0].to(dt)      # (B, N)
        yt = y_s16[:, 1:].to(dt)     # (B, T-1, N)
        dt_w = d_s16[:, 1:].to(dt)   # (B, T-1, N)

        vis_anc = (y0.sum(dim=-1) > 1e-4).to(dt).unsqueeze(1)  # (B, 1)
        vis_tgt = (yt.sum(dim=-1) > 1e-4).to(dt)               # (B, T-1)
        vis_sib = (dt_w.sum(dim=-1) > 1e-4).to(dt)             # (B, T-1)

    # Masked L2-normalized prototypes
    u_k0 = torch.einsum("bn,bnc->bc", y0, kf[:, 0])
    k0_hat = u_k0 / u_k0.norm(dim=-1, keepdim=True).clamp_min(float(eps))  # (B, C)

    u_qt = torch.einsum("btn,btnc->btc", yt, qf[:, 1:])
    qt_hat = u_qt / u_qt.norm(dim=-1, keepdim=True).clamp_min(float(eps))  # (B, T-1, C)

    u_qs = torch.einsum("btn,btnc->btc", dt_w, qf[:, 1:])
    qs_hat = u_qs / u_qs.norm(dim=-1, keepdim=True).clamp_min(float(eps))  # (B, T-1, C)

    cos_same = (qt_hat * qs_hat).sum(dim=-1)                              # (B, T-1)
    cos_anc = (k0_hat.unsqueeze(1) * qs_hat).sum(dim=-1)                  # (B, T-1)

    ell_same = F.relu(cos_same - float(tau_same)).square()
    ell_anc = F.relu(cos_anc - float(tau_anc)).square()

    frame_loss = 0.5 * (vis_tgt * vis_sib) * ell_same + 0.5 * (vis_anc * vis_sib) * ell_anc
    fw = vf * sw.view(bsz, 1)
    w_tot = fw.sum().clamp(min=1.0)
    any_valid = (fw.sum() > 0.0).to(dt)
    return ((frame_loss * fw).sum() / w_tot) * any_valid


# =============================================================================
# 3. Pure-Triton 3.9 Kernels: `L_dist` v2 (Separable Guard + 20-Bit SMEM Radix Top-K)
# =============================================================================

if _HAS_TRITON:

    @triton.jit
    def _g9_f2mono(x):
        """Strict order-preserving float32 -> uint32 monotone bijection (NaN-free positive/signed)."""
        bits = x.to(tl.uint32, bitcast=True)
        sign = bits >> tl.full(bits.shape, 31, tl.uint32)
        mask = tl.where(
            sign != 0,
            tl.full(bits.shape, 0xFFFFFFFF, tl.uint32),
            tl.full(bits.shape, 0x80000000, tl.uint32),
        )
        return bits ^ mask

    @triton.jit
    def _g9_mono2f(u):
        top = u >> tl.full(u.shape, 31, tl.uint32)
        mask = tl.where(
            top != 0,
            tl.full(u.shape, 0x80000000, tl.uint32),
            tl.full(u.shape, 0xFFFFFFFF, tl.uint32),
        )
        return (u ^ mask).to(tl.float32, bitcast=True)

    @triton.jit
    def _g9_softplus(x):
        ax = tl.abs(x)
        return tl.maximum(x, 0.0) + tl.log(1.0 + tl.exp(-ax))

    @triton.jit
    def _g9_dist_ell_and_deriv(z, margin, gamma, GAMMA_MODE: tl.constexpr):
        p = tl.sigmoid(z)
        sp = _g9_softplus(z + margin)
        if GAMMA_MODE == 1:
            pg = p
            d_ell = p * ((1.0 - p) * sp + tl.sigmoid(z + margin))
        elif GAMMA_MODE == 0:
            pg = tl.full(z.shape, 1.0, tl.float32)
            d_ell = tl.sigmoid(z + margin)
        else:
            pg = tl.exp(gamma * tl.log(tl.maximum(p, 1e-12)))
            d_ell = pg * (gamma * (1.0 - p) * sp + tl.sigmoid(z + margin))
        ell = pg * sp
        return ell, d_ell

    # --- Separable (2R+1) Target Guard -> Compact uint8 `d_clean` (Pass H + Pass V) ---

    @triton.jit
    def _g9_guard_h_kernel(
        y_ptr,
        tmp_ptr,
        H,
        W,
        T_sub,
        stride_yb,
        stride_yt,
        stride_yh,
        stride_yw,
        R: tl.constexpr,
        BH: tl.constexpr,
        BW: tl.constexpr,
    ):
        px = tl.program_id(0)
        py = tl.program_id(1)
        pf = tl.program_id(2)
        b = pf // T_sub
        t = pf - b * T_sub
        h_offs = py * BH + tl.arange(0, BH)
        w_offs = px * BW + tl.arange(0, BW)
        mh = h_offs < H
        mw = w_offs < W
        y_base = y_ptr + b * stride_yb + t * stride_yt

        acc = tl.zeros((BH, BW), dtype=tl.int32)
        for dx in tl.static_range(-R, R + 1):
            wx = w_offs + dx
            m = mh[:, None] & (wx[None, :] >= 0) & (wx[None, :] < W)
            yv = tl.load(y_base + h_offs[:, None] * stride_yh + wx[None, :] * stride_yw, mask=m, other=0.0).to(tl.float32)
            acc = acc | (yv > 0.5).to(tl.int32)

        out_off = pf.to(tl.int64) * (H * W) + h_offs[:, None].to(tl.int64) * W + w_offs[None, :].to(tl.int64)
        tl.store(tmp_ptr + out_off, acc.to(tl.uint8), mask=mh[:, None] & mw[None, :])

    @triton.jit
    def _g9_dist_v2_p1_kernel(
        z_ptr,
        s_ptr,
        tmp_y_ptr,
        ign_ptr,
        dclean_ptr,
        tile_darea_ptr,
        tile_ell_ptr,
        tile_vpix_ptr,
        hist1_ptr,
        H,
        W,
        T_sub,
        N_TILES,
        margin,
        gamma,
        stride_zb,
        stride_zt,
        stride_zh,
        stride_zw,
        stride_sb,
        stride_st,
        stride_sh,
        stride_sw,
        stride_ib,
        stride_it,
        stride_ih,
        stride_iw,
        R: tl.constexpr,
        HAS_IGN: tl.constexpr,
        DO_TOPK: tl.constexpr,
        GAMMA_MODE: tl.constexpr,
        BH: tl.constexpr,
        BW: tl.constexpr,
    ):
        """Fuses vertical target guard + `d_clean` uint8 write + on-the-fly focal softplus + SMEM 1024-bin L1 hist!"""
        px = tl.program_id(0)
        py = tl.program_id(1)
        pf = tl.program_id(2)
        ntx = tl.cdiv(W, BW)
        tile_id = py * ntx + px
        b = pf // T_sub
        t = pf - b * T_sub

        h_offs = py * BH + tl.arange(0, BH)
        w_offs = px * BW + tl.arange(0, BW)
        mh = h_offs < H
        mw = w_offs < W
        m_in = mh[:, None] & mw[None, :]

        # Vertical (2R+1) dilation of horizontal-dilated target
        tmp_base = tmp_y_ptr + pf.to(tl.int64) * (H * W)
        y_g = tl.zeros((BH, BW), dtype=tl.int32)
        for dy in tl.static_range(-R, R + 1):
            hy = h_offs + dy
            m_y = (hy[:, None] >= 0) & (hy[:, None] < H) & mw[None, :]
            v = tl.load(tmp_base + hy[:, None].to(tl.int64) * W + w_offs[None, :].to(tl.int64), mask=m_y, other=0).to(tl.int32)
            y_g = y_g | v

        s_val = tl.load(
            s_ptr + b * stride_sb + t * stride_st + h_offs[:, None] * stride_sh + w_offs[None, :] * stride_sw,
            mask=m_in,
            other=0.0,
        ).to(tl.float32)
        if HAS_IGN:
            ign_val = tl.load(
                ign_ptr + b * stride_ib + t * stride_it + h_offs[:, None] * stride_ih + w_offs[None, :] * stride_iw,
                mask=m_in,
                other=1.0,
            ).to(tl.float32)
            v_pix = tl.where(m_in, 1.0 - tl.minimum(tl.maximum(ign_val, 0.0), 1.0), 0.0)
            v_ok = v_pix > 0.5
        else:
            v_pix = tl.where(m_in, 1.0, 0.0)
            v_ok = m_in

        is_clean = m_in & (s_val > 0.5) & (y_g == 0) & v_ok
        out_off = pf.to(tl.int64) * (H * W) + h_offs[:, None].to(tl.int64) * W + w_offs[None, :].to(tl.int64)
        tl.store(dclean_ptr + out_off, is_clean.to(tl.uint8), mask=m_in)

        t_off = pf.to(tl.int64) * N_TILES + tile_id.to(tl.int64)
        if HAS_IGN:
            tl.store(tile_vpix_ptr + t_off, tl.sum(v_pix))

        cnt_i = tl.sum(is_clean.to(tl.int32))
        if cnt_i == 0:
            tl.store(tile_darea_ptr + t_off, 0.0)
            tl.store(tile_ell_ptr + t_off, 0.0)
            return

        z_val = tl.load(
            z_ptr + b * stride_zb + t * stride_zt + h_offs[:, None] * stride_zh + w_offs[None, :] * stride_zw,
            mask=m_in,
            other=0.0,
        ).to(tl.float32)
        ell, _ = _g9_dist_ell_and_deriv(z_val, margin, gamma, GAMMA_MODE)
        ell_clean = tl.where(is_clean, ell, 0.0)

        tl.store(tile_darea_ptr + t_off, cnt_i.to(tl.float32))
        tl.store(tile_ell_ptr + t_off, tl.sum(ell_clean))

        if DO_TOPK:
            u_ell = _g9_f2mono(ell)
            bin1 = (u_ell >> tl.full(u_ell.shape, 22, tl.uint32)).to(tl.int32)
            b_flat = tl.reshape(bin1, (BH * BW,))
            m_flat = tl.reshape(is_clean, (BH * BW,))
            h_loc = tl.histogram(b_flat, _NBINS_C, mask=m_flat)
            b_idx = tl.arange(0, _NBINS_C)
            tl.atomic_add(hist1_ptr + pf.to(tl.int64) * _NBINS_C + b_idx, h_loc, mask=h_loc > 0)

    @triton.jit
    def _g9_dist_v2_resolve_l1_kernel(
        tile_darea_ptr,
        tile_ell_ptr,
        tile_vpix_ptr,
        hist1_ptr,
        vf_ptr,
        sw_ptr,
        meta_f_ptr,
        meta_i_ptr,
        T_sub,
        N_TILES,
        min_pixels,
        topk_k,
        HAS_IGN: tl.constexpr,
        DO_TOPK: tl.constexpr,
        BLOCK_T: tl.constexpr,
    ):
        """Deterministic tile reduction + 1024-bin L1 radix pivot (1 CTA per frame, 0 FP atomics!)."""
        pf = tl.program_id(0)
        b = pf // T_sub
        d_area = 0.0
        ell_sum = 0.0
        v_sum = 0.0
        base = pf.to(tl.int64) * N_TILES
        for t0 in range(0, N_TILES, BLOCK_T):
            offs = t0 + tl.arange(0, BLOCK_T)
            m = offs < N_TILES
            d_area += tl.sum(tl.load(tile_darea_ptr + base + offs, mask=m, other=0.0))
            ell_sum += tl.sum(tl.load(tile_ell_ptr + base + offs, mask=m, other=0.0))
            if HAS_IGN:
                v_sum += tl.sum(tl.load(tile_vpix_ptr + base + offs, mask=m, other=0.0))

        vf_val = tl.load(vf_ptr + pf)
        sw_val = tl.load(sw_ptr + b)
        has_vp = (v_sum > 0.0).to(tl.float32) * vf_val if HAS_IGN else vf_val
        fw = has_vp * sw_val
        has_dist = (d_area >= min_pixels).to(tl.float32)

        # meta_f[pf, 8]: 0=d_area, 1=ell_sum, 2=fw, 3=has_dist, 4=frame_loss, 5=alpha_tie, 6=topk_den, 7=unused
        # meta_i[pf, 4]: 0=mode(0=skip,1=all_in_topk,2=need_l2), 1=b1, 2=k_rem1, 3=tau20
        mf = meta_f_ptr + pf.to(tl.int64) * 8
        mi = meta_i_ptr + pf.to(tl.int64) * 4
        tl.store(mf + 0, d_area)
        tl.store(mf + 1, ell_sum)
        tl.store(mf + 2, fw)
        tl.store(mf + 3, has_dist)

        if (not DO_TOPK) or (has_dist == 0.0) or (fw == 0.0):
            tl.store(mi + 0, 0)
            tl.store(mi + 1, 0)
            tl.store(mi + 2, 0)
            tl.store(mi + 3, 0)
            tl.store(mf + 5, 0.0)
            tl.store(mf + 6, tl.maximum(min_pixels, d_area))
            return

        if d_area <= topk_k:
            # Every clean sibling pixel is inside Top-K -> skip L2 pass completely!
            tl.store(mi + 0, 1)
            tl.store(mi + 1, 0)
            tl.store(mi + 2, 0)
            tl.store(mi + 3, 0)
            tl.store(mf + 5, 1.0)
            tl.store(mf + 6, tl.maximum(min_pixels, d_area))
            return

        bins = tl.arange(0, _NBINS_C)
        rev = (_NBINS_C - 1) - bins
        h1 = tl.load(hist1_ptr + pf.to(tl.int64) * _NBINS_C + rev)
        csum = tl.cumsum(h1, axis=0)
        # First reversed index where csum >= topk_k
        ge = (csum >= topk_k).to(tl.int32)
        first_rev = tl.min(tl.where(ge != 0, bins, _NBINS_C))
        b1 = (_NBINS_C - 1) - first_rev
        above = tl.sum(tl.where(bins < first_rev, h1, 0))
        k_rem1 = topk_k - above

        tl.store(mi + 0, 2)
        tl.store(mi + 1, b1)
        tl.store(mi + 2, k_rem1)
        tl.store(mi + 3, 0)
        tl.store(mf + 6, topk_k.to(tl.float32))

    @triton.jit
    def _g9_dist_v2_p2_l2_kernel(
        z_ptr,
        dclean_ptr,
        meta_i_ptr,
        tile_above_ptr,
        hist2_ptr,
        H,
        W,
        T_sub,
        N_TILES,
        margin,
        gamma,
        stride_zb,
        stride_zt,
        stride_zh,
        stride_zw,
        GAMMA_MODE: tl.constexpr,
        BH: tl.constexpr,
        BW: tl.constexpr,
    ):
        """Level-2 10-bit SMEM histogram + exact above-pivot sum (runs ONLY on frames with d_area > topk)."""
        px = tl.program_id(0)
        py = tl.program_id(1)
        pf = tl.program_id(2)
        mi = meta_i_ptr + pf.to(tl.int64) * 4
        if tl.load(mi + 0) != 2:
            return
        b1 = tl.load(mi + 1)
        ntx = tl.cdiv(W, BW)
        tile_id = py * ntx + px
        b = pf // T_sub
        t = pf - b * T_sub

        h_offs = py * BH + tl.arange(0, BH)
        w_offs = px * BW + tl.arange(0, BW)
        m_in = (h_offs[:, None] < H) & (w_offs[None, :] < W)
        off = pf.to(tl.int64) * (H * W) + h_offs[:, None].to(tl.int64) * W + w_offs[None, :].to(tl.int64)
        is_clean = tl.load(dclean_ptr + off, mask=m_in, other=0) != 0
        if tl.sum(is_clean.to(tl.int32)) == 0:
            tl.store(tile_above_ptr + pf.to(tl.int64) * N_TILES + tile_id.to(tl.int64), 0.0)
            return

        z_val = tl.load(
            z_ptr + b * stride_zb + t * stride_zt + h_offs[:, None] * stride_zh + w_offs[None, :] * stride_zw,
            mask=m_in,
            other=0.0,
        ).to(tl.float32)
        ell, _ = _g9_dist_ell_and_deriv(z_val, margin, gamma, GAMMA_MODE)
        u_ell = _g9_f2mono(ell)
        bin1 = (u_ell >> tl.full(u_ell.shape, 22, tl.uint32)).to(tl.int32)
        above_sum = tl.sum(tl.where(is_clean & (bin1 > b1), ell, 0.0))
        tl.store(tile_above_ptr + pf.to(tl.int64) * N_TILES + tile_id.to(tl.int64), above_sum)

        in_b1 = is_clean & (bin1 == b1)
        if tl.sum(in_b1.to(tl.int32)) > 0:
            bin2 = ((u_ell >> tl.full(u_ell.shape, 12, tl.uint32)) & tl.full(u_ell.shape, 1023, tl.uint32)).to(tl.int32)
            h_loc = tl.histogram(tl.reshape(bin2, (BH * BW,)), _NBINS_C, mask=tl.reshape(in_b1, (BH * BW,)))
            b_idx = tl.arange(0, _NBINS_C)
            tl.atomic_add(hist2_ptr + pf.to(tl.int64) * _NBINS_C + b_idx, h_loc, mask=h_loc > 0)

    @triton.jit
    def _g9_dist_v2_resolve_l2_kernel(
        meta_f_ptr,
        meta_i_ptr,
        tile_above_ptr,
        hist2_ptr,
        N_TILES,
        min_pixels,
        topk_frac,
        DO_TOPK: tl.constexpr,
        BLOCK_T: tl.constexpr,
    ):
        """Analytical 20-bit L2 resolve (`11` mantissa bits) computing exact `frame_loss`, `tau20`, & `alpha_tie`."""
        pf = tl.program_id(0)
        mf = meta_f_ptr + pf.to(tl.int64) * 8
        mi = meta_i_ptr + pf.to(tl.int64) * 4

        d_area = tl.load(mf + 0)
        ell_sum = tl.load(mf + 1)
        has_dist = tl.load(mf + 3)
        mode = tl.load(mi + 0)

        mean_den = tl.maximum(min_pixels, d_area)
        frame_mean = ell_sum / mean_den

        if (not DO_TOPK) or (has_dist == 0.0) or (mode == 0):
            tl.store(mf + 4, frame_mean * has_dist)
            return

        if mode == 1:
            # d_area <= topk -> TopK == Mean!
            tl.store(mf + 4, frame_mean)
            return

        # mode == 2: exact above-b1 sum + L2 10-bit sub-bin midpoint sum (exact to 11 mantissa bits!)
        b1 = tl.load(mi + 1)
        k_rem1 = tl.load(mi + 2)
        above_b1_sum = 0.0
        base = pf.to(tl.int64) * N_TILES
        for t0 in range(0, N_TILES, BLOCK_T):
            offs = t0 + tl.arange(0, BLOCK_T)
            m = offs < N_TILES
            above_b1_sum += tl.sum(tl.load(tile_above_ptr + base + offs, mask=m, other=0.0))

        bins = tl.arange(0, _NBINS_C)
        rev = (_NBINS_C - 1) - bins
        h2 = tl.load(hist2_ptr + pf.to(tl.int64) * _NBINS_C + rev)
        csum2 = tl.cumsum(h2, axis=0)
        ge2 = (csum2 >= k_rem1).to(tl.int32)
        first_rev2 = tl.min(tl.where(ge2 != 0, bins, _NBINS_C))
        b2 = (_NBINS_C - 1) - first_rev2
        above2_cnt = tl.sum(tl.where(bins < first_rev2, h2, 0))
        k_rem2 = k_rem1 - above2_cnt
        cnt_b2 = tl.sum(tl.where(bins == first_rev2, h2, 0))
        alpha_tie = tl.where(cnt_b2 > 0, k_rem2.to(tl.float32) / tl.maximum(cnt_b2.to(tl.float32), 1.0), 0.0)
        alpha_tie = tl.minimum(tl.maximum(alpha_tie, 0.0), 1.0)

        # Midpoint value for every sub-bin in b1 (bits [12..21] + midpoint 0x800)
        b1_u = tl.full((_NBINS_C,), b1, tl.int32).to(tl.uint32)
        rev_u = rev.to(tl.uint32)
        u_mid = (
            (b1_u << tl.full((_NBINS_C,), 22, tl.uint32))
            | (rev_u << tl.full((_NBINS_C,), 12, tl.uint32))
            | tl.full((_NBINS_C,), 0x800, tl.uint32)
        )
        v_mid = _g9_mono2f(u_mid)
        above_b2_sum = tl.sum(tl.where(bins < first_rev2, h2.to(tl.float32) * v_mid, 0.0))
        tie_val = tl.sum(tl.where(bins == first_rev2, v_mid, 0.0))
        topk_sum = above_b1_sum + above_b2_sum + k_rem2.to(tl.float32) * tie_val

        topk_den = tl.load(mf + 6)
        frame_topk = topk_sum / tl.maximum(topk_den, 1.0)
        frame_loss = (1.0 - topk_frac) * frame_mean + topk_frac * frame_topk
        tau20 = (b1 << 10) | b2
        tl.store(mi + 3, tau20)
        tl.store(mf + 4, frame_loss)
        tl.store(mf + 5, alpha_tie)

    @triton.jit
    def _g9_dist_v2_sum_frames_kernel(
        meta_f_ptr,
        loss_out_ptr,
        w_tot_out_ptr,
        N_frames,
        BLOCK_F: tl.constexpr,
        MULTI_PASS_F: tl.constexpr,
    ):
        """Exact `W_tot`-normalized frame reduction supporting arbitrary `N_frames > 1024` via `MULTI_PASS_F`!"""
        num = 0.0
        w_sum = 0.0
        if MULTI_PASS_F:
            for f0 in range(0, N_frames, BLOCK_F):
                offs = f0 + tl.arange(0, BLOCK_F)
                m = offs < N_frames
                fw = tl.load(meta_f_ptr + offs.to(tl.int64) * 8 + 2, mask=m, other=0.0)
                hd = tl.load(meta_f_ptr + offs.to(tl.int64) * 8 + 3, mask=m, other=0.0)
                fl = tl.load(meta_f_ptr + offs.to(tl.int64) * 8 + 4, mask=m, other=0.0)
                num += tl.sum(fl * hd * fw)
                w_sum += tl.sum(fw)
        else:
            offs = tl.arange(0, BLOCK_F)
            m = offs < N_frames
            fw = tl.load(meta_f_ptr + offs.to(tl.int64) * 8 + 2, mask=m, other=0.0)
            hd = tl.load(meta_f_ptr + offs.to(tl.int64) * 8 + 3, mask=m, other=0.0)
            fl = tl.load(meta_f_ptr + offs.to(tl.int64) * 8 + 4, mask=m, other=0.0)
            num = tl.sum(fl * hd * fw)
            w_sum = tl.sum(fw)
        any_v = (w_sum > 0.0).to(tl.float32)
        w_tot = tl.maximum(w_sum, 1.0)
        tl.store(loss_out_ptr, (num / w_tot) * any_v)
        tl.store(w_tot_out_ptr, tl.where(w_sum > 0.0, 1.0 / w_tot, 0.0))

    @triton.jit
    def _g9_dist_v2_bwd_kernel(
        z_ptr,
        dclean_ptr,
        meta_f_ptr,
        meta_i_ptr,
        inv_wtot_ptr,
        grad_out_ptr,
        dz_ptr,
        H,
        W,
        T_sub,
        margin,
        gamma,
        min_pixels,
        topk_frac,
        stride_zb,
        stride_zt,
        stride_zh,
        stride_zw,
        stride_dzb,
        stride_dzt,
        stride_dzh,
        stride_dzw,
        DO_TOPK: tl.constexpr,
        GAMMA_MODE: tl.constexpr,
        BH: tl.constexpr,
        BW: tl.constexpr,
    ):
        """1-pass zero-atomic coalesced backward directly into native-dtype `d_mask_logits`!"""
        px = tl.program_id(0)
        py = tl.program_id(1)
        pf = tl.program_id(2)
        mf = meta_f_ptr + pf.to(tl.int64) * 8
        mi = meta_i_ptr + pf.to(tl.int64) * 4

        fw = tl.load(mf + 2)
        hd = tl.load(mf + 3)
        inv_w = tl.load(inv_wtot_ptr)
        g_out = tl.load(grad_out_ptr)
        frame_scale = g_out * inv_w * fw * hd

        b = pf // T_sub
        t = pf - b * T_sub
        h_offs = py * BH + tl.arange(0, BH)
        w_offs = px * BW + tl.arange(0, BW)
        m_in = (h_offs[:, None] < H) & (w_offs[None, :] < W)
        dz_base = dz_ptr + b * stride_dzb + t * stride_dzt + h_offs[:, None] * stride_dzh + w_offs[None, :] * stride_dzw

        if frame_scale == 0.0:
            tl.store(dz_base, tl.zeros((BH, BW), dtype=dz_ptr.dtype.element_ty), mask=m_in)
            return

        off = pf.to(tl.int64) * (H * W) + h_offs[:, None].to(tl.int64) * W + w_offs[None, :].to(tl.int64)
        is_clean = tl.load(dclean_ptr + off, mask=m_in, other=0) != 0
        if tl.sum(is_clean.to(tl.int32)) == 0:
            tl.store(dz_base, tl.zeros((BH, BW), dtype=dz_ptr.dtype.element_ty), mask=m_in)
            return

        z_val = tl.load(
            z_ptr + b * stride_zb + t * stride_zt + h_offs[:, None] * stride_zh + w_offs[None, :] * stride_zw,
            mask=m_in,
            other=0.0,
        ).to(tl.float32)
        ell, d_ell = _g9_dist_ell_and_deriv(z_val, margin, gamma, GAMMA_MODE)

        d_area = tl.load(mf + 0)
        mean_den = tl.maximum(min_pixels, d_area)
        if not DO_TOPK:
            pix_w = tl.full((BH, BW), 1.0 / mean_den, tl.float32)
        else:
            mode = tl.load(mi + 0)
            if mode == 1:
                pix_w = tl.full((BH, BW), 1.0 / mean_den, tl.float32)
            else:
                tau20 = tl.load(mi + 3)
                alpha_tie = tl.load(mf + 5)
                topk_den = tl.maximum(tl.load(mf + 6), 1.0)
                u20 = (_g9_f2mono(ell) >> tl.full(ell.shape, 12, tl.uint32)).to(tl.int32)
                tk_sel = tl.where(u20 > tau20, 1.0, tl.where(u20 == tau20, alpha_tie, 0.0))
                pix_w = (1.0 - topk_frac) / mean_den + (topk_frac / topk_den) * tk_sel

        dz = tl.where(is_clean, frame_scale * pix_w * d_ell, 0.0).to(dz_ptr.dtype.element_ty)
        tl.store(dz_base, dz, mask=m_in)


# =============================================================================
# 4. Pure-Triton 3.9 Kernels: `L_flicker` (Zero-Atomic 2-Neighbor Backward!)
# =============================================================================

if _HAS_TRITON:

    @triton.jit
    def _g9_flicker_halo_h_kernel(
        y_ptr,
        tmp_ptr,
        gt_vis_ptr,
        H,
        W,
        T_prop,
        stride_yb,
        stride_yt,
        stride_yh,
        stride_yw,
        R: tl.constexpr,
        BH: tl.constexpr,
        BW: tl.constexpr,
    ):
        """Per-prop-frame horizontal `(2R+1)` dilation packing bit0=`y_bin` & bit1=`h_dil` + free `gt_vis`!"""
        px = tl.program_id(0)
        py = tl.program_id(1)
        pf = tl.program_id(2)  # b * T_prop + tp, full frame index = tp + 1
        b = pf // T_prop
        tp = pf - b * T_prop
        t_full = tp + 1
        h_offs = py * BH + tl.arange(0, BH)
        w_offs = px * BW + tl.arange(0, BW)
        mh = h_offs < H
        mw = w_offs < W
        y_base = y_ptr + b * stride_yb + t_full * stride_yt

        y_self = tl.zeros((BH, BW), dtype=tl.int32)
        h_dil = tl.zeros((BH, BW), dtype=tl.int32)
        for dx in tl.static_range(-R, R + 1):
            wx = w_offs + dx
            m = mh[:, None] & (wx[None, :] >= 0) & (wx[None, :] < W)
            yv = tl.load(y_base + h_offs[:, None] * stride_yh + wx[None, :] * stride_yw, mask=m, other=0.0).to(tl.float32)
            yb = (yv > 0.5).to(tl.int32)
            if dx == 0:
                y_self = yb
            h_dil = h_dil | yb

        if tl.sum(y_self) > 0:
            tl.atomic_max(gt_vis_ptr + pf, 1)

        packed = (y_self | (h_dil << 1)).to(tl.uint8)
        off = pf.to(tl.int64) * (H * W) + h_offs[:, None].to(tl.int64) * W + w_offs[None, :].to(tl.int64)
        tl.store(tmp_ptr + off, packed, mask=mh[:, None] & mw[None, :])

    @triton.jit
    def _g9_flicker_fwd_kernel(
        z_ptr,
        tmp_h_ptr,
        ign_ptr,
        mpair_ptr,
        tile_cnt_ptr,
        tile_dsq_ptr,
        H,
        W,
        T_pairs,
        N_TILES,
        stride_zb,
        stride_zt,
        stride_zh,
        stride_zw,
        stride_ib,
        stride_it,
        stride_ih,
        stride_iw,
        R: tl.constexpr,
        HAS_IGN: tl.constexpr,
        BH: tl.constexpr,
        BW: tl.constexpr,
    ):
        """Fuses vertical `(2R+1)` halo + `same_gt` from 1-byte packed `tmp_h` (0 FP32 `y` reads!) + `(p_t - p_{t-1})^2`!"""
        px = tl.program_id(0)
        py = tl.program_id(1)
        pp = tl.program_id(2)
        ntx = tl.cdiv(W, BW)
        tile_id = py * ntx + px
        b = pp // T_pairs
        tp = pp - b * T_pairs
        t_prop = T_pairs + 1
        pf_prev = b * t_prop + tp
        pf_curr = pf_prev + 1
        t_prev = tp + 1
        t_curr = tp + 2

        h_offs = py * BH + tl.arange(0, BH)
        w_offs = px * BW + tl.arange(0, BW)
        mh = h_offs < H
        mw = w_offs < W
        m_in = mh[:, None] & mw[None, :]

        hw64 = tl.cast(H, tl.int64) * tl.cast(W, tl.int64)
        base_p = tmp_h_ptr + pf_prev.to(tl.int64) * hw64
        base_c = tmp_h_ptr + pf_curr.to(tl.int64) * hw64
        roi = tl.zeros((BH, BW), dtype=tl.int32)
        yp_bit = tl.zeros((BH, BW), dtype=tl.int32)
        yc_bit = tl.zeros((BH, BW), dtype=tl.int32)
        for dy in tl.static_range(-R, R + 1):
            hy = h_offs + dy
            m_y = (hy[:, None] >= 0) & (hy[:, None] < H) & mw[None, :]
            row_off = hy[:, None].to(tl.int64) * W + w_offs[None, :].to(tl.int64)
            vp = tl.load(base_p + row_off, mask=m_y, other=0).to(tl.int32)
            vc = tl.load(base_c + row_off, mask=m_y, other=0).to(tl.int32)
            if dy == 0:
                yp_bit = vp & 1
                yc_bit = vc & 1
            roi = roi | ((vp | vc) & 2)

        same_gt = yp_bit == yc_bit

        if HAS_IGN:
            ip = tl.load(ign_ptr + b * stride_ib + tp * stride_it + h_offs[:, None] * stride_ih + w_offs[None, :] * stride_iw, mask=m_in, other=1.0).to(tl.float32)
            ic = tl.load(ign_ptr + b * stride_ib + (tp + 1) * stride_it + h_offs[:, None] * stride_ih + w_offs[None, :] * stride_iw, mask=m_in, other=1.0).to(tl.float32)
            pv_ok = ((1.0 - tl.minimum(tl.maximum(ip, 0.0), 1.0)) > 0.5) & ((1.0 - tl.minimum(tl.maximum(ic, 0.0), 1.0)) > 0.5)
        else:
            pv_ok = m_in

        m_pair = m_in & same_gt & (roi != 0) & pv_ok
        off = pp.to(tl.int64) * hw64 + h_offs[:, None].to(tl.int64) * W + w_offs[None, :].to(tl.int64)
        tl.store(mpair_ptr + off, m_pair.to(tl.uint8), mask=m_in)

        t_off = pp.to(tl.int64) * N_TILES + tile_id.to(tl.int64)
        cnt_f = tl.sum(m_pair.to(tl.float32))
        tl.store(tile_cnt_ptr + t_off, cnt_f)
        if cnt_f == 0.0:
            tl.store(tile_dsq_ptr + t_off, 0.0)
            return

        zp = tl.load(z_ptr + b * stride_zb + t_prev * stride_zt + h_offs[:, None] * stride_zh + w_offs[None, :] * stride_zw, mask=m_in, other=0.0).to(tl.float32)
        zc = tl.load(z_ptr + b * stride_zb + t_curr * stride_zt + h_offs[:, None] * stride_zh + w_offs[None, :] * stride_zw, mask=m_in, other=0.0).to(tl.float32)
        diff = tl.sigmoid(zc) - tl.sigmoid(zp)
        dsq = tl.where(m_pair, diff * diff, 0.0)
        tl.store(tile_dsq_ptr + t_off, tl.sum(dsq))

    @triton.jit
    def _g9_flicker_pair_reduce_kernel(
        tile_cnt_ptr,
        tile_dsq_ptr,
        vf_ptr,
        sw_ptr,
        pair_meta_ptr,
        T_pairs,
        N_TILES,
        min_pair_pixels,
        BLOCK_T: tl.constexpr,
    ):
        """Per-pair deterministic tile reduction (0 FP atomics!)."""
        pp = tl.program_id(0)
        b = pp // T_pairs
        tp = pp - b * T_pairs
        cnt = 0.0
        dsq = 0.0
        base = pp.to(tl.int64) * N_TILES
        for t0 in range(0, N_TILES, BLOCK_T):
            offs = t0 + tl.arange(0, BLOCK_T)
            m = offs < N_TILES
            cnt += tl.sum(tl.load(tile_cnt_ptr + base + offs, mask=m, other=0.0))
            dsq += tl.sum(tl.load(tile_dsq_ptr + base + offs, mask=m, other=0.0))

        t_prop_len = T_pairs + 1
        vf_p = tl.load(vf_ptr + b * t_prop_len + tp)
        vf_c = tl.load(vf_ptr + b * t_prop_len + tp + 1)
        sw_v = tl.load(sw_ptr + b)
        v_pair = vf_p * vf_c * sw_v
        has_ok = (cnt >= min_pair_pixels).to(tl.float32)
        w_pair = v_pair * has_ok
        den = tl.maximum(cnt, min_pair_pixels)
        pm = pair_meta_ptr + pp.to(tl.int64) * 4
        # pair_meta[pp, 4]: 0=frame_flick, 1=w_pair, 2=den, 3=v_pair
        tl.store(pm + 0, dsq / den)
        tl.store(pm + 1, w_pair)
        tl.store(pm + 2, den)
        tl.store(pm + 3, v_pair)

    @triton.jit
    def _g9_flicker_sum_pairs_kernel(
        pair_meta_ptr,
        loss_out_ptr,
        pair_bwd_scale_ptr,
        N_pairs,
        BLOCK_P: tl.constexpr,
        MULTI_PASS_P: tl.constexpr,
    ):
        """Exact `W_pair` reduction supporting arbitrary `N_pairs > 1024` via `MULTI_PASS_P`!"""
        num = 0.0
        w_sum = 0.0
        if MULTI_PASS_P:
            for p0 in range(0, N_pairs, BLOCK_P):
                offs = p0 + tl.arange(0, BLOCK_P)
                m = offs < N_pairs
                fl = tl.load(pair_meta_ptr + offs.to(tl.int64) * 4 + 0, mask=m, other=0.0)
                wp = tl.load(pair_meta_ptr + offs.to(tl.int64) * 4 + 1, mask=m, other=0.0)
                num += tl.sum(fl * wp)
                w_sum += tl.sum(wp)
        else:
            offs = tl.arange(0, BLOCK_P)
            m = offs < N_pairs
            fl = tl.load(pair_meta_ptr + offs.to(tl.int64) * 4 + 0, mask=m, other=0.0)
            wp = tl.load(pair_meta_ptr + offs.to(tl.int64) * 4 + 1, mask=m, other=0.0)
            num = tl.sum(fl * wp)
            w_sum = tl.sum(wp)

        any_v = (w_sum > 0.0).to(tl.float32)
        w_tot = tl.maximum(w_sum, 1.0)
        tl.store(loss_out_ptr, (num / w_tot) * any_v)
        inv_w = tl.where(w_sum > 0.0, 1.0 / w_tot, 0.0)

        if MULTI_PASS_P:
            for p0 in range(0, N_pairs, BLOCK_P):
                offs = p0 + tl.arange(0, BLOCK_P)
                m = offs < N_pairs
                wp = tl.load(pair_meta_ptr + offs.to(tl.int64) * 4 + 1, mask=m, other=0.0)
                den = tl.load(pair_meta_ptr + offs.to(tl.int64) * 4 + 2, mask=m, other=1.0)
                tl.store(pair_bwd_scale_ptr + offs, 2.0 * inv_w * wp / tl.maximum(den, 1.0), mask=m)
        else:
            offs = tl.arange(0, BLOCK_P)
            m = offs < N_pairs
            wp = tl.load(pair_meta_ptr + offs.to(tl.int64) * 4 + 1, mask=m, other=0.0)
            den = tl.load(pair_meta_ptr + offs.to(tl.int64) * 4 + 2, mask=m, other=1.0)
            tl.store(pair_bwd_scale_ptr + offs, 2.0 * inv_w * wp / tl.maximum(den, 1.0), mask=m)

    @triton.jit
    def _g9_flicker_bwd_kernel(
        z_ptr,
        mpair_ptr,
        pair_bwd_scale_ptr,
        grad_out_ptr,
        dz_ptr,
        H,
        W,
        T_prop,
        stride_zb,
        stride_zt,
        stride_zh,
        stride_zw,
        stride_dzb,
        stride_dzt,
        stride_dzh,
        stride_dzw,
        BH: tl.constexpr,
        BW: tl.constexpr,
    ):
        """1-pass ZERO-ATOMIC backward: each prop frame `t_p in [0..T_prop-1]` gathers BOTH adjacent pair grads!"""
        px = tl.program_id(0)
        py = tl.program_id(1)
        pf = tl.program_id(2)  # b * T_prop + tp, where full frame index is t_full = tp + 1
        b = pf // T_prop
        tp = pf - b * T_prop
        t_pairs = T_prop - 1

        h_offs = py * BH + tl.arange(0, BH)
        w_offs = px * BW + tl.arange(0, BW)
        m_in = (h_offs[:, None] < H) & (w_offs[None, :] < W)
        t_full = tp + 1
        dz_off = b * stride_dzb + t_full * stride_dzt + h_offs[:, None] * stride_dzh + w_offs[None, :] * stride_dzw

        g_out = tl.load(grad_out_ptr)
        if g_out == 0.0:
            tl.store(dz_ptr + dz_off, tl.zeros((BH, BW), dtype=dz_ptr.dtype.element_ty), mask=m_in)
            return

        hw64 = tl.cast(H, tl.int64) * tl.cast(W, tl.int64)
        tile_px_off = h_offs[:, None].to(tl.int64) * W + w_offs[None, :].to(tl.int64)
        has_prev = tl.full((), 0, tl.int32)
        has_next = tl.full((), 0, tl.int32)
        sc_prev = tl.full((), 0.0, tl.float32)
        sc_next = tl.full((), 0.0, tl.float32)
        mp_prev = tl.zeros((BH, BW), dtype=tl.int1)
        mp_next = tl.zeros((BH, BW), dtype=tl.int1)

        if tp >= 1:
            pp_prev = b * t_pairs + (tp - 1)
            sc_prev = tl.load(pair_bwd_scale_ptr + pp_prev) * g_out
            if sc_prev != 0.0:
                mp_prev = tl.load(mpair_ptr + pp_prev.to(tl.int64) * hw64 + tile_px_off, mask=m_in, other=0) != 0
                has_prev = (tl.sum(mp_prev.to(tl.int32)) > 0).to(tl.int32)

        if tp < t_pairs:
            pp_next = b * t_pairs + tp
            sc_next = tl.load(pair_bwd_scale_ptr + pp_next) * g_out
            if sc_next != 0.0:
                mp_next = tl.load(mpair_ptr + pp_next.to(tl.int64) * hw64 + tile_px_off, mask=m_in, other=0) != 0
                has_next = (tl.sum(mp_next.to(tl.int32)) > 0).to(tl.int32)

        if (has_prev == 0) and (has_next == 0):
            tl.store(dz_ptr + dz_off, tl.zeros((BH, BW), dtype=dz_ptr.dtype.element_ty), mask=m_in)
            return

        z_cur = tl.load(
            z_ptr + b * stride_zb + t_full * stride_zt + h_offs[:, None] * stride_zh + w_offs[None, :] * stride_zw,
            mask=m_in,
            other=0.0,
        ).to(tl.float32)
        p_cur = tl.sigmoid(z_cur)
        dp_dz = p_cur * (1.0 - p_cur)

        acc_dp = tl.zeros((BH, BW), dtype=tl.float32)
        if has_prev != 0:
            z_prev = tl.load(
                z_ptr + b * stride_zb + (t_full - 1) * stride_zt + h_offs[:, None] * stride_zh + w_offs[None, :] * stride_zw,
                mask=m_in,
                other=0.0,
            ).to(tl.float32)
            acc_dp += tl.where(mp_prev, sc_prev * (p_cur - tl.sigmoid(z_prev)), 0.0)

        if has_next != 0:
            z_next = tl.load(
                z_ptr + b * stride_zb + (t_full + 1) * stride_zt + h_offs[:, None] * stride_zh + w_offs[None, :] * stride_zw,
                mask=m_in,
                other=0.0,
            ).to(tl.float32)
            acc_dp -= tl.where(mp_next, sc_next * (tl.sigmoid(z_next) - p_cur), 0.0)

        tl.store(dz_ptr + dz_off, (acc_dp * dp_dz).to(dz_ptr.dtype.element_ty), mask=m_in)

    @triton.jit
    def _g9_flicker_occ_fwd_kernel(
        occ_ptr,
        gt_vis_ptr,
        vf_ptr,
        sw_ptr,
        occ_loss_out_ptr,
        docc_unit_ptr,
        B,
        T_full,
        T_pairs,
        stride_ob,
        stride_ot,
        BLOCK_P: tl.constexpr,
        MULTI_PASS_P: tl.constexpr,
    ):
        """1-CTA fused forward + unit-gradient for static-visibility `occ_flicker` (replaces ~12 eager ops!)."""
        n_pairs = B * T_pairs
        t_prop = T_pairs + 1
        num = 0.0
        v_sum = 0.0
        if MULTI_PASS_P:
            for p0 in range(0, n_pairs, BLOCK_P):
                offs = p0 + tl.arange(0, BLOCK_P)
                m = offs < n_pairs
                b = offs // T_pairs
                tp = offs - b * T_pairs
                gv_p = tl.load(gt_vis_ptr + b * t_prop + tp, mask=m, other=0)
                gv_c = tl.load(gt_vis_ptr + b * t_prop + tp + 1, mask=m, other=0)
                same_v = (gv_p == gv_c).to(tl.float32)
                vp = (
                    tl.load(vf_ptr + b * t_prop + tp, mask=m, other=0.0)
                    * tl.load(vf_ptr + b * t_prop + tp + 1, mask=m, other=0.0)
                    * tl.load(sw_ptr + b, mask=m, other=0.0)
                )
                op = tl.load(occ_ptr + b * stride_ob + (tp + 1) * stride_ot, mask=m, other=0.0).to(tl.float32)
                oc = tl.load(occ_ptr + b * stride_ob + (tp + 2) * stride_ot, mask=m, other=0.0).to(tl.float32)
                diff = tl.sigmoid(oc) - tl.sigmoid(op)
                num += tl.sum(tl.where(m, vp * same_v * diff * diff, 0.0))
                v_sum += tl.sum(tl.where(m, vp, 0.0))
        else:
            offs = tl.arange(0, BLOCK_P)
            m = offs < n_pairs
            b = offs // T_pairs
            tp = offs - b * T_pairs
            gv_p = tl.load(gt_vis_ptr + b * t_prop + tp, mask=m, other=0)
            gv_c = tl.load(gt_vis_ptr + b * t_prop + tp + 1, mask=m, other=0)
            same_v = (gv_p == gv_c).to(tl.float32)
            vp = (
                tl.load(vf_ptr + b * t_prop + tp, mask=m, other=0.0)
                * tl.load(vf_ptr + b * t_prop + tp + 1, mask=m, other=0.0)
                * tl.load(sw_ptr + b, mask=m, other=0.0)
            )
            op = tl.load(occ_ptr + b * stride_ob + (tp + 1) * stride_ot, mask=m, other=0.0).to(tl.float32)
            oc = tl.load(occ_ptr + b * stride_ob + (tp + 2) * stride_ot, mask=m, other=0.0).to(tl.float32)
            diff = tl.sigmoid(oc) - tl.sigmoid(op)
            num = tl.sum(tl.where(m, vp * same_v * diff * diff, 0.0))
            v_sum = tl.sum(tl.where(m, vp, 0.0))

        any_v = (v_sum > 0.0).to(tl.float32)
        v_tot = tl.maximum(v_sum, 1.0)
        tl.store(occ_loss_out_ptr, (num / v_tot) * any_v)
        inv_v = tl.where(v_sum > 0.0, 2.0 / v_tot, 0.0)

        # Zero-atomic unit gradient d(occ_flicker)/d(occ[b, t]) for every (b, t) in [0..B*T_full-1]
        n_all = B * T_full
        for idx0 in range(0, n_all, BLOCK_P):
            io = idx0 + tl.arange(0, BLOCK_P)
            mi = io < n_all
            b = io // T_full
            t = io - b * T_full
            tp = t - 1
            is_prop = mi & (t >= 1)
            oc_cur = tl.load(occ_ptr + b * stride_ob + t * stride_ot, mask=is_prop, other=0.0).to(tl.float32)
            p_cur = tl.sigmoid(oc_cur)
            dp_dz = p_cur * (1.0 - p_cur)
            acc = tl.zeros((BLOCK_P,), dtype=tl.float32)

            # Contribution from pair (tp - 1, tp) when tp >= 1
            m_prev = is_prop & (tp >= 1)
            gv_prev = tl.load(gt_vis_ptr + b * t_prop + tl.maximum(tp - 1, 0), mask=m_prev, other=0)
            gv_cur = tl.load(gt_vis_ptr + b * t_prop + tl.maximum(tp, 0), mask=is_prop, other=0)
            vp_prev = (
                tl.load(vf_ptr + b * t_prop + tl.maximum(tp - 1, 0), mask=m_prev, other=0.0)
                * tl.load(vf_ptr + b * t_prop + tl.maximum(tp, 0), mask=m_prev, other=0.0)
                * tl.load(sw_ptr + b, mask=m_prev, other=0.0)
            )
            o_prev = tl.load(occ_ptr + b * stride_ob + tl.maximum(t - 1, 0) * stride_ot, mask=m_prev, other=0.0).to(tl.float32)
            acc += tl.where(m_prev & (gv_prev == gv_cur), inv_v * vp_prev * (p_cur - tl.sigmoid(o_prev)), 0.0)

            # Contribution from pair (tp, tp + 1) when tp < T_pairs
            m_next = is_prop & (tp < T_pairs)
            gv_next = tl.load(gt_vis_ptr + b * t_prop + tl.minimum(tp + 1, t_prop - 1), mask=m_next, other=0)
            vp_next = (
                tl.load(vf_ptr + b * t_prop + tl.maximum(tp, 0), mask=m_next, other=0.0)
                * tl.load(vf_ptr + b * t_prop + tl.minimum(tp + 1, t_prop - 1), mask=m_next, other=0.0)
                * tl.load(sw_ptr + b, mask=m_next, other=0.0)
            )
            o_next = tl.load(occ_ptr + b * stride_ob + tl.minimum(t + 1, T_full - 1) * stride_ot, mask=m_next, other=0.0).to(tl.float32)
            acc -= tl.where(m_next & (gv_cur == gv_next), inv_v * vp_next * (tl.sigmoid(o_next) - p_cur), 0.0)

            tl.store(docc_unit_ptr + io, tl.where(is_prop, acc * dp_dz, 0.0), mask=mi)


# =============================================================================
# 5. Pure-Triton 3.9 Kernels: `L_proto` (Zero-Atomic `s=16` Contrastive Fwd+Bwd!)
# =============================================================================

if _HAS_TRITON:

    @triton.jit
    def _g9_proto_pool_k0_kernel(
        k0_ptr,
        y0_ptr,
        k0_hat_ptr,
        k0_invn_ptr,
        vis_anc_ptr,
        N,
        C,
        eps,
        stride_kb,
        stride_kn,
        stride_kc,
        BLOCK_N: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """Pool & L2-normalize `t=0` anchor target prototype `k0_hat [B, C]` (1 CTA per batch item)."""
        b = tl.program_id(0)
        c_offs = tl.arange(0, BLOCK_C)
        mc = c_offs < C
        u = tl.zeros((BLOCK_C,), dtype=tl.float32)
        y_sum = 0.0
        for n0 in range(0, N, BLOCK_N):
            n_offs = n0 + tl.arange(0, BLOCK_N)
            mn = n_offs < N
            yw = tl.load(y0_ptr + b.to(tl.int64) * N + n_offs, mask=mn, other=0.0)
            y_sum += tl.sum(yw)
            kv = tl.load(
                k0_ptr + b * stride_kb + n_offs[:, None] * stride_kn + c_offs[None, :] * stride_kc,
                mask=mn[:, None] & mc[None, :],
                other=0.0,
            ).to(tl.float32)
            u += tl.sum(yw[:, None] * kv, axis=0)
        norm = tl.sqrt(tl.sum(u * u))
        inv_n = 1.0 / tl.maximum(norm, eps)
        tl.store(k0_hat_ptr + b.to(tl.int64) * C + c_offs, u * inv_n, mask=mc)
        tl.store(k0_invn_ptr + b, inv_n)
        tl.store(vis_anc_ptr + b, (y_sum > 1e-4).to(tl.float32))

    @triton.jit
    def _g9_proto_frame_fwd_kernel(
        q_ptr,
        yt_ptr,
        dt_ptr,
        k0_hat_ptr,
        vis_anc_ptr,
        vf_ptr,
        sw_ptr,
        qt_hat_ptr,
        qs_hat_ptr,
        qt_invn_ptr,
        qs_invn_ptr,
        frame_meta_ptr,
        T_sub,
        N,
        C,
        tau_same,
        tau_anc,
        eps,
        stride_qb,
        stride_qt,
        stride_qn,
        stride_qc,
        BLOCK_N: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """Pool `q_tgt` & `q_sib`, L2-normalize, & compute dual-margin hinge losses (1 CTA per `(b, t)`)."""
        pf = tl.program_id(0)
        b = pf // T_sub
        t = pf - b * T_sub
        t_full = t + 1
        c_offs = tl.arange(0, BLOCK_C)
        mc = c_offs < C

        u_t = tl.zeros((BLOCK_C,), dtype=tl.float32)
        u_s = tl.zeros((BLOCK_C,), dtype=tl.float32)
        ys = 0.0
        ds = 0.0
        q_base = q_ptr + b * stride_qb + t_full * stride_qt
        yt_base = yt_ptr + pf.to(tl.int64) * N
        dt_base = dt_ptr + pf.to(tl.int64) * N
        for n0 in range(0, N, BLOCK_N):
            n_offs = n0 + tl.arange(0, BLOCK_N)
            mn = n_offs < N
            yw = tl.load(yt_base + n_offs, mask=mn, other=0.0)
            dw = tl.load(dt_base + n_offs, mask=mn, other=0.0)
            ys += tl.sum(yw)
            ds += tl.sum(dw)
            qv = tl.load(
                q_base + n_offs[:, None] * stride_qn + c_offs[None, :] * stride_qc,
                mask=mn[:, None] & mc[None, :],
                other=0.0,
            ).to(tl.float32)
            u_t += tl.sum(yw[:, None] * qv, axis=0)
            u_s += tl.sum(dw[:, None] * qv, axis=0)

        norm_t = tl.sqrt(tl.sum(u_t * u_t))
        norm_s = tl.sqrt(tl.sum(u_s * u_s))
        inv_nt = 1.0 / tl.maximum(norm_t, eps)
        inv_ns = 1.0 / tl.maximum(norm_s, eps)
        qt_h = u_t * inv_nt
        qs_h = u_s * inv_ns
        k0_h = tl.load(k0_hat_ptr + b.to(tl.int64) * C + c_offs, mask=mc, other=0.0)

        cos_same = tl.sum(tl.where(mc, qt_h * qs_h, 0.0))
        cos_anc = tl.sum(tl.where(mc, k0_h * qs_h, 0.0))
        hinge_same = tl.maximum(cos_same - tau_same, 0.0)
        hinge_anc = tl.maximum(cos_anc - tau_anc, 0.0)

        vis_t = (ys > 1e-4).to(tl.float32)
        vis_s = (ds > 1e-4).to(tl.float32)
        vis_a = tl.load(vis_anc_ptr + b)
        act_same = vis_t * vis_s
        act_anc = vis_a * vis_s

        fl = 0.5 * act_same * hinge_same * hinge_same + 0.5 * act_anc * hinge_anc * hinge_anc
        fw = tl.load(vf_ptr + pf) * tl.load(sw_ptr + b)

        tl.store(qt_hat_ptr + pf.to(tl.int64) * C + c_offs, qt_h, mask=mc)
        tl.store(qs_hat_ptr + pf.to(tl.int64) * C + c_offs, qs_h, mask=mc)
        tl.store(qt_invn_ptr + pf, inv_nt)
        tl.store(qs_invn_ptr + pf, inv_ns)
        # frame_meta[pf, 8]: 0=fl, 1=fw, 2=d_cos_same_raw, 3=d_cos_anc_raw, 4=cos_same, 5=cos_anc, 6=norm_t_ok, 7=norm_s_ok
        fm = frame_meta_ptr + pf.to(tl.int64) * 8
        tl.store(fm + 0, fl)
        tl.store(fm + 1, fw)
        tl.store(fm + 2, act_same * hinge_same)  # d(0.5 * h^2)/d(cos) = h
        tl.store(fm + 3, act_anc * hinge_anc)
        tl.store(fm + 4, cos_same)
        tl.store(fm + 5, cos_anc)
        tl.store(fm + 6, (norm_t > eps).to(tl.float32))
        tl.store(fm + 7, (norm_s > eps).to(tl.float32))

    @triton.jit
    def _g9_proto_sum_frames_kernel(
        frame_meta_ptr,
        loss_out_ptr,
        inv_wtot_ptr,
        N_frames,
        BLOCK_F: tl.constexpr,
        MULTI_PASS_F: tl.constexpr,
    ):
        num = 0.0
        w_sum = 0.0
        if MULTI_PASS_F:
            for f0 in range(0, N_frames, BLOCK_F):
                offs = f0 + tl.arange(0, BLOCK_F)
                m = offs < N_frames
                fl = tl.load(frame_meta_ptr + offs.to(tl.int64) * 8 + 0, mask=m, other=0.0)
                fw = tl.load(frame_meta_ptr + offs.to(tl.int64) * 8 + 1, mask=m, other=0.0)
                num += tl.sum(fl * fw)
                w_sum += tl.sum(fw)
        else:
            offs = tl.arange(0, BLOCK_F)
            m = offs < N_frames
            fl = tl.load(frame_meta_ptr + offs.to(tl.int64) * 8 + 0, mask=m, other=0.0)
            fw = tl.load(frame_meta_ptr + offs.to(tl.int64) * 8 + 1, mask=m, other=0.0)
            num = tl.sum(fl * fw)
            w_sum = tl.sum(fw)
        any_v = (w_sum > 0.0).to(tl.float32)
        w_tot = tl.maximum(w_sum, 1.0)
        tl.store(loss_out_ptr, (num / w_tot) * any_v)
        tl.store(inv_wtot_ptr, tl.where(w_sum > 0.0, 1.0 / w_tot, 0.0))

    @triton.jit
    def _g9_proto_bwd_q_kernel(
        yt_ptr,
        dt_ptr,
        k0_hat_ptr,
        qt_hat_ptr,
        qs_hat_ptr,
        qt_invn_ptr,
        qs_invn_ptr,
        frame_meta_ptr,
        inv_wtot_ptr,
        grad_out_ptr,
        dq_ptr,
        T_sub,
        N,
        C,
        stride_dqb,
        stride_dqt,
        stride_dqn,
        stride_dqc,
        BLOCK_N: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """Zero-atomic backward for `d_q[:, 1:]` (1 CTA per `(n_tile, pf)`)."""
        pn = tl.program_id(0)
        pf = tl.program_id(1)
        b = pf // T_sub
        t = pf - b * T_sub
        t_full = t + 1

        n_offs = pn * BLOCK_N + tl.arange(0, BLOCK_N)
        c_offs = tl.arange(0, BLOCK_C)
        mn = n_offs < N
        mc = c_offs < C

        fm = frame_meta_ptr + pf.to(tl.int64) * 8
        sc = tl.load(grad_out_ptr) * tl.load(inv_wtot_ptr) * tl.load(fm + 1)
        g_same = sc * tl.load(fm + 2)
        g_anc = sc * tl.load(fm + 3)

        dq_base = dq_ptr + b * stride_dqb + t_full * stride_dqt + n_offs[:, None] * stride_dqn + c_offs[None, :] * stride_dqc
        if (g_same == 0.0) and (g_anc == 0.0):
            return

        qt_h = tl.load(qt_hat_ptr + pf.to(tl.int64) * C + c_offs, mask=mc, other=0.0)
        qs_h = tl.load(qs_hat_ptr + pf.to(tl.int64) * C + c_offs, mask=mc, other=0.0)
        k0_h = tl.load(k0_hat_ptr + b.to(tl.int64) * C + c_offs, mask=mc, other=0.0)
        inv_nt = tl.load(qt_invn_ptr + pf)
        inv_ns = tl.load(qs_invn_ptr + pf)
        cos_same = tl.load(fm + 4)
        cos_anc = tl.load(fm + 5)
        nt_ok = tl.load(fm + 6)
        ns_ok = tl.load(fm + 7)

        # Exact gradient through u / max(||u||, eps):
        # if ||u|| > eps: (g - <g, u_hat> * u_hat) / ||u||; else g / eps!
        du_t = (g_same * (qs_h - nt_ok * cos_same * qt_h)) * inv_nt
        g_s_raw = g_same * qt_h + g_anc * k0_h
        dot_gs = g_same * cos_same + g_anc * cos_anc
        du_s = (g_s_raw - ns_ok * dot_gs * qs_h) * inv_ns

        yw = tl.load(yt_ptr + pf.to(tl.int64) * N + n_offs, mask=mn, other=0.0)
        dw = tl.load(dt_ptr + pf.to(tl.int64) * N + n_offs, mask=mn, other=0.0)
        dq = (yw[:, None] * du_t[None, :] + dw[:, None] * du_s[None, :]).to(dq_ptr.dtype.element_ty)
        tl.store(dq_base, dq, mask=mn[:, None] & mc[None, :])

    @triton.jit
    def _g9_proto_bwd_k0_kernel(
        y0_ptr,
        k0_hat_ptr,
        k0_invn_ptr,
        qs_hat_ptr,
        frame_meta_ptr,
        inv_wtot_ptr,
        grad_out_ptr,
        dk_ptr,
        T_sub,
        N,
        C,
        eps,
        stride_dkb,
        stride_dkn,
        stride_dkc,
        BLOCK_N: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """Zero-atomic backward for `d_k[:, 0]` (1 CTA per `(n_tile, b)`)."""
        pn = tl.program_id(0)
        b = tl.program_id(1)
        n_offs = pn * BLOCK_N + tl.arange(0, BLOCK_N)
        c_offs = tl.arange(0, BLOCK_C)
        mn = n_offs < N
        mc = c_offs < C

        g_out = tl.load(grad_out_ptr) * tl.load(inv_wtot_ptr)
        k0_h = tl.load(k0_hat_ptr + b.to(tl.int64) * C + c_offs, mask=mc, other=0.0)
        inv_nk = tl.load(k0_invn_ptr + b)
        # norm_k > eps iff inv_nk < 1/eps
        nk_ok = (inv_nk < (0.999999 / eps)).to(tl.float32)

        g_k_raw = tl.zeros((BLOCK_C,), dtype=tl.float32)
        dot_gk = 0.0
        for t in range(0, T_sub):
            pf = b * T_sub + t
            fm = frame_meta_ptr + pf.to(tl.int64) * 8
            g_anc = g_out * tl.load(fm + 1) * tl.load(fm + 3)
            if g_anc != 0.0:
                qs_h = tl.load(qs_hat_ptr + pf.to(tl.int64) * C + c_offs, mask=mc, other=0.0)
                g_k_raw += g_anc * qs_h
                dot_gk += g_anc * tl.load(fm + 5)

        du_k = (g_k_raw - nk_ok * dot_gk * k0_h) * inv_nk
        yw = tl.load(y0_ptr + b.to(tl.int64) * N + n_offs, mask=mn, other=0.0)
        dk = (yw[:, None] * du_k[None, :]).to(dk_ptr.dtype.element_ty)
        tl.store(
            dk_ptr + b * stride_dkb + n_offs[:, None] * stride_dkn + c_offs[None, :] * stride_dkc,
            dk,
            mask=mn[:, None] & mc[None, :],
        )


# =============================================================================
# 6. Public Custom Ops (`gb300_vos_gen9::*`, `AutocastCUDA`, `register_fake`, Autograd)
# =============================================================================


def _next_pow2_capped(n: int, cap: int = 1024) -> int:
    p = 32
    while p < n and p < cap:
        p *= 2
    return p


def _dist_v2_fwd_cuda_impl(
    mask_logits: torch.Tensor,
    target_masks: torch.Tensor,
    distractor_mask: torch.Tensor,
    vf: torch.Tensor,
    sw: torch.Tensor,
    ign_or_dummy: torch.Tensor,
    has_ign: bool,
    margin: float,
    gamma: float,
    guard_radius: int,
    min_pixels: float,
    topk: int,
    topk_frac: float,
    slice_prop: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    z5 = _norm_5d_prop(mask_logits)
    y5 = _norm_5d_prop(target_masks)
    s5 = _norm_5d_prop(distractor_mask)
    z_sub = z5[:, 1:] if slice_prop else z5
    y_sub = y5[:, 1:] if slice_prop else y5
    s_sub = s5[:, 1:] if slice_prop else s5

    bsz, t_sub, _, h, w = z_sub.shape
    dev = z_sub.device
    if y_sub.shape[-2:] != (h, w):
        y_sub = F.interpolate(
            y_sub.float().reshape(bsz * t_sub, 1, y_sub.shape[-2], y_sub.shape[-1]),
            size=(h, w),
            mode="nearest",
        ).reshape(bsz, t_sub, 1, h, w)
    if s_sub.shape[-2:] != (h, w):
        s_sub = F.interpolate(
            s_sub.float().reshape(bsz * t_sub, 1, s_sub.shape[-2], s_sub.shape[-1]),
            size=(h, w),
            mode="nearest",
        ).reshape(bsz, t_sub, 1, h, w)

    if has_ign:
        ign5 = _norm_5d_prop(ign_or_dummy)
        ign_sub = ign5[:, 1:] if (slice_prop and ign5.shape[1] == z5.shape[1]) else ign5[:, :t_sub]
        if ign_sub.shape[-2:] != (h, w):
            ign_sub = F.interpolate(
                ign_sub.float().reshape(bsz * t_sub, 1, ign_sub.shape[-2], ign_sub.shape[-1]),
                size=(h, w),
                mode="nearest",
            ).reshape(bsz, t_sub, 1, h, w)
    else:
        ign_sub = ign_or_dummy

    n_frames = bsz * t_sub
    bh, bw = 32, 64
    ntx = triton.cdiv(w, bw)
    nty = triton.cdiv(h, bh)
    n_tiles = ntx * nty
    r = max(0, int(guard_radius))
    do_topk = bool(float(topk_frac) > 0.0 and int(topk) > 0)
    k_eff = min(int(topk), h * w) if do_topk else 0
    g_mode = 1 if abs(float(gamma) - 1.0) < 1e-7 else (0 if abs(float(gamma)) < 1e-7 else 2)

    tmp_y = torch.empty((n_frames, h, w), device=dev, dtype=torch.uint8)
    dclean = torch.empty((n_frames, h, w), device=dev, dtype=torch.uint8)
    tile_darea = torch.empty((n_frames, n_tiles), device=dev, dtype=torch.float32)
    tile_ell = torch.empty((n_frames, n_tiles), device=dev, dtype=torch.float32)
    tile_vpix = torch.empty((n_frames, n_tiles), device=dev, dtype=torch.float32) if has_ign else tile_darea
    hist1 = torch.zeros((n_frames, _NBINS), device=dev, dtype=torch.int32) if do_topk else torch.empty((1,), device=dev, dtype=torch.int32)

    _fast_triton_launch(
        _g9_guard_h_kernel,
        f"g9_guard_h_r{r}",
        ("g9_guard_h", r, str(y_sub.dtype), bh, bw, dev.index),
        (ntx, nty, n_frames),
        (y_sub, tmp_y, h, w, t_sub, y_sub.stride(0), y_sub.stride(1), y_sub.stride(3), y_sub.stride(4)),
        {"R": r, "BH": bh, "BW": bw, "num_warps": 8},
        dev,
    )

    s_ib = ign_sub.stride(0) if has_ign else 0
    s_it = ign_sub.stride(1) if has_ign else 0
    s_ih = ign_sub.stride(3) if has_ign else 0
    s_iw = ign_sub.stride(4) if has_ign else 0
    _fast_triton_launch(
        _g9_dist_v2_p1_kernel,
        f"g9_dist_v2_p1_r{r}_ig{int(has_ign)}_tk{int(do_topk)}_gm{g_mode}",
        ("g9_dist_v2_p1", r, has_ign, do_topk, g_mode, str(z_sub.dtype), str(s_sub.dtype), str(ign_sub.dtype) if has_ign else "none", bh, bw, dev.index),
        (ntx, nty, n_frames),
        (
            z_sub,
            s_sub,
            tmp_y,
            ign_sub,
            dclean,
            tile_darea,
            tile_ell,
            tile_vpix,
            hist1,
            h,
            w,
            t_sub,
            n_tiles,
            float(margin),
            float(gamma),
            z_sub.stride(0),
            z_sub.stride(1),
            z_sub.stride(3),
            z_sub.stride(4),
            s_sub.stride(0),
            s_sub.stride(1),
            s_sub.stride(3),
            s_sub.stride(4),
            s_ib,
            s_it,
            s_ih,
            s_iw,
        ),
        {"R": r, "HAS_IGN": has_ign, "DO_TOPK": do_topk, "GAMMA_MODE": g_mode, "BH": bh, "BW": bw, "num_warps": 8},
        dev,
    )

    meta_f = torch.empty((n_frames, 8), device=dev, dtype=torch.float32)
    meta_i = torch.empty((n_frames, 4), device=dev, dtype=torch.int32)
    block_t = 256
    _fast_triton_launch(
        _g9_dist_v2_resolve_l1_kernel,
        f"g9_dist_v2_res1_ig{int(has_ign)}_tk{int(do_topk)}",
        ("g9_dist_v2_res1", has_ign, do_topk, block_t, dev.index),
        (n_frames,),
        (tile_darea, tile_ell, tile_vpix, hist1, vf.reshape(-1), sw.reshape(-1), meta_f, meta_i, t_sub, n_tiles, float(min_pixels), int(k_eff)),
        {"HAS_IGN": has_ign, "DO_TOPK": do_topk, "BLOCK_T": block_t, "num_warps": 4},
        dev,
    )

    if do_topk:
        tile_above = torch.empty((n_frames, n_tiles), device=dev, dtype=torch.float32)
        hist2 = torch.zeros((n_frames, _NBINS), device=dev, dtype=torch.int32)
        _fast_triton_launch(
            _g9_dist_v2_p2_l2_kernel,
            f"g9_dist_v2_p2_l2_gm{g_mode}",
            ("g9_dist_v2_p2_l2", g_mode, str(z_sub.dtype), bh, bw, dev.index),
            (ntx, nty, n_frames),
            (
                z_sub,
                dclean,
                meta_i,
                tile_above,
                hist2,
                h,
                w,
                t_sub,
                n_tiles,
                float(margin),
                float(gamma),
                z_sub.stride(0),
                z_sub.stride(1),
                z_sub.stride(3),
                z_sub.stride(4),
            ),
            {"GAMMA_MODE": g_mode, "BH": bh, "BW": bw, "num_warps": 8},
            dev,
        )
    else:
        tile_above = tile_darea
        hist2 = hist1

    _fast_triton_launch(
        _g9_dist_v2_resolve_l2_kernel,
        f"g9_dist_v2_res2_tk{int(do_topk)}",
        ("g9_dist_v2_res2", do_topk, block_t, dev.index),
        (n_frames,),
        (meta_f, meta_i, tile_above, hist2, n_tiles, float(min_pixels), float(topk_frac)),
        {"DO_TOPK": do_topk, "BLOCK_T": block_t, "num_warps": 4},
        dev,
    )

    loss_out = torch.empty((), device=dev, dtype=torch.float32)
    inv_wtot = torch.empty((), device=dev, dtype=torch.float32)
    mp_f = n_frames > 1024
    bf = 1024 if mp_f else _next_pow2_capped(n_frames, 1024)
    _fast_triton_launch(
        _g9_dist_v2_sum_frames_kernel,
        f"g9_dist_v2_sum_mp{int(mp_f)}",
        ("g9_dist_v2_sum", bf, mp_f, dev.index),
        (1,),
        (meta_f, loss_out, inv_wtot, n_frames),
        {"BLOCK_F": bf, "MULTI_PASS_F": mp_f, "num_warps": 4},
        dev,
    )
    return loss_out, dclean, meta_f, meta_i, inv_wtot


def _dist_v2_bwd_cuda_impl(
    grad_out: torch.Tensor,
    mask_logits: torch.Tensor,
    dclean: torch.Tensor,
    meta_f: torch.Tensor,
    meta_i: torch.Tensor,
    inv_wtot: torch.Tensor,
    margin: float,
    gamma: float,
    min_pixels: float,
    topk: int,
    topk_frac: float,
    slice_prop: bool,
) -> torch.Tensor:
    z5 = _norm_5d_prop(mask_logits)
    dz5 = torch.empty_like(z5)
    if slice_prop:
        dz5[:, 0].zero_()
    z_sub = z5[:, 1:] if slice_prop else z5
    dz_sub = dz5[:, 1:] if slice_prop else dz5
    bsz, t_sub, _, h, w = z_sub.shape
    dev = z_sub.device
    bh, bw = 32, 64
    ntx = triton.cdiv(w, bw)
    nty = triton.cdiv(h, bh)
    do_topk = bool(float(topk_frac) > 0.0 and int(topk) > 0)
    g_mode = 1 if abs(float(gamma) - 1.0) < 1e-7 else (0 if abs(float(gamma)) < 1e-7 else 2)
    g_out_f = grad_out.to(device=dev, dtype=torch.float32).reshape(())

    _fast_triton_launch(
        _g9_dist_v2_bwd_kernel,
        f"g9_dist_v2_bwd_tk{int(do_topk)}_gm{g_mode}",
        ("g9_dist_v2_bwd", do_topk, g_mode, str(z_sub.dtype), bh, bw, dev.index),
        (ntx, nty, bsz * t_sub),
        (
            z_sub,
            dclean,
            meta_f,
            meta_i,
            inv_wtot,
            g_out_f,
            dz_sub,
            h,
            w,
            t_sub,
            float(margin),
            float(gamma),
            float(min_pixels),
            float(topk_frac),
            z_sub.stride(0),
            z_sub.stride(1),
            z_sub.stride(3),
            z_sub.stride(4),
            dz_sub.stride(0),
            dz_sub.stride(1),
            dz_sub.stride(3),
            dz_sub.stride(4),
        ),
        {"DO_TOPK": do_topk, "GAMMA_MODE": g_mode, "BH": bh, "BW": bw, "num_warps": 8},
        dev,
    )
    return dz5.squeeze(2) if mask_logits.ndim == 4 else dz5


@torch.library.custom_op("gb300_vos_gen9::dist_v2_fwd", mutates_args=())
def _dist_v2_fwd_op(
    mask_logits: torch.Tensor,
    target_masks: torch.Tensor,
    distractor_mask: torch.Tensor,
    vf: torch.Tensor,
    sw: torch.Tensor,
    ign_or_dummy: torch.Tensor,
    has_ign: bool,
    margin: float,
    gamma: float,
    guard_radius: int,
    min_pixels: float,
    topk: int,
    topk_frac: float,
    slice_prop: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return _dist_v2_fwd_cuda_impl(
        mask_logits, target_masks, distractor_mask, vf, sw, ign_or_dummy, has_ign,
        margin, gamma, guard_radius, min_pixels, topk, topk_frac, slice_prop,
    )


@_dist_v2_fwd_op.register_fake
def _(
    mask_logits, target_masks, distractor_mask, vf, sw, ign_or_dummy, has_ign,
    margin, gamma, guard_radius, min_pixels, topk, topk_frac, slice_prop,
):
    z5 = _norm_5d_prop(mask_logits)
    t_sub = z5.shape[1] - 1 if slice_prop else z5.shape[1]
    n_f = z5.shape[0] * max(0, t_sub)
    h, w = z5.shape[-2], z5.shape[-1]
    dev = z5.device
    return (
        torch.empty((), device=dev, dtype=torch.float32),
        torch.empty((n_f, h, w), device=dev, dtype=torch.uint8),
        torch.empty((n_f, 8), device=dev, dtype=torch.float32),
        torch.empty((n_f, 4), device=dev, dtype=torch.int32),
        torch.empty((), device=dev, dtype=torch.float32),
    )


def _dist_v2_fwd_autocast(
    mask_logits, target_masks, distractor_mask, vf, sw, ign_or_dummy, has_ign,
    margin, gamma, guard_radius, min_pixels, topk, topk_frac, slice_prop,
):
    with torch.amp.autocast("cuda", enabled=False):
        return _dist_v2_fwd_op(
            mask_logits, target_masks, distractor_mask, vf, sw, ign_or_dummy, has_ign,
            margin, gamma, guard_radius, min_pixels, topk, topk_frac, slice_prop,
        )


_GEN9_LOSS_LIB.impl("dist_v2_fwd", _dist_v2_fwd_autocast, "AutocastCUDA")


@torch.library.custom_op("gb300_vos_gen9::dist_v2_bwd", mutates_args=())
def _dist_v2_bwd_op(
    grad_out: torch.Tensor,
    mask_logits: torch.Tensor,
    dclean: torch.Tensor,
    meta_f: torch.Tensor,
    meta_i: torch.Tensor,
    inv_wtot: torch.Tensor,
    margin: float,
    gamma: float,
    min_pixels: float,
    topk: int,
    topk_frac: float,
    slice_prop: bool,
) -> torch.Tensor:
    return _dist_v2_bwd_cuda_impl(
        grad_out, mask_logits, dclean, meta_f, meta_i, inv_wtot,
        margin, gamma, min_pixels, topk, topk_frac, slice_prop,
    )


@_dist_v2_bwd_op.register_fake
def _(grad_out, mask_logits, dclean, meta_f, meta_i, inv_wtot, margin, gamma, min_pixels, topk, topk_frac, slice_prop):
    return torch.empty_like(mask_logits)


def _dist_v2_bwd_autocast(grad_out, mask_logits, dclean, meta_f, meta_i, inv_wtot, margin, gamma, min_pixels, topk, topk_frac, slice_prop):
    with torch.amp.autocast("cuda", enabled=False):
        return _dist_v2_bwd_op(
            grad_out, mask_logits, dclean, meta_f, meta_i, inv_wtot,
            margin, gamma, min_pixels, topk, topk_frac, slice_prop,
        )


_GEN9_LOSS_LIB.impl("dist_v2_bwd", _dist_v2_bwd_autocast, "AutocastCUDA")


def _dist_v2_setup_context(ctx: Any, inputs: tuple[Any, ...], output: tuple[Any, ...]) -> None:
    mask_logits = inputs[0]
    margin, gamma, _r, min_pixels, topk, topk_frac, slice_prop = inputs[7:]
    _loss, dclean, meta_f, meta_i, inv_wtot = output
    ctx.save_for_backward(mask_logits, dclean, meta_f, meta_i, inv_wtot)
    ctx.margin = float(margin)
    ctx.gamma = float(gamma)
    ctx.min_pixels = float(min_pixels)
    ctx.topk = int(topk)
    ctx.topk_frac = float(topk_frac)
    ctx.slice_prop = bool(slice_prop)


def _dist_v2_autograd_bwd(ctx: Any, grad_loss: torch.Tensor, *_unused: Any) -> tuple[Any, ...]:
    mask_logits, dclean, meta_f, meta_i, inv_wtot = ctx.saved_tensors
    dz = _dist_v2_bwd_op(
        grad_loss, mask_logits, dclean, meta_f, meta_i, inv_wtot,
        ctx.margin, ctx.gamma, ctx.min_pixels, ctx.topk, ctx.topk_frac, ctx.slice_prop,
    )
    return (dz,) + (None,) * 13


_dist_v2_fwd_op.register_autograd(_dist_v2_autograd_bwd, setup_context=_dist_v2_setup_context)


def triton_distractor_loss_v2(
    mask_logits: torch.Tensor,
    target_masks: torch.Tensor,
    distractor_mask: torch.Tensor,
    *,
    valid_frame_mask: torch.Tensor | None = None,
    ignore_pixel_mask: torch.Tensor | None = None,
    sample_weights: torch.Tensor | None = None,
    margin: float = 0.5,
    gamma: float = 1.0,
    guard_radius: int = 2,
    min_pixels: float = 4.0,
    topk: int = 512,
    topk_frac: float = 0.5,
    slice_prop: bool = True,
) -> torch.Tensor:
    """Gen 9 Pure-Triton 3.9 `L_dist` v2 (`(1-topk_frac)*Mean + topk_frac*TopK(k=512)`), CPU/CUDA safe."""
    z5 = _norm_5d_prop(mask_logits)
    bsz, t_full = z5.shape[0], z5.shape[1]
    t_sub = (t_full - 1) if slice_prop else t_full
    if t_sub <= 0:
        return mask_logits.sum(dtype=torch.float32) * 0.0
    if (not _HAS_TRITON) or (not mask_logits.is_cuda) or mask_logits.dtype == torch.float64:
        return distractor_loss_v2_pytorch(
            mask_logits,
            target_masks,
            distractor_mask,
            valid_frame_mask=valid_frame_mask,
            ignore_pixel_mask=ignore_pixel_mask,
            sample_weights=sample_weights,
            margin=margin,
            gamma=gamma,
            guard_radius=guard_radius,
            min_pixels=min_pixels,
            topk=topk,
            topk_frac=topk_frac,
            slice_prop=slice_prop,
        )
    vf, sw = _prepare_vf_sw(bsz, t_full, t_sub, slice_prop, valid_frame_mask, sample_weights, mask_logits.device)
    has_ign = ignore_pixel_mask is not None
    ign_arg = ignore_pixel_mask if has_ign else torch.empty((1,), device=mask_logits.device, dtype=torch.uint8)
    loss, _, _, _, _ = _dist_v2_fwd_op(
        mask_logits,
        target_masks,
        distractor_mask,
        vf,
        sw,
        ign_arg,
        has_ign,
        float(margin),
        float(gamma),
        int(guard_radius),
        float(min_pixels),
        int(topk),
        float(topk_frac),
        bool(slice_prop),
    )
    return loss


# --- Flicker Custom Op (`gb300_vos_gen9::flicker_{fwd,bwd}`) ---


def _flicker_fwd_cuda_impl(
    mask_logits: torch.Tensor,
    target_masks: torch.Tensor,
    occ_or_dummy: torch.Tensor,
    has_occ: bool,
    vf_prop: torch.Tensor,
    sw: torch.Tensor,
    ign_or_dummy: torch.Tensor,
    has_ign: bool,
    halo_radius: int,
    min_pair_pixels: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    z5 = _norm_5d_prop(mask_logits)
    y5 = _norm_5d_prop(target_masks)
    bsz, t_full, _, h, w = z5.shape
    dev = z5.device
    t_pairs = t_full - 2
    n_pairs = bsz * t_pairs

    if y5.shape[-2:] != (h, w):
        y5 = F.interpolate(
            y5.float().reshape(bsz * t_full, 1, y5.shape[-2], y5.shape[-1]),
            size=(h, w),
            mode="nearest",
        ).reshape(bsz, t_full, 1, h, w)

    if has_ign:
        ign5 = _norm_5d_prop(ign_or_dummy)
        ign_prop = ign5[:, 1:] if ign5.shape[1] == t_full else ign5[:, : t_full - 1]
        if ign_prop.shape[-2:] != (h, w):
            ign_prop = F.interpolate(
                ign_prop.float().reshape(bsz * (t_full - 1), 1, ign_prop.shape[-2], ign_prop.shape[-1]),
                size=(h, w),
                mode="nearest",
            ).reshape(bsz, t_full - 1, 1, h, w)
    else:
        ign_prop = ign_or_dummy

    bh, bw = 32, 128
    ntx = triton.cdiv(w, bw)
    nty = triton.cdiv(h, bh)
    n_tiles = ntx * nty
    r = max(0, int(halo_radius))
    t_prop = t_full - 1
    n_prop = bsz * t_prop

    tmp_h = torch.empty((n_prop, h, w), device=dev, dtype=torch.uint8)
    gt_vis_i32 = torch.zeros((bsz, t_prop), device=dev, dtype=torch.int32)
    mpair = torch.empty((n_pairs, h, w), device=dev, dtype=torch.uint8)
    tile_cnt = torch.empty((n_pairs, n_tiles), device=dev, dtype=torch.float32)
    tile_dsq = torch.empty((n_pairs, n_tiles), device=dev, dtype=torch.float32)

    _fast_triton_launch(
        _g9_flicker_halo_h_kernel,
        f"g9_flicker_halo_h_r{r}",
        ("g9_flicker_halo_h", r, str(y5.dtype), bh, bw, dev.index),
        (ntx, nty, n_prop),
        (y5, tmp_h, gt_vis_i32, h, w, t_prop, y5.stride(0), y5.stride(1), y5.stride(3), y5.stride(4)),
        {"R": r, "BH": bh, "BW": bw, "num_warps": 8},
        dev,
    )

    s_ib = ign_prop.stride(0) if has_ign else 0
    s_it = ign_prop.stride(1) if has_ign else 0
    s_ih = ign_prop.stride(3) if has_ign else 0
    s_iw = ign_prop.stride(4) if has_ign else 0
    _fast_triton_launch(
        _g9_flicker_fwd_kernel,
        f"g9_flicker_fwd_r{r}_ig{int(has_ign)}",
        ("g9_flicker_fwd", r, has_ign, str(z5.dtype), str(ign_prop.dtype) if has_ign else "none", bh, bw, dev.index),
        (ntx, nty, n_pairs),
        (
            z5,
            tmp_h,
            ign_prop,
            mpair,
            tile_cnt,
            tile_dsq,
            h,
            w,
            t_pairs,
            n_tiles,
            z5.stride(0),
            z5.stride(1),
            z5.stride(3),
            z5.stride(4),
            s_ib,
            s_it,
            s_ih,
            s_iw,
        ),
        {"R": r, "HAS_IGN": has_ign, "BH": bh, "BW": bw, "num_warps": 8},
        dev,
    )

    pair_meta = torch.empty((n_pairs, 4), device=dev, dtype=torch.float32)
    block_t = 64 if n_tiles <= 64 else 256
    _fast_triton_launch(
        _g9_flicker_pair_reduce_kernel,
        f"g9_flicker_pair_red_b{block_t}",
        ("g9_flicker_pair_red", block_t, dev.index),
        (n_pairs,),
        (tile_cnt, tile_dsq, vf_prop.reshape(-1), sw.reshape(-1), pair_meta, t_pairs, n_tiles, float(min_pair_pixels)),
        {"BLOCK_T": block_t, "num_warps": 4},
        dev,
    )

    loss_out = torch.empty((), device=dev, dtype=torch.float32)
    pair_bwd_scale = torch.empty((n_pairs,), device=dev, dtype=torch.float32)
    mp_p = n_pairs > 1024
    bp = 1024 if mp_p else _next_pow2_capped(n_pairs, 1024)
    _fast_triton_launch(
        _g9_flicker_sum_pairs_kernel,
        f"g9_flicker_sum_mp{int(mp_p)}",
        ("g9_flicker_sum", bp, mp_p, dev.index),
        (1,),
        (pair_meta, loss_out, pair_bwd_scale, n_pairs),
        {"BLOCK_P": bp, "MULTI_PASS_P": mp_p, "num_warps": 4},
        dev,
    )

    if has_occ:
        occ2 = occ_or_dummy.reshape(bsz, t_full)
        occ_loss_out = torch.empty((), device=dev, dtype=torch.float32)
        docc_unit = torch.empty((bsz, t_full), device=dev, dtype=torch.float32)
        mp_o = (bsz * t_full) > 1024
        bo = 1024 if mp_o else _next_pow2_capped(max(n_pairs, bsz * t_full), 1024)
        _fast_triton_launch(
            _g9_flicker_occ_fwd_kernel,
            f"g9_flicker_occ_mp{int(mp_o)}",
            ("g9_flicker_occ", str(occ2.dtype), bo, mp_o, dev.index),
            (1,),
            (
                occ2,
                gt_vis_i32,
                vf_prop.reshape(-1),
                sw.reshape(-1),
                occ_loss_out,
                docc_unit,
                bsz,
                t_full,
                t_pairs,
                occ2.stride(0),
                occ2.stride(1),
            ),
            {"BLOCK_P": bo, "MULTI_PASS_P": mp_o, "num_warps": 4},
            dev,
        )
    else:
        occ_loss_out = torch.zeros((), device=dev, dtype=torch.float32)
        docc_unit = torch.empty((1,), device=dev, dtype=torch.float32)

    return loss_out, occ_loss_out, mpair, pair_bwd_scale, docc_unit


def _flicker_bwd_cuda_impl(
    grad_out: torch.Tensor,
    mask_logits: torch.Tensor,
    mpair: torch.Tensor,
    pair_bwd_scale: torch.Tensor,
) -> torch.Tensor:
    z5 = _norm_5d_prop(mask_logits)
    dz5 = torch.empty_like(z5)
    dz5[:, 0].zero_()
    bsz, t_full, _, h, w = z5.shape
    t_prop = t_full - 1
    dev = z5.device
    bh, bw = 32, 128
    ntx = triton.cdiv(w, bw)
    nty = triton.cdiv(h, bh)
    g_out_f = grad_out.to(device=dev, dtype=torch.float32).reshape(())

    _fast_triton_launch(
        _g9_flicker_bwd_kernel,
        "g9_flicker_bwd",
        ("g9_flicker_bwd", str(z5.dtype), bh, bw, dev.index),
        (ntx, nty, bsz * t_prop),
        (
            z5,
            mpair,
            pair_bwd_scale,
            g_out_f,
            dz5,
            h,
            w,
            t_prop,
            z5.stride(0),
            z5.stride(1),
            z5.stride(3),
            z5.stride(4),
            dz5.stride(0),
            dz5.stride(1),
            dz5.stride(3),
            dz5.stride(4),
        ),
        {"BH": bh, "BW": bw, "num_warps": 8},
        dev,
    )
    return dz5.squeeze(2) if mask_logits.ndim == 4 else dz5


@torch.library.custom_op("gb300_vos_gen9::flicker_fwd", mutates_args=())
def _flicker_fwd_op(
    mask_logits: torch.Tensor,
    target_masks: torch.Tensor,
    occ_or_dummy: torch.Tensor,
    has_occ: bool,
    vf_prop: torch.Tensor,
    sw: torch.Tensor,
    ign_or_dummy: torch.Tensor,
    has_ign: bool,
    halo_radius: int,
    min_pair_pixels: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return _flicker_fwd_cuda_impl(
        mask_logits, target_masks, occ_or_dummy, has_occ, vf_prop, sw, ign_or_dummy, has_ign, halo_radius, min_pair_pixels
    )


@_flicker_fwd_op.register_fake
def _(mask_logits, target_masks, occ_or_dummy, has_occ, vf_prop, sw, ign_or_dummy, has_ign, halo_radius, min_pair_pixels):
    z5 = _norm_5d_prop(mask_logits)
    b = z5.shape[0]
    t_full = z5.shape[1]
    n_p = b * max(0, t_full - 2)
    h, w = z5.shape[-2], z5.shape[-1]
    dev = z5.device
    return (
        torch.empty((), device=dev, dtype=torch.float32),
        torch.empty((), device=dev, dtype=torch.float32),
        torch.empty((n_p, h, w), device=dev, dtype=torch.uint8),
        torch.empty((n_p,), device=dev, dtype=torch.float32),
        torch.empty((b, t_full) if has_occ else (1,), device=dev, dtype=torch.float32),
    )


def _flicker_fwd_autocast(mask_logits, target_masks, occ_or_dummy, has_occ, vf_prop, sw, ign_or_dummy, has_ign, halo_radius, min_pair_pixels):
    with torch.amp.autocast("cuda", enabled=False):
        return _flicker_fwd_op(
            mask_logits, target_masks, occ_or_dummy, has_occ, vf_prop, sw, ign_or_dummy, has_ign, halo_radius, min_pair_pixels
        )


_GEN9_LOSS_LIB.impl("flicker_fwd", _flicker_fwd_autocast, "AutocastCUDA")


@torch.library.custom_op("gb300_vos_gen9::flicker_bwd", mutates_args=())
def _flicker_bwd_op(
    grad_out: torch.Tensor,
    mask_logits: torch.Tensor,
    mpair: torch.Tensor,
    pair_bwd_scale: torch.Tensor,
) -> torch.Tensor:
    return _flicker_bwd_cuda_impl(grad_out, mask_logits, mpair, pair_bwd_scale)


@_flicker_bwd_op.register_fake
def _(grad_out, mask_logits, mpair, pair_bwd_scale):
    return torch.empty_like(mask_logits)


def _flicker_bwd_autocast(grad_out, mask_logits, mpair, pair_bwd_scale):
    with torch.amp.autocast("cuda", enabled=False):
        return _flicker_bwd_op(grad_out, mask_logits, mpair, pair_bwd_scale)


_GEN9_LOSS_LIB.impl("flicker_bwd", _flicker_bwd_autocast, "AutocastCUDA")


def _flicker_setup_context(ctx: Any, inputs: tuple[Any, ...], output: tuple[Any, ...]) -> None:
    mask_logits, _target_masks, occ_or_dummy, has_occ = inputs[:4]
    _loss, _occ_loss, mpair, pair_bwd_scale, docc_unit = output
    ctx.save_for_backward(mask_logits, mpair, pair_bwd_scale, docc_unit)
    ctx.has_occ = bool(has_occ)
    ctx.occ_shape = tuple(occ_or_dummy.shape)
    ctx.occ_dtype = occ_or_dummy.dtype


def _flicker_autograd_bwd(
    ctx: Any,
    grad_loss: torch.Tensor | None,
    grad_occ: torch.Tensor | None,
    *_unused: Any,
) -> tuple[Any, ...]:
    mask_logits, mpair, pair_bwd_scale, docc_unit = ctx.saved_tensors
    dz = _flicker_bwd_op(grad_loss, mask_logits, mpair, pair_bwd_scale) if grad_loss is not None else None
    if ctx.has_occ and grad_occ is not None:
        d_occ = (grad_occ.to(dtype=torch.float32) * docc_unit).reshape(ctx.occ_shape).to(dtype=ctx.occ_dtype)
    else:
        d_occ = None
    return (dz, None, d_occ) + (None,) * 7


_flicker_fwd_op.register_autograd(_flicker_autograd_bwd, setup_context=_flicker_setup_context)


def triton_temporal_flicker_loss(
    mask_logits: torch.Tensor,
    target_masks: torch.Tensor,
    *,
    occ_logits: torch.Tensor | None = None,
    valid_frame_mask: torch.Tensor | None = None,
    ignore_pixel_mask: torch.Tensor | None = None,
    sample_weights: torch.Tensor | None = None,
    halo_radius: int = 3,
    min_pair_pixels: float = 16.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gen 9 Pure-Triton 3.9 `L_flicker` (`mask_flicker`, `occ_flicker`), CPU/CUDA safe."""
    z5 = _norm_5d_prop(mask_logits)
    bsz, t_full = z5.shape[0], z5.shape[1]
    if t_full <= 2:
        zero = mask_logits.sum(dtype=torch.float32) * 0.0
        return zero, (occ_logits.sum(dtype=torch.float32) * 0.0 if occ_logits is not None else zero)
    if (not _HAS_TRITON) or (not mask_logits.is_cuda) or mask_logits.dtype == torch.float64:
        return temporal_flicker_loss_pytorch(
            mask_logits,
            target_masks,
            occ_logits=occ_logits,
            valid_frame_mask=valid_frame_mask,
            ignore_pixel_mask=ignore_pixel_mask,
            sample_weights=sample_weights,
            halo_radius=halo_radius,
            min_pair_pixels=min_pair_pixels,
        )

    dev = mask_logits.device
    vf_prop, sw = _prepare_vf_sw(bsz, t_full, t_full - 1, True, valid_frame_mask, sample_weights, dev)
    has_occ = occ_logits is not None
    occ_arg = occ_logits if has_occ else torch.empty((1,), device=dev, dtype=torch.float32)
    has_ign = ignore_pixel_mask is not None
    ign_arg = ignore_pixel_mask if has_ign else torch.empty((1,), device=dev, dtype=torch.uint8)
    mask_flicker, occ_flicker, _, _, _ = _flicker_fwd_op(
        mask_logits,
        target_masks,
        occ_arg,
        has_occ,
        vf_prop,
        sw,
        ign_arg,
        has_ign,
        int(halo_radius),
        float(min_pair_pixels),
    )
    return mask_flicker, occ_flicker


# --- Proto Custom Op (`gb300_vos_gen9::proto_{fwd,bwd}`) ---


def _proto_fwd_cuda_impl(
    q: torch.Tensor,
    k: torch.Tensor,
    y0: torch.Tensor,
    yt: torch.Tensor,
    dt: torch.Tensor,
    vf: torch.Tensor,
    sw: torch.Tensor,
    tau_same: float,
    tau_anc: float,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    bsz, t_full, n_tok, c_dim = q.shape
    t_sub = t_full - 1
    n_frames = bsz * t_sub
    dev = q.device
    k3 = k[:, 0] if k.ndim == 4 else k  # (B, N, C)

    block_c = 1
    while block_c < c_dim:
        block_c *= 2
    block_c = max(32, block_c)
    block_n = 64 if block_c <= 256 else 32

    k0_hat = torch.empty((bsz, c_dim), device=dev, dtype=torch.float32)
    k0_invn = torch.empty((bsz,), device=dev, dtype=torch.float32)
    vis_anc = torch.empty((bsz,), device=dev, dtype=torch.float32)

    _fast_triton_launch(
        _g9_proto_pool_k0_kernel,
        f"g9_proto_k0_c{block_c}",
        ("g9_proto_k0", str(k3.dtype), block_n, block_c, dev.index),
        (bsz,),
        (k3, y0.contiguous(), k0_hat, k0_invn, vis_anc, n_tok, c_dim, float(eps), k3.stride(0), k3.stride(1), k3.stride(2)),
        {"BLOCK_N": block_n, "BLOCK_C": block_c, "num_warps": 4},
        dev,
    )

    qt_hat = torch.empty((n_frames, c_dim), device=dev, dtype=torch.float32)
    qs_hat = torch.empty((n_frames, c_dim), device=dev, dtype=torch.float32)
    qt_invn = torch.empty((n_frames,), device=dev, dtype=torch.float32)
    qs_invn = torch.empty((n_frames,), device=dev, dtype=torch.float32)
    frame_meta = torch.empty((n_frames, 8), device=dev, dtype=torch.float32)

    _fast_triton_launch(
        _g9_proto_frame_fwd_kernel,
        f"g9_proto_fwd_c{block_c}",
        ("g9_proto_fwd", str(q.dtype), block_n, block_c, dev.index),
        (n_frames,),
        (
            q,
            yt.contiguous(),
            dt.contiguous(),
            k0_hat,
            vis_anc,
            vf.reshape(-1),
            sw.reshape(-1),
            qt_hat,
            qs_hat,
            qt_invn,
            qs_invn,
            frame_meta,
            t_sub,
            n_tok,
            c_dim,
            float(tau_same),
            float(tau_anc),
            float(eps),
            q.stride(0),
            q.stride(1),
            q.stride(2),
            q.stride(3),
        ),
        {"BLOCK_N": block_n, "BLOCK_C": block_c, "num_warps": 4},
        dev,
    )

    loss_out = torch.empty((), device=dev, dtype=torch.float32)
    inv_wtot = torch.empty((), device=dev, dtype=torch.float32)
    mp_f = n_frames > 1024
    bf = 1024 if mp_f else _next_pow2_capped(n_frames, 1024)
    _fast_triton_launch(
        _g9_proto_sum_frames_kernel,
        f"g9_proto_sum_mp{int(mp_f)}",
        ("g9_proto_sum", bf, mp_f, dev.index),
        (1,),
        (frame_meta, loss_out, inv_wtot, n_frames),
        {"BLOCK_F": bf, "MULTI_PASS_F": mp_f, "num_warps": 4},
        dev,
    )
    return loss_out, k0_hat, k0_invn, qt_hat, qs_hat, qt_invn, qs_invn, frame_meta, inv_wtot


def _proto_bwd_cuda_impl(
    grad_out: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    y0: torch.Tensor,
    yt: torch.Tensor,
    dt: torch.Tensor,
    k0_hat: torch.Tensor,
    k0_invn: torch.Tensor,
    qt_hat: torch.Tensor,
    qs_hat: torch.Tensor,
    qt_invn: torch.Tensor,
    qs_invn: torch.Tensor,
    frame_meta: torch.Tensor,
    inv_wtot: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    bsz, t_full, n_tok, c_dim = q.shape
    t_sub = t_full - 1
    dev = q.device
    dq = torch.zeros_like(q)
    dk = torch.zeros_like(k)
    dk3 = dk[:, 0] if dk.ndim == 4 else dk

    block_c = 1
    while block_c < c_dim:
        block_c *= 2
    block_c = max(32, block_c)
    block_n = 64 if block_c <= 256 else 32
    g_out_f = grad_out.to(device=dev, dtype=torch.float32).reshape(())

    _fast_triton_launch(
        _g9_proto_bwd_q_kernel,
        f"g9_proto_bwd_q_c{block_c}",
        ("g9_proto_bwd_q", str(dq.dtype), block_n, block_c, dev.index),
        (triton.cdiv(n_tok, block_n), bsz * t_sub),
        (
            yt.contiguous(),
            dt.contiguous(),
            k0_hat,
            qt_hat,
            qs_hat,
            qt_invn,
            qs_invn,
            frame_meta,
            inv_wtot,
            g_out_f,
            dq,
            t_sub,
            n_tok,
            c_dim,
            dq.stride(0),
            dq.stride(1),
            dq.stride(2),
            dq.stride(3),
        ),
        {"BLOCK_N": block_n, "BLOCK_C": block_c, "num_warps": 4},
        dev,
    )
    _fast_triton_launch(
        _g9_proto_bwd_k0_kernel,
        f"g9_proto_bwd_k0_c{block_c}",
        ("g9_proto_bwd_k0", str(dk3.dtype), block_n, block_c, dev.index),
        (triton.cdiv(n_tok, block_n), bsz),
        (
            y0.contiguous(),
            k0_hat,
            k0_invn,
            qs_hat,
            frame_meta,
            inv_wtot,
            g_out_f,
            dk3,
            t_sub,
            n_tok,
            c_dim,
            float(eps),
            dk3.stride(0),
            dk3.stride(1),
            dk3.stride(2),
        ),
        {"BLOCK_N": block_n, "BLOCK_C": block_c, "num_warps": 4},
        dev,
    )
    return dq, dk


@torch.library.custom_op("gb300_vos_gen9::proto_fwd", mutates_args=())
def _proto_fwd_op(
    q: torch.Tensor,
    k: torch.Tensor,
    y0: torch.Tensor,
    yt: torch.Tensor,
    dt: torch.Tensor,
    vf: torch.Tensor,
    sw: torch.Tensor,
    tau_same: float,
    tau_anc: float,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return _proto_fwd_cuda_impl(q, k, y0, yt, dt, vf, sw, tau_same, tau_anc, eps)


@_proto_fwd_op.register_fake
def _(q, k, y0, yt, dt, vf, sw, tau_same, tau_anc, eps):
    b, t_full, _n, c = q.shape
    nf = b * max(0, t_full - 1)
    dev = q.device
    return (
        torch.empty((), device=dev, dtype=torch.float32),
        torch.empty((b, c), device=dev, dtype=torch.float32),
        torch.empty((b,), device=dev, dtype=torch.float32),
        torch.empty((nf, c), device=dev, dtype=torch.float32),
        torch.empty((nf, c), device=dev, dtype=torch.float32),
        torch.empty((nf,), device=dev, dtype=torch.float32),
        torch.empty((nf,), device=dev, dtype=torch.float32),
        torch.empty((nf, 8), device=dev, dtype=torch.float32),
        torch.empty((), device=dev, dtype=torch.float32),
    )


def _proto_fwd_autocast(q, k, y0, yt, dt, vf, sw, tau_same, tau_anc, eps):
    with torch.amp.autocast("cuda", enabled=False):
        return _proto_fwd_op(q, k, y0, yt, dt, vf, sw, tau_same, tau_anc, eps)


_GEN9_LOSS_LIB.impl("proto_fwd", _proto_fwd_autocast, "AutocastCUDA")


@torch.library.custom_op("gb300_vos_gen9::proto_bwd", mutates_args=())
def _proto_bwd_op(
    grad_out: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    y0: torch.Tensor,
    yt: torch.Tensor,
    dt: torch.Tensor,
    k0_hat: torch.Tensor,
    k0_invn: torch.Tensor,
    qt_hat: torch.Tensor,
    qs_hat: torch.Tensor,
    qt_invn: torch.Tensor,
    qs_invn: torch.Tensor,
    frame_meta: torch.Tensor,
    inv_wtot: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _proto_bwd_cuda_impl(
        grad_out, q, k, y0, yt, dt, k0_hat, k0_invn, qt_hat, qs_hat, qt_invn, qs_invn, frame_meta, inv_wtot, eps
    )


@_proto_bwd_op.register_fake
def _(grad_out, q, k, y0, yt, dt, k0_hat, k0_invn, qt_hat, qs_hat, qt_invn, qs_invn, frame_meta, inv_wtot, eps):
    return torch.empty_like(q), torch.empty_like(k)


def _proto_bwd_autocast(grad_out, q, k, y0, yt, dt, k0_hat, k0_invn, qt_hat, qs_hat, qt_invn, qs_invn, frame_meta, inv_wtot, eps):
    with torch.amp.autocast("cuda", enabled=False):
        return _proto_bwd_op(
            grad_out, q, k, y0, yt, dt, k0_hat, k0_invn, qt_hat, qs_hat, qt_invn, qs_invn, frame_meta, inv_wtot, eps
        )


_GEN9_LOSS_LIB.impl("proto_bwd", _proto_bwd_autocast, "AutocastCUDA")


def _proto_setup_context(ctx: Any, inputs: tuple[Any, ...], output: tuple[Any, ...]) -> None:
    q, k, y0, yt, dt = inputs[:5]
    eps = inputs[9]
    _loss, k0_hat, k0_invn, qt_hat, qs_hat, qt_invn, qs_invn, frame_meta, inv_wtot = output
    ctx.save_for_backward(q, k, y0, yt, dt, k0_hat, k0_invn, qt_hat, qs_hat, qt_invn, qs_invn, frame_meta, inv_wtot)
    ctx.eps = float(eps)


def _proto_autograd_bwd(ctx: Any, grad_loss: torch.Tensor, *_unused: Any) -> tuple[Any, ...]:
    q, k, y0, yt, dt, k0_hat, k0_invn, qt_hat, qs_hat, qt_invn, qs_invn, frame_meta, inv_wtot = ctx.saved_tensors
    dq, dk = _proto_bwd_op(
        grad_loss, q, k, y0, yt, dt, k0_hat, k0_invn, qt_hat, qs_hat, qt_invn, qs_invn, frame_meta, inv_wtot, ctx.eps
    )
    return (dq, dk) + (None,) * 8


_proto_fwd_op.register_autograd(_proto_autograd_bwd, setup_context=_proto_setup_context)


def triton_sibling_proto_loss(
    q: torch.Tensor,
    k: torch.Tensor,
    target_masks: torch.Tensor,
    distractor_mask: torch.Tensor,
    *,
    hw: tuple[int, int] | None = None,
    valid_frame_mask: torch.Tensor | None = None,
    ignore_pixel_mask: torch.Tensor | None = None,
    sample_weights: torch.Tensor | None = None,
    tau_same: float = 0.25,
    tau_anc: float = 0.20,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Gen 9 Pure-Triton 3.9 `L_proto` on `corr_aux["q"]`/`["k"]`, CPU/CUDA safe."""
    bsz, t_full, n_tok, c_dim = q.shape
    if t_full <= 1:
        return q.sum(dtype=torch.float32) * 0.0 + k.sum(dtype=torch.float32) * 0.0
    if (
        (not _HAS_TRITON)
        or (not q.is_cuda)
        or (not k.is_cuda)
        or q.dtype == torch.float64
        or k.dtype == torch.float64
        or c_dim > 512
    ):
        return sibling_proto_loss_pytorch(
            q,
            k,
            target_masks,
            distractor_mask,
            hw=hw,
            valid_frame_mask=valid_frame_mask,
            ignore_pixel_mask=ignore_pixel_mask,
            sample_weights=sample_weights,
            tau_same=tau_same,
            tau_anc=tau_anc,
            eps=eps,
        )

    dev = q.device
    if hw is not None:
        hp, wp = int(hw[0]), int(hw[1])
    else:
        s = int(round(math.sqrt(n_tok)))
        assert s * s == n_tok, f"Non-square N={n_tok} requires explicit hw=(Hp, Wp)"
        hp, wp = s, s

    y_5d = _norm_5d_prop(target_masks).to(device=dev)
    d_5d = _norm_5d_prop(distractor_mask).to(device=dev)
    vf, sw = _prepare_vf_sw(bsz, t_full, t_full - 1, True, valid_frame_mask, sample_weights, dev)

    with torch.no_grad():
        y_s16 = _downsample_s16_tiny_safe(y_5d, hp, wp)
        d_s16 = _downsample_s16_tiny_safe(d_5d, hp, wp)
        if ignore_pixel_mask is not None:
            ign_5d = _align_ignore_5d_full(ignore_pixel_mask, t_full, dev)
            ign_s16 = F.interpolate(
                ign_5d.reshape(bsz * t_full, 1, ign_5d.shape[-2], ign_5d.shape[-1]),
                size=(hp, wp),
                mode="area",
            ).reshape(bsz, t_full, n_tok)
            vc = (ign_s16 < 0.5).float()
            y_s16 = y_s16 * vc
            d_s16 = d_s16 * vc
        d_s16 = d_s16 * (y_s16 < 0.25).float()
        y0 = y_s16[:, 0].contiguous()
        yt = y_s16[:, 1:].contiguous()
        dt = d_s16[:, 1:].contiguous()

    loss, *_ = _proto_fwd_op(
        q, k, y0, yt, dt, vf, sw, float(tau_same), float(tau_anc), float(eps)
    )
    return loss


# =============================================================================
# 7. Drop-In Composite Gen 9 Loss Wrapper (`VOSLossGen9V2`, `patch_vos_loss_gen9_v2`)
# =============================================================================


_NATIVE_GEN9_OWNED_TERMS: tuple[str, ...] = ("proto_loss_weight", "flicker_loss_weight", "flicker_occ_weight")
_NATIVE_GEN9_ENABLE_FLAGS: tuple[str, ...] = ("_enable_proto", "_enable_flicker", "_enable_flicker_occ")


def _reject_overlapping_native_gen9_terms(base_criterion: nn.Module, **_unused: float) -> None:
    """`VOSLossGen9V2` owns proto / flicker supervision: a base (`CompilableVOSLoss` a077ac9+) with its own active
    native proto / flicker terms cannot be shared correctly (native proto would lose `distractor_mask` under
    `use_dist_v2`, metrics would be overwritten, flicker would double-apply), so refuse it (#1378 / #1460)."""
    from gb300_speedup_lab.gen7b_kernels.vos_loss_q4_wave7 import _iter_criterion_chain, _term_is_active

    clash = [
        f"{type(c).__name__}.{name}"
        for c in _iter_criterion_chain(base_criterion)
        for name in _NATIVE_GEN9_OWNED_TERMS
        if _term_is_active(c, name)
    ]
    if clash:
        raise NotImplementedError(
            f"VOSLossGen9V2: base criterion has active native Gen 9 terms {clash}; VOSLossGen9V2 owns proto / flicker "
            "supervision and would apply them twice or starve them. Disable them on the base (or skip vos_loss_gen9_v2)."
        )


def _assert_base_native_gen9_inactive(base_criterion: nn.Module) -> None:
    """Hot-path guard (Python attributes only, no device sync): a base whose native proto / flicker was enabled AFTER
    wrapping (e.g. `base.set_flicker_loss_weight(1)`) must fail closed instead of double-applying."""
    from gb300_speedup_lab.gen7b_kernels.vos_loss_q4_wave7 import _iter_criterion_chain, _own_attr

    for c in _iter_criterion_chain(base_criterion):
        for flag in _NATIVE_GEN9_ENABLE_FLAGS:
            if _own_attr(c, flag, False) is True:
                raise NotImplementedError(
                    f"VOSLossGen9V2: base {type(c).__name__}.{flag} became active after wrapping; proto / flicker would "
                    "be applied twice. Disable it on the base."
                )


class VOSLossGen9V2(nn.Module):
    """Composable Gen 9 Loss Frontier wrapping `VOSLossQ4` (or `VOSLoss`) + `L_dist v2` + `L_proto` + `L_flicker`.

    Guarantees:
      - `0` Loss CUDAGraphs (`VOSLossQ4` eager Pure-Triton core + Pure-Triton Gen 9 terms).
      - All Gen 9 loss weights backed by 0-D FP32 GPU buffers (`0` Dynamo recompiles across ramp/cooldown!).
      - Single-counted `L_dist`: suppresses base criterion's v1 `L_dist` automatically when `use_dist_v2=True`.
      - Clones per-call weight override buffers under `torch.no_grad()` (100% grad-accumulation safe!).
    """

    def __init__(
        self,
        base_criterion: nn.Module,
        *,
        device: torch.device | str | None = None,
        use_dist_v2: bool = True,
        distractor_loss_weight: float | None = None,
        distractor_margin: float | None = None,
        distractor_gamma: float | None = None,
        distractor_guard_radius: int = 2,
        distractor_topk: int = 512,
        distractor_topk_frac: float = 0.5,
        distractor_topk_pixels: int | None = None,
        proto_loss_weight: float = 0.05,
        proto_tau_same: float = 0.25,
        proto_tau_anc: float = 0.20,
        flicker_mask_weight: float = 0.10,
        flicker_occ_weight: float = 0.05,
        flicker_halo_radius: int = 3,
    ) -> None:
        object.__setattr__(self, "_gen9_bufs_ready", False)
        super().__init__()
        from gb300_speedup_lab.gen7b_kernels.vos_loss_q4_wave7 import (
            _coerce_scalar_float,
            _effective_base_gate,
            _effective_base_scalar,
            _iter_criterion_chain,
            _own_attr,
            _to_f32_scalar,
            gated_effective_base_scalar,
            reject_multi_obj_criterion,
            unwrap_transparent_criterion,
        )

        # Pre-validate ALL constructor scalars/ints BEFORE mutating or silencing `base_criterion` (`#1669-P2`).
        pw_f = _coerce_scalar_float("proto_loss_weight", proto_loss_weight)
        fm_f = _coerce_scalar_float("flicker_mask_weight", flicker_mask_weight)
        fo_f = _coerce_scalar_float("flicker_occ_weight", flicker_occ_weight)
        dgr_i = int(_coerce_scalar_float("distractor_guard_radius", distractor_guard_radius))
        dtk_i = int(_coerce_scalar_float("distractor_topk", distractor_topk))
        dtkf_f = _coerce_scalar_float("distractor_topk_frac", distractor_topk_frac)
        pts_f = _coerce_scalar_float("proto_tau_same", proto_tau_same)
        pta_f = _coerce_scalar_float("proto_tau_anc", proto_tau_anc)
        fhr_i = int(_coerce_scalar_float("flicker_halo_radius", flicker_halo_radius))
        reject_multi_obj_criterion(base_criterion, "VOSLossGen9V2")
        _reject_overlapping_native_gen9_terms(
            base_criterion,
            proto_loss_weight=pw_f,
            flicker_mask_weight=fm_f,
            flicker_occ_weight=fo_f,
        )
        self.base_criterion = base_criterion
        _scalar_owner = unwrap_transparent_criterion(base_criterion)
        object.__setattr__(self, "_scalar_owner_fallback", _scalar_owner)
        try:
            _bparams = inspect.signature(_scalar_owner.forward).parameters
            object.__setattr__(self, "_base_fwd_params", frozenset(_bparams))
            object.__setattr__(
                self, "_base_fwd_var_kw", any(p.kind is inspect.Parameter.VAR_KEYWORD for p in _bparams.values())
            )
        except (TypeError, ValueError):
            object.__setattr__(self, "_base_fwd_params", frozenset())
            object.__setattr__(self, "_base_fwd_var_kw", True)
        dev = torch.device(device) if device is not None else self._infer_device(base_criterion)
        self.use_dist_v2 = bool(use_dist_v2)

        _base_eff_dw = gated_effective_base_scalar(base_criterion, "distractor_loss_weight", 0.15)
        eff_dw = (
            _coerce_scalar_float("distractor_loss_weight", distractor_loss_weight)
            if distractor_loss_weight is not None
            else _base_eff_dw
        )
        eff_dm = (
            _coerce_scalar_float("distractor_margin", distractor_margin)
            if distractor_margin is not None
            else gated_effective_base_scalar(base_criterion, "distractor_margin", 0.5)
        )
        eff_dg = (
            _coerce_scalar_float("distractor_gamma", distractor_gamma)
            if distractor_gamma is not None
            else gated_effective_base_scalar(base_criterion, "distractor_gamma", 1.0)
        )

        # Save original effective base distractor weight and silence base v1 L_dist on `_scalar_owner` when needed (#1528/#1576/#1620/#1669).
        _base_dist_gate = _effective_base_gate(base_criterion, "_enable_distractor")
        _base_raw_dw = _effective_base_scalar(base_criterion, "distractor_loss_weight")
        self._base_orig_distractor_weight = float(_base_eff_dw)
        object.__setattr__(self, "_base_orig_dist_enable", _own_attr(_scalar_owner, "_enable_distractor", None))
        self._base_silenced_distractor = False
        object.__setattr__(self, "_q4_saved_dist_state", None)
        object.__setattr__(self, "_comp_silenced_buf_ver", None)
        if self.use_dist_v2:
            if distractor_topk_pixels is not None and int(_coerce_scalar_float("distractor_topk_pixels", distractor_topk_pixels)) > 0:
                raise NotImplementedError(
                    "VOSLossGen9V2(use_dist_v2=True) uses `distractor_topk`, not v1 `distractor_topk_pixels`"
                )
            for _bc in _iter_criterion_chain(base_criterion):
                if _bc is self:
                    continue
                if int(_own_attr(_bc, "distractor_topk_pixels", 0) or 0) > 0:
                    raise NotImplementedError(
                        f"VOSLossGen9V2(use_dist_v2=True): base `{type(_bc).__name__}` has `distractor_topk_pixels > 0`, "
                        "which would be silenced; pass `use_dist_v2=False` to preserve base v1 top-K distractor."
                    )
                _bc_bufs = getattr(_bc, "__dict__", {}).get("_buffers", {}) or {}
                _bc_dmp_b = _bc_bufs.get("_buf_distractor_min_pixels")
                _bc_sc = _own_attr(_bc, "_py_scalars")
                if isinstance(_bc_dmp_b, torch.Tensor) and _bc_dmp_b.numel() == 1 and not _bc_dmp_b.is_meta:
                    _bc_dmp = float(_bc_dmp_b.detach().float().item())
                elif isinstance(_bc_sc, dict) and "distractor_min_pixels" in _bc_sc:
                    _bc_dmp = float(_bc_sc["distractor_min_pixels"])
                else:
                    _raw_bdmp = _own_attr(_bc, "distractor_min_pixels", None)
                    _bc_dmp = float(_raw_bdmp) if isinstance(_raw_bdmp, (int, float)) and not isinstance(_raw_bdmp, bool) else None
                if _bc_dmp is not None and _to_f32_scalar(_bc_dmp) != 4.0:
                    raise NotImplementedError(
                        f"VOSLossGen9V2(use_dist_v2=True): base `{type(_bc).__name__}` has `distractor_min_pixels={_bc_dmp}` != 4.0, "
                        "which would be silenced; pass `use_dist_v2=False` to preserve base `distractor_min_pixels`."
                    )
            if (_base_dist_gate is not False) and (_base_raw_dw is None or _base_raw_dw != 0.0):
                if "_q4_mutated_scalars" in getattr(_scalar_owner, "__dict__", {}):
                    _q4_mut = _scalar_owner.__dict__["_q4_mutated_scalars"]
                    _q4_gen = _scalar_owner.__dict__.get("_q4_scalar_gen", {})
                    _q4_last = _scalar_owner.__dict__.get("_q4_last_set_buf", {})
                    _q4_db = _scalar_owner._buf_distractor_loss_weight
                    _sv_py0 = float(_scalar_owner._py_scalars["distractor_loss_weight"])
                    from gb300_speedup_lab.gen7b_kernels.vos_loss_q4_wave7 import _SCALAR_BANK_INDEX, _private_ro_ctx

                    _sb_dist_idx = _SCALAR_BANK_INDEX["distractor_loss_weight"]
                    _q4_msnap0 = getattr(_scalar_owner, "__dict__", {}).get("_meta_pre_snapshot")
                    _q4_sb_snap0 = _q4_msnap0.get("_buf_scalar_bank") if isinstance(_q4_msnap0, dict) else None
                    if not _q4_db.is_meta:
                        _sv_buf0 = float(_q4_db.detach().float().item())
                    elif isinstance(_q4_sb_snap0, torch.Tensor) and not _q4_sb_snap0.is_meta:
                        _sv_buf0 = float(_q4_sb_snap0[_sb_dist_idx].detach().float().item())
                    else:
                        _sv_buf0 = _sv_py0
                    _sv_en0 = bool(_scalar_owner._enable_distractor)
                    _sv_gen0 = int(_q4_gen.get("distractor_loss_weight", 0)) if isinstance(_q4_gen, dict) else 0
                    _sv_mut0 = "distractor_loss_weight" in _q4_mut
                    _sv_last0 = _q4_last.get("distractor_loss_weight")
                    _did_tag_negz = False

                    with _private_ro_ctx(_q4_db), torch.no_grad():
                        _scalar_owner._py_scalars["distractor_loss_weight"] = 0.0
                        # Tag silenced slot `[6]` in shared `_buf_scalar_bank` with IEEE-754 `-0.0` (`copysign < 0`,
                        # `== 0.0` everywhere, preserved across `.half()`/`.bfloat16()`/`.double()`/`deepcopy`/`pickle`)
                        # so sibling scalar edits never false-trigger `buf_touched`, while explicit `.zero_()` / `.fill_(0.0)`
                        # flips sign to `+0.0` (`#1576-P1-5` + `#1669-6d` + `#1700-5b`).
                        if not _q4_db.is_meta:
                            _q4_db.copy_(torch.copysign(torch.zeros_like(_q4_db), torch.tensor(-1.0, dtype=_q4_db.dtype, device=_q4_db.device)))
                            _did_tag_negz = True
                        elif isinstance(_q4_msnap0, dict) and isinstance(_q4_sb_snap0, torch.Tensor) and not _q4_sb_snap0.is_meta:
                            _new_q4_ms0 = dict(_q4_msnap0)
                            with torch.inference_mode(False):
                                _sbc0 = _q4_sb_snap0.detach().clone()
                                _sbc0[_sb_dist_idx].copy_(
                                    torch.copysign(
                                        torch.zeros_like(_sbc0[_sb_dist_idx]),
                                        torch.tensor(-1.0, dtype=_sbc0.dtype, device=_sbc0.device),
                                    )
                                )
                                _new_q4_ms0["_buf_scalar_bank"] = _sbc0
                                if isinstance(_q4_msnap0.get("_buf_call_w8"), torch.Tensor) and not _q4_msnap0["_buf_call_w8"].is_meta:
                                    _w8c0 = _q4_msnap0["_buf_call_w8"].detach().clone()
                                    _w8c0[6].fill_(0.0)
                                    _new_q4_ms0["_buf_call_w8"] = _w8c0
                            object.__setattr__(_scalar_owner, "_meta_pre_snapshot", _new_q4_ms0)
                            _did_tag_negz = True
                        if isinstance(_q4_last, dict):
                            _q4_last["distractor_loss_weight"] = 0.0
                    object.__setattr__(
                        self,
                        "_q4_saved_dist_state",
                        (
                            _sv_buf0,
                            _sv_py0,
                            _sv_en0,
                            _sv_gen0,
                            _sv_mut0,
                            _sv_last0,
                            _did_tag_negz,
                        ),
                    )
                    object.__setattr__(_scalar_owner, "_enable_distractor", False)
                    self._base_silenced_distractor = True
                elif hasattr(_scalar_owner, "set_distractor_loss_weight"):
                    _c_dbuf = getattr(_scalar_owner, "__dict__", {}).get("_buffers", {}).get("_buf_distractor_loss_weight")
                    if isinstance(_c_dbuf, torch.Tensor) and _c_dbuf.is_meta and type(_scalar_owner).__name__ == "CompilableVOSLoss":
                        _osc_m = _own_attr(_scalar_owner, "_py_scalars")
                        if isinstance(_osc_m, dict) and "distractor_loss_weight" in _osc_m:
                            _osc_m["distractor_loss_weight"] = 0.0
                    else:
                        _scalar_owner.set_distractor_loss_weight(0.0)
                    if isinstance(_own_attr(_scalar_owner, "_enable_distractor", None), bool):
                        object.__setattr__(_scalar_owner, "_enable_distractor", False)
                    if isinstance(_c_dbuf, torch.Tensor) and not _c_dbuf.is_meta:
                        from gb300_speedup_lab.gen7b_kernels.vos_loss_q4_wave7 import _private_ro_ctx

                        with _private_ro_ctx(_c_dbuf), torch.no_grad():
                            _c_dbuf.copy_(
                                torch.copysign(
                                    torch.zeros_like(_c_dbuf),
                                    torch.tensor(-1.0, dtype=_c_dbuf.dtype, device=_c_dbuf.device),
                                )
                            )
                        object.__setattr__(self, "_comp_silenced_negzero", True)
                    self._base_silenced_distractor = True
                elif hasattr(_scalar_owner, "distractor_loss_weight"):
                    _scalar_owner.distractor_loss_weight = 0.0
                    self._base_silenced_distractor = True
        else:
            # `use_dist_v2=False`: base owns distractor supervision, so validate `distractor_topk_pixels` support BEFORE
            # mutating `_scalar_owner` (`#1644-P2c`), then forward explicit constructor overrides (#1576/#1620).
            tk_iv: int | None = None
            has_tk_support = False
            if distractor_topk_pixels is not None:
                tk_iv = int(_coerce_scalar_float("distractor_topk_pixels", distractor_topk_pixels))
                has_tk_support = (
                    not getattr(_scalar_owner, "_q4_wave7_patched", False)
                    and not getattr(_scalar_owner, "_bufs_ready", False)
                    and (
                        callable(getattr(_scalar_owner, "set_distractor_topk_pixels", None))
                        or hasattr(_scalar_owner, "distractor_topk_pixels")
                    )
                )
                if tk_iv > 0 and not has_tk_support:
                    raise NotImplementedError(
                        f"VOSLossGen9V2 base does not implement `distractor_topk_pixels` (got {distractor_topk_pixels!r})"
                    )
            if eff_dw > 0.0 and getattr(_scalar_owner, "_bufs_ready", False):
                raise NotImplementedError(
                    f"VOSLossGen9V2(use_dist_v2=False) base `{type(_scalar_owner).__name__}` does not implement `distractor_loss_weight` (got {eff_dw!r})"
                )
            if distractor_loss_weight is not None:
                if hasattr(_scalar_owner, "set_distractor_loss_weight"):
                    _scalar_owner.set_distractor_loss_weight(eff_dw)
                elif hasattr(_scalar_owner, "distractor_loss_weight"):
                    _scalar_owner.distractor_loss_weight = eff_dw
            if distractor_margin is not None and hasattr(_scalar_owner, "distractor_margin"):
                setattr(_scalar_owner, "distractor_margin", eff_dm)
            if distractor_gamma is not None and hasattr(_scalar_owner, "distractor_gamma"):
                setattr(_scalar_owner, "distractor_gamma", eff_dg)
            if tk_iv is not None and has_tk_support:
                setter_tk0 = getattr(_scalar_owner, "set_distractor_topk_pixels", None)
                if callable(setter_tk0):
                    setter_tk0(tk_iv)
                else:
                    setattr(_scalar_owner, "distractor_topk_pixels", tk_iv)

        self.distractor_loss_weight = eff_dw
        self.distractor_margin = eff_dm
        self.distractor_gamma = eff_dg
        self.distractor_guard_radius = dgr_i
        self.distractor_topk = dtk_i
        self.distractor_topk_frac = dtkf_f

        self.proto_loss_weight = pw_f
        self.proto_tau_same = pts_f
        self.proto_tau_anc = pta_f

        self.flicker_mask_weight = fm_f
        self.flicker_occ_weight = fo_f
        self.flicker_halo_radius = fhr_i

        # Boolean activity gates (keeps Dynamo guards invariant when annealing non-zero float weights!)
        self._dist_active: bool = eff_dw > 0.0
        self._proto_active: bool = pw_f > 0.0
        self._flick_m_active: bool = fm_f > 0.0
        self._flick_o_active: bool = fo_f > 0.0

        # 0-D FP32 GPU buffers for zero-recompile annealing (allocated outside `inference_mode`, `#1669-1`)
        with torch.inference_mode(False):
            self.register_buffer("_buf_dist_w", torch.tensor(eff_dw, dtype=torch.float32, device=dev), persistent=False)
            self.register_buffer("_buf_proto_w", torch.tensor(pw_f, dtype=torch.float32, device=dev), persistent=False)
            self.register_buffer("_buf_flick_m_w", torch.tensor(fm_f, dtype=torch.float32, device=dev), persistent=False)
            self.register_buffer("_buf_flick_o_w", torch.tensor(fo_f, dtype=torch.float32, device=dev), persistent=False)
        from gb300_speedup_lab.gen7b_kernels.vos_loss_q4_wave7 import _ensure_lov_seed_slot

        _ensure_lov_seed_slot(self)
        object.__setattr__(self, "_gen9_bufs_ready", True)

    def _apply(self, fn: Any, recurse: bool = True) -> Any:
        # Keep Gen 9 scalar weight buffers strictly in `torch.float32`, moving device only (`#1674-1`),
        # handling full/partial `meta -> to_empty` (`#1845-4b` / `#1853-2a`), preserving direct edits across
        # `real -> meta -> to_empty` (`#1872-3c`), and rolling back on exception (`#1872-4c`).
        g9_f32_map = (
            ("_buf_dist_w", "distractor_loss_weight"),
            ("_buf_proto_w", "proto_loss_weight"),
            ("_buf_flick_m_w", "flicker_mask_weight"),
            ("_buf_flick_o_w", "flicker_occ_weight"),
        )
        orig_buffers = dict(self._buffers)
        meta_snap: dict[str, torch.Tensor] = self.__dict__.get("_meta_pre_snapshot", {})
        if not isinstance(meta_snap, dict):
            meta_snap = {}
        with torch.inference_mode(False):
            pre_f32 = {
                k: (self._buffers[k], self._buffers[k].detach().clone(), attr_n)
                for k, attr_n in g9_f32_map
                if k in self._buffers and isinstance(self._buffers[k], torch.Tensor)
            }
        try:
            ret = super()._apply(fn, recurse=recurse)
            with torch.inference_mode(False):
                new_meta_snap = dict(meta_snap)
                for k, (old_ref, old_t, attr_n) in pre_f32.items():
                    cur_t = self._buffers.get(k)
                    if not isinstance(cur_t, torch.Tensor):
                        continue
                    if old_t.is_meta:
                        if cur_t.is_meta:
                            if cur_t.dtype != torch.float32:
                                self._buffers[k] = torch.empty(old_t.shape, dtype=torch.float32, device="meta")
                        elif k in new_meta_snap:
                            self._buffers[k] = new_meta_snap.pop(k).to(device=cur_t.device, dtype=torch.float32)
                        else:
                            self._buffers[k] = torch.tensor(
                                float(getattr(self, attr_n, 0.0)), dtype=torch.float32, device=cur_t.device
                            )
                    elif cur_t.is_meta:
                        new_meta_snap[k] = old_t.detach().to(device="cpu", dtype=torch.float32).clone()
                        if cur_t.dtype != torch.float32:
                            self._buffers[k] = torch.empty(old_t.shape, dtype=torch.float32, device="meta")
                    elif (cur_t is not old_ref) or cur_t.dtype != torch.float32 or cur_t.device != old_t.device:
                        self._buffers[k] = old_t.to(device=cur_t.device, dtype=torch.float32)
                        new_meta_snap.pop(k, None)
                object.__setattr__(self, "_meta_pre_snapshot", new_meta_snap)
        except BaseException:
            self._buffers.clear()
            self._buffers.update(orig_buffers)
            raise
        return ret

    def _resolve_scalar_owner(self) -> Any:
        from gb300_speedup_lab.gen7b_kernels.vos_loss_q4_wave7 import (
            _isolate_compilable_vos_loss,
            unwrap_transparent_criterion,
        )

        mods = self.__dict__.get("_modules")
        base = mods.get("base_criterion") if isinstance(mods, dict) else None
        owner = unwrap_transparent_criterion(base) if base is not None else self.__dict__.get("_scalar_owner_fallback")
        if self.__dict__.get("_gb300_dp_replica", False) and not torch.compiler.is_compiling():
            # Strip source-bound `_compiled_call_impl` on ALL replicated child base types (`#1853-3b`),
            # traverse `_modules["_orig_mod"]` + rebind `OptimizedModule.forward` onto replicated `_orig_mod` (`#1872-4a`),
            # and isolate upstream `CompilableVOSLoss` replicas (`#1843-2a` / `#1846-1`).
            cur_m: Any = base
            seen_cm: set[int] = set()
            while isinstance(cur_m, nn.Module) and id(cur_m) not in seen_cm:
                seen_cm.add(id(cur_m))
                cur_m.__dict__.pop("_compiled_call_impl", None)
                cmods = cur_m.__dict__.get("_modules")
                nxt = cmods.get("_orig_mod") if isinstance(cmods, dict) else None
                if not isinstance(nxt, nn.Module):
                    nxt = cur_m.__dict__.get("_orig_mod")
                if (
                    type(cur_m).__name__ == "OptimizedModule"
                    and isinstance(nxt, nn.Module)
                    and hasattr(cur_m, "dynamo_ctx")
                    and getattr(cur_m.__dict__.get("_torchdynamo_orig_callable"), "__self__", None) is not nxt
                ):
                    cur_m.__dict__["_torchdynamo_orig_callable"] = nxt.forward
                    cur_m.__dict__["forward"] = cur_m.dynamo_ctx(nxt.forward)
                if not isinstance(nxt, nn.Module) and isinstance(cmods, dict) and "module" in cmods:
                    nxt = cmods["module"]
                cur_m = nxt
            if isinstance(owner, nn.Module):
                owner.__dict__.pop("_compiled_call_impl", None)
            if (
                owner is not None
                and type(owner).__name__ == "CompilableVOSLoss"
                and not owner.__dict__.get("_gb300_comp_dp_isolated", False)
            ):
                _isolate_compilable_vos_loss(owner, mark_dp_isolated=True)
        return owner

    @property
    def _scalar_owner(self) -> Any:
        return self._resolve_scalar_owner()

    def __getstate__(self) -> dict[str, Any]:
        from gb300_speedup_lab.gen7b_kernels.vos_loss_q4_wave7 import _make_criterion_pickle_safe

        state = dict(self.__dict__)
        state.pop("_scalar_owner", None)
        state.pop("_compiled_call_impl", None)
        if "_modules" in state and isinstance(state["_modules"], dict):
            mods = dict(state["_modules"])
            if "base_criterion" in mods and mods["base_criterion"] is not None:
                mods["base_criterion"] = _make_criterion_pickle_safe(mods["base_criterion"])
            state["_modules"] = mods
        if "_scalar_owner_fallback" in state and state["_scalar_owner_fallback"] is not None:
            state["_scalar_owner_fallback"] = _make_criterion_pickle_safe(state["_scalar_owner_fallback"])
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        from gb300_speedup_lab.gen7b_kernels.vos_loss_q4_wave7 import (
            _register_lov_seed_slot,
            _restore_stripped_compiled_core,
            unwrap_transparent_criterion,
        )

        st = dict(state)
        legacy_owner = st.pop("_scalar_owner", None)
        st.pop("_compiled_call_impl", None)
        self.__dict__.update(st)
        object.__setattr__(self, "_gb300_dp_replica", False)
        _register_lov_seed_slot(self)
        base = self._modules.get("base_criterion") if "_modules" in self.__dict__ else None
        if base is not None:
            _restore_stripped_compiled_core(base)
            object.__setattr__(self, "_scalar_owner_fallback", unwrap_transparent_criterion(base))
        elif legacy_owner is not None:
            _restore_stripped_compiled_core(legacy_owner)
            object.__setattr__(self, "_scalar_owner_fallback", legacy_owner)
        elif self.__dict__.get("_scalar_owner_fallback") is not None:
            _restore_stripped_compiled_core(self.__dict__["_scalar_owner_fallback"])

    @staticmethod
    def _clone_child_criterion_tree(mod: nn.Module, *, for_dp: bool) -> nn.Module:
        from gb300_speedup_lab.gen7b_kernels.vos_loss_q4_wave7 import _clone_criterion_tree

        return _clone_criterion_tree(mod, for_dp=for_dp)

    def __copy__(self) -> Any:
        from gb300_speedup_lab.gen7b_kernels.vos_loss_q4_wave7 import (
            _private_ro_ctx,
            _register_lov_seed_slot,
        )

        cp = self.__class__.__new__(self.__class__)
        cp.__dict__.update(self.__dict__)
        cp.__dict__.pop("_scalar_owner", None)
        cp.__dict__.pop("_compiled_call_impl", None)
        object.__setattr__(cp, "_gb300_dp_replica", False)
        object.__setattr__(cp, "_buffers", dict(self._buffers))
        object.__setattr__(cp, "_modules", dict(self._modules))
        base_c = cp._modules.get("base_criterion")
        if isinstance(base_c, nn.Module):
            cp._modules["base_criterion"] = self._clone_child_criterion_tree(base_c, for_dp=False)
        with _private_ro_ctx():
            for bk in ("_buf_dist_w", "_buf_proto_w", "_buf_flick_m_w", "_buf_flick_o_w"):
                cur_b = cp._buffers.get(bk)
                if isinstance(cur_b, torch.Tensor) and not cur_b.is_meta:
                    cp._buffers[bk] = cur_b.detach().clone()
        _register_lov_seed_slot(cp)
        return cp

    def _replicate_for_data_parallel(self) -> Any:
        from gb300_speedup_lab.gen7b_kernels.vos_loss_q4_wave7 import (
            _private_ro_ctx,
            _register_lov_seed_slot,
        )

        replica = super()._replicate_for_data_parallel()
        replica.__dict__.pop("_scalar_owner", None)
        replica.__dict__.pop("_compiled_call_impl", None)
        object.__setattr__(replica, "_gb300_dp_replica", True)
        base_r = replica._modules.get("base_criterion") if "_modules" in replica.__dict__ else None
        if isinstance(base_r, nn.Module):
            replica._modules["base_criterion"] = self._clone_child_criterion_tree(base_r, for_dp=True)
        with _private_ro_ctx():
            for bk in ("_buf_dist_w", "_buf_proto_w", "_buf_flick_m_w", "_buf_flick_o_w"):
                cur_b = replica._buffers.get(bk)
                if isinstance(cur_b, torch.Tensor) and not cur_b.is_meta:
                    replica._buffers[bk] = cur_b.detach().clone()
        _register_lov_seed_slot(replica)
        return replica

    @staticmethod
    def _infer_device(mod: nn.Module) -> torch.device:
        # Walk `_modules` / `_buffers` / `_parameters` by `id()` so unhashable custom `nn.Module`s never crash (`#1804-3b`).
        seen: set[int] = set()
        stack: list[Any] = [mod]
        param_dev: torch.device | None = None
        while stack:
            m = stack.pop()
            if m is None or id(m) in seen:
                continue
            seen.add(id(m))
            bufs = getattr(m, "_buffers", None)
            if isinstance(bufs, dict):
                for b in bufs.values():
                    if isinstance(b, torch.Tensor):
                        return b.device
            if param_dev is None:
                params = getattr(m, "_parameters", None)
                if isinstance(params, dict):
                    for p in params.values():
                        if isinstance(p, torch.Tensor):
                            param_dev = p.device
                            break
            kids = getattr(m, "_modules", None)
            if isinstance(kids, dict):
                for ch in reversed(list(kids.values())):
                    if ch is not None and id(ch) not in seen:
                        stack.append(ch)
        if param_dev is not None:
            return param_dev
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(f"'{type(self).__name__}' object has no attribute '{name}'")
        try:
            return super().__getattr__(name)
        except AttributeError:
            if not self.__dict__.get("_gen9_bufs_ready", False) or name in (
                "_buf_dist_w",
                "_buf_proto_w",
                "_buf_flick_m_w",
                "_buf_flick_o_w",
                "_dist_active",
                "_proto_active",
                "_flick_m_active",
                "_flick_o_active",
                "_q4_saved_dist_state",
                "_scalar_owner",
                "_scalar_owner_fallback",
                "_gen9_bufs_ready",
            ):
                raise
            owner = self._resolve_scalar_owner()
            if owner is not None:
                try:
                    return getattr(owner, name)
                except AttributeError:
                    if owner is self.base_criterion:
                        raise
            return getattr(self.base_criterion, name)

    def __setattr__(self, name: str, value: Any) -> None:
        from gb300_speedup_lab.gen7b_kernels.vos_loss_q4_wave7 import (
            _VOS_Q4_SCALAR_FIELDS,
            _coerce_scalar_float,
            _positive_scalar,
            _private_ro_ctx,
            _to_f32_scalar,
        )

        if name == "flicker_loss_weight":
            if isinstance(value, torch.Tensor) or _positive_scalar(value):
                raise NotImplementedError(
                    f"VOSLossGen9V2 splits `flicker_loss_weight` into `flicker_mask_weight` and `flicker_occ_weight` (got {value!r})"
                )
            return
        if (
            self.__dict__.get("_gb300_dp_replica", False)
            and name in ("_buf_dist_w", "_buf_proto_w", "_buf_flick_m_w", "_buf_flick_o_w")
            and isinstance(value, torch.Tensor)
            and not torch.compiler.is_compiling()
            and not value.is_meta
            and not isinstance(value, torch._subclasses.FakeTensor)
        ):
            with _private_ro_ctx(value):
                value = value.detach().clone()
            super().__setattr__(name, value)
            return
        if name == "base_criterion":
            super().__setattr__(name, value)
            return
        if self.__dict__.get("_gen9_bufs_ready", False):
            owner = self._resolve_scalar_owner()
            if name == "distractor_loss_weight":
                self.set_distractor_loss_weight(_coerce_scalar_float(name, value))
                return
            if name == "proto_loss_weight":
                self.set_proto_loss_weight(_coerce_scalar_float(name, value))
                return
            if name == "flicker_mask_weight":
                self.set_flicker_mask_weight(_coerce_scalar_float(name, value))
                return
            if name == "flicker_occ_weight":
                self.set_flicker_occ_weight(_coerce_scalar_float(name, value))
                return
            if name == "occ_brier_weight":
                setter = getattr(owner, "set_occ_brier_weight", None)
                if callable(setter):
                    setter(_coerce_scalar_float(name, value))
                    return
                if isinstance(value, torch.Tensor) or _positive_scalar(value):
                    raise NotImplementedError(f"VOSLossGen9V2 base does not implement `occ_brier_weight` (got {value!r})")
                return
            if name == "distractor_topk_pixels":
                iv = int(_coerce_scalar_float(name, value))
                if self.use_dist_v2:
                    if iv > 0:
                        raise NotImplementedError(
                            "VOSLossGen9V2(use_dist_v2=True) uses `distractor_topk`, not v1 `distractor_topk_pixels`"
                        )
                    return
                if not getattr(owner, "_q4_wave7_patched", False) and not getattr(owner, "_bufs_ready", False):
                    setter_tk = getattr(owner, "set_distractor_topk_pixels", None)
                    if callable(setter_tk):
                        setter_tk(iv)
                        return
                    if hasattr(owner, "distractor_topk_pixels"):
                        setattr(owner, "distractor_topk_pixels", iv)
                        return
                if iv > 0:
                    raise NotImplementedError(f"VOSLossGen9V2 base does not implement `distractor_topk_pixels` (got {value!r})")
                return
            if name == "distractor_min_pixels":
                fv_mp = _coerce_scalar_float(name, value)
                if self.use_dist_v2:
                    raise NotImplementedError(
                        "VOSLossGen9V2(use_dist_v2=True) does not implement `distractor_min_pixels` "
                        "(L_dist v2 evaluates all valid sibling pixels + top-K hard mining)"
                    )
                owner_bufs = getattr(owner, "__dict__", {}).get("_buffers", {}) or {}
                if (
                    not getattr(owner, "_q4_wave7_patched", False)
                    and not getattr(owner, "_bufs_ready", False)
                    and (callable(getattr(owner, "set_distractor_min_pixels", None)) or "_buf_distractor_min_pixels" in owner_bufs)
                ):
                    setter_mp = getattr(owner, "set_distractor_min_pixels", None)
                    if callable(setter_mp):
                        setter_mp(fv_mp)
                    else:
                        setattr(owner, name, fv_mp)
                    return
                if _to_f32_scalar(fv_mp) != 4.0:
                    raise NotImplementedError(
                        f"VOSLossGen9V2 base does not implement `distractor_min_pixels != 4.0` (got {value!r})"
                    )
                return
            if name == "distractor_topk_blend":
                fv_tb = _coerce_scalar_float(name, value)
                if self.use_dist_v2:
                    raise NotImplementedError(
                        "VOSLossGen9V2(use_dist_v2=True) uses `distractor_topk_frac`, not v1 `distractor_topk_blend`"
                    )
                owner_bufs = getattr(owner, "__dict__", {}).get("_buffers", {}) or {}
                if (
                    not getattr(owner, "_q4_wave7_patched", False)
                    and not getattr(owner, "_bufs_ready", False)
                    and (callable(getattr(owner, "set_distractor_topk_blend", None)) or "_buf_distractor_topk_blend" in owner_bufs)
                ):
                    setter_tb = getattr(owner, "set_distractor_topk_blend", None)
                    if callable(setter_tb):
                        setter_tb(fv_tb)
                    else:
                        setattr(owner, name, fv_tb)
                    return
                raise NotImplementedError(f"VOSLossGen9V2 base does not implement `distractor_topk_blend` (got {value!r})")
            if name in ("distractor_margin", "distractor_gamma"):
                v = _coerce_scalar_float(name, value)
                object.__setattr__(self, name, v)
                if (not self.use_dist_v2) and hasattr(owner, name):
                    setattr(owner, name, v)
                return
            if name in _VOS_Q4_SCALAR_FIELDS:
                v_sc = _coerce_scalar_float(name, value)
                if (
                    not getattr(owner, "_q4_wave7_patched", False)
                    and not getattr(owner, "_bufs_ready", False)
                ):
                    ob_d = getattr(owner, "__dict__", {}).get("_buffers")
                    bk_n = f"_buf_{name}"
                    if isinstance(ob_d, dict) and isinstance(ob_d.get(bk_n), torch.Tensor):
                        with _private_ro_ctx(ob_d[bk_n]):
                            ob_d[bk_n] = ob_d[bk_n].detach().clone()
                setter = getattr(owner, f"set_{name}", None)
                with _private_ro_ctx():
                    if callable(setter):
                        setter(v_sc)
                    else:
                        setattr(owner, name, v_sc)
                return
        super().__setattr__(name, value)

    def _fill_weight_buf_safe(self, buf_name: str, v: float) -> None:
        from gb300_speedup_lab.gen7b_kernels.vos_loss_q4_wave7 import _private_ro_ctx

        buf = self._buffers.get(buf_name)
        if not isinstance(buf, torch.Tensor):
            return
        if buf.is_meta:
            msnap = self.__dict__.get("_meta_pre_snapshot")
            if isinstance(msnap, dict) and isinstance(msnap.get(buf_name), torch.Tensor):
                new_msnap = dict(msnap)
                with torch.inference_mode(False), torch.no_grad():
                    b_copy = msnap[buf_name].detach().clone()
                    b_copy.fill_(v)
                new_msnap[buf_name] = b_copy
                object.__setattr__(self, "_meta_pre_snapshot", new_msnap)
            return
        with _private_ro_ctx(buf), torch.no_grad():
            if buf.is_inference() and not isinstance(buf, torch._subclasses.FakeTensor):
                buf = buf.detach().clone()
                self._buffers[buf_name] = buf
            buf.fill_(v)

    def set_distractor_loss_weight(self, val: float) -> None:
        from gb300_speedup_lab.gen7b_kernels.vos_loss_q4_wave7 import _coerce_scalar_float, _private_ro_ctx

        v = _coerce_scalar_float("distractor_loss_weight", val)
        if not self.use_dist_v2:
            owner = self._resolve_scalar_owner()
            if (
                not getattr(owner, "_q4_wave7_patched", False)
                and not getattr(owner, "_bufs_ready", False)
            ):
                ob_d = getattr(owner, "__dict__", {}).get("_buffers")
                if isinstance(ob_d, dict) and isinstance(ob_d.get("_buf_distractor_loss_weight"), torch.Tensor):
                    with _private_ro_ctx(ob_d["_buf_distractor_loss_weight"]):
                        ob_d["_buf_distractor_loss_weight"] = ob_d["_buf_distractor_loss_weight"].detach().clone()
            with _private_ro_ctx():
                if hasattr(owner, "set_distractor_loss_weight"):
                    owner.set_distractor_loss_weight(v)
                elif hasattr(owner, "distractor_loss_weight"):
                    owner.distractor_loss_weight = v
        object.__setattr__(self, "distractor_loss_weight", v)
        object.__setattr__(self, "_dist_active", v > 0.0)
        self._fill_weight_buf_safe("_buf_dist_w", v)

    def set_proto_loss_weight(self, val: float) -> None:
        from gb300_speedup_lab.gen7b_kernels.vos_loss_q4_wave7 import _coerce_scalar_float

        v = _coerce_scalar_float("proto_loss_weight", val)
        if v > 0.0:
            _reject_overlapping_native_gen9_terms(self.base_criterion)
            _assert_base_native_gen9_inactive(self.base_criterion)
        object.__setattr__(self, "proto_loss_weight", v)
        object.__setattr__(self, "_proto_active", v > 0.0)
        self._fill_weight_buf_safe("_buf_proto_w", v)

    def set_flicker_mask_weight(self, val: float) -> None:
        from gb300_speedup_lab.gen7b_kernels.vos_loss_q4_wave7 import _coerce_scalar_float

        v = _coerce_scalar_float("flicker_mask_weight", val)
        if v > 0.0:
            _reject_overlapping_native_gen9_terms(self.base_criterion)
            _assert_base_native_gen9_inactive(self.base_criterion)
        object.__setattr__(self, "flicker_mask_weight", v)
        object.__setattr__(self, "_flick_m_active", v > 0.0)
        self._fill_weight_buf_safe("_buf_flick_m_w", v)

    def set_flicker_occ_weight(self, val: float) -> None:
        from gb300_speedup_lab.gen7b_kernels.vos_loss_q4_wave7 import _coerce_scalar_float

        v = _coerce_scalar_float("flicker_occ_weight", val)
        if v > 0.0:
            _reject_overlapping_native_gen9_terms(self.base_criterion)
            _assert_base_native_gen9_inactive(self.base_criterion)
        object.__setattr__(self, "flicker_occ_weight", v)
        object.__setattr__(self, "_flick_o_active", v > 0.0)
        self._fill_weight_buf_safe("_buf_flick_o_w", v)

    def set_distractor_topk_pixels(self, k: int) -> None:
        setattr(self, "distractor_topk_pixels", k)

    def set_distractor_min_pixels(self, min_pixels: float) -> None:
        setattr(self, "distractor_min_pixels", min_pixels)

    def set_distractor_topk_blend(self, blend: float) -> None:
        setattr(self, "distractor_topk_blend", blend)

    def apply_gen9_loss_schedule(
        self,
        progress: float,
        *,
        stage1_end: float = 0.15,
        cooldown_start: float = 0.75,
        peak_dist_weight: float = 0.15,
        dist_cooldown_floor: float = 0.06,
    ) -> float:
        """Apply exact Gen 9 `L_dist` v2 ramp/cooldown (`0.0 -> 0.15 -> 0.06`) in-place (0 recompiles!)."""
        w = compute_ldist_v2_weight(
            progress,
            stage1_end=stage1_end,
            cooldown_start=cooldown_start,
            peak_weight=peak_dist_weight,
            cooldown_floor=dist_cooldown_floor,
        )
        self.set_distractor_loss_weight(w)
        return w

    def _clone_override_buf(
        self,
        base_buf: torch.Tensor,
        override: float | None,
        *,
        buf_name: str | None = None,
        x_ref: torch.Tensor | None = None,
    ) -> torch.Tensor:
        from gb300_speedup_lab.gen7b_kernels.vos_loss_q4_wave7 import (
            _ensure_lov_seed_slot,
            _private_ro_ctx,
            _snap_ro_buf,
            _vos_q4_snap_mod_buf_op,
        )

        target_dev = x_ref.device if x_ref is not None else base_buf.device
        if override is None:
            if torch.compiler.is_compiling() and buf_name is not None:
                ref_t = x_ref.detach() if x_ref is not None else torch.empty((), device=target_dev, dtype=torch.float32)
                return _vos_q4_snap_mod_buf_op(ref_t, _ensure_lov_seed_slot(self), buf_name, [])
            out = _snap_ro_buf(base_buf)
            if out.device == target_dev:
                return out
            with _private_ro_ctx(out):
                return out.to(device=target_dev)
        with _private_ro_ctx():
            return torch.full((), float(override), dtype=base_buf.dtype, device=target_dev)

    @contextlib.contextmanager
    def _ckpt_gen9_gate_guard(self) -> Any:
        if torch.compiler.is_compiling():
            yield None, False
            return
        from gb300_speedup_lab.gen7b_kernels.vos_loss_q4_wave7 import (
            _VOS_Q4_SCALAR_FIELDS,
            _get_ckpt_replay_lock,
            _iter_criterion_chain,
            _loss_ckpt_active_stack_with_inv,
            _loss_ckpt_record_or_replay_ex,
            _private_ro_ctx,
        )

        stack = _loss_ckpt_active_stack_with_inv()
        if not stack:
            yield None, False
            return

        _G9_KEYS = (
            "_dist_active", "_proto_active", "_flick_m_active", "_flick_o_active",
            "distractor_guard_radius", "distractor_topk", "distractor_topk_frac",
            "distractor_margin", "distractor_gamma", "proto_tau_same", "proto_tau_anc",
            "flicker_halo_radius",
        )
        _BASE_CFG_KEYS = _VOS_Q4_SCALAR_FIELDS + (
            "distractor_topk_pixels", "distractor_min_pixels", "distractor_topk_blend",
            "distractor_guard_radius", "loss_version", "aux_native_res",
            "lovasz_error_ordered", "lovasz_num_points", "ohem_min_pixels",
            "boundary_radius", "empty_topk_pixels",
        )
        owner = self._resolve_scalar_owner()
        is_comp_owner = (
            owner is not None
            and not getattr(owner, "_q4_wave7_patched", False)
            and not getattr(owner, "_bufs_ready", False)
        )
        plain_chain = [
            c
            for c in _iter_criterion_chain(self.base_criterion)
            if c is not self
            and not getattr(c, "_q4_wave7_patched", False)
            and not getattr(c, "_bufs_ready", False)
        ]

        def _make_snap() -> tuple[
            dict[str, Any],
            list[tuple[Any, dict[str, Any], dict[str, Any] | None]],
            dict[str, torch.Tensor] | None,
        ]:
            d_s = self.__dict__
            g9_d = {k: d_s[k] for k in _G9_KEYS if k in d_s}
            chain_snaps: list[tuple[Any, dict[str, Any], dict[str, Any] | None]] = []
            for cm in plain_chain:
                od = getattr(cm, "__dict__", {})
                c_attrs = {k: v for k, v in od.items() if k.startswith("_enable_") and isinstance(v, bool)}
                for k in _BASE_CFG_KEYS:
                    if k in od:
                        c_attrs[k] = od[k]
                c_py = dict(od["_py_scalars"]) if isinstance(od.get("_py_scalars"), dict) else None
                chain_snaps.append((cm, c_attrs, c_py))
            o_bufs: dict[str, torch.Tensor] | None = None
            if is_comp_owner and owner is not None:
                ob = getattr(owner, "__dict__", {}).get("_buffers")
                if isinstance(ob, dict):
                    with _private_ro_ctx():
                        o_bufs = {
                            bk: bv.detach().clone()
                            for bk, bv in ob.items()
                            if isinstance(bv, torch.Tensor)
                            and bv.is_floating_point()
                            and bv.numel() == 1
                            and not bk.startswith("_buf_call_")
                        }
            return g9_d, chain_snaps, o_bufs

        (g9_rep, chain_rep, o_bufs_rep), was_rep = _loss_ckpt_record_or_replay_ex(
            _make_snap, stack_info=stack, sac_op_tag="gen9_gate_guard"
        )
        if not was_rep:
            yield o_bufs_rep, False
            return

        with _get_ckpt_replay_lock(self):
            d_self = self.__dict__
            saved_g9 = {k: d_self[k] for k in g9_rep if k in d_self}
            d_self.update(g9_rep)
            saved_chain: list[tuple[Any, dict[str, Any], dict[str, Any] | None]] = []
            for cm, c_attrs, c_py in chain_rep:
                od = getattr(cm, "__dict__", {})
                sv_attrs = {k: od[k] for k in c_attrs if k in od}
                od.update(c_attrs)
                sv_py: dict[str, Any] | None = None
                if c_py is not None and isinstance(od.get("_py_scalars"), dict):
                    sv_py = dict(od["_py_scalars"])
                    od["_py_scalars"].clear()
                    od["_py_scalars"].update(c_py)
                saved_chain.append((cm, sv_attrs, sv_py))
            try:
                yield o_bufs_rep, True
            finally:
                d_self.update(saved_g9)
                for cm, sv_attrs, sv_py in saved_chain:
                    od2 = getattr(cm, "__dict__", {})
                    od2.update(sv_attrs)
                    if sv_py is not None and isinstance(od2.get("_py_scalars"), dict):
                        od2["_py_scalars"].clear()
                        od2["_py_scalars"].update(sv_py)

    def forward(
        self,
        mask_logits: torch.Tensor,
        target_masks: torch.Tensor,
        *,
        occ_logits: torch.Tensor | None = None,
        valid_frame_mask: torch.Tensor | None = None,
        ignore_pixel_mask: torch.Tensor | None = None,
        sample_weights: torch.Tensor | None = None,
        aux_mask_logits: Any = None,
        corr_aux_dict: dict[str, Any] | list[dict[str, Any]] | tuple[dict[str, Any], ...] | None = None,
        corr_aux_weight: float | None = None,
        pass1_mask_logits_s4: torch.Tensor | None = None,
        unc_logits: torch.Tensor | None = None,
        distractor_mask: torch.Tensor | None = None,
        distractor_loss_weight: float | None = None,
        proto_loss_weight: float | None = None,
        flicker_mask_weight: float | None = None,
        flicker_occ_weight: float | None = None,
        point_logits: torch.Tensor | None = None,
        point_coords: torch.Tensor | None = None,
        point_valid: torch.Tensor | None = None,
        pointrend_weight: float | None = None,
        aux_f16: Any = None,
        return_metrics: bool = True,
        **extra_kwargs: Any,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        with self._ckpt_gen9_gate_guard() as (_ckpt_owner_bufs, _ckpt_was_replayed):
            return self._forward_impl(
                mask_logits,
                target_masks,
                occ_logits=occ_logits,
                valid_frame_mask=valid_frame_mask,
                ignore_pixel_mask=ignore_pixel_mask,
                sample_weights=sample_weights,
                aux_mask_logits=aux_mask_logits,
                corr_aux_dict=corr_aux_dict,
                corr_aux_weight=corr_aux_weight,
                pass1_mask_logits_s4=pass1_mask_logits_s4,
                unc_logits=unc_logits,
                distractor_mask=distractor_mask,
                distractor_loss_weight=distractor_loss_weight,
                proto_loss_weight=proto_loss_weight,
                flicker_mask_weight=flicker_mask_weight,
                flicker_occ_weight=flicker_occ_weight,
                point_logits=point_logits,
                point_coords=point_coords,
                point_valid=point_valid,
                pointrend_weight=pointrend_weight,
                aux_f16=aux_f16,
                return_metrics=return_metrics,
                _ckpt_owner_bufs=_ckpt_owner_bufs,
                _ckpt_was_replayed=_ckpt_was_replayed,
                **extra_kwargs,
            )

    def _forward_impl(
        self,
        mask_logits: torch.Tensor,
        target_masks: torch.Tensor,
        *,
        occ_logits: torch.Tensor | None = None,
        valid_frame_mask: torch.Tensor | None = None,
        ignore_pixel_mask: torch.Tensor | None = None,
        sample_weights: torch.Tensor | None = None,
        aux_mask_logits: Any = None,
        corr_aux_dict: dict[str, Any] | list[dict[str, Any]] | tuple[dict[str, Any], ...] | None = None,
        corr_aux_weight: float | None = None,
        pass1_mask_logits_s4: torch.Tensor | None = None,
        unc_logits: torch.Tensor | None = None,
        distractor_mask: torch.Tensor | None = None,
        distractor_loss_weight: float | None = None,
        proto_loss_weight: float | None = None,
        flicker_mask_weight: float | None = None,
        flicker_occ_weight: float | None = None,
        point_logits: torch.Tensor | None = None,
        point_coords: torch.Tensor | None = None,
        point_valid: torch.Tensor | None = None,
        pointrend_weight: float | None = None,
        aux_f16: Any = None,
        return_metrics: bool = True,
        _ckpt_owner_bufs: dict[str, torch.Tensor] | None = None,
        _ckpt_was_replayed: bool = False,
        **extra_kwargs: Any,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        from gb300_speedup_lab.gen7b_kernels.vos_loss_q4_wave7 import _sanitize_vosloss_scalar_cache

        if not torch.compiler.is_compiling():
            _sanitize_vosloss_scalar_cache(self.base_criterion)

        # Pass distractor_mask=None to base_criterion when L_dist v2 owns distractor supervision
        base_dist_mask = None if self.use_dist_v2 else distractor_mask
        base_kw: dict[str, Any] = dict(extra_kwargs)
        # Named (not **kwargs) so `train_vos`'s signature-gated forwarding keeps PointRend / native-proto inputs.
        _assert_base_native_gen9_inactive(self.base_criterion)
        for _nk in _NATIVE_GEN9_OWNED_TERMS:
            if _nk in base_kw:
                _nv = base_kw.pop(_nk)
                if _nv is not None:
                    if isinstance(_nv, torch.Tensor) or float(_nv) > 0.0:
                        raise NotImplementedError(
                            f"VOSLossGen9V2: per-call native `{_nk}` > 0 would double-apply the term this wrapper owns"
                        )
                    if _nk == "flicker_loss_weight" and flicker_mask_weight is None:
                        flicker_mask_weight = 0.0
        for _k, _v in (
            ("point_logits", point_logits),
            ("point_coords", point_coords),
            ("point_valid", point_valid),
            ("pointrend_weight", pointrend_weight),
            ("aux_f16", aux_f16),
            ("pass1_mask_logits_s4", pass1_mask_logits_s4),
            ("unc_logits", unc_logits),
        ):
            # Forward only what the base accepts: e.g. `aux_f16` / inactive S4 kwargs on `FusedVOSLossV2`/`Wave3` (#1669-P2).
            if _v is not None and (self._base_fwd_var_kw or _k in self._base_fwd_params):
                base_kw[_k] = _v
        if (not self.use_dist_v2) and distractor_loss_weight is not None:
            if self._base_fwd_var_kw or "distractor_loss_weight" in self._base_fwd_params:
                base_kw["distractor_loss_weight"] = distractor_loss_weight
            elif isinstance(distractor_loss_weight, torch.Tensor) or float(distractor_loss_weight) > 0.0:
                raise NotImplementedError(
                    f"VOSLossGen9V2(use_dist_v2=False): base `{type(self.base_criterion).__name__}` does not accept "
                    f"`distractor_loss_weight={distractor_loss_weight!r}`"
                )
        if corr_aux_dict is not None:
            base_kw["corr_aux_dict"] = corr_aux_dict
        if corr_aux_weight is not None:
            base_kw["corr_aux_weight"] = corr_aux_weight
        if base_dist_mask is not None and (self._base_fwd_var_kw or "distractor_mask" in self._base_fwd_params):
            base_kw["distractor_mask"] = base_dist_mask

        # Isolate upstream `CompilableVOSLoss` scalar & `_buf_call_*` buffers per forward (#1669-6c, #1669-7, #1700-5b, #1845-3b):
        # - Every forward (including under `torch.compile`!) gets fresh `_buf_call_*` 0-D tensors so `pass1_aux_weight=1.0`
        #   then `3.0` never bumps a saved tensor's version;
        # - Normal eager forwards detach-clone live `_buf_*` after `base_criterion` WITHOUT reverting to pre-call tensors;
        # - Checkpoint Pass-2 recompute temporarily installs Pass-1 `_ckpt_owner_bufs` and restores live buffers only where untouched.
        from gb300_speedup_lab.gen7b_kernels.vos_loss_q4_wave7 import _VOS_Q4_SCALAR_FIELDS, _private_ro_ctx

        _KNOWN_WEIGHT_BUFS = frozenset(
            f"_buf_{_fn}"
            for _fn in (
                _VOS_Q4_SCALAR_FIELDS
                + (
                    "distractor_topk_pixels",
                    "distractor_min_pixels",
                    "distractor_topk_blend",
                    "occ_brier_weight",
                    "proto_loss_weight",
                    "flicker_mask_weight",
                    "flicker_occ_weight",
                    "flicker_loss_weight",
                )
            )
        )

        _owner = self._resolve_scalar_owner()
        _replay_restore: dict[str, tuple[torch.Tensor, torch.Tensor]] | None = None
        _clone_after_keys: list[str] | None = None
        _compiled_restore: dict[str, torch.Tensor] | None = None
        if (
            _owner is not None
            and not getattr(_owner, "_q4_wave7_patched", False)
            and not getattr(_owner, "_bufs_ready", False)
        ):
            _obufs = getattr(_owner, "__dict__", {}).get("_buffers")
            if isinstance(_obufs, dict) and _obufs:
                if torch.compiler.is_compiling():
                    # Restrict compiled buffer isolation/restore strictly to `_buf_call_*` (all tensor dtypes/shapes, `#1872-4b`)
                    # & known loss-weight `_buf_*` so base state buffers are never erased (`#1853-3a`), staging atomically (`#1872-4c`).
                    _staged_c: dict[str, torch.Tensor] = {}
                    _restore_c: dict[str, torch.Tensor] = {}
                    for _bk, _bv in list(_obufs.items()):
                        if isinstance(_bv, torch.Tensor) and (
                            _bk.startswith("_buf_call_")
                            or (_bk in _KNOWN_WEIGHT_BUFS and _bv.is_floating_point() and _bv.numel() == 1)
                        ):
                            _staged_c[_bk] = _bv.detach().clone()
                            _restore_c[_bk] = _bv
                    _compiled_restore = _restore_c
                    _obufs.update(_staged_c)
                else:
                    _need_scalar_iso = torch.is_grad_enabled() or (_ckpt_owner_bufs is not None)
                    with _private_ro_ctx():
                        if _ckpt_was_replayed and _ckpt_owner_bufs is not None:
                            _staged_r: dict[str, torch.Tensor] = {}
                            _restore_r: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
                            for _bk, _bv in list(_obufs.items()):
                                if isinstance(_bv, torch.Tensor) and (
                                    _bk.startswith("_buf_call_")
                                    or (_bk in _KNOWN_WEIGHT_BUFS and _bv.is_floating_point() and _bv.numel() == 1)
                                ):
                                    if _bk.startswith("_buf_call_"):
                                        _staged_r[_bk] = _bv.detach().clone()
                                    elif _bk in _ckpt_owner_bufs:
                                        _rep_t = _ckpt_owner_bufs[_bk].detach().to(device=_bv.device, dtype=_bv.dtype).clone()
                                        _staged_r[_bk] = _rep_t
                                        _restore_r[_bk] = (_rep_t, _bv)
                            _replay_restore = _restore_r
                            _obufs.update(_staged_r)
                        else:
                            _staged_e: dict[str, torch.Tensor] = {}
                            _ca_keys: list[str] | None = [] if _need_scalar_iso else None
                            for _bk, _bv in list(_obufs.items()):
                                if isinstance(_bv, torch.Tensor) and (
                                    _bk.startswith("_buf_call_")
                                    or (_bk in _KNOWN_WEIGHT_BUFS and _bv.is_floating_point() and _bv.numel() == 1)
                                ):
                                    if _bk.startswith("_buf_call_"):
                                        # Always allocate fresh `_buf_call_*` per call (even in `no_grad()`, `#1800-4a` / `#1872-4b`)!
                                        _staged_e[_bk] = _bv.detach().clone()
                                    elif _need_scalar_iso:
                                        if _ckpt_owner_bufs is not None and _bk in _ckpt_owner_bufs:
                                            # Always `.clone()` snapshot (`#1800-4c`: `.to()` is a no-op on same dev/dtype)!
                                            _staged_e[_bk] = _ckpt_owner_bufs[_bk].detach().to(
                                                device=_bv.device, dtype=_bv.dtype
                                            ).clone()
                                        else:
                                            _staged_e[_bk] = _bv.detach().clone()
                                        assert _ca_keys is not None
                                        _ca_keys.append(_bk)
                            _clone_after_keys = _ca_keys
                            _obufs.update(_staged_e)
        try:
            total_loss, metrics = self.base_criterion(
                mask_logits,
                target_masks,
                occ_logits=occ_logits,
                valid_frame_mask=valid_frame_mask,
                ignore_pixel_mask=ignore_pixel_mask,
                sample_weights=sample_weights,
                aux_mask_logits=aux_mask_logits,
                return_metrics=return_metrics,
                **base_kw,
            )
        finally:
            if _owner is not None:
                _obufs2 = getattr(_owner, "__dict__", {}).get("_buffers")
                if isinstance(_obufs2, dict):
                    if _compiled_restore is not None:
                        for _bk, _orig_t in _compiled_restore.items():
                            _obufs2[_bk] = _orig_t
                    else:
                        with _private_ro_ctx():
                            if _replay_restore is not None:
                                for _bk, (_rep_t, _live_t) in _replay_restore.items():
                                    if _obufs2.get(_bk) is _rep_t:
                                        _obufs2[_bk] = _live_t
                            elif _clone_after_keys is not None:
                                for _bk in _clone_after_keys:
                                    _cur_t = _obufs2.get(_bk)
                                    if isinstance(_cur_t, torch.Tensor):
                                        _obufs2[_bk] = _cur_t.detach().clone()

        # 1. Gen 9 `L_dist` v2 (Hybrid Mean + Top-512 Hard-Sibling Mining)
        dist_active = self._dist_active if distractor_loss_weight is None else (float(distractor_loss_weight) > 0.0)
        dist_v2_loss = total_loss.new_zeros(())
        if self.use_dist_v2 and distractor_mask is not None and dist_active:
            dist_v2_loss = triton_distractor_loss_v2(
                mask_logits,
                target_masks,
                distractor_mask,
                valid_frame_mask=valid_frame_mask,
                ignore_pixel_mask=ignore_pixel_mask,
                sample_weights=sample_weights,
                margin=self.distractor_margin,
                gamma=self.distractor_gamma,
                guard_radius=self.distractor_guard_radius,
                topk=self.distractor_topk,
                topk_frac=self.distractor_topk_frac,
                slice_prop=True,
            )
            w_d_buf = self._clone_override_buf(
                self._buf_dist_w, distractor_loss_weight, buf_name="_buf_dist_w", x_ref=mask_logits
            )
            total_loss = total_loss + w_d_buf * dist_v2_loss

        # 2. Gen 9 `L_proto` (Free `s=16` `corr_aux["q"]/["k"]` Dual-Margin Contrastive Repulsion)
        proto_active = self._proto_active if proto_loss_weight is None else (float(proto_loss_weight) > 0.0)
        proto_loss = total_loss.new_zeros(())
        if proto_active and distractor_mask is not None and corr_aux_dict is not None:
            if isinstance(corr_aux_dict, dict):
                ca_list: list[Any] = [corr_aux_dict]
            elif isinstance(corr_aux_dict, (list, tuple)):
                ca_list = list(corr_aux_dict)
            else:
                ca_list = []
            valid_ca = [
                d for d in ca_list
                if isinstance(d, dict) and d.get("q") is not None and d.get("k") is not None
            ]
            if valid_ca:
                acc_proto = total_loss.new_zeros(())
                for ca in valid_ca:
                    acc_proto = acc_proto + triton_sibling_proto_loss(
                        ca["q"],
                        ca["k"],
                        target_masks,
                        distractor_mask,
                        hw=ca.get("hw"),
                        valid_frame_mask=valid_frame_mask,
                        ignore_pixel_mask=ignore_pixel_mask,
                        sample_weights=sample_weights,
                        tau_same=self.proto_tau_same,
                        tau_anc=self.proto_tau_anc,
                    )
                proto_loss = acc_proto / float(len(valid_ca))
                w_p_buf = self._clone_override_buf(
                    self._buf_proto_w, proto_loss_weight, buf_name="_buf_proto_w", x_ref=mask_logits
                )
                total_loss = total_loss + w_p_buf * proto_loss

        # 3. Gen 9 `L_flicker` (GT-Gated `7x7` Static-Support Mask + `occ` Consistency)
        fm_active = self._flick_m_active if flicker_mask_weight is None else (float(flicker_mask_weight) > 0.0)
        fo_active = self._flick_o_active if flicker_occ_weight is None else (float(flicker_occ_weight) > 0.0)
        flick_m_loss = total_loss.new_zeros(())
        flick_o_loss = total_loss.new_zeros(())
        if fm_active or (fo_active and occ_logits is not None):
            flick_m_loss, flick_o_loss = triton_temporal_flicker_loss(
                mask_logits,
                target_masks,
                occ_logits=(occ_logits if fo_active else None),
                valid_frame_mask=valid_frame_mask,
                ignore_pixel_mask=ignore_pixel_mask,
                sample_weights=sample_weights,
                halo_radius=self.flicker_halo_radius,
            )
            if fm_active:
                w_fm_buf = self._clone_override_buf(
                    self._buf_flick_m_w, flicker_mask_weight, buf_name="_buf_flick_m_w", x_ref=mask_logits
                )
                total_loss = total_loss + w_fm_buf * flick_m_loss
            else:
                flick_m_loss = total_loss.new_zeros(())
            if fo_active and occ_logits is not None:
                w_fo_buf = self._clone_override_buf(
                    self._buf_flick_o_w, flicker_occ_weight, buf_name="_buf_flick_o_w", x_ref=mask_logits
                )
                total_loss = total_loss + w_fo_buf * flick_o_loss
            else:
                flick_o_loss = total_loss.new_zeros(())

        if not return_metrics:
            return total_loss, {}

        out_m: dict[str, Any] = dict(metrics)
        if torch.compiler.is_compiling():
            out_m["loss_total"] = total_loss.detach()
            out_m["loss_distractor_v2"] = dist_v2_loss.detach()
            out_m["loss_proto"] = proto_loss.detach()
            out_m["loss_flicker_mask"] = flick_m_loss.detach()
            out_m["loss_flicker_occ"] = flick_o_loss.detach()
            return total_loss, out_m

        out_m["loss_total"] = float(total_loss.detach().item())
        out_m["loss_distractor_v2"] = float(dist_v2_loss.detach().item())
        out_m["loss_proto"] = float(proto_loss.detach().item())
        out_m["loss_flicker_mask"] = float(flick_m_loss.detach().item())
        out_m["loss_flicker_occ"] = float(flick_o_loss.detach().item())
        return total_loss, out_m


def patch_vos_loss_gen9_v2(
    criterion: nn.Module,
    *,
    device: torch.device | str | None = None,
    wrap_q4_base: bool = True,
    use_dist_v2: bool = True,
    distractor_loss_weight: float | None = None,
    distractor_guard_radius: int = 2,
    distractor_topk: int = 512,
    distractor_topk_frac: float = 0.5,
    distractor_topk_pixels: int | None = None,
    proto_loss_weight: float = 0.05,
    flicker_mask_weight: float = 0.10,
    flicker_occ_weight: float = 0.05,
) -> VOSLossGen9V2:
    """Wrap an existing `VOSLoss` (upgrading to `VOSLossQ4` when `wrap_q4_base=True`) in `VOSLossGen9V2`."""
    from gb300_speedup_lab.gen7b_kernels.vos_loss_q4_wave7 import reject_multi_obj_criterion

    reject_multi_obj_criterion(criterion, "patch_vos_loss_gen9_v2")
    if isinstance(criterion, VOSLossGen9V2):
        return criterion
    base = criterion
    if wrap_q4_base:
        from second_opt.vos.metrics import VOSLoss
        from gb300_speedup_lab.gen7b_kernels.vos_loss_q4_wave7 import unwrap_transparent_criterion

        if type(unwrap_transparent_criterion(base)) is VOSLoss and type(base) is VOSLoss:
            from gb300_speedup_lab.gen7b_kernels.vos_loss_q4_wave7 import patch_vos_loss_q4_wave7

            base = patch_vos_loss_q4_wave7(base, device=device, compile_core=False)
    return VOSLossGen9V2(
        base,
        device=device,
        use_dist_v2=use_dist_v2,
        distractor_loss_weight=distractor_loss_weight,
        distractor_guard_radius=distractor_guard_radius,
        distractor_topk=distractor_topk,
        distractor_topk_frac=distractor_topk_frac,
        distractor_topk_pixels=distractor_topk_pixels,
        proto_loss_weight=proto_loss_weight,
        flicker_mask_weight=flicker_mask_weight,
        flicker_occ_weight=flicker_occ_weight,
    )


def unpatch_vos_loss_gen9_v2(criterion: nn.Module) -> nn.Module:
    """Cleanly unwrap `VOSLossGen9V2`, restoring base criterion's original `distractor_loss_weight`."""
    if not isinstance(criterion, VOSLossGen9V2):
        return criterion
    from gb300_speedup_lab.gen7b_kernels.vos_loss_q4_wave7 import _effective_base_scalar, _own_attr, _private_ro_ctx

    base = criterion.base_criterion
    owner = criterion._resolve_scalar_owner()
    if criterion.use_dist_v2 and getattr(criterion, "_base_silenced_distractor", True):
        q4_saved = criterion.__dict__.get("_q4_saved_dist_state")
        if q4_saved is not None and "_q4_mutated_scalars" in getattr(owner, "__dict__", {}):
            if len(q4_saved) == 7:
                sv_buf, sv_py, sv_en, sv_gen, sv_was_mut, sv_last, sv_has_negz = q4_saved
            else:
                sv_buf, sv_py, sv_en, sv_gen, sv_was_mut, sv_last = q4_saved
                sv_has_negz = False
            q4_mut = owner.__dict__["_q4_mutated_scalars"]
            q4_gen = owner.__dict__.get("_q4_scalar_gen", {})
            cur_gen = int(q4_gen.get("distractor_loss_weight", 0)) if isinstance(q4_gen, dict) else 0
            from gb300_speedup_lab.gen7b_kernels.vos_loss_q4_wave7 import _SCALAR_BANK_INDEX

            _sb_dist_idx_u = _SCALAR_BANK_INDEX["distractor_loss_weight"]

            def _sync_q4_owner_meta_dist(val_f: float) -> None:
                oms = getattr(owner, "__dict__", {}).get("_meta_pre_snapshot")
                if not isinstance(oms, dict):
                    return
                new_oms = dict(oms)
                changed = False
                if isinstance(oms.get("_buf_scalar_bank"), torch.Tensor) and not oms["_buf_scalar_bank"].is_meta:
                    with torch.inference_mode(False), torch.no_grad():
                        sbc = oms["_buf_scalar_bank"].detach().clone()
                        sbc[_sb_dist_idx_u].fill_(val_f)
                    new_oms["_buf_scalar_bank"] = sbc
                    changed = True
                if isinstance(oms.get("_buf_call_w8"), torch.Tensor) and not oms["_buf_call_w8"].is_meta:
                    with torch.inference_mode(False), torch.no_grad():
                        w8c = oms["_buf_call_w8"].detach().clone()
                        w8c[6].fill_(val_f)
                    new_oms["_buf_call_w8"] = w8c
                    changed = True
                if changed:
                    object.__setattr__(owner, "_meta_pre_snapshot", new_oms)

            cur_dbuf = owner._buf_distractor_loss_weight.detach()
            if cur_dbuf.is_meta:
                oms_r = getattr(owner, "__dict__", {}).get("_meta_pre_snapshot")
                sb_r = oms_r.get("_buf_scalar_bank") if isinstance(oms_r, dict) else None
                if isinstance(sb_r, torch.Tensor) and not sb_r.is_meta:
                    cur_raw = float(sb_r[_sb_dist_idx_u].detach().float().item())
                    buf_touched = (cur_raw != 0.0) or (bool(sv_has_negz) and math.copysign(1.0, cur_raw) > 0.0)
                else:
                    cur_raw = float(owner._py_scalars.get("distractor_loss_weight", 0.0))
                    buf_touched = cur_raw != 0.0
            else:
                cur_raw = float(cur_dbuf.float().item())
                buf_touched = (cur_raw != 0.0) or (bool(sv_has_negz) and math.copysign(1.0, cur_raw) > 0.0)
            cur_buf = 0.0 if cur_raw == 0.0 else cur_raw
            # Only restore if caller didn't mutate `owner.distractor_loss_weight` OR `_buf_distractor_loss_weight` after silencing (#1620-4a / #1644-2 / #1669-6d / #1700-5b / #1873-2 / #1897-2).
            if cur_gen == int(sv_gen) and not buf_touched:
                with _private_ro_ctx(owner._buf_distractor_loss_weight), torch.no_grad():
                    owner._py_scalars["distractor_loss_weight"] = float(sv_py)
                    if not owner._buf_distractor_loss_weight.is_meta:
                        owner._buf_distractor_loss_weight.fill_(float(sv_buf))
                        owner._buf_w8[6].fill_(float(sv_buf))
                    else:
                        _sync_q4_owner_meta_dist(float(sv_buf))
                    q4_last = owner.__dict__.get("_q4_last_set_buf")
                    if isinstance(q4_last, dict) and sv_last is not None:
                        q4_last["distractor_loss_weight"] = float(sv_last)
                object.__setattr__(owner, "_enable_distractor", bool(sv_en))
                if not sv_was_mut:
                    q4_mut.discard("distractor_loss_weight")
            elif cur_gen == int(sv_gen) and buf_touched:
                # Buffer-only edit while silenced (`#1644-2` / `#1669-6d` / `#1700-5b`): keep edited value (incl. explicit `.zero_()`),
                # sync Python scalar, and enable gate iff edited value > 0 (or pre-silence gate when positive).
                with _private_ro_ctx(owner._buf_distractor_loss_weight), torch.no_grad():
                    owner._py_scalars["distractor_loss_weight"] = float(cur_buf)
                    if not owner._buf_distractor_loss_weight.is_meta:
                        owner._buf_distractor_loss_weight.fill_(float(cur_buf))
                        owner._buf_w8[6].fill_(float(cur_buf))
                    else:
                        _sync_q4_owner_meta_dist(float(cur_buf))
                    q4_last = owner.__dict__.get("_q4_last_set_buf")
                    if isinstance(q4_last, dict) and sv_last is not None:
                        q4_last["distractor_loss_weight"] = float(sv_last)
                object.__setattr__(owner, "_enable_distractor", bool(sv_en) if cur_buf > 0.0 else False)
                if not sv_was_mut:
                    q4_mut.discard("distractor_loss_weight")
        else:
            cur_dw = _effective_base_scalar(owner, "distractor_loss_weight")
            has_comp_negz = bool(criterion.__dict__.get("_comp_silenced_negzero", False))
            c_dbuf = getattr(owner, "__dict__", {}).get("_buffers", {}).get("_buf_distractor_loss_weight")
            comp_buf_touched = False
            if isinstance(c_dbuf, torch.Tensor) and c_dbuf.numel() == 1 and not c_dbuf.is_meta:
                cur_cf = float(c_dbuf.detach().float().item())
                comp_buf_touched = (cur_cf != 0.0) or (has_comp_negz and math.copysign(1.0, cur_cf) > 0.0)
            if (cur_dw is None or cur_dw == 0.0) and not comp_buf_touched:
                orig_w = float(criterion._base_orig_distractor_weight)
                if isinstance(c_dbuf, torch.Tensor) and c_dbuf.is_meta and type(owner).__name__ == "CompilableVOSLoss":
                    osc_m = _own_attr(owner, "_py_scalars")
                    if isinstance(osc_m, dict) and "distractor_loss_weight" in osc_m:
                        osc_m["distractor_loss_weight"] = orig_w
                elif hasattr(owner, "set_distractor_loss_weight"):
                    owner.set_distractor_loss_weight(orig_w)
                elif hasattr(owner, "distractor_loss_weight"):
                    owner.distractor_loss_weight = orig_w
                orig_en = criterion.__dict__.get("_base_orig_dist_enable")
                if isinstance(orig_en, bool) and isinstance(_own_attr(owner, "_enable_distractor", None), bool):
                    object.__setattr__(owner, "_enable_distractor", orig_en)
            elif _own_attr(owner, "_enable_distractor", None) is False and (comp_buf_touched or (cur_dw is not None and cur_dw != 0.0)):
                # Buffer-only edit while silenced on `CompilableVOSLoss` (`#1644-2` / `#1669-6d` / `#1700-5b`): keep edited value (incl. `.zero_()`)!
                eff_c_dw = 0.0 if (cur_dw is None or cur_dw == 0.0) else float(cur_dw)
                if isinstance(c_dbuf, torch.Tensor) and c_dbuf.numel() == 1 and not c_dbuf.is_meta:
                    with torch.inference_mode(False), torch.no_grad():
                        c_dbuf.fill_(eff_c_dw)
                osc = _own_attr(owner, "_py_scalars")
                if isinstance(osc, dict) and "distractor_loss_weight" in osc:
                    osc["distractor_loss_weight"] = eff_c_dw
                orig_en = criterion.__dict__.get("_base_orig_dist_enable")
                if isinstance(orig_en, bool):
                    object.__setattr__(owner, "_enable_distractor", bool(orig_en) if eff_c_dw > 0.0 else False)
    return base


# =============================================================================
# 8. GB300 Pilot Benchmark Harness (`512^2 B=4 T=8 & T=16`, Eager vs Pure-Triton!)
# =============================================================================


def benchmark_vos_loss_gen9_pilot(*, warmup: int = 5, iters: int = 20) -> dict[str, Any]:
    """Benchmark PyTorch eager vs Pure-Triton 3.9 `L_dist v2`, `L_flicker`, & `L_proto` at `512^2 B=4 T=8/16`."""
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for benchmark_vos_loss_gen9_pilot")
    dev = torch.device("cuda")
    torch.manual_seed(42)
    # Prime GPU boost clocks before measuring tiny sub-millisecond loss kernels
    _w = torch.randn(2048, 2048, device=dev, dtype=torch.bfloat16)
    for _ in range(5):
        _ = _w @ _w
    torch.cuda.synchronize(dev)
    del _w

    def _time_fn(fn: Any) -> tuple[float, float]:
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize(dev)
        torch.cuda.reset_peak_memory_stats(dev)
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(iters):
            fn()
        e.record()
        torch.cuda.synchronize(dev)
        ms = float(s.elapsed_time(e)) / float(iters)
        gib = float(torch.cuda.max_memory_allocated(dev)) / (1024.0 ** 3)
        return round(ms, 4), round(gib, 4)

    out: dict[str, Any] = {}
    for T in (8, 16):
        B, H, W = 4, 512, 512
        logits = torch.randn(B, T, 1, H, W, device=dev, dtype=torch.bfloat16)
        occ = torch.randn(B, T, 1, device=dev, dtype=torch.bfloat16)
        # Realistic sparse target + sibling distractor masks
        y = torch.zeros(B, T, 1, H, W, device=dev, dtype=torch.float32)
        d = torch.zeros(B, T, 1, H, W, device=dev, dtype=torch.float32)
        y[:, :, :, 120:260, 140:280] = 1.0
        d[:, :, :, 280:440, 260:420] = 1.0
        q = F.normalize(torch.randn(B, T, 1024, 192, device=dev, dtype=torch.bfloat16), dim=-1)
        k = F.normalize(torch.randn(B, 1, 1024, 192, device=dev, dtype=torch.bfloat16), dim=-1)

        def _run_dist(fn: Any) -> None:
            z = logits.detach().requires_grad_(True)
            fn(z, y, d, topk=512, topk_frac=0.5).backward()

        def _run_flick(fn: Any) -> None:
            z = logits.detach().requires_grad_(True)
            o = occ.detach().requires_grad_(True)
            lm, lo = fn(z, y, occ_logits=o)
            (lm + lo).backward()

        def _run_proto(fn: Any) -> None:
            qi = q.detach().requires_grad_(True)
            ki = k.detach().requires_grad_(True)
            fn(qi, ki, y, d, hw=(32, 32)).backward()

        rm, rg = _time_fn(lambda: _run_dist(distractor_loss_v2_pytorch))
        fm, fg = _time_fn(lambda: _run_dist(triton_distractor_loss_v2))
        out[f"ldist_v2_512_t{T}"] = {
            "ref_ms": rm, "fast_ms": fm, "speedup": round(rm / max(fm, 1e-6), 2),
            "ref_gib": rg, "fast_gib": fg,
        }

        rm, rg = _time_fn(lambda: _run_flick(temporal_flicker_loss_pytorch))
        fm, fg = _time_fn(lambda: _run_flick(triton_temporal_flicker_loss))
        out[f"lflicker_512_t{T}"] = {
            "ref_ms": rm, "fast_ms": fm, "speedup": round(rm / max(fm, 1e-6), 2),
            "ref_gib": rg, "fast_gib": fg,
        }

        rm, rg = _time_fn(lambda: _run_proto(sibling_proto_loss_pytorch))
        fm, fg = _time_fn(lambda: _run_proto(triton_sibling_proto_loss))
        out[f"lproto_512_t{T}"] = {
            "ref_ms": rm, "fast_ms": fm, "speedup": round(rm / max(fm, 1e-6), 2),
            "ref_gib": rg, "fast_gib": fg,
        }

    return out


__all__ = [
    "VOSLossGen9V2",
    "benchmark_vos_loss_gen9_pilot",
    "compute_ldist_v2_weight",
    "distractor_loss_v2_pytorch",
    "get_vos_loss_gen9_compiled_kernels",
    "patch_vos_loss_gen9_v2",
    "sibling_proto_loss_pytorch",
    "temporal_flicker_loss_pytorch",
    "triton_distractor_loss_v2",
    "triton_sibling_proto_loss",
    "triton_temporal_flicker_loss",
    "unpatch_vos_loss_gen9_v2",
]
