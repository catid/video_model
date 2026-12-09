#!/usr/bin/env python3
"""Task G20-B1: Phase-9 live online KD bridge -- frozen 400M H4-K4 teacher -> trainable 128M SPRINT-VOS v2 + QM-K2
student (16 queries = 8 FG + 8 BG, convex carry, streamed with K_mem = 16) in ONE process, 512^2 T=8 / T=16.

Teacher (`G20InferenceTeacher`)
  `build_teacher_base_model` (the trained construction geometry: rebuilt from the checkpoint's `model_config` when
  present, else the H4-K4 `HHAAHHAA` preset at the longest stage T; optional RoPE reference pin) + Walnut GMoE semantics, then the `prod` base (dense-trunk stack in its eval
  configuration + G1 fusions, as `test_g13_walnut_fast_stack_v1.build_prod_base_400m` / `prepare_fast_teacher`), then
  `walnut_fast_stack_v1` up to rung g14, then regional `fullgraph=True` compile.
  - `eval()` forever and `requires_grad_(False)`. Every forward runs under `torch.inference_mode()` with BF16 autocast.
  - The `G18-C` cache-leak guards are installed before the first teacher forward, so caches first touched in
    inference mode never hold inference tensors.
  - Optionally one CUDA graph per (shape, dtype) key. The graph captures the dict outputs (incl. `aux_mask_logits`)
    and both trunk taps.
  - Outputs are cloned OUTSIDE inference mode, so the student's autograd may save them.
  - `--teacher-ckpt` is loaded (strict) before any patching.
Student (`G20StudentUnit`, the DDP unit)
  `build_student_128m` (`build_phase7_student_128m(with_qm=True, sm103_stack=nvfp4)` at the trained geometry: the
  checkpoint's `model_config` when present, else the longest stage T; G24-C U1/U2 pins on request) + regional compile + the fullgraph QM region (as
  `build_phase7_distill_harness`), plus two learned `D_s -> D_t` projections of the decoder's trunk taps (mid trunk
  tap `taps[0]`, decoder-input tap `taps[-1]`). `--student-ckpt` is loaded (strict) before compile.
  Optimizers: the Walnut G3 optimizer + CautiousAdamW on the projections. The production
  `ema_clip.FusedGPUZClip` is bound to every leaf, fed through `register_bf16_zclip_comm_hook` on the DDP unit, which
  resolves to the G14-A deterministic C++ hook because the teacher's fast stack installs G13-A / G14-A first.
  `DDP(static_graph=True)`.
Loss
  The GT `VOSLossQ4Gen20D` (+ QM aux), fed the sanitised void masks, plus the masked KD (`g20_kd_parts`, a
  fullgraph-compiled pure-tensor region). Seven terms:
    mask   Bernoulli KL at tau, 512^2
    occ    frame visibility
    pre_occ  pre-memory visibility (G20-A head; inert unless BOTH models emit `pre_occ_logits`)
    s4     pass-1 128^2 logits
    aux16  the two 32^2 deep-supervision heads
    feat_trunk  cosine, mid trunk tap
    feat_dec    cosine, decoder-input tap
  Void isolation applies to every term:
  - A frame is void if `valid_frame_mask` is non-finite or <= 0.5, or the frame is listed in `unknown_void_frames`.
  - A pixel is void if `ignore_pixel_mask` is non-finite or > 0.5, or a target channel is non-finite, > 1.5 or
    < -0.5.
  - Sample weights are per lane `[B]` or per pixel `[B,T,H,W]`. Non-finite or <= 0 weights make the lane / pixel void.
  - A coarse element is void if ANY pixel of its footprint is void. Its weight is the footprint mean of the pixel
    weights; frame-level terms use the frame mean.
  - Non-finite student or teacher elements are void.
  - Every void element is removed by `where` before any arithmetic, so it contributes exactly 0.0 to every
    numerator, denominator and gradient.
  Denominators are DDP-global: ONE detached `all_reduce(SUM)` of the 7 local weight sums, floored (1e-6) BEFORE
  `/ world_size`. With uneven / all-void ranks, the DDP-averaged gradient equals the single-process concatenated batch.

Verification entrypoints (`--mode`):
  leak     alternating teacher `inference_mode` forwards, student train steps and periodic student `no_grad`
           evals (clip-level, plus a K_mem=16 `Phase7OnlineStreamer` stream), with no sanitizer; 0 `is_inference()`
           tensors in every param / buffer / cache of both models
  ddp2node live 2-node run (`run_2node.sh`) at 512^2 T=8 mbs 8 / mbs 4 and T=16 mbs 4, with rank-1 all-void steps:
           cross-rank bitwise parity, 0 NaN, 0 graph breaks, steady-state ms/step + peak VRAM per config
  kdptx    compiles the KD region at the production shapes into a dedicated Triton cache (PTX audited by the test)
  train    minimal training loop with `--teacher-ckpt` / `--student-ckpt` / `--save-student`

Read-only imports of the audited building blocks (`phase7_128m_online_distill`, `g17_phase9_128m_student_verify`,
`g18_inference_mode_cache_fixes`, `g13_walnut_fast_stack_v1`, ...). Zero edits to `b300_400m_scratch/`,
`hyena_attn_128m/` or any committed lab module.
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import hashlib
import re
import json
import math
import os
import socket
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "16")   # AGENTS.md: cap CPU worker pools (<= 16-24)

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

OUT_JSON = "/home/catid/gb300_runs/alf_128m/walnut_h4k4_runs/g20b1_phase9_live_kd_bridge_gb300_bench.json"
KD_TERMS: tuple[str, ...] = ("mask", "occ", "pre_occ", "s4", "aux16", "feat_trunk", "feat_dec")
N_TERMS = len(KD_TERMS)
DEN_FLOOR = 1e-6
G20_CONFIGS: tuple[tuple[int, int], ...] = ((8, 8), (8, 4), (16, 4))   # (T, mbs) at 512^2
# inductor options of the fullgraph KD region (`torch.compile(g20_kd_parts, options=...)`), chosen so that every
# autotuner-selected KD kernel is 0/0/0 B (stack / spill-st / spill-ld) under -O3 and RA2 (test `ptxas` mode)
KD_INDUCTOR_OPTIONS: dict[str, Any] = {}


def _lab(name: str) -> Any:
    import importlib
    return importlib.import_module(f"gb300_speedup_lab.walnut_h4k4_lab.{name}")


# =============================================================================
# 1. Void masks
# =============================================================================


def frame_valid_from_unknown_void(B: int, T: int, unknown_void_frames: Sequence[Sequence[int]] | None,
                                  valid_frame_mask: torch.Tensor | None = None,
                                  device: torch.device | str = "cpu") -> torch.Tensor | None:
    """`[B, T]` fp32 {0, 1} frame validity: `valid_frame_mask` (finite and > 0.5) AND not listed in the per-lane
    `unknown_void_frames` (out-of-range indices are ignored). None when neither is given."""
    if unknown_void_frames is None and valid_frame_mask is None:
        return None
    if valid_frame_mask is not None:
        vf = valid_frame_mask.to(device=device, dtype=torch.float32).reshape(B, T)
        ok = torch.isfinite(vf) & (vf > 0.5)
    else:
        ok = torch.ones((B, T), dtype=torch.bool, device=device)
    if unknown_void_frames is not None:
        if len(unknown_void_frames) != B:
            raise ValueError(f"unknown_void_frames has {len(unknown_void_frames)} lanes, expected {B}")
        rows, cols = [], []
        for b, lst in enumerate(unknown_void_frames):
            for t in lst:
                if 0 <= int(t) < T:
                    rows.append(b)
                    cols.append(int(t))
        if rows:
            idx = torch.tensor([rows, cols], dtype=torch.long)
            m = torch.zeros((B, T), dtype=torch.bool)
            m[idx[0], idx[1]] = True
            ok = ok & ~m.to(ok.device)
    return ok.float()


@dataclass
class VoidSpec:
    """Canonical void description shared by the GT criterion and the KD (`build_void_spec`)."""

    targets: torch.Tensor                     # void labels zeroed (GT criterion input)
    ignore_px: torch.Tensor                   # [B, T, H, W] fp32 {0,1}: void pixels (GT criterion)
    frame_valid: torch.Tensor | None          # [B, T] fp32 {0,1}
    lane_w: torch.Tensor | None               # [B] fp32 >= 0 (GT criterion `sample_weights`)
    kd_void_px: torch.Tensor                  # [B, T, H, W] bool: ignore_px | (pixel weight <= 0 / non-finite)
    kd_w_px: torch.Tensor | None              # [B, T, H, W] fp32 >= 0 (pixel-level weights) or None
    masked: bool


def build_void_spec(targets: torch.Tensor, *, ignore_pixel_mask: torch.Tensor | None = None,
                    valid_frame_mask: torch.Tensor | None = None,
                    unknown_void_frames: Sequence[Sequence[int]] | None = None,
                    sample_weights: torch.Tensor | None = None) -> VoidSpec:
    """NaN-safe canonicalisation (pure tensor ops except the host-side `unknown_void_frames` list).
    `sample_weights`: `[B]` (lane) or `[B, T, H, W]` / `[B, T, 1, H, W]` (pixel). Pixel weights become GT void pixels
    where `<= 0` / non-finite; the GT criterion only takes lane weights, so pixel weights weight the KD only."""
    p7 = _lab("phase7_128m_online_distill")
    B, T = int(targets.shape[0]), int(targets.shape[1])
    H, W = int(targets.shape[-2]), int(targets.shape[-1])
    dev = targets.device
    fv = frame_valid_from_unknown_void(B, T, unknown_void_frames, valid_frame_mask, dev)
    lane = None
    wpx = None
    if sample_weights is not None:
        sw = sample_weights.to(device=dev, dtype=torch.float32)
        if sw.numel() == B:
            lane = sw.reshape(B)
        else:
            sw = sw.reshape(B, T, -1, H, W)
            if sw.shape[2] != 1:
                raise ValueError("pixel-level sample_weights must have one channel")
            wpx = sw.reshape(B, T, H, W)
    masked = any(x is not None for x in (ignore_pixel_mask, fv, sample_weights))
    if masked:
        ign = ignore_pixel_mask
        if wpx is not None:
            bad_w = (~torch.isfinite(wpx)) | (wpx <= 0.0)
            ig0 = torch.zeros((B, T, H, W), device=dev) if ign is None else ign.to(device=dev).float().reshape(B, T, H, W)
            ign = torch.where(bad_w, torch.ones_like(ig0), ig0)
        ign_px, fv_f, lane_w, tg = p7.sanitize_void_masks(targets, ign, fv, lane)
    else:
        ign_px, fv_f, lane_w, tg = torch.zeros((B, T, H, W), device=dev), None, None, targets
    void = ign_px > 0.5
    w_px = None
    if wpx is not None:
        w_px = torch.where(void | ~torch.isfinite(wpx), torch.zeros_like(wpx), wpx.clamp_min(0.0))
    return VoidSpec(targets=tg, ignore_px=ign_px, frame_valid=fv_f, lane_w=lane_w, kd_void_px=void, kd_w_px=w_px,
                    masked=masked)


# =============================================================================
# 2. Masked KD core (pure tensors, fullgraph-compilable)
# =============================================================================


def _acc(x: torch.Tensor) -> torch.Tensor:
    """Accumulation dtype: half / bf16 -> fp32; fp32 / fp64 kept (the FP64 adversarial tests run the exact code)."""
    return x.float() if x.dtype in (torch.float16, torch.bfloat16) else x


def _elem_mask_weight(z: torch.Tensor, fv_b: torch.Tensor, void_px: torch.Tensor | None, w_px: torch.Tensor | None,
                      lane_w: torch.Tensor, spatial_dims: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Validity (bool) and weight (fp32) of every element of a `[B, T, ...]` tensor whose last `spatial_dims` (0 or 2)
    dims are a spatial grid of the frame. Spatial: void if any footprint pixel is void, weight = footprint mean of the
    pixel weights (x lane weight). Frame-level: frame validity, weight = frame mean of the pixel weights."""
    B, T = int(z.shape[0]), int(z.shape[1])
    lead = [1] * (z.dim() - 2)
    m = fv_b.reshape(B, T, *lead) & (lane_w > 0.0).reshape(B, *([1] * (z.dim() - 1)))
    w = lane_w.reshape(B, *([1] * (z.dim() - 1))).expand(z.shape)
    if spatial_dims == 2:
        Hz, Wz = int(z.shape[-2]), int(z.shape[-1])
        mid = [1] * (z.dim() - 4)
        if void_px is not None:
            vp = void_px
            if tuple(vp.shape[-2:]) != (Hz, Wz):
                vp = F.adaptive_max_pool2d(vp.float().reshape(B * T, 1, vp.shape[-2], vp.shape[-1]), (Hz, Wz)) > 0.5
            m = m & ~vp.reshape(B, T, *mid, Hz, Wz)
        if w_px is not None:
            wp = w_px
            if tuple(wp.shape[-2:]) != (Hz, Wz):
                wp = F.adaptive_avg_pool2d(wp.reshape(B * T, 1, wp.shape[-2], wp.shape[-1]), (Hz, Wz))
            w = w * wp.to(w.dtype).reshape(B, T, *mid, Hz, Wz)
    elif w_px is not None:
        wf = w_px.to(w.dtype).reshape(B, T, -1).mean(dim=-1).reshape(B, T, *lead)
        m = m & (wf > 0.0)
        w = w * wf
    m = m.expand(z.shape)
    w = w.expand(z.shape)
    return m, torch.where(m, w, torch.zeros_like(w))


def _kl_parts(zs: torch.Tensor, zt: torch.Tensor, inv_tau: torch.Tensor, m: torch.Tensor, w: torch.Tensor
              ) -> tuple[torch.Tensor, torch.Tensor]:
    """`(sum w * tau^2 KL(Bern(sig(zt/tau)) || Bern(sig(zs/tau))), sum w)` over valid elements; void / non-finite
    elements are removed with `where` BEFORE any arithmetic."""
    zs = _acc(zs) * inv_tau
    zt = _acc(zt) * inv_tau
    m = m & torch.isfinite(zs) & torch.isfinite(zt)
    zs = torch.where(m, zs, torch.zeros_like(zs))
    zt = torch.where(m, zt, torch.zeros_like(zt))
    pt = torch.sigmoid(zt)
    kl = torch.where(m, F.softplus(zs) - F.softplus(zt) - pt * (zs - zt), torch.zeros_like(zs))
    wm = torch.where(m, w, torch.zeros_like(w))
    return (wm * kl).sum() / (inv_tau * inv_tau), wm.sum()


def _cos_parts(fs: torch.Tensor, ft: torch.Tensor, fv_b: torch.Tensor, void_px: torch.Tensor | None,
               w_px: torch.Tensor | None, lane_w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """`(sum w (1 - cos), sum w)` over valid feature cells of `[B, T, H, W, D]` tensors (teacher grid resized to the
    student's if needed)."""
    sf = _acc(fs)
    tf = _acc(ft)
    if sf.shape[2:4] != tf.shape[2:4]:
        Bf, Tf, Hs, Ws, D = sf.shape
        tf = F.interpolate(tf.reshape(Bf * Tf, tf.shape[2], tf.shape[3], tf.shape[4]).permute(0, 3, 1, 2), size=(Hs, Ws),
                           mode="bilinear", align_corners=False).permute(0, 2, 3, 1).reshape(Bf, Tf, Hs, Ws, -1)
    cell = sf[..., 0]
    m, w = _elem_mask_weight(cell, fv_b, void_px, w_px, lane_w, 2)
    # per-cell finiteness via a float max-reduction (a bool `.all()` reduction compiles to a stack-using kernel)
    bad = torch.where(torch.isfinite(sf), 0.0, 1.0).amax(dim=-1) + torch.where(torch.isfinite(tf), 0.0, 1.0).amax(dim=-1)
    m = m & (bad == 0.0)
    sfm = torch.where(m.unsqueeze(-1), sf, torch.ones_like(sf))
    tfm = torch.where(m.unsqueeze(-1), tf, torch.ones_like(tf))
    cos = F.cosine_similarity(sfm, tfm, dim=-1, eps=1e-6)
    wm = torch.where(m, w, torch.zeros_like(w))
    return (wm * torch.where(m, 1.0 - cos, torch.zeros_like(cos))).sum(), wm.sum()


def g20_kd_parts(
    s_mask: torch.Tensor, t_mask: torch.Tensor,
    s_occ: torch.Tensor, t_occ: torch.Tensor,
    s_pre: torch.Tensor, t_pre: torch.Tensor,
    s_s4: torch.Tensor, t_s4: torch.Tensor,
    s_aux: Sequence[torch.Tensor], t_aux: Sequence[torch.Tensor],
    s_ft: torch.Tensor, t_ft: torch.Tensor,
    s_fd: torch.Tensor, t_fd: torch.Tensor,
    w: torch.Tensor,                       # [N_TERMS + 1]: term weights, then 1 / tau
    frame_valid: torch.Tensor | None,      # [B, T] (finite and > 0.5 = valid)
    void_px: torch.Tensor | None,          # [B, T, H, W] bool, or float (> 0.5 = void)
    w_px: torch.Tensor | None,             # [B, T, H, W] fp32 >= 0 (0 at void pixels) or None
    lane_w: torch.Tensor | None,           # [B] (non-finite / <= 0 -> void lane)
) -> tuple[torch.Tensor, torch.Tensor]:
    """LOCAL `(nums[7], dens[7])` of the masked multi-scale logit + visibility + feature KD (see module doc)."""
    inv_tau = w[N_TERMS]
    B, T = int(s_mask.shape[0]), int(s_mask.shape[1])
    dev = s_mask.device
    if void_px is not None and void_px.dtype != torch.bool:
        void_px = void_px > 0.5
    if frame_valid is None:
        fv_b = torch.ones((B, T), dtype=torch.bool, device=dev)
    else:
        fv = frame_valid.to(device=dev, dtype=torch.float32).reshape(B, T)
        fv_b = torch.isfinite(fv) & (fv > 0.5)
    acc_dt = torch.promote_types(_acc(s_mask[:0]).dtype, w.dtype)      # fp32 in training, fp64 in the FP64 tests
    if lane_w is None:
        lw = torch.ones((B,), dtype=acc_dt, device=dev)
    else:
        lw0 = lane_w.to(device=dev, dtype=acc_dt).reshape(B)
        lw = torch.where(torch.isfinite(lw0) & (lw0 > 0.0), lw0, torch.zeros_like(lw0))     # NaN / Inf / <= 0 -> 0
    if w_px is not None:
        w_px = w_px.to(device=dev, dtype=acc_dt)
        bad_px = (~torch.isfinite(w_px)) | (w_px < 0.0)
        if void_px is not None:
            bad_px = bad_px | void_px.reshape(w_px.shape)
        w_px = torch.where(bad_px, torch.zeros_like(w_px), w_px)        # void / garbage pixel weights count as 0
    nums, dens = [], []

    def kl_term(zs: torch.Tensor, zt: torch.Tensor, spatial: int) -> tuple[torch.Tensor, torch.Tensor]:
        m, ww = _elem_mask_weight(zs, fv_b, void_px, w_px, lw, spatial)
        return _kl_parts(zs, zt, inv_tau, m, ww)

    for zs, zt, sp in ((s_mask, t_mask, 2), (s_occ, t_occ, 0), (s_pre, t_pre, 0), (s_s4, t_s4, 2)):
        n_, d_ = kl_term(zs, zt, sp)
        nums.append(n_)
        dens.append(d_)
    na = torch.zeros((), dtype=acc_dt, device=dev)
    da = torch.zeros((), dtype=acc_dt, device=dev)
    for zs, zt in zip(s_aux, t_aux):
        n_, d_ = kl_term(zs, zt, 2)
        na = na + n_
        da = da + d_
    nums.append(na)
    dens.append(da)
    for fs, ft in ((s_ft, t_ft), (s_fd, t_fd)):
        n_, d_ = _cos_parts(fs, ft, fv_b, void_px, w_px, lw)
        nums.append(n_)
        dens.append(d_)
    return torch.stack(nums), torch.stack(dens).detach()


def g20_global_denoms(dens: torch.Tensor, *, floor: float = DEN_FLOOR, sync_ddp: bool = True, group: Any = None,
                      denoms_override: torch.Tensor | None = None, world_size_override: int = 0) -> torch.Tensor:
    """Per-rank effective denominators `max(D_global, floor) / world_size`: ONE detached `all_reduce(SUM)` under
    DDP (world_size > 1, grad mode); the floor is applied to the GLOBAL sum BEFORE the division. Identity (floored)
    otherwise. `denoms_override` / `world_size_override` reproduce a rank's view in single-process tests."""
    if denoms_override is not None and world_size_override > 0:
        d = denoms_override.detach().to(device=dens.device, dtype=dens.dtype)
        return d.clamp_min(floor) / float(world_size_override)
    if sync_ddp and torch.is_grad_enabled() and torch.distributed.is_available() and torch.distributed.is_initialized():
        ws = torch.distributed.get_world_size(group)
        if ws > 1:
            d = dens.detach().clone()
            torch.distributed.all_reduce(d, op=torch.distributed.ReduceOp.SUM, group=group)
            return d.clamp_min(floor) / float(ws)
    return dens.clamp_min(floor)


def g20_kd_finalize(nums: torch.Tensor, dens_eff: torch.Tensor, w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    terms = nums / dens_eff
    return (terms * w[:N_TERMS]).sum(), terms.detach()


# =============================================================================
# 3. Teacher / student units
# =============================================================================


class _TapsGrab:
    """Decoder forward-PRE hook keeping the trunk taps list handed to the decoder (`taps[0]`, `taps[-1]`)."""

    def __init__(self) -> None:
        self.taps: list[torch.Tensor] | None = None

    def __call__(self, _mod: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
        self.taps = list(args[0] if args else kwargs["taps"])

    def pop(self) -> tuple[torch.Tensor, torch.Tensor]:
        t = self.taps
        self.taps = None
        if not t:
            raise RuntimeError("decoder tap hook is empty (did the forward skip the decoder?)")
        return t[0], t[-1]


def _clone_out(x: Any) -> Any:
    if isinstance(x, torch.Tensor):
        return x.clone()
    if isinstance(x, dict):
        return {k: _clone_out(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return type(x)(_clone_out(v) for v in x)
    return x


_TEACHER_KEYS = ("mask_logits", "occ_logits", "pass1_mask_logits_s4", "aux_mask_logits", "pre_occ_logits")


class G20InferenceTeacher(nn.Module):
    """Frozen teacher: `eval()` forever, `requires_grad_(False)`, `torch.inference_mode()` + BF16 autocast forward
    (optionally one CUDA graph per input key). Returns NORMAL tensors (cloned outside inference mode)."""

    def __init__(self, model: nn.Module, *, cuda_graph: bool = True, n_warmup: int = 3,
                 amp_dtype: torch.dtype = torch.bfloat16) -> None:
        super().__init__()
        self.module = model
        self.module.requires_grad_(False)
        self.module.eval()
        self.cuda_graph = bool(cuda_graph)
        self.n_warmup = int(n_warmup)
        self.amp_dtype = amp_dtype
        self._grab = _TapsGrab()
        self._hook = _raw(model).decoder.register_forward_pre_hook(self._grab, with_kwargs=True)
        self._graphs: dict[tuple, tuple] = {}
        self.graph_captures = 0
        self.graph_replays = 0

    def train(self, mode: bool = True) -> "G20InferenceTeacher":   # never leaves eval
        super().train(False)
        self.module.eval()
        return self

    def _run(self, frames: torch.Tensor, prompt_mask: torch.Tensor) -> dict[str, Any]:
        with torch.amp.autocast("cuda", dtype=self.amp_dtype, enabled=frames.is_cuda):
            out = self.module(frames, prompt_mask, return_aux=True)
        tap0, tap1 = self._grab.pop()
        res = {k: out[k] for k in _TEACHER_KEYS if k in out and out[k] is not None}
        res["feat_trunk"], res["feat_dec"] = tap0, tap1
        return res

    def clear_graphs(self) -> None:
        self._graphs.clear()

    def forward(self, frames: torch.Tensor, prompt_mask: torch.Tensor) -> dict[str, Any]:
        with torch.inference_mode():
            if not (self.cuda_graph and frames.is_cuda):
                res = self._run(frames, prompt_mask)
            else:
                key = (tuple(frames.shape), frames.dtype, tuple(prompt_mask.shape), prompt_mask.dtype, frames.device)
                ent = self._graphs.get(key)
                if ent is None:
                    s_f, s_p = frames.clone(), prompt_mask.clone()
                    side = torch.cuda.Stream(device=frames.device)
                    side.wait_stream(torch.cuda.current_stream(frames.device))
                    with torch.cuda.stream(side):
                        for _ in range(self.n_warmup):           # autotune / lazy caches outside capture
                            self._run(s_f, s_p)
                    torch.cuda.current_stream(frames.device).wait_stream(side)
                    torch.cuda.synchronize(frames.device)
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g, capture_error_mode="thread_local"):
                        out = self._run(s_f, s_p)
                    ent = (g, s_f, s_p, out)
                    self._graphs[key] = ent
                    self.graph_captures += 1
                g, s_f, s_p, out = ent
                s_f.copy_(frames)
                s_p.copy_(prompt_mask)
                g.replay()
                self.graph_replays += 1
                res = out
        return _clone_out(res)        # outside inference mode: normal tensors the student's autograd may save


def _is_rank0() -> bool:
    import torch.distributed as dist
    return not (dist.is_available() and dist.is_initialized()) or dist.get_rank() == 0


def _raw(model: nn.Module) -> nn.Module:
    return _lab("phase7_128m_online_distill")._raw_corr(model)


class G20StudentUnit(nn.Module):
    """DDP unit: 128M student + `D_s -> D_t` projections of the mid trunk tap and the decoder-input tap."""

    def __init__(self, student: nn.Module, d_teacher: int, *, detach_outputs: Sequence[str] = ("unc_logits",)) -> None:
        super().__init__()
        self.student = student
        d_s = int(_raw(student).config.d_model)
        dev = next(student.parameters()).device
        self.proj_trunk = nn.Linear(d_s, int(d_teacher), bias=False, device=dev)
        self.proj_dec = nn.Linear(d_s, int(d_teacher), bias=False, device=dev)
        for lin in (self.proj_trunk, self.proj_dec):
            nn.init.normal_(lin.weight, std=d_s ** -0.5)
        self.detach_outputs = tuple(detach_outputs)
        self._grab = _TapsGrab()
        self._hook = _raw(student).decoder.register_forward_pre_hook(self._grab, with_kwargs=True)

    def forward(self, frames: torch.Tensor, prompt_mask: torch.Tensor,
                qm_prompt_ignore: torch.Tensor | None = None) -> dict[str, Any]:
        kw: dict[str, Any] = {"return_aux": True}
        if qm_prompt_ignore is not None:
            kw["qm_prompt_ignore"] = qm_prompt_ignore
        out = dict(self.student(frames, prompt_mask, **kw))
        for k in self.detach_outputs:
            if isinstance(out.get(k), torch.Tensor):
                out[k] = out[k].detach()
        tap0, tap1 = self._grab.pop()
        out["g20_feat_trunk"] = self.proj_trunk(tap0)
        out["g20_feat_dec"] = self.proj_dec(tap1)
        return out


# =============================================================================
# 4. Builders + checkpoints
# =============================================================================


CKPT_KEYS_EMA_FIRST: tuple[str, ...] = ("ema_state_dict", "model_state_dict", "model", "state_dict", "student", "teacher")
CKPT_KEYS_MODEL_FIRST: tuple[str, ...] = ("model_state_dict", "ema_state_dict", "model", "state_dict", "student", "teacher")


def _strip_wrappers(k: str) -> str:
    """Remove whole `module.` / `_orig_mod.` path components (DDP / torch.compile wrappers), never substrings."""
    prev = None
    while prev != k:
        prev = k
        k = re.sub(r"(^|\.)(module|_orig_mod)\.", r"\1", k)
    return k


def load_state_dict_flexible(model: nn.Module, path: str | os.PathLike, *, strict: bool = True, prefer_ema: bool = False,
                             hash_file: bool = True) -> dict[str, Any]:
    """Load a checkpoint into `model`. Accepted payloads: Walnut `train_vos.py` checkpoints
    (`{"model_state_dict", "ema_state_dict", "step", "model_config", ...}`; `prefer_ema=True` picks the EMA weights,
    as `train_vos --eval-only-checkpoint` does), `{"model"|"state_dict"|"student"|"teacher": sd}`, or a raw state
    dict. Whole `module.` / `_orig_mod.` components are stripped on both sides. Strict by default (missing or
    unexpected keys, or two checkpoint keys collapsing onto one, raise); returns the load report."""
    obj = torch.load(str(path), map_location="cpu", weights_only=True)
    picked = "raw"
    if isinstance(obj, dict) and not any(isinstance(v, torch.Tensor) for v in obj.values()):
        for k in (CKPT_KEYS_EMA_FIRST if prefer_ema else CKPT_KEYS_MODEL_FIRST):
            v = obj.get(k)
            if isinstance(v, dict) and v and all(isinstance(x, torch.Tensor) for x in v.values()):
                obj, picked = v, k
                break
        else:
            raise RuntimeError(f"checkpoint {path}: no state dict under {CKPT_KEYS_EMA_FIRST} (keys: {sorted(obj)[:8]})")
    sd: dict[str, torch.Tensor] = {}
    for k, v in obj.items():
        if not isinstance(v, torch.Tensor):
            continue
        kk = _strip_wrappers(k)
        if kk in sd:
            raise RuntimeError(f"checkpoint {path}: keys collapse onto {kk!r} after stripping wrapper prefixes")
        sd[kk] = v
    own = {_strip_wrappers(k): k for k in model.state_dict().keys()}
    mapped = {own[k]: v for k, v in sd.items() if k in own}
    missing = sorted(set(own) - set(sd))
    unexpected = sorted(set(sd) - set(own))
    if strict and (missing or unexpected):
        raise RuntimeError(f"checkpoint {path}: {len(missing)} missing / {len(unexpected)} unexpected keys "
                           f"(e.g. {missing[:3]} / {unexpected[:3]})")
    model.load_state_dict(mapped, strict=False)
    rep: dict[str, Any] = {"path": str(path), "picked": picked, "loaded": len(mapped), "missing": missing[:20],
                           "unexpected": unexpected[:20]}
    if hash_file:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for blk in iter(lambda: f.read(1 << 24), b""):
                h.update(blk)
        rep["sha256"] = h.hexdigest()
    return rep


def _rope_modules(model: nn.Module) -> list[nn.Module]:
    out, seen = [], set()
    for m in model.modules():
        if callable(getattr(m, "set_fov_norm_rope", None)) and id(m) not in seen:
            seen.add(id(m))
            out.append(m)
    return out


def apply_rope_ref_hw(model: nn.Module, ref_hw: Sequence[int]) -> int:
    """Pin the FOV-normalised RoPE reference grid on every attention module (e.g. a 512 -> 1024 fork donor's (32, 32),
    until G24-C U1 persists `rope_ref_hw` in `model_config`)."""
    mods = _rope_modules(model)
    for m in mods:
        m.set_fov_norm_rope(True, ref_hw=(int(ref_hw[0]), int(ref_hw[1])))
    return len(mods)


def teacher_geometry(model: nn.Module) -> dict[str, Any]:
    """Construction geometry that `state_dict` does NOT carry (so `strict=True` cannot check it): config `t_len` /
    `img_size` / `fov_norm_rope`, a digest of every non-persistent Hyena coordinate / omega buffer, and every
    attention module's RoPE reference grid."""
    cfg = getattr(model, "config", None)
    h = hashlib.sha256()
    n_buf = 0
    for name, mod in model.named_modules():
        nonpersistent = set(getattr(mod, "_non_persistent_buffers_set", set()))
        for bn, b in mod.named_buffers(recurse=False):
            if bn in nonpersistent and isinstance(b, torch.Tensor) and ("coord" in bn or "omega" in bn):
                h.update(f"{name}.{bn}".encode())
                h.update(b.detach().float().cpu().contiguous().numpy().tobytes())
                n_buf += 1
    refs = sorted({tuple(int(x) for x in m._rope_ref_hw) for m in _rope_modules(model)
                   if getattr(m, "_rope_ref_hw", None) is not None})
    return {"t_len": int(getattr(cfg, "t_len", -1)), "img_size": int(getattr(cfg, "img_size", -1)),
            "fov_norm_rope": bool(getattr(cfg, "fov_norm_rope", False)), "n_geometry_buffers": n_buf,
            "geometry_buffers_sha256": h.hexdigest()[:16], "rope_ref_hw": [list(r) for r in refs]}


def read_ckpt_model_config(ckpt: str | os.PathLike) -> tuple[str | None, dict[str, Any] | None]:
    """(`model_preset`, `model_config`) of a train_vos checkpoint (`weights_only`, mmap); (None, None) if absent."""
    payload = torch.load(str(ckpt), map_location="cpu", weights_only=True, mmap=True)
    if not isinstance(payload, dict):
        return None, None
    mcfg = payload.get("model_config")
    mcfg = dict(mcfg) if isinstance(mcfg, dict) else None
    preset = payload.get("model_preset") or (mcfg or {}).get("preset_name")
    return (str(preset) if preset else None), mcfg


def build_teacher_base_model(dev: torch.device, *, img: int, t_len: int, ckpt: str | None = None,
                             rope_ref_hw: Sequence[int] | None = None, hyena_backend: str = "auto",
                             load: bool = True, layer_pattern: str = "HHAAHHAA") -> tuple[nn.Module, dict[str, Any]]:
    """The teacher network with its TRAINED construction geometry (G24-B review, carbon #2911 P1 / bug-hunter #2912).
    * Checkpoint with `model_config` (every train_vos checkpoint): rebuilt exactly as upstream
      `eval_vos_streaming.load_streaming_model` does (`build_vos_model(preset, **model_config)`). `t_len`,
      `img_size`, `fov_norm_rope` and every non-persistent Hyena coordinate / omega buffer then match the trained
      model; `strict=True` cannot catch a mismatch there because none of it is in `state_dict`.
    * No checkpoint, or a raw state dict: the H4-K4 preset at `img` with the given `t_len` (callers pass the longest
      stage T, never a silent 8).
    * `rope_ref_hw` (else `model_config["rope_ref_hw"]` when present) pins the RoPE reference grid. Without either,
      the grid is the donor's own `img_size // 16`, because the model is built at the donor's `img_size`.
    The weights are then loaded strictly (EMA preferred)."""
    import dataclasses

    from second_opt.vos.models import VOSModelConfig, build_vos_model

    from gb300_speedup_lab.walnut_h4k4_lab.stack_435353a_on_h4k4 import WalnutH4K4Config, build_walnut_h4k4_model

    preset, mcfg = read_ckpt_model_config(ckpt) if ckpt else (None, None)
    info: dict[str, Any] = {}
    with torch.random.fork_rng(devices=[dev] if dev.type == "cuda" else []):
        torch.manual_seed(0)
        if mcfg is not None and preset:
            valid = {f.name for f in dataclasses.fields(VOSModelConfig)}
            ov = {k: (tuple(v) if isinstance(v, list) else v) for k, v in mcfg.items()
                  if k in valid and k not in ("preset_name", "hyena_backend", "grad_checkpoint")}
            model = build_vos_model(preset, hyena_backend=hyena_backend, grad_checkpoint=False, **ov).to(dev)
            info["source"], info["preset"] = "ckpt_model_config", preset
        else:
            model = build_walnut_h4k4_model(WalnutH4K4Config(img_size=int(img), t_len=int(t_len)), device=dev,
                                            extra_kwargs={"layer_pattern": tuple(layer_pattern)})
            info["source"] = "preset"
    if mcfg is not None and any(mcfg.get(k) is not None for k in _G24C_GEOMETRY_KEYS):
        # G24-C U1/U2 fields in `model_config` (dropped above on an unpatched upstream `VOSModelConfig`): pin them
        # exactly as `build_student_128m` does (carbon #2961 P3); an explicit `rope_ref_hw` still wins below.
        g24c = _lab("g24_u2_hyena_temporal_decouple")
        info["g24c_pins"] = _jsonable(g24c.apply_checkpoint_coordinate_geometry(model, {"model_config": mcfg}))
    ref = rope_ref_hw if rope_ref_hw is not None else ((mcfg or {}).get("rope_ref_hw") or None)
    if ref is not None:
        info["rope_ref_hw_pinned"] = [int(ref[0]), int(ref[1])]
        info["n_rope_modules_pinned"] = apply_rope_ref_hw(model, ref)
    if ckpt and load:
        info["load"] = load_state_dict_flexible(model, ckpt, prefer_ema=True, hash_file=_is_rank0())
    info["geometry"] = teacher_geometry(model)
    return model, info


_G24C_GEOMETRY_KEYS = ("rope_ref_hw", "hyena_base_l_cache", "hyena_base_omega_0_max", "hyena_temporal_decouple")
# precision / kernel-path fields owned by the REQUESTED `sm103_stack` (carbon #2961 P2): never copied from a
# checkpoint's `model_config`, so a BF16 checkpoint resumed under nvfp4 gets FP8-SDPA and vice versa.
_STACK_OWNED_CONFIG_KEYS = ("use_fp8_sdpa", "use_gluon_nvfp4_fwd", "use_gluon_nvfp4_bwd", "nvfp4_save_hpre_fp8")


def build_student_128m(dev: torch.device, *, img: int, t_len: int, ckpt: str | None = None,
                       rope_ref_hw: Sequence[int] | None = None, hyena_base_l_cache: Sequence[int] | None = None,
                       with_qm: bool = True, sm103_stack: str = "nvfp4", hyena_backend: str | None = None,
                       load: bool = True, seed: int = 0) -> tuple[nn.Module, dict[str, Any]]:
    """The 128M SPRINT-VOS v2 + QM-K2 student with its TRAINED construction geometry (G25-C, bug-hunter #2928 P2; the
    student-side twin of `build_teacher_base_model`).
    * `ckpt` with `model_config` (train_vos checkpoints, and G20 `--save-student` since G25-C): built by
      `build_phase7_student_128m` at the checkpoint's own `img_size` / `t_len` with every other `VOSModelConfig` field
      from `model_config`, except the precision fields owned by the requested `sm103_stack`
      (`_STACK_OWNED_CONFIG_KEYS`). `t_len`, `img_size` and every non-persistent HyenaND3D coordinate / omega buffer and RoPE
      grid therefore match the trained student; `strict=True` cannot catch these.
    * No checkpoint, or a raw state dict: built at the runtime `img` with the given `t_len` (callers pass the longest
      stage T, never a silent 8).
    * G24-C U1/U2 pins (`apply_checkpoint_coordinate_geometry`, patched or unpatched upstream) are applied when an
      explicit override is given (`rope_ref_hw`, `hyena_base_l_cache`: e.g. a raw state dict from a known 512^2 T=8
      donor resumed at 1024^2 T=16) or when `model_config` carries the G24-C geometry fields.
    The global RNG is seeded with `seed` before construction (G20's own student-init determinism, unchanged); the
    weights are then loaded strictly (raw weights preferred, as G20)."""
    import dataclasses

    from second_opt.vos.models import VOSModelConfig

    from gb300_speedup_lab.alf_128m.alf_module import SLIMB_IC2_128M_BASE_PRESET

    p7 = _lab("phase7_128m_online_distill")
    preset, mcfg = read_ckpt_model_config(ckpt) if ckpt else (None, None)
    info: dict[str, Any] = {}
    emk: dict[str, Any] = {}
    if mcfg is not None:
        if preset and str(preset) != SLIMB_IC2_128M_BASE_PRESET:
            raise ValueError(f"student checkpoint preset {preset!r} is not the 128M student preset "
                             f"{SLIMB_IC2_128M_BASE_PRESET!r}")
        valid = {f.name for f in dataclasses.fields(VOSModelConfig)}
        emk = {k: (tuple(v) if isinstance(v, list) else v) for k, v in mcfg.items()
               if k in valid and k not in ("preset_name", "hyena_backend", "grad_checkpoint", "img_size", "t_len")
               and k not in _STACK_OWNED_CONFIG_KEYS}
        img_b, t_b = int(mcfg.get("img_size", img)), int(mcfg.get("t_len", t_len))
        info["source"] = "ckpt_model_config"
    else:
        img_b, t_b = int(img), int(t_len)
        info["source"] = "runtime"
    if hyena_backend is not None:
        emk["hyena_backend"] = str(hyena_backend)
    info["built_img_size"], info["built_t_len"] = img_b, t_b
    torch.manual_seed(int(seed))
    model = p7.build_phase7_student_128m(dev, img_size=img_b, t_len=t_b, with_qm=with_qm, sm103_stack=sm103_stack,
                                         extra_model_kwargs=emk or None)
    cfg_pins = mcfg is not None and any(mcfg.get(k) is not None for k in _G24C_GEOMETRY_KEYS)
    if rope_ref_hw is not None or hyena_base_l_cache is not None or cfg_pins:
        g24c = _lab("g24_u2_hyena_temporal_decouple")
        info["g24c_pins"] = _jsonable(g24c.apply_checkpoint_coordinate_geometry(
            model, {"model_config": mcfg} if mcfg is not None else None,
            rope_ref_hw=tuple(int(x) for x in rope_ref_hw) if rope_ref_hw is not None else None,
            hyena_base_l_cache=tuple(int(x) for x in hyena_base_l_cache) if hyena_base_l_cache is not None else None))
    if ckpt and load:
        info["load"] = load_state_dict_flexible(model, ckpt, prefer_ema=False, hash_file=_is_rank0())
    info["geometry"] = teacher_geometry(model)
    return model, info


def student_ckpt_payload(student: nn.Module) -> dict[str, Any]:
    """`--save-student` payload WITH `model_preset` / `model_config`, so a later resume at another T or resolution
    rebuilds the trained geometry (`build_student_128m`)."""
    cfg = _raw(student).config
    return {"student": student.state_dict(), "model_preset": str(cfg.preset_name), "model_config": cfg.to_dict()}


def build_teacher_400m(dev: torch.device, *, img: int = 512, ckpt: str | None = None, fast_stack: bool = True,
                       compile_regions: bool = True, cuda_graph: bool = True, t_len: int | None = None,
                       rope_ref_hw: Sequence[int] | None = None) -> tuple[G20InferenceTeacher, dict[str, Any]]:
    """Frozen 400M H4-K4 teacher (prod base + walnut_fast_stack_v1 g14 + regional compile) under the G18-C guards.
    Geometry: `build_teacher_base_model` (checkpoint `model_config` when present, else `t_len` defaulting to the
    longest `G20_CONFIGS` stage, plus the optional RoPE reference pin)."""
    T13 = _lab("test_g13_walnut_fast_stack_v1")
    g18c = _lab("g18_inference_mode_cache_fixes")
    from second_opt.vos.gmoe import layers as _gl

    from gb300_speedup_lab.walnut_h4k4_lab import hyena_a_to_h_and_seam_fusions as g1
    from gb300_speedup_lab.walnut_h4k4_lab.stack_435353a_on_h4k4 import (
        H4K4DenseTrunkStackConfig,
        apply_walnut_h4k4_dense_trunk_stack,
    )

    info: dict[str, Any] = {}
    handles: dict[str, Any] = {}
    handles["g18c"] = g18c.install_g18_inference_mode_cache_guards()   # BEFORE the first inference forward
    rep_ = getattr(handles["g18c"], "report", {}) or {}
    info["g18c_guards"] = {"wrapped": len(rep_.get("wrapped", [])), "native": len(rep_.get("native", [])),
                           "installed": bool(g18c.g18_guards_installed())}
    T13._install_walnut_gmoe_semantics()
    tl = int(t_len) if t_len is not None else max(t for t, _ in G20_CONFIGS)
    model, info["base"] = build_teacher_base_model(dev, img=img, t_len=tl, ckpt=ckpt, rope_ref_hw=rope_ref_hw)
    if ckpt:
        info["teacher_ckpt"] = info["base"].get("load")
    for m in model.modules():
        if isinstance(m, _gl.VideoGroupedMoE):
            m.per_group_norm, m.router_logit_scale, m.router_logit_softcap, m.strict_fp32_router = True, 1.0, 3.5, False
            m.router_z_loss_coef = 0.0                       # aux-only; the teacher drops aux losses
        if isinstance(m, _gl.RoutedExperts):
            m.use_gluon_fc2_combine_tma = True
    model.requires_grad_(False)
    model.eval()
    apply_walnut_h4k4_dense_trunk_stack(model, H4K4DenseTrunkStackConfig(
        enable_regional_compile=False, enable_vos_loss_gen9_v2=False, enable_opt_wave6=False),
        criterion=None, optimizer=None, zclip=None)
    g1.patch_walnut_h4k4_g1_fusions(model, enable_a_to_h_defer_out=True, save_qkv_spatial=True,
                                    enable_seam2_nvfp4_rht=True)
    if fast_stack:
        fs = _lab("g13_walnut_fast_stack_v1")
        handles["fast_stack"] = fs.apply_walnut_fast_stack_v1(model, None, config=fs.WalnutFastStackV1Config.up_to_rung("g14"))
        info["fast_stack_state"] = _jsonable(fs.stack_state())
    if compile_regions:
        from gb300_speedup_lab.compile_stem.regional_compile import apply_regional_compile
        apply_regional_compile(model, None, mode="default", dynamic=False, fullgraph=True, compile_gdn2_prologue=True,
                               patch_1x1_channels_last=False)
    info["params"] = int(sum(p.numel() for p in model.parameters()))
    info["d_model"] = int(model.config.d_model)
    teacher = G20InferenceTeacher(model, cuda_graph=cuda_graph)
    teacher.handles = handles            # keeps the G18-C / fast-stack handles alive for the teacher's lifetime
    return teacher, info


@dataclass
class G20KDConfig:
    kd_temperature: float = 2.0
    w_gt: float = 1.0
    w_kd_mask: float = 0.5
    w_kd_occ: float = 0.1
    w_kd_pre_occ: float = 0.1
    w_kd_s4: float = 0.1
    w_kd_aux: float = 0.05
    w_feat_trunk: float = 0.1
    w_feat_dec: float = 0.25
    compile_kd: bool = True
    amp_dtype: torch.dtype = torch.bfloat16
    den_floor: float = DEN_FLOOR

    def weight_vector(self, dev: torch.device) -> torch.Tensor:
        return torch.tensor([self.w_kd_mask, self.w_kd_occ, self.w_kd_pre_occ, self.w_kd_s4, self.w_kd_aux,
                             self.w_feat_trunk, self.w_feat_dec, 1.0 / float(self.kd_temperature)],
                            device=dev, dtype=torch.float32)


class G20LiveKDBridge:
    """Frozen 400M teacher (inference mode) -> 128M student (DDP static_graph) online KD, zero host syncs per step
    in bridge-owned code (except the one detached KD-denominator all_reduce under DDP)."""

    def __init__(self, dev: torch.device, *, img: int = 512, cfg: G20KDConfig | None = None,
                 teacher_ckpt: str | None = None, student_ckpt: str | None = None, compile_student: bool = True,
                 teacher_cuda_graph: bool = True, teacher_fast_stack: bool = True, student_stack: str = "nvfp4",
                 k_mem: int = 16, teacher_t_len: int | None = None,
                 teacher_rope_ref_hw: Sequence[int] | None = None, student_t_len: int | None = None,
                 student_rope_ref_hw: Sequence[int] | None = None,
                 student_hyena_base_l_cache: Sequence[int] | None = None) -> None:
        import torch.distributed as dist

        p7 = _lab("phase7_128m_online_distill")
        g3 = _lab("alf_and_query_mask_dropin")
        from second_opt.optimizers.common import CautiousAdamW
        from second_opt.vos import ema_clip as ec
        from second_opt.vos import train_vos as tv

        self.dev, self.img, self.k_mem = dev, int(img), int(k_mem)
        self.cfg = cfg if cfg is not None else G20KDConfig()
        self.info: dict[str, Any] = {}
        # (a) teacher FIRST: its fast stack installs G13-A + G14-A before any student optimizer / DDP / hook exists
        self.teacher, self.info["teacher"] = build_teacher_400m(dev, img=img, ckpt=teacher_ckpt,
                                                                fast_stack=teacher_fast_stack,
                                                                cuda_graph=teacher_cuda_graph, t_len=teacher_t_len,
                                                                rope_ref_hw=teacher_rope_ref_hw)
        # (b) student
        stl = int(student_t_len) if student_t_len is not None else max(t for t, _ in G20_CONFIGS)
        stu, s_base = build_student_128m(dev, img=img, t_len=stl, ckpt=student_ckpt, rope_ref_hw=student_rope_ref_hw,
                                         hyena_base_l_cache=student_hyena_base_l_cache, with_qm=True,
                                         sm103_stack=student_stack, seed=0)
        if student_ckpt:
            self.info["student_ckpt"] = s_base.get("load")
        qm = _raw(stu).qm_refiner
        self.info["student"] = {"params": int(sum(p.numel() for p in stu.parameters())),
                                "d_model": int(_raw(stu).config.d_model), "qm_num_queries": int(qm.num_queries),
                                "qm_n_fg": int(qm.n_fg), "qm_n_bg": int(qm.n_bg),
                                "qm_carry": str(getattr(qm, "carry_mode", "?")), "k_mem_stream": self.k_mem,
                                "stack": student_stack, "base": _jsonable(s_base)}
        self.raw_student = stu
        if compile_student:
            from gb300_speedup_lab.compile_stem.regional_compile import apply_regional_compile
            apply_regional_compile(stu, None, mode="default", dynamic=False, fullgraph=True, compile_gdn2_prologue=True,
                                   patch_1x1_channels_last=False)
            got = g3.compile_walnut_h4k4_g3_regions(stu, cudagraphs=False, fullgraph=True)
            self.info["student"]["compiled_g3_regions"] = sorted(got) if isinstance(got, (list, tuple, set, dict)) else str(got)
        stu.train(True)
        self.crit = g3.patch_vos_loss_gen20d_qm_aux(g3.build_walnut_h4k4_gen20d_criterion(dev))
        self._crit_takes_qm = hasattr(self.crit, "iter1_weight") and hasattr(self.crit, "coarse_weight")
        unc_on = bool(getattr(getattr(self.crit, "criterion", self.crit), "_enable_unc", False))
        self.unit = G20StudentUnit(stu, self.info["teacher"]["d_model"], detach_outputs=(() if unc_on else ("unc_logits",)))
        # (c) optimizers + production zclip on every leaf
        self.opt_main = g3.build_walnut_h4k4_g3_optimizer(stu)
        self.opt_proj = CautiousAdamW(list(self.unit.proj_trunk.parameters()) + list(self.unit.proj_dec.parameters()),
                                      lr=1e-3, weight_decay=0.0, use_cudagraph=False)
        self.zclip = ec.FusedGPUZClip(dev, zmax=2.5, max_norm=1.0, apply_scale=False, guard_nonfinite=True)
        for o in (self.opt_proj, self.opt_main):
            if not ec.attach_clip_scale_to_optimizer(o, self.zclip):
                raise RuntimeError(f"{type(o).__name__}: fused zclip clip_scale not supported")
        # (d) DDP (single-rank NCCL group when not launched distributed) + production comm hook (G14-A det hook)
        if not (dist.is_available() and dist.is_initialized()):
            p7.init_single_rank_process_group("nccl")
        self.rank, self.ws = dist.get_rank(), dist.get_world_size()
        for p in self.unit.parameters():
            dist.broadcast(p.data, 0)
        self.ddp = p7.wrap_student_ddp(self.unit, dev)
        self.params = [p for p in self.unit.parameters() if p.requires_grad]
        self.hook_state = tv.register_bf16_zclip_comm_hook(self.ddp, expected_trainable_numel=sum(p.numel() for p in self.params),
                                                           prefer_cpp=True)
        self.hook_state.zclip = self.zclip
        self.info["hook_state_type"] = type(self.hook_state).__name__
        self.kd_w = self.cfg.weight_vector(dev)
        self.kd_fn = (torch.compile(g20_kd_parts, fullgraph=True, dynamic=False, options=dict(KD_INDUCTOR_OPTIONS) or None)
                      if self.cfg.compile_kd else g20_kd_parts)
        self.last_dens: dict[str, torch.Tensor] = {}

    # ------------------------------------------------------------------------------------------------------------
    def verify_ddp(self) -> dict[str, Any]:
        return _lab("g13_det_muon_zclip_sm103").g13_verify_ddp_deterministic(self.ddp)

    def kd(self, s_out: dict[str, Any], t_out: dict[str, Any], vs: VoidSpec) -> tuple[torch.Tensor, torch.Tensor]:
        s_pre, t_pre = s_out.get("pre_occ_logits"), t_out.get("pre_occ_logits")
        if not (isinstance(s_pre, torch.Tensor) and isinstance(t_pre, torch.Tensor) and s_pre.shape == t_pre.shape):
            s_pre = t_pre = torch.zeros_like(s_out["occ_logits"], dtype=torch.float32)   # inert: KL(0 || 0) == 0
        s_s4, t_s4 = s_out.get("pass1_mask_logits_s4"), t_out.get("pass1_mask_logits_s4")
        if not (isinstance(s_s4, torch.Tensor) and isinstance(t_s4, torch.Tensor) and s_s4.shape == t_s4.shape):
            s_s4 = t_s4 = torch.zeros_like(s_out["occ_logits"], dtype=torch.float32)
        s_aux = [a for a in (s_out.get("aux_mask_logits") or []) if isinstance(a, torch.Tensor)]
        t_aux = [a for a in (t_out.get("aux_mask_logits") or []) if isinstance(a, torch.Tensor)]
        n_aux = min(len(s_aux), len(t_aux))
        s_aux, t_aux = s_aux[:n_aux], t_aux[:n_aux]
        nums, dens = self.kd_fn(s_out["mask_logits"], t_out["mask_logits"], s_out["occ_logits"], t_out["occ_logits"],
                                s_pre, t_pre, s_s4, t_s4, s_aux, t_aux,
                                s_out["g20_feat_trunk"], t_out["feat_trunk"], s_out["g20_feat_dec"], t_out["feat_dec"],
                                self.kd_w, vs.frame_valid, vs.kd_void_px, vs.kd_w_px, vs.lane_w)
        dens_eff = g20_global_denoms(dens, floor=self.cfg.den_floor)
        self.last_dens = {"local": dens, "eff": dens_eff}
        return g20_kd_finalize(nums, dens_eff, self.kd_w)

    def forward_backward(self, frames: torch.Tensor, prompt_mask: torch.Tensor, targets: torch.Tensor, **masks: Any
                         ) -> dict[str, torch.Tensor]:
        self.opt_main.zero_grad(set_to_none=True)
        self.opt_proj.zero_grad(set_to_none=True)
        self.hook_state.reset_step()
        vs = build_void_spec(targets, **masks)
        crit_masks = {"ignore_pixel_mask": vs.ignore_px} if vs.masked else {}
        if vs.masked and vs.frame_valid is not None:
            crit_masks["valid_frame_mask"] = vs.frame_valid
        if vs.masked and vs.lane_w is not None:
            crit_masks["sample_weights"] = vs.lane_w
        t_out = self.teacher(frames, prompt_mask)
        with torch.amp.autocast("cuda", dtype=self.cfg.amp_dtype, enabled=self.dev.type == "cuda"):
            if vs.masked:
                s_out = self.ddp(frames, prompt_mask, vs.ignore_px[:, 0].reshape(prompt_mask.shape))
            else:
                s_out = self.ddp(frames, prompt_mask)
            loss_gt, _ = self.crit(
                s_out["mask_logits"], vs.targets, occ_logits=s_out.get("occ_logits"),
                aux_mask_logits=s_out.get("aux_mask_logits"), corr_aux_dict=s_out.get("corr_aux"),
                pass1_mask_logits_s4=s_out.get("pass1_mask_logits_s4"), unc_logits=s_out.get("unc_logits"),
                **({k: s_out[k] for k in ("qm_coarse_logits", "qm_coarse_logits_iter1") if isinstance(s_out.get(k), torch.Tensor)}
                   if self._crit_takes_qm else {}),
                return_metrics=False, **crit_masks)
            kd_sum, kd_terms = self.kd(s_out, t_out, vs)
            loss = float(self.cfg.w_gt) * loss_gt.float() + kd_sum
        loss.backward()
        self.zclip.clip(self.params, hook_state=self.hook_state)
        return {"loss": loss.detach(), "loss_gt": loss_gt.detach().float(), "kd_terms": kd_terms,
                "clip_scale": self.zclip.clip_scale.detach().clone()}

    def step(self, frames: torch.Tensor, prompt_mask: torch.Tensor, targets: torch.Tensor, **masks: Any) -> dict[str, torch.Tensor]:
        logs = self.forward_backward(frames, prompt_mask, targets, **masks)
        self.opt_main.step()
        self.opt_proj.step()
        return logs

    @torch.no_grad()
    def eval_student(self, frames: torch.Tensor, prompt_mask: torch.Tensor) -> dict[str, torch.Tensor]:
        """Clip-level `no_grad` eval of the student (eval mode), restoring train mode afterwards."""
        self.unit.eval()
        try:
            with torch.amp.autocast("cuda", dtype=self.cfg.amp_dtype, enabled=self.dev.type == "cuda"):
                out = self.unit(frames, prompt_mask)
            return {"mask_logits": out["mask_logits"].float(), "occ_logits": out["occ_logits"].float()}
        finally:
            self.unit.train(True)

    @torch.no_grad()
    def stream_student(self, frames: torch.Tensor, prompt_mask: torch.Tensor) -> dict[str, torch.Tensor]:
        """Causal `no_grad` K_mem-bounded streaming eval of the live student weights (`Phase7OnlineStreamer`,
        two-timescale KV bank, QM-K2 convex carry)."""
        p7 = _lab("phase7_128m_online_distill")
        self.raw_student.eval()
        try:
            st = p7.Phase7OnlineStreamer(self.raw_student, p7.Phase7StreamConfig(
                k_mem=self.k_mem, kv_policy="two_timescale", use_qm=True, use_nvsubq_fft=True, cuda_graph=False))
            with torch.amp.autocast("cuda", dtype=self.cfg.amp_dtype, enabled=self.dev.type == "cuda"):
                out = st.run_clip(frames, prompt_mask)
            st.clear()
            return {k: v.float() for k, v in out.items() if isinstance(v, torch.Tensor)}
        finally:
            self.raw_student.train(True)

    def state(self) -> dict[str, torch.Tensor]:
        """Every unit parameter + every floating / non-pointer optimizer and zclip tensor (host staging rings and
        device-pointer tables excluded: they are per-process by construction)."""
        T13d = _lab("test_g13_det_muon_zclip_sm103")
        p7 = _lab("phase7_128m_online_distill")
        return dict(T13d.collect_state(self.unit, p7._MultiOptimizer(self.opt_main, self.opt_proj), self.zclip))


# =============================================================================
# 5. Batches + leak scan
# =============================================================================


def make_batch(T: int, B: int, S: int, dev: torch.device, seed: int, *, all_void: bool = False,
               pixel_weights: bool = False) -> dict[str, Any]:
    """Procedural clip batch with every void kind: `void_255` / NaN / negative label pixels, NaN ignore entries, a
    `valid_frame_mask` with NaN, an `unknown_void_frames` list, lane or pixel weights (incl. 0 / NaN / negative).
    `all_void=True` makes every frame of every lane void (rank-1 all-void steps)."""
    g = torch.Generator(device=dev).manual_seed(int(seed))
    frames = torch.rand(B, T, 3, S, S, device=dev, generator=g)
    pm = torch.zeros(B, 1, S, S, device=dev)
    o = (seed % 5) * (S // 32)
    pm[:, :, S // 4 + o: S // 2 + o, S // 4: S // 2] = 1.0
    tg = (torch.rand(B, T, 1, S, S, device=dev, generator=g) > 0.7).float()
    ign = (torch.rand(B, T, S, S, device=dev, generator=g) > 0.995).float()
    tg[:, :, 0, :8, :8] = 255.0                                        # void_255 corner
    tg[:, 1:2, 0, 8:12, :4] = float("nan")                             # NaN label pixels
    tg[:, -1:, 0, 12:16, :4] = -1.0                                    # negative ignore labels
    ign[0, min(1, T - 1), 16:24, 16:24] = float("nan")                 # NaN ignore entries = void
    vf = torch.ones(B, T, device=dev)
    vf[0, T - 1] = 0.0
    vf[B - 1, T // 2] = float("nan")
    uvf = [[] for _ in range(B)]
    uvf[0].append(2)
    if B > 1:
        uvf[1].extend([3, T + 5])                                      # out-of-range index is ignored
    if pixel_weights:
        sw = torch.rand(B, T, S, S, device=dev, generator=g) + 0.5
        sw[:, :, 20:28, 20:28] = 0.0
        sw[0, 0, 30:34, 30:34] = float("nan")
        sw[-1, :, 40:44, 40:44] = -1.0
    else:
        sw = torch.ones(B, device=dev)
        if B > 2:
            sw[-1] = 0.5
    if all_void:
        vf = torch.zeros(B, T, device=dev)
    return {"frames": frames, "prompt_mask": pm, "targets": tg, "ignore_pixel_mask": ign, "valid_frame_mask": vf,
            "unknown_void_frames": uvf, "sample_weights": sw}


def scan_inference_tensors(roots: dict[str, Any]) -> list[str]:
    """Non-mutating scan for `is_inference()` tensors in every parameter / buffer / instance attribute (dict / list /
    tuple values, nested lab / upstream helper objects) of the given roots, every `second_opt.*` /
    `gb300_speedup_lab.*` module global, and the G18-C known caches. No sanitizing anywhere."""
    import sys

    out: list[str] = []
    seen: set[int] = set()

    def val(x: Any, path: str, depth: int = 0) -> None:
        if depth > 6:
            return
        if isinstance(x, torch.Tensor):
            if x.is_inference():
                out.append(path)
        elif isinstance(x, dict):
            for v in list(x.values()):
                val(v, path, depth + 1)
        elif isinstance(x, (list, tuple)):
            for v in x:
                val(v, path, depth + 1)

    def walk(o: Any, path: str, depth: int = 0) -> None:
        if depth > 4 or id(o) in seen:
            return
        seen.add(id(o))
        for sub in (o.modules() if isinstance(o, nn.Module) else [o]):
            if isinstance(sub, nn.Module):
                for k, p in sub._parameters.items():
                    if isinstance(p, torch.Tensor) and p.is_inference():
                        out.append(f"{path}:{type(sub).__name__}._parameters.{k}")
                for k, b in sub._buffers.items():
                    if isinstance(b, torch.Tensor) and b.is_inference():
                        out.append(f"{path}:{type(sub).__name__}._buffers.{k}")
            for k, v in list(getattr(sub, "__dict__", {}).items()):
                if k in ("_buffers", "_parameters", "_modules", "_graphs"):
                    continue                      # `_graphs`: the teacher's CUDA-graph static I/O (inference by design)
                if isinstance(v, (torch.Tensor, dict, list, tuple)):
                    val(v, f"{path}:{type(sub).__name__}.{k}")
                elif (hasattr(v, "__dict__") and not isinstance(v, (type, nn.Module))
                      and type(v).__module__.startswith(("second_opt", "gb300_speedup_lab"))):
                    walk(v, f"{path}.{k}", depth + 1)

    for name, r in roots.items():
        walk(r, name)
    for mname, mod in list(sys.modules.items()):
        if not mname.startswith(("second_opt", "gb300_speedup_lab")) or mod is None:
            continue
        for k, v in list(getattr(mod, "__dict__", {}).items()):
            if isinstance(v, (torch.Tensor, dict, list, tuple)):
                val(v, f"{mname}.{k}")
    out += [f"g18c_cache:{x}" for x in _lab("g18_inference_mode_cache_fixes").find_inference_mode_cache_leaks()]
    return sorted(set(out))


# =============================================================================
# 6. Gates
# =============================================================================


def _graph_breaks() -> int:
    from torch._dynamo.utils import counters
    return int(sum(counters["graph_break"].values()))


def run_leak_gate(a: argparse.Namespace) -> dict[str, Any]:
    """>= 20 mixed steps in ONE process, no sanitizer: teacher inference_mode fwd + student train step (every step),
    student clip-level no_grad eval every 4th step, K_mem=16 streaming no_grad eval every 8th step."""
    p7 = _lab("phase7_128m_online_distill")
    dev = torch.device("cuda", torch.cuda.current_device())
    torch._dynamo.config.cache_size_limit = max(64, torch._dynamo.config.cache_size_limit)
    res: dict[str, Any] = {"steps": int(a.steps)}
    with p7.tf32_enabled():
        br = G20LiveKDBridge(dev, img=int(a.img), teacher_ckpt=a.teacher_ckpt, student_ckpt=a.student_ckpt,
                             teacher_cuda_graph=not a.no_teacher_graph)
        res["info"] = _jsonable(br.info)
        res["verify_ddp"] = _jsonable(br.verify_ddp())
        gb0 = _graph_breaks()
        rows, crashes, evals, streams = [], [], 0, 0
        for s in range(int(a.steps)):
            T, B = (16, 2) if s % 5 == 4 else (8, 2)
            bat = make_batch(T, B, int(a.img), dev, 100 + s, pixel_weights=(s % 3 == 2))
            kw = {k: bat[k] for k in ("ignore_pixel_mask", "valid_frame_mask", "unknown_void_frames", "sample_weights")}
            try:
                lg = br.step(bat["frames"], bat["prompt_mask"], bat["targets"], **kw)
                rows.append({"step": s, "T": T, "loss": float(lg["loss"]), "clip_scale": float(lg["clip_scale"]),
                             "kd_terms": [round(float(x), 6) for x in lg["kd_terms"]]})
            except RuntimeError as e:                                  # an inference-tensor leak raises here
                crashes.append({"step": s, "err": str(e)[:300]})
            if s % 4 == 3:
                ev = br.eval_student(bat["frames"][:1, :8], bat["prompt_mask"][:1])
                evals += int(bool(torch.isfinite(ev["mask_logits"]).all()))
            if s % 8 == 7:
                so = br.stream_student(bat["frames"][:1, :8], bat["prompt_mask"][:1])
                streams += int(all(bool(torch.isfinite(v).all()) for v in so.values()))
        torch.cuda.synchronize()
        leaks = scan_inference_tensors({"teacher": br.teacher, "student_unit": br.unit, "crit": br.crit,
                                        "opt_main": br.opt_main, "opt_proj": br.opt_proj, "zclip": br.zclip})
        res.update({"rows": rows, "crashes": crashes, "evals_finite": evals, "streams_finite": streams,
                    "inference_tensor_leaks": leaks[:40], "n_leaks": len(leaks), "graph_breaks": _graph_breaks() - gb0,
                    "teacher_graph": {"captures": br.teacher.graph_captures, "replays": br.teacher.graph_replays},
                    "nonfinite_loss_steps": sum(not math.isfinite(r["loss"]) for r in rows)})
        res["pass"] = bool(not crashes and not leaks and len(rows) == int(a.steps) and res["graph_breaks"] == 0
                           and res["nonfinite_loss_steps"] == 0 and evals >= 4 and streams >= 2)
    return res


def run_ddp2node(a: argparse.Namespace) -> dict[str, Any]:
    """Live 2-node DDP at every `G20_CONFIGS` shape with rank-1 all-void steps; bitwise cross-rank parity."""
    import torch.distributed as dist

    p7 = _lab("phase7_128m_online_distill")
    g15 = _lab("g15_phase9_128m_e2e_verify")
    dist.init_process_group("nccl")
    rank, ws = dist.get_rank(), dist.get_world_size()
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
    dev = torch.device("cuda", torch.cuda.current_device())
    torch._dynamo.config.cache_size_limit = max(64, torch._dynamo.config.cache_size_limit)
    res: dict[str, Any] = {"rank": rank, "world_size": ws, "host": socket.gethostname(), "img": int(a.img)}
    with p7.tf32_enabled():
        br = G20LiveKDBridge(dev, img=int(a.img), teacher_ckpt=a.teacher_ckpt, student_ckpt=a.student_ckpt,
                             teacher_cuda_graph=not a.no_teacher_graph)
        res["info"] = _jsonable(br.info)
        res["verify_ddp"] = _jsonable(br.verify_ddp())
        gb0 = _graph_breaks()
        cfgs = []
        for T, B in G20_CONFIGS:
            n = int(a.steps)
            void_steps = {3, n - 2}                    # rank 1 holds only void frames on these steps
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats(dev)
            times, losses, dens = [], [], []
            for s in range(n):
                bat = make_batch(T, B, int(a.img), dev, 1_000_003 * (rank + 1) + 7919 * s + 31 * T + B,
                                 all_void=(rank == 1 and s in void_steps), pixel_weights=(s % 4 == 1))
                kw = {k: bat[k] for k in ("ignore_pixel_mask", "valid_frame_mask", "unknown_void_frames", "sample_weights")}
                torch.cuda.synchronize()
                e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                e0.record()
                lg = br.step(bat["frames"], bat["prompt_mask"], bat["targets"], **kw)
                e1.record()
                torch.cuda.synchronize()
                times.append(e0.elapsed_time(e1))
                losses.append(float(lg["loss"]))
                if s in void_steps:
                    loc = br.last_dens["local"].clone()
                    eff = br.last_dens["eff"].clone()
                    al = [torch.zeros_like(loc) for _ in range(ws)]
                    dist.all_gather(al, loc)
                    ae = [torch.zeros_like(eff) for _ in range(ws)]
                    dist.all_gather(ae, eff)
                    want = torch.stack(al).sum(0).clamp_min(br.cfg.den_floor) / ws
                    dens.append({"step": s, "local_per_rank": [x.tolist() for x in al], "eff": eff.tolist(),
                                 "eff_identical_across_ranks": all(torch.equal(ae[0], x) for x in ae),
                                 "eff_equals_global_floor_over_ws": bool(torch.equal(eff, want)),
                                 "rank1_local_all_zero": bool(float(al[-1].abs().sum()) == 0.0)})
            warm = times[int(a.warmup):]
            cfgs.append({"T": T, "mbs": B, "steps": n, "ms_median": round(sorted(warm)[len(warm) // 2], 2),
                         "ms_min": round(min(warm), 2), "peak_alloc_gib": round(torch.cuda.max_memory_allocated(dev) / 2 ** 30, 2),
                         "peak_reserved_gib": round(torch.cuda.max_memory_reserved(dev) / 2 ** 30, 2),
                         "loss_first_last": [round(losses[0], 5), round(losses[-1], 5)],
                         "nonfinite_loss_steps": sum(not math.isfinite(x) for x in losses), "void_step_denoms": dens})
            if rank == 0:
                print(f"[g20] T={T} mbs={B}: {cfgs[-1]['ms_median']} ms, peak {cfgs[-1]['peak_alloc_gib']} GiB", flush=True)
        res["configs"] = cfgs
        res["graph_breaks"] = _graph_breaks() - gb0
        res["teacher_graph"] = {"captures": br.teacher.graph_captures, "replays": br.teacher.graph_replays}
        res["hook_used"] = bool(br.hook_state.buckets_accumulated > 0 and not br.hook_state.fallback_required)
        st = br.state()
        res["cross_rank"] = g15.compare_across_ranks(st)
    dist.barrier()
    gathered: list[Any] = [None] * ws
    dist.all_gather_object(gathered, res)
    dist.barrier()
    dist.destroy_process_group()
    rec: dict[str, Any] = {"ranks": gathered}
    if rank == 0:
        fails = []
        for r in gathered:
            cr = r["cross_rank"]
            if not cr.get("same_tensor_set") or any(cr.get("mismatch", {"x": 1}).values()):
                fails.append((r["rank"], "cross-rank mismatch", cr.get("examples")))
            if cr.get("tensors_with_nan"):
                fails.append((r["rank"], "nan state", cr["tensors_with_nan"][:4]))
            if r["graph_breaks"]:
                fails.append((r["rank"], "graph breaks", r["graph_breaks"]))
            if not r["hook_used"]:
                fails.append((r["rank"], "det hook not used"))
            for c in r["configs"]:
                if c["nonfinite_loss_steps"]:
                    fails.append((r["rank"], "nonfinite loss", c["T"], c["mbs"]))
                for d in c["void_step_denoms"]:
                    if not (d["eff_identical_across_ranks"] and d["eff_equals_global_floor_over_ws"] and d["rank1_local_all_zero"]):
                        fails.append((r["rank"], "denominators", c["T"], c["mbs"], d["step"]))
        rec["fails"] = fails
        rec["pass"] = not fails
        write_json("ddp2node", rec, a.json)
        print("G20_2NODE " + json.dumps({"pass": rec["pass"], "fails": fails[:6],
                                         "configs": [{k: c[k] for k in ("T", "mbs", "ms_median", "peak_alloc_gib",
                                                                       "peak_reserved_gib")} for c in gathered[0]["configs"]],
                                         "mismatch": [g["cross_rank"]["mismatch"] for g in gathered]}, default=str), flush=True)
    return rec


def run_kd_region_compile(a: argparse.Namespace) -> dict[str, Any]:
    """Compile + run fwd/bwd of `g20_kd_parts` (fullgraph, the production shapes and void masks) so that its
    inductor kernels land in this process's TRITON_CACHE_DIR; records the autotuner-selected launchers."""
    g17 = _lab("g17_phase9_128m_student_verify")
    dev = torch.device("cuda", torch.cuda.current_device())
    fn = torch.compile(g20_kd_parts, fullgraph=True, dynamic=False, options=dict(KD_INDUCTOR_OPTIONS) or None)
    w = G20KDConfig().weight_vector(dev)
    out: dict[str, Any] = {"shapes": []}
    gb0 = _graph_breaks()
    for T, B in G20_CONFIGS:
        S = int(a.img)
        g = torch.Generator(device=dev).manual_seed(T * 10 + B)
        r = lambda *s: torch.randn(*s, device=dev, generator=g)  # noqa: E731
        s_t = [r(B, T, 1, S, S).requires_grad_(), r(B, T, 1).requires_grad_(), r(B, T, 1).requires_grad_(),
               r(B, T, 1, S // 4, S // 4).requires_grad_()]
        s_aux = [r(B, T, 1, S // 16, S // 16).requires_grad_() for _ in range(2)]
        s_f = [r(B, T, S // 16, S // 16, 2048).requires_grad_() for _ in range(2)]
        t_t = [r(B, T, 1, S, S), r(B, T, 1), r(B, T, 1), r(B, T, 1, S // 4, S // 4)]
        t_aux = [r(B, T, 1, S // 16, S // 16) for _ in range(2)]
        t_f = [r(B, T, S // 16, S // 16, 2048) for _ in range(2)]
        bat = make_batch(T, B, S, dev, 7, pixel_weights=False)
        vs = build_void_spec(bat["targets"], ignore_pixel_mask=bat["ignore_pixel_mask"],
                             valid_frame_mask=bat["valid_frame_mask"], unknown_void_frames=bat["unknown_void_frames"],
                             sample_weights=bat["sample_weights"])
        for pix in (False, True):
            wpx = torch.rand(B, T, S, S, device=dev, generator=g) if pix else None
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                nums, dens = fn(s_t[0], t_t[0], s_t[1], t_t[1], s_t[2], t_t[2], s_t[3], t_t[3], s_aux, t_aux,
                                s_f[0], t_f[0], s_f[1], t_f[1], w, vs.frame_valid, vs.kd_void_px, wpx, vs.lane_w)
            loss, _ = g20_kd_finalize(nums, g20_global_denoms(dens), w)
            loss.backward()
            out["shapes"].append({"T": T, "mbs": B, "pixel_weights": pix, "loss_finite": bool(torch.isfinite(loss))})
    torch.cuda.synchronize()
    out["graph_breaks"] = _graph_breaks() - gb0
    cache = Path(os.environ.get("TRITON_CACHE_DIR", ""))
    out["triton_cache_dir"] = str(cache)
    out["selected_launchers"] = g17._dump_selected_launchers(g17._selected_json(cache))
    return out


# =============================================================================
# 7. CLI helpers
# =============================================================================


def _jsonable(x: Any) -> Any:
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, (str, int, float, bool)) or x is None:
        return x
    if isinstance(x, torch.Tensor):
        return x.tolist() if x.numel() <= 16 else f"tensor{tuple(x.shape)}"
    return repr(x)[:200]


def files_sha256() -> dict[str, str]:
    here = Path(__file__).resolve().parent
    fs_ = [here / "g20_phase9_live_kd_bridge.py", here / "test_g20_phase9_live_kd_bridge.py"]
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in fs_ if p.exists()}


def write_json(key: str, rec: dict[str, Any], path: str = OUT_JSON) -> None:
    import fcntl

    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(str(p) + ".lock", "w") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        old = json.loads(p.read_text()) if p.exists() else {}
        old[key] = {**_jsonable(rec), "time": time.strftime("%Y-%m-%d %H:%M:%S"), "host": socket.gethostname(),
                    "torch": torch.__version__, "files_sha256": files_sha256()}
        p.write_text(json.dumps(old, indent=1, sort_keys=True, default=str))
        fcntl.flock(lf.fileno(), fcntl.LOCK_UN)


def run_train(a: argparse.Namespace) -> dict[str, Any]:
    """Minimal online-KD loop on procedural batches (`--teacher-ckpt` / `--student-ckpt` / `--save-student`)."""
    p7 = _lab("phase7_128m_online_distill")
    dev = torch.device("cuda", torch.cuda.current_device())
    with p7.tf32_enabled():
        br = G20LiveKDBridge(dev, img=int(a.img), teacher_ckpt=a.teacher_ckpt, student_ckpt=a.student_ckpt,
                             teacher_cuda_graph=not a.no_teacher_graph)
        losses = []
        for s in range(int(a.steps)):
            T, B = G20_CONFIGS[s % len(G20_CONFIGS)]
            bat = make_batch(T, B, int(a.img), dev, s)
            kw = {k: bat[k] for k in ("ignore_pixel_mask", "valid_frame_mask", "unknown_void_frames", "sample_weights")}
            losses.append(float(br.step(bat["frames"], bat["prompt_mask"], bat["targets"], **kw)["loss"]))
        if a.save_student and br.rank == 0:
            torch.save(student_ckpt_payload(br.raw_student), a.save_student)
    return {"losses": losses, "info": _jsonable(br.info)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--mode", default="leak", choices=["leak", "ddp2node", "kdptx", "train"])
    ap.add_argument("--img", type=int, default=512)
    ap.add_argument("--steps", type=int, default=24)
    ap.add_argument("--warmup", type=int, default=4)
    ap.add_argument("--teacher-ckpt", default=None)
    ap.add_argument("--student-ckpt", default=None)
    ap.add_argument("--save-student", default=None)
    ap.add_argument("--no-teacher-graph", action="store_true")
    ap.add_argument("--json", default=OUT_JSON)
    a = ap.parse_args()
    if a.mode == "leak":
        r = run_leak_gate(a)
        write_json("leak_gate", r, a.json)
        print("G20_LEAK " + json.dumps({k: r[k] for k in ("pass", "n_leaks", "crashes", "graph_breaks", "evals_finite",
                                                          "streams_finite", "teacher_graph")}, default=str), flush=True)
    elif a.mode == "ddp2node":
        run_ddp2node(a)
    elif a.mode == "kdptx":
        r = run_kd_region_compile(a)
        write_json("kd_region_compile", r, a.json)
        print("G20_KDPTX " + json.dumps(r, default=str), flush=True)
    else:
        print("G20_TRAIN " + json.dumps(run_train(a), default=str), flush=True)


if __name__ == "__main__":
    main()
