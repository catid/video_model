"""Pre-memory visibility head + masked DDP-global visibility loss (G20-A, cleanroom W36-P2 `vis_pre_mlp` adaptation).

- `PreMemVisHead`: per-frame `pre_occ_logits (B*K, T, 1)` from PRE-MEMORY trunk tokens (input of
  `MidTrunkDualCorrBlockV3`, before `mf_bank`) + the `t = 0` prompt prototype; RNG-isolated, zero-bias init.
- `pre_vis_occ_loss`: masked (focal) BCE, void / `t = 0` / invalid / zero-weight entries exactly 0.0, DDP-global
  clamp-before-divide denominator.
- `vis_pre_block_output` / `vis_pre_model_output_hook`: publish `out["pre_occ_logits"]` for any forward body.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from second_opt.vos.phase6_hygiene import nan_safe_zero_anchor

VIS_PRE_INIT_SEED: int = 0x620A
VIS_PRE_N_CUES: int = 8
VIS_PRE_RECOMMENDED_WEIGHT: float = 0.15


class PreMemVisHead(nn.Module):
    """Per-frame pre-memory visibility logits `(B*K, T, 1)` FP32 from trunk tokens `x (B, T, Hp, Wp, D)` + prompt."""

    def __init__(
        self,
        d_in: int,
        *,
        proj_dim: int = 64,
        hidden: int = 32,
        zero_bias: bool = True,
        init_seed: int = VIS_PRE_INIT_SEED,
    ) -> None:
        super().__init__()
        # Strictly RNG-isolated & thread-safe init: construct on `meta` (0 global CPU/CUDA RNG draws) and
        # materialize empty CPU tensors initialized strictly via a private local CPU `torch.Generator`.
        self.proj = nn.Linear(int(d_in), int(proj_dim), bias=False, device="meta").to_empty(device="cpu")
        self.fc1 = nn.Linear(VIS_PRE_N_CUES + int(proj_dim), int(hidden), device="meta").to_empty(device="cpu")
        self.fc2 = nn.Linear(int(hidden), 1, device="meta").to_empty(device="cpu")
        gen = torch.Generator(device="cpu").manual_seed(int(init_seed))
        with torch.no_grad():
            for lin in (self.proj, self.fc1, self.fc2):
                nn.init.kaiming_uniform_(lin.weight, a=math.sqrt(5.0), generator=gen)
                if lin.bias is not None:
                    if zero_bias:
                        nn.init.zeros_(lin.bias)
                    else:
                        fan_in, _ = nn.init._calculate_fan_in_and_fan_out(lin.weight)
                        bound = 1.0 / math.sqrt(fan_in) if fan_in > 0 else 0.0
                        nn.init.uniform_(lin.bias, -bound, bound, generator=gen)
        for p in (self.proj.weight, self.fc1.weight, self.fc2.weight):
            p._no_muon = True  # type: ignore[attr-defined]
        for p in (self.fc1.bias, self.fc2.bias):
            p._no_muon = True  # type: ignore[attr-defined]
            p._no_weight_decay = True  # type: ignore[attr-defined]
        self.proj_dim = int(proj_dim)

    def forward(self, x: torch.Tensor, prompt_mask: torch.Tensor) -> torch.Tensor:
        B, T, Hp, Wp, _ = x.shape
        pm = prompt_mask if prompt_mask.ndim == 4 else prompt_mask.unsqueeze(1)
        K = int(pm.shape[1])
        N = Hp * Wp
        # Isolate non-finite or compute-dtype-overflowing frames in saved forward activations so void frames
        # with NaN or extreme (e.g. finfo(fp32).max under BF16 autocast) trunk features never produce
        # `0 * NaN = NaN` in Linear/GELU/rsqrt parameter gradients, while preserving NaN outputs on any
        # valid frame (or prompt frame t=0) whose input or projection overflows.
        compute_dt = (
            torch.get_autocast_dtype(x.device.type)
            if torch.is_autocast_enabled(x.device.type)
            else self.proj.weight.dtype
        )
        x_in = x if x.dtype == compute_dt else x.to(dtype=compute_dt)
        frame_fin = torch.isfinite(x).flatten(2).all(dim=-1) & torch.isfinite(x_in).flatten(2).all(dim=-1)  # (B, T)
        x_safe = torch.where(frame_fin[:, :, None, None, None], x_in, torch.zeros_like(x_in))
        phi = self.proj(x_safe).float()  # (B, T, Hp, Wp, c); bf16 GEMM under autocast, no fp32 copy of x
        with torch.autocast(device_type=x.device.type, enabled=False):
            phi = phi.reshape(B, T, N, self.proj_dim)
            phi_fin = torch.isfinite(phi).flatten(2).all(dim=-1)  # (B, T)
            phi_safe = torch.where(phi_fin[:, :, None, None], phi, torch.zeros_like(phi))
            phi_sq = phi_safe.square().sum(dim=-1, keepdim=True)
            sq_fin = torch.isfinite(phi_sq).flatten(2).all(dim=-1)  # (B, T)
            phi_ok = frame_fin & phi_fin & sq_fin
            phi_clean = torch.where(phi_ok[:, :, None, None], phi_safe, torch.zeros_like(phi_safe))
            # Zero-norm masking + bounded rsqrt floor (`1e-4` -> rsqrt <= 100, product <= 1e4 < FP16 max 65504)
            # prevents zero prompt-frame features from blowing up backward gradients at the FP16 proj boundary!
            phi_nsq = phi_clean.square().sum(dim=-1, keepdim=True)
            phi_has = phi_nsq > 1e-8
            phi_denom = torch.where(phi_has, phi_nsq.clamp_min(1e-4), torch.ones_like(phi_nsq))
            phi_n = torch.where(phi_has, phi_clean * torch.rsqrt(phi_denom), torch.zeros_like(phi_clean))
            m = F.adaptive_avg_pool2d(
                torch.nan_to_num(pm.float(), nan=0.0, posinf=1.0, neginf=0.0)
                .clamp(0.0, 1.0)
                .reshape(B * K, 1, pm.shape[-2], pm.shape[-1]),
                (Hp, Wp),
            ).reshape(B, K, N)
            mm = torch.cat([m, 1.0 - m], dim=1)  # (B, 2K, N) fg | bg weights
            protos = torch.bmm(mm, phi_n[:, 0]) / mm.sum(dim=-1, keepdim=True).clamp_min(1e-6)
            pr_nsq = protos.square().sum(dim=-1, keepdim=True)
            pr_has = pr_nsq > 1e-8
            pr_denom = torch.where(pr_has, pr_nsq.clamp_min(1e-4), torch.ones_like(pr_nsq))
            protos = torch.where(pr_has, protos * torch.rsqrt(pr_denom), torch.zeros_like(protos))
            s = torch.einsum("btnc,bjc->bjtn", phi_n, protos)  # (B, 2K, T, N) cosines
            s_fg, s_bg = s[:, :K], s[:, K:]
            marg = s_fg - s_bg
            area = m.sum(dim=-1)  # (B, K) prompt tokens
            cues = torch.stack(
                [
                    s_fg.amax(dim=-1),
                    0.05 * torch.logsumexp(s_fg * 20.0, dim=-1) - 0.05 * math.log(float(N)),  # smooth max
                    s_fg.mean(dim=-1),
                    marg.amax(dim=-1),
                    torch.sigmoid(10.0 * marg).mean(dim=-1),
                    marg.mean(dim=-1),
                    (torch.log1p(area) / math.log1p(float(N))).unsqueeze(-1).expand(B, K, T),
                    s_bg.amax(dim=-1),
                ],
                dim=-1,
            )  # (B, K, T, 8)
            pooled = phi_n.mean(dim=2)  # (B, T, c)
            w1 = self.fc1.weight.float()
            h = (
                F.linear(cues, w1[:, :VIS_PRE_N_CUES], self.fc1.bias.float())
                + F.linear(pooled, w1[:, VIS_PRE_N_CUES:]).unsqueeze(1)
            )  # pooled part once per (B, T)
            h_fin = torch.isfinite(h).all(dim=-1)  # (B, K, T)
            h_safe = torch.where(h_fin.unsqueeze(-1), h, torch.zeros_like(h))
            logit = F.linear(F.gelu(h_safe), self.fc2.weight.float(), self.fc2.bias.float())  # (B, K, T, 1)
            out_ok = (phi_ok & phi_ok[:, :1]).unsqueeze(1).expand(B, K, T) & h_fin & torch.isfinite(logit).squeeze(-1)
            logit = torch.where(out_ok.unsqueeze(-1), logit, torch.full_like(logit, float("nan")))
        return logit.reshape(B * K, T, 1)


def pre_vis_prob(pre_occ_logits: torch.Tensor) -> torch.Tensor:
    """`sigmoid(pre_occ_logits)` with the prompt frame `t = 0` pinned to 1.0 (never suppressed)."""
    p = torch.sigmoid(pre_occ_logits.float())
    t0 = torch.zeros_like(p, dtype=torch.bool)
    t0[:, :1] = True
    return torch.where(t0, torch.ones_like(p), p)


def unknown_void_to_flags(unknown_void_frames: Any, B: int, T: int, device: torch.device) -> torch.Tensor | None:
    """Normalise `unknown_void_frames` to `(B, T)` flags. Accepts per-sample frame-index lists
    (`Sequence[Sequence[int]]`; out-of-range indices are ignored) or a bool / float `(B, T)` flag tensor
    (> 0.5 or non-finite = void). Integer tensors are ambiguous (indices vs flags) and rejected."""
    if unknown_void_frames is None:
        return None
    if isinstance(unknown_void_frames, torch.Tensor):
        if not (unknown_void_frames.dtype == torch.bool or unknown_void_frames.is_floating_point()):
            raise TypeError(
                "unknown_void_frames: integer tensors are ambiguous; pass per-sample frame-index lists "
                "or a bool / float (B, T) flag tensor"
            )
        return unknown_void_frames
    flags = torch.zeros((B, T), dtype=torch.bool)
    if len(unknown_void_frames) != B:
        raise ValueError(
            f"unknown_void_frames: expected {B} per-sample index lists, got {len(unknown_void_frames)}"
        )
    for b, idxs in enumerate(unknown_void_frames):
        for t in idxs:
            t_i = int(t)
            if 0 <= t_i < T:
                flags[b, t_i] = True
    return flags.to(device)


def _bt_mask(v: torch.Tensor | None, shape: tuple[int, int], device: torch.device) -> torch.Tensor:
    if v is None:
        return torch.ones(shape, dtype=torch.bool, device=device)
    f = v.to(device=device, dtype=torch.float32).reshape(shape)
    return torch.isfinite(f) & (f > 0.5)


def build_vis_targets(
    target_masks: torch.Tensor,
    *,
    valid_frame_mask: torch.Tensor | None = None,
    ignore_pixel_mask: torch.Tensor | None = None,
    sample_weights: torch.Tensor | None = None,
    unknown_void_frames: torch.Tensor | None = None,
    valid_objects: torch.Tensor | None = None,
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """`(y, w)` both `(B*K, T)` in `dtype` (FP32 default; FP64 when logits are FP64): `y` = GT visibility, `w` =
    supervision weight (0.0 on every void entry).

    Void: `t = 0`; invalid / non-finite `valid_frame_mask`; `unknown_void_frames`; frames with no visible GT and at
    least one void pixel (ignore mask or non-finite / out-of-range target: the object may hide there); zero / negative
    / non-finite sample weights; invalid objects."""
    tm = target_masks
    if tm.ndim == 4:  # (B, T, H, W)
        tm = tm.unsqueeze(2)
    B, T, K = int(tm.shape[0]), int(tm.shape[1]), int(tm.shape[2])
    dev = tm.device
    tf = tm.float()
    pix_ok = (tf >= -0.5) & (tf <= 1.5)  # NaN compares False -> void; +-Inf out of range -> void
    if ignore_pixel_mask is not None:
        ig = ignore_pixel_mask.float()
        ig = ig if ig.ndim == 5 else ig.unsqueeze(2)
        pix_ok = pix_ok & (ig <= 0.5)  # NaN ignore entry -> void
    vis = (pix_ok & (tf > 0.5)).flatten(3).any(dim=-1)  # (B, T, K)
    ok = vis | pix_ok.flatten(3).all(dim=-1)  # void-unknown frame: no visible GT AND some void pixel
    ok = ok & _bt_mask(valid_frame_mask, (B, T), dev).unsqueeze(-1)
    unknown_void_frames = unknown_void_to_flags(unknown_void_frames, B, T, dev)
    if unknown_void_frames is not None:
        uv = unknown_void_frames.to(device=dev, dtype=torch.float32).reshape(B, T)
        ok = ok & ~((~torch.isfinite(uv)) | (uv > 0.5)).unsqueeze(-1)
    not_t0 = torch.ones((B, T, K), dtype=torch.bool, device=dev)
    not_t0[:, 0] = False
    ok = ok & not_t0
    if valid_objects is not None:
        ok = ok & _bt_mask(valid_objects, (B, K), dev).unsqueeze(1)
    w = ok.to(dtype)
    if sample_weights is not None:
        sw = sample_weights.to(device=dev, dtype=dtype)
        sw = torch.where(torch.isfinite(sw) & (sw > 0.0), sw, torch.zeros_like(sw))
        sw = sw.reshape(B, 1, 1) if sw.numel() == B else sw.reshape(B, K).unsqueeze(1)
        w = w * sw
    y = vis.to(dtype)
    return y.permute(0, 2, 1).reshape(B * K, T), w.permute(0, 2, 1).reshape(B * K, T)


def _vis_loss_parts(
    pre_occ_logits: torch.Tensor,
    target_masks: torch.Tensor,
    valid_frame_mask: torch.Tensor | None,
    ignore_pixel_mask: torch.Tensor | None,
    sample_weights: torch.Tensor | None,
    unknown_void_frames: torch.Tensor | None,
    valid_objects: torch.Tensor | None,
    focal_gamma: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Local `(num, den, n_valid)`: no collectives (compile-friendly). Accumulates in FP64 so large/tiny FP32 sample_weights never overflow or underflow `num/den`."""
    acc = torch.float64
    y, w = build_vis_targets(
        target_masks,
        valid_frame_mask=valid_frame_mask,
        ignore_pixel_mask=ignore_pixel_mask,
        sample_weights=sample_weights,
        unknown_void_frames=unknown_void_frames,
        valid_objects=valid_objects,
        dtype=acc,
    )
    z_all = pre_occ_logits.to(acc).reshape(y.shape)
    valid = w > 0.0
    z = torch.where(valid, z_all, torch.zeros_like(z_all))  # void logits never enter (finite z, exact-0 grad)
    if focal_gamma > 0.0:  # focal modulation is differentiated (standard focal BCE)
        ell = (
            F.binary_cross_entropy_with_logits(z, y, reduction="none")
            * torch.exp(-float(focal_gamma) * F.softplus((2.0 * y - 1.0) * z))
        )
        num = (ell * w).sum()  # void: finite ell * 0
    else:
        num = F.binary_cross_entropy_with_logits(z, y, weight=w, reduction="sum")  # w == 0 on void, z finite there
    return num, w.sum(), valid.sum()


_COMPILED_PARTS: list[Any] = []


def _compiled_vis_loss_parts() -> Any:
    if not _COMPILED_PARTS:
        _COMPILED_PARTS.append(torch.compile(_vis_loss_parts, fullgraph=True, dynamic=False))
    return _COMPILED_PARTS[0]


def pre_vis_occ_loss(
    pre_occ_logits: torch.Tensor,
    target_masks: torch.Tensor,
    *,
    valid_frame_mask: torch.Tensor | None = None,
    ignore_pixel_mask: torch.Tensor | None = None,
    sample_weights: torch.Tensor | None = None,
    unknown_void_frames: torch.Tensor | None = None,
    valid_objects: torch.Tensor | None = None,
    focal_gamma: float = 0.0,
    world_size: int | None = None,
    den_global: torch.Tensor | None = None,
    den_floor: float = 1e-6,
    compiled: bool = False,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Masked (focal) BCE on pre-memory visibility with a DDP-global clamp-before-divide denominator.

    `loss = num_local / (max(D_global, den_floor) / ws)` (floor 1e-6: loss independent of sample-weight scale),
    `D_global = all_reduce(sum w)` (detached; only in grad mode with an initialised process group and `ws > 1`).
    Overrides: `den_global` (+ `world_size`) replace the collective; `world_size=1` alone disables it. Void entries
    are removed with `torch.where` before the loss, so they contribute exactly 0.0 to value and grad even with NaN/Inf
    logits or targets. `compiled=True` runs local parts as one fullgraph Inductor graph (collective + divide stay
    eager outside it)."""
    tm = target_masks if target_masks.ndim == 5 else target_masks.unsqueeze(2)
    unknown_void_frames = unknown_void_to_flags(
        unknown_void_frames,
        int(tm.shape[0]),
        int(tm.shape[1]),
        target_masks.device,
    )
    fn = _compiled_vis_loss_parts() if compiled else _vis_loss_parts
    num, den, n_valid = fn(
        pre_occ_logits,
        target_masks,
        valid_frame_mask,
        ignore_pixel_mask,
        sample_weights,
        unknown_void_frames,
        valid_objects,
        float(focal_gamma),
    )
    if den_global is not None:
        dg = den_global.to(device=den.device, dtype=den.dtype).detach()
        ws = int(world_size or 1)
    elif world_size is not None:
        if int(world_size) != 1:
            raise ValueError(
                "pre_vis_occ_loss: world_size > 1 needs den_global (or an initialised process group)"
            )
        dg, ws = den.detach(), 1
    elif torch.is_grad_enabled() and dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
        ws = dist.get_world_size()
        dg = den.detach().clone()
        dist.all_reduce(dg)
    else:
        dg, ws = den.detach(), 1
    den_eff = dg.clamp_min(float(den_floor)) / float(ws)
    out_dt = torch.float64 if pre_occ_logits.dtype == torch.float64 else torch.float32
    loss = (num / den_eff).to(dtype=out_dt)
    return loss, {"num": num.detach(), "den": den.detach(), "den_eff": den_eff, "n_valid": n_valid}


def vis_pre_block_output(
    block: nn.Module,
    x: torch.Tensor,
    prompt_mask: torch.Tensor,
    out: dict[str, Any],
) -> dict[str, Any]:
    """Run `block.vis_pre_head` on the block's PRE-MEMORY input and publish `pre_occ_logits` (dict + `_pre_occ_last`)."""
    head = getattr(block, "vis_pre_head", None)
    if head is not None:
        pre = head(x, prompt_mask)
        out["pre_occ_logits"] = pre
        block._pre_occ_last = pre
    return out


def vis_pre_model_output_hook(model: nn.Module, args: Any, out: Any) -> Any:
    """Model forward hook: copy the mid block's `pre_occ_logits` into the model output dict (any forward body)."""
    blk = getattr(model, "mid_corr_block", None)
    orig = getattr(blk, "_orig_mod", blk) if blk is not None else None
    pre = getattr(orig, "_pre_occ_last", None) if orig is not None else None
    if pre is None and blk is not None and blk is not orig:
        pre = getattr(blk, "_pre_occ_last", None)
    if isinstance(out, dict) and pre is not None:
        out["pre_occ_logits"] = pre
        if orig is not None:
            orig._pre_occ_last = None
        if blk is not None and blk is not orig:
            blk._pre_occ_last = None
    return out


__all__ = [
    "VIS_PRE_INIT_SEED",
    "VIS_PRE_N_CUES",
    "VIS_PRE_RECOMMENDED_WEIGHT",
    "PreMemVisHead",
    "pre_vis_prob",
    "unknown_void_to_flags",
    "build_vis_targets",
    "pre_vis_occ_loss",
    "nan_safe_zero_anchor",
    "vis_pre_block_output",
    "vis_pre_model_output_hook",
]
