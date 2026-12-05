"""G20-A: Pre-Memory Visibility Head for H4-K4 -- cleanroom adaptation of the `home_cluster` W36-P2 `vis_pre_mlp`.

`PreMemVisHead` predicts per-frame object visibility `pre_occ_logits` `(B*K, T, 1)` (same layout as `occ_logits`) from
PRE-MEMORY trunk features: the input `x` of `MidTrunkDualCorrBlockV3` (before `self.mf_bank` reads / writes its memory)
plus the GT-pinned `t = 0` prompt. W36-P2 builds its presence MLP on anchor-verified prompt cues; here the anchor is a
prompt prototype: per frame, the cosine maps between projected trunk tokens and the prompt-region / background
prototypes of frame 0 give 8 FP32 cues (max / smooth-max / mean fg similarity, fg-bg margin max / soft-fraction / mean,
prompt-area prior, max bg similarity), plus the frame's pooled projection -> 2-layer MLP (kernel-lean: 2 batched
matmuls for prototypes + cosines, fused reductions). Strictly
per-frame (frame t + prompt only: 0 temporal mixing inside the head), zero-bias init (`vis_pre_zero_bias`), RNG-isolated
init (the global RNG stream is untouched, so enabling the head never perturbs any other parameter's init), all weights
tagged `_no_muon` (aux AdamW bucket) and biases `_no_weight_decay`.

`pre_vis_occ_loss`: opt-in BCE / varifocal-style focal BCE (`vis_pre_occ_weight`, default 0.0 = off, recommended 0.15)
on GT visibility, with `t = 0` (prompt), invalid frames, `unknown_void_frames`, void-unknown frames (no visible GT and
some void pixel) and zero / non-finite sample weights strictly masked (`torch.where` -> exactly 0.0 grad, NaN-safe), and a
DDP-global clamp-before-divide denominator `max(D_global, 1) / world_size` (G17-B / G18-B discipline: DDP grad averaging
then equals the single-rank concat, also for an all-void rank).

Patch (`g20_pre_mem_vis_head.patch`) ships the `G20-CORE` section byte-identically as `second_opt/vos/pre_mem_vis.py`
and wires `VOSModelConfig.vis_pre_head`, `MidTrunkDualCorrBlockV3` and `CorrHyena4DV3` (model forward hook, so it also
works under the lab's G1-patched forward), plus `train_vos --vis-pre-head / --vis-pre-occ-weight / --vis-pre-focal-gamma`
(loss, or an exact-zero anchor when the head is on with weight 0 so `DDP(static_graph=True)` stays consistent).

Drop-in (this module, unmodified upstream): `install_g20_pre_mem_vis_head(model)` attaches the head to a built model
(per-model refcount, transactional, reversible; install BEFORE building the optimizer so the head params are partitioned
into the aux AdamW groups), `G19PreOccTau` + `attach_g19_pre_occ_gate` route G19-A `P1_gated` writes through
`sigmoid(pre_occ_logits) >= tau_occ` without editing `g19_counterfactual_oracle_probe.py`.
"""

from __future__ import annotations

# ==== G20-CORE-BEGIN ====
import math
from typing import Any

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

VIS_PRE_INIT_SEED: int = 0x620A
VIS_PRE_N_CUES: int = 8
VIS_PRE_RECOMMENDED_WEIGHT: float = 0.15


class PreMemVisHead(nn.Module):
    """Per-frame pre-memory visibility logits `(B*K, T, 1)` FP32 from trunk tokens `x (B, T, Hp, Wp, D)` + prompt."""

    def __init__(self, d_in: int, *, proj_dim: int = 64, hidden: int = 32, zero_bias: bool = True,
                 init_seed: int = VIS_PRE_INIT_SEED) -> None:
        super().__init__()
        with torch.random.fork_rng(devices=[]):          # RNG-isolated init: global stream untouched
            torch.manual_seed(int(init_seed))
            self.proj = nn.Linear(int(d_in), int(proj_dim), bias=False, device="cpu")
            self.fc1 = nn.Linear(VIS_PRE_N_CUES + int(proj_dim), int(hidden), device="cpu")
            self.fc2 = nn.Linear(int(hidden), 1, device="cpu")
        if zero_bias:
            nn.init.zeros_(self.fc1.bias)
            nn.init.zeros_(self.fc2.bias)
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
        phi = self.proj(x).float()                     # (B, T, Hp, Wp, c); bf16 GEMM under autocast, no fp32 copy of x
        with torch.autocast(device_type=x.device.type, enabled=False):
            phi = phi.reshape(B, T, N, self.proj_dim)
            phi_n = phi * torch.rsqrt(phi.square().sum(dim=-1, keepdim=True).clamp_min(1e-12))
            m = F.adaptive_avg_pool2d(
                torch.nan_to_num(pm.float(), nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
                .reshape(B * K, 1, pm.shape[-2], pm.shape[-1]), (Hp, Wp)).reshape(B, K, N)
            mm = torch.cat([m, 1.0 - m], dim=1)                                      # (B, 2K, N) fg | bg weights
            protos = torch.bmm(mm, phi_n[:, 0]) / mm.sum(dim=-1, keepdim=True).clamp_min(1e-6)
            protos = protos * torch.rsqrt(protos.square().sum(dim=-1, keepdim=True).clamp_min(1e-12))
            s = torch.einsum("btnc,bjc->bjtn", phi_n, protos)                        # (B, 2K, T, N) cosines
            s_fg, s_bg = s[:, :K], s[:, K:]
            marg = s_fg - s_bg
            area = m.sum(dim=-1)                                                     # (B, K) prompt tokens
            cues = torch.stack([
                s_fg.amax(dim=-1),
                0.05 * torch.logsumexp(s_fg * 20.0, dim=-1) - 0.05 * math.log(float(N)),   # smooth max (top-k-like)
                s_fg.mean(dim=-1),
                marg.amax(dim=-1),
                torch.sigmoid(10.0 * marg).mean(dim=-1),
                marg.mean(dim=-1),
                (torch.log1p(area) / math.log1p(float(N))).unsqueeze(-1).expand(B, K, T),
                s_bg.amax(dim=-1),
            ], dim=-1)                                                               # (B, K, T, 8)
            pooled = phi_n.mean(dim=2)                                               # (B, T, c)
            w1 = self.fc1.weight.float()
            h = (F.linear(cues, w1[:, :VIS_PRE_N_CUES], self.fc1.bias.float())
                 + F.linear(pooled, w1[:, VIS_PRE_N_CUES:]).unsqueeze(1))           # pooled part once per (B, T)
            logit = F.linear(F.gelu(h), self.fc2.weight.float(), self.fc2.bias.float())   # (B, K, T, 1)
        return logit.reshape(B * K, T, 1)


def pre_vis_prob(pre_occ_logits: torch.Tensor) -> torch.Tensor:
    """`sigmoid(pre_occ_logits)` with the prompt frame `t = 0` pinned to 1.0 (never suppressed)."""
    p = torch.sigmoid(pre_occ_logits.float())
    t0 = torch.zeros_like(p, dtype=torch.bool)
    t0[:, :1] = True
    return torch.where(t0, torch.ones_like(p), p)


def unknown_void_to_flags(unknown_void_frames: Any, B: int, T: int, device: torch.device) -> torch.Tensor | None:
    """Normalise `unknown_void_frames` to `(B, T)` flags. Accepts the lab's per-sample frame-index lists
    (`Sequence[Sequence[int]]`, as in G11 Phase-6 / G20-B1; out-of-range indices are ignored) or a bool / float
    `(B, T)` flag tensor (> 0.5 or non-finite = void). Integer tensors are ambiguous (indices vs flags) and rejected."""
    if unknown_void_frames is None:
        return None
    if isinstance(unknown_void_frames, torch.Tensor):
        if not (unknown_void_frames.dtype == torch.bool or unknown_void_frames.is_floating_point()):
            raise TypeError("unknown_void_frames: integer tensors are ambiguous; pass per-sample frame-index lists "
                            "or a bool / float (B, T) flag tensor")
        return unknown_void_frames
    flags = torch.zeros((B, T), dtype=torch.bool)
    if len(unknown_void_frames) != B:
        raise ValueError(f"unknown_void_frames: expected {B} per-sample index lists, got {len(unknown_void_frames)}")
    for b, idxs in enumerate(unknown_void_frames):
        for t in idxs:
            t = int(t)
            if 0 <= t < T:
                flags[b, t] = True
    return flags.to(device)


def _bt_mask(v: torch.Tensor | None, shape: tuple[int, int], device: torch.device) -> torch.Tensor:
    if v is None:
        return torch.ones(shape, dtype=torch.bool, device=device)
    f = v.to(device=device, dtype=torch.float32).reshape(shape)
    return torch.isfinite(f) & (f > 0.5)


def build_vis_targets(target_masks: torch.Tensor, *, valid_frame_mask: torch.Tensor | None = None,
                      ignore_pixel_mask: torch.Tensor | None = None, sample_weights: torch.Tensor | None = None,
                      unknown_void_frames: torch.Tensor | None = None, valid_objects: torch.Tensor | None = None,
                      dtype: torch.dtype = torch.float32) -> tuple[torch.Tensor, torch.Tensor]:
    """(y, w) both `(B*K, T)` in `dtype` (FP32 default; FP64 when the logits are FP64): `y` = GT visibility, `w` =
    supervision weight (0.0 on every void entry).

    Void: `t = 0`; invalid / non-finite `valid_frame_mask`; `unknown_void_frames`; frames with no visible GT and at least
    one void pixel (ignore mask or non-finite / out-of-range target: the object may hide there); zero / negative /
    non-finite sample weights; invalid objects."""
    tm = target_masks
    if tm.ndim == 4:                                   # (B, T, H, W)
        tm = tm.unsqueeze(2)
    B, T, K = int(tm.shape[0]), int(tm.shape[1]), int(tm.shape[2])
    dev = tm.device
    tf = tm.float()
    pix_ok = (tf >= -0.5) & (tf <= 1.5)                # NaN compares False -> void; +-Inf out of range -> void
    if ignore_pixel_mask is not None:
        ig = ignore_pixel_mask.float()
        ig = ig if ig.ndim == 5 else ig.unsqueeze(2)
        pix_ok = pix_ok & (ig <= 0.5)                  # NaN ignore entry -> void
    vis = (pix_ok & (tf > 0.5)).flatten(3).any(dim=-1)                  # (B, T, K)
    ok = vis | pix_ok.flatten(3).all(dim=-1)           # void-unknown frame: no visible GT AND some void pixel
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


def _vis_loss_parts(pre_occ_logits: torch.Tensor, target_masks: torch.Tensor,
                    valid_frame_mask: torch.Tensor | None, ignore_pixel_mask: torch.Tensor | None,
                    sample_weights: torch.Tensor | None, unknown_void_frames: torch.Tensor | None,
                    valid_objects: torch.Tensor | None, focal_gamma: float,
                    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Local (num, den, n_valid): no collectives (compile-friendly). Accumulates in FP32, or FP64 for FP64 logits."""
    acc = torch.float64 if pre_occ_logits.dtype == torch.float64 else torch.float32
    y, w = build_vis_targets(target_masks, valid_frame_mask=valid_frame_mask, ignore_pixel_mask=ignore_pixel_mask,
                             sample_weights=sample_weights, unknown_void_frames=unknown_void_frames,
                             valid_objects=valid_objects, dtype=acc)
    z_all = pre_occ_logits.to(acc).reshape(y.shape)
    valid = w > 0.0
    z = torch.where(valid, z_all, torch.zeros_like(z_all))   # void logits never enter (finite z, exact-0 grad)
    if focal_gamma > 0.0:                              # focal modulation is differentiated (standard focal BCE)
        p = torch.sigmoid(z)
        pt = torch.where(y > 0.5, p, 1.0 - p)
        ell = F.binary_cross_entropy_with_logits(z, y, reduction="none") * (1.0 - pt).clamp_min(0.0).pow(float(focal_gamma))
        num = (ell * w).sum()                          # void: finite ell * 0
    else:
        num = F.binary_cross_entropy_with_logits(z, y, weight=w, reduction="sum")   # w == 0 on void, z finite there
    return num, w.sum(), valid.sum()


_COMPILED_PARTS: list[Any] = []


def _compiled_vis_loss_parts() -> Any:
    if not _COMPILED_PARTS:
        _COMPILED_PARTS.append(torch.compile(_vis_loss_parts, fullgraph=True, dynamic=False))
    return _COMPILED_PARTS[0]


def pre_vis_occ_loss(pre_occ_logits: torch.Tensor, target_masks: torch.Tensor, *,
                     valid_frame_mask: torch.Tensor | None = None, ignore_pixel_mask: torch.Tensor | None = None,
                     sample_weights: torch.Tensor | None = None, unknown_void_frames: torch.Tensor | None = None,
                     valid_objects: torch.Tensor | None = None, focal_gamma: float = 0.0,
                     world_size: int | None = None, den_global: torch.Tensor | None = None,
                     den_floor: float = 1e-6, compiled: bool = False) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Masked (focal) BCE on pre-memory visibility with a DDP-global clamp-before-divide denominator.

    `loss = num_local / (max(D_global, den_floor) / ws)` (floor 1e-6: loss independent of the sample-weight scale), `D_global = all_reduce(sum w)` (detached; only in grad mode with
    an initialised process group and ws > 1). Overrides: `den_global` (+ `world_size`) replace the collective;
    `world_size=1` alone disables it (local == global). Void entries are removed with `torch.where` before the loss, so
    they contribute exactly 0.0 to value and grad even with NaN / Inf logits or targets. `compiled=True` runs the local
    parts as one fullgraph Inductor graph (the collective + divide stay eager outside it)."""
    tm = target_masks if target_masks.ndim == 5 else target_masks.unsqueeze(2)
    unknown_void_frames = unknown_void_to_flags(unknown_void_frames, int(tm.shape[0]), int(tm.shape[1]),
                                                target_masks.device)       # index lists -> flags, eagerly
    fn = _compiled_vis_loss_parts() if compiled else _vis_loss_parts
    num, den, n_valid = fn(pre_occ_logits, target_masks, valid_frame_mask, ignore_pixel_mask, sample_weights,
                           unknown_void_frames, valid_objects, float(focal_gamma))
    if den_global is not None:
        dg = den_global.to(device=den.device, dtype=den.dtype).detach()
        ws = int(world_size or 1)
    elif world_size is not None:
        if int(world_size) != 1:
            raise ValueError("pre_vis_occ_loss: world_size > 1 needs den_global (or an initialised process group)")
        dg, ws = den.detach(), 1
    elif torch.is_grad_enabled() and dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
        ws = dist.get_world_size()
        dg = den.detach().clone()
        dist.all_reduce(dg)
    else:
        dg, ws = den.detach(), 1
    den_eff = dg.clamp_min(float(den_floor)) / float(ws)
    loss = num / den_eff
    return loss, {"num": num.detach(), "den": den.detach(), "den_eff": den_eff, "n_valid": n_valid}


def nan_safe_zero_anchor(t: torch.Tensor) -> torch.Tensor:
    """Exact `+-0.0` scalar keeping `t`'s producers in the graph with exactly-zero grads (NaN / Inf safe)."""
    if t.numel() == 0:
        x = t.sum()
    elif t.ndim == 0:
        x = t
    else:
        x = t[(0,) * t.ndim]
    return torch.nan_to_num(x.float(), nan=0.0, posinf=0.0, neginf=0.0) * 0.0


def vis_pre_block_output(block: nn.Module, x: torch.Tensor, prompt_mask: torch.Tensor,
                         out: dict[str, Any]) -> dict[str, Any]:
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
    pre = getattr(blk, "_pre_occ_last", None) if blk is not None else None
    if isinstance(out, dict) and pre is not None:
        out["pre_occ_logits"] = pre
        blk._pre_occ_last = None
    return out
# ==== G20-CORE-END ====


# =================================================================================================== drop-in
import functools  # noqa: E402
import inspect  # noqa: E402
import threading  # noqa: E402
import weakref  # noqa: E402
from dataclasses import dataclass, field  # noqa: E402

__all__ = [
    "PreMemVisHead",
    "pre_vis_prob",
    "build_vis_targets",
    "pre_vis_occ_loss",
    "nan_safe_zero_anchor",
    "vis_pre_block_output",
    "vis_pre_model_output_hook",
    "VIS_PRE_RECOMMENDED_WEIGHT",
    "G20Handle",
    "install_g20_pre_mem_vis_head",
    "uninstall_g20_pre_mem_vis_head",
    "g20_head_params",
    "G19PreOccTau",
    "attach_g19_pre_occ_gate",
    "upstream_g20_patch_applied",
]

_LOCK = threading.RLock()
_REG_KEY = "_g20_vis_pre_reg"


def upstream_g20_patch_applied() -> bool:
    try:
        import importlib

        importlib.import_module("second_opt.vos.pre_mem_vis")
        return True
    except ImportError:
        return False


def _unwrap(model: nn.Module) -> nn.Module:
    m = getattr(model, "module", model)                 # DDP
    return getattr(m, "_orig_mod", m)                   # torch.compile


@dataclass
class G20Handle:
    model_ref: Any
    report: dict[str, Any] = field(default_factory=dict)
    _live: bool = True

    def uninstall(self) -> None:
        if self._live:
            self._live = False
            m = self.model_ref()
            if m is not None:
                uninstall_g20_pre_mem_vis_head(m)


def g20_head_params(model: nn.Module) -> list[nn.Parameter]:
    blk = getattr(_unwrap(model), "mid_corr_block", None)
    head = getattr(blk, "vis_pre_head", None) if blk is not None else None
    return list(head.parameters()) if head is not None else []


def install_g20_pre_mem_vis_head(model: nn.Module, *, proj_dim: int = 64, hidden: int = 32,
                                 zero_bias: bool = True) -> G20Handle:
    """Attach the pre-memory visibility head to a built H4-K4 model (per-model refcount; transactional).

    Registers `model.mid_corr_block.vis_pre_head`, wraps the block instance's `forward` (Dynamo-traceable: the head runs
    inside the compiled region, 0 graph breaks) and adds a model forward hook publishing `out["pre_occ_logits"]`.
    On a G20-patched upstream with `vis_pre_head=True` the native head is used and nothing is patched."""
    if isinstance(model, nn.parallel.DistributedDataParallel):
        raise ValueError("install_g20_pre_mem_vis_head: install on the raw model BEFORE wrapping it in DDP (and before "
                         "building the optimizer); params added after DDP construction never sync")
    m = _unwrap(model)
    with _LOCK:
        reg = m.__dict__.get(_REG_KEY)
        if reg is not None:
            reg["refs"] += 1
            return G20Handle(weakref.ref(m), dict(reg["report"]))
        blk = getattr(m, "mid_corr_block", None)
        if blk is None:
            raise ValueError("install_g20_pre_mem_vis_head: model has no mid_corr_block (H4-K4 CorrHyena4DV3 needed)")
        native = getattr(blk, "vis_pre_head", None) is not None and "forward" not in blk.__dict__
        if native:
            reg = {"refs": 1, "native": True, "report": {"native": True}}
            m.__dict__[_REG_KEY] = reg
            return G20Handle(weakref.ref(m), dict(reg["report"]))
        d_in = int(blk.mid_q_norm.weight.shape[-1]) if hasattr(blk, "mid_q_norm") else int(blk.d_in)
        ref = next(blk.parameters())
        done: list[str] = []
        try:
            head = PreMemVisHead(d_in, proj_dim=proj_dim, hidden=hidden, zero_bias=zero_bias).to(ref.device)
            had_none_attr = "vis_pre_head" in blk.__dict__
            setattr(blk, "vis_pre_head", head)        # Module.__setattr__ also drops a patched `None` placeholder
            done.append("head")
            # G20-patched upstream (head off): its forward already calls `vis_pre_block_output` -> no wrapper
            try:
                native_wiring = "vis_pre_block_output" in inspect.getsource(type(blk).forward)
            except (OSError, TypeError):
                native_wiring = False
            if not native_wiring:
                orig_forward = blk.forward

                @functools.wraps(orig_forward)
                def g20_block_forward(x: torch.Tensor, prompt_mask: torch.Tensor, *a: Any, **k: Any) -> dict[str, Any]:
                    return vis_pre_block_output(blk, x, prompt_mask, orig_forward(x, prompt_mask, *a, **k))

                blk.forward = g20_block_forward
                done.append("forward")
            has_hook = any(h is vis_pre_model_output_hook for h in m._forward_hooks.values())
            hook = None if has_hook else m.register_forward_hook(vis_pre_model_output_hook)
            done.append("hook")
        except BaseException:
            if "forward" in done:
                del blk.forward
            if "head" in done:
                del blk._modules["vis_pre_head"]
                if had_none_attr:
                    blk.vis_pre_head = None
            raise
        reg = {"refs": 1, "native": False, "hook": hook, "had_none_attr": had_none_attr, "report": {
            "native": False, "native_wiring": native_wiring, "d_in": d_in, "proj_dim": proj_dim, "hidden": hidden,
            "n_params": sum(p.numel() for p in head.parameters())}}
        m.__dict__[_REG_KEY] = reg
        return G20Handle(weakref.ref(m), dict(reg["report"]))


def uninstall_g20_pre_mem_vis_head(model: nn.Module) -> None:
    m = _unwrap(model)
    with _LOCK:
        reg = m.__dict__.get(_REG_KEY)
        if reg is None:
            return
        reg["refs"] -= 1
        if reg["refs"] > 0:
            return
        del m.__dict__[_REG_KEY]
        if reg.get("native"):
            return
        if reg["hook"] is not None:
            reg["hook"].remove()
        blk = m.mid_corr_block
        blk.__dict__.pop("forward", None)
        blk._modules.pop("vis_pre_head", None)
        blk.__dict__.pop("_pre_occ_last", None)
        if reg.get("had_none_attr"):
            blk.vis_pre_head = None


# --------------------------------------------------------------------------------------- G19-A P1 gate adapter
class G19PreOccTau(float):
    """Drop-in `PolicyCfg.tau_occ` for G19-A: `occ_p >= cfg.tau_occ` (P1 gated write, the only comparison G19-A makes
    against `tau_occ`) is answered with `sigmoid(pre_occ_logits[last frame]) >= tau` from the SAME forward instead of the
    memory-contaminated `occ_logits`. Python tries the reflected `tau.__le__(occ_p)` first because this is a float
    subclass. Behaves as the plain float `tau` everywhere else (JSON, repr, arithmetic).

    Caveats: (1) the value is the LAST model forward's last frame, so use it with rollouts whose write decision follows
    the frame's own forward directly (G19-A `gated` runs with `zoom=False`; with `zoom=True` an ROI pass would run
    first). (2) `occ_p` must be a Python float (G19-A's `compute_frame_quality` returns one): a NumPy scalar / 0-d
    tensor on the left side does its own comparison and bypasses the reflected hook."""

    def __new__(cls, tau: float, source: "Any") -> "G19PreOccTau":
        obj = super().__new__(cls, float(tau))
        obj._source = source
        return obj

    def _pre_p(self) -> float | None:
        pre = getattr(self._source, "last_pre_occ", None)
        return None if pre is None else float(torch.sigmoid(pre.reshape(-1)[-1].float()))

    def __le__(self, other: Any) -> bool:          # other <= ... never used; `occ_p >= tau` -> tau.__le__(occ_p)
        p = self._pre_p()
        return float(other) >= float(self) if p is None else p >= float(self)

    def __ge__(self, other: Any) -> bool:
        return float(self) >= float(other)

    def __reduce__(self) -> Any:
        return (float, (float(self),))


class _PreOccSource:
    def __init__(self) -> None:
        self.last_pre_occ: torch.Tensor | None = None


def attach_g19_pre_occ_gate(streamer: Any, tau: float = 0.5, *, proj_dim: int = 64,
                            hidden: int = 32) -> tuple[G19PreOccTau, Any]:
    """For a G19-A streamer (callable `(frames, prompt) -> (logit, occ)` with `.model`): install the head on
    `streamer.model` (if not yet), record the last frame's `pre_occ_logits` of every forward, and return
    `(G19PreOccTau, remove_fn)`. Use `dataclasses.replace(cfg, tau_occ=gate)` for the `gated` policy."""
    model = streamer.model
    h = install_g20_pre_mem_vis_head(model, proj_dim=proj_dim, hidden=hidden)
    src = _PreOccSource()

    def rec_hook(_m: nn.Module, _a: Any, out: Any) -> Any:
        if isinstance(out, dict) and out.get("pre_occ_logits") is not None:
            src.last_pre_occ = out["pre_occ_logits"][0, -1].detach().float().cpu()
        return out

    hk = _unwrap(model).register_forward_hook(rec_hook)

    def remove() -> None:
        hk.remove()
        h.uninstall()

    return G19PreOccTau(tau, src), remove
