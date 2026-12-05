"""Task G11-C: Phase 8.1 supervised causal endpoint recovery + Phase 8.2 predicted-mask MFBank carry / true DAgger.

Drop-in for the Walnut H4-K4 family (`CorrHyena4DV3` with `mid_corr_block.mf_bank` =
`SelfBootstrappedMultiFrameBank`: the 400M H4-K4 trunk and the 128M SlimB/IC2 student).  Zero edits outside this
file; the patched bank is wrapped, never modified, so Walnut's live variant (`causal_best` / `inward_logit_scale`
options, same forward contract `(x_mid, phi_mid_n, prompt_mask, occ_stats_in) -> {"dense", "mid_mask_logits", ...}`)
is covered by the same wrapper.

Phase 8.2 -- predicted-mask MFBank carry (`patch_walnut_h4k4_mfbank_mask_carry` / `unpatch_...`):
  * `MFBankMaskCarry` (child `g11_mask_carry` of the bank): a detached stride-16 predicted mask `m in [0, 1]`
    `[B, Hp, Wp]` + validity bit `v in {0, 1}` (0 on cold start / unknown_void) persisted across causal calls in
    NON-persistent buffers (stable identity -> no recompiles; state_dict keys = the 2 parameters only), injected as
    a ZERO-INIT residual into the bank's `dense` features for every frame of the window:
        dense' = dense + gamma (.) W [v*m, v*(1-m), v]        (gamma = 0 at init -> dense' == dense, torch.equal)
  * Reversible, buried-safe: `unpatch` restores the bank's previous forward when ours is on top, otherwise leaves a
    pure pass-through (residual disabled) so a later wrapper keeps a valid chain.
  * `DAggerMaskMixer`: true DAgger history -- per (sample, step, t) Bernoulli(p_gt(step)) choice between the
    DETACHED student prediction and the GT mask for the carry; `unknown_void` frames NEVER inject GT (and carry
    `v = 0`); deterministic (counter-based generator), `p_gt` linear / constant schedule.

Phase 8.1 -- supervised causal endpoint recovery:
  * `CausalRecoveryRollout.rollout(...)`: `no_grad`, strictly causal rollout over 100-200 frame videos with a
    bounded window memory (pinned prompt frame 0 + `W - 1` past/current frames chosen by `recent` / `spread`; fixed
    window shape -> constant memory, 0 B drift); after every call the last frame's prediction (stride-16, detached)
    is mixed by the DAgger mixer and becomes the carry of the next call.
  * `CausalRecoveryRollout.endpoint_step(...)`: ONE grad-enabled call on the window ending at `t_end` (carry =
    rollout state), loss on the final query frame only (`[:, -1:]`) via `endpoint_recovery_loss`, gradients only
    into the trainable scope (default: `decoder.*` incl. `decoder.occ_head` + the carry module).
  * `endpoint_recovery_loss`: BCE + soft-Dice on mask logits + presence BCE on `occ_logits`; `unknown_void` frames,
    `ignore_pixel_mask` pixels and `void_255` / non-finite labels removed with `torch.where` (never `x * 0`) ->
    void endpoints give exactly 0 loss and 0 grad; batch-global denominators synced by ONE detached DDP
    `all_reduce(SUM)` under grad mode only (L0 standard).
  * `RegretReplaySampler`: 50/50 learnability-regret replay -- `regret = L(1-pass causal) - L(EMA multi-view)` per
    endpoint; half of every batch = highest-regret recovery endpoints, half uniform baseline windows; deterministic.
  * `make_ema` / `ema_update_` / `ema_multiview_logits` (identity + hflip TTA average, carry-free by default) for the
    EMA multi-view reference.

Public API: see `__all__`.
"""
from __future__ import annotations

import copy
import dataclasses
import math
import types
from typing import Any, Callable, Iterable, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

_TAG = "_g11_orig_mfbank_forward"
_ACTIVE = "_g11_mfbank_carry_active"
_CHILD = "g11_mask_carry"
N_CARRY_FEAT = 3


# =============================================================================
# 1. Phase 8.2: zero-init predicted-mask carry into the MFBank
# =============================================================================


class MFBankMaskCarry(nn.Module):
    """Zero-init residual `gamma (.) W [v*m, v*(1-m), v]` added to the MFBank `dense` features (all window frames)."""

    def __init__(self, out_dim: int, *, device: torch.device | str | None = None) -> None:
        super().__init__()
        self.out_dim = int(out_dim)
        self.proj = nn.Linear(N_CARRY_FEAT, self.out_dim, bias=False, device=device)
        nn.init.normal_(self.proj.weight, std=0.02)
        self.gamma = nn.Parameter(torch.zeros(self.out_dim, device=device))
        self.gamma._no_weight_decay = True  # type: ignore[attr-defined]
        self.register_buffer("carry_mask", torch.zeros(0, device=device), persistent=False)
        self.register_buffer("carry_valid", torch.zeros(0, device=device), persistent=False)

    def set_carry(self, mask_s16: torch.Tensor, valid: torch.Tensor) -> None:
        """Persist a detached stride-16 probability mask `[B, (1,) Hp, Wp]` + validity `[B]` (in place when shapes match).

        G18 `inference_mode` safety: the buffers are ALWAYS normal tensors -- written under `inference_mode(False)`
        (inputs born under `torch.inference_mode()` are read, never stored), and a buffer that is somehow an inference
        tensor is re-bound instead of updated in place, so a grad-mode endpoint step after an inference-mode rollout
        never hits "Inplace update to inference tensor outside InferenceMode" / "cannot be saved for backward".
        NaN `valid` entries read as invalid."""
        with torch.inference_mode(False), torch.no_grad():
            m = mask_s16.detach().float()
            if m.dim() == 4:
                m = m[:, 0]
            v = valid.detach().float().reshape(-1).to(device=m.device)
            if v.shape[0] != m.shape[0]:
                raise ValueError(f"carry valid has {v.shape[0]} rows for a mask batch of {m.shape[0]}")
            finite = torch.isfinite(m).flatten(1).all(dim=1)
            v = torch.where(finite & torch.isfinite(v), (v > 0.5).float(), torch.zeros_like(v))
            m = torch.where(torch.isfinite(m), m, torch.zeros_like(m)).clamp(0.0, 1.0)
            m = torch.where(v.view(-1, 1, 1) > 0.5, m, torch.zeros_like(m))  # invalid rows carry exact zeros
            if (self.carry_mask.shape != m.shape or self.carry_mask.device != m.device
                    or self.carry_mask.is_inference() or self.carry_valid.is_inference()):
                self.carry_mask = m
                self.carry_valid = v
            else:
                self.carry_mask.copy_(m)
                self.carry_valid.copy_(v)

    def reset_carry(self, B: int, Hp: int, Wp: int, device: torch.device | str) -> None:
        """Cold start: zero mask, `v = 0` for every row."""
        self.set_carry(torch.zeros(B, Hp, Wp, device=device), torch.zeros(B, device=device))

    def clear(self) -> None:
        with torch.inference_mode(False):
            self.carry_mask = torch.zeros(0, device=self.gamma.device)
            self.carry_valid = torch.zeros(0, device=self.gamma.device)

    def residual(self, BK: int, Hp: int, Wp: int, dtype: torch.dtype) -> torch.Tensor:
        """`[BK, 1, Hp, Wp, out_dim]` residual (zeros-input when no matching carry is set -> params stay in the graph)."""
        m, v = self.carry_mask, self.carry_valid
        dev = self.gamma.device
        if m.dim() == 3 and m.shape[0] > 0 and BK % int(m.shape[0]) == 0:
            if BK != int(m.shape[0]):  # multi-object K: (b, k) row order, like the mid block's occ_stats expand
                k = BK // int(m.shape[0])
                m = m.repeat_interleave(k, dim=0)
                v = v.repeat_interleave(k, dim=0)
            if tuple(m.shape[-2:]) != (Hp, Wp):
                m = F.adaptive_avg_pool2d(m.unsqueeze(1), (Hp, Wp))[:, 0]
        else:
            m = torch.zeros(BK, Hp, Wp, device=dev)
            v = torch.zeros(BK, device=dev)
        v4 = v.view(-1, 1, 1).expand(-1, Hp, Wp)
        feat = torch.stack([v4 * m, v4 * (1.0 - m), v4], dim=-1)  # [BK, Hp, Wp, 3]
        res = self.gamma.float() * self.proj(feat.to(self.proj.weight.dtype)).float()
        return res.unsqueeze(1).to(dtype=dtype)


def _g11_mfbank_forward(self: nn.Module, x_mid: torch.Tensor, phi_mid_n: torch.Tensor, prompt_mask: torch.Tensor,
                        occ_stats_in: torch.Tensor | None = None, **kw: Any) -> dict[str, torch.Tensor]:
    prev = self.__dict__.get(_TAG)
    out = (prev(x_mid, phi_mid_n, prompt_mask, occ_stats_in=occ_stats_in, **kw) if prev is not None
           else type(self).forward(self, x_mid, phi_mid_n, prompt_mask, occ_stats_in=occ_stats_in, **kw))
    carry = self._modules.get(_CHILD)
    if not bool(self.__dict__.get(_ACTIVE, False)) or carry is None or not isinstance(out, dict) or "dense" not in out:
        return out
    dense = out["dense"]
    BK, _T, Hp, Wp, _C = dense.shape
    out = dict(out)
    out["dense"] = dense + carry.residual(BK, Hp, Wp, dense.dtype)
    return out


def _find_mfbank(model: nn.Module) -> nn.Module | None:
    raw = model
    for attr in ("module", "_orig_mod"):
        while isinstance(getattr(raw, attr, None), nn.Module):
            raw = getattr(raw, attr)
    mid = getattr(raw, "mid_corr_block", None)
    mid = getattr(mid, "_orig_mod", mid)
    bank = getattr(mid, "mf_bank", None) if mid is not None else None
    return getattr(bank, "_orig_mod", bank)


def patch_walnut_h4k4_mfbank_mask_carry(model: nn.Module) -> dict[str, Any]:
    """Mount `MFBankMaskCarry` on `model.mid_corr_block.mf_bank` (idempotent, reversible, zero-init identity)."""
    bank = _find_mfbank(model)
    if bank is None or not hasattr(bank, "out_dim"):
        raise ValueError("model has no mid_corr_block.mf_bank (SelfBootstrappedMultiFrameBank) to carry into")
    if bool(bank.__dict__.get(_ACTIVE, False)) and isinstance(bank._modules.get(_CHILD), MFBankMaskCarry):
        return {"patched": False, "out_dim": int(bank.out_dim), "already": True}
    if _CHILD not in bank._modules:
        dev = next(bank.parameters()).device
        bank.add_module(_CHILD, MFBankMaskCarry(int(bank.out_dim), device=dev))
    cur = bank.__dict__.get("forward")
    if not (isinstance(cur, types.MethodType) and cur.__func__ is _g11_mfbank_forward):
        if _TAG in bank.__dict__ and cur is not None:
            pass  # buried (someone wrapped on top of our pass-through): re-activate in place, keep the chain
        else:
            bank.__dict__[_TAG] = cur
            bank.forward = types.MethodType(_g11_mfbank_forward, bank)
    bank.__dict__[_ACTIVE] = True
    if not _is_ddp(model):
        prepare_for_ddp_(model)  # per-rank carry state is never broadcast by DDP
    return {"patched": True, "out_dim": int(bank.out_dim), "carry_params": sum(p.numel() for p in bank._modules[_CHILD].parameters())}


def unpatch_walnut_h4k4_mfbank_mask_carry(model: nn.Module) -> dict[str, Any]:
    bank = _find_mfbank(model)
    if bank is None or _TAG not in bank.__dict__:
        return {"unpatched": False}
    cur = bank.__dict__.get("forward")
    bank.__dict__[_ACTIVE] = False
    restored = False
    if isinstance(cur, types.MethodType) and cur.__func__ is _g11_mfbank_forward:
        prev = bank.__dict__.pop(_TAG)
        if prev is None:
            bank.__dict__.pop("forward", None)
        else:
            bank.__dict__["forward"] = prev
        restored = True
    if _CHILD in bank._modules:
        del bank._modules[_CHILD]
    for root in {id(m): m for m in (model, getattr(model, "_orig_mod", model))}.values():
        if _DDP_IGNORE in root.__dict__:
            root.__dict__[_DDP_IGNORE] = [n for n in root.__dict__[_DDP_IGNORE]
                                          if not (n.rsplit(".", 1)[-1] in _CARRY_STATE and f"{_CHILD}." in n)]
    return {"unpatched": True, "restored_forward": restored}


def get_mfbank_mask_carry(model: nn.Module) -> MFBankMaskCarry | None:
    bank = _find_mfbank(model)
    c = bank._modules.get(_CHILD) if bank is not None else None
    return c if isinstance(c, MFBankMaskCarry) else None


_CARRY_STATE = ("carry_mask", "carry_valid")


def _is_ddp(model: nn.Module) -> bool:
    """DDP wrapper, possibly under `torch.compile` (`OptimizedModule._orig_mod`)."""
    return isinstance(getattr(model, "_orig_mod", model), nn.parallel.DistributedDataParallel)
_DDP_IGNORE = "_ddp_params_and_buffers_to_ignore"


def carry_state_buffer_names(root: nn.Module) -> list[str]:
    """Fully-qualified names (relative to `root`) of the per-stream carry state buffers."""
    return [n for n, _ in root.named_buffers(remove_duplicate=False)
            if n.rsplit(".", 1)[-1] in _CARRY_STATE and (n.startswith(f"{_CHILD}.") or f".{_CHILD}." in n)]


def prepare_for_ddp_(root: nn.Module) -> list[str]:
    """Exclude the per-rank carry state from DDP buffer broadcast / bucketing.

    Every rank streams a different video, so its carry must never be overwritten by rank 0's (DDP's default
    `broadcast_buffers=True`) nor cached in DDP's `modules_buffers` (`set_carry` re-binds on shape change).  Call it
    on the EXACT module passed to `DistributedDataParallel(...)`, before wrapping (`patch_*` and
    `freeze_for_endpoint_training_` call it on their argument; `CausalRecoveryRollout` verifies it)."""
    if _is_ddp(root):
        raise ValueError("prepare_for_ddp_ must be called on the module BEFORE it is wrapped in DDP")
    names = carry_state_buffer_names(root)
    cur = list(root.__dict__.get(_DDP_IGNORE, []))
    nn.parallel.DistributedDataParallel._set_params_and_buffers_to_ignore_for_model(root, cur + [n for n in names if n not in cur])
    return names


def _ddp_carry_not_ignored(model: nn.Module) -> list[str]:
    if not isinstance(model, nn.parallel.DistributedDataParallel) or not bool(getattr(model, "broadcast_buffers", False)):
        return []
    ign = set(getattr(model, "parameters_to_ignore", ()))
    return [n for n in carry_state_buffer_names(model.module) if n not in ign]


def mask_to_stride16(mask_logits_or_probs: torch.Tensor, Hp: int, Wp: int, *, logits: bool = True) -> torch.Tensor:
    """`[B, H, W]` / `[B, K, H, W]` -> detached `[B*K, Hp, Wp]` probabilities in `(b, k)` row order (area pooling of
    sigmoid(logits)); multi-object outputs keep one carry row per object (the bank's `BK` row order)."""
    x = mask_logits_or_probs.detach().float()
    if x.dim() == 4:
        x = x.reshape(-1, x.shape[-2], x.shape[-1])
    p = torch.sigmoid(x) if logits else x
    return F.adaptive_avg_pool2d(p.unsqueeze(1), (Hp, Wp))[:, 0]


def gt_to_stride16(gt: torch.Tensor, fallback_probs: torch.Tensor, Hp: int, Wp: int,
                   ignore_pixel_mask: torch.Tensor | None = None) -> torch.Tensor:
    """GT `[B, K, H, W]` -> `[B*K, Hp, Wp]` for DAgger injection: void pixels (ignored, `> 1.5` / `void_255`,
    non-finite) take the student's own probability (never read as foreground), then area pooling."""
    g = gt.detach().float()
    if g.dim() == 3:
        g = g.unsqueeze(1)
    fb = fallback_probs.detach().float().reshape(g.shape)
    ok = torch.isfinite(g) & (g <= 1.5) & (g >= -0.5)          # G18: negative labels are void too
    if ignore_pixel_mask is not None:
        ign = _void_flag(ignore_pixel_mask.to(device=g.device))   # G18: NaN ignore entries are void
        ign = ign.reshape(g.shape[0], -1, g.shape[-2], g.shape[-1])
        ok = ok & ~ign
    g = torch.where(ok, g.clamp(0.0, 1.0), fb)
    return F.adaptive_avg_pool2d(g.reshape(-1, 1, g.shape[-2], g.shape[-1]), (Hp, Wp))[:, 0]


class DAggerMaskMixer:
    """True-DAgger carry mixing: per (sample, step, t) Bernoulli(p_gt) GT-vs-student choice, void frames never GT.

    `p_gt(step) = p_start + (p_end - p_start) * min(1, step / max(1, decay_steps))` (constant if `decay_steps == 0`).
    Draws come from a counter-based generator seeded by `(seed, step, t)`: identical across runs / ranks / calls.
    """

    def __init__(self, *, p_start: float = 1.0, p_end: float = 0.0, decay_steps: int = 10000, seed: int = 0) -> None:
        self.p_start, self.p_end = float(p_start), float(p_end)
        self.decay_steps, self.seed = int(decay_steps), int(seed)

    def p_gt(self, step: int) -> float:
        if self.decay_steps <= 0:
            return self.p_start
        u = min(1.0, max(0.0, float(step) / float(self.decay_steps)))
        return self.p_start + (self.p_end - self.p_start) * u

    def draws(self, B: int, step: int, t: int) -> torch.Tensor:
        g = torch.Generator().manual_seed((self.seed * 1_000_003 + int(step)) * 1_000_033 + int(t))
        return torch.rand(B, generator=g) < self.p_gt(step)

    def mix(self, pred_s16: torch.Tensor, gt_s16: torch.Tensor | None, frame_void: torch.Tensor | None,
            *, step: int, t: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """-> `(carry_mask [B,Hp,Wp] detached, valid [B] float, used_gt [B] bool)`."""
        B = int(pred_s16.shape[0])
        dev = pred_s16.device
        void = _void_flag(frame_void.to(device=dev).reshape(B)) if frame_void is not None else torch.zeros(B, dtype=torch.bool, device=dev)
        use_gt = self.draws(B, step, t).to(dev) & ~void
        if gt_s16 is None:
            use_gt = torch.zeros_like(use_gt)
            gt = pred_s16
        else:
            gt = gt_s16.detach().float()
            gt = torch.where(torch.isfinite(gt), gt, torch.zeros_like(gt)).clamp(0.0, 1.0)
        m = torch.where(use_gt.view(B, 1, 1), gt, pred_s16.detach().float())
        valid = (~void).float()
        return m.detach(), valid, use_gt


# =============================================================================
# 2. Phase 8.1: unknown_void-safe endpoint loss (global DDP denominators)
# =============================================================================


# [valid-pixel weight, labelled-frame weight, presence-frame weight] floors: tiny (scale-invariant weighted loss,
# bug-hunter #2685); the unweighted counts are integers (D >= 1 whenever any numerator is non-zero) -> unchanged
_DEN_FLOORS = (1e-6, 1e-6, 1e-6)


def _void_flag(x: torch.Tensor) -> torch.Tensor:
    """`1 = void` flags (frame_void / ignore): non-finite entries are void too (G18: NaN never reads as labelled)."""
    xf = x.float()
    return (~torch.isfinite(xf)) | (xf > 0.5)


def _sync_dens(den: torch.Tensor, sync_ddp: bool | None, group: Any = None,
               override: torch.Tensor | None = None, ws_override: int = 0) -> torch.Tensor:
    """Effective per-rank denominators `max(D_global, floor) / world_size`.

    G18: the floor is applied to the GLOBAL denominator BEFORE the division (clamping `D / ws` afterwards scales
    the DDP gradient by `D / ws` whenever `0 < D_global < ws`).  Single process: `max(D, floor)` (unchanged)."""
    if override is not None and ws_override > 0:
        d = override.detach().to(device=den.device, dtype=torch.float32)
        return _floor_dens(d) / float(ws_override)
    do_sync = torch.is_grad_enabled() if sync_ddp is None else bool(sync_ddp)
    if do_sync and torch.distributed.is_available() and torch.distributed.is_initialized():
        ws = torch.distributed.get_world_size(group)
        if ws > 1:
            d = den.detach().clone()
            torch.distributed.all_reduce(d, op=torch.distributed.ReduceOp.SUM, group=group)
            return _floor_dens(d) / float(ws)
    return _floor_dens(den)


def _floor_dens(d: torch.Tensor) -> torch.Tensor:
    """Per-entry floors via device-side `clamp_min` (no host->device constant: zero-sync / CUDA-graph safe)."""
    return torch.stack([d[i].clamp_min(f) for i, f in enumerate(_DEN_FLOORS)])


def endpoint_recovery_loss(
    mask_logits: torch.Tensor,                 # [B, 1, K, H, W] (final query frame)
    target_masks: torch.Tensor,                # same numel as mask_logits
    *,
    occ_logits: torch.Tensor | None = None,    # [B, 1, K] / [B, 1] / [B]
    ignore_pixel_mask: torch.Tensor | None = None,   # [B, (1,) H, W] (shared by the K objects) or one per object
    frame_void: torch.Tensor | None = None,    # [B] / [B, 1] (1 = unknown_void endpoint; NaN = void)
    sample_weights: torch.Tensor | None = None,  # [B] per-endpoint weights (non-finite / negative -> 0)
    occ_weight: float = 0.5,
    sync_ddp: bool | None = None,
    ddp_group: Any = None,
    ddp_denoms_override: torch.Tensor | None = None,
    ddp_world_size_override: int = 0,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Mask BCE + soft-Dice + presence BCE on the endpoint frame, `unknown_void`-isolated, batch-global denominators.

    Valid pixel = non-void frame (`frame_void` NaN counts as void) & not ignored (`ignore_pixel_mask` non-finite or
    `> 0.5`) & finite label in `[-0.5, 1.5]` (void_255 / negative / NaN labels are void).  All masking is
    `torch.where` (void values never reach a loss op).  `sample_weights` (G18) weight every row's numerators AND
    denominators (`w >= 0`, non-finite / negative -> 0; `None` = the unweighted G11 path, bit-identical).
    Denominators `[sum w * valid px, sum w * [frame has a valid px], sum w * presence-supervised frames]` are synced
    with ONE detached `all_reduce(SUM)` under grad mode (override with `sync_ddp`) and floored BEFORE `/ world_size`,
    so DDP gradient averaging gives the exact global-batch mean for any (also tiny) global count.
    `parts["den"]` = this rank's LOCAL raw denominators (sum them over ranks for `ddp_denoms_override`),
    `parts["den_eff"]` = the effective per-rank denominators actually used.
    """
    B0 = int(mask_logits.shape[0])
    K = int(mask_logits.shape[2]) if mask_logits.dim() == 5 else 1   # multi-object: one row per (b, k)
    B = B0 * K
    if target_masks.numel() != mask_logits.numel():
        raise ValueError(f"target {tuple(target_masks.shape)} does not match mask logits {tuple(mask_logits.shape)}")
    lg = mask_logits.float().reshape(B, -1)
    tgt = target_masks.float().reshape(B, -1)
    dev = lg.device
    fvoid = _void_flag(frame_void.to(device=dev).reshape(B0)) if frame_void is not None else torch.zeros(B0, dtype=torch.bool, device=dev)
    fvoid = fvoid.repeat_interleave(K)
    valid = (~fvoid).view(B, 1) & torch.isfinite(tgt) & (tgt <= 1.5) & (tgt >= -0.5)
    if ignore_pixel_mask is not None:
        ign = _void_flag(ignore_pixel_mask.to(device=dev))
        if ign.numel() == B * lg.shape[1]:                 # one ignore map per object row
            ign = ign.reshape(B, -1)
        else:                                              # shared by the K objects of a sample
            ign = ign.reshape(B0, 1, -1).expand(B0, K, lg.shape[1]).reshape(B, -1)
        valid = valid & ~ign
    w = None
    if sample_weights is not None:
        w = sample_weights.detach().float().to(device=dev).reshape(B0).repeat_interleave(K)
        w = torch.where(torch.isfinite(w) & (w > 0.0), w, torch.zeros_like(w))
        valid = valid & (w > 0.0).view(B, 1)        # zero / NaN / negative-weight rows are void (never 0 * NaN)
    zero = torch.zeros_like(lg)
    lg_v = torch.where(valid, lg, zero)
    tg_v = torch.where(valid, tgt.clamp(0.0, 1.0), zero)
    bce = torch.where(valid, F.binary_cross_entropy_with_logits(lg_v, tg_v, reduction="none"), zero)
    n_px = valid.float().sum(dim=1)
    has = (n_px > 0).float()
    pr = torch.where(valid, torch.sigmoid(lg_v), zero)
    inter = (pr * tg_v).sum(dim=1)
    dice = 1.0 - (2.0 * inter + 1.0) / (pr.sum(dim=1) + tg_v.sum(dim=1) + 1.0)
    occ_valid = ((~fvoid) & (n_px > 0)).float()   # presence is only supervised where some pixel is labelled
    occ_bce = None
    if occ_logits is not None and occ_weight > 0.0:
        ol = occ_logits.float().reshape(B)
        present = ((tg_v > 0.5) & valid).any(dim=1).float()
        ok = occ_valid > 0.5
        ol_v = torch.where(ok, ol, torch.zeros_like(ol))
        occ_bce = torch.where(ok, F.binary_cross_entropy_with_logits(ol_v, present, reduction="none"), torch.zeros_like(ol))
    if w is None:
        num_bce = bce.sum()
        num_dice = (has * dice).sum()
        num_occ = occ_bce.sum() if occ_bce is not None else torch.zeros((), device=dev)
        den = torch.stack([n_px.sum(), has.sum(), occ_valid.sum()]).detach()
    else:
        num_bce = (w * bce.sum(dim=1)).sum()      # zero-weight rows are already void (all-zero terms)
        num_dice = (w * has * dice).sum()
        num_occ = (w * occ_bce).sum() if occ_bce is not None else torch.zeros((), device=dev)
        den = torch.stack([(w * n_px).sum(), (w * has).sum(), (w * occ_valid).sum()]).detach()
    den_eff = _sync_dens(den, sync_ddp, ddp_group, ddp_denoms_override, ddp_world_size_override)
    l_bce = num_bce / den_eff[0]
    l_dice = num_dice / den_eff[1]
    l_occ = num_occ / den_eff[2]
    loss = 0.5 * l_bce + 0.5 * l_dice + float(occ_weight) * l_occ
    return loss, {"bce": l_bce.detach(), "dice": l_dice.detach(), "occ": l_occ.detach(), "den": den,
                  "den_eff": den_eff.detach()}


# =============================================================================
# 3. Phase 8.1: bounded causal rollout + endpoint step
# =============================================================================


@dataclasses.dataclass
class RolloutConfig:
    window: int = 8                          # frames per causal call (pinned frame 0 + W-1 causal frames ending at t)
    mem_policy: str = "recent"               # "recent" | "spread"
    amp_dtype: torch.dtype | None = torch.bfloat16
    stride: int = 16
    rollout_eval: bool = True                # run the no-grad rollout in eval() (the endpoint step keeps the caller's
                                             # mode): eval-only paths (multi-pass / ALF eval carry) produce the carry


def window_indices(t: int, window: int, policy: str = "recent") -> list[int]:
    """Fixed-length causal window `[0, i_1, .., i_{W-1}=t]` with every `i <= t` (duplicates pad short histories)."""
    W = int(window)
    if W < 2:
        raise ValueError("window must be >= 2 (pinned frame + current frame)")
    t = int(t)
    if policy == "recent":
        past = [min(max(t - (W - 2) + j, 0), t) for j in range(W - 1)]
    elif policy == "spread":
        if t <= 1 or W == 2:
            past = [min(max(t - (W - 2) + j, 0), t) for j in range(W - 1)]
        else:
            k = W - 2
            past = [int(round(1 + (t - 2) * j / max(1, k - 1))) if k > 1 else max(1, t - 1) for j in range(k)] + [t]
            past = [min(max(i, 0), t) for i in past]
    else:
        raise ValueError(f"unknown mem_policy {policy!r}")
    return [0] + past


@dataclasses.dataclass
class RolloutState:
    t_end: int
    carry_mask: torch.Tensor                 # [B*K, Hp, Wp] detached carry entering the endpoint call ((b, k) rows)
    carry_valid: torch.Tensor                # [B*K]
    last_pred_s16: torch.Tensor              # [B*K, Hp, Wp] student prediction of frame t_end - 1
    n_calls: int
    used_gt: torch.Tensor                    # device scalar (no host sync inside the rollout)


class CausalRecoveryRollout:
    """No-grad strictly causal rollout (bounded window memory + MFBank predicted-mask carry) and endpoint step."""

    def __init__(self, model: nn.Module, cfg: RolloutConfig | None = None,
                 *, trainable: Callable[[str], bool] | None = None, toggle_requires_grad: bool | None = None) -> None:
        """`model` may be DDP-wrapped: the rollout always calls the raw module (no reducer / buffer broadcast per
        call); the endpoint step calls `model` itself.  Under DDP pass `toggle_requires_grad=False` and freeze the
        non-trainable params BEFORE wrapping (`freeze_for_endpoint_training_`, which also excludes the per-rank
        carry state from DDP's buffer broadcast; a DDP wrapper that would broadcast it is rejected here)."""
        self.model = model
        inner = getattr(model, "_orig_mod", model)  # torch.compile(DDP(m)) -> DDP(m)
        is_ddp = _is_ddp(model)
        self.raw = inner.module if is_ddp else model
        self.cfg = cfg if cfg is not None else RolloutConfig()
        self.carry = get_mfbank_mask_carry(self.raw)
        self.trainable = trainable if trainable is not None else default_endpoint_trainable
        self.toggle_requires_grad = (not is_ddp) if toggle_requires_grad is None else bool(toggle_requires_grad)
        miss = _ddp_carry_not_ignored(inner)
        if miss:
            raise ValueError(f"DDP would broadcast rank-0's carry state to every rank ({miss[:2]}): call "
                             "prepare_for_ddp_(module) (or patch / freeze_for_endpoint_training_) BEFORE wrapping, "
                             "or wrap with broadcast_buffers=False")

    def _autocast(self, x: torch.Tensor) -> Any:
        dt = self.cfg.amp_dtype
        return torch.amp.autocast(x.device.type, dtype=dt, enabled=dt is not None and x.is_cuda)

    def _window(self, frames: torch.Tensor, t: int) -> torch.Tensor:
        idx = torch.tensor(window_indices(t, self.cfg.window, self.cfg.mem_policy), device=frames.device)
        return frames.index_select(1, idx)

    def _hpwp(self, frames: torch.Tensor) -> tuple[int, int]:
        s = int(self.cfg.stride)
        return int(frames.shape[-2]) // s, int(frames.shape[-1]) // s

    @torch.no_grad()
    def rollout(
        self,
        frames: torch.Tensor,                # [B, T, 3, H, W] (only frames <= t_end - 1 are ever read)
        prompt_mask: torch.Tensor,
        t_end: int,
        *,
        gt_masks: torch.Tensor | None = None,        # [B, T, K, H, W] for DAgger GT injection
        frame_void: torch.Tensor | None = None,      # [B, T] unknown_void frames
        ignore_pixel_mask: torch.Tensor | None = None,   # [B, T, H, W] void pixels never injected as GT
        mixer: DAggerMaskMixer | None = None,
        step: int = 0,
        t_start: int = 1,
        on_call: Callable[[int, dict[str, Any]], None] | None = None,
        num_objects: int | None = None,              # K (default: gt_masks.shape[2], else 1) -> cold-start B*K rows
    ) -> RolloutState:
        B = int(frames.shape[0])
        K0 = int(num_objects) if num_objects is not None else (int(gt_masks.shape[2]) if gt_masks is not None and gt_masks.dim() == 5 else 1)
        Hp, Wp = self._hpwp(frames)
        dev = frames.device
        was_training = self.raw.training
        if self.cfg.rollout_eval:
            self.raw.eval()
        # cold start already has the (b, k) row count, so the carry buffer is never re-bound mid-rollout (no recompiles)
        carry_m = torch.zeros(B * K0, Hp, Wp, device=dev)
        carry_v = torch.zeros(B * K0, device=dev)
        pred = torch.zeros(B * K0, Hp, Wp, device=dev)
        n_gt = torch.zeros((), device=dev, dtype=torch.long)
        n_calls = 0
        try:
            for t in range(int(t_start), int(t_end)):
                if self.carry is not None:
                    self.carry.set_carry(carry_m, carry_v)
                win = self._window(frames, t)
                with self._autocast(win):
                    out = self.raw(win, prompt_mask)
                n_calls += 1
                ml = out["mask_logits"][:, -1]                       # [B, K, H, W]
                if on_call is not None:
                    on_call(t, out)
                K = int(ml.shape[1]) if ml.dim() == 4 else 1
                pred = mask_to_stride16(ml, Hp, Wp)                   # [B*K, Hp, Wp] (b, k) rows
                fv = frame_void[:, t].reshape(B).repeat_interleave(K) if frame_void is not None else None
                gt = None
                if gt_masks is not None:
                    ign_t = ignore_pixel_mask[:, t] if ignore_pixel_mask is not None else None
                    gt = gt_to_stride16(gt_masks[:, t], torch.sigmoid(ml.float()), Hp, Wp, ign_t)
                if mixer is not None:
                    carry_m, carry_v, used = mixer.mix(pred, gt, fv, step=step, t=t)
                    n_gt += used.sum()
                else:
                    carry_m = pred
                    carry_v = (~_void_flag(fv.to(dev))).float() if fv is not None else torch.ones(B * K, device=dev)
                del out
        finally:
            self.raw.train(was_training)
        return RolloutState(int(t_end), carry_m.detach(), carry_v.detach(), pred.detach(), n_calls, n_gt)
    # NOTE: `unpatch_walnut_h4k4_mfbank_mask_carry` deletes the carry parameters -- save checkpoints before unpatching.

    def endpoint_step(
        self,
        frames: torch.Tensor,
        prompt_mask: torch.Tensor,
        state: RolloutState,
        targets: torch.Tensor,               # [B, T, 1, H, W] (only frame t_end is read)
        *,
        ignore_pixel_mask: torch.Tensor | None = None,   # [B, T, H, W]
        frame_void: torch.Tensor | None = None,          # [B, T]
        sample_weights: torch.Tensor | None = None,      # [B] (G18: non-finite / negative -> 0)
        backward: bool = True,
        loss_kw: dict[str, Any] | None = None,
        touch_outputs: bool = True,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Grad-enabled call on the window ending at `state.t_end`, loss on the final frame only."""
        t = int(state.t_end)
        if self.carry is not None:
            self.carry.set_carry(state.carry_mask, state.carry_valid)
        saved: dict[str, bool] = {}
        if self.toggle_requires_grad:
            for n, p in self.raw.named_parameters():
                saved[n] = p.requires_grad
                p.requires_grad_(saved[n] and bool(self.trainable(n)))
        try:
            win = self._window(frames, t)
            with self._autocast(win):
                out = self.model(win, prompt_mask)
            ml = out["mask_logits"][:, -1:]
            ol = out.get("occ_logits")
            ol = ol[:, -1:] if isinstance(ol, torch.Tensor) else None
            ign = ignore_pixel_mask[:, t : t + 1] if ignore_pixel_mask is not None else None
            fv = frame_void[:, t] if frame_void is not None else None
            loss, parts = endpoint_recovery_loss(ml, targets[:, t : t + 1], occ_logits=ol, ignore_pixel_mask=ign,
                                                 frame_void=fv, sample_weights=sample_weights, **(loss_kw or {}))
            if touch_outputs:
                # DDP(static_graph) marks every param reachable from a returned output as used; outputs outside the
                # endpoint loss (pass-1 / unc / aux heads) get an exact-zero touch so their params receive 0 grads
                # (non-finite entries masked by `where`, so the touch can never turn the loss NaN)
                extra = [o for o in _flat_tensors(out) if o.requires_grad]
                if extra:
                    touch = torch.stack([(torch.where(torch.isfinite(o), o, torch.zeros_like(o)).float() * 0.0).sum()
                                         for o in extra]).sum()            # scale BEFORE the sum: no inf * 0
                    loss = loss + touch
            if backward:
                loss.backward()
        finally:
            for n, p in self.raw.named_parameters():
                if n in saved:
                    p.requires_grad_(saved[n])
        return loss.detach(), parts


def _flat_tensors(obj: Any) -> list[torch.Tensor]:
    if isinstance(obj, torch.Tensor):
        return [obj]
    if isinstance(obj, dict):
        return [t for v in obj.values() for t in _flat_tensors(v)]
    if isinstance(obj, (list, tuple)):
        return [t for v in obj for t in _flat_tensors(v)]
    return []


def default_endpoint_trainable(name: str) -> bool:
    """Decoder (incl. `decoder.occ_head`) + the MFBank carry residual."""
    return name.startswith("decoder.") or (f".{_CHILD}." in name) or name.startswith(f"{_CHILD}.")


def freeze_for_endpoint_training_(model: nn.Module, trainable: Callable[[str], bool] | None = None) -> list[str]:
    """Set `requires_grad=False` on every param outside the endpoint scope and exclude the carry state from DDP buffer
    broadcast (call on the module passed to DDP, BEFORE wrapping)."""
    tr = trainable if trainable is not None else default_endpoint_trainable
    if not _is_ddp(model):
        prepare_for_ddp_(model)
    kept = []
    for n, p in model.named_parameters():
        if tr(n):
            kept.append(n)
        else:
            p.requires_grad_(False)
    return kept


# =============================================================================
# 4. 50/50 learnability-regret replay + EMA multi-view reference
# =============================================================================


def _named(mod: nn.Module, kind: str) -> dict[str, torch.Tensor]:
    it = mod.named_parameters() if kind == "p" else mod.named_buffers()
    out = {}
    for n, t in it:
        for pre in ("module.", "_orig_mod."):
            while n.startswith(pre):
                n = n[len(pre):]
        out[n.replace("._orig_mod.", ".")] = t
    return out


def make_ema(model: nn.Module) -> nn.Module:
    """Detached EMA copy of `model` (DDP / compile wrappers unwrapped) with its per-stream carry state cleared."""
    raw = getattr(model, "module", model)
    raw = getattr(raw, "_orig_mod", raw)
    ema = copy.deepcopy(raw).eval()
    for p_ in ema.parameters():
        p_.requires_grad_(False)
    carry = get_mfbank_mask_carry(ema)
    if carry is not None:
        carry.clear()
    return ema


@torch.no_grad()
def ema_update_(ema: nn.Module, model: nn.Module, decay: float) -> None:
    """Name-matched EMA (`module.` / `_orig_mod.` prefixes stripped); raises on any key / shape mismatch.  Carry
    state buffers (`carry_mask` / `carry_valid`) are per-stream state, never averaged or copied."""
    pe, pm = _named(ema, "p"), _named(model, "p")
    if pe.keys() != pm.keys() or any(pe[k].shape != pm[k].shape for k in pe):
        bad = sorted(set(pe) ^ set(pm)) or [k for k in pe if pe[k].shape != pm[k].shape]
        raise ValueError(f"ema_update_: parameter mismatch between EMA and model: {bad[:6]}")
    for k, t in pe.items():
        t.mul_(decay).add_(pm[k].detach().to(t.dtype), alpha=1.0 - decay)
    be, bm = _named(ema, "b"), _named(model, "b")
    for k, t in be.items():
        if k.endswith(("carry_mask", "carry_valid")):
            continue
        if k not in bm or bm[k].shape != t.shape:
            raise ValueError(f"ema_update_: buffer mismatch for {k!r}")
        t.copy_(bm[k])


@torch.no_grad()
def ema_multiview_logits(ema: nn.Module, frames: torch.Tensor, prompt_mask: torch.Tensor,
                         views: Sequence[str] = ("none", "hflip"), amp_dtype: torch.dtype | None = torch.bfloat16,
                         carry_mode: str = "clear") -> torch.Tensor:
    """Average of the EMA model's mask logits over TTA views (hflip un-flipped): `[B, T, 1, H, W]` fp32.

    `carry_mode="clear"` (default): the EMA runs carry-free (any stale carry inherited e.g. via `deepcopy` after a
    rollout is ignored; `ema_update_` never refreshes carry state).  `"keep"`: use the EMA's current carry, flipped
    for the hflip view.  Either way the EMA's carry buffers are restored on exit."""
    if carry_mode not in ("clear", "keep"):
        raise ValueError(f"carry_mode must be 'clear' or 'keep', got {carry_mode!r}")
    acc = None
    carry = get_mfbank_mask_carry(ema)
    saved = (carry.carry_mask.clone(), carry.carry_valid.clone()) if carry is not None and carry.carry_mask.numel() else None
    try:
        for v in views:
            f, p = (frames.flip(-1), prompt_mask.flip(-1)) if v == "hflip" else (frames, prompt_mask)
            if saved is not None and carry_mode == "clear":
                carry.clear()
            elif saved is not None:  # the EMA's carry follows the view (flipped for hflip)
                carry.set_carry(saved[0].flip(-1) if v == "hflip" else saved[0], saved[1])
            with torch.amp.autocast(frames.device.type, dtype=amp_dtype, enabled=amp_dtype is not None and frames.is_cuda):
                ml = ema(f, p)["mask_logits"].float()
            if v == "hflip":
                ml = ml.flip(-1)
            acc = ml if acc is None else acc + ml
    finally:
        if saved is not None:
            carry.set_carry(saved[0], saved[1])
    return acc / float(len(views))


def endpoint_regret(loss_causal: torch.Tensor, loss_ema_mv: torch.Tensor) -> torch.Tensor:
    """`regret = L(1-pass causal) - L(EMA multi-view)` per endpoint (non-finite -> -inf, never selected as hard)."""
    r = loss_causal.float() - loss_ema_mv.float()
    return torch.where(torch.isfinite(r), r, torch.full_like(r, -math.inf))


class RegretReplaySampler:
    """Deterministic 50/50 replay: half highest-regret recovery endpoints, half uniform baseline windows.

    Keys are hashable endpoint ids (e.g. `(video_id, t_end)`); `void` endpoints are never sampled.  The regret table
    is bounded (`capacity`, lowest regrets evicted first); ties broken by key order (`repr`).  Uniform draws come from
    a generator seeded by `(seed, step)`, so every rank / rerun gets the same batch for the same step.
    G18: an endpoint whose new regret is non-finite (`endpoint_regret` -> -inf) is DROPPED from the table (a stale
    older regret never keeps it "hard"); the uniform half is drawn WITHOUT replacement from the non-void universe
    minus this batch's hard keys (no key twice in a batch -> the hard / uniform split is exactly the requested one;
    with replacement only when that pool is smaller than the uniform half).
    """

    def __init__(self, universe: Sequence[Any], *, capacity: int = 65536, seed: int = 0, hard_frac: float = 0.5) -> None:
        self.universe = list(universe)
        self.capacity = int(capacity)
        self.seed = int(seed)
        self.hard_frac = float(hard_frac)
        self.regret: dict[Any, float] = {}
        self.void: set[Any] = set()

    @staticmethod
    def _rank_key(kv: tuple[Any, float]) -> tuple[float, str]:
        return (-kv[1], repr(kv[0]))

    def update(self, keys: Sequence[Any], regret: torch.Tensor | Sequence[float], void: Sequence[bool] | None = None) -> None:
        vals = regret.detach().float().cpu().tolist() if isinstance(regret, torch.Tensor) else [float(x) for x in regret]
        if len(vals) != len(keys):
            raise ValueError(f"{len(keys)} keys but {len(vals)} regrets")
        for i, (k, r) in enumerate(zip(keys, vals)):
            if void is not None and bool(void[i]):
                self.void.add(k)
                self.regret.pop(k, None)
                continue
            self.void.discard(k)
            if math.isfinite(r):
                self.regret[k] = r
            else:
                self.regret.pop(k, None)
        if len(self.regret) > self.capacity:
            keep = sorted(self.regret.items(), key=self._rank_key)[: self.capacity]
            self.regret = dict(keep)

    def hard_keys(self, n_hard: int) -> list[Any]:
        return [k for k, _ in sorted(self.regret.items(), key=self._rank_key) if k not in self.void][: max(0, int(n_hard))]

    def sample(self, n: int, step: int) -> tuple[list[Any], list[bool]]:
        """-> `(keys, is_hard)` with `round(hard_frac * n)` hard keys (fewer if the table is small) + uniform rest."""
        n = int(n)
        hard = self.hard_keys(int(round(self.hard_frac * n)))
        hard_set = set(hard)
        pool = [k for k in self.universe if k not in self.void and k not in hard_set]
        g = torch.Generator().manual_seed(self.seed * 1_000_003 + int(step))
        n_uni = n - len(hard)
        if not pool or n_uni <= 0:
            uni: list[Any] = []
        elif len(pool) >= n_uni:
            uni = [pool[int(i)] for i in torch.randperm(len(pool), generator=g)[:n_uni].tolist()]
        else:
            uni = [pool[int(i)] for i in torch.randint(0, len(pool), (n_uni,), generator=g).tolist()]
        return hard + uni, [True] * len(hard) + [False] * len(uni)


__all__ = [
    "CausalRecoveryRollout",
    "DAggerMaskMixer",
    "MFBankMaskCarry",
    "RegretReplaySampler",
    "RolloutConfig",
    "RolloutState",
    "carry_state_buffer_names",
    "default_endpoint_trainable",
    "ema_multiview_logits",
    "ema_update_",
    "endpoint_recovery_loss",
    "endpoint_regret",
    "freeze_for_endpoint_training_",
    "gt_to_stride16",
    "get_mfbank_mask_carry",
    "make_ema",
    "mask_to_stride16",
    "patch_walnut_h4k4_mfbank_mask_carry",
    "prepare_for_ddp_",
    "unpatch_walnut_h4k4_mfbank_mask_carry",
    "window_indices",
]
