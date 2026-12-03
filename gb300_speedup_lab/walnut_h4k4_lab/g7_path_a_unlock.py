"""Task G7 Part B-1: reversible drop-in that unlocks fused Path A on the dense L0..L3 blocks under the 5b patch.

Problem (G5-B finding, #2153): `compile_stem` 5b binds `norm2.forward` / `norm2.add_norm` as `_BoundPatchedMethod`
instances. The s15c dispatch `_w13_apply_norm2_mlp_pair` computes

    has_n2_mlp_hooks = _w13_has_hooks_or_custom_fwd(norm2, RMSNorm.forward)      # walker can't see through 5b -> True
                       or "add_norm" in norm2.__dict__                             # inline dict test        -> True
                       or ...

so every block (dense AND GMoE) takes `_gluon_run_unfused_norm2_mlp`: an eager `x_base + mix_delta`, a standalone 5b
RMSNorm, and then `VOSMLP.forward` -> `nvfp4_relu2_mlp(h2, ...)` -- the fused `Add + RMSNorm + NVFP4 ReLU^2 MLP` path
("Path A") never runs on the dense blocks.

Fix (no edits outside `walnut_h4k4_lab/`): on every dense block whose stack is exactly "s15c W13 bm over the Gluon
chain, norm2 wrapped ONLY by stock 5b bound methods", the block's s15c `_W13BoundMethod._fn` is swapped for
`_g7_w13_apply_norm2_mlp_pair`. Per call, if

  * the 5b wrappers on norm2 are stock (5b's own `_patched_rmsnorm_forward` / `_patched_rmsnorm_add_norm`, active
    install token, `_prev_orig is None`, i.e. they wrap the stock class methods), norm2 is exactly `RMSNorm` with
    stock class methods and NO module / global hooks,
  * the MLP / w1 / w2 / block have no hooks or user overrides (same walkers s15c uses),
  * `nvfp4_mlp.can_use_fused_add_rmsnorm_nvfp4_mlp(norm2, mlp, x_base)` holds (training, NVFP4 active -> respects
    the BF16 cooldown toggles), s15c is enabled (`_w13_mxfp8_enabled`, wave13 available) and we are not tracing,

the 5b `forward` / `add_norm` entries are hidden from `norm2.__dict__` for the duration of the dispatch only (the
same "temporarily reveal the underlying method" protocol s15c's `_w13_call_orig_blk` uses for FP8Linears) and the
real chain picks its fused NVFP4 Path A:

  * `_nvfp4_use_gluon_fwd` / `_nvfp4_save_hpre_fp8` unset -> s15c Path A (`_W13FastNVFP4MLPFn`);
  * otherwise (the Walnut H4-K4 config: both set) the s15c layer is skipped via its own `_w13_call_orig_blk` -- its
    only other fused branch is Path B, which would silently swap the NVFP4 MLP for MXFP8 -- and the Gluon opt2 ->
    Gluon v2 -> `VOSHybridBlock._apply_norm2_mlp_pair` chain runs as designed, i.e. opt2's FP8-h_pre fused kernel
    (save_hpre only) or the class Path A `fused_add_rmsnorm_nvfp4_relu2_mlp(..., use_gluon_fwd, save_hpre_fp8)`.

Any other situation (hooks, user overrides, GMoE blocks, eval / no_grad, cooldown, compile tracing) calls the stock
s15c function unchanged. Amax-ring layout: Path A uses ring sites W1/W2/A/DY/DH (0..4), the unfused path additionally
SITE_X (5) for its standalone input; on a Path A -> unfused flip (or unpatch) SITE_X's step-0 seeded bit is cleared
so it re-seeds exactly (`_reseed_site_x`). Path A never calls norm2's methods, so hiding the entries is invisible to 5b; they are put
back in a `finally`. Same NVFP4 recipe (RHT, SR bwd, amax ring, Gluon fwd/bwd, FP8 h_pre) as the unfused path; the
difference is that Add+RMSNorm is fused into the quantizing kernel (fwd: same `x_sum`; MLP output at NVFP4
re-quantization noise; bwd: fused residual-grad accumulation).

Public API: `patch_walnut_h4k4_path_a_unlock(model)`, `unpatch_walnut_h4k4_path_a_unlock(model)`,
`path_a_unlock_report(model, x_ref)`.
"""
from __future__ import annotations

import threading
from contextlib import contextmanager
from typing import Any, Iterator

import torch
import torch.nn as nn

_LOCK = threading.RLock()
_FLAG = "_g7_path_a_unlock"
_BM_SLOT = "_g7_path_a_w13_bm"
_5B_MODULE = "gb300_speedup_lab.compile_stem.fused_resid_add_and_memset_sm103"
_5B_FNS = {"forward": "_patched_rmsnorm_forward", "add_norm": "_patched_rmsnorm_add_norm"}

# Telemetry for tests / benches (python-side counters, no device syncs).
G7_STATS: dict[str, int] = {"unlocked_calls": 0, "fallback_calls": 0}


def _mods():
    from gb300_speedup_lab.fp8_trunk import gluon_mxfp8_s15c_sm103 as s15
    from gb300_speedup_lab.fp8_trunk import gluon_nvfp4_hyena_sm103 as gh
    from second_opt import model as sm
    from second_opt.vos import nvfp4_mlp as nv4m
    from second_opt.vos.models import VOSHybridBlock, VOSMLP

    return s15, gh, sm, nv4m, VOSHybridBlock, VOSMLP


def _has_any_hooks(mod: nn.Module) -> bool:
    return bool(mod._forward_hooks or mod._forward_pre_hooks or mod._backward_hooks or mod._backward_pre_hooks)


def _is_stock_5b_bm(norm2: nn.Module, name: str) -> bool:
    """True iff `norm2.__dict__[name]` is the ACTIVE stock 5b `_BoundPatchedMethod` wrapping the stock class method."""
    bm = norm2.__dict__.get(name)
    if type(bm).__name__ != "_BoundPatchedMethod" or type(bm).__module__ != _5B_MODULE:
        return False
    fn = getattr(bm, "_fn", None)
    if getattr(fn, "__name__", "") != _5B_FNS[name] or getattr(fn, "__module__", "") != _5B_MODULE:
        return False
    if getattr(bm, "_prev_orig", None) is not None:  # 5b stacked over a foreign / user instance method
        return False
    mod_ref = getattr(bm, "_mod_ref", None)
    strong = getattr(bm, "_strong_mod", None)
    owner = strong if strong is not None else (mod_ref() if callable(mod_ref) else None)
    if owner is not norm2:
        return False
    inst = norm2.__dict__.get("_gb300_5b_installed_methods")
    return isinstance(inst, dict) and inst.get(name) is bm


def _norm2_stock_5b_only(norm2: Any) -> bool:
    _s15, _gh, sm, nv4m, _blk, _mlp = _mods()
    if type(norm2) is not sm.RMSNorm:
        return False
    if type(norm2).forward is not sm.RMSNorm.forward or type(norm2).add_norm is not sm.RMSNorm.add_norm:
        return False
    if _has_any_hooks(norm2) or nv4m.has_module_hooks(norm2):
        return False
    return _is_stock_5b_bm(norm2, "forward") and _is_stock_5b_bm(norm2, "add_norm")


def _mlp_stock(blk: nn.Module) -> bool:
    s15, _gh, _sm, _nv4m, _blk, VOSMLP = _mods()
    mlp = getattr(blk, "mlp", None)
    if type(mlp) is not VOSMLP:
        return False
    w1, w2 = getattr(mlp, "w1", None), getattr(mlp, "w2", None)
    return not (
        s15._w13_has_hooks_or_custom_fwd(mlp, VOSMLP.forward)
        or s15._w13_has_hooks_or_custom_fwd(w1, s15._w13_linear_cls_fwd(w1))
        or s15._w13_has_hooks_or_custom_fwd(w2, s15._w13_linear_cls_fwd(w2))
    )


def _stock_w13_bm(blk: nn.Module) -> Any | None:
    s15, *_ = _mods()
    bm = blk.__dict__.get("_apply_norm2_mlp_pair")
    if isinstance(bm, s15._W13BoundMethod) and bm._obj is blk and bm.active:
        return bm
    return None


@contextmanager
def _reveal_norm2(norm2: nn.Module) -> Iterator[None]:
    """Hide the stock 5b `forward` / `add_norm` instance entries for the duration of one dispatch."""
    saved = {k: norm2.__dict__.pop(k) for k in ("forward", "add_norm") if k in norm2.__dict__}
    try:
        yield
    finally:
        for k, v in saved.items():
            norm2.__dict__[k] = v


def _unlock_ok(blk: nn.Module, x_base: Any, mix_delta: Any) -> bool:
    s15, gh, _sm, nv4m, VOSHybridBlock, _mlp = _mods()
    if not bool(blk.__dict__.get(_FLAG, False)):
        return False
    if torch.compiler.is_compiling() or torch.jit.is_scripting():
        return False
    if not (isinstance(x_base, torch.Tensor) and isinstance(mix_delta, torch.Tensor)):
        return False
    if x_base.shape != mix_delta.shape or x_base.dtype != mix_delta.dtype or not x_base.is_cuda:
        return False
    if not getattr(blk, "_w13_mxfp8_enabled", True) or not s15.is_wave13_mxfp8_sm103_available(x_base.device):
        return False
    if gh._gluon_has_global_module_hooks() or _has_any_hooks(blk):
        return False
    norm2 = getattr(blk, "norm2", None)
    if not _norm2_stock_5b_only(norm2) or not _mlp_stock(blk):
        return False
    if gh._gluon_has_custom_method(blk, "_apply_norm2_mlp_pair", VOSHybridBlock):
        return False
    return bool(nv4m.can_use_fused_add_rmsnorm_nvfp4_mlp(norm2, blk.mlp, x_base))


_LAST_PATH_A = "_g7_last_path_a"


def _reseed_site_x(blk: nn.Module) -> None:
    """Path A quantizes the normalized MLP input in-kernel and never touches ring `SITE_X`, which the unfused
    `nvfp4_relu2_mlp` uses for its standalone input. After Path A has run, that site's 4-step window has rotated out,
    so on a Path A -> unfused flip (hook attached mid-run, unpatch, ...) clear its step-0 seeded bit: the next unfused
    call then re-seeds it with an exact amax instead of reading a stale / zero window. Host-only, no device sync."""
    _s15, _gh, _sm, nv4m, _blk, _mlp = _mods()
    ring = getattr(getattr(blk, "mlp", None), "_nvfp4_amax_ring", None)
    if isinstance(ring, torch.Tensor):
        bit = 1 << int(nv4m.SITE_X)
        mask = int(nv4m._RING_SEEDED_MASK.get(nv4m._ring_key(ring), 0))
        if mask & bit:
            nv4m.mark_nvfp4_amax_ring_seeded(ring, mask & ~bit)
    blk.__dict__[_LAST_PATH_A] = False


def _g7_w13_apply_norm2_mlp_pair(self: nn.Module, x_base: torch.Tensor, mix_delta: torch.Tensor, dp: float):
    """Drop-in `_fn` for the block's s15c `_W13BoundMethod` (see module docstring)."""
    s15, *_ = _mods()
    if torch.compiler.is_compiling():  # never unlock / mutate host state while tracing
        return s15._w13_apply_norm2_mlp_pair(self, x_base, mix_delta, dp)
    if not _unlock_ok(self, x_base, mix_delta):
        G7_STATS["fallback_calls"] += 1
        if self.__dict__.get(_LAST_PATH_A, False):
            _reseed_site_x(self)
        return s15._w13_apply_norm2_mlp_pair(self, x_base, mix_delta, dp)
    G7_STATS["unlocked_calls"] += 1
    self.__dict__[_LAST_PATH_A] = True
    mlp = self.mlp
    via_chain = bool(getattr(mlp, "_nvfp4_use_gluon_fwd", False)) or bool(getattr(mlp, "_nvfp4_save_hpre_fp8", False))
    with _reveal_norm2(self.norm2):
        if via_chain:
            # s15c Path A defers on Gluon-fwd / FP8-h_pre MLPs and its Path B would swap NVFP4 -> MXFP8: delegate to
            # the layer below exactly like s15c itself does (opt2 -> Gluon v2 -> class Path A).
            return s15._w13_call_orig_blk(self, "_orig_w13_apply_norm2_mlp_pair", x_base, mix_delta, dp)
        return s15._w13_apply_norm2_mlp_pair(self, x_base, mix_delta, dp)


# =============================================================================
# Reversible patcher
# =============================================================================


def _unwrap(model: nn.Module) -> nn.Module:
    raw = model
    seen: set[int] = set()
    while id(raw) not in seen:
        seen.add(id(raw))
        nxt = getattr(raw, "module", None)
        if not isinstance(nxt, nn.Module):
            nxt = getattr(raw, "_orig_mod", None)
        if not isinstance(nxt, nn.Module):
            break
        raw = nxt
    return raw


def _structurally_eligible(blk: nn.Module) -> bool:
    s15, _gh, _sm, _nv4m, VOSHybridBlock, _mlp = _mods()
    if not isinstance(blk, VOSHybridBlock):
        return False
    bm = _stock_w13_bm(blk)
    if bm is None or bm._fn is not s15._w13_apply_norm2_mlp_pair:
        return False
    return _norm2_stock_5b_only(getattr(blk, "norm2", None)) and _mlp_stock(blk)


def patch_walnut_h4k4_path_a_unlock(model: nn.Module) -> dict[str, Any]:
    """Unlock fused Path A on every structurally eligible dense block (idempotent, reversible).

    Eligibility is re-checked on every call (hooks / overrides attached later, cooldown, eval, compile tracing all
    fall back to the stock s15c dispatch), so patching is safe on any model; ineligible blocks are left untouched.
    """
    raw = _unwrap(model)
    rep: dict[str, Any] = {"blocks": [], "skipped": []}
    with _LOCK:
        for name, blk in raw.named_modules():
            if blk.__dict__.get(_FLAG, False):
                rep["blocks"].append(name)
                continue
            bm = _stock_w13_bm(blk)
            if bm is None:
                continue
            if not _structurally_eligible(blk):
                rep["skipped"].append(name)
                continue
            bm._fn = _g7_w13_apply_norm2_mlp_pair
            blk.__dict__[_BM_SLOT] = bm
            blk.__dict__[_FLAG] = True
            rep["blocks"].append(name)
    rep["n_unlocked"] = len(rep["blocks"])
    return rep


def unpatch_walnut_h4k4_path_a_unlock(model: nn.Module) -> dict[str, Any]:
    s15, *_ = _mods()
    raw = _unwrap(model)
    n = 0
    with _LOCK:
        for blk in raw.modules():
            if _FLAG not in blk.__dict__ and _BM_SLOT not in blk.__dict__ and _LAST_PATH_A not in blk.__dict__:
                continue
            bm = blk.__dict__.pop(_BM_SLOT, None)
            blk.__dict__.pop(_FLAG, None)
            if blk.__dict__.pop(_LAST_PATH_A, False):
                _reseed_site_x(blk)
                blk.__dict__.pop(_LAST_PATH_A, None)
            if bm is not None and bm._fn is _g7_w13_apply_norm2_mlp_pair:
                bm._fn = s15._w13_apply_norm2_mlp_pair
            n += 1
    return {"n_restored": n}


def path_a_unlock_report(model: nn.Module, x_ref: torch.Tensor | None = None) -> list[dict[str, Any]]:
    """Per-block diagnostic: structural eligibility, flag, and (given `x_ref`) the per-call unlock decision."""
    raw = _unwrap(model)
    out = []
    for name, blk in raw.named_modules():
        if _stock_w13_bm(blk) is None and _FLAG not in blk.__dict__:
            continue
        row: dict[str, Any] = {"block": name, "flag": bool(blk.__dict__.get(_FLAG, False)),
                               "norm2_stock_5b_only": _norm2_stock_5b_only(getattr(blk, "norm2", None)),
                               "mlp_stock": _mlp_stock(blk)}
        if x_ref is not None:
            row["unlock_ok"] = _unlock_ok(blk, x_ref, x_ref)
        out.append(row)
    return out
