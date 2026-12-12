#!/usr/bin/env python3
"""Task G13-C: `walnut_fast_stack_v1`, one clean, reversible, refcounted, buried-safe, opt-in entrypoint for every
verified cleanroom 400M H4-K4 drop-in.

    handle = apply_walnut_fast_stack_v1(model, optimizer=None, config=None)
    ...                                    # train / eval
    handle.uninstall()                     # or `with apply_walnut_fast_stack_v1(model): ...`

Layers, in canonical install order (the order of the audited interleaved A/B benches):

| rung    | feature            | module.patcher                                                    | scope    |
|---------|--------------------|-------------------------------------------------------------------|----------|
| +G9     | g4_bwd_dw          | gmoe_bf16_align128_bwd_dw.patch_gmoe_bf16_bwd_dw(dau_mode=exact)   | model    |
| +G9     | g5_elem            | g5_elem_memcpy_fusions.patch_walnut_h4k4_g5_elem_fusions           | model    |
| +G9     | g8_gmoe            | g8_gmoe_gather_opt.patch_walnut_h4k4_g8_gmoe(fp32_wgrad=True)      | model    |
| +G9     | g8_rmsnorm         | g8_rmsnorm_sm103.patch_walnut_h4k4_g8_rmsnorm                      | process  |
| +G9     | g8_gn              | g8_gn_sm103.patch_walnut_h4k4_g8_gn                                | process  |
| +G9     | g8_trunk_bw        | g8_trunk_bw_fusions.patch_walnut_h4k4_g8_trunk_bw                  | model    |
| +G9     | g9_rmsnorm_bwd     | g9_fused_rmsnorm_quant_sm103.patch_walnut_h4k4_g9_rmsnorm_quant    | process  |
| +G11-A  | g11_toeplitz       | g11_kernel_opt_sm103.patch_walnut_h4k4_g11_toeplitz_conv           | process  |
| +G11-A  | g11_sdpa_ws        | g11_sdpa_bprop_sm103.patch_walnut_h4k4_g11_sdpa_bwd_ws             | process  |
| +G12-B  | g12_router_norm    | g12_kernel_opt_sm103.patch_walnut_h4k4_g12_router_norm             | model    |
| +G12-B  | g12_padk           | g12_kernel_opt_sm103.patch_walnut_h4k4_g12_padk_linear             | model    |
| +G12-B  | g12_hyena_prefft   | g12_hyena_prefft_gluon_sm103.patch_walnut_h4k4_g12_hyena_prefft    | process  |
| +G13    | g13_det_norms      | g13_det_muon_zclip_sm103.install_g13_det_muon_zclip (G13-A)       | process  |
| +G13    | g13_kernel_opts    | g13_kernel_opt_sm103.install_g13_kernel_opts (G13-B pt 1: fc1)    | process  |
| +G13    | g13_gmoe_fc1       | g13_gmoe_fc1_gluon_sm103.install_g13_gmoe_fc1 (G13-B GMoE fc1)    | process  |
| +G14    | g14_det_ddp_okls   | g14_det_ddp_cpp_and_okls_sm103 (G14-A C++ det hook + OKLS zero)   | process  |
| +G14    | g14_opt_step       | g14_opt_step_sm103.install_g14_opt_step (G14-B lever 1)           | process  |
| +G14    | g14_gmoe_bwd       | g14_gmoe_bwd_sm103.install_g14_gmoe_bwd (G14-B GO #1+#2 GMoE bwd) | process  |

The `prod` base (dense-trunk stack + G1 ALL + regional compile) is Walnut's own build and is NOT installed here.
G13-A must be installed BEFORE DDP / `register_bf16_zclip_comm_hook`: its deterministic BF16+ZClip comm hook can only
be registered once per DDP model. `verify_ddp_deterministic` / `handle.verify_ddp` enforce this.
G9-B #2 (fused motion-blur / exposure-ramp augmentation) is a data-pipeline helper: it is exported via
`walnut_fast_stack_v1_exports()` and installs nothing.

Composition contract:
* Refcounting is per (model, feature) for model-scoped features and per process for process-scoped ones.
  - Any number of handles may hold a feature. The underlying patcher runs on the first acquire (0 -> 1) and its
    unpatch on the last release (1 -> 0).
  - Handles can therefore be installed and uninstalled in ANY order.
* Canonical layering is maintained. The installed sequence of each scope is always the canonical order restricted
  to the held features, e.g. G8-A always wraps G4, and G8-B2 / G12 router always sit on top of G5's router.
  - Acquiring a feature that belongs below already-installed ones, or releasing one that sits below others,
    unwinds the features above it (reverse order), applies the change, then re-installs them.
  - So per-feature toggles (`handle.uninstall_feature(name)`) never clobber a later layer.
* Model-scoped patchers that were already applied by someone else are detected and treated as external: never
  re-patched, never unpatched by us. This includes the instance methods a `deepcopy` twin inherits.
  - Caveat: the G12-B router / padK patchers keep ONE process-wide refcount across models. With the stack on two
    distinct models A and B, uninstalling A's handle leaves A's G12-B instance patches in place, still exact and
    bit-identical to padK semantics, until B's handle also releases them. The final state is clean.
* Process-scoped patchers are themselves refcounted and buried-safe; our single reference composes with external
  ones.
* `patch_surface_fingerprint()` captures every module-level attribute / class attribute of `second_opt.*` and
  `gb300_speedup_lab.*`, plus every per-module instance attribute and class of the model. After the last
  uninstall the fingerprint is identical to the pre-install one (tested), i.e. zero residue.
  - Exception: a DDP comm hook registered while G13-A was active stays registered. DDP has no unregister, so the
    hook remains deterministic after uninstall. The fingerprint cannot see hook registrations.
* Feature options (`g4_dau_mode`, `g8_fp32_wgrad`, `g11_use_lo`) are pinned at a feature's first install and
  reused on every re-layering re-install. A second handle requesting different options for an installed feature
  raises instead of silently getting the first handle's numerics.

Zero edits to `b300_400m_scratch/` or to any committed module; this file only orchestrates their public patchers.
"""

from __future__ import annotations

import dataclasses
import importlib
import sys
import threading
import types
import weakref
from dataclasses import dataclass
from typing import Any, Callable, Sequence

import torch.nn as nn

_LAB = "second_opt.vos.sm103_speedups."
RUNGS: tuple[str, ...] = ("prod", "g9", "g11a", "g12b", "g13", "g14")
_DET_DDP_FEATURES = ("g13_det_norms", "g14_det_ddp_okls")

# =============================================================================
# 1. Feature registry
# =============================================================================


def _unwrap(model: Any) -> Any:
    m = model
    for _ in range(8):
        nxt = None
        if isinstance(m, nn.Module):
            nxt = m._modules.get("module") if "module" in m._modules else m._modules.get("_orig_mod")
        if not isinstance(nxt, nn.Module):
            return m
        m = nxt
    return m


def _mod(name: str) -> Any:
    return importlib.import_module(name if "." in name else _LAB + name)


def _g12_router_tagged(model: Any, cfg: "WalnutFastStackV1Config") -> bool:
    from second_opt.vos.gmoe.layers import VideoGroupedMoE

    tag = _mod("g12_kernel_opt_sm103")._ROUTER_TAG
    mods = [m for m in _unwrap(model).modules() if isinstance(m, VideoGroupedMoE)]
    if not mods:
        return False
    tagged = [m for m in mods if tag in m.__dict__ and "_g12_router_off" not in m.__dict__]
    if not tagged:
        return False
    if len(tagged) != len(mods):
        raise ValueError(
            f"walnut_fast_stack_v1: partial external 'g12_router_norm' preinstall "
            f"({len(tagged)}/{len(mods)} VideoGroupedMoE patched); patch all or none before applying fast stack"
        )
    return True


def _g12_padk_swapped(model: Any, cfg: "WalnutFastStackV1Config") -> bool:
    m12 = _mod("g12_kernel_opt_sm103")
    cls = m12._G12PadKLinear
    eligible = [m for m in _unwrap(model).modules() if m12._padk_eligible(m)]
    if not eligible:
        return False
    swapped = [m for m in eligible if type(m) is cls]
    if not swapped:
        return False
    if len(swapped) != len(eligible):
        raise ValueError(
            f"walnut_fast_stack_v1: partial external 'g12_padk' preinstall "
            f"({len(swapped)}/{len(eligible)} eligible Linear modules swapped); patch all or none before applying fast stack"
        )
    return True


# Per-submodule refcounts for stack-owned `g4_bwd_dw`, `g8_gmoe`, and `g12_router_norm` patches,
# so distinct model roots sharing submodules each hold counted owned refs without either handle
# stripping the other's live patch on release (while preserving Stage-0 external composition).
_STACK_SUBMOD_REFS: dict[str, dict[int, int]] = {"g4_bwd_dw": {}, "g8_gmoe": {}, "g12_router_norm": {}}
_STACK_SUBMOD_WREFS: dict[str, dict[int, "weakref.ref[Any]"]] = {"g4_bwd_dw": {}, "g8_gmoe": {}, "g12_router_norm": {}}
# Per-model-root acquired submodule weakrefs (kept out of JSON-serializable `reg["reports"]`) so
# unpatching a model root decrements ONLY the exact submodules that root acquired, guarded by root weakref
# against Python `id()` reuse after GC.
_STACK_MODEL_ACQUIRED: dict[str, dict[int, tuple["weakref.ref[Any]", list["weakref.ref[Any]"]]]] = {
    "g4_bwd_dw": {},
    "g8_gmoe": {},
    "g12_router_norm": {},
}


def _prune_stack_submods(feat: str) -> None:
    wrefs = _STACK_SUBMOD_WREFS[feat]
    refs = _STACK_SUBMOD_REFS[feat]
    for mid in [k for k, r in wrefs.items() if r() is None]:
        wrefs.pop(mid, None)
        refs.pop(mid, None)
    acq = _STACK_MODEL_ACQUIRED[feat]
    for rid in [k for k, (mr, _) in acq.items() if mr() is None]:
        acq.pop(rid, None)


def _set_model_acquired(feat: str, model: Any, acquired: list["weakref.ref[Any]"]) -> None:
    root = _unwrap(model)
    _STACK_MODEL_ACQUIRED[feat][id(root)] = (weakref.ref(root), acquired)


def _get_model_acquired(feat: str, model: Any, *, pop: bool = False) -> list["weakref.ref[Any]"] | None:
    root = _unwrap(model)
    entry = _STACK_MODEL_ACQUIRED[feat].pop(id(root), None) if pop else _STACK_MODEL_ACQUIRED[feat].get(id(root))
    if entry is None:
        return None
    mref, acq = entry
    if mref() is not root:
        return None
    return acq


def _unique_submods(model: Any, cls: type) -> list[Any]:
    seen: set[int] = set()
    out: list[Any] = []
    for m in _unwrap(model).modules():
        if isinstance(m, cls) and id(m) not in seen:
            seen.add(id(m))
            out.append(m)
    return out


def _stack_patch_g4(model: Any, optimizer: Any, cfg: "WalnutFastStackV1Config") -> dict[str, Any]:
    from second_opt.vos.gmoe.layers import RoutedExperts

    g4 = _mod("gmoe_bf16_align128_bwd_dw")
    g8 = _mod("g8_gmoe_gather_opt")
    want_mode = str(cfg.g4_dau_mode)
    _prune_stack_submods("g4_bwd_dw")
    mods = _unique_submods(model, RoutedExperts)
    # Phase 1 (atomic validation): verify EVERY RoutedExperts before mutating a single one.
    to_patch: list[Any] = []
    to_ref: list[Any] = []
    for mod in mods:
        mid = id(mod)
        has_g4 = g4._TAG in mod.__dict__
        has_g8 = g8._TAG in mod.__dict__
        stack_rc = _STACK_SUBMOD_REFS["g4_bwd_dw"].get(mid, 0)
        if has_g8 and not has_g4:
            raise ValueError(
                "walnut_fast_stack_v1: cannot install 'g4_bwd_dw' over active 'g8_gmoe' "
                "(would leave 'g8_gmoe' shadowed on RoutedExperts)"
            )
        if has_g4:
            if (not bool(getattr(mod, "_g4_bwd_enabled", True))) or str(getattr(mod, "_g4_dau_mode", "exact")) != want_mode:
                raise ValueError(
                    f"walnut_fast_stack_v1: conflicting 'g4_bwd_dw' options on shared RoutedExperts: "
                    f"requested dau_mode={want_mode!r}, found {getattr(mod, '_g4_dau_mode', None)!r}"
                )
            # Increment stack ref ONLY on stack-owned submodules; leave externally-patched ones external.
            if stack_rc > 0:
                to_ref.append(mod)
        else:
            to_patch.append(mod)
            to_ref.append(mod)
    # Phase 2 (commit): all validations succeeded; apply patches & record acquired submodule refs.
    for mod in to_patch:
        g4.patch_gmoe_bf16_bwd_dw(mod, enabled=True, dau_mode=want_mode)
    acquired: list["weakref.ref[Any]"] = []
    for mod in to_ref:
        mid = id(mod)
        _STACK_SUBMOD_REFS["g4_bwd_dw"][mid] = _STACK_SUBMOD_REFS["g4_bwd_dw"].get(mid, 0) + 1
        _STACK_SUBMOD_WREFS["g4_bwd_dw"][mid] = weakref.ref(mod)
        acquired.append(weakref.ref(mod))
    _set_model_acquired("g4_bwd_dw", model, acquired)
    return {
        "patched_routed_experts": len(to_ref),
        "external_routed_experts": len(mods) - len(to_ref),
        "enabled": True,
        "dau_mode": want_mode,
    }


def _stack_unpatch_g4(model: Any, report: Any, optimizer: Any) -> dict[str, Any]:
    from second_opt.vos.gmoe.layers import RoutedExperts

    g4 = _mod("gmoe_bf16_align128_bwd_dw")
    g8 = _mod("g8_gmoe_gather_opt")
    _prune_stack_submods("g4_bwd_dw")
    acquired = _get_model_acquired("g4_bwd_dw", model, pop=True)
    if acquired is not None:
        mods = [wr() for wr in acquired if wr() is not None]
    else:
        mods = _unique_submods(model, RoutedExperts)
    n = 0
    for mod in mods:
        mid = id(mod)
        rc = _STACK_SUBMOD_REFS["g4_bwd_dw"].get(mid, 0)
        if rc > 1:
            _STACK_SUBMOD_REFS["g4_bwd_dw"][mid] = rc - 1
            continue
        if rc == 1:
            _STACK_SUBMOD_REFS["g4_bwd_dw"].pop(mid, None)
            _STACK_SUBMOD_WREFS["g4_bwd_dw"].pop(mid, None)
            if g4._TAG in mod.__dict__:
                # If g8 is currently wrapped on top of g4 (e.g. shared submodule held by another root),
                # splice g4 cleanly out from beneath g8 without overwriting g8's active `mod.forward`.
                if g8._TAG in mod.__dict__:
                    orig_g4 = mod.__dict__.pop(g4._TAG)
                    cur_g8_orig = mod.__dict__.get(g8._TAG)
                    if isinstance(cur_g8_orig, types.MethodType) and cur_g8_orig.__func__ is g4._g4_routed_experts_forward:
                        mod.__dict__[g8._TAG] = orig_g4
                    mod.__dict__.pop("_g4_bwd_enabled", None)
                    mod.__dict__.pop("_g4_dau_mode", None)
                else:
                    g4.unpatch_gmoe_bf16_bwd_dw(mod)
                n += 1
    return {"unpatched_routed_experts": n}


def _stack_patch_g8(model: Any, optimizer: Any, cfg: "WalnutFastStackV1Config") -> dict[str, Any]:
    from second_opt.vos.gmoe.layers import RoutedExperts

    g8 = _mod("g8_gmoe_gather_opt")
    want_fp32 = bool(cfg.g8_fp32_wgrad)
    _prune_stack_submods("g8_gmoe")
    mods = _unique_submods(model, RoutedExperts)
    # Phase 1 (atomic validation): verify EVERY RoutedExperts before mutating a single one.
    to_patch: list[Any] = []
    to_ref: list[Any] = []
    for mod in mods:
        mid = id(mod)
        has_g8 = g8._TAG in mod.__dict__
        stack_rc = _STACK_SUBMOD_REFS["g8_gmoe"].get(mid, 0)
        if has_g8:
            if not (isinstance(mod.__dict__.get("forward"), types.MethodType)
                    and mod.__dict__["forward"].__func__ is g8._g8_routed_experts_forward):
                raise ValueError(
                    "walnut_fast_stack_v1: shared 'g8_gmoe' is shadowed by an outer forward wrapper"
                )
            if (not bool(getattr(mod, "_g8_enabled", True))) or bool(getattr(mod, "_g8_fp32_wgrad", True)) != want_fp32:
                raise ValueError(
                    f"walnut_fast_stack_v1: conflicting 'g8_gmoe' options on shared RoutedExperts: "
                    f"requested fp32_wgrad={want_fp32!r}, found {getattr(mod, '_g8_fp32_wgrad', None)!r}"
                )
            if stack_rc > 0:
                to_ref.append(mod)
        else:
            to_patch.append(mod)
            to_ref.append(mod)
    # Phase 2 (commit): all validations succeeded; apply patches & record acquired submodule refs.
    for mod in to_patch:
        g8.patch_walnut_h4k4_g8_gmoe(mod, fp32_wgrad=want_fp32)
    acquired: list["weakref.ref[Any]"] = []
    for mod in to_ref:
        mid = id(mod)
        _STACK_SUBMOD_REFS["g8_gmoe"][mid] = _STACK_SUBMOD_REFS["g8_gmoe"].get(mid, 0) + 1
        _STACK_SUBMOD_WREFS["g8_gmoe"][mid] = weakref.ref(mod)
        acquired.append(weakref.ref(mod))
    _set_model_acquired("g8_gmoe", model, acquired)
    return {
        "patched_routed_experts": len(to_ref),
        "external_routed_experts": len(mods) - len(to_ref),
        "enabled": True,
        "fp32_wgrad": want_fp32,
    }


def _stack_unpatch_g8(model: Any, report: Any, optimizer: Any) -> dict[str, Any]:
    from second_opt.vos.gmoe.layers import RoutedExperts

    g8 = _mod("g8_gmoe_gather_opt")
    _prune_stack_submods("g8_gmoe")
    acquired = _get_model_acquired("g8_gmoe", model, pop=True)
    if acquired is not None:
        mods = [wr() for wr in acquired if wr() is not None]
    else:
        mods = _unique_submods(model, RoutedExperts)
    n = 0
    for mod in mods:
        mid = id(mod)
        rc = _STACK_SUBMOD_REFS["g8_gmoe"].get(mid, 0)
        if rc > 1:
            _STACK_SUBMOD_REFS["g8_gmoe"][mid] = rc - 1
            continue
        if rc == 1:
            _STACK_SUBMOD_REFS["g8_gmoe"].pop(mid, None)
            _STACK_SUBMOD_WREFS["g8_gmoe"].pop(mid, None)
            if g8._TAG in mod.__dict__:
                g8.unpatch_walnut_h4k4_g8_gmoe(mod)
                n += 1
    return {"unpatched_routed_experts": n}


def _stack_patch_g12_router(model: Any, optimizer: Any, cfg: "WalnutFastStackV1Config") -> dict[str, Any]:
    from second_opt.vos.gmoe.layers import VideoGroupedMoE

    g12 = _mod("g12_kernel_opt_sm103")
    _prune_stack_submods("g12_router_norm")
    rep = g12.patch_walnut_h4k4_g12_router_norm(model)
    mods = _unique_submods(model, VideoGroupedMoE)
    acquired: list["weakref.ref[Any]"] = []
    for mod in mods:
        mid = id(mod)
        _STACK_SUBMOD_REFS["g12_router_norm"][mid] = _STACK_SUBMOD_REFS["g12_router_norm"].get(mid, 0) + 1
        _STACK_SUBMOD_WREFS["g12_router_norm"][mid] = weakref.ref(mod)
        acquired.append(weakref.ref(mod))
    _set_model_acquired("g12_router_norm", model, acquired)
    return rep


def _stack_unpatch_g12_router(model: Any, report: Any, optimizer: Any) -> dict[str, Any]:
    g12 = _mod("g12_kernel_opt_sm103")
    _prune_stack_submods("g12_router_norm")
    rep = g12.unpatch_walnut_h4k4_g12_router_norm(model)
    acquired = _get_model_acquired("g12_router_norm", model, pop=True) or ()
    for wr in acquired:
        mod = wr()
        if mod is None:
            continue
        mid = id(mod)
        rc = _STACK_SUBMOD_REFS["g12_router_norm"].get(mid, 0)
        if rc > 1:
            _STACK_SUBMOD_REFS["g12_router_norm"][mid] = rc - 1
        else:
            _STACK_SUBMOD_REFS["g12_router_norm"].pop(mid, None)
            _STACK_SUBMOD_WREFS["g12_router_norm"].pop(mid, None)
    return rep


def _g4_external(model: Any, cfg: "WalnutFastStackV1Config") -> bool:
    from second_opt.vos.gmoe.layers import RoutedExperts

    _prune_stack_submods("g4_bwd_dw")
    tag = _mod("gmoe_bf16_align128_bwd_dw")._TAG
    mods = _unique_submods(model, RoutedExperts)
    if not mods:
        return False
    tagged = [m for m in mods if tag in m.__dict__]
    if not tagged:
        return False
    stack_mods = [m for m in tagged if _STACK_SUBMOD_REFS["g4_bwd_dw"].get(id(m), 0) > 0]
    ext_mods = [m for m in tagged if _STACK_SUBMOD_REFS["g4_bwd_dw"].get(id(m), 0) == 0]
    unpatched = [m for m in mods if tag not in m.__dict__]
    want_mode = str(cfg.g4_dau_mode)
    bad = [
        (bool(getattr(m, "_g4_bwd_enabled", True)), str(getattr(m, "_g4_dau_mode", "exact")))
        for m in tagged
        if (not bool(getattr(m, "_g4_bwd_enabled", True))) or str(getattr(m, "_g4_dau_mode", "exact")) != want_mode
    ]
    if bad:
        kind = "external" if not stack_mods else "shared"
        raise ValueError(
            f"walnut_fast_stack_v1: incompatible {kind} 'g4_bwd_dw' preinstall: "
            f"requested (enabled=True, dau_mode={want_mode!r}), found {sorted(set(bad))}"
        )
    if ext_mods and unpatched:
        raise ValueError(
            f"walnut_fast_stack_v1: partial external 'g4_bwd_dw' preinstall "
            f"({len(tagged)}/{len(mods)} RoutedExperts patched); patch all or none before applying fast stack"
        )
    # If ANY RoutedExperts on this root is stack-owned, return False so this root acquires counted
    # stack references on all stack-owned/unpatched experts while leaving external experts untouched.
    if stack_mods:
        return False
    return True


def _g8_external(model: Any, cfg: "WalnutFastStackV1Config") -> bool:
    from second_opt.vos.gmoe.layers import RoutedExperts

    _prune_stack_submods("g8_gmoe")
    g8 = _mod("g8_gmoe_gather_opt")
    tag = g8._TAG
    mods = _unique_submods(model, RoutedExperts)
    if not mods:
        return False
    tagged = [m for m in mods if tag in m.__dict__]
    if not tagged:
        return False
    stack_mods = [m for m in tagged if _STACK_SUBMOD_REFS["g8_gmoe"].get(id(m), 0) > 0]
    ext_mods = [m for m in tagged if _STACK_SUBMOD_REFS["g8_gmoe"].get(id(m), 0) == 0]
    unpatched = [m for m in mods if tag not in m.__dict__]
    # Verify g8 is actually the active outermost forward (not shadowed beneath an outer g4 or foreign wrapper).
    shadowed = [
        m for m in tagged
        if not (isinstance(m.__dict__.get("forward"), types.MethodType)
                and m.__dict__["forward"].__func__ is g8._g8_routed_experts_forward)
    ]
    if shadowed:
        kind = "external" if not stack_mods else "shared"
        raise ValueError(
            f"walnut_fast_stack_v1: {kind} 'g8_gmoe' is shadowed by an outer forward wrapper on "
            f"{len(shadowed)}/{len(tagged)} RoutedExperts; unpatch or install in canonical order (g4 then g8)"
        )
    want_fp32 = bool(cfg.g8_fp32_wgrad)
    bad = [
        (bool(getattr(m, "_g8_enabled", True)), bool(getattr(m, "_g8_fp32_wgrad", True)))
        for m in tagged
        if (not bool(getattr(m, "_g8_enabled", True))) or bool(getattr(m, "_g8_fp32_wgrad", True)) != want_fp32
    ]
    if bad:
        kind = "external" if not stack_mods else "shared"
        raise ValueError(
            f"walnut_fast_stack_v1: incompatible {kind} 'g8_gmoe' preinstall: "
            f"requested (enabled=True, fp32_wgrad={want_fp32!r}), found {sorted(set(bad))}"
        )
    if ext_mods and unpatched:
        raise ValueError(
            f"walnut_fast_stack_v1: partial external 'g8_gmoe' preinstall "
            f"({len(tagged)}/{len(mods)} RoutedExperts patched); patch all or none before applying fast stack"
        )
    # If ANY RoutedExperts on this root is stack-owned, return False so this root acquires counted
    # stack references on all stack-owned/unpatched experts while leaving external experts untouched.
    if stack_mods:
        return False
    return True


def _g5_external(model: Any, cfg: "WalnutFastStackV1Config") -> bool:
    from second_opt.vos.gmoe.layers import SwiGLUMLP, VideoGroupedMoE

    raw = _unwrap(model)
    g5 = _mod("g5_elem_memcpy_fusions")
    g4 = _mod("gmoe_bf16_align128_bwd_dw")
    g5_cfg = raw.__dict__.get("_g5_patch_cfg")
    if g5_cfg is not None:
        # Verify LIVE process-wide patch state (rejects deep-copied models after unpatch AND detached live hooks!).
        if bool(g5_cfg.get("g4_empty_expert_zero", False)):
            g4_orig = g5._GLOBAL_STATE.get("g4_orig")
            cur_gmm_k = getattr(g4, "_gmm_k", None)
            g4_live = (
                int(g5._GLOBAL_STATE.get("g4_refs", 0)) > 0
                and g4_orig is not None
                and cur_gmm_k is g5._g5_gmm_k
                and cur_gmm_k is not g4_orig
            )
            if not g4_live:
                raise ValueError(
                    f"walnut_fast_stack_v1: stale external 'g5_elem' preinstall: "
                    f"g4_empty_expert_zero process hook is no longer active "
                    f"(g4_refs={g5._GLOBAL_STATE.get('g4_refs', 0)}, hooked={cur_gmm_k is g5._g5_gmm_k})"
                )
        if int(g5_cfg.get("g1_no_materialize", -1)) > 0:
            g1_orig = g5._GLOBAL_STATE.get("g1_orig") or {}
            g1_live = int(g5._GLOBAL_STATE.get("g1_refs", 0)) > 0 and bool(g1_orig)
            if g1_live:
                try:
                    g1_mod = _mod("hyena_a_to_h_and_seam_fusions")
                    g1_live = all(
                        getattr(getattr(getattr(g1_mod, nm, None), "_setup_context_fn", None), "_g5_wrapped", None) is fn
                        for nm, fn in g1_orig.items()
                    )
                except Exception:
                    g1_live = False
            if not g1_live:
                raise ValueError(
                    f"walnut_fast_stack_v1: stale external 'g5_elem' preinstall: "
                    f"g1_no_materialize process hook is no longer active (g1_refs={g5._GLOBAL_STATE.get('g1_refs', 0)})"
                )
        gmoe_mods = [m for m in raw.modules() if isinstance(m, VideoGroupedMoE)]
        if gmoe_mods:
            tagged_r = [
                m for m in gmoe_mods
                if (g5._ROUTER_TAG in m.__dict__) and bool(getattr(m, "_g5_router_enabled", True))
            ]
            if len(tagged_r) != len(gmoe_mods) or not bool(g5_cfg.get("g4_empty_expert_zero", False)):
                raise ValueError(
                    f"walnut_fast_stack_v1: incompatible external 'g5_elem' preinstall on GMoE model: "
                    f"router_cast_active={len(tagged_r)}/{len(gmoe_mods)}, "
                    f"g4_empty_expert_zero={g5_cfg.get('g4_empty_expert_zero')!r}, cfg={g5_cfg}"
                )
        else:
            swiglu_mods = [m for m in raw.modules() if isinstance(m, SwiGLUMLP) and type(m).forward is SwiGLUMLP.forward]
            if swiglu_mods:
                tagged_s = [m for m in swiglu_mods if g5._SWIGLU_TAG in m.__dict__]
                if len(tagged_s) != len(swiglu_mods) or int(g5_cfg.get("swiglu", 0)) < len(swiglu_mods):
                    raise ValueError(
                        f"walnut_fast_stack_v1: ineffective external 'g5_elem' preinstall on SwiGLUMLP model: "
                        f"patched={len(tagged_s)}/{len(swiglu_mods)}, cfg={g5_cfg}"
                    )
            else:
                any_active = bool(
                    int(g5_cfg.get("swiglu", 0)) > 0
                    or int(g5_cfg.get("router_cast", 0)) > 0
                    or bool(g5_cfg.get("g4_empty_expert_zero", False))
                    or int(g5_cfg.get("g1_no_materialize", -1)) > 0
                    or int(g5_cfg.get("norm2_add_norm", 0)) > 0
                    or bool(g5_cfg.get("g1_below_5b_scope"))
                )
                if not any_active:
                    raise ValueError(
                        f"walnut_fast_stack_v1: ineffective external 'g5_elem' preinstall (all components disabled): {g5_cfg}"
                    )
        return True
    if any(
        (g5._SWIGLU_TAG in m.__dict__) or (g5._ROUTER_TAG in m.__dict__)
        for m in raw.modules()
    ):
        raise ValueError(
            "walnut_fast_stack_v1: partial external 'g5_elem' preinstall detected on submodules "
            "without root '_g5_patch_cfg'; patch whole model or unpatch submodules before applying fast stack"
        )
    return False


def _g8_trunk_bw_external(model: Any, cfg: "WalnutFastStackV1Config") -> bool:
    from second_opt.vos.gmoe.layers import VideoGroupedMoE

    raw = _unwrap(model)
    b2 = _mod("g8_trunk_bw_fusions")
    g5 = _mod("g5_elem_memcpy_fusions")
    b2_cfg = raw.__dict__.get(b2._CFG)
    if b2_cfg is not None:
        total_active = (
            int(b2_cfg.get("norm2_add_norm", 0))
            + int(b2_cfg.get("router_cast_fork", 0))
            + int(b2_cfg.get("gmoe_dual_linear", 0))
            + int(b2_cfg.get("slim_walker_add_norm", 0))
        )
        gmoe_mods = [m for m in raw.modules() if isinstance(m, VideoGroupedMoE)]
        eligible_n2 = [
            b for b in raw.modules()
            if g5._norm2_only_5b_wrapped(getattr(b, "norm2", None))
            and hasattr(b, "_apply_norm2_mlp_pair")
        ]
        if total_active <= 0:
            raise ValueError(
                f"walnut_fast_stack_v1: ineffective external 'g8_trunk_bw' preinstall (0 active components): {b2_cfg}"
            )
        if gmoe_mods:
            tagged_r = [m for m in gmoe_mods if b2._ROUTER_TAG in m.__dict__]
            if len(tagged_r) != len(gmoe_mods) or int(b2_cfg.get("router_cast_fork", 0)) < len(gmoe_mods):
                raise ValueError(
                    f"walnut_fast_stack_v1: incompatible external 'g8_trunk_bw' preinstall: canonical stack requires "
                    f"router_cast_fork on {len(gmoe_mods)} VideoGroupedMoE modules, found {len(tagged_r)} ({b2_cfg})"
                )
        want_impl = "g8" if (bool(cfg.g8_rmsnorm) and b2._g8rms() is not None) else "5b"
        if eligible_n2:
            tagged_n2 = [b for b in eligible_n2 if b2._N2_FLAG in b.__dict__]
            if (
                len(tagged_n2) != len(eligible_n2)
                or int(b2_cfg.get("norm2_add_norm", 0)) < len(eligible_n2)
                or int(b2._N2_STATE.get("refs", 0)) <= 0
                or str(b2_cfg.get("norm2_impl", "")) != want_impl
            ):
                raise ValueError(
                    f"walnut_fast_stack_v1: incompatible external 'g8_trunk_bw' preinstall: canonical stack requires "
                    f"norm2_add_norm (impl={want_impl!r}) on {len(eligible_n2)} eligible trunk blocks, "
                    f"found tagged={len(tagged_n2)}, n2_refs={b2._N2_STATE.get('refs', 0)}, cfg={b2_cfg}"
                )
        elif int(b2_cfg.get("norm2_add_norm", 0)) > 0:
            if str(b2_cfg.get("norm2_impl", "")) != want_impl or int(b2._N2_STATE.get("refs", 0)) <= 0:
                raise ValueError(
                    f"walnut_fast_stack_v1: incompatible external 'g8_trunk_bw' norm2_impl="
                    f"{b2_cfg.get('norm2_impl')!r} (refs={b2._N2_STATE.get('refs', 0)}), expected {want_impl!r}"
                )
        return True
    if any(
        (b2._ROUTER_TAG in m.__dict__) or (b2._PROJ_TAG in m.__dict__) or (b2._FC1_TAG in m.__dict__)
        for m in raw.modules()
    ):
        raise ValueError(
            "walnut_fast_stack_v1: partial external 'g8_trunk_bw' preinstall detected on submodules "
            "without root patch config; patch whole model or unpatch submodules before applying fast stack"
        )
    return False


@dataclass(frozen=True)
class FeatureSpec:
    name: str
    rung: str
    scope: str                                          # "model" | "process"
    patch: Callable[[Any, Any, "WalnutFastStackV1Config"], Any]
    unpatch: Callable[[Any, Any, Any], Any]             # (model, report, optimizer)
    modules: tuple[str, ...] = ()                       # modules to import for availability / fingerprinting
    external: Callable[[Any, "WalnutFastStackV1Config"], bool] | None = None  # model-scope: already applied externally?
    optional: bool = False                              # G13 lanes: skipped (reported) when not available
    doc: str = ""
    opts: tuple[str, ...] = ()                          # config attributes this patcher reads (pinned at 0 -> 1)

    def available(self) -> tuple[bool, str]:
        for m in self.modules:
            try:
                _mod(m)
            except Exception as e:  # noqa: BLE001 - availability probe
                return False, f"{m}: {type(e).__name__}: {e}"[:300]
        return True, ""


def _g13a_call(fn_names: Sequence[str]) -> Callable[..., Any]:
    """Resolve the first existing public function of the G13-A module (API posted by @loss-corr-kernels)."""
    def call(model: Any, optimizer: Any, cfg: Any) -> Any:
        m = _mod("g13_det_muon_zclip_sm103")
        for n in fn_names:
            fn = getattr(m, n, None)
            if callable(fn):
                return _call_flex(fn, model=model, optimizer=optimizer)
        raise RuntimeError(f"g13_det_muon_zclip_sm103 exposes none of {list(fn_names)}")
    return call


def _g13b_call(fn_names: Sequence[str]) -> Callable[..., Any]:
    def call(model: Any, optimizer: Any, cfg: Any) -> Any:
        m = _mod("g13_kernel_opt_sm103")
        for n in fn_names:
            fn = getattr(m, n, None)
            if callable(fn):
                return _call_flex(fn, model=model, optimizer=optimizer)
        raise RuntimeError(f"g13_kernel_opt_sm103 exposes none of {list(fn_names)}")
    return call


def _g14a_patch(model: Any, optimizer: Any, cfg: Any) -> Any:
    m = _mod("g14_det_ddp_cpp_and_okls_sm103")
    rep = {"refs": m.install_g14_det_ddp_cpp_and_okls()}
    if optimizer is not None:                          # buffers allocated before install: zero their NaN payloads
        try:
            rep["okls_staging_zeroed"] = m.zero_init_okls_staging_buffers(optimizer)
        except BaseException:
            m.uninstall_g14_det_ddp_cpp_and_okls()
            raise
    return rep


def _call_flex(fn: Callable[..., Any], **kw: Any) -> Any:
    """Call `fn` with whichever of the keyword arguments it accepts (positional-or-keyword or **kwargs)."""
    import inspect

    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return fn()
    params = sig.parameters
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return fn(**kw)
    use = {k: v for k, v in kw.items() if k in params}
    return fn(**use)


def _stack_unpatch_beneath_outer_routers(
    model: Any, unpatch_fn: Callable[[Any], Any], *, peel_g8: bool = False,
) -> Any:
    """Unpatch a lower router-wrapping feature (`g5_elem` / `g8_trunk_bw`) cleanly even when another model root
    currently holds outer `g12_router_norm` (and, when unpatching `g5_elem`, outer `g8_trunk_bw`) on a shared
    `VideoGroupedMoE` submodule."""
    from second_opt.vos.gmoe.layers import VideoGroupedMoE

    g12 = _mod("g12_kernel_opt_sm103")
    g8t = _mod("g8_trunk_bw_fusions") if peel_g8 else None
    peeled_g12: list[Any] = []
    peeled_g8: list[Any] = []
    for mod in _unique_submods(model, VideoGroupedMoE):
        cur = mod.__dict__.get("_router_logits")
        if (g12._ROUTER_TAG in mod.__dict__
                and isinstance(cur, types.MethodType)
                and cur.__func__ is g12._g12_router_logits):
            prev = mod.__dict__.pop(g12._ROUTER_TAG)
            if isinstance(prev, types.MethodType) and prev.__self__ is mod and prev.__func__ is type(mod)._router_logits:
                mod.__dict__.pop("_router_logits", None)
            else:
                mod._router_logits = prev
            peeled_g12.append(mod)
        if g8t is not None:
            cur = mod.__dict__.get("_router_logits")
            if (g8t._ROUTER_TAG in mod.__dict__
                    and isinstance(cur, types.MethodType)
                    and cur.__func__ is g8t._g8b2_router_logits):
                prev_g8 = mod.__dict__.pop(g8t._ROUTER_TAG)
                if prev_g8 is None:
                    mod.__dict__.pop("_router_logits", None)
                else:
                    mod.__dict__["_router_logits"] = prev_g8
                peeled_g8.append(mod)
    try:
        return unpatch_fn(model)
    finally:
        for mod in peeled_g8:
            mod.__dict__[g8t._ROUTER_TAG] = mod.__dict__.get("_router_logits", None)
            mod._router_logits = types.MethodType(g8t._g8b2_router_logits, mod)
        for mod in peeled_g12:
            mod.__dict__[g12._ROUTER_TAG] = mod._router_logits
            mod._router_logits = types.MethodType(g12._g12_router_logits, mod)


def _features() -> tuple[FeatureSpec, ...]:
    return (
        FeatureSpec(
            "g4_bwd_dw", "g9", "model",
            patch=_stack_patch_g4,
            unpatch=_stack_unpatch_g4,
            modules=("gmoe_bf16_align128_bwd_dw",),
            external=_g4_external,
            doc="G4/G9-A GMoE BF16 CUTLASS grouped_mm bwd (exact dAu) + TMA FP32 wgrad", opts=("g4_dau_mode",)),
        FeatureSpec(
            "g5_elem", "g9", "model",
            patch=lambda m, o, c: _mod("g5_elem_memcpy_fusions").patch_walnut_h4k4_g5_elem_fusions(m),
            unpatch=lambda m, r, o: _stack_unpatch_beneath_outer_routers(
                m, _mod("g5_elem_memcpy_fusions").unpatch_walnut_h4k4_g5_elem_fusions, peel_g8=True,
            ),
            modules=("g5_elem_memcpy_fusions",),
            external=_g5_external,
            doc="G5-B bit-identical BF16 elementwise / memcpy fusions (SwiGLU, router cast, G4 empty-expert, G1)"),
        FeatureSpec(
            "g8_gmoe", "g9", "model",
            patch=_stack_patch_g8,
            unpatch=_stack_unpatch_g8,
            modules=("g8_gmoe_gather_opt",),
            external=_g8_external,
            doc="G8-A/G9-A GMoE TMA dAu/dSwiGLU split, fc2, combine + FP32 wgrad", opts=("g8_fp32_wgrad",)),
        FeatureSpec(
            "g8_rmsnorm", "g9", "process",
            patch=lambda m, o, c: _mod("g8_rmsnorm_sm103").patch_walnut_h4k4_g8_rmsnorm(m),
            unpatch=lambda m, r, o: _mod("g8_rmsnorm_sm103").unpatch_walnut_h4k4_g8_rmsnorm(m),
            modules=("g8_rmsnorm_sm103",), doc="G8-B1 bit-exact pipelined RMSNorm"),
        FeatureSpec(
            "g8_gn", "g9", "process",
            patch=lambda m, o, c: _mod("g8_gn_sm103").patch_walnut_h4k4_g8_gn(m),
            unpatch=lambda m, r, o: _mod("g8_gn_sm103").unpatch_walnut_h4k4_g8_gn(),
            modules=("g8_gn_sm103",), doc="G8-B1 NHWC GroupNorm+GELU (FP32 dz)"),
        FeatureSpec(
            "g8_trunk_bw", "g9", "model",
            patch=lambda m, o, c: _mod("g8_trunk_bw_fusions").patch_walnut_h4k4_g8_trunk_bw(
                m, norm2_add_norm=True, norm2_impl=("g8" if c.g8_rmsnorm else "5b"), router_cast_fork=True,
            ),
            unpatch=lambda m, r, o: _stack_unpatch_beneath_outer_routers(
                m, _mod("g8_trunk_bw_fusions").unpatch_walnut_h4k4_g8_trunk_bw, peel_g8=False,
            ),
            modules=("g8_trunk_bw_fusions",),
            external=_g8_trunk_bw_external,
            doc="G8-B2 forward-bit-exact trunk residual-add + router-fork fusions", opts=("g8_rmsnorm",)),
        FeatureSpec(
            "g9_rmsnorm_bwd", "g9", "process",
            patch=lambda m, o, c: _mod("g9_fused_rmsnorm_quant_sm103").patch_walnut_h4k4_g9_rmsnorm_quant(m),
            unpatch=lambda m, r, o: _mod("g9_fused_rmsnorm_quant_sm103").unpatch_walnut_h4k4_g9_rmsnorm_quant(),
            modules=("g9_fused_rmsnorm_quant_sm103",), doc="G9-B #1 bit-exact pipelined RMSNorm multi-bwd"),
        FeatureSpec(
            "g11_toeplitz", "g11a", "process",
            patch=lambda m, o, c: _mod("g11_kernel_opt_sm103").patch_walnut_h4k4_g11_toeplitz_conv(m, use_lo=c.g11_use_lo),
            unpatch=lambda m, r, o: _mod("g11_kernel_opt_sm103").unpatch_walnut_h4k4_g11_toeplitz_conv(m),
            modules=("g11_kernel_opt_sm103",), doc="G11-A 3D-TMA Toeplitz Hyena 2D conv", opts=("g11_use_lo",)),
        FeatureSpec(
            "g11_sdpa_ws", "g11a", "process",
            patch=lambda m, o, c: _mod("g11_sdpa_bprop_sm103").patch_walnut_h4k4_g11_sdpa_bwd_ws(m),
            unpatch=lambda m, r, o: _mod("g11_sdpa_bprop_sm103").unpatch_walnut_h4k4_g11_sdpa_bwd_ws(m),
            modules=("g11_sdpa_bprop_sm103",), doc="G11-A cuDNN FP8 SDPA bprop STAGES=2 workspace"),
        FeatureSpec(
            # Per-module refcounted in `g12_kernel_opt_sm103` + tracked in `_STACK_SUBMOD_REFS["g12_router_norm"]`
            # so external G12 refs remain distinguishable from this model's own unwindable stack ref.
            "g12_router_norm", "g12b", "model",
            patch=_stack_patch_g12_router,
            unpatch=_stack_unpatch_g12_router,
            modules=("g12_kernel_opt_sm103",),
            doc="G12-B fused router per-group RMSNorm x affine"),
        FeatureSpec(
            # Per-module refcounted in `g12_kernel_opt_sm103`: always acquire/release a real handle ref.
            "g12_padk", "g12b", "model",
            patch=lambda m, o, c: _mod("g12_kernel_opt_sm103").patch_walnut_h4k4_g12_padk_linear(m),
            unpatch=lambda m, r, o: _mod("g12_kernel_opt_sm103").unpatch_walnut_h4k4_g12_padk_linear(m),
            modules=("g12_kernel_opt_sm103",),
            doc="G12-B misaligned-K zero-pad Linear"),
        FeatureSpec(
            "g12_hyena_prefft", "g12b", "process",
            patch=lambda m, o, c: _mod("g12_hyena_prefft_gluon_sm103").patch_walnut_h4k4_g12_hyena_prefft(m),
            unpatch=lambda m, r, o: _mod("g12_hyena_prefft_gluon_sm103").unpatch_walnut_h4k4_g12_hyena_prefft(m),
            modules=("g12_hyena_prefft_gluon_sm103",), doc="G12-B Gluon explicit-layout Hyena dw1d QK bwd"),
        FeatureSpec(
            "g13_det_norms", "g13", "process",
            patch=_g13a_call(("install_g13_det_muon_zclip", "patch_walnut_h4k4_g13_det_muon_zclip")),
            unpatch=lambda m, r, o: _g13a_call(("uninstall_g13_det_muon_zclip", "unpatch_walnut_h4k4_g13_det_muon_zclip"))(m, o, None),
            modules=("g13_det_muon_zclip_sm103",), optional=True,
            doc="G13-A deterministic 2-pass NorMuon / fused_zclip norm reductions (replica bit-identity)"),
        FeatureSpec(
            "g13_kernel_opts", "g13", "process",
            patch=_g13b_call(("install_g13_kernel_opts", "patch_walnut_h4k4_g13")),
            unpatch=lambda m, r, o: _g13b_call(("uninstall_g13_kernel_opts", "unpatch_walnut_h4k4_g13"))(m, o, None),
            modules=("g13_kernel_opt_sm103",), optional=True, doc="G13-B pt 1: bit-exact NVFP4 dense fc1 Gluon kernel"),
        FeatureSpec(
            "g13_gmoe_fc1", "g13", "process",
            patch=lambda m, o, c: _call_flex(_mod("g13_gmoe_fc1_gluon_sm103").install_g13_gmoe_fc1, model=m),
            unpatch=lambda m, r, o: _call_flex(_mod("g13_gmoe_fc1_gluon_sm103").uninstall_g13_gmoe_fc1, model=m),
            modules=("g13_gmoe_fc1_gluon_sm103",), optional=True,
            doc="G13-B GMoE gather_fc1_swiglu persistent warp-specialized Gluon kernel (bit-exact)"),
        FeatureSpec(
            "g14_det_ddp_okls", "g14", "process",
            patch=_g14a_patch,
            unpatch=lambda m, r, o: _mod("g14_det_ddp_cpp_and_okls_sm103").uninstall_g14_det_ddp_cpp_and_okls(),
            modules=("g14_det_ddp_cpp_and_okls_sm103",), optional=True,
            doc="G14-A C++ load_inline deterministic DDP BF16 ZClip hook + OKLS staging-buffer zero-init"),
        FeatureSpec(
            "g14_opt_step", "g14", "process",
            patch=lambda m, o, c: _call_flex(_mod("g14_opt_step_sm103").install_g14_opt_step, model=m, optimizer=o),
            unpatch=lambda m, r, o: _call_flex(_mod("g14_opt_step_sm103").uninstall_g14_opt_step, model=m, optimizer=o),
            modules=("g14_opt_step_sm103",), optional=True,
            doc="G14-B lever 1: bit-exact Gluon tcgen05 batched SYRK / NS-poly + fused bias-prop (optimizer phase)"),
        FeatureSpec(
            # Swaps `g8_gmoe_gather_opt._bwd_v2_impl` (looked up at call time by G8's custom op) -> composes with the
            # model-scoped g8_gmoe patch in any order; passthrough to the recorded original off G8's fast path.
            "g14_gmoe_bwd", "g14", "process",
            patch=lambda m, o, c: _call_flex(_mod("g14_gmoe_bwd_sm103").install_g14_gmoe_bwd, model=m),
            unpatch=lambda m, r, o: _call_flex(_mod("g14_gmoe_bwd_sm103").uninstall_g14_gmoe_bwd, model=m),
            modules=("g14_gmoe_bwd_sm103",), optional=True,
            doc="G14-B GO #1+#2: bit-exact GMoE routed-expert bwd (cp.async-gather dau32 + K-grouped gather wgrad v2)"),
    )


FEATURES: tuple[FeatureSpec, ...] = _features()
FEATURE_BY_NAME: dict[str, FeatureSpec] = {f.name: f for f in FEATURES}
CANON: tuple[str, ...] = tuple(f.name for f in FEATURES)


@dataclass
class WalnutFastStackV1Config:
    """Per-feature toggles (True = install) + patcher options. `"auto"` (G13 lanes) = install iff available.
    Default = every audited layer (G9 .. G13 .. G14-A, G14-B lever 1, G14-B GMoE bwd: 18 features) = `walnut_fast_stack_v1`."""

    g4_bwd_dw: bool = True
    g5_elem: bool = True
    g8_gmoe: bool = True
    g8_rmsnorm: bool = True
    g8_gn: bool = True
    g8_trunk_bw: bool = True
    g9_rmsnorm_bwd: bool = True
    g11_toeplitz: bool = True
    g11_sdpa_ws: bool = True
    g12_router_norm: bool = True
    g12_padk: bool = True
    g12_hyena_prefft: bool = True
    # G13 lanes (G13-A deterministic norms, G13-B NVFP4 fc1, G13-B GMoE fc1) are on by default. Explicit True:
    # a missing module raises instead of being skipped silently.
    g13_det_norms: bool | str = True
    g13_kernel_opts: bool | str = True
    g13_gmoe_fc1: bool | str = True
    # G14 lanes: G14-A, G14-B lever 1 and G14-B GO #1+#2 are dual-audited -> on by default
    g14_det_ddp_okls: bool | str = True
    g14_opt_step: bool | str = True
    # G14-B GO #1+#2 GMoE bwd (dual-passed #2512 / #2513) -> on by default
    g14_gmoe_bwd: bool | str = True
    # options
    g4_dau_mode: str = "exact"
    g8_fp32_wgrad: bool = True
    g11_use_lo: bool = False

    @classmethod
    def up_to_rung(cls, rung: str, **overrides: Any) -> "WalnutFastStackV1Config":
        """Cumulative ladder config: every feature whose rung is <= `rung` (`prod` = nothing)."""
        if rung not in RUNGS:
            raise ValueError(f"rung must be one of {RUNGS}, got {rung!r}")
        lim = RUNGS.index(rung)
        kw: dict[str, Any] = {f.name: (RUNGS.index(f.rung) <= lim) and (f.rung != "prod") for f in FEATURES}
        for f in FEATURES:
            if f.optional and kw[f.name]:
                kw[f.name] = "auto"
        kw.update(overrides)
        return cls(**kw)

    def wanted(self) -> list[str]:
        return [n for n in CANON if getattr(self, n) not in (False, None)]


# =============================================================================
# 2. Refcounted, canonically-ordered registry
# =============================================================================

_LOCK = threading.RLock()
_PROC: dict[str, Any] = {"refs": {}, "installed": [], "reports": {}}
_REG_KEY = "_g13_fast_stack_v1_reg"


def _new_reg(owner: int) -> dict[str, Any]:
    return {"refs": {}, "installed": [], "reports": {}, "external": set(), "opts": {}, "failed": set(), "owner": owner}


def _model_reg(model: Any) -> dict[str, Any]:
    """Per-model registry. A registry whose `owner` is another object came along with `copy.deepcopy(model)` (e.g.
    an EMA twin). The copy keeps the patched instance methods, but no handle owns that registry. It is replaced by a
    fresh one (flagged `copied_from`), so the copy's inherited patches are detected as external and never unpatched
    by the stack."""
    raw = _unwrap(model)
    reg = raw.__dict__.get(_REG_KEY)
    if reg is None or reg.get("owner") != id(raw):
        old = reg
        reg = _new_reg(id(raw))
        if old is not None:
            reg["copied_from"] = old.get("owner")
        raw.__dict__[_REG_KEY] = reg
    return reg


class _OptsCfg:
    """`cfg` view with the feature options pinned at that feature's 0 -> 1 install."""

    def __init__(self, cfg: Any, pinned: dict[str, Any]) -> None:
        self._cfg, self._pinned = cfg, pinned

    def __getattr__(self, k: str) -> Any:
        if k in self._pinned:
            return self._pinned[k]
        return getattr(self._cfg, k)


def _feature_opts(spec: FeatureSpec, cfg: Any) -> dict[str, Any]:
    return {k: getattr(cfg, k) for k in spec.opts}


def _scope_reg(spec: FeatureSpec, model: Any) -> dict[str, Any]:
    return _model_reg(model) if spec.scope == "model" else _PROC


# Lower-in-CANON model features that wrap the same submodule method as a higher-in-CANON feature:
# installing the lower feature when the higher feature is already held as EXTERNAL would wrap OVER
# and shadow the external feature (since external patches are never unwound/re-installed).
_EXTERNAL_SHADOW_CONFLICTS: dict[str, tuple[str, ...]] = {
    "g4_bwd_dw": ("g8_gmoe",),
    "g5_elem": ("g8_trunk_bw", "g12_router_norm"),
    "g8_trunk_bw": ("g12_router_norm",),
}


def _reconcile(reg: dict[str, Any], model: Any, optimizer: Any, cfg: "WalnutFastStackV1Config") -> None:
    """Make `reg["installed"]` == canonical order restricted to held (refs > 0, non-external) features."""
    desired = [n for n in CANON if reg["refs"].get(n, 0) > 0 and n not in reg.get("external", ())
               and n not in reg.get("failed", ())
               and FEATURE_BY_NAME[n].scope == ("model" if reg is not _PROC else "process")]
    inst: list[str] = reg["installed"]
    p = 0
    while p < len(inst) and p < len(desired) and inst[p] == desired[p]:
        p += 1
    for n in reversed(inst[p:]):                                 # unwind everything above the divergence point
        spec = FEATURE_BY_NAME[n]
        spec.unpatch(model, reg["reports"].get(n), optimizer)
        inst.pop()
    for n in desired[p:]:                                        # re-install in canonical order
        spec = FEATURE_BY_NAME[n]
        reg["_patching"] = n
        reg["reports"][n] = spec.patch(model, optimizer, _OptsCfg(cfg, reg.setdefault("opts", {}).get(n, {})))
        reg.pop("_patching", None)
        inst.append(n)
    for n in list(reg["reports"]):
        if n not in inst:
            reg["reports"].pop(n, None)
    # Post-reconciliation invariant: every externally-held model feature must remain active & unshadowed.
    if reg is not _PROC:
        for ext_n in sorted(reg.get("external", ())):
            if reg["refs"].get(ext_n, 0) <= 0:
                continue
            ext_spec = FEATURE_BY_NAME[ext_n]
            if ext_spec.external is not None:
                ext_cfg = _OptsCfg(cfg, reg.get("external_opts", {}).get(ext_n, {}))
                if not ext_spec.external(model, ext_cfg):
                    raise ValueError(
                        f"walnut_fast_stack_v1: reconciliation invalidated externally-held feature {ext_n!r}"
                    )


def _acquire(model: Any, name: str, optimizer: Any, cfg: "WalnutFastStackV1Config") -> None:
    spec = FEATURE_BY_NAME[name]
    reg = _scope_reg(spec, model)
    want = _feature_opts(spec, cfg)
    if reg["refs"].get(name, 0) == 0 and spec.scope == "model" and spec.external is not None and spec.external(model, cfg):
        reg["external"].add(name)                               # applied by someone else: never touch it
        reg.setdefault("external_opts", {})[name] = want
    elif reg["refs"].get(name, 0) > 0 and name in reg.get("external", ()) and spec.external is not None:
        if not spec.external(model, cfg):
            raise ValueError(
                f"walnut_fast_stack_v1: externally-installed feature {name!r} is no longer active/compatible"
            )
    if reg["refs"].get(name, 0) == 0 and name not in reg.get("external", ()) and spec.scope == "model":
        for hi in _EXTERNAL_SHADOW_CONFLICTS.get(name, ()):
            if hi in reg.get("external", ()) and reg["refs"].get(hi, 0) > 0:
                raise ValueError(
                    f"walnut_fast_stack_v1: cannot install {name!r} on model while externally-held {hi!r} is active "
                    f"(would shadow {hi!r})"
                )
        # Reject installing G5 or G8 trunk router hooks beneath any live G12 router wrapper that will NOT be
        # unwound by reconciling this model (i.e., an external G12 ref OR another model root's G12 ref).
        if name in ("g5_elem", "g8_trunk_bw"):
            from second_opt.vos.gmoe.layers import VideoGroupedMoE

            g12 = _mod("g12_kernel_opt_sm103")
            g12_mod_refs = g12._STATE["router"]["mod_refs"]
            my_g12_ids = (
                {id(wr()) for wr in (_get_model_acquired("g12_router_norm", model) or ()) if wr() is not None}
                if "g12_router_norm" in reg.get("installed", ())
                else set()
            )
            pre_g12 = [
                m for m in _unique_submods(model, VideoGroupedMoE)
                if (g12._ROUTER_TAG in m.__dict__)
                and ("_g12_router_off" not in m.__dict__)
                and (
                    g12_mod_refs.get(id(m), 0) == 0
                    or g12_mod_refs.get(id(m), 0) > (1 if id(m) in my_g12_ids else 0)
                )
            ]
            if pre_g12:
                raise ValueError(
                    f"walnut_fast_stack_v1: cannot install {name!r} on model with pre-existing external "
                    f"'g12_router_norm' wrapper on {len(pre_g12)} VideoGroupedMoE module(s); unpatch G12 before "
                    f"applying the canonical fast stack"
                )
    if reg["refs"].get(name, 0) > 0 and name not in reg.get("external", ()):
        have = reg.setdefault("opts", {}).get(name, {})
        if want != have:
            raise ValueError(f"walnut_fast_stack_v1: feature {name!r} is already installed with {have}; a handle "
                             f"requesting {want} must not silently get different numerics")
    reg["refs"][name] = reg["refs"].get(name, 0) + 1
    # Always register every acquiring handle's optimizer with g14_opt_step even when refs >= 2 so final
    # teardown invalidates captured CUDA graphs across ALL optimizers seen while the lane was active.
    if name == "g14_opt_step" and optimizer is not None:
        _mod("g14_opt_step_sm103")._remember(optimizer)
    if reg["refs"][name] == 1 and name not in reg.get("external", ()):
        reg.setdefault("opts", {})[name] = want
        try:
            _reconcile(reg, model, optimizer, cfg)
        except BaseException:
            # Roll this acquire back: drop the ref and restore the previous layering. The failing patcher may have
            # left the layers above it unwound. Any layer that then fails to re-install is marked `failed`: it stays
            # held but uninstalled, and is reported in the manifest. It is never retried in a loop.
            bad = reg.pop("_patching", None)
            reg["refs"][name] -= 1
            if reg["refs"][name] == 0:
                del reg["refs"][name]
                reg["opts"].pop(name, None)
            if bad is not None and bad != name:
                reg.setdefault("failed", set()).add(bad)        # an upper layer failed to re-install
            # `_reconcile` unwinds strictly top-down (LIFO), so `name` is never unpatched from under another layer
            for _ in range(len(CANON)):
                try:
                    _reconcile(reg, model, optimizer, cfg)
                    break
                except BaseException:  # noqa: BLE001 - restoration is best effort, the original error re-raises
                    bad = reg.pop("_patching", None)
                    if bad is None:
                        break
                    reg.setdefault("failed", set()).add(bad)
            raise


def _release(model: Any, name: str, optimizer: Any, cfg: "WalnutFastStackV1Config") -> None:
    spec = FEATURE_BY_NAME[name]
    reg = _scope_reg(spec, model)
    if name == "g14_opt_step" and optimizer is not None:
        _mod("g14_opt_step_sm103")._remember(optimizer)
    if reg["refs"].get(name, 0) <= 0:
        return
    # [P2-5] Snapshot registry state so `_release` is transactional if `_reconcile` raises.
    old_refs = dict(reg["refs"])
    old_opts = {k: dict(v) for k, v in reg.get("opts", {}).items()}
    old_ext = set(reg.get("external", ()))
    old_ext_opts = {k: dict(v) for k, v in reg.get("external_opts", {}).items()}
    old_failed = set(reg.get("failed", ()))
    reg["refs"][name] -= 1
    if reg["refs"][name] == 0:
        del reg["refs"][name]
        reg.setdefault("opts", {}).pop(name, None)
        if name in reg.get("external", ()):
            reg["external"].discard(name)
            reg.get("external_opts", {}).pop(name, None)
        elif name in reg.get("failed", ()):
            reg["failed"].discard(name)
        else:
            try:
                _reconcile(reg, model, optimizer, cfg)
            except BaseException:
                bad = reg.pop("_patching", None)
                reg["refs"].clear()
                reg["refs"].update(old_refs)
                reg.setdefault("opts", {}).clear()
                reg["opts"].update(old_opts)
                reg.setdefault("external", set()).clear()
                reg["external"].update(old_ext)
                reg.setdefault("external_opts", {}).clear()
                reg["external_opts"].update(old_ext_opts)
                reg.setdefault("failed", set()).clear()
                reg["failed"].update(old_failed)
                if bad is not None:
                    reg["failed"].add(bad)
                for _ in range(len(CANON)):
                    try:
                        _reconcile(reg, model, optimizer, cfg)
                        break
                    except BaseException:  # noqa: BLE001 - best-effort restore before re-raising
                        bad2 = reg.pop("_patching", None)
                        if bad2 is None:
                            break
                        reg["failed"].add(bad2)
                raise
    if spec.scope == "model" and not reg["refs"] and not reg["installed"]:
        _unwrap(model).__dict__.pop(_REG_KEY, None)              # zero residue on the model


# =============================================================================
# 3. Public API
# =============================================================================


def _check_det_ddp_lanes() -> None:
    """G14-A (deterministic C++ DDP hook) without G13-A (deterministic NorMuon / fused_zclip norm reductions) is an
    incomplete determinism config: the hook is bit-exact, but the optimizer's fp32-atomic norms still drift replicas
    apart. `verify_ddp` must not certify it. Checks the process-wide installed set (G13-A held by any handle
    counts) and G13-A's own `_ACTIVE` flag (G13-A installed directly via `install_g13_det_muon_zclip()`)."""
    inst = set(_PROC["installed"])
    if "g14_det_ddp_okls" in inst and "g13_det_norms" not in inst:
        g13a = sys.modules.get(_LAB + "g13_det_muon_zclip_sm103")
        if g13a is not None and bool(getattr(g13a, "_ACTIVE", False)):
            return                                       # G13-A installed directly (outside the stack): complete
        raise RuntimeError("walnut_fast_stack_v1: g14_det_ddp_okls is installed without g13_det_norms; replicas can "
                           "still drift (G13-A optimizer norm shims absent). Enable g13_det_norms.")


def verify_ddp_deterministic(ddp_model: Any) -> dict[str, Any]:
    """With G13-A active, a DDP-wrapped model must use the deterministic comm path.
    - Acceptable: DDP's default all-reduce (bitwise identical across ranks), or the G13 deterministic BF16 + ZClip
      hook.
    - Rejected: a non-deterministic production hook (A5-cpp `atomicAdd` bucket norms) registered BEFORE
      `install_g13_det_muon_zclip()`. DDP allows only one `register_comm_hook`, so such a hook keeps drifting
      even though the optimizer shims are active.
    Prefers G13-A's own `g13_verify_ddp_deterministic` when it exists. Raises RuntimeError on failure."""
    if not isinstance(ddp_model, nn.parallel.DistributedDataParallel):
        return {"ddp": False}
    try:
        m = _mod("g13_det_muon_zclip_sm103")
    except Exception:  # noqa: BLE001
        m = None
    fn = getattr(m, "g13_verify_ddp_deterministic", None) if m is not None else None
    if callable(fn):
        return {"ddp": True, "verifier": "g13_det_muon_zclip_sm103.g13_verify_ddp_deterministic", "result": fn(ddp_model)}
    data: dict[str, Any] = {}
    try:
        data = dict(ddp_model.logger._get_ddp_logging_data()) if getattr(ddp_model, "logger", None) is not None else {}
    except Exception:  # noqa: BLE001
        data = {}
    hook = str(data.get("comm_hook", "") or "")
    if hook and "g13_det" not in hook:
        raise RuntimeError(
            f"walnut_fast_stack_v1: G13-A deterministic norms are installed but DDP uses comm hook {hook!r}; install "
            "the stack (G13-A) BEFORE DDP / register_bf16_zclip_comm_hook so the deterministic hook is registered")
    return {"ddp": True, "verifier": "ddp_logging_data.comm_hook", "comm_hook": hook or "builtin_allreduce"}


class WalnutFastStackHandle:
    """One reference on each installed feature. Context manager; `uninstall()` is idempotent."""

    def __init__(self, model: Any, optimizer: Any, config: WalnutFastStackV1Config, held: list[str],
                 skipped: dict[str, str]) -> None:
        self.model = model
        self.optimizer = optimizer
        self.config = config
        self.held = list(held)
        self.skipped = dict(skipped)

    @property
    def active(self) -> bool:
        return bool(self.held)

    def uninstall_feature(self, name: str) -> None:
        with _LOCK:
            if name in self.held:
                _release(self.model, name, self.optimizer, self.config)
                self.held.remove(name)

    def uninstall(self) -> None:
        with _LOCK:
            # [P2-5] Pop each feature immediately after successful release so a mid-uninstall
            # exception never leaves already-released features in `self.held` to be double-released.
            while self.held:
                n = self.held[-1]
                _release(self.model, n, self.optimizer, self.config)
                self.held.pop()

    def __enter__(self) -> "WalnutFastStackHandle":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.uninstall()

    def verify_ddp(self, ddp_model: Any) -> dict[str, Any]:
        """Call after wrapping in DDP when this handle holds a deterministic-DDP lane (G13-A / G14-A); no-op otherwise."""
        if not set(_DET_DDP_FEATURES) & set(self.held):
            return {"g13_det_norms": False}
        if isinstance(ddp_model, nn.parallel.DistributedDataParallel):
            _check_det_ddp_lanes()
        return verify_ddp_deterministic(ddp_model)

    def manifest(self) -> list[dict[str, Any]]:
        """Active-patch manifest: one row per canonical feature (held / installed / external / skipped + report)."""
        rows = []
        for f in FEATURES:
            reg = _scope_reg(f, self.model) if (f.scope == "process" or _REG_KEY in _unwrap(self.model).__dict__) else None
            rows.append({
                "feature": f.name, "rung": f.rung, "scope": f.scope, "held_by_this_handle": f.name in self.held,
                "refs": (reg["refs"].get(f.name, 0) if reg else 0),
                "installed": bool(reg and f.name in reg["installed"]),
                "external": bool(reg and f.name in reg.get("external", ())),
                "failed": bool(reg and f.name in reg.get("failed", ())),
                "opts": (dict(reg.get("opts", {}).get(f.name, {})) if reg else {}),
                "skipped": self.skipped.get(f.name),
                "report": _jsonable(reg["reports"].get(f.name)) if reg else None,
                "doc": f.doc,
            })
        return rows


def _jsonable(x: Any) -> Any:
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, (str, int, float, bool)) or x is None:
        return x
    return repr(x)[:200]


def apply_walnut_fast_stack_v1(model: nn.Module, optimizer: Any = None, *,
                               config: WalnutFastStackV1Config | None = None) -> WalnutFastStackHandle:
    """Install the verified fast stack on `model` (DDP / torch.compile wrappers are unwrapped).

    - `optimizer` is forwarded to optimizer-side lanes (G13-A), which take whatever arguments their API accepts.
    - Unavailable optional lanes (`"auto"`) are skipped and reported in `handle.skipped`. A lane explicitly set
      True that is unavailable raises.
    - On any patcher error, everything this call acquired is released before re-raising.
    - Apply BEFORE `torch.compile` / CUDA-graph capture (or recompile afterwards), like the underlying patchers.
    - With `g13_det_norms`, apply BEFORE DDP / `register_bf16_zclip_comm_hook`. A DDP-wrapped `model` is verified
      here; otherwise call `handle.verify_ddp(ddp_model)` after wrapping.
    """
    cfg = config if config is not None else WalnutFastStackV1Config()
    held: list[str] = []
    skipped: dict[str, str] = {}
    with _LOCK:
        try:
            for name in cfg.wanted():
                spec = FEATURE_BY_NAME[name]
                ok, why = spec.available()
                if not ok:
                    if spec.optional and getattr(cfg, name) == "auto":
                        skipped[name] = why or "unavailable"
                        continue
                    raise RuntimeError(f"walnut_fast_stack_v1: feature {name!r} unavailable: {why}")
                _acquire(model, name, optimizer, cfg)
                held.append(name)
            if set(_DET_DDP_FEATURES) & set(held):
                if isinstance(model, nn.parallel.DistributedDataParallel):
                    _check_det_ddp_lanes()               # G14-A alone is not a deterministic config
                verify_ddp_deterministic(model)          # fail loudly on a pre-registered non-deterministic hook
        except BaseException:
            for n in reversed(held):
                _release(model, n, optimizer, cfg)
            raise
    return WalnutFastStackHandle(model, optimizer, cfg, held, skipped)


def walnut_fast_stack_v1_exports() -> dict[str, Any]:
    """Non-patch helpers of the stack (optional data-pipeline helpers when present)."""
    try:
        aug = _mod("g9_vos_aug_motion_exposure_sm103")
    except ImportError:
        return {}
    return {"g9_motion_exposure_": aug.g9_motion_exposure_, "g9_launch_motion_exposure": aug.g9_launch_motion_exposure}


def import_all_features() -> dict[str, str]:
    """Import every feature module (so fingerprints taken afterwards cover all patch targets). -> {name: error}"""
    errs = {}
    for f in FEATURES:
        ok, why = f.available()
        if not ok:
            errs[f.name] = why
    return errs


# =============================================================================
# 4. Zero-residue patch-surface fingerprint
# =============================================================================

_SKIP_INSTANCE_KEYS = frozenset({"_parameters", "_buffers", "_modules", "_non_persistent_buffers_set",
                                 "_state_dict_hooks", "_state_dict_pre_hooks", "_load_state_dict_pre_hooks",
                                 "_load_state_dict_post_hooks", "_backward_pre_hooks", "_backward_hooks",
                                 "_forward_hooks", "_forward_hooks_with_kwargs", "_forward_hooks_always_called",
                                 "_forward_pre_hooks", "_forward_pre_hooks_with_kwargs", "training",
                                 "_is_full_backward_hook"})


def _ident(v: Any) -> Any:
    if isinstance(v, types.MethodType):
        return ("method", id(v.__func__), id(v.__self__))
    if isinstance(v, (bool, int, float, str, type(None))):
        return ("val", v)
    return ("obj", id(v))


def patch_surface_fingerprint(model: Any = None, prefixes: Sequence[str] = ("second_opt.",)) -> dict[str, Any]:
    """Identity map of everything a patcher can swap: module-level attributes and class `__dict__` entries of every
    loaded module under `prefixes`, plus (for `model`) each submodule's class and instance attributes. This module and
    test modules are excluded (their own state is not a patch target)."""
    fp: dict[str, Any] = {}
    me = __name__
    for mname, mod in list(sys.modules.items()):
        if mod is None or not mname.startswith(tuple(prefixes)) or mname == me or ".test_" in mname:
            continue
        d = getattr(mod, "__dict__", None)
        if not isinstance(d, dict):
            continue
        for k, v in list(d.items()):
            if k.startswith("__"):
                continue
            fp[f"{mname}:{k}"] = _ident(v)
            if isinstance(v, type) and getattr(v, "__module__", None) == mname:
                for ck, cv in list(vars(v).items()):
                    if not ck.startswith("__"):
                        fp[f"{mname}:{k}.{ck}"] = _ident(cv)
    if model is not None:
        for n, m in _unwrap(model).named_modules():
            fp[f"model:{n}:__class__"] = ("obj", id(type(m)))
            for k, v in m.__dict__.items():
                if k in _SKIP_INSTANCE_KEYS:
                    continue
                fp[f"model:{n}:{k}"] = _ident(v)
            for hk in ("_forward_hooks", "_forward_pre_hooks", "_backward_hooks"):
                fp[f"model:{n}:{hk}"] = ("val", tuple(sorted(getattr(m, hk, {}).keys())))
    return fp


def fingerprint_diff(a: dict[str, Any], b: dict[str, Any], *, common_only: bool = True) -> dict[str, Any]:
    """Keys whose identity changed (and, unless `common_only`, keys added / removed)."""
    out: dict[str, Any] = {"changed": sorted(k for k in a.keys() & b.keys() if a[k] != b[k])}
    if not common_only:
        out["added"] = sorted(b.keys() - a.keys())
        out["removed"] = sorted(a.keys() - b.keys())
    return out


def stack_state() -> dict[str, Any]:
    """Process-scope registry snapshot (refs / installed order) for tests and logs."""
    return {"refs": dict(_PROC["refs"]), "installed": list(_PROC["installed"])}


__all__ = [
    "CANON",
    "FEATURES",
    "FeatureSpec",
    "RUNGS",
    "WalnutFastStackHandle",
    "WalnutFastStackV1Config",
    "apply_walnut_fast_stack_v1",
    "fingerprint_diff",
    "verify_ddp_deterministic",
    "import_all_features",
    "patch_surface_fingerprint",
    "stack_state",
    "walnut_fast_stack_v1_exports",
]
