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
  - G12-B router / padK patchers are refcounted PER MODULE (G17-A1 fix #5): releasing model A never touches model B.
* GMoE `_router_logits` chain (G5 router cast -> G8-B2 cast fork -> G12-B router norm, bottom to top):
  - Canonical layering applies the G8-B2 `router_cast_fork` only on top of a bound G5 router. When G8-B2 is held
    before G5 is (another handle / config), the fork is DEFERRED and appears as soon as G5 is acquired: `_reconcile`
    unwinds G8-B2, installs G5 and re-installs G8-B2 on top.
  - An EXTERNAL G8-B2 that was applied before any G5 router (e.g. a Stage-0 install order G8-B2 -> G5) has no fork and
    is never re-patched by us; `router_report()` lists such layers as `fork_unavailable_external`. Install G5 first
    (or let the stack own G8-B2) to get the fork.
  - A foreign layer bound ABOVE a stack-owned router layer (G5 / G8-B2 / G12-B installed later by someone else) must
    never be clobbered: the stack does not unpatch a router layer that is not on top of its module's chain. Such a
    release stays PENDING (layer kept, still exact) and is retried ONLY by an explicit
    `retry_pending_releases(model)` call (make it after the foreign layer is gone); acquiring a feature that would
    have to unwind it raises instead. A pending entry holds strong refs to the (optimizer, cfg) its unpatch needs,
    so it keeps that optimizer alive until the retry succeeds.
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
from dataclasses import dataclass
from typing import Any, Callable, Sequence

import torch.nn as nn

_LAB = "gb300_speedup_lab.walnut_h4k4_lab."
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


def _g12_router_tagged(model: Any) -> bool:
    tag = _mod("g12_kernel_opt_sm103")._ROUTER_TAG
    return any(tag in m.__dict__ and "_g12_router_off" not in m.__dict__ for m in _unwrap(model).modules())


def _g12_padk_swapped(model: Any) -> bool:
    cls = _mod("g12_kernel_opt_sm103")._G12PadKLinear
    return any(type(m) is cls for m in _unwrap(model).modules())


def _routed_experts_tagged(model: Any, module: str) -> bool:
    from second_opt.vos.gmoe.layers import RoutedExperts

    tag = _mod(module)._TAG
    return any(isinstance(m, RoutedExperts) and tag in m.__dict__ for m in _unwrap(model).modules())


@dataclass(frozen=True)
class FeatureSpec:
    name: str
    rung: str
    scope: str                                          # "model" | "process"
    patch: Callable[[Any, Any, "WalnutFastStackV1Config"], Any]
    unpatch: Callable[[Any, Any, Any], Any]             # (model, report, optimizer)
    modules: tuple[str, ...] = ()                       # modules to import for availability / fingerprinting
    external: Callable[[Any], bool] | None = None       # model-scope: already applied by someone else?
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
        rep["okls_staging_zeroed"] = m.zero_init_okls_staging_buffers(optimizer)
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


def _features() -> tuple[FeatureSpec, ...]:
    return (
        FeatureSpec(
            "g4_bwd_dw", "g9", "model",
            patch=lambda m, o, c: _mod("gmoe_bf16_align128_bwd_dw").patch_gmoe_bf16_bwd_dw(m, dau_mode=c.g4_dau_mode),
            unpatch=lambda m, r, o: _mod("gmoe_bf16_align128_bwd_dw").unpatch_gmoe_bf16_bwd_dw(m),
            modules=("gmoe_bf16_align128_bwd_dw",),
            external=lambda m: _routed_experts_tagged(m, "gmoe_bf16_align128_bwd_dw"),
            doc="G4/G9-A GMoE BF16 CUTLASS grouped_mm bwd (exact dAu) + TMA FP32 wgrad", opts=("g4_dau_mode",)),
        FeatureSpec(
            "g5_elem", "g9", "model",
            patch=lambda m, o, c: _mod("g5_elem_memcpy_fusions").patch_walnut_h4k4_g5_elem_fusions(m),
            unpatch=lambda m, r, o: _mod("g5_elem_memcpy_fusions").unpatch_walnut_h4k4_g5_elem_fusions(m),
            modules=("g5_elem_memcpy_fusions",),
            external=lambda m: _unwrap(m).__dict__.get("_g5_patch_cfg") is not None,
            doc="G5-B bit-identical BF16 elementwise / memcpy fusions (SwiGLU, router cast, G4 empty-expert, G1)"),
        FeatureSpec(
            "g8_gmoe", "g9", "model",
            patch=lambda m, o, c: _mod("g8_gmoe_gather_opt").patch_walnut_h4k4_g8_gmoe(m, fp32_wgrad=c.g8_fp32_wgrad),
            unpatch=lambda m, r, o: _mod("g8_gmoe_gather_opt").unpatch_walnut_h4k4_g8_gmoe(m),
            modules=("g8_gmoe_gather_opt",),
            external=lambda m: _routed_experts_tagged(m, "g8_gmoe_gather_opt"),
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
            patch=lambda m, o, c: _mod("g8_trunk_bw_fusions").patch_walnut_h4k4_g8_trunk_bw(m),
            unpatch=lambda m, r, o: _mod("g8_trunk_bw_fusions").unpatch_walnut_h4k4_g8_trunk_bw(m),
            modules=("g8_trunk_bw_fusions",),
            external=lambda m: _unwrap(m).__dict__.get(_mod("g8_trunk_bw_fusions")._CFG) is not None,
            doc="G8-B2 forward-bit-exact trunk residual-add + router-fork fusions"),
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
            "g12_router_norm", "g12b", "model",
            patch=lambda m, o, c: _mod("g12_kernel_opt_sm103").patch_walnut_h4k4_g12_router_norm(m),
            unpatch=lambda m, r, o: _mod("g12_kernel_opt_sm103").unpatch_walnut_h4k4_g12_router_norm(m),
            modules=("g12_kernel_opt_sm103",), external=_g12_router_tagged,
            doc="G12-B fused router per-group RMSNorm x affine"),
        FeatureSpec(
            "g12_padk", "g12b", "model",
            patch=lambda m, o, c: _mod("g12_kernel_opt_sm103").patch_walnut_h4k4_g12_padk_linear(m),
            unpatch=lambda m, r, o: _mod("g12_kernel_opt_sm103").unpatch_walnut_h4k4_g12_padk_linear(m),
            modules=("g12_kernel_opt_sm103",), external=_g12_padk_swapped, doc="G12-B misaligned-K zero-pad Linear"),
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


# feature -> (module, bound router function, per-module tag holding the previous `_router_logits`)
_ROUTER_LAYERS: dict[str, tuple[str, str, str]] = {
    "g5_elem": ("g5_elem_memcpy_fusions", "_g5_router_logits", "_g5_orig_router_logits"),
    "g8_trunk_bw": ("g8_trunk_bw_fusions", "_g8b2_router_logits", "_g8b2_orig_router_logits"),
    "g12_router_norm": ("g12_kernel_opt_sm103", "_g12_router_logits", "_g12_orig_router_logits"),
}


class RouterChainBlocked(RuntimeError):
    """A stack-owned GMoE router layer is not on top of its module's `_router_logits` chain (foreign layer above)."""


def _router_fn(name: str) -> Any:
    modname, fn, _tag = _ROUTER_LAYERS[name]
    m = sys.modules.get(_LAB + modname)
    return getattr(m, fn, None) if m is not None else None


def router_foreign_above(model: Any, name: str) -> list[str]:
    """Modules where `name`'s router layer is bound but something else sits above it in `_router_logits`."""
    if name not in _ROUTER_LAYERS or model is None:
        return []
    fn, tag = _router_fn(name), _ROUTER_LAYERS[name][2]
    if fn is None:
        return []
    out = []
    for mn, mod in _unwrap(model).named_modules():
        if tag in mod.__dict__:
            cur = mod.__dict__.get("_router_logits")
            if not (isinstance(cur, types.MethodType) and cur.__func__ is fn and cur.__self__ is mod):
                out.append(mn)
    return out


def router_unwind_blocked(model: Any, unwind: Sequence[str]) -> list[str]:
    """Modules where unwinding the router layers in `unwind` (top-down) would clobber a layer we do not own: walking
    each GMoE `_router_logits` chain from the top, every layer met before all of `unwind`'s layers are passed must
    itself be in `unwind` (managed, unwound first). A foreign / external layer above one of ours blocks."""
    ours = [n for n in unwind if n in _ROUTER_LAYERS]
    if not ours or model is None:
        return []
    fns = {k: _router_fn(k) for k in _ROUTER_LAYERS}
    tags = {k: v[2] for k, v in _ROUTER_LAYERS.items()}
    out = []
    for mn, mod in _unwrap(model).named_modules():
        remaining = {n for n in ours if tags[n] in mod.__dict__}
        if not remaining:
            continue
        cur = mod.__dict__.get("_router_logits")
        for _ in range(len(_ROUTER_LAYERS) + 2):
            if not remaining:
                break
            feat = next((k for k, f in fns.items() if f is not None and isinstance(cur, types.MethodType)
                         and cur.__func__ is f and cur.__self__ is mod), None)
            if feat is None or feat not in ours:
                break
            remaining.discard(feat)
            cur = mod.__dict__.get(tags[feat])
        if remaining:
            out.append(mn)
    return out


def router_report(model: Any) -> dict[str, Any]:
    """Per-GMoE `_router_logits` chain summary (top -> bottom) + G8-B2 cast-fork status."""
    names = {k: _router_fn(k) for k in _ROUTER_LAYERS}
    rep: dict[str, Any] = {"layers": {}, "fork": 0, "fork_deferred_no_g5": 0, "fork_unavailable_external": 0}
    g8 = sys.modules.get(_LAB + "g8_trunk_bw_fusions")
    ext_g8 = False
    reg = _unwrap(model).__dict__.get(_REG_KEY) if model is not None else None
    if g8 is not None and _unwrap(model).__dict__.get(getattr(g8, "_CFG", "")) is not None:
        ext_g8 = bool(reg is None or "g8_trunk_bw" in reg.get("external", set()))
    for mn, mod in _unwrap(model).named_modules():
        if type(mod).__name__ != "VideoGroupedMoE":
            continue
        chain = []
        for k in ("g12_router_norm", "g8_trunk_bw", "g5_elem"):
            if _ROUTER_LAYERS[k][2] in mod.__dict__:
                chain.append(k)
        rep["layers"][mn] = chain
        has_g5, has_fork = "g5_elem" in chain, "g8_trunk_bw" in chain
        rep["fork"] += int(has_fork)
        if g8 is not None and _unwrap(model).__dict__.get(getattr(g8, "_CFG", "")) is not None and not has_fork:
            if ext_g8:
                rep["fork_unavailable_external"] += 1
            elif not has_g5:
                rep["fork_deferred_no_g5"] += 1
    rep["router_fns_loaded"] = sorted(k for k, v in names.items() if v is not None)
    return rep


def _reconcile(reg: dict[str, Any], model: Any, optimizer: Any, cfg: "WalnutFastStackV1Config") -> None:
    """Make `reg["installed"]` == canonical order restricted to held (refs > 0, non-external) features."""
    desired = [n for n in CANON if reg["refs"].get(n, 0) > 0 and n not in reg.get("external", ())
               and n not in reg.get("failed", ())
               and FEATURE_BY_NAME[n].scope == ("model" if reg is not _PROC else "process")]
    inst: list[str] = reg["installed"]
    p = 0
    while p < len(inst) and p < len(desired) and inst[p] == desired[p]:
        p += 1
    if reg is not _PROC:                                         # never clobber a foreign router layer (checked
        blocked = router_unwind_blocked(model, inst[p:])         # BEFORE any mutation: all-or-nothing)
        if blocked:
            raise RouterChainBlocked(f"walnut_fast_stack_v1: cannot unwind {inst[p:]!r}: a foreign `_router_logits` "
                                     f"layer sits above a stack-owned one on {len(blocked)} module(s) "
                                     f"(e.g. {blocked[0]!r})")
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


def _acquire(model: Any, name: str, optimizer: Any, cfg: "WalnutFastStackV1Config") -> None:
    spec = FEATURE_BY_NAME[name]
    reg = _scope_reg(spec, model)
    if reg["refs"].get(name, 0) == 0 and spec.scope == "model" and spec.external is not None and spec.external(model):
        reg["external"].add(name)                               # applied by someone else: never touch it
    want = _feature_opts(spec, cfg)
    if reg["refs"].get(name, 0) > 0 and name not in reg.get("external", ()):
        have = reg.setdefault("opts", {}).get(name, {})
        if want != have:
            raise ValueError(f"walnut_fast_stack_v1: feature {name!r} is already installed with {have}; a handle "
                             f"requesting {want} must not silently get different numerics")
    reg["refs"][name] = reg["refs"].get(name, 0) + 1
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
    if reg["refs"].get(name, 0) <= 0:
        return
    reg["refs"][name] -= 1
    if reg["refs"][name] == 0:
        opts = reg.setdefault("opts", {}).get(name, {})
        del reg["refs"][name]
        reg.setdefault("opts", {}).pop(name, None)
        if name in reg.get("external", ()):
            reg["external"].discard(name)
        elif name in reg.get("failed", ()):
            reg["failed"].discard(name)
        else:
            try:
                _reconcile(reg, model, optimizer, cfg)
            except RouterChainBlocked:
                # keep the layer (still exact) owned by a PENDING reference; retried later (see module docstring)
                reg["refs"][name] = 1
                reg["opts"][name] = opts
                reg.setdefault("pending", {})[name] = (optimizer, cfg)
    if spec.scope == "model" and not reg["refs"] and not reg["installed"]:
        _unwrap(model).__dict__.pop(_REG_KEY, None)              # zero residue on the model


def retry_pending_releases(model: Any) -> dict[str, Any]:
    """Retry releases that were kept PENDING because a foreign router layer sat above a stack-owned one."""
    reg = _unwrap(model).__dict__.get(_REG_KEY)
    if reg is None or not reg.get("pending"):
        return {"released": [], "still_pending": []}
    done, left = [], []
    for name in list(reg["pending"]):
        optimizer, cfg = reg["pending"].pop(name)
        with _LOCK:
            _release(model, name, optimizer, cfg)
        r2 = _unwrap(model).__dict__.get(_REG_KEY)
        (left if (r2 is not None and name in r2.get("pending", {})) else done).append(name)
    return {"released": done, "still_pending": left}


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
            for n in reversed(list(self.held)):
                _release(self.model, n, self.optimizer, self.config)
            self.held = []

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
    """Non-patch helpers of the stack: G9-B #2 fused motion-blur / exposure-ramp augmentation (data pipeline)."""
    aug = _mod("g9_vos_aug_motion_exposure_sm103")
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


def patch_surface_fingerprint(model: Any = None, prefixes: Sequence[str] = ("second_opt.", "gb300_speedup_lab.")) -> dict[str, Any]:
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
    "RouterChainBlocked",
    "retry_pending_releases",
    "router_foreign_above",
    "router_unwind_blocked",
    "router_report",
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
