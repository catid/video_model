"""G18-C: reversible, refcounted runtime drop-in that stops `torch.inference_mode()` cache leaks into training.

Problem (G17-A1 finding, #2642): several upstream `second_opt.vos.*` getters build a tensor lazily on first use and
memoise it in a module- or instance-level dict. When that first use happens under `torch.inference_mode()` (eval /
streaming before training, `eval_vos_streaming.py`, a validation pass at step 0, ...), the cached tensor is an
*inference tensor*; any later grad-mode step that saves it for backward or mutates it in place fails with
"Inference tensors cannot be saved for backward" / "Inplace update to inference tensor outside InferenceMode".
Measured on the real 400M H4-K4 (fresh process, inference-first forward): 30 leaked tensors in 6 caches; the next
`train_step` raises (stack OFF and with the full `walnut_fast_stack_v1` g14 rung alike).

Fix (same semantics as the cherry-pick patch `g18_upstream_inference_mode_cache_fixes.patch`): every audited getter
builds its cache entry outside inference mode. This module does it in-process on an UNMODIFIED
`b300_400m_scratch/`: each getter is wrapped so that, ONLY when it is called eagerly inside inference mode, the
original body runs under `torch.inference_mode(False), torch.no_grad()`. Values are bit-identical (same kernels, no
autograd recording); outside inference mode, or while Dynamo traces (`torch.compiler.is_compiling()` is checked
first), the original is called directly, so compiled graphs and grad-mode behaviour are untouched (0 graph breaks).

* 29 sites in 8 upstream files (`G18_SITES`): the 5 reported groups (models.py `AllPairsAnchorCostVolumeV2.
  _coord_cache`, `SAMURAIMotionGate._grid_cache` / `_scan_mask_cache`; `VOSLossQ4._zero_distractor_cache` (the
  cache `VOSLossQ4Gen20D` inherits); nvfp4_qkv `_EMPTY_SENTINELS`; loss_kernels_q4 `_DUMMY_CACHE` / `_ONES_CACHE` /
  `_SCRATCH_CACHE`), the named siblings (nvfp4_mlp `_GPU_SR_SEED_BUFS`, attention_3d `_CUDNN_DEV_SCRATCH_CACHE`),
  every other same-pattern tensor cache found by the static audit (`G18_AUDIT_*`), and the 3 persistent amax-ring
  creators (`create_nvfp4_amax_ring` / `create_nvfp4_qkv_amax_ring` / `create_s15_amax_ring`) whose rings are created
  lazily in forward and later `copy_` / `zero_`-ed in grad mode.
* Module-level getters are also re-bound wherever another module imported them BY NAME (e.g. the lab
  `vos_loss_q4_gen20d.py` does `from second_opt.vos.loss_kernels_q4 import _get_dummies, _get_ones, _get_scratch`).
* Sites whose source already carries the patch tag (`.patch` applied) are detected and left alone ("native").
* `install` sweeps entries that are ALREADY inference tensors (born before install) into normal clones (default;
  with `sweep=False` it warns if any exist, since an in-place getter would then raise). Install BEFORE the first
  inference forward for exactness: a swept stateful buffer (SR seed / ring) is re-homed. Rings already stored on
  modules are not swept.
* Scope: EAGER first touches. A first touch inside a Dynamo-traced region under inference mode replays the store
  with a graph-born (inference) tensor, which no wrapper can intercept; the `.patch` additionally compile-guards the
  three guard-less stores (`VOSHybridBlock._get_block_causal_mask`, `CompilableVOSLoss._get_zero_*_mask`). The other
  sites are eager kernel-launch helpers / compile-guarded upstream already.
* Refcounted, transactional and reversible: the last `uninstall` restores every patched attribute and by-name alias
  (identity), including aliases created by modules imported while installed. A wrapper that someone else wrapped
  afterwards (also via `functools.wraps(ours)`) is never clobbered: ours becomes a pass-through ("buried") and is
  revived, with its aliases, by the next install. If a FOREIGN wrapper already sits on a module-level site at install,
  ours wraps it, and by-name aliases of the true original (bound before the foreign wrapper) stay unwrapped (no such
  foreign patcher exists in the repo).
"""

from __future__ import annotations

import functools
import gc
import importlib
import inspect
import sys
import threading
import types
import warnings
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable

import torch
import torch.nn as nn

__all__ = [
    "G18_PATCH_TAG",
    "G18_SITES",
    "G18_MODULE_CACHES",
    "G18_INSTANCE_CACHES",
    "G18_AUDIT_ALREADY_SAFE",
    "G18_AUDIT_OUT_OF_SCOPE",
    "G18Site",
    "G18Handle",
    "install_g18_inference_mode_cache_guards",
    "uninstall_g18_inference_mode_cache_guards",
    "g18_guards_installed",
    "find_inference_mode_cache_leaks",
    "sweep_inference_mode_caches",
    "g18_site_probe",
    "upstream_patch_status",
]

G18_PATCH_TAG = "# G18-C: never cache an inference tensor"
_VOS = "second_opt.vos."
RET = "<returned ring>"  # creator sites: the caller persists the returned tensor (module attribute / buffer)


@dataclass(frozen=True)
class G18Site:
    module: str          # e.g. "second_opt.vos.models"
    qualname: str        # "func" or "Class.method"
    cache: str           # cache container (module global or instance attribute) the getter fills
    reported: bool       # one of the 5 sites reported in #2642
    cpu_ok: bool = True  # probe-able without CUDA

    @property
    def key(self) -> str:
        return f"{self.module[len(_VOS):]}:{self.qualname}"


G18_SITES: tuple[G18Site, ...] = (
    # models.py (12 getters)
    G18Site(_VOS + "models", "VOSHybridBlock._get_block_causal_mask", "self._causal_mask_cache", False),
    G18Site(_VOS + "models", "FlowGuidedS8AnchorCorr._get_base_yx", "self._grid_cache", False),
    G18Site(_VOS + "models", "DeVOSDeformableSkip._get_base_xy", "self._grid_cache", False),
    G18Site(_VOS + "models", "S8WindowFusionV2._warp_prev_mask_s8", "self._grid_cache", False),
    G18Site(_VOS + "models", "DeltaGridCompressor._get_ropes", "self._rope_cache", False),
    G18Site(_VOS + "models", "DeltaGridDecoder._get_ropes", "self._rope_cache", False),
    G18Site(_VOS + "models", "AllPairsAnchorCostVolume._get_coords", "self._coord_cache", False),
    G18Site(_VOS + "models", "AllPairsAnchorCostVolumeV2._get_coords", "self._coord_cache", True),
    G18Site(_VOS + "models", "SAMURAIMotionGate._get_yx", "self._grid_cache", True),
    G18Site(_VOS + "models", "SAMURAIMotionGate._get_scan_masks", "self._scan_mask_cache", True),
    G18Site(_VOS + "models", "SelfBootstrappedMultiFrameBank._get_ptr_grid_yx", "self._ptr_grid_cache", False),
    G18Site(_VOS + "models", "MVANetROIRefiner._get_grid_yx", "self._grid_cache", False),
    # regional_compile.py (CompilableVOSLoss)
    G18Site(_VOS + "regional_compile", "CompilableVOSLoss._get_zero_ignore_mask", "self._zero_ignore_cache", False),
    G18Site(_VOS + "regional_compile", "CompilableVOSLoss._get_zero_distractor_mask", "self._zero_distractor_cache",
            False),
    # loss_kernels_q4.py
    G18Site(_VOS + "loss_kernels_q4", "_get_dummies", "_DUMMY_CACHE", True),
    G18Site(_VOS + "loss_kernels_q4", "_get_ones", "_ONES_CACHE", True),
    G18Site(_VOS + "loss_kernels_q4", "_get_scratch", "_SCRATCH_CACHE", True),
    G18Site(_VOS + "loss_kernels_q4", "VOSLossQ4._get_zero_distractor_mask", "self._zero_distractor_cache", True),
    # nvfp4_qkv.py / nvfp4_mlp.py
    G18Site(_VOS + "nvfp4_qkv", "_empty_sentinel", "_EMPTY_SENTINELS", True),
    G18Site(_VOS + "nvfp4_mlp", "_get_gpu_sr_seed_buf", "_GPU_SR_SEED_BUFS", False),
    # attention_3d.py
    G18Site(_VOS + "attention_3d", "_get_cudnn_dev_scratch", "_CUDNN_DEV_SCRATCH_CACHE", False, cpu_ok=False),
    G18Site(_VOS + "attention_3d", "_get_cudnn_const_scalars", "_CUDNN_CONST_SCALARS_CACHE", False, cpu_ok=False),
    G18Site(_VOS + "attention_3d", "_s15_get_ds_ring", "_S15_DS_RINGS", False),
    # lazily-created persistent amax rings (callers store the returned ring on the module; neon #2669)
    G18Site(_VOS + "nvfp4_mlp", "create_nvfp4_amax_ring", RET, False),
    G18Site(_VOS + "nvfp4_qkv", "create_nvfp4_qkv_amax_ring", RET, False),
    G18Site(_VOS + "attention_3d", "create_s15_amax_ring", RET, False),
    # metrics.py
    G18Site(_VOS + "metrics", "_disk_kernel_torch", "_DISK_KERNEL_TORCH_CACHE", False),
    G18Site(_VOS + "metrics", "VOSLoss._device_scalar", "self._scalar_cache", False),
    # gmoe/gluon_tcgen05_moe.py
    G18Site(_VOS + "gmoe.gluon_tcgen05_moe", "_get_lwr_buffers", "_LWR_WORKSPACE", False),
)

G18_MODULE_CACHES: tuple[tuple[str, str], ...] = tuple(
    sorted({(s.module, s.cache) for s in G18_SITES if not s.cache.startswith(("self.", "<"))}))
G18_INSTANCE_CACHES: dict[tuple[str, str], tuple[str, ...]] = {}
for _s in G18_SITES:
    if _s.cache.startswith("self."):
        _k = (_s.module, _s.qualname.split(".")[0])
        G18_INSTANCE_CACHES[_k] = tuple(sorted(set(G18_INSTANCE_CACHES.get(_k, ())) | {_s.cache[5:]}))

# Static-audit classification of the remaining cache stores in second_opt/vos (see the G18-C report).
G18_AUDIT_ALREADY_SAFE: tuple[str, ...] = (
    "corr_kernels:_get_norm_coords_2d (_COORD_CACHE) - builds under inference_mode(False)",
    "attnres_triton:_get_cached_q_idx_tensor (_Q_IDX_TENSOR_CACHE) - builds under inference_mode(False)",
    "nvfp4_mlp:get_rht16_matrix / get_rht64_block_diag_bf16 - build under inference_mode(False)",
    "hyena_nd:_get_temporal_dft_tables / _get_spatial_2d_dft_tables / _get_conv1d_t_diag_proj / "
    "_w10_get_1d_dft_tables / _w10_get_cufft_bwd_phase - build under inference_mode(False)",
    "hyena_nd:HyenaND3D._eval_filter_cache - eval-only, built under inference_mode(False)",
    "*_CK_CACHE / *_COMPILED_KERNELS / *_META / *_SM_COUNT* / _BLACKWELL* / plan caches - hold no tensors",
    "nvfp4_mlp/attention_3d ring bookkeeping (_RING_*, _S15_RING_*) - ints / tokens / finalizers, no tensors (the "
    "ring tensors themselves come from the 3 creator sites, fixed)",
    "function-local dicts (mask_cache / ds_cache / down_cache / c1_cache) - die with the call",
)
G18_AUDIT_OUT_OF_SCOPE: tuple[str, ...] = (
    "ema_clip:get_bf16_scratch - grad-clip/optimizer path, never runs under inference_mode",
    "data.py (_BIT_SHIFTS_CACHE, _SPATIAL_COORD_CACHE, _IMAGENET_NORM_CACHE, *_PERM_CACHE), synthetic_t16 "
    "(_STATIC_TIME_IDX_CACHE), vos_aug_triton (_DEFAULT_SCRATCH_BY_DEVICE) - data/augmentation pipeline (dataloader "
    "side), never under inference_mode in train or eval",
)


# ------------------------------------------------------------------------------------------------------- helpers
def _resolve(site: G18Site) -> tuple[Any, str, Any]:
    """(owner object, attribute name, raw attribute value) for a site; raw = owner.__dict__ entry (no binding)."""
    mod = importlib.import_module(site.module)
    parts = site.qualname.split(".")
    owner: Any = mod
    for p in parts[:-1]:
        owner = getattr(owner, p)
    name = parts[-1]
    raw = owner.__dict__[name] if isinstance(owner, type) else getattr(owner, name)
    return owner, name, raw


def _source_has_tag(fn: Any) -> bool:
    try:
        f = inspect.unwrap(fn)
        return G18_PATCH_TAG in inspect.getsource(f)
    except (OSError, TypeError):
        return False


def _is_wrapper(fn: Any) -> bool:
    """True only for OUR wrapper object itself (a foreign `functools.wraps(ours)` copy inherits our `__dict__`
    markers, but not the identity marker)."""
    return callable(fn) and getattr(fn, "__dict__", {}).get("__g18_self__") is fn


def _escape(x: Any) -> tuple[Any, int]:
    """Replace inference tensors (also inside tuples/lists/dicts) by normal clones -> (value, count)."""
    if isinstance(x, torch.Tensor):
        if x.is_inference():
            with torch.inference_mode(False), torch.no_grad():
                return x.clone(), 1
        return x, 0
    if isinstance(x, tuple):
        vals = [_escape(v) for v in x]
        n = sum(c for _, c in vals)
        return (tuple(v for v, _ in vals) if n else x), n
    if isinstance(x, list):
        n = 0
        for i, v in enumerate(x):
            x[i], c = _escape(v)
            n += c
        return x, n
    if isinstance(x, dict):
        n = 0
        for k in list(x):
            x[k], c = _escape(x[k])
            n += c
        return x, n
    if hasattr(x, "__dict__") and type(x).__module__.startswith("second_opt.") and not isinstance(x, (type, nn.Module)):
        n = 0                                   # small holder objects (e.g. scratch dataclasses)
        for k, v in list(vars(x).items()):
            nv, c = _escape(v)
            if c:
                setattr(x, k, nv)
                n += c
        return x, n
    return x, 0


def _count_inference(x: Any, depth: int = 0) -> int:
    if depth > 6:
        return 0
    if isinstance(x, torch.Tensor):
        return int(x.is_inference())
    if isinstance(x, (tuple, list)):
        return sum(_count_inference(v, depth + 1) for v in x)
    if isinstance(x, dict):
        return sum(_count_inference(v, depth + 1) for v in x.values())
    return 0


def _make_wrapper(orig: Callable[..., Any], state: dict[str, bool]) -> Callable[..., Any]:
    @functools.wraps(orig)
    def g18_inference_safe_getter(*args: Any, **kwargs: Any) -> Any:
        if torch.compiler.is_compiling() or not state["active"] or not torch.is_inference_mode_enabled():
            return orig(*args, **kwargs)
        with torch.inference_mode(False), torch.no_grad():   # cache entries are born as normal tensors
            return orig(*args, **kwargs)

    w: Any = g18_inference_safe_getter
    if getattr(orig, "_torchdynamo_disable", False):        # keep `@torch._dynamo.disable` semantics
        w = torch._dynamo.disable(w)
    w.__g18_wrapper__ = True
    w.__g18_orig__ = orig
    w.__g18_state__ = state
    w.__g18_self__ = w
    return w


def _live_instances(classes: tuple[type, ...], roots: Iterable[Any] | None) -> list[Any]:
    out: list[Any] = []
    seen: set[int] = set()
    if roots is not None:
        for r in roots:
            subs = r.modules() if isinstance(r, nn.Module) else [r]
            for m in subs:
                m = getattr(m, "_orig_mod", m)
                if isinstance(m, classes) and id(m) not in seen:
                    seen.add(id(m))
                    out.append(m)
        return out
    with warnings.catch_warnings():                 # isinstance() on deprecated module proxies warns
        warnings.simplefilter("ignore")
        for o in gc.get_objects():
            try:
                if isinstance(o, classes) and id(o) not in seen:
                    seen.add(id(o))
                    out.append(o)
            except Exception:  # noqa: BLE001 - dead weakproxies / exotic __class__ properties
                continue
    return out


def _iter_caches(roots: Iterable[Any] | None) -> Iterable[tuple[str, Any, str]]:
    """Yield (label, owner, attr) for every known cache container (module globals + live instances)."""
    for mname, attr in G18_MODULE_CACHES:
        mod = sys.modules.get(mname)
        if mod is not None and isinstance(getattr(mod, attr, None), dict):
            yield f"{mname[len(_VOS):]}:{attr}", mod, attr
    by_cls: dict[type, tuple[str, ...]] = {}
    for (mname, cname), attrs in G18_INSTANCE_CACHES.items():
        mod = sys.modules.get(mname)
        cls = getattr(mod, cname, None) if mod is not None else None
        if isinstance(cls, type):
            by_cls[cls] = attrs
    if not by_cls:
        return
    roots_l = list(roots) if roots is not None else None
    lk4 = sys.modules.get(_VOS + "loss_kernels_q4")
    extra = list(getattr(lk4, "_LIVE_Q4_INSTANCES", ())) if lk4 is not None else []
    insts = _live_instances(tuple(by_cls), roots_l)
    seen = {id(i) for i in insts}
    insts += [i for i in extra if id(i) not in seen and isinstance(i, tuple(by_cls))]
    for inst in insts:
        for cls, attrs in by_cls.items():
            if isinstance(inst, cls):
                for a in attrs:
                    if isinstance(inst.__dict__.get(a), dict):
                        yield f"{type(inst).__name__}.{a}", inst, a


def find_inference_mode_cache_leaks(roots: Iterable[Any] | None = None) -> list[str]:
    """Non-mutating: every known cache container that currently holds an inference tensor (label x count)."""
    out = []
    for label, owner, attr in _iter_caches(roots):
        n = _count_inference(getattr(owner, attr))
        if n:
            out.append(f"{label} x{n}")
    return out


def sweep_inference_mode_caches(roots: Iterable[Any] | None = None) -> list[str]:
    """Replace inference tensors already sitting in known caches by normal clones (dict identity/order kept)."""
    out = []
    for label, owner, attr in _iter_caches(roots):
        d = getattr(owner, attr)
        n = 0
        for k in list(d):
            nv, c = _escape(d[k])
            if c:
                d[k] = nv
                n += c
        if n:
            out.append(f"{label} x{n}")
    return out


def upstream_patch_status() -> dict[str, str]:
    """Per site: "native" if the imported upstream function carries the `.patch` tag, else "unpatched"."""
    res = {}
    for s in G18_SITES:
        _, _, raw = _resolve(s)
        fn = raw.__g18_orig__ if _is_wrapper(raw) else raw
        res[s.key] = "native" if _source_has_tag(fn) else "unpatched"
    return res


# ------------------------------------------------------------------------------------------------ install state
@dataclass
class _Patched:
    site: G18Site
    owner: Any
    name: str
    orig: Any
    wrapper: Any
    aliases: list[tuple[Any, str]] = field(default_factory=list)


_LOCK = threading.RLock()
_STATE: dict[str, Any] = {"refs": 0, "patched": [], "native": [], "buried": [], "swept": []}


@dataclass
class G18Handle:
    _live: bool = True
    report: dict[str, Any] = field(default_factory=dict)

    def uninstall(self) -> None:
        if self._live:
            self._live = False
            uninstall_g18_inference_mode_cache_guards()


def g18_guards_installed() -> bool:
    return _STATE["refs"] > 0


def _rebind_aliases(orig: Any, wrapper: Any) -> list[tuple[Any, str]]:
    out = []
    for mname, mod in list(sys.modules.items()):
        if mod is None or not isinstance(mod, types.ModuleType):
            continue
        try:
            items = list(vars(mod).items())
        except Exception:  # noqa: BLE001 - exotic module objects
            continue
        for k, v in items:
            if v is orig:
                setattr(mod, k, wrapper)
                out.append((mod, k))
    return out


def install_g18_inference_mode_cache_guards(*, sweep: bool = True,
                                            roots: Iterable[Any] | None = None) -> G18Handle:
    """Process-wide, refcounted. Wraps every unpatched G18 site; optionally sweeps existing inference entries
    (`roots`: limit the instance sweep to these modules instead of a gc walk)."""
    with _LOCK:
        if _STATE["refs"] == 0:
            patched: list[_Patched] = []
            native: list[str] = []
            try:
                for s in G18_SITES:
                    owner, name, raw = _resolve(s)
                    if _is_wrapper(raw):             # a buried wrapper of ours from an earlier cycle: revive it
                        raw.__g18_state__["active"] = True
                        _STATE["buried"] = [b for b in _STATE["buried"] if b is not raw]
                        p = _Patched(s, owner, name, raw.__g18_orig__, raw)
                        if not isinstance(owner, type):
                            p.aliases = _rebind_aliases(raw.__g18_orig__, raw)
                        patched.append(p)
                        continue
                    if _source_has_tag(raw):
                        native.append(s.key)
                        continue
                    w = _make_wrapper(raw, {"active": True})
                    setattr(owner, name, w)
                    p = _Patched(s, owner, name, raw, w)
                    patched.append(p)
                    if not isinstance(owner, type):
                        p.aliases = _rebind_aliases(raw, w)
            except BaseException:                    # transactional: undo whatever was applied, re-raise
                _STATE["patched"] = patched
                _restore_all()
                raise
            _STATE["patched"], _STATE["native"] = patched, native
        _STATE["refs"] += 1
        if sweep:
            swept = sweep_inference_mode_caches(roots)
        else:
            swept = []
            leaks = find_inference_mode_cache_leaks(roots)
            if leaks:
                try:
                    warnings.warn("G18-C: guards installed with sweep=False while caches already hold inference "
                                  f"tensors {leaks}; an in-place getter (e.g. `_get_scratch(zero=True)`) would now "
                                  "raise. Call `sweep_inference_mode_caches()` or install before the first inference "
                                  "forward.", RuntimeWarning, stacklevel=2)
                except BaseException:                # `-W error`: do not leave a ref held without a handle
                    uninstall_g18_inference_mode_cache_guards()
                    raise
        _STATE["swept"] += swept
        return G18Handle(report={"wrapped": [p.site.key for p in _STATE["patched"]], "native": list(_STATE["native"]),
                                 "swept": swept,
                                 "aliases": sorted({f"{m.__name__}.{k}" for p in _STATE["patched"]
                                                    for m, k in p.aliases if m.__name__ != p.site.module})})


def uninstall_g18_inference_mode_cache_guards(handle: G18Handle | None = None) -> None:
    if handle is not None:
        handle.uninstall()
        return
    with _LOCK:
        if _STATE["refs"] <= 0:
            return
        _STATE["refs"] -= 1
        if _STATE["refs"] > 0:
            return
        _restore_all()


def _restore_all() -> None:
    for p in reversed(_STATE["patched"]):
        cur = p.owner.__dict__.get(p.name) if isinstance(p.owner, type) else getattr(p.owner, p.name, None)
        if cur is p.wrapper:
            setattr(p.owner, p.name, p.orig)
        else:                                        # someone wrapped us afterwards: never clobber, go pass-through
            p.wrapper.__g18_state__["active"] = False
            if not any(b is p.wrapper for b in _STATE["buried"]):
                _STATE["buried"].append(p.wrapper)
        if not isinstance(p.owner, type):
            for m, k in p.aliases:
                if getattr(m, k, None) is p.wrapper:
                    setattr(m, k, p.orig)
            _rebind_aliases(p.wrapper, p.orig)       # also aliases made by modules imported while installed
    _STATE["patched"], _STATE["native"] = [], []


# ------------------------------------------------------------------------------------------------- site probe
def _fake(**attrs: Any) -> types.SimpleNamespace:
    return types.SimpleNamespace(**attrs)


def _probe_calls(dev: torch.device) -> dict[str, tuple[Callable[[], Any], Callable[[], dict], bool]]:
    """site key -> (call(), cache_dict_getter(), exact_values). Each call() starts from an EMPTY cache."""
    from second_opt.vos import attention_3d as a3d
    from second_opt.vos import loss_kernels_q4 as lk4
    from second_opt.vos import metrics as mt
    from second_opt.vos import models as M
    from second_opt.vos import nvfp4_mlp as nv4m
    from second_opt.vos import nvfp4_qkv as nvq
    from second_opt.vos import regional_compile as rc
    from second_opt.vos.gmoe import gluon_tcgen05_moe as gm

    calls: dict[str, tuple[Callable[[], Any], Callable[[], dict], bool]] = {}

    def inst(key: str, cls: Any, meth: str, attr: str, exact: bool, mk_args: Callable[[], tuple], **extra: Any) -> None:
        holder: dict[str, Any] = {}

        def call() -> Any:
            holder["self"] = _fake(**{attr: {}}, **extra)
            return getattr(cls, meth)(holder["self"], *mk_args())

        calls[key] = (call, lambda: getattr(holder["self"], attr), exact)

    def glob(key: str, mod: Any, fn: str, cache: str, exact: bool, mk_args: Callable[[], tuple],
             kw: dict | None = None) -> None:
        def call() -> Any:
            getattr(mod, cache).clear()
            return getattr(mod, fn)(*mk_args(), **(kw or {}))

        calls[key] = (call, lambda: getattr(mod, cache), exact)

    g = torch.Generator(device="cpu").manual_seed(7)
    p_s8 = torch.rand(2 * 3, 1, 8, 8, generator=g).to(dev)
    u_fl = (torch.rand(2, 3, 4, 4, 2, generator=g) * 0.2 - 0.1).to(dev)
    ring = torch.zeros(8, device=dev)
    inst("models:VOSHybridBlock._get_block_causal_mask", M.VOSHybridBlock, "_get_block_causal_mask",
         "_causal_mask_cache", True, lambda: (3, 4, dev))
    inst("models:FlowGuidedS8AnchorCorr._get_base_yx", M.FlowGuidedS8AnchorCorr, "_get_base_yx", "_grid_cache", True,
         lambda: (6, 5, dev))
    inst("models:DeVOSDeformableSkip._get_base_xy", M.DeVOSDeformableSkip, "_get_base_xy", "_grid_cache", True,
         lambda: (6, 5, dev))
    inst("models:S8WindowFusionV2._warp_prev_mask_s8", M.S8WindowFusionV2, "_warp_prev_mask_s8", "_grid_cache", True,
         lambda: (p_s8, u_fl, 2, 3, 8, 8))
    inst("models:DeltaGridCompressor._get_ropes", M.DeltaGridCompressor, "_get_ropes", "_rope_cache", True,
         lambda: (8, 6, dev), use_rope=True, grid_size=4, head_dim=16)
    inst("models:DeltaGridDecoder._get_ropes", M.DeltaGridDecoder, "_get_ropes", "_rope_cache", True,
         lambda: (8, 6, 4, 3, 2, dev), use_rope=True, head_dim=16)
    inst("models:AllPairsAnchorCostVolume._get_coords", M.AllPairsAnchorCostVolume, "_get_coords", "_coord_cache",
         True, lambda: (6, 5, dev))
    inst("models:AllPairsAnchorCostVolumeV2._get_coords", M.AllPairsAnchorCostVolumeV2, "_get_coords", "_coord_cache",
         True, lambda: (6, 5, dev))
    inst("models:SAMURAIMotionGate._get_yx", M.SAMURAIMotionGate, "_get_yx", "_grid_cache", True, lambda: (6, 5, dev))
    inst("models:SAMURAIMotionGate._get_scan_masks", M.SAMURAIMotionGate, "_get_scan_masks", "_scan_mask_cache", True,
         lambda: (5, dev))
    inst("models:SelfBootstrappedMultiFrameBank._get_ptr_grid_yx", M.SelfBootstrappedMultiFrameBank,
         "_get_ptr_grid_yx", "_ptr_grid_cache", True, lambda: (6, 5, dev))
    inst("models:MVANetROIRefiner._get_grid_yx", M.MVANetROIRefiner, "_get_grid_yx", "_grid_cache", True,
         lambda: (6, 5, dev))
    inst("regional_compile:CompilableVOSLoss._get_zero_ignore_mask", rc.CompilableVOSLoss, "_get_zero_ignore_mask",
         "_zero_ignore_cache", True, lambda: (2, 3, 8, 8, dev))
    inst("regional_compile:CompilableVOSLoss._get_zero_distractor_mask", rc.CompilableVOSLoss,
         "_get_zero_distractor_mask", "_zero_distractor_cache", True, lambda: (2, 3, 8, 8, dev))
    glob("loss_kernels_q4:_get_dummies", lk4, "_get_dummies", "_DUMMY_CACHE", True, lambda: (dev,))
    glob("loss_kernels_q4:_get_ones", lk4, "_get_ones", "_ONES_CACHE", True, lambda: ((2, 3), dev))
    glob("loss_kernels_q4:_get_scratch", lk4, "_get_scratch", "_SCRATCH_CACHE", True,
         lambda: ("g18_probe", (4, 5), torch.float32, dev, 0), {"zero": True})
    inst("loss_kernels_q4:VOSLossQ4._get_zero_distractor_mask", lk4.VOSLossQ4, "_get_zero_distractor_mask",
         "_zero_distractor_cache", True, lambda: (2, 3, 8, 8, dev))
    glob("nvfp4_qkv:_empty_sentinel", nvq, "_empty_sentinel", "_EMPTY_SENTINELS", True, lambda: (dev, torch.bfloat16))
    glob("nvfp4_mlp:_get_gpu_sr_seed_buf", nv4m, "_get_gpu_sr_seed_buf", "_GPU_SR_SEED_BUFS", True,
         lambda: (torch.device(dev.type, 0) if dev.type == "cuda" else dev,))
    if dev.type == "cuda":
        glob("attention_3d:_get_cudnn_dev_scratch", a3d, "_get_cudnn_dev_scratch", "_CUDNN_DEV_SCRATCH_CACHE", False,
             lambda: (dev, 64))
        glob("attention_3d:_get_cudnn_const_scalars", a3d, "_get_cudnn_const_scalars", "_CUDNN_CONST_SCALARS_CACHE",
             True, lambda: (dev,))
    glob("attention_3d:_s15_get_ds_ring", a3d, "_s15_get_ds_ring", "_S15_DS_RINGS", True, lambda: (ring,))
    for key, mod, fn in (("nvfp4_mlp:create_nvfp4_amax_ring", nv4m, "create_nvfp4_amax_ring"),
                         ("nvfp4_qkv:create_nvfp4_qkv_amax_ring", nvq, "create_nvfp4_qkv_amax_ring"),
                         ("attention_3d:create_s15_amax_ring", a3d, "create_s15_amax_ring")):
        def mk(mod: Any = mod, fn: str = fn) -> tuple[Callable[[], Any], Callable[[], dict], bool]:
            held: dict[str, Any] = {}

            def call() -> Any:
                held["ring"] = getattr(mod, fn)(dev)
                return held["ring"]

            return call, lambda: {"ring": held["ring"]}, True
        calls[key] = mk()
    glob("metrics:_disk_kernel_torch", mt, "_disk_kernel_torch", "_DISK_KERNEL_TORCH_CACHE", True, lambda: (2, dev))
    inst("metrics:VOSLoss._device_scalar", mt.VOSLoss, "_device_scalar", "_scalar_cache", True, lambda: (dev, 0.25))
    glob("gmoe.gluon_tcgen05_moe:_get_lwr_buffers", gm, "_get_lwr_buffers", "_LWR_WORKSPACE", False,
         lambda: (dev, 4, 2, 8))
    return calls


def _tensors(x: Any) -> list[torch.Tensor]:
    if isinstance(x, torch.Tensor):
        return [x]
    if isinstance(x, (tuple, list)):
        return [t for v in x for t in _tensors(v)]
    if isinstance(x, dict):
        return [t for v in x.values() for t in _tensors(v)]
    return []


def _same(a: Any, b: Any, exact: bool) -> bool:
    ta, tb = _tensors(a), _tensors(b)
    if len(ta) != len(tb):
        return False
    for x, y in zip(ta, tb):
        if x.shape != y.shape or x.dtype != y.dtype or x.device != y.device:
            return False
        if exact and not torch.equal(x, y):
            return False
    return True


def g18_site_probe(dev: torch.device | str = "cpu") -> dict[str, dict[str, Any]]:
    """For every site: first call under `torch.inference_mode()` from an empty cache, then check in grad mode.

    leak        - the cache holds an inference tensor
    inplace_ok  - in-place update of every cached tensor outside inference mode works (scratch / ring reuse)
    autograd_ok - a grad-mode op that SAVES each floating cached tensor for backward works (`w * t`)
    parity      - inference-born value == grad-mode-born value (bitwise; shape/dtype only for torch.empty scratch)
    """
    dev = torch.device(dev)
    calls = _probe_calls(dev)
    res: dict[str, dict[str, Any]] = {}
    for key, (call, cache, exact) in calls.items():
        with torch.inference_mode():
            out_inf = call()
        entries = list(cache().values())
        leak = _count_inference(entries) > 0
        snap = [t.clone() for t in _tensors(entries)] if not leak else None
        inplace_ok = autograd_ok = True
        err = ""
        for t in _tensors(entries):
            try:
                t.copy_(t.clone())
            except RuntimeError as e:
                inplace_ok, err = False, str(e)[:80]
            if t.is_floating_point() and t.numel():
                try:
                    w = torch.ones((), device=t.device, requires_grad=True)
                    (w * t).sum().backward()
                except RuntimeError as e:
                    autograd_ok, err = False, str(e)[:80]
        if snap is not None:                     # the in-place probe must not have changed values (bitwise: an
            inplace_ok = inplace_ok and all(     # uninitialised torch.empty scratch may hold NaN patterns)
                torch.equal(a.contiguous().view(-1).view(torch.uint8), b.contiguous().view(-1).view(torch.uint8))
                for a, b in zip(snap, _tensors(entries)))
        out_ref = call()                         # same site, grad mode, empty cache
        res[key] = {"leak": leak, "inplace_ok": inplace_ok, "autograd_ok": autograd_ok,
                    "parity": _same(out_inf, out_ref, exact), "n_cached": len(_tensors(entries)), "err": err}
    return res
