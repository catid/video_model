"""Opt-in G79-A1 frozen WS3 teacher execution on SM103.

Install on a loaded SelfKDTeacherHandle before student training. The lease owns
its packed view and graph buffers. Finish a call before editing teacher weights.
The two approximate modes change FFT rounding. fp8_fast also quantizes trunk
projections, attention and experts. No student or optimizer changes are needed.
"""
from __future__ import annotations

from collections import Counter, OrderedDict
from contextlib import ExitStack, contextmanager, nullcontext
from copy import copy, deepcopy
from dataclasses import dataclass
from enum import Enum
from functools import lru_cache, partial
import gc
import inspect
import math
import operator
from pathlib import Path
import threading
from types import MethodType, SimpleNamespace
from unittest.mock import patch
import weakref

import torch
from torch import nn
from torch._dynamo.comptime import comptime
from torch._library.effects import EffectType

from second_opt.vos import self_kd as self_kd_mod

from gb300_speedup_lab.walnut_h4k4_lab import (
    g63a_pr2i_w24_soup7_streaming_eval_accel_sm103 as g63a,
    g63b_pr2i_g62_128m_o1_cudagraph_fps_sm103 as g63b,
)

_INSTALL_LOCK = threading.RLock()
_QUARANTINE_LOCK = threading.RLock()
_QUARANTINED_RESOURCES = set()
_RETIRED = "SelfKDTeacherHandle has been retired and cannot execute forward_teacher()"
_METHODS = ("forward_teacher", "close", "retire")
_NATIVE_MODULE_CALL = inspect.getattr_static(nn.Module, "__call__")
_NATIVE_CALL_IMPL = inspect.getattr_static(nn.Module, "_call_impl")
_NATIVE_LINEAR_FORWARD = inspect.getattr_static(nn.Linear, "forward")
_NATIVE_SELFKD_FORWARD = inspect.getattr_static(self_kd_mod.SelfKDTeacherHandle, "forward_teacher")
_NO_GRAD_TEMPLATE = torch.no_grad()(lambda: None)
_UNSET = object()
_OK, _RETRY, _FATAL = 0, 1, 2  # MAX on the private CPU control group
_EXACT_FFT_OWNER = SimpleNamespace(enable_hyena_tc_fft_eval=False)


def files_sha256():
    module = Path(__file__).resolve()
    hashes = g63a.verify_pr2i_hashes()
    hashes.update(module=g63a._sha(module), tests=g63a._sha(module.parent / "tests" / ("test_" + module.name)),
                  g63a=g63a._sha(Path(g63a.__file__)), g63b=g63a._sha(Path(g63b.__file__)))
    hashes.update(g67=g63a._sha(module.with_name("g67_pr2i_g65_async_prefetch_triton_aug_sm103.py")),
                  g65=g63a._sha(module.with_name("g65_pr2i_g62_stage3_train_accel_sm103.py")),
                  g62=g63a._sha(module.with_name("g62_pr2i_stage3_realsoup_repin_sm103.py")),
                  g28a=g63a._sha(module.with_name("g28_flagship_v3_compat_fast_teacher_sm103.py")),
                  g26c=g63a._sha(module.with_name("g26_1024_gmoe_dau_swiglu_router_sm103.py")),
                  grouped_mm=g63a._sha(module.with_name("fp8_nvfp4_grouped_mm_sm103.py")))
    sampler = module.parent / "g83c_endpoint_preserving_t64_sampler.py"
    hashes.update(g83c=g63a._sha(sampler), g83c_tests=g63a._sha(module.parent / "tests" / ("test_" + sampler.name)),
                  g83c_runner=g63a._sha(module.parent / "run_g83c_train_vos.py"))
    hashes.update({name: g63a._sha(path) for name, path in g63a._PROVIDERS.items()})
    return hashes


@dataclass(frozen=True)
class _Dependencies:
    settings: tuple
    modules: tuple
    tensors: tuple
    hooks: tuple
    safe: bool


_INTERNAL = {"_parameters", "_buffers", "_modules", "_non_persistent_buffers_set", "training"}
_RUNTIME_CACHE_DICTS = frozenset({
    "_eval_filter_cache",
    "_rope_cache",
    "_rope_tables",
    "_asym_rope_tables",
    "_cached_rope",
    "_coord_cache",
    "_grid_cache",
    "_scan_mask_cache",
    "_ptr_grid_cache",
    "_causal_mask_cache",
})
_CHECKPOINT_HOOKS = frozenset({"_state_dict_hooks", "_state_dict_pre_hooks",
                               "_load_state_dict_pre_hooks", "_load_state_dict_post_hooks"})


def _diagnostic(name):
    return name.startswith("_last_") or name == "_pre_occ_last"


def _cache(name, value):
    return name in _RUNTIME_CACHE_DICTS and isinstance(value, dict)


@lru_cache(maxsize=256)
def _policy_names(names):
    # Module layouts repeat across blocks. Cache only the names, never values.
    return tuple(name for name in names if name not in _INTERNAL
                 and not (name.startswith("_") and "_hooks" in name)
                 and not _diagnostic(name))


def _tap_state(handle):
    """Return the registered tap ID and whether native capture can be mirrored."""
    from second_opt.vos.self_kd import _DecoderTapCapture

    tap = handle.teacher_tap_capture
    if tap is None:
        return None, True
    if (type(tap) is not _DecoderTapCapture
            or vars(tap).keys() != {"holder", "_require_grad_enabled", "_active", "_handle"}
            or tap._require_grad_enabled is not False or type(tap._active) is not bool
            or type(tap.holder) is not list or len(tap.holder) != 1):
        return None, False
    registration = tap._handle
    if registration is None:
        return None, True
    decoder = getattr(handle.model, "decoder", None)
    hooks = getattr(decoder, "_forward_pre_hooks", {})
    if (type(registration) is not torch.utils.hooks.RemovableHandle
            or registration.hooks_dict_ref() is not hooks
            or registration.id in decoder._forward_pre_hooks_with_kwargs):
        return None, False
    hook = hooks.get(registration.id)
    if (hook is None or getattr(hook, "__code__", None) not in _DecoderTapCapture.__init__.__code__.co_consts
            or not getattr(hook, "__closure__", None) or hook.__closure__[0].cell_contents is not tap):
        return None, False
    return registration.id, True


def _execution_policy():
    from second_opt.vos.sm103_speedups import hyena_nvsubq_sm103

    g29 = g63a._providers().g29
    return (hyena_nvsubq_sm103.is_nvsubq_enabled(), g29._HYENA_SHIM_REFS[0], g29._HYENA_GLOBAL_REFS[0],
            torch.backends.cudnn.allow_tf32, torch.backends.cudnn.deterministic, torch.get_float32_matmul_precision())


def _native_function(fn, module, qualname):
    return (inspect.isfunction(fn) and fn.__module__ == module.__name__
            and fn.__qualname__ == qualname and fn.__globals__ is vars(module)
            and fn.__code__.co_filename == module.__file__
            and fn.__code__.co_name == qualname.rsplit(".", 1)[-1]
            and fn.__closure__ is None)


_DISPATCH_NAMES = ("__call__", "forward", "_call_impl")


def _raw_dispatch(cls):
    return tuple(inspect.getattr_static(cls, name, None) for name in _DISPATCH_NAMES)


def _native_module_methods(cls, methods):
    call, _, impl = methods
    return (all(inspect.isfunction(raw) and raw is getattr(cls, name)
                for name, raw in zip(_DISPATCH_NAMES, methods))
            and call is _NATIVE_MODULE_CALL and impl is _NATIVE_CALL_IMPL
            and _native_function(call, nn.modules.module, "Module._wrapped_call_impl")
            and _native_function(impl, nn.modules.module, "Module._call_impl"))


def _is_native_module_dispatch(mod):
    cls = type(mod)
    return _native_module_methods(cls, _raw_dispatch(cls))


def _native_linear_methods(methods):
    _, fn, _ = methods
    return (_native_module_methods(nn.Linear, methods)
            and fn is _NATIVE_LINEAR_FORWARD and _native_function(fn, nn.modules.linear, "Linear.forward")
            and fn.__code__.co_names == ("F", "linear", "weight", "bias")
            and fn.__defaults__ is None and fn.__kwdefaults__ is None)


def _is_native_linear_dispatch(layer):
    return type(layer) is nn.Linear and _native_linear_methods(_raw_dispatch(nn.Linear))


def _dependency_signature(handle, device=None):
    """Keep metadata only. Even nonpersistent buffers can become graph inputs."""
    from second_opt.vos.pre_mem_vis import vis_pre_model_output_hook

    model = handle.model
    tap_id, safe = _tap_state(handle)
    # Check each class once per snapshot. A descriptor can return the original
    # function on class access while changing the bound method on instances.
    dispatch_ids = {}

    def dispatch_signature(cls):
        nonlocal safe
        if cls not in dispatch_ids:
            methods = _raw_dispatch(cls)
            native = _native_linear_methods(methods) if cls is nn.Linear else _native_module_methods(cls, methods)
            if not native:
                safe = False
            dispatch_ids[cls] = tuple(map(id, methods))
        return dispatch_ids[cls]

    linear_dispatch = dispatch_signature(nn.Linear)
    cfg = getattr(model, "config", None)

    scalar_types = (type(None), bool, int, float, str, bytes, torch.dtype, torch.device)

    def tensor_metadata(t):
        nonlocal safe
        version = None if t.is_inference() else t._version
        if version is None or (device is not None and t.device != device) or t.layout != torch.strided:
            safe = False
        ptr, stride = (t.data_ptr(), t.stride()) if t.layout == torch.strided else (None, None)
        return id(t), ptr, version, t.shape, stride, t.dtype, t.device

    def snapshot(value, depth=0):
        nonlocal safe
        cls = type(value)
        if cls in scalar_types:
            return cls, value
        if isinstance(value, Enum):
            return cls, value.name
        if isinstance(value, type):
            return type, id(value)
        if isinstance(value, torch.Tensor):
            # RoutedExperts keeps its BF16 shadows outside the buffer registry.
            return (torch.Tensor, *tensor_metadata(value))
        if depth < 32:
            if cls in (tuple, list, torch.Size):
                return cls, tuple(snapshot(v, depth + 1) for v in value)
            if cls in (frozenset, set):
                return cls, frozenset(snapshot(v, depth + 1) for v in value)
            if cls in (dict, OrderedDict):
                return cls, tuple((snapshot(k, depth + 1), snapshot(v, depth + 1)) for k, v in value.items())
        # Never compare user objects (or tensors) by value, or retain them.
        safe = False
        return id(cls), id(value)

    config = snapshot(vars(cfg)) if hasattr(cfg, "__dict__") else snapshot(cfg)
    hooks, modules, tensors = [], [], []
    registry = vars(nn.modules.module)
    for name, table in registry.items():
        if name.startswith("_global_") and name.endswith("_hooks") and table:
            hooks.extend((name, key, id(fn)) for key, fn in table.items())
    for path, mod in model.named_modules(remove_duplicate=False):
        mid = id(mod)
        state = vars(mod)
        attrs = tuple((name, snapshot(state[name])) for name in _policy_names(tuple(state))
                      if (name != "config" or state[name] is not cfg) and not _cache(name, state[name]))
        cls = type(mod)
        dispatch = dispatch_signature(cls)
        modules.append((path, cls, mid, mod.training, attrs, dispatch))
        # Instance overrides may be closures bound to the original module.
        if (mod.training or "forward" in state or "_call_impl" in state
                or mod._compiled_call_impl is not None):
            safe = False
        if mod._forward_pre_hooks or mod._forward_hooks or mod._backward_hooks or mod._backward_pre_hooks:
            for name in ("_forward_pre_hooks", "_forward_hooks", "_backward_pre_hooks", "_backward_hooks"):
                for key, fn in getattr(mod, name).items():
                    if name == "_forward_pre_hooks" and key == tap_id and mod is model.decoder:
                        continue
                    # PR-2K installs this output publisher on Soup7 itself.
                    if name == "_forward_hooks" and mod is model and fn is vis_pre_model_output_hook:
                        modules.append((mid, key, id(fn)))
                        continue
                    hooks.append((mid, name, key, id(fn)))
        for kind, table in (("p", mod._parameters), ("b", mod._buffers)):
            for name, t in table.items():
                if t is None:
                    tensors.append((mid, kind, name, None))
                    continue
                tensors.append((mid, kind, name, *tensor_metadata(t)))
                if t._backward_hooks or getattr(t, "_post_accumulate_grad_hooks", None):
                    for attr in ("_backward_hooks", "_post_accumulate_grad_hooks"):
                        hooks.extend((id(t), attr, k, id(f)) for k, f in (getattr(t, attr, None) or {}).items())
    settings = (handle.cfg.teacher_dtype, bool(handle.meta.get("accepts_valid_objects", False)),
                type(cfg), id(cfg), config, _execution_policy(), linear_dispatch)
    return _Dependencies(settings, tuple(modules), tuple(tensors), tuple(hooks), safe and not hooks)


def _batch_step(batch, size, cap, cuda_graph):
    if cap == "auto":
        cap = 1 if cuda_graph and size >= 1024 and batch > 1 else None
    return batch if cap is None or batch <= cap else math.gcd(batch, cap)


def _chunked(run, inputs, step):
    # Slice clips only. The prompt's K siblings jointly determine one trunk feature.
    batch = inputs[0].size(0)
    if step == batch:
        return run(inputs)
    parts = [run(tuple(t[i:i + step] if t is not None else None for t in inputs))
             for i in range(0, batch, step)]
    out = {k: torch.cat([p[0][k] for p in parts], 0) for k in parts[0][0]}
    feat = torch.cat([p[1] for p in parts], 0) if parts[0][1] is not None else None
    return out, feat


def _private_view(module, memo):
    # G63B shares unmodified paths and hook dicts. Isolate module attributes,
    # caches and hook registration while retaining the frozen tensor storages.
    if module is None or module in memo:
        return memo.get(module)
    view = memo[module] = copy(module)
    view._modules = {n: _private_view(m, memo) for n, m in module._modules.items()}
    view._buffers = module._buffers.copy()
    view._parameters = module._parameters.copy()
    for name, value in vars(module).items():
        if name in _CHECKPOINT_HOOKS:
            # Checkpoint callbacks can close over the public handle and its lease.
            setattr(view, name, OrderedDict())
        elif _diagnostic(name) or _cache(name, value):
            setattr(view, name, {} if isinstance(value, dict) else None)
        elif "_hooks" in name and isinstance(value, dict):
            setattr(view, name, value.copy())
    return view


def _pack(model, compile_vision, *, disable_graphs=False):
    view = _private_view(model, {})
    # The only permitted decoder pre-hook belongs to the source tap.
    view.decoder._forward_pre_hooks.clear()
    packed = g63b._pack_convolutions(view)
    if compile_vision:
        for name in ("stem", "decoder", "mid_corr_block"):
            layer = getattr(packed, name)
            if layer is not None:
                if disable_graphs:
                    layer = torch.compile(layer, backend="inductor", fullgraph=False,
                                          options={"triton.cudagraphs": False})
                else:
                    layer = torch.compile(layer, backend="inductor", mode="default", fullgraph=False)
                setattr(packed, name, layer)
    return packed


def _targets(model):
    from second_opt.vos.gmoe.layers import VideoGroupedMoE

    dense, experts = [], []
    for block in model.blocks:
        skip = set()
        if block.kind == "A":
            skip.update((block.mixer.wq, block.mixer.wk, block.mixer.wv))
        for layer in block.modules():
            if isinstance(layer, VideoGroupedMoE):
                experts.append(layer)
                skip.update(layer.modules())
            elif isinstance(layer, nn.Linear) and layer not in skip:
                k, n = layer.in_features, layer.out_features
                if min(k, n) >= 512 and k % 32 == n % 32 == 0:
                    dense.append(layer)
    return dense, experts


def _dense_forward(layer, weights, counts, x, *, role=None, slot=None):
    from second_opt.vos.fp8_linear import _exec_mxfp8_quant_swizzled, _mxfp8_scaled_mm_fast

    mat = x.reshape(-1, layer.in_features)
    m = mat.size(0)
    if m < 128:
        return type(layer).forward(layer, x)
    with torch.autocast("cuda", enabled=False):
        # Quantization pads M, including the eight prefix rows of each clip.
        # Only wq publishes a value. wk/wv can consume it strictly within this
        # Python forward. Holding x itself prevents object or address recycling.
        share = role is not None and not x.is_inference()
        if (share and role != "wq" and slot and slot[0] is x
                and slot[1] == x.data_ptr() and slot[2] == x._version):
            q, scale = slot[3:]
            counts["shared_hyena_quant"] += 1
        else:
            q, scale, _, _ = _exec_mxfp8_quant_swizzled(mat.bfloat16(), False, True, False)
            if share and role == "wq":
                slot[:] = [x, x.data_ptr(), x._version, q, scale]
        if role == "wv":
            slot.clear()
        wt, sw = weights
        y = _mxfp8_scaled_mm_fast(q, wt, scale, sw, output_dtype=torch.bfloat16)[:m, :layer.out_features]
        if layer.bias is not None:
            y = y + layer.bias.to(y.dtype)
    counts["mxfp8_dense"] += 1
    return y.view(*x.shape[:-1], layer.out_features)


class _CachePins:
    """Tensor storage shared with the finalizer. Mixer keys must stay weak."""

    def __init__(self, g29):
        self.eager_cache = weakref.WeakKeyDictionary()
        self.eager_pins = []
        self.moe_cache = g29._G29TeacherMoECache()
        self.closed = False

    def clear_eager(self, g29):
        try:
            _release_pins(g29, self.eager_pins)
        finally:
            self.eager_cache.clear()

    def close(self, g29):
        self.closed = True
        try:
            self.clear_eager(g29)
        finally:
            self.moe_cache.clear()


class _Owner:
    def __init__(self, model, stages, g29):
        self.model = model
        self.g29 = g29
        self.pins = _CachePins(g29)
        self.eager_cache = self.pins.eager_cache
        self.eager_pins = self.pins.eager_pins
        self.caches = [(mod, name) for mod in model.modules() for name, value in vars(mod).items()
                       if _cache(name, value)]
        self.enable_hyena_tc_fft_eval = "fft" in stages
        self.use_static_mxfp8 = self.use_static_mxfp8_experts = self.use_shared_gmoe_x_quant = "sdpa" in stages
        self._g29_moe_cache = self.pins.moe_cache
        self.dense, self.experts = _targets(model) if self.use_static_mxfp8 else ([], [])
        self.roles = {getattr(b.mixer, name): name for b in model.blocks if b.kind == "H"
                      for name in ("wq", "wk", "wv")} if self.use_static_mxfp8 else {}

    @property
    def _closed(self):
        return self.pins.closed

    @contextmanager
    def activate(self, g29, counts):
        # Scoped to Python execution. Graph replay needs only the pinned weights.
        owner_ref = weakref.ref(self)
        with ExitStack() as stack:
            stack.enter_context(patch.object(g29._TLS, "active_g29_teacher_v2", self, create=True))
            slot = []
            for layer in self.dense:
                pair = self._g29_moe_cache.get_or_quant_linear_2d(layer.weight)
                forward = partial(_dense_forward, layer, pair, counts, role=self.roles.get(layer), slot=slot)
                stack.enter_context(patch.object(layer, "forward", forward))
            for gm in self.experts:
                forward = partial(g29._exec_teacher_v2_gmoe_forward, type(gm).forward, gm)
                stack.enter_context(patch.object(gm, "forward", forward))
            owners = g29._G29_TEACHER_GMOE_OWNERS
            try:
                with g29._LOCK:
                    for gm in self.experts:
                        owners[id(gm)] = owner_ref
                yield slot
            finally:
                slot.clear()
                with g29._LOCK:
                    for gm in self.experts:
                        if owners.get(id(gm)) is owner_ref:
                            owners.pop(id(gm))

    def finish_graph(self, plan):
        # Warmup tables can be read directly by captured kernels. Transfer the
        # dictionaries intact so another shape never owns their last reference.
        for mod, name in self.caches:
            cache = getattr(mod, name)
            if cache:
                plan.tables.append(cache)
                setattr(mod, name, {})

    def finish_eager(self, limit):
        # _engines appends the same dictionaries and side tensors on every hit.
        self.eager_pins[:] = {id(x): x for x in self.eager_pins}.values()
        if (sum(map(len, self.eager_cache.values())) > max(8, limit * 4)
                or any(len(filters) >= 8 for filters in self.eager_cache.values())):
            self.pins.clear_eager(self.g29)
        for mod, name in self.caches:
            cache = getattr(mod, name)
            if len(cache) > limit:
                cache.clear()

    def clear_tables(self):
        for mod, name in self.caches:
            getattr(mod, name).clear()


def _release_pins(g29, pins):
    with g29._LOCK:
        for obj in pins:
            if not isinstance(obj, dict):
                continue
            # PyTree treats dict subclasses such as _SpatialFilters as leaves.
            stack = [obj]
            while stack:
                item = stack.pop()
                if isinstance(item, dict):
                    stack.extend(item.values())
                elif isinstance(item, (tuple, list)):
                    stack.extend(item)
                elif torch.is_tensor(item):
                    entry = g29._EVAL_KF_TC_SIDE.get(id(item))
                    if entry is not None and entry[0]() is item:
                        g29._EVAL_KF_TC_SIDE.pop(id(item))
            obj.clear()
        pins.clear()
        g29._drain_dead_eval_kf_locked()


@contextmanager
def _capture_graph(plan, stream):
    enabled = gc.isenabled()
    try:
        gc.disable()
        plan.capturing = True
        plan.phase = "capture_begin"
        if plan.capture_error_mode is None:
            context = torch.cuda.graph(plan.graph, stream=stream, pool=plan.pool.id)
        else:
            context = torch.cuda.graph(plan.graph, stream=stream, pool=plan.pool.id,
                                       capture_error_mode=plan.capture_error_mode)
        with context:
            plan.phase = "capture_body"
            yield
            plan.phase = "capture_end"
        plan.phase = "captured"
    finally:
        plan.capturing = False
        if enabled:
            gc.enable()


def _teacher_output(raw, feat):
    out = {"mask_logits": raw["mask_logits"].detach()}
    if raw.get("occ_logits") is not None:
        out["occ_logits"] = raw["occ_logits"].detach()
    return out, feat.detach() if isinstance(feat, torch.Tensor) else None


def _forward(model, inputs, tap, slot=None):
    frames, prompt, valid = inputs
    extra = {} if valid is None else {"valid_objects": valid}
    if tap is not None:
        tap.activate()
    try:
        raw = model(frames, prompt, return_aux=False, **extra)
        return _teacher_output(raw, tap.pop() if tap is not None else None)
    finally:
        if slot is not None:
            slot.clear()
        if tap is not None:
            tap.reset()


def _owned(result):
    out, feat = result
    return {k: t.detach().clone() for k, t in out.items()}, feat.detach().clone() if feat is not None else None


class _PreCaptureOOM(torch.cuda.OutOfMemoryError):
    """A graph build failed before capture and all of its work drained safely."""


class _Plan:
    def __init__(self, capture_error_mode=None):
        self.capture_error_mode = capture_error_mode
        self.phase = "allocation"
        self.pins = []
        self.tables = []
        self.capturing = False
        self.graph = self.pool = self.inputs = self.outputs = None

    def capture(self, inputs, stream, forward, stack, counts):
        # Independent pools allow arbitrary LRU replay and eviction order.
        self.pool = torch.cuda.MemPool()
        self.graph = torch.cuda.CUDAGraph()
        self.inputs = tuple(t.contiguous().clone() if t is not None else None for t in inputs)
        self.phase = "warmup"
        g63a._pin_hyena_tables(stack, self, self.pins)
        forward(self.inputs)
        counts.clear()
        with _capture_graph(self, stream):
            self.outputs = forward(self.inputs)

    def replay(self, inputs):
        self.phase = "copy"
        for dst, src in zip(self.inputs, inputs, strict=True):
            if dst is not None:
                dst.copy_(src)
        self.phase = "replay"
        self.graph.replay()
        self.phase = "clone"
        return _owned(self.outputs)

    def close(self, g29):
        self.graph = self.inputs = self.outputs = None
        self.tables.clear()
        try:
            _release_pins(g29, self.pins)
        finally:
            self.pool = None


def _supported_inputs(frames, prompt, valid):
    # Capture and replay require dense, rectangular inputs for contiguous() and copy_().
    if (not torch.is_tensor(frames) or frames.layout != torch.strided or frames.is_nested
            or frames.ndim != 5 or not frames.is_floating_point()
            or frames.size(0) < 1 or frames.size(1) < 1 or frames.size(2) != 3
            or frames.size(-1) != frames.size(-2) or frames.size(-1) not in (512, 1024)
            or not torch.is_tensor(prompt) or prompt.layout != torch.strided or prompt.is_nested
            or prompt.ndim not in (3, 4)
            or prompt.size(0) != frames.size(0) or prompt.shape[-2:] != frames.shape[-2:]
            or not (prompt.is_floating_point() or prompt.dtype == torch.bool)
            or prompt.device != frames.device):
        return False
    # Native rank-three masks represent one object. A rank-one validity vector
    # indexes objects, not batches, so it cannot be sliced by _chunked.
    k = prompt.size(1) if prompt.ndim == 4 else 1
    return k > 0 and (valid is None or (
        torch.is_tensor(valid) and valid.layout == torch.strided and not valid.is_nested
        and valid.dtype == torch.bool and valid.device == frames.device
        and valid.shape == (frames.size(0), k)))


def _supported_projection(layer, *, allow_bias=False):
    return (_is_native_linear_dispatch(layer)
            and layer.in_features == layer.out_features == 2048
            and getattr(layer, "weight", None) is not None and tuple(layer.weight.shape) == (2048, 2048)
            and (allow_bias or layer.bias is None))


def _supported_model(model, frames=None):
    try:
        return _is_native_module_dispatch(model) and _supported_geometry(model, frames)
    except (AttributeError, TypeError, ValueError, OverflowError):
        # Nonstandard live modules may lack the expected projection metadata.
        return False


def _supported_geometry(model, frames):
    from second_opt.vos.attention_3d import FlashAttention3D
    from second_opt.vos.hyena_nd import HyenaND3D
    from second_opt.vos.models import CorrHyena4DV3, VOSHybridBlock

    cfg = getattr(model, "config", None)
    if (type(model) is not CorrHyena4DV3 or getattr(cfg, "d_model", None) != 2048
            or getattr(cfg, "causal_temporal", False)
            or getattr(cfg, "objbank_mode", None) not in ("none", "pos_drm_presence", "decoder_compic2")
            or not all(hasattr(model, name) for name in ("blocks", "decoder", "stem", "patch_embed",
                                                         "corr_enc", "mid_corr_block", "registers", "anchor_tok"))
            or tuple(getattr(b, "kind", None) for b in model.blocks) != tuple("HHAAHHAA")
            or getattr(model, "_pre_trunk_wait_fn", None) is not None):
        return False
    # G26 consumes eight prefix rows from live registers and prompt anchors.
    if model.registers is not None and model.registers.ndim != 3:
        return False
    registers = 0 if model.registers is None else model.registers.size(1)
    if registers + getattr(model.anchor_tok, "num_anchors", 0) != 8:
        return False
    thw = None
    if frames is not None:
        if frames.size(-1) not in (512, 1024):
            return False
        hw = frames.size(-1) // 16
        thw = (frames.size(1) or 8, hw, hw)
    for block in model.blocks:
        mx = getattr(block, "mixer", None)
        if (type(block) is not VOSHybridBlock or not _is_native_module_dispatch(block)
                or mx is None or not _is_native_module_dispatch(mx)
                or getattr(block, "causal_temporal", False) or getattr(mx, "causal_temporal", False)
                or getattr(mx, "is_causal", False)):
            return False
        if block.kind == "H":
            if (type(mx) is not HyenaND3D or not getattr(mx, "_eval_filter_cache_enabled", False)
                    or getattr(mx, "film_mode", None) != "none"):
                return False
        elif (type(mx) is not FlashAttention3D or not getattr(mx, "asym_kv_pool", False)
              or getattr(mx, "asym_kv_stride", None) != 2 or getattr(mx, "asym_kv_topk_k", None) != 0
              or type(getattr(mx, "asym_kv_min_hw", None)) is not int
              or (thw is not None and not g63a._pool_kv(mx, thw))
              # PR-2K exposes n_heads. Also honor an explicit num_heads alias.
              or getattr(mx, "n_heads", 0) != 16 or getattr(mx, "num_heads", mx.n_heads) != 16
              or int(getattr(mx, "n_kv_heads", 0)) != 16 or mx.n_kv_heads != 16
              or getattr(mx, "enable_gqa", False) or getattr(mx, "head_dim", None) != 128
              or (getattr(mx, "use_fp8_sdpa", False) and getattr(mx, "_frozen_teacher_fp8_eval", False))
              or getattr(mx, "_sdpa_override", None) is not None
              or "_run_sdpa" in vars(mx) or "_run_norm1_qkv_pending" in vars(block)
              or not _supported_projection(getattr(mx, "wo", None), allow_bias=True)
              or not all(_supported_projection(getattr(mx, name, None)) for name in ("wq", "wk", "wv"))):
            return False
    return True


def _eligible(model, frames, prompt, valid):
    return (not torch.compiler.is_compiling() and _supported_inputs(frames, prompt, valid)
            and frames.is_cuda and _supported_model(model, frames)
            and torch.cuda.get_device_capability(frames.device) == (10, 3)
            and not torch.cuda.is_current_stream_capturing())


class _Resources:
    """Keep only device resources. Shared expert parameters can lead back
    through their source module's checkpoint hooks to the public handle.
    """

    def __init__(self):
        self.graphs = OrderedDict()
        self._pending_plan = None
        self._quarantined = False
        self._abandoned_owner = None
        self._retry_lock = threading.Lock()
        self.stream = self.pins = None
        self.device = None

    def check_dispatch(self):
        if self._quarantined:
            raise RuntimeError("teacher capture quarantined until successful release")

    def finalize(self):
        # A weakref finalizer only runs once. Keep failed drains alive for
        # the next release, without making an unrelated lease fail to close.
        try:
            self._release()
        except BaseException as exc:
            with _QUARANTINE_LOCK:
                _QUARANTINED_RESOURCES.add(self)
            if not isinstance(exc, Exception):
                raise
        else:
            with _QUARANTINE_LOCK:
                _QUARANTINED_RESOURCES.discard(self)

    def release(self):
        self._release()
        # Keep ownership throughout each retry, including interruptions.
        # Concurrent releases must not drain the same stream twice at once.
        with _QUARANTINE_LOCK:
            _QUARANTINED_RESOURCES.discard(self)
            abandoned = tuple(_QUARANTINED_RESOURCES)
        for resources in abandoned:
            if resources._retry_lock.acquire(blocking=False):
                try:
                    resources.finalize()
                finally:
                    resources._retry_lock.release()

    def _empty(self):
        return (self.device is None and self.stream is None and not self.graphs
                and self.pins is None and self._pending_plan is None)

    def _release(self):
        if self._empty() and not self._quarantined:
            return
        # Keep dispatch blocked until both synchronization and cleanup succeed.
        # A failed sync must retain every live allocation for the next attempt.
        self._quarantined = True
        g29 = g63a._providers().g29
        if self._pending_plan is not None and self.device is not None and self.device.type == "cuda":
            with torch.cuda.stream(self.stream):
                if torch.cuda.is_current_stream_capturing():
                    raise RuntimeError("teacher stream is still capturing after graph failure")
        if self.stream is not None:
            self.stream.synchronize()
        elif self.device is not None:
            torch.cuda.synchronize(self.device)
        # After synchronization every plan and pin can retire, even if one
        # cleanup callback fails. An empty quarantined retry still drains G29.
        try:
            with ExitStack() as cleanup:
                if self.pins is not None:
                    cleanup.callback(self.pins.close, g29)
                for plan in reversed(self.graphs.values()):
                    cleanup.callback(plan.close, g29)
                if self._pending_plan is not None:
                    cleanup.callback(self._pending_plan.close, g29)
        finally:
            self._pending_plan = None
            self.graphs.clear()
            self.pins = self.stream = self.device = None
            with _QUARANTINE_LOCK:
                owner, self._abandoned_owner = self._abandoned_owner, None
            if owner is not None:
                owner.clear_tables()
        with g29._LOCK:
            g29._drain_dead_eval_kf_locked()
        g29.drain_g29_gc()
        self._quarantined = False


def _identity_restore(obj):
    return obj


class _Binding:
    """Serialize the original handle method, leaving live locks and plans behind."""

    def __init__(self, call, original):
        self.call = call
        self.original = original

    def __call__(self, *args, **kwargs):
        accel = self.call.__self__
        if not accel.active:
            return self.original(*args, **kwargs)
        if self is accel._binding and accel._retry_vote is None:
            if (not accel._native or inspect.getattr_static(
                    type(accel._handle), "forward_teacher", None) is not _NATIVE_SELFKD_FORWARD):
                with nullcontext() if torch.compiler.is_compiling() else accel._lock:
                    accel._resources.check_dispatch()
                    return accel._delegate(*args, **kwargs)
        return self.call(*args, **kwargs)

    def __deepcopy__(self, memo):
        return deepcopy(self.original, memo)

    def __reduce__(self):
        return _identity_restore, (self.original,)


def _native_forward(handle, method):
    if (type(handle) is not self_kd_mod.SelfKDTeacherHandle
            or type(method) is not MethodType or method.__self__ is not handle):
        return False
    fn = inspect.getattr_static(type(handle), "forward_teacher", None)
    name = "SelfKDTeacherHandle.forward_teacher"
    if (fn is not _NATIVE_SELFKD_FORWARD or method.__func__ is not fn
            or not inspect.isfunction(fn) or fn.__module__ != "second_opt.vos.self_kd"
            or fn.__qualname__ != name):
        return False
    # Upstream uses @torch.no_grad(). Verify the wrapper and its captured
    # callable, since __wrapped__ alone can be copied by functools.wraps.
    if (fn.__code__ != _NO_GRAD_TEMPLATE.__code__ or fn.__globals__ is not _NO_GRAD_TEMPLATE.__globals__
            or not fn.__closure__):
        return False
    factory, body = (cell.cell_contents for cell in fn.__closure__)
    return (type(factory) is MethodType and type(factory.__self__) is torch.no_grad
            and factory.__func__ is torch.no_grad.clone and body is getattr(fn, "__wrapped__", None)
            and _native_function(body, self_kd_mod, name))


@contextmanager
def _native_fft_guard(stages):
    if "fft" in stages:
        yield
        return
    from gb300_speedup_lab.walnut_h4k4_lab import g29_128m_fp8_staircase_and_fast_teacher_v2_sm103 as g29

    # Dynamo tracks direct TLS reads and writes while tracing the native
    # forward. An absent owner and None are equivalent to G29.
    tls = g29._TLS
    previous = getattr(tls, "active_g29_teacher_v2", None if torch.compiler.is_compiling() else _UNSET)
    tls.active_g29_teacher_v2 = _EXACT_FFT_OWNER
    try:
        yield
    finally:
        if previous is _UNSET:
            del tls.active_g29_teacher_v2
        else:
            tls.active_g29_teacher_v2 = previous


@torch.library.custom_op("g79a::exact_fft_tls_push", mutates_args=())
def _exact_fft_tls_push(inputs: list[torch.Tensor]) -> None:
    from gb300_speedup_lab.walnut_h4k4_lab import g29_128m_fp8_staircase_and_fast_teacher_v2_sm103 as g29

    tls = g29._TLS
    stack = vars(tls).setdefault("_exact_fft_stack", [])
    stack.append(getattr(tls, "active_g29_teacher_v2", _UNSET))
    tls.active_g29_teacher_v2 = _EXACT_FFT_OWNER


@_exact_fft_tls_push.register_fake
def _fake_push(inputs):
    pass


def _restore_exact_fft(tls):
    previous = tls._exact_fft_stack.pop()
    if previous is _UNSET:
        del tls.active_g29_teacher_v2
    else:
        tls.active_g29_teacher_v2 = previous
    if not tls._exact_fft_stack:
        del tls._exact_fft_stack


@torch.library.custom_op("g79a::exact_fft_tls_pop", mutates_args=())
def _exact_fft_tls_pop(tensors: list[torch.Tensor]) -> None:
    from gb300_speedup_lab.walnut_h4k4_lab import g29_128m_fp8_staircase_and_fast_teacher_v2_sm103 as g29

    _restore_exact_fft(g29._TLS)


@_exact_fft_tls_pop.register_fake
def _fake_pop(tensors):
    pass


_exact_fft_tls_push.register_effect(EffectType.ORDERED)
_exact_fft_tls_pop.register_effect(EffectType.ORDERED)


def _drop_unused_fft_scope(ctx):
    # Even a scalar-returning override can emit side effects on other inputs.
    graph = ctx.graph()
    pop = next(reversed(graph.nodes))
    push = pop.prev
    if (pop.target is torch.ops.g79a.exact_fft_tls_pop.default
            and push.target is torch.ops.g79a.exact_fft_tls_push.default):
        graph.erase_node(pop)
        graph.erase_node(push)


def _order_aliased_fft_markers(gm, inputs):
    # AOTAutograd can lose ordered-effect metadata when it merges mutated
    # input views into a synthetic base. Thread the same token explicitly
    # for shared storage so Inductor receives no unbound token placeholder.
    storages = [t.untyped_storage() for t in inputs if isinstance(t, torch.Tensor) and t.layout == torch.strided]
    if len(set(storages)) == len(storages):
        return
    graph = gm.graph
    token = None
    for node in list(graph.nodes):
        if node.target not in (torch.ops.g79a.exact_fft_tls_push.default, torch.ops.g79a.exact_fft_tls_pop.default):
            continue
        if token is None:
            with graph.inserting_before(node):
                token = graph.call_function(torch.ops.prims._make_token.default)
        node.args = (token, node.target, *node.args)
        node.target = torch.ops.higher_order.with_effects
        with graph.inserting_after(node):
            token = graph.call_function(operator.getitem, (node, 0))
    if token is not None:
        with graph.inserting_after(token):
            graph.call_function(torch.ops.prims._sink_tokens.default, ([token],))
        gm.recompile()


def _guard_compiled_fft(ctx):
    # An FX pop cannot run if a preceding op raises. Wrap just this Dynamo
    # graph's backend result, once, and unwind only scopes it opened.
    output = ctx._i_will_not_complain_if_bc_breaks_InstructionTranslator().output
    backend = output.compiler_fn
    if getattr(backend, "_g79a_guarded", False):
        return

    def compile_guarded(gm, inputs):
        from gb300_speedup_lab.walnut_h4k4_lab import g29_128m_fp8_staircase_and_fast_teacher_v2_sm103 as g29

        _order_aliased_fft_markers(gm, inputs)
        run = backend(gm, inputs)

        def guarded(*args, **kwargs):
            tls = g29._TLS
            depth = len(getattr(tls, "_exact_fft_stack", ()))
            try:
                return run(*args, **kwargs)
            finally:
                while len(getattr(tls, "_exact_fft_stack", ())) > depth:
                    _restore_exact_fft(tls)

        return guarded

    compile_guarded._g79a_guarded = True
    output.compiler_fn = compile_guarded


class WS3SelfKDTeacherAccel:
    """Reversible installation on one handle. Closing the lease preserves the teacher."""

    def __init__(self, handle, *, mode="fp8_fast", cuda_graph=True, compile_vision=True,
                 batch_cap="auto", max_graphs=2, allow_live_repo=True,
                 low_vram: bool = False, resident_hw_t: tuple[int, int] | None = None):
        if type(mode) is not str or mode not in g63a._MODES:
            raise ValueError(f"unsupported mode {mode!r}")
        for name, value in (("cuda_graph", cuda_graph), ("compile_vision", compile_vision),
                            ("allow_live_repo", allow_live_repo), ("low_vram", low_vram)):
            if type(value) is not bool:
                raise TypeError(f"{name} must be a bool")
        if batch_cap is not None and not (type(batch_cap) is str and batch_cap == "auto"):
            if type(batch_cap) is not int or batch_cap < 1:
                raise ValueError("batch_cap must be 'auto', None or a positive integer")
        if type(max_graphs) is not int or max_graphs < 1:
            raise ValueError("max_graphs must be a positive integer")
        if low_vram and (batch_cap != 1 or max_graphs != 1):
            raise ValueError("low_vram requires batch_cap=1 and max_graphs=1")
        if resident_hw_t is not None:
            if not low_vram or not cuda_graph:
                raise ValueError("resident_hw_t requires low_vram and cuda_graph")
            if (type(resident_hw_t) is not tuple or len(resident_hw_t) != 2
                    or any(type(n) is not int for n in resident_hw_t)
                    or resident_hw_t[0] not in (512, 1024) or resident_hw_t[1] <= 0):
                raise ValueError("resident_hw_t must be (512 or 1024, positive integer T)")
        self._low_vram = low_vram
        self._resident_hw_t = resident_hw_t
        self._demoted = False
        self._retry_vote = None
        self._lock = threading.RLock()
        self._handle = handle
        self._mode = mode
        self._stages = g63a._MODES[mode]
        self._graph = cuda_graph
        self._compile = compile_vision
        self._cap = batch_cap
        self._limit = max_graphs
        self._resources = _Resources()
        self._owner = None
        self._finalizer = weakref.finalize(self, self._resources.finalize)
        self._graphs = self._resources.graphs
        self._signature = None
        self._eager_stream_id = None
        self.stats = Counter()
        with _INSTALL_LOCK:
            if handle.retired or handle.model is None:
                raise RuntimeError(_RETIRED)
            if isinstance(handle.forward_teacher, _Binding):
                raise RuntimeError("WS3 teacher accelerator already installed")
            g63a.verify_pr2i_hashes(allow_live_repo=allow_live_repo)
            self._original = {name: getattr(handle, name) for name in _METHODS}
            self._overrides = {name: vars(handle)[name] for name in _METHODS if name in vars(handle)}
            self._orig_forward_teacher = self._original["forward_teacher"]
            self._native = _native_forward(handle, self._orig_forward_teacher)
            self._active = True
            for name, call in zip(_METHODS, (self.forward_teacher, self._handle_close, self._handle_retire)):
                setattr(handle, name, _Binding(call, self._original[name]))
            self._binding = handle.forward_teacher

    def __del__(self):
        # Never root the packed model from the weakref callback while the
        # lease is live. Checkpoint hooks can point back to the handle.
        if getattr(self, "_owner", None) is not None:
            try:
                self._finalizer()  # Already fired for cyclic garbage.
            finally:
                with _QUARANTINE_LOCK:
                    if self._resources._quarantined and not self._resources._empty():
                        self._resources._abandoned_owner = self._owner

    @property
    def _stream(self):
        return self._resources.stream

    @property
    def mode(self):
        return self._mode

    @property
    def active(self):
        return self._active

    @property
    def graph_count(self):
        return len(self._graphs)

    def __enter__(self):
        if not self.active:
            raise RuntimeError("WS3 teacher accelerator closed")
        return self

    def __exit__(self, *exc):
        self.close()

    def _handle_close(self):
        with self._lock, _INSTALL_LOCK:
            self.close()
            return self._original["close"]()

    def _handle_retire(self):
        with self._lock, _INSTALL_LOCK:
            self.close()
            return self._original["retire"]()

    def close(self):
        with self._lock, _INSTALL_LOCK:
            if not self._active:
                return
            # A live capture still owns the pending graph and its storage.
            # Leave the binding and finalizer in place until drainage succeeds.
            self.evict_graphs()
            self._active = False
            self._demoted = False
            self._retry_vote = None
            self._finalizer.detach()
            for name in _METHODS:
                if name in self._overrides:
                    setattr(self._handle, name, self._overrides[name])
                else:
                    delattr(self._handle, name)

    restore = uninstall = close

    def evict_graphs(self):
        """Release all device state, including packed weights and cached experts."""
        with self._lock:
            try:
                try:
                    self._resources.release()
                finally:
                    # Only failed synchronization can leave live device state.
                    if self._resources._empty():
                        self._signature = self._eager_stream_id = None
                        owner, self._owner = self._owner, None
                        if owner is not None:
                            owner.clear_tables()
            except BaseException:
                self._resources._quarantined = True
                raise

    def _build(self, inputs, want_tap, key, *, use_plan=None):
        from second_opt.vos.self_kd import _DecoderTapCapture

        if use_plan is None:
            use_plan = self._graph and not self._demoted
        g29 = g63a._providers().g29
        if use_plan and len(self._graphs) >= self._limit:
            self._stream.synchronize()
            self._graphs.popitem(last=False)[1].close(g29)
            self.stats["evictions"] += 1
        if use_plan and self._resident_hw_t is not None and self._owner is not None:
            # Only eager work can precede the first admission on this owner.
            self._stream.synchronize()
            self._owner.pins.clear_eager(g29)
            self._owner.clear_tables()
        plan = _Plan() if use_plan else None
        if plan is not None and self._low_vram:
            plan.capture_error_mode = "thread_local"
            self._resources._pending_plan = plan
        counts = Counter()
        try:
            with ExitStack() as stack:
                if self._owner is None:
                    if self._low_vram and self._compile:
                        packed = _pack(self._handle.model, True, disable_graphs=True)
                    else:
                        packed = _pack(self._handle.model, self._compile)
                    self._owner = _Owner(packed, self._stages, g29)
                    self._resources.pins = self._owner.pins
                    self.stats["packs"] += 1
                owner = self._owner
                model = owner.model
                stack.enter_context(g63a._preserve_teacher_diagnostics(model))
                pins = plan.pins if use_plan else owner.eager_pins
                stack.enter_context(g63a._engines(model, inputs[0].size(-1), self._stages, pins, counts,
                                                  eager_cache=None if use_plan else owner.eager_cache))
                slot = stack.enter_context(owner.activate(g29, counts))
                tap = None
                if want_tap:
                    tap = _DecoderTapCapture(model, require_grad_enabled=False)
                    stack.callback(tap.close)
                forward = partial(_forward, model, tap=tap, slot=slot)
                if use_plan:
                    plan.capture(inputs, self._stream, forward, stack, counts)
                else:
                    result = _owned(forward(inputs))
            self.stats.update(counts)
            self.stats["static_weights"] = owner._g29_moe_cache.num_entries
            if use_plan:
                owner.finish_graph(plan)
                self._graphs[key] = plan
                self._resources._pending_plan = None
                self.stats["captures"] += 1
            else:
                owner.finish_eager(self._limit)
                self.stats["accelerated_eager"] += 1
                return result
        except BaseException as exc:
            if self._low_vram:
                self.stats["failed_builds"] += 1
                retry = (isinstance(exc, torch.cuda.OutOfMemoryError) and plan is not None
                         and plan.phase in ("allocation", "warmup"))
                # ExitStack has restored the tap, TLS and forwards. Keep the
                # provisional plan alive until release has drained the stream.
                self.evict_graphs()
                if retry:
                    raise _PreCaptureOOM(str(exc)) from exc
            raise
        finally:
            if not self._low_vram and plan is not None and key not in self._graphs:
                plan.close(g29)

    def _run(self, inputs, *, want_tap):
        key = (want_tap, tuple(None if t is None else (t.shape, t.dtype, t.device) for t in inputs))
        if self._low_vram:
            if not self._graph or self._demoted:
                return self._build(inputs, want_tap, key, use_plan=False)
            if self._resident_hw_t is not None:
                x = inputs[0]
                if ((x.size(-1), x.size(1)) != self._resident_hw_t
                        or (self._graphs and key not in self._graphs)):
                    result = self._build(inputs, want_tap, key, use_plan=False)
                    self.stats["eager_bypasses"] += 1
                    return result
                if key in self._graphs:
                    self.stats["resident_hits"] += 1
        if key not in self._graphs:
            result = self._build(inputs, want_tap, key)
            if not self._graph:
                return result
        else:
            self.stats["graph_hits"] += 1
            self._graphs.move_to_end(key)
        result = self._graphs[key].replay(inputs)
        self.stats["replays"] += 1
        return result

    def _coordinated_call(self, operation):
        # Include eligibility checks and context teardown in the public vote.
        # Each attempt (including the caller-stream retry) has one collective.
        vote = self._retry_vote
        for retrying in (False, True):
            status, failure, result = _OK, None, None
            try:
                self._resources.check_dispatch()
                if retrying:
                    self.evict_graphs()
                    gc.collect()
                    self._demoted = True
                    self.stats["oom_recoveries"] += 1
                result = operation()
            except BaseException as exc:
                if isinstance(exc, _PreCaptureOOM) and not retrying and not self._demoted:
                    status = _RETRY
                else:
                    status, failure = _FATAL, exc
            decision = vote(status) if vote is not None else status
            if failure is not None:
                raise failure
            if decision == _OK:
                return result
            if decision != _RETRY or retrying or self._demoted:
                raise RuntimeError("fatal WS3 teacher failure on another rank")
            # Drop even a successful peer's full batch before retrying.
            del result

    def _accelerate(self, frames, prompt, valid, want_tap, signature):
        if not self._low_vram or not self._graph:
            return self._attempt(frames, prompt, valid, want_tap, signature)
        return self._coordinated_call(partial(self._attempt, frames, prompt, valid, want_tap, signature))

    def _attempt(self, frames, prompt, valid, want_tap, signature):
        use_stream = self._graph and not self._demoted
        if self._resources.device is not None and self._resources.device != frames.device:
            self.evict_graphs()
        preparing = self._low_vram and use_stream
        try:
            caller = torch.cuda.current_stream(frames.device)
            if use_stream:
                if self._stream is None:
                    self._resources.stream = torch.cuda.Stream(device=frames.device)
                    self._resources.device = frames.device
                    self._signature = signature
                stream = self._stream
                stream.wait_stream(caller)
            else:
                # Rebuild spectra and runtime tables on the stream that will use and evict them.
                stream = caller
                if self._eager_stream_id is not None and caller.cuda_stream != self._eager_stream_id:
                    torch.cuda.synchronize(self._resources.device)
                    if self._owner is not None:
                        self._owner.pins.clear_eager(g63a._providers().g29)
                        self._owner.clear_tables()
                self._eager_stream_id = caller.cuda_stream
                self._resources.device = frames.device
                if self._signature is None:
                    self._signature = signature
            with torch.cuda.stream(stream), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                if self._low_vram and use_stream:
                    for tensor in (frames, prompt, valid):
                        if tensor is not None and tensor.is_cuda:
                            tensor.record_stream(stream)
                if self._handle.cfg.teacher_dtype == "bf16":
                    frames, prompt = frames.bfloat16(), prompt.bfloat16()
                step = _batch_step(frames.size(0), frames.size(-1), self._cap, use_stream)
                preparing = False  # Only _build can authorize recovery beyond this point.
                result = _chunked(partial(self._run, want_tap=want_tap), (frames, prompt, valid), step)
                if use_stream:
                    for tensor in torch.utils._pytree.tree_leaves(result):
                        if torch.is_tensor(tensor):
                            tensor.record_stream(caller)
            if use_stream:
                caller.wait_stream(stream)
            return result
        except BaseException as exc:
            # Eviction synchronizes the side stream. A second event-based
            # wait could itself OOM and mask a safely drained setup failure.
            if self._resources.device is not None and not self._resources._quarantined:
                self.evict_graphs()
            if preparing and isinstance(exc, torch.cuda.OutOfMemoryError):
                self.stats["failed_builds"] += 1
                raise _PreCaptureOOM(str(exc)) from exc
            raise

    def _check_dependencies(self, device):
        signature = _dependency_signature(self._handle, device)
        if self._signature is not None and self._signature != signature:
            self.evict_graphs()
            self.stats["invalidations"] += 1
        return signature

    def _native_binding(self):
        return (self._native and vars(self._handle).get("forward_teacher") is self._binding
                and _native_forward(self._handle, self._orig_forward_teacher))

    def _delegate(self, *args, **kwargs):
        # Preserve explicit instance overrides, otherwise follow class edits
        # made while our binding shadows the class descriptor.
        method = self._orig_forward_teacher
        if "forward_teacher" not in self._overrides:
            handle = self._handle
            raw = inspect.getattr_static(type(handle), "forward_teacher", None)
            method = raw.__get__(handle, type(handle)) if hasattr(raw, "__get__") else raw
        with _native_fft_guard(self._stages):
            if "fft" not in self._stages and torch.compiler.is_compiling():
                comptime(_guard_compiled_fft)
                inputs = [t for t in torch.utils._pytree.tree_leaves((args, kwargs)) if isinstance(t, torch.Tensor)]
                _exact_fft_tls_push(inputs)
                result = method(*args, **kwargs)
                outputs = [t for t in torch.utils._pytree.tree_leaves(result) if isinstance(t, torch.Tensor)]
                _exact_fft_tls_pop(outputs or inputs)
                if not outputs:
                    comptime(_drop_unused_fft_scope)
                return result
            return method(*args, **kwargs)

    def _call_original(self, frames, prompt_in, valid_objects, amp_ctx_factory):
        extra = {} if valid_objects is _UNSET else {"valid_objects": valid_objects}
        return self._delegate(frames, prompt_in, amp_ctx_factory=amp_ctx_factory, **extra)

    def forward_teacher(self, frames, prompt_in, valid_objects=_UNSET, *, amp_ctx_factory):
        if self._retry_vote is not None:
            with self._lock:
                return self._coordinated_call(partial(
                    self._forward_teacher, frames, prompt_in, valid_objects, amp_ctx_factory))
        return self._forward_teacher(frames, prompt_in, valid_objects, amp_ctx_factory)

    def _forward_teacher(self, frames, prompt_in, valid_objects, amp_ctx_factory):
        if torch.compiler.is_compiling():
            self._resources.check_dispatch()
            if self._retry_vote is not None:
                raise RuntimeError("ineligible compiled WS3 call in coordinated G83-C training")
            return self._call_original(frames, prompt_in, valid_objects, amp_ctx_factory)
        with self._lock:
            self._resources.check_dispatch()
            handle = self._handle
            model = handle.model
            if model is None or handle.retired:
                raise RuntimeError(_RETIRED)
            if not self.active:
                raise RuntimeError("WS3 teacher accelerator closed")

            def fallback():
                self.stats["eager_fallbacks"] += 1
                if self._retry_vote is not None:
                    raise RuntimeError("ineligible WS3 call in coordinated G83-C training")
                return self._call_original(frames, prompt_in, valid_objects, amp_ctx_factory)

            if not self._native_binding():
                return fallback()
            supplied_valid = None if valid_objects is _UNSET else valid_objects
            if model.training:
                model.eval()
            if not _eligible(model, frames, prompt_in, supplied_valid):
                # Input-only misses must leave unrelated resident shapes intact.
                if (self._signature is not None and _supported_inputs(frames, prompt_in, supplied_valid)
                        and frames.is_cuda and not torch.cuda.is_current_stream_capturing()):
                    dep_dev = self._resources.device
                    self._check_dependencies(dep_dev)
                return fallback()
            with torch.no_grad(), torch.cuda.device(frames.device):
                if torch.cuda.is_current_stream_capturing():
                    return fallback()
                before = self._check_dependencies(frames.device)
                if not before.safe:
                    return fallback()
                tap = handle.teacher_tap_capture
                tap_id, _ = _tap_state(handle)
                try:
                    if tap is not None:
                        tap.activate()
                    accepts_valid = bool(handle.meta.get("accepts_valid_objects", False))
                    valid = supplied_valid if accepts_valid else None
                    with amp_ctx_factory():
                        # A nested call can consume the source tap without changing its registration.
                        signature = (self._check_dependencies(frames.device)
                                     if self.active and not handle.retired and handle.model is not None else None)
                        accelerated = (
                            signature == before and handle.model is model and self._native_binding()
                            and handle.teacher_tap_capture is tap and _tap_state(handle) == (tap_id, True)
                            and _eligible(model, frames, prompt_in, supplied_valid)
                            and torch.is_autocast_enabled("cuda")
                            and torch.get_autocast_dtype("cuda") == torch.bfloat16
                        )
                        if accelerated:
                            want_tap = tap_id is not None and bool(tap._active)
                            with torch.inference_mode(False), torch.no_grad():
                                run = self._attempt if self._retry_vote is not None else self._accelerate
                                raw, feat = run(frames, prompt_in, valid, want_tap, signature)
                            if want_tap:
                                tap.holder[0] = feat
                        else:
                            # Finish this invocation with the entry-time arguments and tap.
                            self.stats["eager_fallbacks"] += 1
                            if self._retry_vote is not None:
                                raise RuntimeError("WS3 eligibility changed in coordinated G83-C training")
                            extra = {} if valid is None else {"valid_objects": valid}
                            with _native_fft_guard(self._stages):
                                if handle.cfg.teacher_dtype == "bf16":
                                    frames, prompt_in = frames.bfloat16(), prompt_in.bfloat16()
                                raw = handle.model(frames, prompt_in, return_aux=False, **extra)
                    feat = tap.pop() if tap is not None else None
                    return (raw, feat) if accelerated else _teacher_output(raw, feat)
                finally:
                    if tap is not None:
                        tap.reset()


def install_g79a_ws3_selfkd_teacher_accel(
    handle, *, mode="fp8_fast", cuda_graph=True, compile_vision=True,
    batch_cap="auto", max_graphs=2, allow_live_repo=True,
    low_vram: bool = False, resident_hw_t: tuple[int, int] | None = None,
) -> WS3SelfKDTeacherAccel:
    return WS3SelfKDTeacherAccel(handle, mode=mode, cuda_graph=cuda_graph, compile_vision=compile_vision,
                                 batch_cap=batch_cap, max_graphs=max_graphs, allow_live_repo=allow_live_repo,
                                 low_vram=low_vram, resident_hw_t=resident_hw_t)


def install_g83c_teacher(handle, *, policy, resident_hw_t=None, mode="fp8_fast",
                         compile_vision=True, allow_live_repo=True):
    """Install a one-clip teacher with one replaceable, one resident, or no graph."""
    if type(policy) is not str or policy not in ("single", "resident", "caller"):
        raise ValueError("invalid G83-C teacher policy")
    if (policy == "resident") != (resident_hw_t is not None):
        raise ValueError("resident_hw_t is required for the resident policy only")
    return install_g79a_ws3_selfkd_teacher_accel(
        handle, mode=mode, cuda_graph=policy != "caller", compile_vision=compile_vision,
        batch_cap=1, max_graphs=1, low_vram=True, resident_hw_t=resident_hw_t, allow_live_repo=allow_live_repo)
