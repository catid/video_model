"""Parallel Shared-Expert CUDA Stream Overlap + Horizontal Input-GEMM Fusion for GB300 (sm_103).

Two composable, lossless optimizations for MoE layers with a shared expert:
Stage-1 T128 ``LatentMoE`` / ``GroupedMoE`` (SwiGLU or ReLU^2) and Stage-2 Video ``CorrGDN2-128M``
``VideoLatentMoE`` / ``VideoGroupedMoE`` (ReLU^2), plus ``bench_infer_parity.VideoFFN``.

1. **Side-stream overlap** (``mode="stream"``): ``shared(flat)`` runs on a dedicated secondary CUDA stream
   while the routed branch runs on the caller's stream. Fork and join use ``torch.cuda.Event``, which is
   valid both eagerly and inside ``torch.cuda.CUDAGraph`` capture. Backward needs no custom bridge.
   PyTorch's documented stream semantics run each backward op on the stream its forward op used. The
   autograd engine inserts producer/consumer syncs and syncs every leaf (``AccumulateGrad``) stream with
   the caller's stream before ``backward()`` returns, so ``d_shared`` overlaps ``d_routed`` with no races.
2. **Horizontal input-GEMM fusion** (``mode="hgemm"``): ``W_proj`` (GMoE / GMoE-FS) or ``W_down``
   (LatentMoE) is fused with ``W_shared_fc1`` into one GEMM, so ``flat`` is read from HBM once.
   ``W_router`` always stays a separate FP32/TF32 GEMM.
3. **Combined** (``mode="both"``): one horizontal GEMM, then ``shared_tail(sh_h)`` is forked onto the
   side stream while norm, router, top-k, sort, experts and merge/up run on the caller's stream.

**Exact-stock design.** The patched forward never re-implements routing. It precomputes ``proj/down(flat)``
and the shared output, installs one-shot instance-level stubs for ``self.proj`` / ``self.down`` and
``self.shared`` that return those values for the identical ``flat`` view, and calls the module's
**unmodified stock forward**. Stock code therefore keeps exact op order and numerics, exact
``_pending_*`` / ``last_*`` / ``aux_loss`` commit order (checkpoint-recompute safe), the stock router,
gate precision and telemetry, and it automatically picks up future upstream forward changes.
``_modules``, parameters and ``state_dict`` are never touched. If ``proj``/``down``, ``shared`` or
``shared.fc1`` (or the global registry) carry forward/backward hooks, the fused GEMM is skipped so every
hook still fires. Stub install is serialized per module, so concurrent callers are safe.

**Exception boundary.** If ``backward()`` raises, PyTorch skips its end-of-backward leaf-stream sync.
This is the same for any multi-stream model. Every fork therefore first makes the caller's stream wait
on outstanding side-stream work (outside capture). Exception handlers that touch ``.grad`` before the
next forward should call :func:`join_side_streams`.
"""
from __future__ import annotations

import math
import threading
import types
import weakref
from collections import OrderedDict
from typing import Any, Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import fused_router_sort as frs

VALID_MODES = ("seq", "stream", "hgemm", "both")
_LOW_PREC = (torch.float16, torch.bfloat16, torch.float32)

_SIDE_STREAMS: dict[int, torch.cuda.Stream] = {}
_SIDE_STREAMS_LOCK = threading.Lock()


# =============================================================================
# 0. Small helpers
# =============================================================================


def _is_compiling() -> bool:
    comp = getattr(torch, "compiler", None)
    fn = getattr(comp, "is_compiling", None) if comp is not None else None
    return bool(fn()) if fn is not None else False


def _is_fake_tensor(t: Any) -> bool:
    try:
        from torch._subclasses.fake_tensor import FakeTensor
        return isinstance(t, FakeTensor)
    except Exception:  # noqa: BLE001
        return False


def _dev_index(dev: torch.device) -> int:
    if dev.index is not None:
        return int(dev.index)
    return int(torch.cuda.current_device()) if dev.type == "cuda" else -1


def _is_capturing(dev: torch.device) -> bool:
    """True iff the current stream of ``dev`` (not merely the current device) is capturing."""
    if dev.type != "cuda":
        return False
    with torch.cuda.device(_dev_index(dev)):
        return bool(torch.cuda.is_current_stream_capturing())


def _record_stream(t: Any, stream: torch.cuda.Stream) -> None:
    if isinstance(t, torch.Tensor) and t.is_cuda and t.numel() > 0 and not _is_fake_tensor(t):
        t.record_stream(stream)


def get_side_stream(device: torch.device) -> torch.cuda.Stream:
    """Return the dedicated secondary CUDA stream for ``device`` (thread-safe, created once)."""
    if device.type != "cuda":
        raise ValueError(f"get_side_stream requires a CUDA device, got {device}")
    idx = _dev_index(device)
    with _SIDE_STREAMS_LOCK:
        st = _SIDE_STREAMS.get(idx)
        if st is None:
            st = torch.cuda.Stream(device=idx)
            _SIDE_STREAMS[idx] = st
        return st


def join_side_streams(device: torch.device | None = None) -> None:
    """Make the caller's current stream wait on all outstanding side-stream work (zero host sync).

    Call from exception handlers around ``backward()`` before touching ``.grad`` / optimizer state.
    """
    with _SIDE_STREAMS_LOCK:
        items = list(_SIDE_STREAMS.items())
    if device is not None and device.type != "cuda":
        return
    for idx, side in items:
        if device is not None and _dev_index(device) != idx:
            continue
        dev = torch.device("cuda", idx)
        if _is_capturing(dev):
            continue
        cur = torch.cuda.current_stream(dev)
        if cur != side:
            cur.wait_stream(side)


def clear_side_streams() -> None:
    with _SIDE_STREAMS_LOCK:
        _SIDE_STREAMS.clear()


def _same_view(a: Any, b: torch.Tensor) -> bool:
    return (
        isinstance(a, torch.Tensor)
        and a.device == b.device
        and a.dtype == b.dtype
        and tuple(a.shape) == tuple(b.shape)
        and tuple(a.stride()) == tuple(b.stride())
        and a.data_ptr() == b.data_ptr()
    )


def _hgemm_dtype(x: torch.Tensor, *ts: torch.Tensor | None) -> torch.dtype | None:
    """Compute dtype matching native ``F.linear`` semantics, or ``None`` to delegate to native linears."""
    all_t = [x] + [t for t in ts if t is not None]
    for t in all_t:
        if (not t.is_floating_point()) or t.is_complex() or t.device != x.device:
            return None
    dev_type = x.device.type
    if dev_type in ("cuda", "cpu") and torch.is_autocast_enabled(dev_type):
        if all(t.dtype in _LOW_PREC for t in all_t):
            return torch.get_autocast_dtype(dev_type)
        return None
    if all(t.dtype == x.dtype for t in all_t):
        return x.dtype
    return None


def _cat_bias(b1, b2, c1: int, c2: int, dt: torch.dtype, dev: torch.device) -> torch.Tensor | None:
    if b1 is None and b2 is None:
        return None
    p1 = b1.to(dtype=dt) if b1 is not None else torch.zeros((c1,), device=dev, dtype=dt)
    p2 = b2.to(dtype=dt) if b2 is not None else torch.zeros((c2,), device=dev, dtype=dt)
    return torch.cat([p1, p2], dim=0)


# Per-thread record of the CUDAGraph currently being captured, via PyTorch's global capture
# start/end hooks. Hooks only touch this Python list, never CUDA work. A captured cache hit is
# retained by *that graph* (``CUDAGraph.retain_object``), so its lifetime is exactly the graph's:
# destroying one graph never unpins buffers other graphs replay, and a failed capture releases
# with its graph.
_CAPTURE_TLS = threading.local()
_GRAPH_RETAIN_OK = bool(
    hasattr(torch.cuda, "CUDAGraph")
    and hasattr(torch.cuda.CUDAGraph, "retain_object")
    and hasattr(torch.cuda.graphs, "register_graph_capture_start_hook")
    and hasattr(torch.cuda.graphs, "register_graph_capture_end_hook")
)


def _on_capture_start(graph) -> None:
    _CAPTURE_TLS.graph = graph


def _on_capture_end(graph) -> None:
    if getattr(_CAPTURE_TLS, "graph", None) is graph:
        _CAPTURE_TLS.graph = None


if _GRAPH_RETAIN_OK:
    torch.cuda.graphs.register_graph_capture_start_hook(_on_capture_start)
    torch.cuda.graphs.register_graph_capture_end_hook(_on_capture_end)


def _clear_stale_capture_tls() -> None:
    """Drop a graph ref left by a capture whose end hook never ran (e.g. capture aborted by an exception)."""
    if (getattr(_CAPTURE_TLS, "graph", None) is not None and torch.cuda.is_available()
            and not torch.cuda.is_current_stream_capturing()):
        _CAPTURE_TLS.graph = None


def _current_capture_graph():
    return getattr(_CAPTURE_TLS, "graph", None) if _GRAPH_RETAIN_OK else None


# =============================================================================
# 1. Inference packed-weight cache (weakref + version + ptr guarded; capture-pinned)
# =============================================================================


class HorizontalWeightCache:
    """Bounded cache of ``cat([w1, w2], 0)`` for no-grad inference.

    Guarded by ``weakref`` identity + ``_version`` + ``data_ptr`` + shape/stride/dtype. Raw ``.data`` /
    ``set_()`` edits do not bump ``_version``; call :meth:`invalidate` or :meth:`refresh_inplace` after them.

    Entries are **complete at insertion**. A miss (once per weight version, inference only) waits for
    its own concat event. A hit can therefore be read from any stream, including during CUDA-graph
    capture, without cross-stream waits; ``record_stream`` still protects its lifetime.

    CUDA graphs: a cache *hit* during capture is retained by the capturing ``CUDAGraph`` itself
    (``retain_object(..., synchronize_before_release=True)``). It lives exactly as long as that graph,
    surviving eviction and invalidation, and is never unpinned by another graph's destruction. It is
    also weakly registered so :meth:`refresh_inplace` can refresh it in place. Misses during capture
    build a graph-owned concat and are never inserted. On PyTorch builds without graph retention, a
    strong global pin is used instead, released only by :meth:`release_pins`. ``max_entries=0`` disables
    caching.
    """

    def __init__(self, max_entries: int = 256):
        if int(max_entries) < 0:
            raise ValueError(f"max_entries must be >= 0, got {max_entries}")
        self.max_entries = int(max_entries)
        # key -> (ref(w1), ref(w2), sig, w_cat, c1)
        self._entries: OrderedDict[tuple[Any, ...], tuple[Any, ...]] = OrderedDict()
        # id(w_cat) -> (weakref-or-strong w_cat, ref(w1), ref(w2), c1, is_strong)
        self._pins: dict[int, tuple[Any, Any, Any, int, bool]] = {}
        self._lock = threading.RLock()
        self._gen = 0  # bumped by invalidate()/clear(); an in-flight miss never resurrects stale state
        self.hits = 0
        self.misses = 0

    @staticmethod
    def _sig(w1: torch.Tensor, w2: torch.Tensor) -> tuple[Any, ...]:
        return (
            int(w1._version), int(w2._version), int(w1.data_ptr()), int(w2.data_ptr()),
            tuple(w1.shape), tuple(w2.shape), tuple(w1.stride()), tuple(w2.stride()), w1.dtype, w2.dtype,
        )

    @staticmethod
    def _fresh(w1: torch.Tensor, w2: torch.Tensor, dt: torch.dtype) -> torch.Tensor:
        return torch.cat([w1.to(dtype=dt), w2.to(dtype=dt)], dim=0).contiguous()

    def _prune_dead_locked(self) -> None:
        dead = [k for k, v in self._entries.items() if (v[0]() is None or v[1]() is None)]
        for k in dead:
            self._entries.pop(k, None)
        dead_pins = [k for k, v in self._pins.items() if (not v[4]) and v[0]() is None]
        for k in dead_pins:
            self._pins.pop(k, None)

    def _pin_locked(self, w_cat: torch.Tensor, r1, r2, c1: int) -> None:
        graph = _current_capture_graph()
        if graph is not None:
            graph.retain_object(w_cat, synchronize_before_release=True)
            self._pins[id(w_cat)] = (weakref.ref(w_cat), r1, r2, c1, False)
        else:
            self._pins[id(w_cat)] = (w_cat, r1, r2, c1, True)

    @staticmethod
    def _pin_tensor(v) -> torch.Tensor | None:
        return v[0] if v[4] else v[0]()

    def get(self, w1: torch.Tensor, w2: torch.Tensor, target_dt: torch.dtype) -> torch.Tensor:
        if w1.device != w2.device:
            raise ValueError(f"HorizontalWeightCache.get device mismatch: w1={w1.device}, w2={w2.device}")
        if (
            self.max_entries == 0
            or _is_compiling()
            or _is_fake_tensor(w1)
            or _is_fake_tensor(w2)
            or w1.is_inference()
            or w2.is_inference()
        ):
            return self._fresh(w1, w2, target_dt)
        dev = w1.device
        key = (id(w1), id(w2), target_dt, dev.type, _dev_index(dev))
        sig = self._sig(w1, w2)
        capturing = _is_capturing(dev)
        if not capturing:
            _clear_stale_capture_tls()
        with self._lock:
            entry = self._entries.get(key)
            if entry is not None:
                r1, r2, esig, w_cat, c1 = entry
                if r1() is w1 and r2() is w2 and esig == sig and w_cat.device == dev:
                    self._entries.move_to_end(key)
                    self.hits += 1
                    if capturing:
                        self._pin_locked(w_cat, r1, r2, c1)  # graph-scoped lifetime
                    elif dev.type == "cuda":
                        w_cat.record_stream(torch.cuda.current_stream(dev))
                    return w_cat
                self._entries.pop(key, None)
            self.misses += 1
            gen0 = self._gen
        if capturing:
            return self._fresh(w1, w2, target_dt)  # graph-owned, never inserted
        with torch.inference_mode(False), torch.no_grad():
            w_cat = self._fresh(w1, w2, target_dt)
        if dev.type == "cuda":
            ev = torch.cuda.Event()
            ev.record(torch.cuda.current_stream(dev))
            ev.synchronize()  # once per weight version: entry is complete for every future reader/stream
        with self._lock:
            if self._gen == gen0:
                self._prune_dead_locked()
                while len(self._entries) >= self.max_entries and self._entries:
                    self._entries.popitem(last=False)
                self._entries[key] = (weakref.ref(w1), weakref.ref(w2), sig, w_cat, int(w1.shape[0]))
        return w_cat

    @torch.inference_mode(False)
    @torch.no_grad()
    def refresh_inplace(self) -> int:
        """Re-copy live weights into cached and graph-retained buffers in place (``data_ptr`` preserved).

        This is a quiescent maintenance op. It synchronizes each involved device before and after the
        copies, so no reader stream or replaying graph can observe a partial update. It is rejected
        during capture. A buffer is refreshed only when the exact ``(c1, c2)`` split, ``D`` and device
        still match. Mismatched entries are evicted; mismatched pins stay alive but are skipped.
        """
        with self._lock:
            self._prune_dead_locked()
            work = [("e", k, v[0], v[1], v[3], v[4]) for k, v in self._entries.items()]
            for k, v in self._pins.items():
                t = self._pin_tensor(v)
                if t is not None:
                    work.append(("p", k, v[1], v[2], t, v[3]))
        devs = {w_cat.device for (_, _, _, _, w_cat, _) in work}
        for dev in devs:
            if _is_capturing(dev):
                raise RuntimeError("HorizontalWeightCache.refresh_inplace() is not allowed during CUDA graph capture")
        for dev in devs:
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
        updated = 0
        evict: list[Any] = []
        refreshed: set[int] = set()
        for kind, key, r1, r2, w_cat, c1 in work:
            w1, w2 = r1(), r2()
            ok = (
                w1 is not None and w2 is not None
                and w1.ndim == 2 and w2.ndim == 2
                and w1.device == w_cat.device and w2.device == w_cat.device
                and int(w1.shape[0]) == c1 and int(w2.shape[0]) == int(w_cat.shape[0]) - c1
                and int(w1.shape[1]) == int(w_cat.shape[1]) and int(w2.shape[1]) == int(w_cat.shape[1])
            )
            if not ok:
                if kind == "e":
                    evict.append(key)
                continue
            if id(w_cat) not in refreshed:
                w_cat[:c1].copy_(w1.to(dtype=w_cat.dtype))
                w_cat[c1:].copy_(w2.to(dtype=w_cat.dtype))
                refreshed.add(id(w_cat))
                updated += 1
            if kind == "e":
                with self._lock:
                    ent = self._entries.get(key)
                    if ent is not None and ent[3] is w_cat:
                        self._entries[key] = (r1, r2, self._sig(w1, w2), w_cat, c1)
        with self._lock:
            for k in evict:
                self._entries.pop(k, None)
        for dev in devs:
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
        return updated

    def invalidate(self, w: torch.Tensor | None = None) -> None:
        with self._lock:
            self._gen += 1
            if w is None:
                self._entries.clear()
                return
            wid = id(w)
            drop = [k for k, v in self._entries.items() if k[0] == wid or k[1] == wid or v[0]() is w or v[1]() is w]
            for k in drop:
                self._entries.pop(k, None)

    def release_pins(self) -> None:
        """Drop fallback strong pins (graph-retained buffers are released by their own graphs)."""
        _clear_stale_capture_tls()
        with self._lock:
            for k in [k for k, v in self._pins.items() if v[4]]:
                self._pins.pop(k, None)

    def clear(self) -> None:
        """Drop entries and counters. Capture pins are kept (graphs may still replay them)."""
        with self._lock:
            self._gen += 1
            self._entries.clear()
            self.hits = 0
            self.misses = 0

    def stats(self) -> dict[str, int]:
        _clear_stale_capture_tls()
        with self._lock:
            self._prune_dead_locked()
            return {"entries": len(self._entries), "pins": len(self._pins), "hits": self.hits, "misses": self.misses}


HORIZONTAL_WEIGHT_CACHE = HorizontalWeightCache()


# =============================================================================
# 2. Horizontal input-GEMM fusion (training autograd + inference cache + packed module)
# =============================================================================


_VERSION_ERR = (
    "one of the variables needed for gradient computation has been modified by an inplace operation "
    "(horizontal_linear weight {name})"
)


class _HorizontalLinearFn(torch.autograd.Function):
    """``(y1, y2) = split(x @ cat([w1, w2], 0)^T + cat([b1, b2]), [c1, c2])``.

    Forward reads ``x`` once. Backward uses one fused ``dX`` GEMM and one fused ``dW_cat`` GEMM when
    both outputs receive gradients. Only ``x_c`` is saved through ``save_for_backward``. Weight
    references are stored on ``ctx`` with their version counters, and only the weights a given backward
    actually uses are version-checked, which matches native per-branch ``F.linear`` semantics. An unused
    branch yields ``None`` grads. Under any active ``saved_tensors_hooks`` (checkpointing/offloading),
    :func:`horizontal_linear` delegates to native linears instead. Double backward
    (``create_graph=True``) raises explicitly. Outputs are views of one buffer, so in-place ops on them
    are unsupported (stock MoE forwards never do this).
    """

    @staticmethod
    def forward(ctx, x, w1, w2, b1, b2, target_dt):
        c1, c2 = int(w1.shape[0]), int(w2.shape[0])
        with torch.amp.autocast(x.device.type, enabled=False):
            x_c = x.to(dtype=target_dt)
            w_cat = torch.cat([w1.to(dtype=target_dt), w2.to(dtype=target_dt)], dim=0)
            y_cat = F.linear(x_c, w_cat, _cat_bias(b1, b2, c1, c2, target_dt, x.device))
        ctx.save_for_backward(x_c)
        ctx.w1, ctx.w2 = w1, w2
        ctx.v1, ctx.v2 = int(w1._version), int(w2._version)
        ctx.c1, ctx.c2, ctx.target_dt = c1, c2, target_dt
        ctx.x_dtype, ctx.w1_dtype, ctx.w2_dtype = x.dtype, w1.dtype, w2.dtype
        ctx.b1_dtype = None if b1 is None else b1.dtype
        ctx.b2_dtype = None if b2 is None else b2.dtype
        ctx.set_materialize_grads(False)
        y1, y2 = y_cat.split([c1, c2], dim=-1)
        return y1, y2

    @staticmethod
    def backward(ctx, dy1, dy2):
        if torch.is_grad_enabled():  # create_graph=True: refuse loudly rather than drop higher-order terms
            raise RuntimeError("horizontal_linear does not support double backward (create_graph=True); "
                               "use native F.linear (patch mode 'seq'/'stream') for higher-order gradients")
        (x_c,) = ctx.saved_tensors
        need_x, need_w1, need_w2, need_b1, need_b2 = ctx.needs_input_grad[:5]
        if dy1 is None and dy2 is None:
            return None, None, None, None, None, None
        dt = ctx.target_dt
        use1, use2 = dy1 is not None, dy2 is not None
        w1 = w2 = None
        if need_x and use1:
            if int(ctx.w1._version) != ctx.v1:
                raise RuntimeError(_VERSION_ERR.format(name="w1"))
            w1 = ctx.w1
        if need_x and use2:
            if int(ctx.w2._version) != ctx.v2:
                raise RuntimeError(_VERSION_ERR.format(name="w2"))
            w2 = ctx.w2
        dx = dw1 = dw2 = db1 = db2 = None
        with torch.amp.autocast(x_c.device.type, enabled=False):
            d1 = dy1.to(dtype=dt) if use1 else None
            d2 = dy2.to(dtype=dt) if use2 else None
            if use1 and use2:
                dcat = torch.cat([d1, d2], dim=-1)
                if need_x:
                    w_cat = torch.cat([w1.to(dtype=dt), w2.to(dtype=dt)], dim=0)
                    dx = torch.matmul(dcat, w_cat).to(dtype=ctx.x_dtype)
                if need_w1 and need_w2:
                    dw_cat = torch.matmul(dcat.transpose(0, 1), x_c)
                    dw1 = dw_cat[: ctx.c1].to(dtype=ctx.w1_dtype).contiguous()
                    dw2 = dw_cat[ctx.c1 :].to(dtype=ctx.w2_dtype).contiguous()
                elif need_w1:
                    dw1 = torch.matmul(d1.transpose(0, 1), x_c).to(dtype=ctx.w1_dtype)
                elif need_w2:
                    dw2 = torch.matmul(d2.transpose(0, 1), x_c).to(dtype=ctx.w2_dtype)
            elif use1:
                if need_x:
                    dx = torch.matmul(d1, w1.to(dtype=dt)).to(dtype=ctx.x_dtype)
                if need_w1:
                    dw1 = torch.matmul(d1.transpose(0, 1), x_c).to(dtype=ctx.w1_dtype)
            else:
                if need_x:
                    dx = torch.matmul(d2, w2.to(dtype=dt)).to(dtype=ctx.x_dtype)
                if need_w2:
                    dw2 = torch.matmul(d2.transpose(0, 1), x_c).to(dtype=ctx.w2_dtype)
            if need_b1 and use1 and ctx.b1_dtype is not None:
                db1 = d1.sum(dim=0).to(dtype=ctx.b1_dtype)
            if need_b2 and use2 and ctx.b2_dtype is not None:
                db2 = d2.sum(dim=0).to(dtype=ctx.b2_dtype)
        return dx, dw1, dw2, db1, db2, None


def horizontal_linear(
    x: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    b1: torch.Tensor | None = None,
    b2: torch.Tensor | None = None,
    *,
    cache: HorizontalWeightCache | None = HORIZONTAL_WEIGHT_CACHE,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(F.linear(x, w1, b1), F.linear(x, w2, b2))``, fused into one GEMM when semantics allow.

    The fused path is used only when native dtype semantics can be reproduced exactly: autocast-eligible
    operands, or identical real floating dtypes on one device. Complex, mixed, or otherwise ineligible
    operands, and ``torch.compile`` tracing, delegate to two native ``F.linear`` calls (preserving
    undefined grads for unused branches).
    """
    if x.ndim != 2:
        raise ValueError(f"horizontal_linear expects 2D x [T, D], got {tuple(x.shape)}")
    if w1.ndim != 2 or w2.ndim != 2 or w1.shape[1] != x.shape[1] or w2.shape[1] != x.shape[1]:
        raise ValueError(
            f"horizontal_linear shape mismatch: x={tuple(x.shape)}, w1={tuple(w1.shape)}, w2={tuple(w2.shape)}"
        )
    if b1 is not None and (b1.ndim != 1 or b1.shape[0] != w1.shape[0]):
        raise ValueError(f"horizontal_linear invalid b1 shape {tuple(b1.shape)}")
    if b2 is not None and (b2.ndim != 1 or b2.shape[0] != w2.shape[0]):
        raise ValueError(f"horizontal_linear invalid b2 shape {tuple(b2.shape)}")
    dt = None if _is_compiling() else _hgemm_dtype(x, w1, w2, b1, b2)
    if dt is None:
        return F.linear(x, w1, b1), F.linear(x, w2, b2)
    c1, c2 = int(w1.shape[0]), int(w2.shape[0])
    needs_grad = torch.is_grad_enabled() and any(
        t is not None and t.requires_grad for t in (x, w1, w2, b1, b2)
    )
    if needs_grad and (any(t is not None and t.is_inference() for t in (x, w1, w2, b1, b2))
                       or _saved_tensor_hooks_active()):
        # inference tensors carry no version counters; saved_tensors_hooks must see every saved weight
        return F.linear(x, w1, b1), F.linear(x, w2, b2)
    if needs_grad:
        return _HorizontalLinearFn.apply(x, w1, w2, b1, b2, dt)
    with torch.amp.autocast(x.device.type, enabled=False):
        w_cat = cache.get(w1, w2, dt) if cache is not None else HorizontalWeightCache._fresh(w1, w2, dt)
        y = F.linear(x.to(dtype=dt), w_cat, _cat_bias(b1, b2, c1, c2, dt, x.device))
    y1, y2 = y.split([c1, c2], dim=-1)
    return y1, y2


class PackedInputProj(nn.Module):
    """Single packed ``[c1 + c2, d_in]`` parameter (zero-concat training); native ``F.linear`` semantics."""

    def __init__(self, d_in: int, c1: int, c2: int, *, bias1: bool = False, bias2: bool = False,
                 device: torch.device | None = None, dtype: torch.dtype | None = None):
        super().__init__()
        self.d_in, self.c1, self.c2 = int(d_in), int(c1), int(c2)
        self.weight = nn.Parameter(torch.empty((self.c1 + self.c2, self.d_in), device=device, dtype=dtype))
        self.bias1 = nn.Parameter(torch.zeros((self.c1,), device=device, dtype=dtype)) if bias1 else None
        self.bias2 = nn.Parameter(torch.zeros((self.c2,), device=device, dtype=dtype)) if bias2 else None

    @classmethod
    def from_linears(cls, lin1: nn.Linear, lin2: nn.Linear) -> PackedInputProj:
        if not _can_hgemm_linears(lin1, lin2):
            raise ValueError("PackedInputProj.from_linears requires same in_features, dtype and device")
        mod = cls(lin1.in_features, lin1.out_features, lin2.out_features,
                  bias1=lin1.bias is not None, bias2=lin2.bias is not None,
                  device=lin1.weight.device, dtype=lin1.weight.dtype)
        with torch.no_grad():
            mod.weight[: mod.c1].copy_(lin1.weight)
            mod.weight[mod.c1 :].copy_(lin2.weight)
            if mod.bias1 is not None:
                mod.bias1.copy_(lin1.bias)
            if mod.bias2 is not None:
                mod.bias2.copy_(lin2.bias)
        mod.train(lin1.training)
        return mod

    @torch.no_grad()
    def export_to_linears(self, lin1: nn.Linear, lin2: nn.Linear) -> None:
        lin1.weight.copy_(self.weight[: self.c1])
        lin2.weight.copy_(self.weight[self.c1 :])
        if self.bias1 is not None and lin1.bias is not None:
            lin1.bias.copy_(self.bias1)
        if self.bias2 is not None and lin2.bias is not None:
            lin2.bias.copy_(self.bias2)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b = None
        if self.bias1 is not None or self.bias2 is not None:
            b1 = self.bias1 if self.bias1 is not None else self.weight.new_zeros((self.c1,))
            b2 = self.bias2 if self.bias2 is not None else self.weight.new_zeros((self.c2,))
            b = torch.cat([b1, b2], dim=0)
        y1, y2 = F.linear(x, self.weight, b).split([self.c1, self.c2], dim=-1)
        return y1, y2


def _can_hgemm_linears(lin1: Any, lin2: Any) -> bool:
    if not (isinstance(lin1, nn.Linear) and isinstance(lin2, nn.Linear)):
        return False
    if type(lin1).forward is not nn.Linear.forward or type(lin2).forward is not nn.Linear.forward:
        return False  # Linear subclasses with custom forward (e.g. LoRA) must run their own forward
    from torch.nn.utils import parametrize
    if parametrize.is_parametrized(lin1) or parametrize.is_parametrized(lin2):
        return False  # checked before touching .weight (stateful parametrizations must evaluate once)
    if lin1.in_features != lin2.in_features:
        return False
    ps = [lin1.weight, lin2.weight] + [b for b in (lin1.bias, lin2.bias) if b is not None]
    return all(p.dtype == ps[0].dtype and p.device == ps[0].device for p in ps)


# =============================================================================
# 3. Side-stream task (fork / join; eager + CUDA-graph capture safe)
# =============================================================================


def _saved_tensor_hooks_active() -> bool:
    """True inside non-reentrant checkpoint forward/recompute or any ``saved_tensors_hooks`` context.

    Checkpoint recompute runs on whichever stream first unpacks, with no cross-stream sync, so forking
    there could let main-stream backward read side-stream-recomputed tensors unsynchronized. Under such
    hooks we stay on the caller's stream. The horizontal GEMM is unaffected.
    """
    fn = getattr(torch._C._autograd, "_top_saved_tensors_default_hooks", None)
    if fn is None:
        return False
    try:
        return fn(False) is not None
    except Exception:  # noqa: BLE001
        return False


class _SideStreamTask:
    """Run ``fn(*inputs)`` on the device's side stream; :meth:`result` joins on the fork-time stream."""

    def __init__(self, fn: Callable[..., torch.Tensor], inputs: tuple[torch.Tensor, ...],
                 params: tuple[torch.Tensor, ...] = (), *, enable: bool = True):
        self._joined = True
        self._out: torch.Tensor | None = None
        dev = inputs[0].device if inputs else None
        if ((not enable) or dev is None or dev.type != "cuda" or _is_compiling()
                or _saved_tensor_hooks_active()):
            self._out = fn(*inputs)
            return
        cur = torch.cuda.current_stream(dev)
        side = get_side_stream(dev)
        if cur == side:
            self._out = fn(*inputs)
            return
        if not _is_capturing(dev):
            cur.wait_stream(side)  # absorb any dangling side work (e.g. an aborted backward)
        fork_ev = torch.cuda.Event()
        fork_ev.record(cur)
        side.wait_event(fork_ev)
        for t in tuple(inputs) + tuple(params):
            _record_stream(t, side)
        self._cur, self._join_ev, self._joined = cur, torch.cuda.Event(), False
        try:
            with torch.cuda.stream(side):
                try:
                    self._out = fn(*inputs)
                finally:
                    self._join_ev.record(side)
        except BaseException:
            self.join()
            raise

    def join(self) -> None:
        if not self._joined:
            self._cur.wait_event(self._join_ev)
            self._joined = True
            if self._out is not None:
                _record_stream(self._out, self._cur)

    def result(self) -> torch.Tensor:
        self.join()
        assert self._out is not None
        return self._out


def run_parallel_branches(
    routed_fn: Callable[[], Any],
    shared_fn: Callable[..., torch.Tensor],
    side_inputs: tuple[torch.Tensor, ...],
    *,
    side_params: tuple[torch.Tensor, ...] = (),
    enable_stream: bool = True,
) -> tuple[Any, torch.Tensor]:
    """``routed_fn()`` on the caller's stream, concurrently with ``shared_fn(*side_inputs)`` on the side stream.

    ``side_params`` lists every parameter/buffer ``shared_fn`` reads through closures. They are recorded
    on the side stream so the allocator cannot recycle them before the join. Joins are exception safe.
    """
    task = _SideStreamTask(shared_fn, tuple(side_inputs), tuple(side_params), enable=enable_stream)
    try:
        y_routed = routed_fn()
    finally:
        task.join()
    return y_routed, task.result()


# =============================================================================
# 4. Exact-stock patched forward (one-shot stubs + unmodified stock forward)
# =============================================================================


_PROJ_ATTR = {"t128_latent": "down", "t128_grouped": "proj", "video_latent": "down", "video_grouped": "proj"}


def _classify_moe_module(m: nn.Module) -> str | None:
    cls_name, mod_name = m.__class__.__name__, m.__class__.__module__
    if cls_name == "LatentMoE" and "moe_layers" in mod_name:
        return "t128_latent"
    if cls_name == "GroupedMoE" and "moe_layers" in mod_name:
        return "t128_grouped"
    if cls_name == "VideoLatentMoE" and "corrgdn2_moe_ffn" in mod_name:
        return "video_latent"
    if cls_name == "VideoGroupedMoE" and "corrgdn2_moe_ffn" in mod_name:
        return "video_grouped"
    if cls_name == "VideoFFN" and getattr(m, "kind", None) not in (None, "dense"):
        return "video_ffn"
    return None


def _shared_tail(shared: nn.Module, h: torch.Tensor) -> torch.Tensor:
    """Exact stock shared-expert tail after ``fc1`` for ``SwiGLUMLP`` (T128) and ``ReLU2SharedMLP`` (Video)."""
    act = getattr(shared, "act", None)
    if act == "swiglu":
        g, u = h.chunk(2, dim=-1)
        return shared.fc2(F.silu(g) * u)
    if act == "relu2":
        return shared.fc2(torch.relu(h).square())
    h = F.relu(h)
    return shared.fc2(h * h)


class _OneShotStub:
    """Return ``produce()`` once for the identical ``flat`` view; otherwise delegate to ``fallback``.

    Attribute access (e.g. ``self.proj.weight``, ``self.shared.fc1``) is forwarded to ``target`` so
    stock code that inspects the submodule while the stub is installed keeps working.
    """

    def __init__(self, flat: torch.Tensor, produce: Callable[[], torch.Tensor], fallback: Callable[..., Any],
                 target: Any):
        self._flat, self._produce, self._fallback, self._target, self.used = flat, produce, fallback, target, False

    def __call__(self, inp, *args, **kwargs):
        if (not self.used) and (not args) and (not kwargs) and _same_view(inp, self._flat):
            self.used = True
            return self._produce()
        return self._fallback(inp, *args, **kwargs)

    def __getattr__(self, name):
        return getattr(self.__dict__["_target"], name)


_HOOK_DICTS = ("_forward_hooks", "_forward_pre_hooks", "_backward_hooks", "_backward_pre_hooks",
               "_forward_hooks_with_kwargs", "_forward_pre_hooks_with_kwargs")
_GLOBAL_HOOK_DICTS = ("_global_forward_hooks", "_global_forward_pre_hooks", "_global_backward_hooks",
                      "_global_backward_pre_hooks", "_global_forward_hooks_always_called")


def _has_module_hooks(*mods: Any) -> bool:
    """True if any module (or the global registry) has forward/backward hooks that a fused path would skip."""
    import torch.nn.modules.module as _mm
    if any(len(getattr(_mm, n, {}) or {}) for n in _GLOBAL_HOOK_DICTS):
        return True
    for mod in mods:
        if isinstance(mod, nn.Module) and any(len(getattr(mod, n, {}) or {}) for n in _HOOK_DICTS):
            return True
    return False


_MODULE_LOCKS: "weakref.WeakKeyDictionary[nn.Module, threading.RLock]" = weakref.WeakKeyDictionary()
_MODULE_LOCKS_GUARD = threading.Lock()


def _module_lock(m: nn.Module) -> threading.RLock:
    # Kept outside the module (no lock object on the module) so deepcopy/pickle (e.g. EMA copies) still work.
    with _MODULE_LOCKS_GUARD:
        lk = _MODULE_LOCKS.get(m)
        if lk is None:
            lk = threading.RLock()
            _MODULE_LOCKS[m] = lk
        return lk


def _orig_forward(m: nn.Module, *args, **kwargs):
    had_inst, inst_fn = m.__dict__.get("_parallel_shared_orig_forward", (False, None))
    if had_inst:
        return inst_fn(*args, **kwargs)
    return type(m).forward(m, *args, **kwargs)


def _parallel_moe_forward(m: nn.Module, x: torch.Tensor, *args, _mode: str, **kwargs):
    kind = m._parallel_shared_kind
    shared = m._modules.get("shared")
    packed: PackedInputProj | None = m._modules.get("packed_input_proj")
    proj_attr = _PROJ_ATTR[kind]
    lin1 = m._modules.get(proj_attr)
    # Hooks (LoRA/PEFT, quant observers, FLOP counters, telemetry readers) must fire in stock order on
    # stock modules: any hook on shared's subtree disables early/side-stream shared execution, and any
    # hook on proj/down or shared's subtree disables the fused input GEMM (global hooks disable both).
    shared_hooked = shared is not None and _has_module_hooks(*shared.modules())
    # A proj/down pre-hook could mutate the input in place before shared reads it -> keep stock order.
    want_stream = (shared is not None and _mode in ("stream", "both") and not shared_hooked
                   and not _has_module_hooks(lin1))
    want_hgemm = packed is not None or (
        _mode in ("hgemm", "both")
        and shared is not None
        and not shared_hooked
        and (kind not in ("t128_latent", "video_latent") or bool(getattr(m, "has_latent", False)))
        and _can_hgemm_linears(lin1, getattr(shared, "fc1", None))
        and not _has_module_hooks(lin1)
    )
    if (_is_compiling() or _is_fake_tensor(x) or not isinstance(x, torch.Tensor) or x.ndim < 1
            or not (want_stream or want_hgemm)):
        if packed is not None:
            raise RuntimeError("packed MoE module cannot run unpatched/compiled; call unpack_moe_input_projections")
        return _orig_forward(m, x, *args, **kwargs)
    # Serialize stub install/remove per module so concurrent callers never see each other's stubs.
    with _module_lock(m):
        return _parallel_moe_forward_locked(m, x, args, kwargs, shared, packed, proj_attr, lin1,
                                            want_stream, want_hgemm)


def _parallel_moe_forward_locked(m, x, args, kwargs, shared, packed, proj_attr, lin1, want_stream, want_hgemm):
    if not x.is_contiguous():
        x = x.contiguous()
    flat = x.reshape(-1, x.shape[-1])

    z = sh_h = None
    if want_hgemm:
        if packed is not None:
            z, sh_h = packed(flat)
        else:
            z, sh_h = horizontal_linear(flat, lin1.weight, shared.fc1.weight, lin1.bias, shared.fc1.bias)

    task = None
    if shared is not None:
        if sh_h is not None:
            tail_params = tuple(shared.fc2.parameters()) + tuple(shared.buffers())
            task = _SideStreamTask(lambda h: _shared_tail(shared, h), (sh_h,), tail_params, enable=want_stream)
        else:
            task = _SideStreamTask(shared, (flat,), tuple(shared.parameters()) + tuple(shared.buffers()),
                                   enable=want_stream)

    if packed is not None:
        def proj_fallback(inp):
            return packed(inp)[0]

        def shared_fallback(inp):
            return _shared_tail(shared, packed(inp)[1])
    else:
        proj_fallback, shared_fallback = lin1, shared

    missing = object()
    saved: list[tuple[str, Any]] = []  # restore (not pop) so re-entrant calls keep the outer call's stubs
    try:
        if want_hgemm:
            saved.append((proj_attr, m.__dict__.get(proj_attr, missing)))
            m.__dict__[proj_attr] = _OneShotStub(flat, lambda: z, proj_fallback, lin1 if lin1 is not None else packed)
        if task is not None:
            saved.append(("shared", m.__dict__.get("shared", missing)))
            m.__dict__["shared"] = _OneShotStub(flat, task.result, shared_fallback, shared)
        return _orig_forward(m, x, *args, **kwargs)
    finally:
        for name, prev in reversed(saved):
            if prev is missing:
                m.__dict__.pop(name, None)
            else:
                m.__dict__[name] = prev
        if task is not None:
            task.join()


# =============================================================================
# 5. VideoFFN (bench_infer_parity) fused/fused_compact forward with seq|stream|hgemm|both
# =============================================================================


def _import_experts_ref():
    try:
        from ...bench_infer_parity import _experts_ref
    except ImportError:
        from bench_infer_parity import _experts_ref
    return _experts_ref


def _experts_presorted_infer(x, gate, w1, w2, route, act_name):
    from .expert_ops import ACTS, combine
    from .triton_grouped import build_tile_map, fc2_rows, gather_fc1_swiglu

    s, k = gate.shape
    tm = build_tile_map(route["offs"], s * k, 128)
    _, a = gather_fc1_swiglu(x, route["sorted_tok"], w1, route["offs"], save_h=False, tile_map=tm, act=ACTS[act_name])
    o = fc2_rows(a, w2, route["offs"], tile_map=tm)
    return combine(o, route["inv"], gate.reshape(-1).contiguous(), s, k, x.dtype, route.get("offs"))


def parallel_video_ffn_forward(block: Any, x: torch.Tensor, *, path: str = "fused", mode: str = "both"):
    """Drop-in for ``bench_infer_parity.VideoFFN.forward`` (``path="eager"`` delegates to the original)."""
    if mode not in VALID_MODES:
        raise ValueError(f"Unknown mode={mode!r}, expected one of {VALID_MODES}")
    if (block.kind == "dense" or path == "eager" or mode == "seq" or _is_compiling() or _is_fake_tensor(x)
            or x.ndim != 2):
        return _orig_forward(block, x, path)
    t, kw = int(x.shape[0]), block.kw
    want_stream, want_hgemm = mode in ("stream", "both"), mode in ("hgemm", "both")
    side_params = (block.sw1, block.sw2) if not want_hgemm else (block.sw2,)
    if block.kind == "latent":
        lat, sh_h = horizontal_linear(x, block.down, block.sw1) if want_hgemm else (None, None)

        def routed() -> torch.Tensor:
            with torch.amp.autocast(x.device.type, enabled=False):
                logits = F.linear(x.float(), block.router.float())
            lat_l = lat if want_hgemm else F.linear(x, block.down)
            r = frs.fused_topk_route(logits, kw["k"], with_stats=False, compute_sort=x.is_cuda)
            idx, gate = r["idx"], r["gate"]
            y = (_experts_presorted_infer(lat_l, gate, block.ew1, block.ew2, r, "relu2") if x.is_cuda
                 else _import_experts_ref()(lat_l, idx, gate, block.ew1, block.ew2))
            block.last_touched = idx
            return F.linear(y, block.up)
    else:
        g, n = int(kw["g"]), int(kw["n"])
        ds = int(block.d) // g
        z_proj, sh_h = horizontal_linear(x, block.proj, block.sw1) if want_hgemm else (None, None)

        def routed() -> torch.Tensor:
            z = z_proj if want_hgemm else F.linear(x, block.proj)
            with torch.amp.autocast(x.device.type, enabled=False):
                zf = F.rms_norm(z.float(), (block.d,), block.norm_w.float(), 1e-6) * math.sqrt(g)
                logits = torch.einsum("tgd,gnd->tgn", zf.view(t, g, ds), block.router.float())
            zs = zf.to(x.dtype).reshape(t * g, ds)
            w1, w2 = block.ew1, block.ew2
            if block.kind == "gmoe":
                r = frs.fused_grouped_topk_route(logits, kw["k"], with_stats=False, compute_sort=x.is_cuda)
                idx, gate, cidx = r["flat_idx"], r["gate"], None
            else:
                compact = path == "fused_compact"
                r = frs.fused_gmoe_fs_route(logits.view(1, t, g, n), kw["m"], kw["k"], compute_sort=x.is_cuda,
                                            sort_compact=compact)
                idx, gate = r["global_idx"], r["gate"]
                block.last_active_experts = r["active_experts"]
                cidx = r["compact_idx"] if compact else None
                if compact:
                    w1 = frs.gather_active_expert_weights(block.ew1, r["active_experts"], n)
                    w2 = frs.gather_active_expert_weights(block.ew2, r["active_experts"], n)
            if x.is_cuda:
                y = _experts_presorted_infer(zs, gate, w1, w2, r, "relu2")
            else:
                y = _import_experts_ref()(zs, cidx if cidx is not None else idx, gate, w1, w2)
            block.last_touched = idx
            return F.linear(y.reshape(t, block.d), block.merge)

    if want_hgemm:
        y_r, y_s = run_parallel_branches(routed, lambda h: F.linear(torch.relu(h).square(), block.sw2), (sh_h,),
                                         side_params=side_params, enable_stream=want_stream)
    else:
        y_r, y_s = run_parallel_branches(
            routed, lambda f: F.linear(torch.relu(F.linear(f, block.sw1)).square(), block.sw2), (x,),
            side_params=side_params, enable_stream=want_stream)
    return y_r + y_s


# =============================================================================
# 6. Patch / unpatch / pack / unpack
# =============================================================================


def patch_parallel_shared_moe(model: nn.Module, mode: str = "both") -> int:
    """Patch every supported MoE module to ``mode`` (``seq|stream|hgemm|both``); returns the patch count.

    Never adds, removes, or re-registers parameters (optimizer/DDP/``state_dict`` safe). Idempotent:
    re-patching only switches the mode.
    """
    if mode not in VALID_MODES:
        raise ValueError(f"Unknown mode={mode!r}, expected one of {VALID_MODES}")
    patched = 0
    for m in list(model.modules()):
        kind = _classify_moe_module(m)
        if kind is None:
            continue
        if not hasattr(m, "_parallel_shared_orig_forward"):
            m._parallel_shared_orig_forward = ("forward" in m.__dict__, m.__dict__.get("forward"))
        m._parallel_shared_kind = kind
        m._parallel_shared_mode = mode
        if kind == "video_ffn":
            def _fwd(self_, x, path="fused", _m=mode):
                return parallel_video_ffn_forward(self_, x, path=path, mode=_m)
        else:
            def _fwd(self_, x, *args, _m=mode, **kwargs):
                return _parallel_moe_forward(self_, x, *args, _mode=_m, **kwargs)
        m.forward = types.MethodType(_fwd, m)
        patched += 1
    return patched


def _optimizer_param_ids(optimizer: Any) -> set[int]:
    if optimizer is None:
        return set()
    return {id(p) for g in optimizer.param_groups for p in g["params"]}


def pack_moe_input_projections(model: nn.Module, optimizer: Any = None) -> int:
    """Replace ``(proj|down, shared.fc1)`` with one ``PackedInputProj`` (exact parameter count).

    Requires modules to be patched first, and must run BEFORE building the optimizer/DDP. Passing an
    existing ``optimizer`` that references the affected linears raises. Pairs are skipped (left
    unpacked) when trainability, dtype, or device differ. Bias trainability flags are preserved.
    Matrix-orthogonalizing optimizers (e.g. NorMuon) should prefer unpacked ``hgemm``.
    """
    opt_ids = _optimizer_param_ids(optimizer)
    ref_counts: dict[int, int] = {}
    for _, p in model.named_parameters(remove_duplicate=False):
        ref_counts[id(p)] = ref_counts.get(id(p), 0) + 1
    plan = []
    # Pass 1: validate everything (no mutation), so a later failure never leaves earlier layers packed.
    for m in list(model.modules()):
        kind = _classify_moe_module(m)
        if kind is None or kind == "video_ffn" or "packed_input_proj" in m._modules:
            continue
        if not hasattr(m, "_parallel_shared_orig_forward"):
            raise RuntimeError("pack_moe_input_projections requires patch_parallel_shared_moe(model) first")
        attr = _PROJ_ATTR[kind]
        lin1 = m._modules.get(attr)
        shared = m._modules.get("shared")
        lin2 = getattr(shared, "fc1", None) if shared is not None else None
        if not _can_hgemm_linears(lin1, lin2):
            continue
        if bool(lin1.weight.requires_grad) != bool(lin2.weight.requires_grad):
            continue
        pair = list(lin1.parameters()) + list(lin2.parameters())
        if any(ref_counts.get(id(p), 0) != 1 for p in pair) or len({id(p) for p in pair}) != len(pair):
            continue  # tied/shared weights would silently untie (and inflate param count)
        if len({p.untyped_storage().data_ptr() for p in pair}) != len(pair):
            continue  # storage-aliased parameters
        if _has_module_hooks(lin1, lin2):
            continue  # packing would bypass hooks registered on the original linears
        ids = {id(p) for p in pair}
        if ids & opt_ids:
            raise RuntimeError("pack_moe_input_projections: optimizer already references these params; pack first")
        plan.append((m, attr, lin1, shared, lin2))
    # Pass 2: mutate.
    for m, attr, lin1, shared, lin2 in plan:
        pm = PackedInputProj.from_linears(lin1, lin2)
        pm.weight.requires_grad_(bool(lin1.weight.requires_grad))
        if pm.bias1 is not None:
            pm.bias1.requires_grad_(bool(lin1.bias.requires_grad))
        if pm.bias2 is not None:
            pm.bias2.requires_grad_(bool(lin2.bias.requires_grad))
        m.packed_input_proj = pm
        m._packed_proj_meta = (attr, (lin1.in_features, lin1.out_features, lin1.bias is not None),
                               (lin2.in_features, lin2.out_features, lin2.bias is not None))
        setattr(m, attr, None)
        shared.fc1 = None
    return len(plan)


def unpack_moe_input_projections(model: nn.Module, optimizer: Any = None) -> int:
    """Restore separate ``nn.Linear`` layers (flags and training state preserved).

    Rebuild the optimizer afterwards. Passing an ``optimizer`` that still references packed params
    raises before any mutation, so it can never silently keep updating retired parameters.
    """
    opt_ids = _optimizer_param_ids(optimizer)
    targets = [m for m in list(model.modules()) if "packed_input_proj" in m._modules
               and m._modules["packed_input_proj"] is not None]
    for m in targets:
        if {id(p) for p in m._modules["packed_input_proj"].parameters()} & opt_ids:
            raise RuntimeError("unpack_moe_input_projections: optimizer references packed params; rebuild it after unpack")
    for m in targets:
        pm: PackedInputProj = m._modules["packed_input_proj"]
        attr, cfg1, cfg2 = m._packed_proj_meta
        dev, dt = pm.weight.device, pm.weight.dtype
        lin1 = nn.Linear(cfg1[0], cfg1[1], bias=cfg1[2], device=dev, dtype=dt)
        lin2 = nn.Linear(cfg2[0], cfg2[1], bias=cfg2[2], device=dev, dtype=dt)
        pm.export_to_linears(lin1, lin2)
        w_rg = bool(pm.weight.requires_grad)
        lin1.weight.requires_grad_(w_rg)
        lin2.weight.requires_grad_(w_rg)
        if lin1.bias is not None and pm.bias1 is not None:
            lin1.bias.requires_grad_(bool(pm.bias1.requires_grad))
        if lin2.bias is not None and pm.bias2 is not None:
            lin2.bias.requires_grad_(bool(pm.bias2.requires_grad))
        lin1.train(pm.training)  # current mode (train()/eval() after packing propagates through pm)
        lin2.train(pm.training)
        setattr(m, attr, lin1)
        m._modules["shared"].fc1 = lin2
        del m._modules["packed_input_proj"]
        del m._packed_proj_meta
    return len(targets)


def unpatch_parallel_shared_moe(model: nn.Module, optimizer: Any = None) -> int:
    """Unpack (see :func:`unpack_moe_input_projections`) and restore every original ``forward``."""
    unpack_moe_input_projections(model, optimizer)
    restored = 0
    for m in list(model.modules()):
        if not hasattr(m, "_parallel_shared_orig_forward"):
            continue
        had_inst, inst_fn = m._parallel_shared_orig_forward
        if had_inst:
            m.__dict__["forward"] = inst_fn
        else:
            m.__dict__.pop("forward", None)
        for a in ("_parallel_shared_orig_forward", "_parallel_shared_kind", "_parallel_shared_mode"):
            m.__dict__.pop(a, None)
        restored += 1
    return restored
