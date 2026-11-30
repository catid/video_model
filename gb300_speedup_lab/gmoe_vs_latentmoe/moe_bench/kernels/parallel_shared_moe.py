"""Parallel Shared-Expert CUDA Stream Overlap + Horizontal Input-GEMM Fusion for GB300 (sm_103).

Implements two composable, mathematically lossless optimizations for MoE layers with a shared expert
(Stage-1 T128 ``LatentMoE`` / ``GroupedMoE`` SwiGLU and Stage-2 Video ``CorrGDN2-128M``
``VideoLatentMoE`` / ``VideoGroupedMoE`` / ``VideoFFN`` ReLU^2):

1. **Side-Stream CUDA Overlap (``mode="stream"``):**
   Executes ``shared(flat)`` (and optional ``shared_gate``) on a dedicated non-blocking secondary
   CUDA stream concurrently with the routed branch (``proj/down -> FP32/TF32 router -> topk ->
   sort -> routed experts -> merge/up``), synchronized with ``torch.cuda.Event`` fork/join
   (valid inside ``torch.cuda.CUDAGraph`` capture AND eager execution) and ``record_stream`` +
   stream-bridging autograd Functions so **training backward ALSO overlaps ``d_shared`` on the
   side stream with ``d_routed`` on the main stream** with zero memory races.

2. **Horizontal Input-GEMM Fusion (``mode="hgemm"``):**
   Horizontally fuses ``W_proj`` (GMoE / GMoE-FS) or ``W_down`` (LatentMoE) with ``W_shared_fc1``
   into a single BF16/FP32 GEMM ``[flat @ W_cat^T] -> split([z_proj_or_lat, sh_h])``, reading
   ``flat`` from HBM once instead of twice.
   - **Router precision invariant:** ``W_router`` is ALWAYS kept strictly FP32/TF32 separate and is
     NEVER merged into the BF16 horizontal GEMM.
   - **Inference:** Uses a ``weakref`` + ``_version`` + ``data_ptr`` + ``shape/stride/dtype`` guarded
     ``HorizontalWeightCache`` (never caching tensors allocated inside CUDA-graph capture).
   - **Training:** Custom ``_HorizontalLinearFn`` runs 1 fused forward GEMM, 1 fused ``dX`` GEMM,
     and 1 fused ``dW_cat`` GEMM (zero extra saved weight copies); optional ``PackedInputProj``
     module eliminates even the weight concat when replacing ``nn.Linear`` pairs directly.

3. **Combined (``mode="both"``):**
   Runs 1 horizontal input GEMM on the current stream -> immediately forks ``shared_mlp_tail(sh_h)``
   onto the secondary CUDA stream while the current stream runs norm + router + topk + sort +
   routed experts + merge/up -> joins and adds ``y_routed + y_shared``.
"""
from __future__ import annotations

import math
import types
import weakref
from collections import OrderedDict
from typing import Any, Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import fused_router_sort as frs

VALID_MODES = ("seq", "stream", "hgemm", "both")

# Per-device non-blocking secondary CUDA stream pool (reused across calls and CUDA graphs).
_SIDE_STREAMS: dict[int, torch.cuda.Stream] = {}


def _is_compiling() -> bool:
    comp = getattr(torch, "compiler", None)
    fn = getattr(comp, "is_compiling", None) if comp is not None else None
    return bool(fn()) if fn is not None else False


def _is_capturing(dev: torch.device) -> bool:
    if dev.type != "cuda":
        return False
    try:
        return bool(torch.cuda.is_current_stream_capturing())
    except RuntimeError:
        return False


def _is_fake_tensor(t: torch.Tensor) -> bool:
    try:
        from torch._subclasses.fake_tensor import FakeTensor
        return isinstance(t, FakeTensor)
    except Exception:  # noqa: BLE001
        return False


def _dev_index(dev: torch.device) -> int:
    if dev.index is not None:
        return int(dev.index)
    return int(torch.cuda.current_device()) if dev.type == "cuda" else -1


def get_side_stream(device: torch.device) -> torch.cuda.Stream:
    """Return the dedicated non-blocking secondary CUDA stream for ``device``."""
    if device.type != "cuda":
        raise ValueError(f"get_side_stream requires a CUDA device, got {device}")
    idx = _dev_index(device)
    st = _SIDE_STREAMS.get(idx)
    if st is None:
        st = torch.cuda.Stream(device=idx)
        _SIDE_STREAMS[idx] = st
    return st


def clear_side_streams() -> None:
    """Drop cached side streams (primarily for tests)."""
    _SIDE_STREAMS.clear()


def _safe_record_stream(t: Any, stream: torch.cuda.Stream) -> None:
    if isinstance(t, torch.Tensor) and t.is_cuda and t.numel() > 0 and (not _is_fake_tensor(t)):
        t.record_stream(stream)


def _target_gemm_dtype(x: torch.Tensor) -> torch.dtype:
    if x.is_cuda and torch.is_autocast_enabled("cuda"):
        return torch.get_autocast_dtype("cuda")
    if (not x.is_cuda) and torch.is_autocast_enabled("cpu"):
        return torch.get_autocast_dtype("cpu")
    return x.dtype


# =============================================================================
# 1. Inference Packed Horizontal Weight Cache (weakref + version + ptr guarded)
# =============================================================================


class HorizontalWeightCache:
    """Bounded ``weakref`` + ``_version`` + ``data_ptr`` guarded cache for ``cat([w1, w2], dim=0)``.

    Note: Mutating a weight tensor via ``w.data.add_(...)`` or ``set_(storage, ...)`` does not bump
    ``w._version`` in PyTorch; callers doing raw storage/``.data`` edits should call ``invalidate()``.
    """

    def __init__(self, max_entries: int = 256):
        self.max_entries = int(max_entries)
        self._entries: OrderedDict[tuple[Any, ...], tuple[Any, ...]] = OrderedDict()
        self.hits = 0
        self.misses = 0

    def _prune_dead(self) -> None:
        dead = [k for k, v in self._entries.items() if (v[0]() is None or v[1]() is None)]
        for k in dead:
            self._entries.pop(k, None)

    def get(
        self,
        w1: torch.Tensor,
        w2: torch.Tensor,
        target_dt: torch.dtype,
    ) -> torch.Tensor:
        if w1.device != w2.device:
            raise ValueError(f"HorizontalWeightCache.get device mismatch: w1={w1.device}, w2={w2.device}")
        if _is_fake_tensor(w1) or _is_fake_tensor(w2):
            w1_c = w1.to(dtype=target_dt) if w1.dtype != target_dt else w1
            w2_c = w2.to(dtype=target_dt) if w2.dtype != target_dt else w2
            return torch.cat([w1_c, w2_c], dim=0).contiguous()
        dev = w1.device
        key = (id(w1), id(w2), target_dt, dev.type, _dev_index(dev))
        sig = (
            int(w1._version),
            int(w2._version),
            int(w1.data_ptr()),
            int(w2.data_ptr()),
            tuple(w1.shape),
            tuple(w2.shape),
            tuple(w1.stride()),
            tuple(w2.stride()),
            w1.dtype,
            w2.dtype,
        )
        entry = self._entries.get(key)
        if entry is not None:
            r1, r2, esig, w_cat, prod_stream, prod_ev = entry
            if r1() is w1 and r2() is w2 and esig == sig and w_cat.device == dev:
                if dev.type == "cuda" and prod_ev is not None:
                    cur = torch.cuda.current_stream(dev)
                    if cur != prod_stream:
                        cur.wait_event(prod_ev)
                        w_cat.record_stream(cur)
                self._entries.move_to_end(key)
                self.hits += 1
                return w_cat
            self._entries.pop(key, None)

        self.misses += 1
        w1_c = w1.to(dtype=target_dt) if w1.dtype != target_dt else w1
        w2_c = w2.to(dtype=target_dt) if w2.dtype != target_dt else w2
        w_cat = torch.cat([w1_c, w2_c], dim=0).contiguous()

        # Never insert tensors allocated inside CUDA-graph capture into the persistent global cache!
        if not _is_capturing(dev):
            prod_stream = torch.cuda.current_stream(dev) if dev.type == "cuda" else None
            prod_ev = None
            if dev.type == "cuda":
                prod_ev = torch.cuda.Event()
                prod_ev.record(prod_stream)
            self._prune_dead()
            while len(self._entries) >= self.max_entries:
                self._entries.popitem(last=False)
            self._entries[key] = (weakref.ref(w1), weakref.ref(w2), sig, w_cat, prod_stream, prod_ev)
        return w_cat

    @torch.no_grad()
    def refresh_inplace(self) -> int:
        """Re-copy live source weights into cached ``w_cat`` buffers in place (preserves data_ptr for CUDAGraphs)."""
        self._prune_dead()
        updated = 0
        for key in list(self._entries.keys()):
            r1, r2, _esig, w_cat, _ps, _pe = self._entries[key]
            w1, w2 = r1(), r2()
            if w1 is None or w2 is None:
                self._entries.pop(key, None)
                continue
            target_dt = w_cat.dtype
            c1 = int(w1.shape[0])
            w_cat[:c1].copy_(w1.to(dtype=target_dt))
            w_cat[c1:].copy_(w2.to(dtype=target_dt))
            dev = w1.device
            prod_stream = torch.cuda.current_stream(dev) if dev.type == "cuda" else None
            prod_ev = None
            if dev.type == "cuda":
                prod_ev = torch.cuda.Event()
                prod_ev.record(prod_stream)
            new_sig = (
                int(w1._version),
                int(w2._version),
                int(w1.data_ptr()),
                int(w2.data_ptr()),
                tuple(w1.shape),
                tuple(w2.shape),
                tuple(w1.stride()),
                tuple(w2.stride()),
                w1.dtype,
                w2.dtype,
            )
            self._entries[key] = (r1, r2, new_sig, w_cat, prod_stream, prod_ev)
            updated += 1
        return updated

    def invalidate(self, w: torch.Tensor | None = None) -> None:
        if w is None:
            self._entries.clear()
            return
        wid = id(w)
        drop = [k for k, v in self._entries.items() if k[0] == wid or k[1] == wid or v[0]() is w or v[1]() is w]
        for k in drop:
            self._entries.pop(k, None)

    def clear(self) -> None:
        self._entries.clear()
        self.hits = 0
        self.misses = 0

    def stats(self) -> dict[str, int]:
        self._prune_dead()
        return {"entries": len(self._entries), "hits": self.hits, "misses": self.misses}


HORIZONTAL_WEIGHT_CACHE = HorizontalWeightCache()


# =============================================================================
# 2. Horizontal Input-GEMM Fusion (Training Autograd + Inference Cache + Module)
# =============================================================================


class _HorizontalLinearFn(torch.autograd.Function):
    """Fused horizontal input GEMM: ``(y1, y2) = split(x @ cat([w1, w2], 0)^T, [c1, c2])``.

    Forward reads ``x`` from HBM once (1 GEMM instead of 2).
    Backward computes 1 fused ``dX = [dy1, dy2] @ W_cat`` GEMM (no separate ``dx1 + dx2`` add)
    and 1 fused ``dW_cat = [dy1, dy2]^T @ x`` GEMM (reading ``x`` once instead of twice), while
    saving only ``(x_c, w1, w2)`` so activation memory does not retain a duplicate ``W_cat``.
    """

    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        b1: torch.Tensor | None,
        b2: torch.Tensor | None,
        target_dt: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ctx.set_materialize_grads(False)
        x_c = x.to(dtype=target_dt) if x.dtype != target_dt else x
        w1_c = w1.to(dtype=target_dt) if w1.dtype != target_dt else w1
        w2_c = w2.to(dtype=target_dt) if w2.dtype != target_dt else w2
        c1, c2 = int(w1.shape[0]), int(w2.shape[0])
        ctx.save_for_backward(x_c, w1, w2)
        ctx.c1 = c1
        ctx.c2 = c2
        ctx.target_dt = target_dt
        ctx.x_dtype = x.dtype
        ctx.w1_dtype = w1.dtype
        ctx.w2_dtype = w2.dtype
        ctx.has_b1 = b1 is not None
        ctx.has_b2 = b2 is not None
        ctx.b1_dtype = None if b1 is None else b1.dtype
        ctx.b2_dtype = None if b2 is None else b2.dtype

        if x_c.shape[0] == 0:
            y1 = torch.empty((0, c1), device=x.device, dtype=target_dt)
            y2 = torch.empty((0, c2), device=x.device, dtype=target_dt)
            return y1, y2

        with torch.amp.autocast(x.device.type, enabled=False):
            w_cat = torch.cat([w1_c, w2_c], dim=0)
            if b1 is None and b2 is None:
                b_cat = None
            else:
                b1_c = (
                    b1.to(dtype=target_dt)
                    if b1 is not None
                    else torch.zeros((c1,), device=x.device, dtype=target_dt)
                )
                b2_c = (
                    b2.to(dtype=target_dt)
                    if b2 is not None
                    else torch.zeros((c2,), device=x.device, dtype=target_dt)
                )
                b_cat = torch.cat([b1_c, b2_c], dim=0)
            y_cat = F.linear(x_c, w_cat, b_cat)
        y1, y2 = y_cat.split([c1, c2], dim=-1)
        return y1, y2

    @staticmethod
    def backward(ctx: Any, dy1: torch.Tensor | None, dy2: torch.Tensor | None):
        x_c, w1, w2 = ctx.saved_tensors
        c1, c2 = ctx.c1, ctx.c2
        target_dt = ctx.target_dt
        need_x, need_w1, need_w2, need_b1, need_b2 = ctx.needs_input_grad[:5]

        if dy1 is None and dy2 is None:
            return None, None, None, None, None, None

        t = int(x_c.shape[0])
        if t == 0:
            dx = torch.zeros_like(x_c, dtype=ctx.x_dtype) if need_x else None
            dw1 = torch.zeros_like(w1, dtype=ctx.w1_dtype) if (need_w1 and dy1 is not None) else None
            dw2 = torch.zeros_like(w2, dtype=ctx.w2_dtype) if (need_w2 and dy2 is not None) else None
            db1 = (
                torch.zeros((c1,), device=x_c.device, dtype=ctx.b1_dtype)
                if (need_b1 and ctx.has_b1 and dy1 is not None)
                else None
            )
            db2 = (
                torch.zeros((c2,), device=x_c.device, dtype=ctx.b2_dtype)
                if (need_b2 and ctx.has_b2 and dy2 is not None)
                else None
            )
            return dx, dw1, dw2, db1, db2, None

        # Disable active autocast so matmuls run strictly in forward's resolved target_dt (e.g. FP32 stays FP32).
        with torch.amp.autocast(x_c.device.type, enabled=False):
            dy1_c = None if dy1 is None else (dy1.to(dtype=target_dt) if dy1.dtype != target_dt else dy1)
            dy2_c = None if dy2 is None else (dy2.to(dtype=target_dt) if dy2.dtype != target_dt else dy2)
            dx = dw1 = dw2 = db1 = db2 = None

            if dy1_c is not None and dy2_c is not None:
                dcat = torch.cat([dy1_c, dy2_c], dim=-1)
                if need_x:
                    w1_c = w1.to(dtype=target_dt) if w1.dtype != target_dt else w1
                    w2_c = w2.to(dtype=target_dt) if w2.dtype != target_dt else w2
                    w_cat = torch.cat([w1_c, w2_c], dim=0)
                    dx = torch.matmul(dcat, w_cat).to(dtype=ctx.x_dtype)
                if need_w1 and need_w2:
                    dw_cat = torch.matmul(dcat.transpose(0, 1), x_c)
                    dw1_s, dw2_s = dw_cat.split([c1, c2], dim=0)
                    dw1 = dw1_s.to(dtype=ctx.w1_dtype).contiguous()
                    dw2 = dw2_s.to(dtype=ctx.w2_dtype).contiguous()
                elif need_w1:
                    dw1 = torch.matmul(dy1_c.transpose(0, 1), x_c).to(dtype=ctx.w1_dtype)
                elif need_w2:
                    dw2 = torch.matmul(dy2_c.transpose(0, 1), x_c).to(dtype=ctx.w2_dtype)
                if need_b1 and ctx.has_b1:
                    db1 = dy1_c.sum(dim=0).to(dtype=ctx.b1_dtype)
                if need_b2 and ctx.has_b2:
                    db2 = dy2_c.sum(dim=0).to(dtype=ctx.b2_dtype)
            elif dy1_c is not None:
                if need_x:
                    w1_c = w1.to(dtype=target_dt) if w1.dtype != target_dt else w1
                    dx = torch.matmul(dy1_c, w1_c).to(dtype=ctx.x_dtype)
                if need_w1:
                    dw1 = torch.matmul(dy1_c.transpose(0, 1), x_c).to(dtype=ctx.w1_dtype)
                if need_b1 and ctx.has_b1:
                    db1 = dy1_c.sum(dim=0).to(dtype=ctx.b1_dtype)
            else:
                assert dy2_c is not None
                if need_x:
                    w2_c = w2.to(dtype=target_dt) if w2.dtype != target_dt else w2
                    dx = torch.matmul(dy2_c, w2_c).to(dtype=ctx.x_dtype)
                if need_w2:
                    dw2 = torch.matmul(dy2_c.transpose(0, 1), x_c).to(dtype=ctx.w2_dtype)
                if need_b2 and ctx.has_b2:
                    db2 = dy2_c.sum(dim=0).to(dtype=ctx.b2_dtype)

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
    """Compute ``(F.linear(x, w1, b1), F.linear(x, w2, b2))`` as one fused horizontal GEMM.

    ``x`` must be 2D ``[T, D]``; ``w1`` ``[C1, D]`` and ``w2`` ``[C2, D]`` share input dim ``D``.
    """
    if x.ndim != 2:
        raise ValueError(f"horizontal_linear expects 2D x [T, D], got {tuple(x.shape)}")
    if w1.ndim != 2 or w2.ndim != 2 or w1.shape[1] != x.shape[1] or w2.shape[1] != x.shape[1]:
        raise ValueError(
            f"horizontal_linear shape mismatch: x={tuple(x.shape)}, w1={tuple(w1.shape)}, w2={tuple(w2.shape)}"
        )
    if w1.device != x.device or w2.device != x.device:
        raise ValueError(f"horizontal_linear device mismatch: x={x.device}, w1={w1.device}, w2={w2.device}")
    if b1 is not None and (b1.ndim != 1 or b1.shape[0] != w1.shape[0] or b1.device != x.device):
        raise ValueError(f"horizontal_linear invalid b1: shape={tuple(b1.shape)}, device={b1.device}")
    if b2 is not None and (b2.ndim != 1 or b2.shape[0] != w2.shape[0] or b2.device != x.device):
        raise ValueError(f"horizontal_linear invalid b2: shape={tuple(b2.shape)}, device={b2.device}")
    c1, c2 = int(w1.shape[0]), int(w2.shape[0])
    target_dt = _target_gemm_dtype(x)

    if _is_compiling():
        x_c = x.to(dtype=target_dt) if x.dtype != target_dt else x
        w1_c = w1.to(dtype=target_dt) if w1.dtype != target_dt else w1
        w2_c = w2.to(dtype=target_dt) if w2.dtype != target_dt else w2
        w_cat = torch.cat([w1_c, w2_c], dim=0)
        y1, y2 = F.linear(x_c, w_cat).split([c1, c2], dim=-1)
        if b1 is not None:
            y1 = y1 + b1.to(dtype=target_dt)
        if b2 is not None:
            y2 = y2 + b2.to(dtype=target_dt)
        return y1, y2

    needs_grad = torch.is_grad_enabled() and (
        x.requires_grad
        or w1.requires_grad
        or w2.requires_grad
        or (b1 is not None and b1.requires_grad)
        or (b2 is not None and b2.requires_grad)
    )
    if needs_grad:
        return _HorizontalLinearFn.apply(x, w1, w2, b1, b2, target_dt)

    if x.shape[0] == 0:
        return (
            torch.empty((0, c1), device=x.device, dtype=target_dt),
            torch.empty((0, c2), device=x.device, dtype=target_dt),
        )

    x_c = x.to(dtype=target_dt) if x.dtype != target_dt else x
    if cache is not None:
        w_cat = cache.get(w1, w2, target_dt)
    else:
        w1_c = w1.to(dtype=target_dt) if w1.dtype != target_dt else w1
        w2_c = w2.to(dtype=target_dt) if w2.dtype != target_dt else w2
        w_cat = torch.cat([w1_c, w2_c], dim=0)
    y1, y2 = F.linear(x_c, w_cat).split([c1, c2], dim=-1)
    if b1 is not None:
        y1 = y1 + b1.to(dtype=target_dt)
    if b2 is not None:
        y2 = y2 + b2.to(dtype=target_dt)
    return y1, y2


class PackedInputProj(nn.Module):
    """Single-parameter horizontally packed ``[c1 + c2, d_in]`` projection for zero-cat training."""

    def __init__(
        self,
        d_in: int,
        c1: int,
        c2: int,
        *,
        bias1: bool = False,
        bias2: bool = False,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ):
        super().__init__()
        self.d_in, self.c1, self.c2 = int(d_in), int(c1), int(c2)
        self.weight = nn.Parameter(torch.empty((self.c1 + self.c2, self.d_in), device=device, dtype=dtype))
        self.bias1 = nn.Parameter(torch.zeros((self.c1,), device=device, dtype=dtype)) if bias1 else None
        self.bias2 = nn.Parameter(torch.zeros((self.c2,), device=device, dtype=dtype)) if bias2 else None

    @classmethod
    def from_linears(cls, lin1: nn.Linear, lin2: nn.Linear) -> PackedInputProj:
        if lin1.in_features != lin2.in_features:
            raise ValueError(f"in_features mismatch: {lin1.in_features} vs {lin2.in_features}")
        mod = cls(
            lin1.in_features,
            lin1.out_features,
            lin2.out_features,
            bias1=lin1.bias is not None,
            bias2=lin2.bias is not None,
            device=lin1.weight.device,
            dtype=lin1.weight.dtype,
        )
        with torch.no_grad():
            mod.weight[: mod.c1].copy_(lin1.weight)
            mod.weight[mod.c1 :].copy_(lin2.weight)
            if mod.bias1 is not None and lin1.bias is not None:
                mod.bias1.copy_(lin1.bias)
            if mod.bias2 is not None and lin2.bias is not None:
                mod.bias2.copy_(lin2.bias)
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
        y1, y2 = F.linear(x, self.weight).split([self.c1, self.c2], dim=-1)
        if self.bias1 is not None:
            y1 = y1 + self.bias1.to(dtype=y1.dtype)
        if self.bias2 is not None:
            y2 = y2 + self.bias2.to(dtype=y2.dtype)
        return y1, y2


# =============================================================================
# 3. Side-Stream CUDA Overlap (Forward + Backward Autograd + CUDAGraph Safe)
# =============================================================================


class _EnterSideStreamFn(torch.autograd.Function):
    """Identity autograd bridge: transfers backward grads from ``side_stream`` -> ``bwd_main``."""

    @staticmethod
    def forward(
        ctx: Any,
        side_stream: torch.cuda.Stream,
        fwd_main: torch.cuda.Stream,
        bwd_state: dict[str, Any],
        *inputs: torch.Tensor,
    ):
        ctx.set_materialize_grads(False)
        ctx.side_stream = side_stream
        ctx.fwd_main = fwd_main
        ctx.bwd_state = bwd_state
        # Forward runs on side_stream (after wait_event(fork_ev) + record_stream(side_stream)).
        # view_as returns distinct autograd wrappers sharing storage (zero copy); mark non-grad
        # inputs non-differentiable so PyTorch never promotes them to requires_grad=True.
        outs = tuple(t.view_as(t) for t in inputs)
        non_diff = tuple(o for t, o in zip(inputs, outs) if not t.requires_grad)
        if non_diff:
            ctx.mark_non_differentiable(*non_diff)
        return outs

    @staticmethod
    def backward(ctx: Any, *grads: torch.Tensor | None):
        first_cuda = next((g for g in grads if isinstance(g, torch.Tensor) and g.is_cuda), None)
        cur_side = torch.cuda.current_stream(first_cuda.device) if first_cuda is not None else ctx.side_stream
        bwd_main = ctx.bwd_state.get("bwd_main") or ctx.fwd_main
        if first_cuda is not None and bwd_main != cur_side:
            join_ev = torch.cuda.Event()
            join_ev.record(cur_side)
            bwd_main.wait_event(join_ev)
            for g in grads:
                _safe_record_stream(g, bwd_main)
        return (None, None, None, *grads)


class _ExitSideStreamFn(torch.autograd.Function):
    """Identity autograd bridge: forks backward ``dy`` from ``bwd_main`` -> ``side_stream``."""

    @staticmethod
    def forward(
        ctx: Any,
        fwd_main: torch.cuda.Stream,
        side_stream: torch.cuda.Stream,
        bwd_state: dict[str, Any],
        y_side: torch.Tensor,
    ) -> torch.Tensor:
        ctx.set_materialize_grads(False)
        ctx.fwd_main = fwd_main
        ctx.side_stream = side_stream
        ctx.bwd_state = bwd_state
        # Forward runs on fwd_main AFTER fwd_main.wait_event(join_ev).
        return y_side.view_as(y_side)

    @staticmethod
    def backward(ctx: Any, dy: torch.Tensor | None):
        if dy is None:
            return None, None, None, None
        side_stream = ctx.side_stream
        bwd_main = torch.cuda.current_stream(dy.device) if dy.is_cuda else ctx.fwd_main
        ctx.bwd_state["bwd_main"] = bwd_main
        if dy.is_cuda and bwd_main != side_stream:
            fork_ev = torch.cuda.Event()
            fork_ev.record(bwd_main)
            side_stream.wait_event(fork_ev)
            _safe_record_stream(dy, side_stream)
            # Zero-sync end-of-backward join: ensures ALL leaf AccumulateGrad kernels queued on
            # side_stream (including when side_inputs are frozen / any_in_grad==False) complete
            # before zclip / optimizer.step() on bwd_main reads weight .grad tensors!
            def _join_side_to_main(_ss=side_stream, _bm=bwd_main) -> None:
                ev = torch.cuda.Event()
                ev.record(_ss)
                _bm.wait_event(ev)

            torch.autograd.Variable._execution_engine.queue_callback(_join_side_to_main)
        return None, None, None, dy


def run_parallel_branches(
    routed_fn: Callable[[], torch.Tensor],
    shared_fn: Callable[..., torch.Tensor],
    side_inputs: tuple[torch.Tensor, ...],
    *,
    enable_stream: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Execute ``routed_fn()`` on current stream and ``shared_fn(*side_inputs)`` on side stream.

    - Valid in eager mode, ``torch.no_grad()``, ``torch.cuda.CUDAGraph`` capture/replay, and
      full training autograd (both forward AND backward overlap across streams!).
    - Exception-safe: ``cur_stream.wait_event(join_ev)`` always runs in ``finally`` so an
      exception in ``routed_fn()`` never leaves ``side_stream`` dangling or unjoined.
    - Automatically falls back to sequential execution on CPU, when ``enable_stream=False``,
      under ``torch.compile`` tracing, or if already executing on the side stream.
    """
    dev = side_inputs[0].device if side_inputs else None
    if (
        (not enable_stream)
        or dev is None
        or dev.type != "cuda"
        or _is_compiling()
    ):
        y_routed = routed_fn()
        y_shared = shared_fn(*side_inputs)
        return y_routed, y_shared

    cur_stream = torch.cuda.current_stream(dev)
    side_stream = get_side_stream(dev)
    if cur_stream == side_stream:
        y_routed = routed_fn()
        y_shared = shared_fn(*side_inputs)
        return y_routed, y_shared

    fork_ev = torch.cuda.Event()
    fork_ev.record(cur_stream)
    side_stream.wait_event(fork_ev)
    for t in side_inputs:
        _safe_record_stream(t, side_stream)

    bwd_state: dict[str, Any] = {}
    grad_on = torch.is_grad_enabled()
    any_in_grad = grad_on and any(t.requires_grad for t in side_inputs)

    join_ev = torch.cuda.Event()
    try:
        with torch.cuda.stream(side_stream):
            try:
                s_in = (
                    _EnterSideStreamFn.apply(side_stream, cur_stream, bwd_state, *side_inputs)
                    if any_in_grad
                    else side_inputs
                )
                y_shared = shared_fn(*s_in)
            finally:
                join_ev.record(side_stream)
        y_routed = routed_fn()
    finally:
        cur_stream.wait_event(join_ev)

    _safe_record_stream(y_shared, cur_stream)
    if grad_on and y_shared.requires_grad:
        y_shared = _ExitSideStreamFn.apply(cur_stream, side_stream, bwd_state, y_shared)
    return y_routed, y_shared


# =============================================================================
# 4. Shared Expert Tail (SwiGLU / ReLU^2 + optional FP32 shared_gate)
# =============================================================================


def shared_mlp_tail(
    sh_h: torch.Tensor,
    fc2_weight: torch.Tensor,
    *,
    act: str = "swiglu",
    fc2_bias: torch.Tensor | None = None,
    flat_for_gate: torch.Tensor | None = None,
    shared_gate: nn.Linear | None = None,
) -> torch.Tensor:
    """Apply shared-expert activation + ``fc2`` (+ optional FP32 sigmoid ``shared_gate``)."""
    if act == "swiglu":
        g, u = sh_h.chunk(2, dim=-1)
        a = F.silu(g) * u
    elif act == "relu2":
        a = torch.relu(sh_h).square()
    else:
        raise ValueError(f"Unsupported shared expert act={act!r}")

    target_dt = _target_gemm_dtype(a)
    a_c = a.to(dtype=target_dt) if a.dtype != target_dt else a
    w2_c = fc2_weight.to(dtype=target_dt) if fc2_weight.dtype != target_dt else fc2_weight
    b2_c = None if fc2_bias is None else (fc2_bias.to(dtype=target_dt) if fc2_bias.dtype != target_dt else fc2_bias)
    sh = F.linear(a_c, w2_c, b2_c)

    if shared_gate is not None:
        if flat_for_gate is None:
            raise ValueError("flat_for_gate is required when shared_gate is not None")
        with torch.amp.autocast(sh.device.type, enabled=False):
            fg = flat_for_gate.float() if flat_for_gate.dtype in (torch.float16, torch.bfloat16) else flat_for_gate
            gw = shared_gate.weight.to(dtype=fg.dtype)
            gb = None if shared_gate.bias is None else shared_gate.bias.to(dtype=fg.dtype)
            scale = torch.sigmoid(F.linear(fg, gw, gb))
        sh = sh * scale.to(dtype=sh.dtype)
    return sh


def _shared_full(
    shared: nn.Module,
    flat: torch.Tensor,
    *,
    shared_gate: nn.Linear | None = None,
) -> torch.Tensor:
    sh = shared(flat)
    if shared_gate is not None:
        with torch.amp.autocast(sh.device.type, enabled=False):
            fg = flat.float() if flat.dtype in (torch.float16, torch.bfloat16) else flat
            gw = shared_gate.weight.to(dtype=fg.dtype)
            gb = None if shared_gate.bias is None else shared_gate.bias.to(dtype=fg.dtype)
            scale = torch.sigmoid(F.linear(fg, gw, gb))
        sh = sh * scale.to(dtype=sh.dtype)
    return sh


# =============================================================================
# 5. Presorted Inference Expert Helper (matches bench_infer_parity.py)
# =============================================================================


def _experts_presorted_infer(
    x: torch.Tensor,
    gate: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    route: dict[str, Any],
    act_name: str,
) -> torch.Tensor:
    from .expert_ops import ACTS, combine
    from .triton_grouped import build_tile_map, fc2_rows, gather_fc1_swiglu

    s, k = gate.shape
    r = s * k
    tm = build_tile_map(route["offs"], r, 128)
    _, a = gather_fc1_swiglu(x, route["sorted_tok"], w1, route["offs"], save_h=False, tile_map=tm, act=ACTS[act_name])
    o = fc2_rows(a, w2, route["offs"], tile_map=tm)
    return combine(o, route["inv"], gate.reshape(-1).contiguous(), s, k, x.dtype)


def _atleast_fp32(t: torch.Tensor) -> torch.Tensor:
    return t.float() if t.dtype in (torch.float16, torch.bfloat16) else t


def _shared_act_name(shared: nn.Module) -> str:
    act = getattr(shared, "act", None)
    if act in ("swiglu", "relu2"):
        return act
    if shared.__class__.__name__ == "ReLU2SharedMLP":
        return "relu2"
    return "swiglu"


def _can_hgemm_linears(lin1: nn.Module | None, lin2: nn.Module | None) -> bool:
    return (
        isinstance(lin1, nn.Linear)
        and isinstance(lin2, nn.Linear)
        and lin1.in_features == lin2.in_features
    )


# =============================================================================
# 6. Drop-In Forwards for Stage-1 T128 (LatentMoE / GroupedMoE)
# =============================================================================


def _import_experts_ref():
    try:
        from ...bench_infer_parity import _experts_ref
        return _experts_ref
    except ImportError:
        from bench_infer_parity import _experts_ref
        return _experts_ref


def _t128_latent_forward(
    self: Any,
    x: torch.Tensor,
    *,
    mode: str = "both",
    use_fused_router: bool = True,
) -> torch.Tensor:
    from ..layers.routing import expert_counts, load_balance_aux_loss, topk_route

    if mode not in VALID_MODES:
        raise ValueError(f"Unknown mode={mode!r}, expected one of {VALID_MODES}")
    shape = x.shape
    flat = x.reshape(-1, shape[-1])
    t = int(flat.shape[0])

    has_shared = self.shared is not None
    packed_proj: PackedInputProj | None = getattr(self, "packed_input_proj", None)
    want_stream = has_shared and mode in ("stream", "both")
    want_hgemm = (packed_proj is not None) or (
        has_shared
        and mode in ("hgemm", "both")
        and self.has_latent
        and _can_hgemm_linears(getattr(self, "down", None), getattr(self.shared, "fc1", None))
    )

    if want_hgemm:
        if packed_proj is not None:
            lat, sh_h = packed_proj(flat)
        else:
            lat, sh_h = horizontal_linear(
                flat,
                self.down.weight,
                self.shared.fc1.weight,
                self.down.bias,
                self.shared.fc1.bias,
            )
    else:
        lat = None
        sh_h = None

    def routed_branch() -> torch.Tensor:
        # Router stays strictly FP32 (NEVER downgraded into BF16 horizontal GEMM!).
        with torch.amp.autocast(x.device.type, enabled=False):
            logits = F.linear(flat.float(), self.router.weight.float())

        lat_local = lat if want_hgemm else (self.down(flat) if self.has_latent else flat)
        if self.latent_norm is not None:
            ldt = lat_local.dtype
            with torch.amp.autocast(x.device.type, enabled=False):
                lf = _atleast_fp32(lat_local)
                w_ln = self.latent_norm.weight.to(lf.dtype) if self.latent_norm.weight is not None else None
                lat_local = F.rms_norm(lf, (self.latent_dim,), w_ln, self.latent_norm.eps).to(ldt)
        if self.latent_scale != 1.0:
            lat_local = lat_local * self.latent_scale
        if self.collect_stats:
            with torch.no_grad():
                self.last_latent_rms = (
                    lat_local.detach().float().pow(2).mean().sqrt()
                    if lat_local.numel() > 0
                    else lat_local.new_zeros((), dtype=torch.float32)
                )

        infer_fused = (
            use_fused_router
            and (not self.training)
            and (not torch.is_grad_enabled())
            and (not self.collect_stats)
            and self.score == "softmax"
            and flat.is_cuda
            and lat_local.dtype == torch.bfloat16
            and t > 0
        )
        if infer_fused:
            r = frs.fused_topk_route(
                logits, self.top_k, bias=self.route_bias, norm_topk=self.norm_topk,
                with_stats=False, compute_sort=True,
            )
            w1 = self.experts.w1.to(lat_local.dtype)
            w2 = self.experts.w2.to(lat_local.dtype)
            y_r = _experts_presorted_infer(lat_local, r["gate"], w1, w2, r, self.experts.act)
            y_r = self.up(y_r) if self.has_latent else y_r
            self.last_counts = r["sort_counts"].detach()
            self.aux_loss = logits.new_zeros(())
            return y_r

        if use_fused_router and self.score == "softmax" and t > 0 and (not self.collect_stats):
            r = frs.fused_topk_route(
                logits, self.top_k, bias=self.route_bias, norm_topk=self.norm_topk,
                aux_coef=self.aux_coef if self.training else 0.0,
                with_stats=True, compute_sort=False,
            )
            idx, gate = r["idx"], r["gate"]
            y_r = self.experts(lat_local, idx, gate)
            y_r = self.up(y_r) if self.has_latent else y_r
            self.last_counts = r["counts"].detach()
            self.aux_loss = r["aux_loss"] if (self.training and self.aux_coef > 0) else logits.new_zeros(())
            return y_r

        idx, gate, probs = topk_route(logits, self.top_k, self.route_bias, self.score, self.norm_topk)
        y_r = self.experts(lat_local, idx, gate)
        y_r = self.up(y_r) if self.has_latent else y_r
        counts = expert_counts(idx, self.num_experts)
        aux = (
            load_balance_aux_loss(probs, idx, self.num_experts)
            if (self.training and self.aux_coef > 0)
            else probs.new_zeros(())
        )
        self._router_stats(probs)
        self._finish_routing_stats(aux, idx, self.num_experts, counts)
        return y_r

    if not has_shared:
        return routed_branch().reshape(shape)

    sg = getattr(self, "shared_gate", None)
    if want_hgemm:
        assert sh_h is not None
        act_name = _shared_act_name(self.shared)
        if sg is not None:
            side_in = (sh_h, flat)

            def shared_branch(h_in: torch.Tensor, f_in: torch.Tensor) -> torch.Tensor:
                return shared_mlp_tail(
                    h_in, self.shared.fc2.weight, act=act_name, fc2_bias=self.shared.fc2.bias,
                    flat_for_gate=f_in, shared_gate=sg,
                )
        else:
            side_in = (sh_h,)

            def shared_branch(h_in: torch.Tensor) -> torch.Tensor:
                return shared_mlp_tail(h_in, self.shared.fc2.weight, act=act_name, fc2_bias=self.shared.fc2.bias)
    else:
        side_in = (flat,)

        def shared_branch(f_in: torch.Tensor) -> torch.Tensor:
            return _shared_full(self.shared, f_in, shared_gate=sg)

    y_r, y_s = run_parallel_branches(routed_branch, shared_branch, side_in, enable_stream=want_stream)
    return (y_r + y_s).reshape(shape)


def _t128_grouped_forward(
    self: Any,
    x: torch.Tensor,
    *,
    mode: str = "both",
    use_fused_router: bool = True,
) -> torch.Tensor:
    from ..layers.routing import expert_counts, grouped_topk_route

    if mode not in VALID_MODES:
        raise ValueError(f"Unknown mode={mode!r}, expected one of {VALID_MODES}")
    shape = x.shape
    flat = x.reshape(-1, shape[-1])
    t = int(flat.shape[0])

    has_shared = self.shared is not None
    packed_proj: PackedInputProj | None = getattr(self, "packed_input_proj", None)
    want_stream = has_shared and mode in ("stream", "both")
    want_hgemm = (packed_proj is not None) or (
        has_shared
        and mode in ("hgemm", "both")
        and _can_hgemm_linears(getattr(self, "proj", None), getattr(self.shared, "fc1", None))
    )

    if want_hgemm:
        if packed_proj is not None:
            z_proj, sh_h = packed_proj(flat)
        else:
            z_proj, sh_h = horizontal_linear(
                flat,
                self.proj.weight,
                self.shared.fc1.weight,
                self.proj.bias,
                self.shared.fc1.bias,
            )
    else:
        z_proj = None
        sh_h = None

    def routed_branch() -> torch.Tensor:
        z = z_proj if want_hgemm else self.proj(flat)
        zdt = z.dtype
        if self.inner_norm is not None:
            with torch.amp.autocast(x.device.type, enabled=False):
                zf = _atleast_fp32(z)
                w_norm = self.inner_norm.weight.to(zf.dtype) if self.inner_norm.weight is not None else None
                if getattr(self, "norm_mode", "global") == "global":
                    z = F.rms_norm(zf, (self.d_model,), w_norm, self.inner_norm.eps)
                else:
                    zc = F.rms_norm(zf.view(-1, self.groups, self.d_sub), (self.d_sub,), eps=self.inner_norm.eps)
                    z = zc.view(-1, self.d_model)
                    if w_norm is not None:
                        z = z * w_norm
        z = z * self.scale
        zg = z.reshape(t, self.groups, self.d_sub)
        with torch.amp.autocast(x.device.type, enabled=False):
            if getattr(self, "router_input", "proj") == "x":
                xf = _atleast_fp32(flat)
                rin = F.rms_norm(xf.view(t, self.groups, self.d_sub), (self.d_sub,), eps=1e-6) * self.scale
            else:
                rin = zg
            logits = torch.einsum("tgd,gnd->tgn", rin.float(), self.router_w.float())
        zs = zg.reshape(t * self.groups, self.d_sub).to(zdt)

        infer_fused = (
            use_fused_router
            and (not self.training)
            and (not torch.is_grad_enabled())
            and (not self.collect_stats)
            and self.score == "softmax"
            and flat.is_cuda
            and zs.dtype == torch.bfloat16
            and t > 0
        )
        if infer_fused:
            r = frs.fused_grouped_topk_route(
                logits, self.top_k, bias=self.route_bias, norm_topk=self.norm_topk,
                with_stats=False, compute_sort=True,
            )
            w1 = self.experts.w1.to(zs.dtype)
            w2 = self.experts.w2.to(zs.dtype)
            y_r = _experts_presorted_infer(zs, r["gate"], w1, w2, r, self.experts.act)
            y_r = self.merge(y_r.reshape(t, self.d_model))
            self.last_counts = r["sort_counts"].view(self.groups, self.n).detach()
            self.aux_loss = logits.new_zeros(())
            return y_r

        if use_fused_router and self.score == "softmax" and t > 0 and (not self.collect_stats):
            r = frs.fused_grouped_topk_route(
                logits, self.top_k, bias=self.route_bias, norm_topk=self.norm_topk,
                aux_coef_base=self.aux_coef if self.training else 0.0,
                recalibrate_aux=False,
                with_stats=True, compute_sort=False,
            )
            fidx, gate = r["flat_idx"], r["gate"]
            y_r = self.experts(zs, fidx, gate)
            y_r = self.merge(y_r.reshape(t, self.d_model))
            self.last_counts = r["counts"].detach()
            self.aux_loss = r["aux_loss"] if (self.training and self.aux_coef > 0) else logits.new_zeros(())
            return y_r

        fidx, gate, probs = grouped_topk_route(logits, self.top_k, self.route_bias, self.score, self.norm_topk)
        y_r = self.experts(zs, fidx, gate)
        y_r = self.merge(y_r.reshape(t, self.d_model))
        counts = expert_counts(fidx, self.groups * self.n).view(self.groups, self.n)
        if self.training and self.aux_coef > 0 and t > 0:
            aux = self.n * ((counts.float() / max(t, 1)) * probs.float().mean(0)).sum()
        else:
            aux = probs.new_zeros(())
        self._router_stats(probs)
        if self.collect_stats:
            with torch.no_grad():
                self.last_pmax_groups = probs.detach().float().max(-1).values.mean(0)
                self.last_zrms_groups = zg.detach().float().pow(2).mean(dim=(0, 2)).sqrt()
        self._finish_routing_stats(aux, fidx, self.groups * self.n, counts)
        return y_r

    if not has_shared:
        return routed_branch().reshape(shape)

    if want_hgemm:
        assert sh_h is not None
        act_name = _shared_act_name(self.shared)
        side_in = (sh_h,)

        def shared_branch(h_in: torch.Tensor) -> torch.Tensor:
            return shared_mlp_tail(h_in, self.shared.fc2.weight, act=act_name, fc2_bias=self.shared.fc2.bias)
    else:
        side_in = (flat,)

        def shared_branch(f_in: torch.Tensor) -> torch.Tensor:
            return self.shared(f_in)

    y_r, y_s = run_parallel_branches(routed_branch, shared_branch, side_in, enable_stream=want_stream)
    return (y_r + y_s).reshape(shape)


# =============================================================================
# 7. Drop-In Forwards for Stage-2 Video CorrGDN2-128M (VideoLatentMoE / VideoGroupedMoE)
# =============================================================================


def _video_latent_forward(
    self: Any,
    x: torch.Tensor,
    *,
    mode: str = "both",
) -> torch.Tensor:
    from gb300_frontier_archs.moe_video.corrgdn2_moe_ffn import (
        load_balance_aux_loss_fp32,
        scatter_expert_counts,
        tf32_router_linear,
        topk_route_fp32,
    )

    if mode not in VALID_MODES:
        raise ValueError(f"Unknown mode={mode!r}, expected one of {VALID_MODES}")
    orig_shape = x.shape
    flat = x.reshape(-1, orig_shape[-1])

    has_shared = self.shared is not None
    packed_proj: PackedInputProj | None = getattr(self, "packed_input_proj", None)
    want_stream = has_shared and mode in ("stream", "both")
    want_hgemm = (packed_proj is not None) or (
        has_shared
        and mode in ("hgemm", "both")
        and self.has_latent
        and _can_hgemm_linears(getattr(self, "down", None), getattr(self.shared, "fc1", None))
    )

    if want_hgemm:
        if packed_proj is not None:
            lat, sh_h = packed_proj(flat)
        else:
            lat, sh_h = horizontal_linear(
                flat, self.down.weight, self.shared.fc1.weight, self.down.bias, self.shared.fc1.bias
            )
    else:
        lat = None
        sh_h = None

    def routed_branch() -> torch.Tensor:
        # Router stays strictly FP32/TF32 separate!
        with torch.amp.autocast(x.device.type, enabled=False):
            logits = tf32_router_linear(flat, self.router.weight)
        idx, gate, probs = topk_route_fp32(
            logits,
            self.top_k,
            self.route_bias if self.bias_rate > 0.0 else None,
            score=self.score,
            norm_topk=self.norm_topk,
        )
        lat_local = lat if want_hgemm else (self.down(flat) if self.has_latent else flat)
        if self.latent_norm is not None:
            ldt = lat_local.dtype
            with torch.amp.autocast(x.device.type, enabled=False):
                lf = _atleast_fp32(lat_local)
                w_ln = self.latent_norm.weight.to(lf.dtype) if self.latent_norm.weight is not None else None
                lat_local = F.rms_norm(lf, (self.latent_dim,), w_ln, self.latent_norm.eps).to(ldt)
        if self.latent_scale != 1.0:
            lat_local = lat_local * self.latent_scale
        with torch.no_grad():
            if self.has_latent:
                self.last_latent_rms = (
                    lat_local.detach().float().pow(2).mean().sqrt()
                    if lat_local.numel() > 0
                    else lat_local.new_zeros((), dtype=torch.float32)
                )
            else:
                self.last_latent_rms = None
        y_r = self.experts(lat_local, idx, gate, has_zero_experts=False)
        y_r = self.up(y_r) if self.has_latent else y_r

        counts = scatter_expert_counts(idx, self.num_experts)
        self.last_counts = counts.detach()
        self.last_real_counts = self.last_counts
        if self.training:
            c_det = counts.detach()
            if self._pending_counts is None or self._pending_counts.device != c_det.device:
                self._pending_counts = c_det.clone()
            else:
                self._pending_counts.add_(c_det)
        with torch.no_grad():
            pf = probs.detach().float()
            self.last_mean_pmax = pf.max(dim=-1).values.mean() if pf.numel() > 0 else pf.new_zeros(())
            self.last_router_entropy = (
                -(pf * pf.clamp_min(1e-20).log()).sum(dim=-1).mean() if pf.numel() > 0 else pf.new_zeros(())
            )
        if self.training and self.aux_coef > 0.0:
            self.aux_loss = self.aux_coef * load_balance_aux_loss_fp32(probs, idx, self.num_experts)
        else:
            self.aux_loss = probs.new_zeros(())
        return y_r

    if not has_shared:
        return routed_branch().reshape(orig_shape)

    if want_hgemm:
        assert sh_h is not None
        side_in = (sh_h,)

        def shared_branch(h_in: torch.Tensor) -> torch.Tensor:
            return shared_mlp_tail(h_in, self.shared.fc2.weight, act="relu2", fc2_bias=self.shared.fc2.bias)
    else:
        side_in = (flat,)

        def shared_branch(f_in: torch.Tensor) -> torch.Tensor:
            return self.shared(f_in)

    y_r, y_s = run_parallel_branches(routed_branch, shared_branch, side_in, enable_stream=want_stream)
    return (y_r + y_s).reshape(orig_shape)


def _video_grouped_forward(
    self: Any,
    x: torch.Tensor,
    *,
    num_frames: int | None = None,
    num_prefix: int | None = None,
    mode: str = "both",
) -> torch.Tensor:
    from gb300_frontier_archs.moe_video.corrgdn2_moe_ffn import (
        _fast_topk_indices,
        scatter_expert_counts,
        tf32_grouped_router,
    )

    if mode not in VALID_MODES:
        raise ValueError(f"Unknown mode={mode!r}, expected one of {VALID_MODES}")
    orig_shape = x.shape
    B, T, N_frame, R = self._resolve_frame_geometry(x, num_frames, num_prefix)
    L_tot = R + T * N_frame
    t_tot = B * L_tot
    flat = x.reshape(t_tot, self.d_model)

    has_shared = self.shared is not None
    packed_proj: PackedInputProj | None = getattr(self, "packed_input_proj", None)
    want_stream = has_shared and mode in ("stream", "both")
    want_hgemm = (packed_proj is not None) or (
        has_shared
        and mode in ("hgemm", "both")
        and _can_hgemm_linears(getattr(self, "proj", None), getattr(self.shared, "fc1", None))
    )

    if want_hgemm:
        if packed_proj is not None:
            z_proj, sh_h = packed_proj(flat)
        else:
            z_proj, sh_h = horizontal_linear(
                flat, self.proj.weight, self.shared.fc1.weight, self.proj.bias, self.shared.fc1.bias
            )
    else:
        z_proj = None
        sh_h = None

    def routed_branch() -> torch.Tensor:
        z = z_proj if want_hgemm else self.proj(flat)
        zdt = z.dtype
        if self.inner_norm is not None:
            with torch.amp.autocast(x.device.type, enabled=False):
                zf = _atleast_fp32(z)
                w_norm = self.inner_norm.weight.to(zf.dtype) if self.inner_norm.weight is not None else None
                z = F.rms_norm(zf, (self.d_model,), w_norm, self.inner_norm.eps)
        z = z * self.scale
        zg = z.reshape(t_tot, self.groups, self.d_sub)
        with torch.no_grad():
            self.last_zrms_groups = (
                zg.detach().float().pow(2).mean(dim=(0, 2)).sqrt()
                if t_tot > 0
                else zg.new_zeros((self.groups,), dtype=torch.float32)
            )
        with torch.amp.autocast(x.device.type, enabled=False):
            logits = tf32_grouped_router(zg, self.router_w)
            probs = torch.softmax(logits, dim=-1) if self.score == "softmax" else torch.sigmoid(logits)
        with torch.no_grad():
            pf = probs.detach().float()
            self.last_mean_pmax = pf.max(dim=-1).values.mean() if pf.numel() > 0 else pf.new_zeros(())
            self.last_router_entropy = (
                -(pf * pf.clamp_min(1e-20).log()).sum(dim=-1).mean() if pf.numel() > 0 else pf.new_zeros(())
            )

        if self.frame_subset_m is not None:
            probs_4d = probs.reshape(B, L_tot, self.groups, self.n_total)
            local_idx_4d, gate_4d, frame_counts, eligible_counts, miss_rate, churn = self._route_frame_subset(
                probs_4d, B=B, T=T, N_frame=N_frame, R=R
            )
            local_idx = local_idx_4d.reshape(t_tot, self.groups, self.top_k)
            gate = gate_4d.reshape(t_tot, self.groups, self.top_k)
            self.last_frame_counts = frame_counts.detach()
            self.last_eligible_counts = eligible_counts.detach()
            self.last_subset_miss_rate = miss_rate.detach()
            self.last_subset_churn = churn.detach()
        else:
            b = None if self.bias_rate <= 0.0 else self.route_bias.detach().float()
            local_idx = _fast_topk_indices(probs.detach(), self.top_k, bias=b, groups=self.groups, as_long=True)
            gate = probs.gather(-1, local_idx)
            if self.norm_topk:
                gate = gate / gate.sum(dim=-1, keepdim=True).clamp_min(1e-20)
            self.last_frame_counts = None
            self.last_eligible_counts = None
            self.last_subset_miss_rate = None
            self.last_subset_churn = None

        g_real_offs = (torch.arange(self.groups, device=x.device, dtype=local_idx.dtype) * self.n_real).view(
            1, self.groups, 1
        )
        if self.n_zero > 0:
            is_real = local_idx < self.n_real
            sentinel = self.groups * self.n_real
            flat_expert_idx = torch.where(
                is_real, local_idx + g_real_offs, torch.full_like(local_idx, sentinel)
            ).to(torch.int32).reshape(t_tot * self.groups, self.top_k)
            with torch.no_grad():
                tok_zero = (~is_real).float().mean(dim=(1, 2)).view(B, L_tot)
                if tok_zero.numel() == 0:
                    self.last_zero_frac = tok_zero.new_zeros(())
                else:
                    self.last_zero_frac = tok_zero[:, R:].mean() if L_tot > R else tok_zero.mean()
                self.last_token_zero_frac = tok_zero[:, R:].reshape(B, T, N_frame)
        else:
            flat_expert_idx = (local_idx + g_real_offs).to(torch.int32).reshape(t_tot * self.groups, self.top_k)
            self.last_zero_frac = None
            self.last_token_zero_frac = None

        if (not self.training) and self.eval_static_patch_tau > 0.0 and T > 1 and N_frame > 0:
            x_sp = flat.view(B, L_tot, self.d_model)[:, R:].view(B, T, N_frame, self.d_model)
            tau = float(self.eval_static_patch_tau)
            is_static = torch.zeros((B, T, N_frame), device=x.device, dtype=torch.bool)
            for f in range(1, T):
                diff = (x_sp[:, f].float() - x_sp[:, f - 1].float()).norm(dim=-1)
                denom = x_sp[:, f - 1].float().norm(dim=-1).clamp_min(1e-6)
                is_static[:, f] = (diff / denom) < tau
            tok_active = torch.ones((B, L_tot), device=x.device, dtype=torch.bool)
            tok_active[:, R:] = (~is_static).reshape(B, T * N_frame)
            act_idx = tok_active.reshape(t_tot).nonzero(as_tuple=False).squeeze(-1)
            t_act = int(act_idx.numel())
            zg_act = zg[act_idx].reshape(t_act * self.groups, self.d_sub).to(zdt)
            idx_act = flat_expert_idx.view(t_tot, self.groups, self.top_k)[act_idx].reshape(
                t_act * self.groups, self.top_k
            )
            gate_act = gate.reshape(t_tot, self.groups, self.top_k)[act_idx].reshape(t_act * self.groups, self.top_k)
            y_act = self.experts(zg_act, idx_act, gate_act, has_zero_experts=(self.n_zero > 0))
            y_act = self.merge(y_act.reshape(t_act, self.d_model))
            y_r = torch.zeros((t_tot, self.d_model), device=x.device, dtype=y_act.dtype)
            y_r[act_idx] = y_act
            y_4d = y_r.view(B, L_tot, self.d_model)
            y_sp = y_4d[:, R:].view(B, T, N_frame, self.d_model)
            for f in range(1, T):
                y_sp[:, f] = torch.where(is_static[:, f].unsqueeze(-1), y_sp[:, f - 1], y_sp[:, f])
            y_4d[:, R:] = y_sp.view(B, T * N_frame, self.d_model)
            y_r = y_4d.view(t_tot, self.d_model)
            self.last_static_reuse_frac = is_static[:, 1:].float().mean().detach()
        else:
            zg_in = zg.reshape(t_tot * self.groups, self.d_sub).to(zdt)
            gate_flat = gate.reshape(t_tot * self.groups, self.top_k)
            y_r = self.experts(zg_in, flat_expert_idx, gate_flat, has_zero_experts=(self.n_zero > 0))
            y_r = self.merge(y_r.reshape(t_tot, self.d_model))
            self.last_static_reuse_frac = None

        g_tot_offs = (torch.arange(self.groups, device=x.device, dtype=local_idx.dtype) * self.n_total).view(
            1, self.groups, 1
        )
        counts = scatter_expert_counts((local_idx + g_tot_offs).reshape(-1), self.groups * self.n_total).view(
            self.groups, self.n_total
        )
        self.last_counts = counts.detach()
        self.last_real_counts = counts[:, : self.n_real].detach()
        if self.training:
            c_det = counts.detach()
            if self._pending_counts is None or self._pending_counts.device != c_det.device:
                self._pending_counts = c_det.clone()
            else:
                self._pending_counts.add_(c_det)
            if self.last_frame_counts is not None:
                fc_det = self.last_frame_counts
                if self._pending_frame_counts is None or self._pending_frame_counts.device != fc_det.device:
                    self._pending_frame_counts = fc_det.clone()
                else:
                    self._pending_frame_counts.add_(fc_det)
            if self.last_eligible_counts is not None:
                ec_det = self.last_eligible_counts
                if self._pending_eligible_counts is None or self._pending_eligible_counts.device != ec_det.device:
                    self._pending_eligible_counts = ec_det.clone()
                else:
                    self._pending_eligible_counts.add_(ec_det)

        if self.training and self.aux_coef > 0.0 and t_tot > 0:
            if self.n_zero > 0:
                c_real = counts[:, : self.n_real].float()
                f_real = c_real / c_real.sum(dim=-1, keepdim=True).clamp_min(1.0) * float(self.top_k)
                if self.score == "softmax":
                    p_real = logits[:, :, : self.n_real].float().softmax(dim=-1).mean(dim=0)
                else:
                    p_real = probs[:, :, : self.n_real].float().mean(dim=0)
                aux_raw = float(self.n_real) * (f_real * p_real).sum()
            else:
                f_all = counts.float() / float(t_tot)
                p_all = probs.float().mean(dim=0)
                aux_raw = float(self.n_total) * (f_all * p_all).sum()
            self.aux_loss = self.aux_coef * aux_raw
        else:
            self.aux_loss = probs.new_zeros(())
        return y_r

    if not has_shared:
        return routed_branch().reshape(orig_shape)

    if want_hgemm:
        assert sh_h is not None
        side_in = (sh_h,)

        def shared_branch(h_in: torch.Tensor) -> torch.Tensor:
            return shared_mlp_tail(h_in, self.shared.fc2.weight, act="relu2", fc2_bias=self.shared.fc2.bias)
    else:
        side_in = (flat,)

        def shared_branch(f_in: torch.Tensor) -> torch.Tensor:
            return self.shared(f_in)

    y_r, y_s = run_parallel_branches(routed_branch, shared_branch, side_in, enable_stream=want_stream)
    return (y_r + y_s).reshape(orig_shape)


# =============================================================================
# 8. VideoFFN (bench_infer_parity.py) A/B/C/D Helper (fused & fused_compact)
# =============================================================================


def parallel_video_ffn_forward(
    block: Any,
    x: torch.Tensor,
    *,
    path: str = "fused",
    mode: str = "both",
) -> torch.Tensor:
    """Drop-in forward for ``bench_infer_parity.VideoFFN`` supporting ``seq|stream|hgemm|both``."""
    if mode not in VALID_MODES:
        raise ValueError(f"Unknown mode={mode!r}, expected one of {VALID_MODES}")
    if block.kind == "dense":
        return F.linear(torch.relu(F.linear(x, block.w1)).square(), block.w2)

    t = int(x.shape[0])
    kw = block.kw
    want_stream = mode in ("stream", "both")
    want_hgemm = mode in ("hgemm", "both")

    if block.kind == "latent":
        if want_hgemm:
            lat, sh_h = horizontal_linear(x, block.down, block.sw1)
        else:
            lat, sh_h = None, None

        def routed_branch() -> torch.Tensor:
            with torch.amp.autocast(x.device.type, enabled=False):
                logits = F.linear(x.float(), block.router.float())
            lat_l = lat if want_hgemm else F.linear(x, block.down)
            r = frs.fused_topk_route(logits, kw["k"], with_stats=False, compute_sort=x.is_cuda)
            idx, gate = r["idx"], r["gate"]
            if x.is_cuda:
                y_r = _experts_presorted_infer(lat_l, gate, block.ew1, block.ew2, r, "relu2")
            else:
                y_r = _import_experts_ref()(lat_l, idx, gate, block.ew1, block.ew2)
            block.last_touched = idx
            return F.linear(y_r, block.up)

        if want_hgemm:
            assert sh_h is not None
            y_r, y_s = run_parallel_branches(
                routed_branch,
                lambda h_in: shared_mlp_tail(h_in, block.sw2, act="relu2"),
                (sh_h,),
                enable_stream=want_stream,
            )
        else:
            y_r, y_s = run_parallel_branches(
                routed_branch,
                lambda f_in: F.linear(torch.relu(F.linear(f_in, block.sw1)).square(), block.sw2),
                (x,),
                enable_stream=want_stream,
            )
        return y_r + y_s

    g, n = int(kw["g"]), int(kw["n"])
    ds = int(block.d) // g
    if want_hgemm:
        z_proj, sh_h = horizontal_linear(x, block.proj, block.sw1)
    else:
        z_proj, sh_h = None, None

    def routed_branch() -> torch.Tensor:
        z = z_proj if want_hgemm else F.linear(x, block.proj)
        with torch.amp.autocast(x.device.type, enabled=False):
            zf = F.rms_norm(z.float(), (block.d,), block.norm_w.float(), 1e-6) * math.sqrt(g)
            logits = torch.einsum("tgd,gnd->tgn", zf.view(t, g, ds), block.router.float())
        zs = zf.to(x.dtype).reshape(t * g, ds)
        if block.kind == "gmoe":
            r = frs.fused_grouped_topk_route(logits, kw["k"], with_stats=False, compute_sort=x.is_cuda)
            idx, gate = r["flat_idx"], r["gate"]
            if x.is_cuda:
                y_r = _experts_presorted_infer(zs, gate, block.ew1, block.ew2, r, "relu2")
            else:
                y_r = _import_experts_ref()(zs, idx, gate, block.ew1, block.ew2)
        else:
            l4 = logits.view(1, t, g, n)
            if path == "fused_compact":
                r = frs.fused_gmoe_fs_route(l4, kw["m"], kw["k"], compute_sort=x.is_cuda, sort_compact=True)
                idx, gate = r["global_idx"], r["gate"]
                block.last_active_experts = r["active_experts"]
                w1a = frs.gather_active_expert_weights(block.ew1, r["active_experts"], n)
                w2a = frs.gather_active_expert_weights(block.ew2, r["active_experts"], n)
                if x.is_cuda:
                    y_r = _experts_presorted_infer(zs, gate, w1a, w2a, r, "relu2")
                else:
                    y_r = _import_experts_ref()(zs, r["compact_idx"], gate, w1a, w2a)
            else:
                r = frs.fused_gmoe_fs_route(l4, kw["m"], kw["k"], compute_sort=x.is_cuda, sort_compact=False)
                idx, gate = r["global_idx"], r["gate"]
                block.last_active_experts = r["active_experts"]
                if x.is_cuda:
                    y_r = _experts_presorted_infer(zs, gate, block.ew1, block.ew2, r, "relu2")
                else:
                    y_r = _import_experts_ref()(zs, idx, gate, block.ew1, block.ew2)
        block.last_touched = idx
        return F.linear(y_r.reshape(t, block.d), block.merge)

    if want_hgemm:
        assert sh_h is not None
        y_r, y_s = run_parallel_branches(
            routed_branch,
            lambda h_in: shared_mlp_tail(h_in, block.sw2, act="relu2"),
            (sh_h,),
            enable_stream=want_stream,
        )
    else:
        y_r, y_s = run_parallel_branches(
            routed_branch,
            lambda f_in: F.linear(torch.relu(F.linear(f_in, block.sw1)).square(), block.sw2),
            (x,),
            enable_stream=want_stream,
        )
    return y_r + y_s


# =============================================================================
# 9. Idempotent Model Patcher / Unpatcher
# =============================================================================


def _classify_moe_module(m: nn.Module) -> str | None:
    cls_name = m.__class__.__name__
    mod_name = m.__class__.__module__
    if cls_name == "LatentMoE" and "moe_layers" in mod_name:
        return "t128_latent"
    if cls_name == "GroupedMoE" and "moe_layers" in mod_name:
        return "t128_grouped"
    if cls_name == "VideoLatentMoE" and "corrgdn2_moe_ffn" in mod_name:
        return "video_latent"
    if cls_name == "VideoGroupedMoE" and "corrgdn2_moe_ffn" in mod_name:
        return "video_grouped"
    if cls_name == "VideoFFN" and hasattr(m, "kind") and getattr(m, "kind", None) != "dense":
        return "video_ffn"
    return None


def pack_moe_input_projections(model: nn.Module) -> int:
    """Replace ``(proj/down, shared.fc1)`` with a single ``PackedInputProj`` parameter (zero duplicate params!).

    Call BEFORE constructing the optimizer / DDP wrapper so every live parameter participates in
    forward, backward, and optimizer updates with exact total parameter count. Pair with
    ``patch_parallel_shared_moe(model, mode=...)`` and restore via ``unpack_moe_input_projections(model)``.
    Note: Matrix-orthogonalizing optimizers (e.g. NorMuon) should use ``horizontal_linear`` (no
    packing) rather than ``pack_moe_input_projections`` to preserve independent per-matrix geometry.
    """
    packed = 0
    for m in model.modules():
        kind = _classify_moe_module(m)
        if kind is None or kind == "video_ffn" or hasattr(m, "packed_input_proj"):
            continue
        primary_attr = "proj" if kind in ("t128_grouped", "video_grouped") else "down"
        lin1 = getattr(m, primary_attr, None)
        shared = getattr(m, "shared", None)
        lin2 = getattr(shared, "fc1", None) if shared is not None else None
        if not _can_hgemm_linears(lin1, lin2):
            continue
        m.packed_input_proj = PackedInputProj.from_linears(lin1, lin2)
        m._packed_proj_meta = (
            primary_attr,
            (lin1.in_features, lin1.out_features, lin1.bias is not None),
            (lin2.in_features, lin2.out_features, lin2.bias is not None),
        )
        # Remove superseded nn.Linear modules so ZERO duplicate/dead parameters remain in model.parameters()!
        setattr(m, primary_attr, None)
        shared.fc1 = None
        packed += 1
    return packed


def unpack_moe_input_projections(model: nn.Module) -> int:
    """Restore separate ``(proj/down, shared.fc1)`` ``nn.Linear`` layers from ``PackedInputProj``."""
    unpacked = 0
    for m in model.modules():
        packed_mod: PackedInputProj | None = getattr(m, "packed_input_proj", None)
        if packed_mod is None:
            continue
        primary_attr, cfg1, cfg2 = m._packed_proj_meta
        dev, dt = packed_mod.weight.device, packed_mod.weight.dtype
        lin1 = nn.Linear(cfg1[0], cfg1[1], bias=cfg1[2], device=dev, dtype=dt)
        lin2 = nn.Linear(cfg2[0], cfg2[1], bias=cfg2[2], device=dev, dtype=dt)
        packed_mod.export_to_linears(lin1, lin2)
        setattr(m, primary_attr, lin1)
        m.shared.fc1 = lin2
        delattr(m, "packed_input_proj")
        delattr(m, "_packed_proj_meta")
        unpacked += 1
    return unpacked


def patch_parallel_shared_moe(
    model: nn.Module,
    mode: str = "both",
    *,
    use_fused_router: bool = True,
) -> int:
    """Patch all supported MoE modules in ``model`` to use ``mode`` (``seq|stream|hgemm|both``).

    100% parameter-, optimizer-, and ``state_dict``-preserving (never adds or duplicates parameters).
    Idempotent: calling again with a new ``mode`` cleanly replaces the override without losing
    the original unpatched ``forward``. Returns the number of patched modules.
    """
    if mode not in VALID_MODES:
        raise ValueError(f"Unknown mode={mode!r}, expected one of {VALID_MODES}")
    patched = 0
    for m in model.modules():
        kind = _classify_moe_module(m)
        if kind is None:
            continue
        if not hasattr(m, "_parallel_shared_orig_forward"):
            had_inst = "forward" in m.__dict__
            m._parallel_shared_orig_forward = (had_inst, m.__dict__.get("forward"))

        if kind == "t128_latent":
            def _fwd(self_, x, _m=mode, _fr=use_fused_router):
                return _t128_latent_forward(self_, x, mode=_m, use_fused_router=_fr)
            m.forward = types.MethodType(_fwd, m)
        elif kind == "t128_grouped":
            def _fwd(self_, x, _m=mode, _fr=use_fused_router):
                return _t128_grouped_forward(self_, x, mode=_m, use_fused_router=_fr)
            m.forward = types.MethodType(_fwd, m)
        elif kind == "video_latent":
            def _fwd(self_, x, _m=mode):
                return _video_latent_forward(self_, x, mode=_m)
            m.forward = types.MethodType(_fwd, m)
        elif kind == "video_grouped":
            def _fwd(self_, x, *, num_frames=None, num_prefix=None, _m=mode):
                return _video_grouped_forward(self_, x, num_frames=num_frames, num_prefix=num_prefix, mode=_m)
            m.forward = types.MethodType(_fwd, m)
        elif kind == "video_ffn":
            def _fwd(self_, x, path="fused", _m=mode):
                return parallel_video_ffn_forward(self_, x, path=path, mode=_m)
            m.forward = types.MethodType(_fwd, m)
        m._parallel_shared_mode = mode
        patched += 1
    return patched


def unpatch_parallel_shared_moe(model: nn.Module) -> int:
    """Restore original ``forward`` (unpacking any ``PackedInputProj`` first so stock forward works)."""
    unpack_moe_input_projections(model)
    restored = 0
    for m in model.modules():
        if not hasattr(m, "_parallel_shared_orig_forward"):
            continue
        had_inst, orig_fn = m._parallel_shared_orig_forward
        if had_inst:
            m.__dict__["forward"] = orig_fn
        elif "forward" in m.__dict__:
            del m.__dict__["forward"]
        delattr(m, "_parallel_shared_orig_forward")
        if hasattr(m, "_parallel_shared_mode"):
            delattr(m, "_parallel_shared_mode")
        restored += 1
    return restored
