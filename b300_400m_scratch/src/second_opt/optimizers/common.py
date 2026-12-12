"""Shared optimizer utilities and B300-optimized fused Triton kernels for Shampoo, OKLS, and K-FAC."""

from __future__ import annotations

import contextlib
from dataclasses import dataclass, field
import math
import time
from typing import Any, Callable, Iterable, Iterator, Sequence

import torch
import torch.nn as nn

from second_opt.distributed import ShardingPlan
from second_opt.model import MatrixParamSpec, ParameterPartition
from second_opt.optimizers.it_cancels import no_tf32
from second_opt.train import TIMING_KEYS, HybridOptimizer, _load_state_dict_preserving_groups

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:  # pragma: no cover
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False

try:
    from triton.tools.tensor_descriptor import TensorDescriptor as _TritonTensorDescriptor

    _HAS_HOST_TMA = True
except Exception:  # pragma: no cover
    _TritonTensorDescriptor = None  # type: ignore[assignment]
    _HAS_HOST_TMA = False


def _supports_host_tma(device: torch.device | None) -> bool:
    """Return True when Blackwell/Hopper (`sm >= 90`) 2D Host TMA (`TensorDescriptor`) is available."""
    if not (_HAS_TRITON and _HAS_HOST_TMA and device is not None and device.type == "cuda"):
        return False
    major, _minor = torch.cuda.get_device_capability(device)
    return major >= 9


# =============================================================================
# StepTimingRecorder (Event-Pooled, Stream-Local Sync, Deferred Resolution)
# =============================================================================


class DeferredTimingDict(dict):
    """Dict subclass that lazily resolves recorded CUDA timing events on first value read.

    Checking `isinstance(d, dict)`, `len(d)`, `k in d`, `iter(d)`, or `d.keys()` does NOT
    trigger CUDA synchronization, so `HybridOptimizer.step_async()` can immediately launch
    `sync_parameters_async()` and `aux_opt.step()` with zero mid-step host barrier.

    The first read of any value (`d[k]`, `d.get(k)`, `d.values()`, `d.items()`, `d == x`,
    `d.copy()`, `repr(d)`, or explicit `d.resolve()`) synchronizes only the stream's last
    recorded CUDA event, populates elapsed milliseconds in-place, recycles events back into
    the recorder's pool, and runs any optional `on_resolve` hook.
    """

    def __init__(
        self,
        initial: dict[str, float],
        *,
        intervals: dict[str, list[tuple[torch.cuda.Event, torch.cuda.Event]]],
        accum_ms: dict[str, float],
        last_event: torch.cuda.Event | None,
        event_pool: list[torch.cuda.Event],
        on_resolve: Any = None,
    ) -> None:
        super().__init__(initial)
        self._intervals = intervals
        self._accum_ms = accum_ms
        self._last_event = last_event
        self._event_pool = event_pool
        self._on_resolve = on_resolve
        self._resolved = False

    @property
    def is_resolved(self) -> bool:
        return self._resolved

    def is_ready(self) -> bool:
        if self._resolved:
            return True
        if self._last_event is None:
            return True
        return bool(self._last_event.query())

    def resolve(self) -> "DeferredTimingDict":
        if self._resolved:
            return self
        self._resolved = True
        if self._intervals:
            if self._last_event is not None:
                self._last_event.synchronize()
            else:
                torch.cuda.synchronize()
            for k, v in self._accum_ms.items():
                super().__setitem__(k, super().get(k, 0.0) + float(v))
            for k, pairs in self._intervals.items():
                total = super().get(k, 0.0)
                for s_ev, e_ev in pairs:
                    total += float(s_ev.elapsed_time(e_ev))
                    self._event_pool.append(s_ev)
                    self._event_pool.append(e_ev)
                super().__setitem__(k, total)
            self._intervals.clear()
        else:
            for k, v in self._accum_ms.items():
                super().__setitem__(k, super().get(k, 0.0) + float(v))
        self._accum_ms.clear()
        self._last_event = None
        cb = self._on_resolve
        self._on_resolve = None
        if cb is not None:
            cb(self)
        return self

    def __getitem__(self, key: str) -> float:
        if not self._resolved:
            self.resolve()
        return super().__getitem__(key)

    def get(self, key: str, default: Any = None) -> Any:
        if not self._resolved:
            self.resolve()
        return super().get(key, default)

    def values(self) -> Any:
        if not self._resolved:
            self.resolve()
        return super().values()

    def items(self) -> Any:
        if not self._resolved:
            self.resolve()
        return super().items()

    def copy(self) -> dict[str, float]:
        if not self._resolved:
            self.resolve()
        return dict(super().items())

    def __eq__(self, other: object) -> bool:
        if not self._resolved:
            self.resolve()
        if isinstance(other, DeferredTimingDict) and not other._resolved:
            other.resolve()
        return super().__eq__(other)

    def __ne__(self, other: object) -> bool:
        return not self.__eq__(other)

    def __repr__(self) -> str:
        if not self._resolved:
            self.resolve()
        return super().__repr__()

    def __str__(self) -> str:
        if not self._resolved:
            self.resolve()
        return super().__str__()


class StepTimingRecorder:
    """Granular per-step CUDA-event / CPU-perf_counter phase timer.

    Optimizations:
      - Zero mid-step `torch.cuda.synchronize()` barriers: `start()` and `stop()` only
        enqueue CUDA events asynchronously on the current stream.
      - Internal CUDA event pool: reusing one persistent `StepTimingRecorder` across steps
        via `reset()` allocates zero CUDA events in steady state.
      - Stream-local synchronization: `collect(sync=True)` synchronizes ONLY the last
        recorded end event (`last_ev.synchronize()`) rather than device-wide
        `torch.cuda.synchronize()`, preserving overlap with async H2D prefetch or comm streams.
      - Deferred / disabled modes: pass `enabled=False` (`profile_timings=False`) for zero
        overhead and zero syncs, or `collect(..., sync=False)` + `resolve_deferred()` for
        completely non-blocking launch pipelines.

    IMPORTANT for HybridOptimizer integration (`second_opt.train.HybridOptimizer.step`):
      - Matrix optimizers should record ONLY their own phases (typically
        `{"stats_ms", "decomp_ms", "apply_ms"}`, plus `"sync_ms"` only if
        `handles_own_sync=True`).
      - Do NOT include `"aux_ms"` in the dict returned by `matrix_opt.step()`,
        because `HybridOptimizer.step()` treats `"aux_ms" in ret` as a signal that
        auxiliary parameters were already stepped internally!
    """

    def __init__(
        self,
        use_cuda: bool | None = None,
        enabled: bool = True,
        *,
        sync_on_collect: bool = True,
    ) -> None:
        self.enabled = bool(enabled)
        self.use_cuda = (
            torch.cuda.is_available() if use_cuda is None else bool(use_cuda)
        ) and self.enabled
        self.sync_on_collect = bool(sync_on_collect)
        self._cuda_intervals: dict[str, list[tuple[torch.cuda.Event, torch.cuda.Event]]] = {}
        self._active_cuda: dict[str, torch.cuda.Event] = {}
        self._active_cpu: dict[str, float] = {}
        self._accum_ms: dict[str, float] = {}
        self._event_pool: list[torch.cuda.Event] = []
        self._last_end_event: torch.cuda.Event | None = None
        self._pending_lazy: list[DeferredTimingDict] = []
        self._deferred: list[
            tuple[
                dict[str, list[tuple[torch.cuda.Event, torch.cuda.Event]]],
                dict[str, float],
                torch.cuda.Event | None,
                tuple[str, ...] | None,
                bool,
            ]
        ] = []

    def _acquire_event(self) -> torch.cuda.Event:
        if self._event_pool:
            return self._event_pool.pop()
        return torch.cuda.Event(enable_timing=True)

    def _release_intervals(
        self,
        intervals: dict[str, list[tuple[torch.cuda.Event, torch.cuda.Event]]],
    ) -> None:
        for pairs in intervals.values():
            for s_ev, e_ev in pairs:
                self._event_pool.append(s_ev)
                self._event_pool.append(e_ev)
        intervals.clear()

    @property
    def last_end_event(self) -> torch.cuda.Event | None:
        return self._last_end_event

    @property
    def has_deferred(self) -> bool:
        return bool(self._deferred)

    def configure(self, *, use_cuda: bool | None = None, enabled: bool | None = None) -> None:
        if enabled is not None:
            self.enabled = bool(enabled)
        if use_cuda is not None:
            self.use_cuda = bool(use_cuda) and self.enabled
        else:
            self.use_cuda = self.use_cuda and self.enabled

    def _reap_ready_lazy(self, *, max_pending: int = 4) -> None:
        """Non-blockingly recycle CUDA events from completed lazy dicts; bound backlog."""
        if not self._pending_lazy:
            return
        still_pending: list[DeferredTimingDict] = []
        for d in self._pending_lazy:
            if d.is_resolved:
                continue
            if d.is_ready():
                d.resolve()
            else:
                still_pending.append(d)
        while len(still_pending) >= max_pending:
            oldest = still_pending.pop(0)
            oldest.resolve()
        self._pending_lazy = still_pending

    def reset(self) -> None:
        self._reap_ready_lazy()
        if self._cuda_intervals:
            self._release_intervals(self._cuda_intervals)
        if self._active_cuda:
            self._event_pool.extend(self._active_cuda.values())
            self._active_cuda.clear()
        self._active_cpu.clear()
        self._accum_ms.clear()
        self._last_end_event = None

    def start(self, key: str) -> None:
        if not self.enabled:
            return
        if self.use_cuda:
            ev = self._acquire_event()
            ev.record()
            self._active_cuda[key] = ev
        else:
            self._active_cpu[key] = time.perf_counter()

    def stop(self, key: str) -> None:
        if not self.enabled:
            return
        if self.use_cuda:
            start_ev = self._active_cuda.pop(key, None)
            if start_ev is None:
                raise RuntimeError(
                    f"StepTimingRecorder.stop({key!r}) called without matching start()"
                )
            end_ev = self._acquire_event()
            end_ev.record()
            self._last_end_event = end_ev
            self._cuda_intervals.setdefault(key, []).append((start_ev, end_ev))
        else:
            t0 = self._active_cpu.pop(key, None)
            if t0 is None:
                raise RuntimeError(
                    f"StepTimingRecorder.stop({key!r}) called without matching start()"
                )
            self._accum_ms[key] = self._accum_ms.get(key, 0.0) + (time.perf_counter() - t0) * 1000.0

    def add_ms(self, key: str, elapsed_ms: float) -> None:
        """Directly add externally measured milliseconds (e.g., from K-FAC hooks)."""
        if not self.enabled:
            return
        self._accum_ms[key] = self._accum_ms.get(key, 0.0) + float(elapsed_ms)

    def add_cuda_intervals(
        self,
        key: str,
        pairs: list[tuple[torch.cuda.Event, torch.cuda.Event]],
    ) -> None:
        """Attach externally recorded `(start_ev, end_ev)` CUDA event pairs to `key`."""
        if not self.enabled or not self.use_cuda or not pairs:
            return
        self._cuda_intervals.setdefault(key, []).extend(pairs)
        if self._last_end_event is None:
            self._last_end_event = pairs[-1][1]

    @contextlib.contextmanager
    def record(self, key: str) -> Iterator[None]:
        if not self.enabled:
            yield
            return
        self.start(key)
        try:
            yield
        finally:
            self.stop(key)

    def _init_output_dict(
        self,
        keys: tuple[str, ...] | None,
        include_all_keys: bool,
    ) -> dict[str, float]:
        out: dict[str, float] = {}
        if keys is not None:
            for k in keys:
                out[k] = 0.0
        elif include_all_keys:
            for k in TIMING_KEYS:
                out[k] = 0.0
        return out

    def collect(
        self,
        keys: tuple[str, ...] | None = None,
        *,
        include_all_keys: bool = False,
        sync: bool | None = None,
        lazy: bool = False,
        on_resolve: Any = None,
    ) -> dict[str, float]:
        """Resolve accumulated milliseconds per key.

        When `lazy=True` and CUDA intervals exist, returns a `DeferredTimingDict` without
        synchronizing CUDA; the first read of any value resolves the timings via a single
        stream-local `last_ev.synchronize()` and recycles events back to the pool.
        When `sync=True` (default, `lazy=False`), synchronizes immediately (stream-local).
        When `sync=False`, appends to `self._deferred` for manual `resolve_deferred()`.
        """
        out = self._init_output_dict(keys, include_all_keys)
        if not self.enabled:
            if on_resolve is not None:
                on_resolve(out)
            return out

        if lazy and self.use_cuda and self._cuda_intervals:
            for k in self._accum_ms:
                out.setdefault(k, 0.0)
            for k in self._cuda_intervals:
                out.setdefault(k, 0.0)
            lazy_dict = DeferredTimingDict(
                out,
                intervals=dict(self._cuda_intervals),
                accum_ms=dict(self._accum_ms),
                last_event=self._last_end_event,
                event_pool=self._event_pool,
                on_resolve=on_resolve,
            )
            self._cuda_intervals.clear()
            self._accum_ms.clear()
            self._last_end_event = None
            self._pending_lazy.append(lazy_dict)
            return lazy_dict

        do_sync = self.sync_on_collect if sync is None else bool(sync)

        if self.use_cuda and self._cuda_intervals and not do_sync:
            self._deferred.append(
                (
                    dict(self._cuda_intervals),
                    dict(self._accum_ms),
                    self._last_end_event,
                    keys,
                    include_all_keys,
                )
            )
            self._cuda_intervals.clear()
            self._accum_ms.clear()
            self._last_end_event = None
            return out

        for k, v in self._accum_ms.items():
            out[k] = out.get(k, 0.0) + float(v)

        if self.use_cuda and self._cuda_intervals:
            last_ev = self._last_end_event
            if last_ev is not None:
                last_ev.synchronize()
            else:
                torch.cuda.synchronize()
            for k, pairs in self._cuda_intervals.items():
                total = out.get(k, 0.0)
                for s_ev, e_ev in pairs:
                    total += float(s_ev.elapsed_time(e_ev))
                out[k] = total
            self._release_intervals(self._cuda_intervals)
            self._last_end_event = None

        self._accum_ms.clear()
        if on_resolve is not None:
            on_resolve(out)
        return out

    def resolve_deferred(self, *, sync: bool = True) -> list[dict[str, float]]:
        """Resolve all deferred timing batches (optionally skipping incomplete ones if sync=False)."""
        if not self._deferred:
            return []
        resolved: list[dict[str, float]] = []
        remaining = []
        for intervals, accum_ms, last_ev, keys, include_all_keys in self._deferred:
            if last_ev is not None:
                if sync:
                    last_ev.synchronize()
                elif not last_ev.query():
                    remaining.append((intervals, accum_ms, last_ev, keys, include_all_keys))
                    continue
            out = self._init_output_dict(keys, include_all_keys)
            for k, v in accum_ms.items():
                out[k] = out.get(k, 0.0) + float(v)
            for k, pairs in intervals.items():
                total = out.get(k, 0.0)
                for s_ev, e_ev in pairs:
                    total += float(s_ev.elapsed_time(e_ev))
                out[k] = total
            self._release_intervals(intervals)
            resolved.append(out)
        self._deferred = remaining
        return resolved

    # Alias for callers expecting finish()
    finish = collect


# =============================================================================
# Shared Optimizer Wiring, Generic Model Partitioning & Exact Matrix Power
# =============================================================================

_DEFAULT_EXCLUDE_SEGMENTS: frozenset[str] = frozenset(
    {
        "tok_emb",
        "token_emb",
        "embed",
        "embeds",
        "embedding",
        "embeddings",
        "patch_embed",
        "patch_proj",
        "stem",
        "conv_stem",
        "prompt_stem",
        "prompt_encoder",
        "mask_prompt",
        "lm_head",
        "head",
        "cls_head",
        "seg_head",
        "mask_head",
        "iou_head",
        "pred_head",
        "out_head",
        "output_head",
        "final_head",
        "decoder_head",
        "classifier",
        "obj_ptr",
        "pos_embed",
        "cls_token",
        "mask_token",
        "mask_tokens",
        "query_embed",
        "level_embed",
        "time_embed",
        # HyenaND / implicit long-conv kernel generator & FiLM internals (~2% of block params;
        # NEVER send SIREN/FiLM matrices to Muon/NorMuon/OKLS/Shampoo/K-FAC!)
        "kernel_gen",
        "siren",
        "implicit_filter",
        "film_mlp",
        "film_generator",
        "ckconv",
    }
)

_GDN2_NO_WD_SEGMENTS: frozenset[str] = frozenset(
    {
        "gate_up",
        "gate_down",
        "salience_proj",
        "vis_proj",
        "tau_proj",
        "theta_proj",
        "mimo_proj",
        "mimo_mix_proj",
        "mimo_v_scale",
    }
)

_DEFAULT_NO_WD_SEGMENTS: frozenset[str] = frozenset(
    {
        "a_log",
        "dt_bias",
        "d_param",
        "d_skip",
        "pos_embed",
        "cls_token",
        "mask_token",
        "mask_tokens",
        "query_embed",
        "level_embed",
        "time_embed",
        "gamma",
        "layer_scale",
        "ls1",
        "ls2",
        "ls_mix",
        "ls_mlp",
        "conv1d",
        "dwconv",
        "depthwise_conv",
        # HyenaND no-WD internals (docs/nvidia_mixer_spec.md Section 6)
        "short_conv",
        "shortcut",
        "omega_0_scale",
        "std_param",
        "in_norm_w",
        "out_norm_w",
        "grn",
        "register_pooling",
        "register_tokens",
        "registers",
        "pos_linear",
        "hidden_linears",
        "positional_embedding",
        # GDN2 / GDN2-M3 dynamic gate & temporal RoPE/MIMO projections (#620 / #624)
        *_GDN2_NO_WD_SEGMENTS,
        # Gen 9 CausalObjDistQ8 zero-init residual gates & learnable query bank (#804)
        "gate_fg",
        "gate_bg",
        "base_queries",
    }
)


def is_flat_contiguous(tensor: torch.Tensor) -> bool:
    """Return True if `tensor` has a zero-copy contiguous 1D flat buffer (NCHW, NHWC, or NDHWC)."""
    if tensor.is_contiguous():
        return True
    if tensor.ndim == 4 and tensor.is_contiguous(memory_format=torch.channels_last):
        return True
    if tensor.ndim == 5 and tensor.is_contiguous(memory_format=torch.channels_last_3d):
        return True
    return False


def same_flat_layout(p: torch.Tensor, g: torch.Tensor) -> bool:
    """Return True iff `p` and `g` share identical flat physical element order (zero-copy pointer safe)."""
    if p.ndim != g.ndim:
        return False
    if p.is_contiguous() and g.is_contiguous():
        return True
    if (
        p.ndim == 4
        and p.is_contiguous(memory_format=torch.channels_last)
        and g.is_contiguous(memory_format=torch.channels_last)
    ):
        return True
    if (
        p.ndim == 5
        and p.is_contiguous(memory_format=torch.channels_last_3d)
        and g.is_contiguous(memory_format=torch.channels_last_3d)
    ):
        return True
    return False


def matrix_shape_2d(
    tensor: torch.Tensor,
    *,
    allow_conv2d: bool = True,
    allow_conv3d: bool = True,
) -> tuple[int, int]:
    """Return canonical 2D matrix shape `(m, n)` for 2D weights (or 4D/5D Conv weights)."""
    if tensor.ndim == 2:
        return int(tensor.shape[0]), int(tensor.shape[1])
    if allow_conv2d and tensor.ndim == 4:
        return int(tensor.shape[0]), int(tensor.shape[1] * tensor.shape[2] * tensor.shape[3])
    if allow_conv3d and tensor.ndim == 5:
        return int(tensor.shape[0]), int(
            tensor.shape[1] * tensor.shape[2] * tensor.shape[3] * tensor.shape[4]
        )
    raise ValueError(
        f"Expected 2D matrix parameter"
        f"{' (or 4D/5D Conv weight)' if (allow_conv2d or allow_conv3d) else ''}, "
        f"got shape {tuple(tensor.shape)}"
    )


def param_as_2d(
    tensor: torch.Tensor,
    *,
    allow_conv2d: bool = True,
    allow_conv3d: bool = True,
    ref: torch.Tensor | None = None,
) -> torch.Tensor:
    """Return a 2D view `(m, n)` of a 2D weight or 4D/5D Conv weight (zero-copy for contiguous & channels_last).

    When `ref` is supplied (e.g. viewing a gradient `g` for parameter `p`), aligns the flattened
    column order strictly to `ref`'s layout so NCHW/NHWC mismatches never silently scramble columns.
    """
    if tensor.ndim == 2:
        return tensor
    if allow_conv2d and tensor.ndim == 4:
        c_out = int(tensor.shape[0])
        if ref is not None:
            if ref.is_contiguous():
                return tensor.view(c_out, -1) if tensor.is_contiguous() else tensor.reshape(c_out, -1)
            if ref.is_contiguous(memory_format=torch.channels_last):
                perm = tensor.permute(0, 2, 3, 1)
                return perm.view(c_out, -1) if perm.is_contiguous() else perm.reshape(c_out, -1)
        if tensor.is_contiguous():
            return tensor.view(c_out, -1)
        if tensor.is_contiguous(memory_format=torch.channels_last):
            return tensor.permute(0, 2, 3, 1).view(c_out, -1)
        return tensor.reshape(c_out, -1)
    if allow_conv3d and tensor.ndim == 5:
        c_out = int(tensor.shape[0])
        if ref is not None:
            if ref.is_contiguous():
                return tensor.view(c_out, -1) if tensor.is_contiguous() else tensor.reshape(c_out, -1)
            if ref.is_contiguous(memory_format=torch.channels_last_3d):
                perm = tensor.permute(0, 2, 3, 4, 1)
                return perm.view(c_out, -1) if perm.is_contiguous() else perm.reshape(c_out, -1)
        if tensor.is_contiguous():
            return tensor.view(c_out, -1)
        if tensor.is_contiguous(memory_format=torch.channels_last_3d):
            return tensor.permute(0, 2, 3, 4, 1).view(c_out, -1)
        return tensor.reshape(c_out, -1)
    raise ValueError(
        f"Expected 2D matrix parameter"
        f"{' (or 4D/5D Conv weight)' if (allow_conv2d or allow_conv3d) else ''}, "
        f"got shape {tuple(tensor.shape)}"
    )


def _unwrap_generic_module(model: nn.Module) -> nn.Module:
    """Unwrap DDP / torch.compile wrappers on any arbitrary `nn.Module`."""
    cur: nn.Module = model
    while hasattr(cur, "module") or hasattr(cur, "_orig_mod"):
        nxt = getattr(cur, "module", None)
        if isinstance(nxt, nn.Module) and nxt is not cur:
            cur = nxt
            continue
        nxt = getattr(cur, "_orig_mod", None)
        if isinstance(nxt, nn.Module) and nxt is not cur:
            cur = nxt
            continue
        break
    return cur


def _is_norm_module(mod: nn.Module) -> bool:
    if isinstance(
        mod,
        (
            nn.LayerNorm,
            nn.GroupNorm,
            nn.BatchNorm1d,
            nn.BatchNorm2d,
            nn.BatchNorm3d,
            nn.SyncBatchNorm,
            nn.InstanceNorm1d,
            nn.InstanceNorm2d,
            nn.InstanceNorm3d,
        ),
    ):
        return True
    rms_cls = getattr(nn, "RMSNorm", None)
    if rms_cls is not None and isinstance(mod, rms_cls):
        return True
    cls_name = type(mod).__name__.lower()
    return cls_name.endswith("norm") or cls_name.endswith("rmsnorm")


def _extract_block_key(param_name: str) -> str | None:
    """Extract canonical numeric block prefix (e.g. 'blocks.3' or 'stages.1.blocks.2') if present."""
    parts = param_name.split(".")
    last_digit_idx = -1
    for idx, seg in enumerate(parts):
        if seg.isdigit():
            last_digit_idx = idx
    if last_digit_idx >= 0:
        return ".".join(parts[: last_digit_idx + 1])
    return None


def _matches_excluded_path(
    param_name: str,
    exclude_segments: frozenset[str],
    extra_substrings: tuple[str, ...],
) -> bool:
    parts = [p.lower() for p in param_name.split(".") if p != "_orig_mod"]
    for seg in parts:
        if seg in exclude_segments:
            return True
        if seg.endswith("_head") or seg.endswith("_embed") or seg.endswith("_stem"):
            return True
    low = param_name.lower()
    for pat in extra_substrings:
        if pat and pat.lower() in low:
            return True
    return False


def _matches_no_wd_name(param_name: str) -> bool:
    parts = [p.lower() for p in param_name.split(".") if p != "_orig_mod"]
    if not parts:
        return False
    leaf = parts[-1]
    if leaf == "bias":
        return True
    if leaf in ("a_log", "dt_bias", "d_param", "d_skip", "d"):
        return True
    for seg in parts:
        if seg in _DEFAULT_NO_WD_SEGMENTS:
            return True
    return False


def partition_generic_model(
    model: nn.Module,
    *,
    include_conv2d: bool = False,
    min_matrix_dim: int = 16,
    exclude_name_patterns: tuple[str, ...] = (),
    trainable_only: bool = True,
) -> ParameterPartition:
    """Model-agnostic parameter partitioner for Vision, VOS, and Mixer+FA hybrid models.

    Cleanly separates arbitrary `nn.Module` parameters into a `ParameterPartition` compatible
    with `build_sharding_plan`, `HybridOptimizer`, and all registered optimizers (`adamw`,
    `muon`, `normuon`, `okls_fast`, `okls_cans`, `okls_eigh`, `shampoo_fast`, `kfac_fast`):
      - `matrix_params`: 2D `nn.Linear` weights (and optionally non-depthwise 4D `nn.Conv2d`
        weights flattened as `(C_out, C_in*kH*kW)` when `include_conv2d=True`) inside backbone,
        attention, mixer, FPN, and decoder blocks with `min(m, n) >= min_matrix_dim`.
      - `embedding_params`: `nn.Embedding`, patch stems, excluded output/mask heads, and
        non-matrix multi-dimensional conv weights (routed to aux AdamW with `embed_weight_decay`).
      - `norm_params`: 0D/1D params, biases, norm layers (`RMSNorm`/`LayerNorm`/`GroupNorm`/
        `BatchNorm`), depthwise/1D convs, positional/query tokens, and SSM/Mixer decay/skip
        parameters (`A_log`, `D`, `dt_bias`) (routed to aux AdamW with strict `weight_decay=0.0`).

    Guarantees an exact, duplicate-free partition covering 100% of selected model parameters.
    Works cleanly on DDP-wrapped and `torch.compile`-wrapped models.
    """
    raw_model = _unwrap_generic_module(model)

    # Map each parameter id to its owning leaf module (resolving _orig_mod transparently).
    param_to_module: dict[int, tuple[str, nn.Module]] = {}
    for mod_name, mod in raw_model.named_modules():
        orig_mod = getattr(mod, "_orig_mod", mod)
        for p_local_name, p in orig_mod.named_parameters(recurse=False):
            pid = id(p)
            if pid not in param_to_module:
                param_to_module[pid] = (p_local_name, orig_mod)

    matrix_params: list[MatrixParamSpec] = []
    embedding_params: list[tuple[str, nn.Parameter]] = []
    norm_params: list[tuple[str, nn.Parameter]] = []
    seen_ids: set[int] = set()
    block_key_to_idx: dict[str, int] = {}
    unindexed_counter = 0

    # Pre-scan block keys so layer indices are contiguous 0..L-1 before unindexed layers.
    named_list: list[tuple[str, nn.Parameter]] = []
    for raw_name, p in raw_model.named_parameters():
        if trainable_only and not p.requires_grad:
            continue
        pid = id(p)
        if pid in seen_ids:
            continue
        seen_ids.add(pid)
        clean_name = ".".join(seg for seg in raw_name.split(".") if seg != "_orig_mod")
        named_list.append((clean_name, p))
        bkey = _extract_block_key(clean_name)
        if bkey is not None and bkey not in block_key_to_idx:
            block_key_to_idx[bkey] = len(block_key_to_idx)

    next_unindexed_layer = len(block_key_to_idx)
    claimed_ids: set[int] = set()

    for name, p in named_list:
        pid = id(p)
        claimed_ids.add(pid)
        local_name, owner_mod = param_to_module.get(pid, (name.split(".")[-1], raw_model))

        # 1. Biases, 0D/1D tensors, norm modules, SSM/HyenaND no-WD params & depthwise/1D convs
        is_bias = local_name == "bias" or name.endswith(".bias")
        is_depthwise_conv = isinstance(owner_mod, (nn.Conv2d, nn.Conv3d)) and owner_mod.groups > 1
        has_no_wd_tag = bool(getattr(p, "_no_weight_decay", False))
        has_custom_aux_tag = (
            getattr(p, "_weight_decay", None) is not None
            or getattr(p, "_lr_scale", None) is not None
        )
        if (
            is_bias
            or p.ndim <= 1
            or _is_norm_module(owner_mod)
            or isinstance(owner_mod, nn.Conv1d)
            or is_depthwise_conv
            or has_no_wd_tag
            or _matches_no_wd_name(name)
        ):
            norm_params.append((name, p))
            continue

        # 2. Embeddings, custom-tagged aux params (e.g. HyenaND FiLM), & excluded stems/heads
        if (
            isinstance(owner_mod, nn.Embedding)
            or has_custom_aux_tag
            or _matches_excluded_path(name, _DEFAULT_EXCLUDE_SEGMENTS, exclude_name_patterns)
        ):
            embedding_params.append((name, p))
            continue

        # 3. 2D Linear weights (and non-excluded raw 2D weights) -> matrix_params
        is_linear_w = isinstance(owner_mod, nn.Linear) and p.ndim == 2
        is_conv2d_w = (
            include_conv2d
            and isinstance(owner_mod, nn.Conv2d)
            and owner_mod.groups == 1
            and p.ndim == 4
        )
        is_raw_2d_w = (not isinstance(owner_mod, (nn.Conv1d, nn.Conv2d, nn.Conv3d))) and p.ndim == 2

        if is_linear_w or is_conv2d_w or is_raw_2d_w:
            m, n = matrix_shape_2d(p, allow_conv2d=include_conv2d)
            if min(m, n) >= int(min_matrix_dim):
                bkey = _extract_block_key(name)
                if bkey is not None:
                    layer_idx = block_key_to_idx[bkey]
                else:
                    layer_idx = next_unindexed_layer + unindexed_counter
                    unindexed_counter += 1
                parts = name.split(".")
                role = parts[-2] if len(parts) >= 2 else parts[-1]
                mod_ref = owner_mod if isinstance(owner_mod, nn.Linear) else None
                matrix_params.append(
                    MatrixParamSpec(
                        name=name,
                        param=p,
                        layer_idx=layer_idx,
                        role=role,
                        module=mod_ref,
                    )
                )
                continue

        # 4. Remaining multi-dim params (e.g., Conv2d when include_conv2d=False, Conv3d, tiny heads)
        embedding_params.append((name, p))

    expected_ids = {
        id(p) for p in raw_model.parameters() if (not trainable_only or p.requires_grad)
    }
    if claimed_ids != expected_ids:
        raise AssertionError(
            f"partition_generic_model coverage mismatch: "
            f"missing={len(expected_ids - claimed_ids)}, extra={len(claimed_ids - expected_ids)}"
        )

    return ParameterPartition(
        matrix_params=matrix_params,
        embedding_params=embedding_params,
        norm_params=norm_params,
    )


def select_owned_specs(
    partition: ParameterPartition,
    sharding: ShardingPlan | None,
    shard_optimizer: bool,
) -> list[MatrixParamSpec]:
    """Return this rank's owned 2D MatrixParamSpecs when sharded, else all matrix_params."""
    if shard_optimizer and sharding is not None:
        return list(sharding.owned_specs)
    return list(partition.matrix_params)


def _is_gdn2_no_wd_name(param_name: str) -> bool:
    """Return True if any path segment matches a GDN2 / GDN2-M3 / Gen 9 no-WD gate or query bank."""
    for seg in param_name.split("."):
        low = seg.lower()
        if low != "_orig_mod" and (
            low in _GDN2_NO_WD_SEGMENTS or low in ("gate_fg", "gate_bg", "base_queries")
        ):
            return True
    return False


def build_aux_param_groups(
    partition: ParameterPartition,
    *,
    lr: float,
    embed_weight_decay: float = 0.0,
    router_lr: float | None = None,
    expert_wd: float | None = None,
    expert_lr: float | None = None,
) -> list[dict[str, Any]]:
    """Build auxiliary AdamW param groups, honoring optional per-parameter tags.

    Supports HyenaND / Vision / GDN2-M3 / Gen 12 GMoE parameter annotations (`_lr_scale`,
    `_weight_decay`, `_no_weight_decay`, `_router_param`, `_gmoe_expert_param`, `_eps`,
    `_cautious`, `_cautious_wd`, plus name-based GDN2/M3 gate protection) without modifying
    `ParameterPartition`. For untagged models, returns the exact 2 groups from
    `partition.aux_param_groups(...)` unchanged.
    """
    raw_groups = partition.aux_param_groups(lr=lr, embed_weight_decay=embed_weight_decay)
    gdn2_no_wd_ids: set[int] = {
        id(p)
        for name, p in (*partition.embedding_params, *partition.norm_params)
        if _is_gdn2_no_wd_name(name)
    }
    has_any_tag = any(
        getattr(p, "_lr_scale", None) is not None
        or getattr(p, "_weight_decay", None) is not None
        or bool(getattr(p, "_router_param", False))
        or bool(getattr(p, "_gmoe_router_param", False))
        or bool(getattr(p, "_gmoe_expert_param", False))
        or getattr(p, "_eps", None) is not None
        or getattr(p, "_cautious", None) is not None
        or getattr(p, "_cautious_wd", None) is not None
        or (
            (bool(getattr(p, "_no_weight_decay", False)) or (id(p) in gdn2_no_wd_ids))
            and float(g.get("weight_decay", 0.0)) != 0.0
        )
        for g in raw_groups
        for p in g["params"]
    )
    if not has_any_tag:
        return raw_groups

    # Group auxiliary params deterministically by (tag, eff_lr, eff_wd, eff_eps, eff_caut, eff_cwd)
    BucketKey = tuple[str, float, float, float | None, bool | None, bool | None]
    buckets: dict[BucketKey, list[nn.Parameter]] = {}
    bucket_order: list[BucketKey] = []
    for g in raw_groups:
        base_lr = float(g["lr"])
        base_wd = float(g["weight_decay"])
        base_name = str(g.get("group_name", "aux"))
        for p in g["params"]:
            is_router = bool(getattr(p, "_router_param", False)) or bool(
                getattr(p, "_gmoe_router_param", False)
            )
            is_expert = bool(getattr(p, "_gmoe_expert_param", False))
            if is_router:
                tag = "aux_router"
                eff_lr = float(2.0e-3 if router_lr is None else router_lr)
                eff_wd = 0.0
                eff_eps: float | None = float(getattr(p, "_eps", 1e-16))
                eff_caut: bool | None = bool(getattr(p, "_cautious", False))
                eff_cwd: bool | None = bool(getattr(p, "_cautious_wd", False))
            elif is_expert:
                tag = "aux_experts"
                eff_lr = float(base_lr if expert_lr is None else expert_lr)
                eff_wd = float(base_wd if expert_wd is None else expert_wd)
                p_eps = getattr(p, "_eps", None)
                eff_eps = None if p_eps is None else float(p_eps)
                eff_caut = bool(getattr(p, "_cautious", True))
                eff_cwd = bool(getattr(p, "_cautious_wd", True))
            else:
                lr_scale = getattr(p, "_lr_scale", None)
                eff_lr = base_lr * float(lr_scale) if lr_scale is not None else base_lr
                if bool(getattr(p, "_no_weight_decay", False)) or (id(p) in gdn2_no_wd_ids):
                    eff_wd = 0.0
                else:
                    p_wd = getattr(p, "_weight_decay", None)
                    eff_wd = float(p_wd) if p_wd is not None else base_wd
                if lr_scale is not None:
                    tag = "aux_lr_scaled"
                elif eff_wd == 0.0:
                    tag = "aux_norms"
                elif getattr(p, "_weight_decay", None) is not None:
                    tag = "aux_custom_wd"
                else:
                    tag = base_name
                p_eps = getattr(p, "_eps", None)
                eff_eps = None if p_eps is None else float(p_eps)
                p_caut = getattr(p, "_cautious", None)
                eff_caut = None if p_caut is None else bool(p_caut)
                p_cwd = getattr(p, "_cautious_wd", None)
                eff_cwd = None if p_cwd is None else bool(p_cwd)
            key: BucketKey = (tag, eff_lr, eff_wd, eff_eps, eff_caut, eff_cwd)
            if key not in buckets:
                buckets[key] = []
                bucket_order.append(key)
            buckets[key].append(p)

    out_groups: list[dict[str, Any]] = []
    for key in bucket_order:
        tag, eff_lr, eff_wd, eff_eps, eff_caut, eff_cwd = key
        grp: dict[str, Any] = {
            "params": buckets[key],
            "lr": eff_lr,
            "base_lr": eff_lr,
            "weight_decay": eff_wd,
            "group_name": tag,
            "is_aux": True,
        }
        if eff_eps is not None:
            grp["eps"] = float(eff_eps)
        if eff_caut is not None:
            grp["cautious"] = bool(eff_caut)
        if eff_cwd is not None:
            grp["cautious_wd"] = bool(eff_cwd)
        out_groups.append(grp)
    return out_groups


_AUX_CONV_NORMUON_EXCLUDE_SEGMENTS: frozenset[str] = frozenset(
    {
        "patch_embed",
        "rgb_proj",
        "prompt_proj",
        "kernel_gen",
        "siren",
        "implicit_filter",
        "film_mlp",
        "film_generator",
        "ckconv",
        "out_linear",
        "pos_linear",
        "hidden_linears",
        "mask_head",
        "aux_head",
        "aux_heads",
        "occ_head",
        "iou_head",
        "seg_head",
        "lm_head",
        "cls_head",
        "tok_emb",
        "token_emb",
        "embed",
        "embeds",
        "embedding",
        "embeddings",
        "convex_up",
        "weight_net",
        "dwconv",
        "depthwise_conv",
        "short_conv",
        "conv1d",
        "dw_pool",
        "carry",
        # Gen 7 safe exclusions (Deformable Skip offsets, IterCorr/Unc heads, Yaad-ETTT fast-weight/inner gates, DeltaTok saliency, NSA gates)
        "offset_conv",
        "deform_offset",
        "unc_head",
        "pass1_mask_head",
        "coarse_head",
        "fast_w",
        "eta_proj",
        "delta_huber",
        "lambda_el",
        "saliency",
        "nsa_gate",
        # GDN2 / GDN2-M3 dynamic gates & temporal RoPE/MIMO projections (never promote to NorMuon)
        *_GDN2_NO_WD_SEGMENTS,
        # Gen 9 CausalObjDistQ8 zero-init residual gates & learnable query bank (#804)
        "gate_fg",
        "gate_bg",
        "base_queries",
    }
)


def _is_aux_conv_normuon_eligible(name: str, p: nn.Parameter) -> bool:
    """Return True iff an aux parameter is safe & high-ROI for 4D-Conv/FPN NorMuon promotion.

    Strictly excludes pixel-input stems (`C_in <= 3`, `patch_embed`), SIREN (`kernel_gen`),
    prediction heads (`mask_head`, `aux_heads`, `occ_head`, `convex_up.weight_net`),
    depthwise/1D convs (`C_in == 1`, `dwconv`, `short_conv`, `Conv1d`), and any custom-tagged
    (`_lr_scale`, `_weight_decay`, `_no_weight_decay`) parameters.
    """
    if p.ndim not in (2, 4):
        return False
    if (
        getattr(p, "_lr_scale", None) is not None
        or getattr(p, "_weight_decay", None) is not None
        or bool(getattr(p, "_no_weight_decay", False))
        or bool(getattr(p, "_no_muon", False))
        or bool(getattr(p, "_router_param", False))
        or bool(getattr(p, "_gmoe_router_param", False))
        or bool(getattr(p, "_gmoe_expert_param", False))
    ):
        return False
    parts = [seg.lower() for seg in name.split(".") if seg != "_orig_mod"]
    for seg in parts:
        if seg in _AUX_CONV_NORMUON_EXCLUDE_SEGMENTS:
            return False
        if seg.endswith(("_head", "_heads", "_embed", "_emb")):
            return False
        if seg.startswith(("fast_w", "saliency", "nsa_gate", "deform_offset")):
            return False
    if p.ndim == 4:
        c_out, c_in, kh, kw = (int(x) for x in p.shape)
        # Exclude RGB/prompt stems (C_in <= 3) AND depthwise convs (C_in == 1)
        if c_in <= 3:
            return False
        return min(c_out, c_in * kh * kw) >= 64
    m, n = int(p.shape[0]), int(p.shape[1])
    return min(m, n) >= 64


_AUX_CORR_LR_SCALE_TOKENS: tuple[str, ...] = (
    "corr_enc",
    "mid_to_corr",
    "adj_corr",
    "anchor_cv",
    "mf_bank",
    "cutie_drm",
    "drm_",
    "roi_refiner",
    "feedback_proj",
    "iter_fb",
    "iter_corr",
    "obj_dist_q8",
)


def _is_aux_corr_lr_scaled(name: str) -> bool:
    """Return True if an `aux_conv_normuon` parameter should receive `aux_corr_lr_scale` boost."""
    low = name.lower()
    return any(tok in low for tok in _AUX_CORR_LR_SCALE_TOKENS)


_POST_TRUNK_AUX_CONV_PREFIXES: tuple[str, ...] = (
    "mid_corr",
    "decoder.",
    "fpn.",
    "mask_head.",
    "refine.",
    "upsample",
)


def _is_post_trunk_aux_conv(name: str) -> bool:
    """True iff an `aux_conv_normuon` param is read ONLY at/after `blocks[0]` (mid_corr/decoder).

    Uses a strict conservative allowlist so any unknown module prefix defaults safely to
    Phase 1 (pre-trunk), eliminating any possibility of a read-before-write stream hazard.
    """
    low = name.lower()
    while low.startswith("_orig_mod."):
        low = low[len("_orig_mod.") :]
    return low.startswith(_POST_TRUNK_AUX_CONV_PREFIXES)


class _EventGuardedPinnedRing:
    """64-slot event-guarded pinned CPU -> GPU async H2D ring buffer (zero host/device race).

    Each slot records a CUDA event after its async H2D copy; before reusing slot `idx`
    64 steps later, we synchronize only if that event has not yet completed (zero stalls in
    steady state). Safe for both `float32` dynamic scalars and `int64` pointer tables.
    """

    def __init__(
        self,
        width: int,
        dtype: torch.dtype,
        device: torch.device,
        *,
        ring_size: int = 64,
    ) -> None:
        self.width = int(width)
        self.dtype = dtype
        dev = torch.device(device)
        if dev.type == "cuda" and dev.index is None and torch.cuda.is_available():
            dev = torch.device("cuda", torch.cuda.current_device())
        self.device = dev
        self.ring_size = int(ring_size)
        self._slot = 0
        self._events: list[torch.cuda.Event | None] = [None] * self.ring_size
        try:
            self._cpu_ring = torch.empty(
                (self.ring_size, self.width), dtype=dtype, pin_memory=(self.device.type == "cuda")
            )
        except RuntimeError:
            self._cpu_ring = torch.empty((self.ring_size, self.width), dtype=dtype)
        try:
            self._cpu_ring_np: Any = self._cpu_ring.numpy()
        except Exception:
            self._cpu_ring_np = None

    @torch.no_grad()
    def copy_to_device(self, values: Sequence[int | float], dst_dev: torch.Tensor) -> None:
        idx = self._slot % self.ring_size
        self._slot += 1
        prev_ev = self._events[idx]
        if prev_ev is not None and not prev_ev.query():
            prev_ev.synchronize()
        slot = self._cpu_ring[idx]
        if self._cpu_ring_np is not None:
            self._cpu_ring_np[idx] = values
        else:
            for i, v in enumerate(values):
                slot[i] = v
        is_pinned = self._cpu_ring.is_pinned()
        dst_dev.copy_(slot, non_blocking=is_pinned)
        if is_pinned and self.device.type == "cuda":
            ev = prev_ev if prev_ev is not None else torch.cuda.Event()
            ev.record()
            self._events[idx] = ev


def _safe_scale_tensor(g: torch.Tensor, clip_scale: torch.Tensor) -> torch.Tensor:
    """Multiply `g` by 0-D `clip_scale` with exact `0.0 * inf/nan -> 0.0` guard."""
    s = clip_scale.to(device=g.device, dtype=g.dtype)
    return torch.where(s == 0.0, torch.zeros_like(g), g * s)


def _is_packed_3d_expert(p: torch.Tensor, group: dict[str, Any] | None = None) -> bool:
    """Return True ONLY for packed 3D routed-expert weight tensors `[E_local, d_out, d_in]`."""
    if p.ndim != 3 or p.shape[0] <= 1:
        return False
    if bool(getattr(p, "_router_param", False)) or bool(getattr(p, "_gmoe_router_param", False)):
        return False
    if bool(getattr(p, "_gmoe_expert_param", False)):
        return True
    if group is not None and (group.get("group_name") == "aux_experts" or group.get("name") == "aux_experts"):
        return True
    return False


if _HAS_TRITON:

    @triton.jit
    def _cadamw_batched_pass1_kernel(
        Ptrs_ptr,  # (4, T) int64 table: row 0=P, 1=G, 2=M, 3=V
        Sizes_ptr,  # (T,) int64 tensor numels
        Cnt_ptr,  # (T,) float32 aligned counts (zero-initialized)
        ClipScale_ptr,  # (1,) float32 static clip scale (read iff HAS_CLIP_SCALE)
        n_tensors,
        beta1,
        beta2,
        inv_bc1,
        inv_bc2,
        eps,
        HAS_CLIP_SCALE: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        pid_b = tl.program_id(0).to(tl.int64)
        pid_t = tl.program_id(1).to(tl.int64)
        n_el = tl.load(Sizes_ptr + pid_t)
        start = pid_b * BLOCK
        offs = start + tl.arange(0, BLOCK)
        mask = offs < n_el

        g_ptr = tl.load(Ptrs_ptr + n_tensors + pid_t).to(tl.pointer_type(tl.float32))
        m_ptr = tl.load(Ptrs_ptr + 2 * n_tensors + pid_t).to(tl.pointer_type(tl.float32))
        v_ptr = tl.load(Ptrs_ptr + 3 * n_tensors + pid_t).to(tl.pointer_type(tl.float32))

        g = tl.load(g_ptr + offs, mask=mask, other=0.0)
        if HAS_CLIP_SCALE:
            cs = tl.load(ClipScale_ptr)
            g = tl.where(cs == 0.0, 0.0, g * cs)
        m = tl.load(m_ptr + offs, mask=mask, other=0.0)
        v = tl.load(v_ptr + offs, mask=mask, other=0.0)
        m_new = beta1 * m + (1.0 - beta1) * g
        v_new = beta2 * v + (1.0 - beta2) * (g * g)
        tl.store(m_ptr + offs, m_new, mask=mask)
        tl.store(v_ptr + offs, v_new, mask=mask)
        u = (m_new * inv_bc1) / (tl.sqrt(v_new * inv_bc2) + eps)
        aligned = tl.sum(tl.where(mask & ((u * g) > 0.0), 1.0, 0.0), axis=0)
        has_nz_g = (tl.sum(tl.where(mask & (g != 0.0), 1, 0), axis=0) > 0).to(tl.float32)
        tl.atomic_add(Cnt_ptr + 2 * pid_t, aligned, mask=start < n_el)
        tl.atomic_add(Cnt_ptr + 2 * pid_t + 1, has_nz_g, mask=(start < n_el) & (has_nz_g > 0.0))

    @triton.jit
    def _cadamw_batched_pass2_kernel(
        Ptrs_ptr,  # (4, T) int64 table: row 0=P, 1=G, 2=M, 3=V
        Sizes_ptr,  # (T,) int64 tensor numels
        Cnt_ptr,  # (2*T,) float32 interleaved [aligned_cnt, nz_g_blocks] from pass 1
        ClipScale_ptr,  # (1,) float32 static clip scale (read iff HAS_CLIP_SCALE)
        n_tensors,
        inv_bc1,
        inv_bc2,
        eps,
        lr,
        wd_factor,
        caut_cap,
        HAS_WD: tl.constexpr,
        CAUTIOUS_WD: tl.constexpr,
        HAS_CLIP_SCALE: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        pid_b = tl.program_id(0).to(tl.int64)
        pid_t = tl.program_id(1).to(tl.int64)
        n_el = tl.load(Sizes_ptr + pid_t)
        start = pid_b * BLOCK
        if start >= n_el:
            return
        offs = start + tl.arange(0, BLOCK)
        mask = offs < n_el

        cnt = tl.load(Cnt_ptr + 2 * pid_t)
        nz_g_cnt = tl.load(Cnt_ptr + 2 * pid_t + 1)
        phi_bar = cnt / n_el.to(tl.float32)
        scale = tl.minimum(1.0 / tl.maximum(phi_bar, 1e-3), caut_cap)

        p_ptr = tl.load(Ptrs_ptr + pid_t).to(tl.pointer_type(tl.float32))
        g_ptr = tl.load(Ptrs_ptr + n_tensors + pid_t).to(tl.pointer_type(tl.float32))
        m_ptr = tl.load(Ptrs_ptr + 2 * n_tensors + pid_t).to(tl.pointer_type(tl.float32))
        v_ptr = tl.load(Ptrs_ptr + 3 * n_tensors + pid_t).to(tl.pointer_type(tl.float32))

        p = tl.load(p_ptr + offs, mask=mask, other=0.0)
        g = tl.load(g_ptr + offs, mask=mask, other=0.0)
        if HAS_CLIP_SCALE:
            cs = tl.load(ClipScale_ptr)
            g = tl.where(cs == 0.0, 0.0, g * cs)
        m = tl.load(m_ptr + offs, mask=mask, other=0.0)
        v = tl.load(v_ptr + offs, mask=mask, other=0.0)
        u = (m * inv_bc1) / (tl.sqrt(v * inv_bc2) + eps)
        u_tilde = tl.where((u * g) > 0.0, u * scale, 0.0)
        if HAS_WD:
            if CAUTIOUS_WD:
                eff_wd = tl.where(((u_tilde * p) > 0.0) | (nz_g_cnt == 0.0), wd_factor, 1.0)
            else:
                eff_wd = wd_factor
            p = p * eff_wd
        tl.store(p_ptr + offs, p - lr * u_tilde, mask=mask)

    @triton.jit
    def _plain_adamw_batched_scaled_kernel(
        Ptrs_ptr,  # (4, T) int64 table: row 0=P, 1=G, 2=M, 3=V
        Sizes_ptr,  # (T,) int64 tensor numels
        ClipScale_ptr,  # (1,) float32 static clip scale
        n_tensors,
        beta1,
        beta2,
        inv_bc1,
        inv_bc2,
        eps,
        lr,
        wd_factor,
        HAS_WD: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """1-launch batched FP32 AdamW fusing Pass-1 `g = g * (*ClipScale_ptr)` in registers."""
        pid_b = tl.program_id(0).to(tl.int64)
        pid_t = tl.program_id(1).to(tl.int64)
        n_el = tl.load(Sizes_ptr + pid_t)
        start = pid_b * BLOCK
        if start >= n_el:
            return
        offs = start + tl.arange(0, BLOCK)
        mask = offs < n_el

        p_ptr = tl.load(Ptrs_ptr + pid_t).to(tl.pointer_type(tl.float32))
        g_ptr = tl.load(Ptrs_ptr + n_tensors + pid_t).to(tl.pointer_type(tl.float32))
        m_ptr = tl.load(Ptrs_ptr + 2 * n_tensors + pid_t).to(tl.pointer_type(tl.float32))
        v_ptr = tl.load(Ptrs_ptr + 3 * n_tensors + pid_t).to(tl.pointer_type(tl.float32))

        cs = tl.load(ClipScale_ptr)
        p = tl.load(p_ptr + offs, mask=mask, other=0.0)
        g_raw = tl.load(g_ptr + offs, mask=mask, other=0.0)
        g = tl.where(cs == 0.0, 0.0, g_raw * cs)
        m = tl.load(m_ptr + offs, mask=mask, other=0.0)
        v = tl.load(v_ptr + offs, mask=mask, other=0.0)

        m_new = beta1 * m + (1.0 - beta1) * g
        v_new = beta2 * v + (1.0 - beta2) * (g * g)
        tl.store(m_ptr + offs, m_new, mask=mask)
        tl.store(v_ptr + offs, v_new, mask=mask)

        u = (m_new * inv_bc1) / (tl.sqrt(v_new * inv_bc2) + eps)
        if HAS_WD:
            p = p * wd_factor
        tl.store(p_ptr + offs, p - lr * u, mask=mask)

    @triton.jit
    def _cadamw_plain_flat_block_kernel(
        P_ptrs_ptr,       # (N,) int64
        G_ptrs_ptr,       # (N,) int64 (refreshed via pinned ring before CG replay)
        M_ptrs_ptr,       # (N,) int64
        V_ptrs_ptr,       # (N,) int64
        Sizes_ptr,        # (N,) int32
        Grp_idx_ptr,      # (N,) int32
        Blk_tidx_ptr,     # (total_blocks,) int32
        Blk_off_ptr,      # (total_blocks,) int32
        Grp_scalars_ptr,  # (G, 8) FP32: [lr, wd_factor, beta1, beta2, inv_bc1, inv_bc2, eps, has_wd]
        Clip_scale_ptr,   # 0-D FP32 GPU scalar (1.0 when unscaled)
        BLOCK: tl.constexpr,
    ):
        """1-launch flat-block-table Plain AdamW across all groups with register-fused `clip_scale`."""
        pid = tl.program_id(0)
        tidx = tl.load(Blk_tidx_ptr + pid)
        off0 = tl.load(Blk_off_ptr + pid)
        n = tl.load(Sizes_ptr + tidx)
        g_idx = tl.load(Grp_idx_ptr + tidx)

        s_base = g_idx * 8
        lr = tl.load(Grp_scalars_ptr + s_base + 0)
        wd_factor = tl.load(Grp_scalars_ptr + s_base + 1)
        beta1 = tl.load(Grp_scalars_ptr + s_base + 2)
        beta2 = tl.load(Grp_scalars_ptr + s_base + 3)
        inv_bc1 = tl.load(Grp_scalars_ptr + s_base + 4)
        inv_bc2 = tl.load(Grp_scalars_ptr + s_base + 5)
        eps = tl.load(Grp_scalars_ptr + s_base + 6)
        has_wd = tl.load(Grp_scalars_ptr + s_base + 7)
        scale = tl.load(Clip_scale_ptr)

        p_ptr = tl.load(P_ptrs_ptr + tidx).to(tl.pointer_type(tl.float32))
        g_ptr = tl.load(G_ptrs_ptr + tidx).to(tl.pointer_type(tl.float32))
        m_ptr = tl.load(M_ptrs_ptr + tidx).to(tl.pointer_type(tl.float32))
        v_ptr = tl.load(V_ptrs_ptr + tidx).to(tl.pointer_type(tl.float32))

        offs = off0 + tl.arange(0, BLOCK)
        mask = offs < n

        g_raw = tl.load(g_ptr + offs, mask=mask, other=0.0)
        g = tl.where(scale == 0.0, 0.0, g_raw * scale)
        m = tl.load(m_ptr + offs, mask=mask, other=0.0)
        v = tl.load(v_ptr + offs, mask=mask, other=0.0)
        p = tl.load(p_ptr + offs, mask=mask, other=0.0)

        m_new = beta1 * m + (1.0 - beta1) * g
        v_new = beta2 * v + (1.0 - beta2) * (g * g)
        u = (m_new * inv_bc1) / (tl.sqrt(v_new * inv_bc2) + eps)

        p_dec = tl.where(has_wd > 0.5, p * wd_factor, p)
        p_new = p_dec - lr * u

        tl.store(m_ptr + offs, m_new, mask=mask)
        tl.store(v_ptr + offs, v_new, mask=mask)
        tl.store(p_ptr + offs, p_new, mask=mask)

    @triton.jit
    def _cadamw_caut_pass1_flat_block_kernel(
        G_ptrs_ptr,       # (N,) int64
        M_ptrs_ptr,       # (N,) int64
        V_ptrs_ptr,       # (N,) int64
        Sizes_ptr,        # (N,) int32
        Grp_idx_ptr,      # (N,) int32
        Blk_tidx_ptr,     # (total_blocks,) int32
        Blk_off_ptr,      # (total_blocks,) int32
        Cnt_ptr,          # (N,) FP32 (zeroed before launch)
        Grp_scalars_ptr,  # (G, 10) FP32
        Clip_scale_ptr,   # 0-D FP32 GPU scalar
        BLOCK: tl.constexpr,
    ):
        """Pass 1: update (m, v) in-place & atomic-accumulate cautious sign-alignment counts."""
        pid = tl.program_id(0)
        tidx = tl.load(Blk_tidx_ptr + pid)
        off0 = tl.load(Blk_off_ptr + pid)
        n = tl.load(Sizes_ptr + tidx)
        g_idx = tl.load(Grp_idx_ptr + tidx)

        s_base = g_idx * 10
        beta1 = tl.load(Grp_scalars_ptr + s_base + 2)
        beta2 = tl.load(Grp_scalars_ptr + s_base + 3)
        inv_bc1 = tl.load(Grp_scalars_ptr + s_base + 4)
        inv_bc2 = tl.load(Grp_scalars_ptr + s_base + 5)
        eps = tl.load(Grp_scalars_ptr + s_base + 6)
        scale = tl.load(Clip_scale_ptr)

        g_ptr = tl.load(G_ptrs_ptr + tidx).to(tl.pointer_type(tl.float32))
        m_ptr = tl.load(M_ptrs_ptr + tidx).to(tl.pointer_type(tl.float32))
        v_ptr = tl.load(V_ptrs_ptr + tidx).to(tl.pointer_type(tl.float32))

        offs = off0 + tl.arange(0, BLOCK)
        mask = offs < n

        g_raw = tl.load(g_ptr + offs, mask=mask, other=0.0)
        g = tl.where(scale == 0.0, 0.0, g_raw * scale)
        m = tl.load(m_ptr + offs, mask=mask, other=0.0)
        v = tl.load(v_ptr + offs, mask=mask, other=0.0)

        m_new = beta1 * m + (1.0 - beta1) * g
        v_new = beta2 * v + (1.0 - beta2) * (g * g)
        tl.store(m_ptr + offs, m_new, mask=mask)
        tl.store(v_ptr + offs, v_new, mask=mask)

        u = (m_new * inv_bc1) / (tl.sqrt(v_new * inv_bc2) + eps)
        aligned = mask & ((u * g) > 0.0)
        cnt = tl.sum(tl.where(aligned, 1.0, 0.0), axis=0)
        has_nz_g = (tl.sum(tl.where(mask & (g != 0.0), 1, 0), axis=0) > 0).to(tl.float32)
        tl.atomic_add(Cnt_ptr + 2 * tidx, cnt)
        tl.atomic_add(Cnt_ptr + 2 * tidx + 1, has_nz_g, mask=has_nz_g > 0.0)

    @triton.jit
    def _cadamw_caut_pass2_flat_block_kernel(
        P_ptrs_ptr,       # (N,) int64
        G_ptrs_ptr,       # (N,) int64
        M_ptrs_ptr,       # (N,) int64
        V_ptrs_ptr,       # (N,) int64
        Sizes_ptr,        # (N,) int32
        Grp_idx_ptr,      # (N,) int32
        Blk_tidx_ptr,     # (total_blocks,) int32
        Blk_off_ptr,      # (total_blocks,) int32
        Cnt_ptr,          # (2*N,) FP32 interleaved [aligned_cnt, nz_g_blocks]
        Grp_scalars_ptr,  # (G, 10) FP32: [lr, wd_fac, b1, b2, inv_bc1, inv_bc2, eps, has_wd, caut_cap, cwd]
        Clip_scale_ptr,   # 0-D FP32 GPU scalar
        BLOCK: tl.constexpr,
    ):
        """Pass 2: apply cautious masked update + optional cautious weight decay."""
        pid = tl.program_id(0)
        tidx = tl.load(Blk_tidx_ptr + pid)
        off0 = tl.load(Blk_off_ptr + pid)
        n = tl.load(Sizes_ptr + tidx)
        g_idx = tl.load(Grp_idx_ptr + tidx)

        s_base = g_idx * 10
        lr = tl.load(Grp_scalars_ptr + s_base + 0)
        wd_factor = tl.load(Grp_scalars_ptr + s_base + 1)
        inv_bc1 = tl.load(Grp_scalars_ptr + s_base + 4)
        inv_bc2 = tl.load(Grp_scalars_ptr + s_base + 5)
        eps = tl.load(Grp_scalars_ptr + s_base + 6)
        has_wd = tl.load(Grp_scalars_ptr + s_base + 7)
        caut_cap = tl.load(Grp_scalars_ptr + s_base + 8)
        cwd_f = tl.load(Grp_scalars_ptr + s_base + 9)
        scale = tl.load(Clip_scale_ptr)

        p_ptr = tl.load(P_ptrs_ptr + tidx).to(tl.pointer_type(tl.float32))
        g_ptr = tl.load(G_ptrs_ptr + tidx).to(tl.pointer_type(tl.float32))
        m_ptr = tl.load(M_ptrs_ptr + tidx).to(tl.pointer_type(tl.float32))
        v_ptr = tl.load(V_ptrs_ptr + tidx).to(tl.pointer_type(tl.float32))

        cnt = tl.load(Cnt_ptr + 2 * tidx)
        nz_g_cnt = tl.load(Cnt_ptr + 2 * tidx + 1)
        frac = cnt / tl.maximum(n.to(tl.float32), 1.0)
        rescale = tl.minimum(1.0 / tl.maximum(frac, 1e-3), caut_cap)

        offs = off0 + tl.arange(0, BLOCK)
        mask = offs < n

        g_raw = tl.load(g_ptr + offs, mask=mask, other=0.0)
        g = tl.where(scale == 0.0, 0.0, g_raw * scale)
        m = tl.load(m_ptr + offs, mask=mask, other=0.0)
        v = tl.load(v_ptr + offs, mask=mask, other=0.0)
        p = tl.load(p_ptr + offs, mask=mask, other=0.0)

        u = (m * inv_bc1) / (tl.sqrt(v * inv_bc2) + eps)
        u_eff = tl.where((u * g) > 0.0, u * rescale, 0.0)

        use_cwd = cwd_f > 0.5
        eff_wd = tl.where(
            has_wd > 0.5,
            tl.where(use_cwd, tl.where(((u_eff * p) > 0.0) | (nz_g_cnt == 0.0), wd_factor, 1.0), wd_factor),
            1.0,
        )
        p_new = p * eff_wd - lr * u_eff
        tl.store(p_ptr + offs, p_new, mask=mask)


_CADAMW_FLAT_BLOCK: int = 1024


def _build_flat_block_schedule(
    sizes: Sequence[int],
    block_size: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Build int32 `(sizes_dev, blk_tidx_dev, blk_off_dev, total_blocks)` with zero wasted CTAs."""
    tidx_list: list[int] = []
    off_list: list[int] = []
    for tidx, sz in enumerate(sizes):
        nb = (int(sz) + block_size - 1) // block_size
        for b in range(nb):
            tidx_list.append(tidx)
            off_list.append(b * block_size)
    sizes_dev = torch.tensor(list(sizes), device=device, dtype=torch.int32)
    blk_tidx_dev = torch.tensor(tidx_list, device=device, dtype=torch.int32)
    blk_off_dev = torch.tensor(off_list, device=device, dtype=torch.int32)
    return sizes_dev, blk_tidx_dev, blk_off_dev, len(tidx_list)


@dataclass
class _FastCAdamWPlan:
    device: torch.device
    n_groups: int
    all_params: list[nn.Parameter]
    all_param_strides: list[tuple[int, ...]]
    # Plain AdamW flat-block-table bucket
    plain_params: list[nn.Parameter]
    plain_states: list[dict[str, Any]]
    plain_p_ptrs_dev: torch.Tensor | None
    plain_g_ptrs_dev: torch.Tensor | None
    plain_m_ptrs_dev: torch.Tensor | None
    plain_v_ptrs_dev: torch.Tensor | None
    plain_sizes_dev: torch.Tensor | None
    plain_grp_idx_dev: torch.Tensor | None
    plain_blk_tidx_dev: torch.Tensor | None
    plain_blk_off_dev: torch.Tensor | None
    plain_total_blocks: int
    plain_g_ring: _EventGuardedPinnedRing | None
    plain_p_ring: _EventGuardedPinnedRing | None
    plain_cached_p_ptrs: tuple[int, ...]
    plain_cached_g_ptrs: tuple[int, ...]
    plain_scalars_dev: torch.Tensor | None  # (G * 8,) FP32
    plain_scalars_ring: _EventGuardedPinnedRing | None
    # Cautious AdamW flat-block-table bucket
    caut_params: list[nn.Parameter]
    caut_states: list[dict[str, Any]]
    caut_p_ptrs_dev: torch.Tensor | None
    caut_g_ptrs_dev: torch.Tensor | None
    caut_m_ptrs_dev: torch.Tensor | None
    caut_v_ptrs_dev: torch.Tensor | None
    caut_sizes_dev: torch.Tensor | None
    caut_grp_idx_dev: torch.Tensor | None
    caut_blk_tidx_dev: torch.Tensor | None
    caut_blk_off_dev: torch.Tensor | None
    caut_total_blocks: int
    caut_cnt_buf: torch.Tensor | None
    caut_g_ring: _EventGuardedPinnedRing | None
    caut_p_ring: _EventGuardedPinnedRing | None
    caut_cached_p_ptrs: tuple[int, ...]
    caut_cached_g_ptrs: tuple[int, ...]
    caut_scalars_dev: torch.Tensor | None  # (G * 10,) FP32
    caut_scalars_ring: _EventGuardedPinnedRing | None
    ones_scale_dev: torch.Tensor
    cg_graph: Any = None
    cg_key: tuple[Any, ...] | None = None
    cg_capture_count: int = 0
    warmed_streams: set[int] = field(default_factory=set)
    group_flags: tuple[tuple[int, bool, bool, int], ...] = ()
    group_state_lists: list[list[dict[str, Any]]] = field(default_factory=list)
    group_first_states: list[dict[str, Any] | None] = field(default_factory=list)
    cached_all_p_ptrs: tuple[int, ...] = ()
    cached_all_g_ptrs: tuple[int, ...] = ()
    cached_group_steps: list[int] | None = None
    caut_slice_counts: tuple[int, ...] = ()
    caut_slice_bytes: tuple[int, ...] = ()
    caut_has_packed: bool = False


class CautiousAdamW(torch.optim.Optimizer):
    """Cautious AdamW + Cautious Weight Decay (`C-AdamW + CWD`) for auxiliary parameter groups.

    Applies Liang et al. (2024) cautious sign-masking with capped rescale (`caut_cap=2.5`)
    and Chen et al. (2025) Cautious Weight Decay strictly to `ndim >= 2` tensors in eligible
    groups, while applying plain AdamW to all 0D/1D tensors (`p.ndim <= 1`) and excluded groups
    (`aux_norms`, `aux_lr_scaled`, `aux_no_wd`). On CUDA, unifies ALL parameter groups into
    a zero-wasted-CTA flat-block-table 1-CUDAGraph engine using 64-slot event-guarded pinned
    rings for dynamic `g_ptrs` and cosine WSD scalars (`~0.18 ms`, zero D2H syncs).
    """

    def __init__(
        self,
        params: Iterable[Any],
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        *,
        cautious: bool = True,
        cautious_wd: bool = True,
        caut_cap: float = 2.5,
        use_triton: bool = True,
        use_cudagraph: bool = True,
    ) -> None:
        if lr < 0.0:
            raise ValueError(f"Invalid lr: {lr}")
        if eps <= 0.0:
            raise ValueError(f"Invalid eps: {eps}")
        if not (0.0 <= betas[0] < 1.0 and 0.0 <= betas[1] < 1.0):
            raise ValueError(f"Invalid betas: {betas}")
        if weight_decay < 0.0:
            raise ValueError(f"Invalid weight_decay: {weight_decay}")
        if caut_cap < 1.0:
            raise ValueError(f"Invalid caut_cap: {caut_cap} (expected >= 1.0)")
        defaults: dict[str, Any] = {
            "lr": float(lr),
            "betas": (float(betas[0]), float(betas[1])),
            "eps": float(eps),
            "weight_decay": float(weight_decay),
            "cautious": bool(cautious),
            "cautious_wd": bool(cautious_wd),
            "caut_cap": float(caut_cap),
        }
        super().__init__(params, defaults)
        self.use_triton = bool(use_triton)
        self.use_cudagraph = bool(use_cudagraph)
        self._supports_native_clip_scale: bool = True
        self._cnt_bufs: dict[torch.device, torch.Tensor] = {}
        self._ptr_cache: dict[
            tuple[int, torch.device],
            tuple[tuple[int, ...], torch.Tensor, torch.Tensor, int],
        ] = {}
        # 64-slot pinned CPU -> 0D GPU scalar ring buffer for zero-sync torch._fused_adamw_ step
        self._step_ring: dict[torch.device, tuple[torch.Tensor, torch.Tensor, int]] = {}
        # Fast-path steady-state per-group execution cache (avoids 180+ per-param layout checks/step)
        self._fast_group_cache: dict[int, dict[str, Any]] = {}
        self._fast_plan: _FastCAdamWPlan | None = None
        self._fused_clip_scale: torch.Tensor | None = None

    def set_fused_clip_scale(self, clip_scale: torch.Tensor | None) -> None:
        """Bind or clear a static 0-D GPU `clip_scale` buffer for Pass-1 register fusion."""
        self._fused_clip_scale = clip_scale
        self._fast_group_cache.clear()

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        old_pg_list = self.param_groups
        old_groups = list(old_pg_list)
        super().load_state_dict(state_dict)
        if len(old_groups) == len(self.param_groups):
            for old_g, new_g in zip(old_groups, self.param_groups):
                if old_g is not new_g:
                    old_g.clear()
                    old_g.update(new_g)
                old_g.setdefault("base_lr", float(old_g["lr"]))
            old_pg_list[:] = old_groups
            self.param_groups = old_pg_list
        else:
            for g in self.param_groups:
                g.setdefault("base_lr", float(g["lr"]))
        self._ptr_cache.clear()
        self._fast_group_cache.clear()
        self._fast_plan = None
        # Clone restored moment buffers (preserving each parameter's memory format) so state
        # never aliases another optimizer instance and channels_last layouts remain aligned.
        for group in self.param_groups:
            for p in group["params"]:
                st = self.state.get(p)
                if not st:
                    continue
                for key in ("exp_avg", "exp_avg_sq"):
                    buf = st.get(key)
                    if isinstance(buf, torch.Tensor):
                        t = buf.to(device=p.device, dtype=torch.float32)
                        if p.ndim == 4 and p.is_contiguous(memory_format=torch.channels_last):
                            t = t.clone(memory_format=torch.channels_last)
                        elif p.ndim == 5 and p.is_contiguous(memory_format=torch.channels_last_3d):
                            t = t.clone(memory_format=torch.channels_last_3d)
                        else:
                            t = t.clone()
                        st[key] = t

    def _get_step_scalar_dev(self, device: torch.device, step_t: int) -> torch.Tensor:
        entry = self._step_ring.get(device)
        if entry is None:
            dev_t = torch.zeros((), device=device, dtype=torch.float32)
            try:
                cpu_ring = torch.empty((64,), dtype=torch.float32, pin_memory=True)
            except RuntimeError:
                cpu_ring = torch.empty((64,), dtype=torch.float32)
            slot = 0
        else:
            dev_t, cpu_ring, slot = entry
        idx = slot & 63
        cpu_ring[idx] = float(step_t)
        dev_t.copy_(cpu_ring[idx], non_blocking=cpu_ring.is_pinned())
        self._step_ring[device] = (dev_t, cpu_ring, slot + 1)
        return dev_t

    @staticmethod
    def _align_grad_layout(p: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        """Align `g` memory format to match `p` (zero-copy when already matched)."""
        if same_flat_layout(p, g):
            return g
        if p.ndim == 4 and p.is_contiguous(memory_format=torch.channels_last):
            return g.contiguous(memory_format=torch.channels_last)
        if p.ndim == 5 and p.is_contiguous(memory_format=torch.channels_last_3d):
            return g.contiguous(memory_format=torch.channels_last_3d)
        if p.is_contiguous():
            return g.contiguous()
        return g

    def _get_cnt_buf(self, device: torch.device, size: int) -> torch.Tensor:
        buf = self._cnt_bufs.get(device)
        if buf is None or buf.numel() < size:
            buf = torch.zeros(max(size, 32), device=device, dtype=torch.float32)
            self._cnt_bufs[device] = buf
        else:
            buf[:size].zero_()
        return buf

    def _get_batched_ptr_tables(
        self,
        group_idx: int,
        device: torch.device,
        items: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
    ) -> tuple[torch.Tensor, torch.Tensor, int]:
        key_tuple = tuple(
            v
            for p_d, g_d, m_d, v_d in items
            for v in (p_d.data_ptr(), g_d.data_ptr(), m_d.data_ptr(), v_d.data_ptr(), int(p_d.numel()))
        )
        cache_key = (group_idx, device)
        cached = self._ptr_cache.get(cache_key)
        if cached is not None and cached[0] == key_tuple:
            return cached[1], cached[2], cached[3]

        p_ptrs = [p_d.data_ptr() for p_d, _, _, _ in items]
        g_ptrs = [g_d.data_ptr() for _, g_d, _, _ in items]
        m_ptrs = [m_d.data_ptr() for _, _, m_d, _ in items]
        v_ptrs = [v_d.data_ptr() for _, _, _, v_d in items]
        sizes = [int(p_d.numel()) for p_d, _, _, _ in items]
        ptrs_dev = torch.tensor(p_ptrs + g_ptrs + m_ptrs + v_ptrs, device=device, dtype=torch.int64)
        sizes_dev = torch.tensor(sizes, device=device, dtype=torch.int64)
        max_n = max(sizes)
        self._ptr_cache[cache_key] = (key_tuple, ptrs_dev, sizes_dev, max_n)
        return ptrs_dev, sizes_dev, max_n

    def _build_fast_plan(self) -> _FastCAdamWPlan | None:
        if not (self.use_triton and _HAS_TRITON):
            return None
        devices: set[torch.device] = set()
        all_params: list[nn.Parameter] = []
        all_strides: list[tuple[int, ...]] = []
        plain_items: list[tuple[nn.Parameter, int, dict[str, Any]]] = []
        caut_items: list[tuple[nn.Parameter, int, dict[str, Any]]] = []
        grp_flags: list[tuple[int, bool, bool, int]] = []
        grp_state_lists: list[list[dict[str, Any]]] = []
        grp_first_states: list[dict[str, Any] | None] = []
        max_i32_el = (1 << 31) - _CADAMW_FLAT_BLOCK

        for g_idx, group in enumerate(self.param_groups):
            grp_caut = bool(group.get("cautious", True))
            grp_cwd = bool(group.get("cautious_wd", True))
            grp_flags.append((g_idx, grp_caut, grp_cwd, len(group["params"])))
            g_sts: list[dict[str, Any]] = []
            for p in group["params"]:
                if (
                    p.dtype != torch.float32
                    or p.device.type != "cuda"
                    or p.numel() <= 0
                    or p.numel() >= max_i32_el
                    or not is_flat_contiguous(p)
                ):
                    return None
                devices.add(p.device)
                if len(devices) > 1:
                    return None
                use_caut_p = grp_caut and (p.ndim >= 2)
                use_cwd_p = grp_cwd and (p.ndim >= 2) and (float(group.get("weight_decay", 0.0)) > 0.0)
                if (not use_caut_p) and use_cwd_p:
                    return None

                st = self.state[p]
                if not st:
                    st["step"] = 0
                    st["exp_avg"] = torch.zeros_like(p, dtype=torch.float32)
                    st["exp_avg_sq"] = torch.zeros_like(p, dtype=torch.float32)
                m_t = st.get("exp_avg")
                v_t = st.get("exp_avg_sq")
                if (
                    not isinstance(m_t, torch.Tensor)
                    or not isinstance(v_t, torch.Tensor)
                    or m_t.dtype != torch.float32
                    or v_t.dtype != torch.float32
                    or m_t.device != p.device
                    or v_t.device != p.device
                    or not same_flat_layout(p, m_t)
                    or not same_flat_layout(p, v_t)
                ):
                    return None

                all_params.append(p)
                all_strides.append(tuple(p.stride()))
                g_sts.append(st)
                if use_caut_p:
                    caut_items.append((p, g_idx, st))
                else:
                    plain_items.append((p, g_idx, st))
            grp_state_lists.append(g_sts)
            grp_first_states.append(g_sts[0] if g_sts else None)

        if not all_params or not devices:
            return None
        dev = next(iter(devices))
        n_groups = len(self.param_groups)

        if plain_items:
            p_ps = [x[0] for x in plain_items]
            p_gs = [x[1] for x in plain_items]
            p_sts = [x[2] for x in plain_items]
            p_sizes = [int(p.numel()) for p in p_ps]
            p_sizes_dev, p_btidx, p_boff, p_tot_blk = _build_flat_block_schedule(
                p_sizes, _CADAMW_FLAT_BLOCK, dev
            )
            p_p_ptrs = tuple(p.data_ptr() for p in p_ps)
            p_p_dev = torch.tensor(p_p_ptrs, device=dev, dtype=torch.int64)
            p_g_dev = torch.empty((len(p_ps),), device=dev, dtype=torch.int64)
            p_m_dev = torch.tensor(
                [st["exp_avg"].data_ptr() for st in p_sts], device=dev, dtype=torch.int64
            )
            p_v_dev = torch.tensor(
                [st["exp_avg_sq"].data_ptr() for st in p_sts], device=dev, dtype=torch.int64
            )
            p_gidx_dev = torch.tensor(p_gs, device=dev, dtype=torch.int32)
            p_g_ring = _EventGuardedPinnedRing(len(p_ps), torch.int64, dev, ring_size=64)
            p_p_ring = _EventGuardedPinnedRing(len(p_ps), torch.int64, dev, ring_size=64)
            p_sc_dev = torch.empty((n_groups * 8,), device=dev, dtype=torch.float32)
            p_sc_ring = _EventGuardedPinnedRing(n_groups * 8, torch.float32, dev, ring_size=64)
        else:
            p_ps, p_sts = [], []
            p_p_dev = p_g_dev = p_m_dev = p_v_dev = p_sizes_dev = p_gidx_dev = None
            p_btidx = p_boff = p_sc_dev = None
            p_tot_blk = 0
            p_g_ring = p_p_ring = p_sc_ring = None
            p_p_ptrs = ()

        if caut_items:
            c_ps = [x[0] for x in caut_items]
            c_sts = [x[2] for x in caut_items]
            c_slice_counts_list: list[int] = []
            c_slice_bytes_list: list[int] = []
            c_sizes: list[int] = []
            c_gs_exp: list[int] = []
            c_p_ptrs_list: list[int] = []
            c_m_ptrs_list: list[int] = []
            c_v_ptrs_list: list[int] = []
            c_has_packed = False
            for p, g_idx, st in caut_items:
                group = self.param_groups[g_idx]
                if _is_packed_3d_expert(p, group) and p.is_contiguous():
                    n_slices = int(p.shape[0])
                    slice_numel = int(p.numel()) // n_slices
                    slice_nbytes = slice_numel * p.element_size()
                    c_has_packed = True
                else:
                    n_slices = 1
                    slice_numel = int(p.numel())
                    slice_nbytes = 0
                c_slice_counts_list.append(n_slices)
                c_slice_bytes_list.append(slice_nbytes)
                p_base = p.data_ptr()
                m_base = st["exp_avg"].data_ptr()
                v_base = st["exp_avg_sq"].data_ptr()
                for s_i in range(n_slices):
                    off_b = s_i * slice_nbytes
                    c_sizes.append(slice_numel)
                    c_gs_exp.append(g_idx)
                    c_p_ptrs_list.append(p_base + off_b)
                    c_m_ptrs_list.append(m_base + off_b)
                    c_v_ptrs_list.append(v_base + off_b)
            n_caut_entries = len(c_sizes)
            c_sizes_dev, c_btidx, c_boff, c_tot_blk = _build_flat_block_schedule(
                c_sizes, _CADAMW_FLAT_BLOCK, dev
            )
            c_p_ptrs = tuple(c_p_ptrs_list)
            c_p_dev = torch.tensor(c_p_ptrs, device=dev, dtype=torch.int64)
            c_g_dev = torch.empty((n_caut_entries,), device=dev, dtype=torch.int64)
            c_m_dev = torch.tensor(c_m_ptrs_list, device=dev, dtype=torch.int64)
            c_v_dev = torch.tensor(c_v_ptrs_list, device=dev, dtype=torch.int64)
            c_gidx_dev = torch.tensor(c_gs_exp, device=dev, dtype=torch.int32)
            c_cnt_buf = torch.zeros((2 * n_caut_entries,), device=dev, dtype=torch.float32)
            c_g_ring = _EventGuardedPinnedRing(n_caut_entries, torch.int64, dev, ring_size=64)
            c_p_ring = _EventGuardedPinnedRing(n_caut_entries, torch.int64, dev, ring_size=64)
            c_sc_dev = torch.empty((n_groups * 10,), device=dev, dtype=torch.float32)
            c_sc_ring = _EventGuardedPinnedRing(n_groups * 10, torch.float32, dev, ring_size=64)
            c_slice_counts = tuple(c_slice_counts_list)
            c_slice_bytes = tuple(c_slice_bytes_list)
        else:
            c_ps, c_sts = [], []
            c_p_dev = c_g_dev = c_m_dev = c_v_dev = c_sizes_dev = c_gidx_dev = None
            c_btidx = c_boff = c_cnt_buf = c_sc_dev = None
            c_tot_blk = 0
            c_g_ring = c_p_ring = c_sc_ring = None
            c_p_ptrs = ()
            c_slice_counts = ()
            c_slice_bytes = ()
            c_has_packed = False

        return _FastCAdamWPlan(
            device=dev,
            n_groups=n_groups,
            all_params=all_params,
            all_param_strides=all_strides,
            plain_params=p_ps,
            plain_states=p_sts,
            plain_p_ptrs_dev=p_p_dev,
            plain_g_ptrs_dev=p_g_dev,
            plain_m_ptrs_dev=p_m_dev,
            plain_v_ptrs_dev=p_v_dev,
            plain_sizes_dev=p_sizes_dev,
            plain_grp_idx_dev=p_gidx_dev,
            plain_blk_tidx_dev=p_btidx,
            plain_blk_off_dev=p_boff,
            plain_total_blocks=p_tot_blk,
            plain_g_ring=p_g_ring,
            plain_p_ring=p_p_ring,
            plain_cached_p_ptrs=p_p_ptrs,
            plain_cached_g_ptrs=(),
            plain_scalars_dev=p_sc_dev,
            plain_scalars_ring=p_sc_ring,
            caut_params=c_ps,
            caut_states=c_sts,
            caut_p_ptrs_dev=c_p_dev,
            caut_g_ptrs_dev=c_g_dev,
            caut_m_ptrs_dev=c_m_dev,
            caut_v_ptrs_dev=c_v_dev,
            caut_sizes_dev=c_sizes_dev,
            caut_grp_idx_dev=c_gidx_dev,
            caut_blk_tidx_dev=c_btidx,
            caut_blk_off_dev=c_boff,
            caut_total_blocks=c_tot_blk,
            caut_cnt_buf=c_cnt_buf,
            caut_g_ring=c_g_ring,
            caut_p_ring=c_p_ring,
            caut_cached_p_ptrs=c_p_ptrs,
            caut_cached_g_ptrs=(),
            caut_scalars_dev=c_sc_dev,
            caut_scalars_ring=c_sc_ring,
            ones_scale_dev=torch.ones((), device=dev, dtype=torch.float32),
            warmed_streams=set(),
            group_flags=tuple(grp_flags),
            group_state_lists=grp_state_lists,
            group_first_states=grp_first_states,
            caut_slice_counts=c_slice_counts,
            caut_slice_bytes=c_slice_bytes,
            caut_has_packed=c_has_packed,
        )

    @staticmethod
    def _launch_fast_kernels(plan: _FastCAdamWPlan, cs_arg: torch.Tensor) -> None:
        if plan.plain_total_blocks > 0:
            _cadamw_plain_flat_block_kernel[(plan.plain_total_blocks,)](
                plan.plain_p_ptrs_dev,
                plan.plain_g_ptrs_dev,
                plan.plain_m_ptrs_dev,
                plan.plain_v_ptrs_dev,
                plan.plain_sizes_dev,
                plan.plain_grp_idx_dev,
                plan.plain_blk_tidx_dev,
                plan.plain_blk_off_dev,
                plan.plain_scalars_dev,
                cs_arg,
                BLOCK=_CADAMW_FLAT_BLOCK,
                num_warps=8,
            )
        if plan.caut_total_blocks > 0:
            assert plan.caut_cnt_buf is not None
            plan.caut_cnt_buf.zero_()
            _cadamw_caut_pass1_flat_block_kernel[(plan.caut_total_blocks,)](
                plan.caut_g_ptrs_dev,
                plan.caut_m_ptrs_dev,
                plan.caut_v_ptrs_dev,
                plan.caut_sizes_dev,
                plan.caut_grp_idx_dev,
                plan.caut_blk_tidx_dev,
                plan.caut_blk_off_dev,
                plan.caut_cnt_buf,
                plan.caut_scalars_dev,
                cs_arg,
                BLOCK=_CADAMW_FLAT_BLOCK,
                num_warps=8,
            )
            _cadamw_caut_pass2_flat_block_kernel[(plan.caut_total_blocks,)](
                plan.caut_p_ptrs_dev,
                plan.caut_g_ptrs_dev,
                plan.caut_m_ptrs_dev,
                plan.caut_v_ptrs_dev,
                plan.caut_sizes_dev,
                plan.caut_grp_idx_dev,
                plan.caut_blk_tidx_dev,
                plan.caut_blk_off_dev,
                plan.caut_cnt_buf,
                plan.caut_scalars_dev,
                cs_arg,
                BLOCK=_CADAMW_FLAT_BLOCK,
                num_warps=8,
            )

    def _try_fast_flat_step(self) -> bool:
        """Unified flat-block-table 1-CUDAGraph step across all groups (returns False on fallback)."""
        if not (self.use_triton and _HAS_TRITON):
            return False

        plan = self._fast_plan
        if plan is None or plan.n_groups != len(self.param_groups):
            # Guard: do NOT allocate state for params whose grad is None!
            if not all(p.grad is not None for g in self.param_groups for p in g["params"]):
                return False
            plan = self._build_fast_plan()
            self._fast_plan = plan
        else:
            n_tot = sum(len(g["params"]) for g in self.param_groups)
            if n_tot != len(plan.all_params) or any(
                plan.group_flags[g_idx]
                != (
                    g_idx,
                    bool(group.get("cautious", True)),
                    bool(group.get("cautious_wd", True)),
                    len(group["params"]),
                )
                for g_idx, group in enumerate(self.param_groups)
            ):
                if not all(p.grad is not None for g in self.param_groups for p in g["params"]):
                    return False
                plan = self._build_fast_plan()
                self._fast_plan = plan

        if plan is None:
            return False

        cs = self._fused_clip_scale
        if cs is not None and cs.device != plan.device:
            return False

        all_grads = [p.grad for p in plan.all_params]
        if all(g is None for g in all_grads):
            return True

        cur_all_p = tuple(p.data_ptr() for p in plan.all_params)
        cur_all_g = tuple(g.data_ptr() if g is not None else 0 for g in all_grads)
        fast_ptr_hit = (
            bool(plan.cached_all_g_ptrs)
            and cur_all_g == plan.cached_all_g_ptrs
            and cur_all_p == plan.cached_all_p_ptrs
            and plan.cached_group_steps is not None
            and all(g is not None and g.dtype is torch.float32 for g in all_grads)
            and all(
                (st0 is None) or (int(st0["step"]) == plan.cached_group_steps[g_idx])
                for g_idx, st0 in enumerate(plan.group_first_states)
            )
        )

        if fast_ptr_hit:
            assert plan.cached_group_steps is not None
            group_steps: list[int] = []
            for g_idx, st_list in enumerate(plan.group_state_lists):
                if not st_list:
                    group_steps.append(0)
                    continue
                new_s = plan.cached_group_steps[g_idx] + 1
                plan.cached_group_steps[g_idx] = new_s
                for st in st_list:
                    st["step"] = new_s
                group_steps.append(new_s)
        else:
            if not all(
                g is not None
                and g.device == plan.device
                and g.dtype == torch.float32
                and not g.is_sparse
                and (g.stride() == st or same_flat_layout(p, g))
                for p, g, st in zip(plan.all_params, all_grads, plan.all_param_strides)
            ):
                plan.cached_all_g_ptrs = ()
                plan.cached_group_steps = None
                return False

            # Verify uniform step count within each param_group (allows different step counts across groups)
            group_steps = []
            for g_idx, st_list in enumerate(plan.group_state_lists):
                if not st_list:
                    group_steps.append(0)
                    continue
                s0 = int(st_list[0]["step"])
                if not all(int(st["step"]) == s0 for st in st_list):
                    plan.cached_all_g_ptrs = ()
                    plan.cached_group_steps = None
                    return False
                new_s = s0 + 1
                group_steps.append(new_s)

            # Commit step increments & prime DDP steady-state fast-path cache
            for g_idx, st_list in enumerate(plan.group_state_lists):
                new_s = group_steps[g_idx]
                for st in st_list:
                    st["step"] = new_s
            plan.cached_group_steps = list(group_steps)

        if plan.plain_total_blocks > 0:
            assert (
                plan.plain_scalars_ring is not None
                and plan.plain_scalars_dev is not None
                and plan.plain_p_ring is not None
                and plan.plain_g_ring is not None
                and plan.plain_p_ptrs_dev is not None
                and plan.plain_g_ptrs_dev is not None
            )
            p_sc: list[float] = []
            for g_idx, group in enumerate(self.param_groups):
                lr = float(group["lr"])
                b1, b2 = float(group["betas"][0]), float(group["betas"][1])
                eps = float(group["eps"])
                wd = float(group["weight_decay"])
                st_g = max(1, group_steps[g_idx])
                p_sc.extend(
                    (
                        lr,
                        1.0 - lr * wd,
                        b1,
                        b2,
                        1.0 / (1.0 - (b1**st_g)),
                        1.0 / (1.0 - (b2**st_g)),
                        eps,
                        1.0 if (wd > 0.0 and lr > 0.0) else 0.0,
                    )
                )
            plan.plain_scalars_ring.copy_to_device(p_sc, plan.plain_scalars_dev)
            if not fast_ptr_hit:
                cur_p = tuple(p.data_ptr() for p in plan.plain_params)
                cur_g = tuple(p.grad.data_ptr() for p in plan.plain_params if p.grad is not None)
                if cur_p != plan.plain_cached_p_ptrs:
                    plan.plain_p_ring.copy_to_device(cur_p, plan.plain_p_ptrs_dev)
                    plan.plain_cached_p_ptrs = cur_p
                if cur_g != plan.plain_cached_g_ptrs:
                    plan.plain_g_ring.copy_to_device(cur_g, plan.plain_g_ptrs_dev)
                    plan.plain_cached_g_ptrs = cur_g

        if plan.caut_total_blocks > 0:
            assert (
                plan.caut_scalars_ring is not None
                and plan.caut_scalars_dev is not None
                and plan.caut_p_ring is not None
                and plan.caut_g_ring is not None
                and plan.caut_p_ptrs_dev is not None
                and plan.caut_g_ptrs_dev is not None
            )
            c_sc: list[float] = []
            for g_idx, group in enumerate(self.param_groups):
                lr = float(group["lr"])
                b1, b2 = float(group["betas"][0]), float(group["betas"][1])
                eps = float(group["eps"])
                wd = float(group["weight_decay"])
                caut_cap = float(group.get("caut_cap", 2.5))
                grp_cwd = 1.0 if bool(group.get("cautious_wd", True)) else 0.0
                st_g = max(1, group_steps[g_idx])
                c_sc.extend(
                    (
                        lr,
                        1.0 - lr * wd,
                        b1,
                        b2,
                        1.0 / (1.0 - (b1**st_g)),
                        1.0 / (1.0 - (b2**st_g)),
                        eps,
                        1.0 if (wd > 0.0 and lr > 0.0) else 0.0,
                        caut_cap,
                        grp_cwd,
                    )
                )
            plan.caut_scalars_ring.copy_to_device(c_sc, plan.caut_scalars_dev)
            if not fast_ptr_hit:
                if plan.caut_has_packed:
                    cur_p_list: list[int] = []
                    cur_g_list: list[int] = []
                    for p, n_sl, sl_b in zip(
                        plan.caut_params, plan.caut_slice_counts, plan.caut_slice_bytes
                    ):
                        pb = p.data_ptr()
                        assert p.grad is not None
                        gb = p.grad.data_ptr()
                        if n_sl == 1:
                            cur_p_list.append(pb)
                            cur_g_list.append(gb)
                        else:
                            for s_i in range(n_sl):
                                off_b = s_i * sl_b
                                cur_p_list.append(pb + off_b)
                                cur_g_list.append(gb + off_b)
                    cur_p = tuple(cur_p_list)
                    cur_g = tuple(cur_g_list)
                else:
                    cur_p = tuple(p.data_ptr() for p in plan.caut_params)
                    cur_g = tuple(p.grad.data_ptr() for p in plan.caut_params if p.grad is not None)
                if cur_p != plan.caut_cached_p_ptrs:
                    plan.caut_p_ring.copy_to_device(cur_p, plan.caut_p_ptrs_dev)
                    plan.caut_cached_p_ptrs = cur_p
                if cur_g != plan.caut_cached_g_ptrs:
                    plan.caut_g_ring.copy_to_device(cur_g, plan.caut_g_ptrs_dev)
                    plan.caut_cached_g_ptrs = cur_g

        if not fast_ptr_hit:
            plan.cached_all_p_ptrs = cur_all_p
            plan.cached_all_g_ptrs = cur_all_g

        cs_arg = cs if cs is not None else plan.ones_scale_dev
        cur_stream = torch.cuda.current_stream(device=plan.device)
        cur_stream_id = int(cur_stream.cuda_stream)
        cap_stream = (
            None if cur_stream == torch.cuda.default_stream(device=plan.device) else cur_stream
        )
        cur_key = (int(cs_arg.data_ptr()), cur_stream_id)

        if (
            self.use_cudagraph
            and cur_stream_id in plan.warmed_streams
            and not torch.cuda.is_current_stream_capturing()
        ):
            if plan.cg_graph is not None and plan.cg_key == cur_key:
                plan.cg_graph.replay()
                return True
            if plan.cg_capture_count < 4:
                g_cg = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g_cg, stream=cap_stream):
                    self._launch_fast_kernels(plan, cs_arg)
                plan.cg_graph = g_cg
                plan.cg_key = cur_key
                plan.cg_capture_count += 1
                g_cg.replay()
                return True

        plan.warmed_streams.add(cur_stream_id)
        self._launch_fast_kernels(plan, cs_arg)
        return True

    @torch.no_grad()
    def step(self, closure: Callable[[], Any] | None = None) -> Any:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        if self._try_fast_flat_step():
            return loss

        for group_idx, group in enumerate(self.param_groups):
            params = group["params"]
            if not params:
                continue
            lr = float(group["lr"])
            beta1, beta2 = (float(group["betas"][0]), float(group["betas"][1]))
            eps = float(group["eps"])
            wd = float(group["weight_decay"])
            grp_caut = bool(group.get("cautious", True))
            grp_cwd = bool(group.get("cautious_wd", True))
            caut_cap = float(group.get("caut_cap", 2.5))
            wd_factor = 1.0 - lr * wd
            has_wd = wd > 0.0 and lr > 0.0

            # Fast steady-state cached path (skips 180+ per-param layout checks when grad ptrs match)
            fast_entry = self._fast_group_cache.get(group_idx)
            if fast_entry is not None and fast_entry["n_params"] == len(params):
                f_kind = fast_entry["kind"]
                if (f_kind == "plain" and not grp_caut and not grp_cwd) or (
                    f_kind == "caut" and grp_caut
                ):
                    f_g_ptrs = fast_entry["g_ptrs"]
                    f_p_ptrs = fast_entry["p_ptrs"]
                    gs_raw = [p.grad for p in params]
                    if all(
                        g is not None
                        and g.data_ptr() == gp
                        and p.data_ptr() == pp
                        for p, g, pp, gp in zip(params, gs_raw, f_p_ptrs, f_g_ptrs)
                    ):
                        f_states = fast_entry["states"]
                        next_step = int(f_states[0]["step"]) + 1
                        if all(int(st["step"]) == next_step - 1 for st in f_states):
                            for st in f_states:
                                st["step"] = next_step
                            dev = fast_entry["device"]
                            cs = self._fused_clip_scale
                            use_cs = cs is not None and cs.device == dev
                            if f_kind == "plain":
                                if use_cs and self.use_triton and _HAS_TRITON and "ptrs_dev" in fast_entry:
                                    inv_bc1 = 1.0 / (1.0 - (beta1**next_step))
                                    inv_bc2 = 1.0 / (1.0 - (beta2**next_step))
                                    n_t = fast_entry["n_t"]
                                    block = 1024
                                    grid = (triton.cdiv(fast_entry["max_n"], block), n_t)
                                    assert cs is not None
                                    _plain_adamw_batched_scaled_kernel[grid](
                                        fast_entry["ptrs_dev"],
                                        fast_entry["sizes_dev"],
                                        cs,
                                        n_t,
                                        beta1,
                                        beta2,
                                        inv_bc1,
                                        inv_bc2,
                                        eps,
                                        lr,
                                        wd_factor,
                                        HAS_WD=has_wd,
                                        BLOCK=block,
                                        num_warps=8,
                                    )
                                elif cs is None:
                                    step_dev = self._get_step_scalar_dev(dev, next_step)
                                    torch._fused_adamw_(
                                        fast_entry["p_data"],
                                        gs_raw,
                                        fast_entry["ms"],
                                        fast_entry["vs"],
                                        [],
                                        [step_dev] * len(params),
                                        lr=lr,
                                        beta1=beta1,
                                        beta2=beta2,
                                        weight_decay=wd,
                                        eps=eps,
                                        amsgrad=False,
                                        maximize=False,
                                    )
                                else:
                                    inv_bc1 = 1.0 / (1.0 - (beta1**next_step))
                                    inv_bc2 = 1.0 / (1.0 - (beta2**next_step))
                                    gs_s = [_safe_scale_tensor(g, cs) for g in gs_raw if g is not None]
                                    ms_f = fast_entry["ms"]
                                    vs_f = fast_entry["vs"]
                                    ps_f = fast_entry["p_data"]
                                    torch._foreach_mul_(ms_f, beta1)
                                    torch._foreach_add_(ms_f, gs_s, alpha=1.0 - beta1)
                                    torch._foreach_mul_(vs_f, beta2)
                                    torch._foreach_addcmul_(vs_f, gs_s, gs_s, value=1.0 - beta2)
                                    denom = torch._foreach_mul(vs_f, inv_bc2)
                                    torch._foreach_sqrt_(denom)
                                    torch._foreach_add_(denom, eps)
                                    if has_wd:
                                        torch._foreach_mul_(ps_f, wd_factor)
                                    torch._foreach_addcdiv_(ps_f, ms_f, denom, value=-lr * inv_bc1)
                            else:
                                inv_bc1 = 1.0 / (1.0 - (beta1**next_step))
                                inv_bc2 = 1.0 / (1.0 - (beta2**next_step))
                                n_t = fast_entry["n_t"]
                                cnt_buf = self._get_cnt_buf(dev, 2 * n_t)
                                block = 1024
                                grid = (triton.cdiv(fast_entry["max_n"], block), n_t)
                                cs_arg = cs if use_cs and cs is not None else cnt_buf
                                _cadamw_batched_pass1_kernel[grid](
                                    fast_entry["ptrs_dev"],
                                    fast_entry["sizes_dev"],
                                    cnt_buf,
                                    cs_arg,
                                    n_t,
                                    beta1,
                                    beta2,
                                    inv_bc1,
                                    inv_bc2,
                                    eps,
                                    HAS_CLIP_SCALE=use_cs,
                                    BLOCK=block,
                                    num_warps=8,
                                )
                                _cadamw_batched_pass2_kernel[grid](
                                    fast_entry["ptrs_dev"],
                                    fast_entry["sizes_dev"],
                                    cnt_buf,
                                    cs_arg,
                                    n_t,
                                    inv_bc1,
                                    inv_bc2,
                                    eps,
                                    lr,
                                    wd_factor,
                                    caut_cap,
                                    HAS_WD=has_wd,
                                    CAUTIOUS_WD=grp_cwd,
                                    HAS_CLIP_SCALE=use_cs,
                                    BLOCK=block,
                                    num_warps=8,
                                )
                            continue

            plain_by_dev: dict[
                tuple[torch.device, torch.dtype, int],
                list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
            ] = {}
            triton_caut_by_dev_step: dict[
                tuple[torch.device, int],
                list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
            ] = {}
            triton_caut_src_g_ptrs: list[tuple[nn.Parameter, int]] = []

            cs = self._fused_clip_scale
            for p in params:
                if p.grad is None:
                    continue
                g = p.grad.detach()
                if g.is_sparse:
                    raise RuntimeError("CautiousAdamW does not support sparse gradients")

                st = self.state[p]
                if not st:
                    st["step"] = 0
                    st["exp_avg"] = torch.zeros_like(p, dtype=torch.float32)
                    st["exp_avg_sq"] = torch.zeros_like(p, dtype=torch.float32)

                st["step"] = int(st["step"]) + 1
                step_t = int(st["step"])
                m = st["exp_avg"]
                v = st["exp_avg_sq"]
                inv_bc1 = 1.0 / (1.0 - (beta1**step_t))
                inv_bc2 = 1.0 / (1.0 - (beta2**step_t))

                use_caut_p = grp_caut and (p.ndim >= 2)
                use_cwd_p = grp_cwd and (p.ndim >= 2)

                if not use_caut_p and not use_cwd_p:
                    if p.dtype == torch.float32 and g.dtype == torch.float32:
                        g_al = self._align_grad_layout(p, g)
                        plain_by_dev.setdefault((p.device, p.dtype, step_t), []).append((p.data, g_al, m, v))
                    else:
                        g_f = g.to(torch.float32)
                        if cs is not None:
                            g_f = _safe_scale_tensor(g_f, cs)
                        m.mul_(beta1).add_(g_f, alpha=1.0 - beta1)
                        v.mul_(beta2).addcmul_(g_f, g_f, value=1.0 - beta2)
                        u = (m * inv_bc1) / ((v * inv_bc2).sqrt() + eps)
                        p_f = p.data.to(torch.float32)
                        if has_wd:
                            p_f.mul_(wd_factor)
                        p_f.add_(u, alpha=-lr)
                        p.data.copy_(p_f)
                    continue

                if (
                    use_caut_p
                    and self.use_triton
                    and _HAS_TRITON
                    and p.is_cuda
                    and p.dtype == torch.float32
                    and g.dtype == torch.float32
                    and p.numel() > 0
                    and same_flat_layout(p, m)
                    and same_flat_layout(p, v)
                ):
                    g_al = self._align_grad_layout(p, g)
                    if same_flat_layout(p, g_al):
                        bucket = triton_caut_by_dev_step.setdefault((p.device, step_t), [])
                        if _is_packed_3d_expert(p, group) and p.is_contiguous():
                            for e_idx in range(int(p.shape[0])):
                                bucket.append((p.data[e_idx], g_al[e_idx], m[e_idx], v[e_idx]))
                        else:
                            bucket.append((p.data, g_al, m, v))
                        triton_caut_src_g_ptrs.append((p, g_al.data_ptr()))
                        continue

                # Exact PyTorch fallback (CPU / BF16 / exotic non-contiguous / non-cautious CWD)
                is_packed_exp = _is_packed_3d_expert(p, group)
                g_f = g.to(torch.float32)
                if cs is not None:
                    g_f = _safe_scale_tensor(g_f, cs)
                m.mul_(beta1).add_(g_f, alpha=1.0 - beta1)
                v.mul_(beta2).addcmul_(g_f, g_f, value=1.0 - beta2)
                u = (m * inv_bc1) / ((v * inv_bc2).sqrt() + eps)
                if is_packed_exp:
                    reduce_dims = tuple(range(1, p.ndim))
                    slice_starved: torch.Tensor | bool = (g_f == 0.0).all(dim=reduce_dims, keepdim=True)
                else:
                    slice_starved = (g_f == 0.0).all()
                if use_caut_p:
                    mask = (u * g_f) > 0.0
                    if is_packed_exp:
                        phi_bar = mask.to(torch.float32).mean(dim=tuple(range(1, p.ndim)), keepdim=True)
                    else:
                        phi_bar = mask.to(torch.float32).mean()
                    scale = phi_bar.clamp_min(1e-3).reciprocal().clamp_max(caut_cap)
                    u_tilde = torch.where(mask, u * scale, torch.zeros_like(u))
                else:
                    u_tilde = u
                p_f = p.data if p.dtype == torch.float32 else p.data.to(torch.float32)
                if has_wd:
                    if use_cwd_p:
                        cwd_mask = ((u_tilde * p_f) > 0.0) | slice_starved
                        p_f.mul_(torch.where(cwd_mask, wd_factor, 1.0))
                    else:
                        p_f.mul_(wd_factor)
                p_f.add_(u_tilde, alpha=-lr)
                if p.dtype != torch.float32:
                    p.data.copy_(p_f)

            # Fast single-launch fused AdamW on CUDA (or _foreach on CPU) for 0D/1D & excluded groups
            cs = self._fused_clip_scale
            for (dev, _dt, step_t), items in plain_by_dev.items():
                ps = [x[0] for x in items]
                gs = [x[1] for x in items]
                ms = [x[2] for x in items]
                vs = [x[3] for x in items]
                use_cs_dev = cs is not None and cs.device == dev
                if (
                    use_cs_dev
                    and cs is not None
                    and self.use_triton
                    and _HAS_TRITON
                    and dev.type == "cuda"
                    and _dt == torch.float32
                    and all(
                        is_flat_contiguous(p_i)
                        and same_flat_layout(p_i, g_i)
                        and same_flat_layout(p_i, m_i)
                        and same_flat_layout(p_i, v_i)
                        for p_i, g_i, m_i, v_i in items
                    )
                ):
                    n_t = len(items)
                    inv_bc1 = 1.0 / (1.0 - (beta1**step_t))
                    inv_bc2 = 1.0 / (1.0 - (beta2**step_t))
                    ptrs_dev, sizes_dev, max_n = self._get_batched_ptr_tables(
                        group_idx + 100000, dev, items
                    )
                    block = 1024
                    grid = (triton.cdiv(max_n, block), n_t)
                    _plain_adamw_batched_scaled_kernel[grid](
                        ptrs_dev,
                        sizes_dev,
                        cs,
                        n_t,
                        beta1,
                        beta2,
                        inv_bc1,
                        inv_bc2,
                        eps,
                        lr,
                        wd_factor,
                        HAS_WD=has_wd,
                        BLOCK=block,
                        num_warps=8,
                    )
                    if (
                        not grp_caut
                        and not grp_cwd
                        and len(items) == len(params)
                        and len(plain_by_dev) == 1
                        and not triton_caut_by_dev_step
                        and all(
                            p.grad is not None and g_i.data_ptr() == p.grad.data_ptr()
                            for p, g_i in zip(params, gs)
                        )
                    ):
                        self._fast_group_cache[group_idx] = {
                            "kind": "plain",
                            "device": dev,
                            "n_params": len(params),
                            "n_t": n_t,
                            "ptrs_dev": ptrs_dev,
                            "sizes_dev": sizes_dev,
                            "max_n": max_n,
                            "p_data": ps,
                            "ms": ms,
                            "vs": vs,
                            "states": [self.state[p] for p in params],
                            "p_ptrs": tuple(p.data_ptr() for p in params),
                            "g_ptrs": tuple(g_i.data_ptr() for g_i in gs),
                        }
                elif (
                    cs is None
                    and dev.type == "cuda"
                    and hasattr(torch, "_fused_adamw_")
                    and all(
                        same_flat_layout(p_i, g_i)
                        and same_flat_layout(p_i, m_i)
                        and same_flat_layout(p_i, v_i)
                        for p_i, g_i, m_i, v_i in items
                    )
                ):
                    step_dev = self._get_step_scalar_dev(dev, step_t)
                    torch._fused_adamw_(
                        ps,
                        gs,
                        ms,
                        vs,
                        [],
                        [step_dev] * len(ps),
                        lr=lr,
                        beta1=beta1,
                        beta2=beta2,
                        weight_decay=wd,
                        eps=eps,
                        amsgrad=False,
                        maximize=False,
                    )
                    # Populate fast steady-state cache if whole group hit single fused plain AdamW
                    if (
                        not grp_caut
                        and not grp_cwd
                        and len(items) == len(params)
                        and len(plain_by_dev) == 1
                        and not triton_caut_by_dev_step
                        and all(
                            p.grad is not None and g_i.data_ptr() == p.grad.data_ptr()
                            for p, g_i in zip(params, gs)
                        )
                    ):
                        self._fast_group_cache[group_idx] = {
                            "kind": "plain",
                            "device": dev,
                            "n_params": len(params),
                            "p_data": ps,
                            "ms": ms,
                            "vs": vs,
                            "states": [self.state[p] for p in params],
                            "p_ptrs": tuple(p.data_ptr() for p in params),
                            "g_ptrs": tuple(g_i.data_ptr() for g_i in gs),
                        }
                else:
                    inv_bc1 = 1.0 / (1.0 - (beta1**step_t))
                    inv_bc2 = 1.0 / (1.0 - (beta2**step_t))
                    gs_eff = [_safe_scale_tensor(g, cs) for g in gs] if cs is not None else gs
                    torch._foreach_mul_(ms, beta1)
                    torch._foreach_add_(ms, gs_eff, alpha=1.0 - beta1)
                    torch._foreach_mul_(vs, beta2)
                    torch._foreach_addcmul_(vs, gs_eff, gs_eff, value=1.0 - beta2)
                    denom = torch._foreach_mul(vs, inv_bc2)
                    torch._foreach_sqrt_(denom)
                    torch._foreach_add_(denom, eps)
                    if has_wd:
                        torch._foreach_mul_(ps, wd_factor)
                    torch._foreach_addcdiv_(ps, ms, denom, value=-lr * inv_bc1)

            # Zero-sync 2-launch batched Triton C-AdamW + CWD across all CUDA FP32 ndim>=2 tensors
            for (dev, step_t), items in triton_caut_by_dev_step.items():
                n_t = len(items)
                inv_bc1 = 1.0 / (1.0 - (beta1**step_t))
                inv_bc2 = 1.0 / (1.0 - (beta2**step_t))
                ptrs_dev, sizes_dev, max_n = self._get_batched_ptr_tables(group_idx, dev, items)
                cnt_buf = self._get_cnt_buf(dev, 2 * n_t)
                use_cs_dev = cs is not None and cs.device == dev
                cs_arg = cs if use_cs_dev and cs is not None else cnt_buf
                block = 1024
                grid = (triton.cdiv(max_n, block), n_t)
                _cadamw_batched_pass1_kernel[grid](
                    ptrs_dev,
                    sizes_dev,
                    cnt_buf,
                    cs_arg,
                    n_t,
                    beta1,
                    beta2,
                    inv_bc1,
                    inv_bc2,
                    eps,
                    HAS_CLIP_SCALE=use_cs_dev,
                    BLOCK=block,
                    num_warps=8,
                )
                _cadamw_batched_pass2_kernel[grid](
                    ptrs_dev,
                    sizes_dev,
                    cnt_buf,
                    cs_arg,
                    n_t,
                    inv_bc1,
                    inv_bc2,
                    eps,
                    lr,
                    wd_factor,
                    caut_cap,
                    HAS_WD=has_wd,
                    CAUTIOUS_WD=grp_cwd,
                    HAS_CLIP_SCALE=use_cs_dev,
                    BLOCK=block,
                    num_warps=8,
                )
                if (
                    grp_caut
                    and len(triton_caut_src_g_ptrs) == len(params)
                    and len(triton_caut_by_dev_step) == 1
                    and not plain_by_dev
                    and all(
                        p.grad is not None and g_ptr == p.grad.data_ptr()
                        for p, (_, g_ptr) in zip(params, triton_caut_src_g_ptrs)
                    )
                ):
                    self._fast_group_cache[group_idx] = {
                        "kind": "caut",
                        "device": dev,
                        "n_params": len(params),
                        "n_t": n_t,
                        "ptrs_dev": ptrs_dev,
                        "sizes_dev": sizes_dev,
                        "max_n": max_n,
                        "states": [self.state[p] for p in params],
                        "p_ptrs": tuple(p.data_ptr() for p in params),
                        "g_ptrs": tuple(g_ptr for _, g_ptr in triton_caut_src_g_ptrs),
                    }

        return loss


class _MultiSyncHandle:
    """Combines multiple async parameter-sync handles into one `.wait()` boundary."""

    def __init__(self, handles: list[Any]) -> None:
        self._handles = [h for h in handles if h is not None]
        self._waited = False

    @torch.no_grad()
    def wait(self) -> None:
        if self._waited:
            return
        self._waited = True
        for h in self._handles:
            h.wait()


class _CompositeAuxOptimizer:
    """Combines primary aux optimizer (`CautiousAdamW`) + optional Pre/Post-Trunk 4D-Conv NorMuon
    + optional Whole-Tensor FP32 GMoE Expert ZeRO-1 sync.

    In Gen 7 (`W3-1c`) split mode (and/or Gen 12 GMoE expert ZeRO-1):
      - **Phase 1 (`step_pre_trunk`, on `main_stream` || high-priority `aux_side_stream`):**
        Runs `CautiousAdamW` (incl. owned FP32 GMoE experts) || replicated `pre_aux_conv_opt`
        (`15` tiny stem/corr params) with **ZERO NCCL collectives** on `main_stream`!
      - **Phase 2 (`step_post_trunk_async`, on `side_stream`/`opt_stream`):**
        Runs 8-way ZeRO-1 sharded `post_aux_conv_opt` + `"aux_conv"` BF16 AG and/or
        `"gmoe_experts"` BF16 AG (waiting `_ev_cadamw_done` first so owned FP32 expert updates
        are 100% visible) hidden behind `stem` forward!
    In legacy unsplit mode (`has_post_trunk == False`):
      - `step_pre_trunk` / `step_with_sync` runs `CautiousAdamW` || `aux_conv_opt` + `"aux_conv"` AG.
    """

    def __init__(
        self,
        sub_optimizers: list[torch.optim.Optimizer],
        *,
        aux_adam_opt: torch.optim.Optimizer | None = None,
        aux_conv_opt: torch.optim.Optimizer | None = None,
        pre_aux_conv_opt: torch.optim.Optimizer | None = None,
        post_aux_conv_opt: torch.optim.Optimizer | None = None,
        post_aux_expert_opt: torch.optim.Optimizer | None = None,
        aux_conv_sharding: ShardingPlan | None = None,
        gmoe_expert_sharding: ShardingPlan | None = None,
        gmoe_expert_parent_params: list[nn.Parameter] | None = None,
    ) -> None:
        self.sub_optimizers = list(sub_optimizers)
        self.post_aux_conv_opt = post_aux_conv_opt
        self.post_aux_expert_opt = post_aux_expert_opt
        if pre_aux_conv_opt is not None:
            self.pre_aux_conv_opt: torch.optim.Optimizer | None = pre_aux_conv_opt
        elif post_aux_conv_opt is None:
            self.pre_aux_conv_opt = aux_conv_opt
        else:
            self.pre_aux_conv_opt = None
        if aux_adam_opt is not None:
            self.aux_adam_opt: torch.optim.Optimizer | None = aux_adam_opt
        else:
            self.aux_adam_opt = next(
                (
                    opt
                    for opt in self.sub_optimizers
                    if opt not in (self.pre_aux_conv_opt, self.post_aux_conv_opt, self.post_aux_expert_opt)
                ),
                None,
            )
        self.aux_conv_opt = (
            post_aux_conv_opt if post_aux_conv_opt is not None else (aux_conv_opt or self.pre_aux_conv_opt)
        )
        self.aux_conv_sharding = aux_conv_sharding
        self.gmoe_expert_sharding = gmoe_expert_sharding
        if gmoe_expert_parent_params is not None:
            self.gmoe_expert_parent_params: list[nn.Parameter] = list(gmoe_expert_parent_params)
        elif gmoe_expert_sharding is not None and getattr(gmoe_expert_sharding, "parent_params", None):
            self.gmoe_expert_parent_params = list(gmoe_expert_sharding.parent_params)
        elif gmoe_expert_sharding is not None:
            self.gmoe_expert_parent_params = [s.param for s in gmoe_expert_sharding.all_specs]
        else:
            self.gmoe_expert_parent_params = []
        self.has_post_trunk: bool = (
            (self.post_aux_conv_opt is not None)
            or (self.post_aux_expert_opt is not None)
            or (self.gmoe_expert_sharding is not None and int(self.gmoe_expert_sharding.world_size) > 1)
        )
        self._aux_side_stream: torch.cuda.Stream | None = None
        self._ev_aux_start: torch.cuda.Event | None = None
        self._ev_cadamw_done: torch.cuda.Event | None = None
        self._ev_cadamw_recorded: bool = False
        self._refresh_param_groups()

    def _bind_expert_slice_grads(self) -> None:
        """Bind zero-copy `parent.grad[e0:e1]` views onto Dim-0 sliced expert params before stepping."""
        if self.post_aux_expert_opt is None:
            return
        for grp in self.post_aux_expert_opt.param_groups:
            for p in grp["params"]:
                parent = getattr(p, "_gmoe_parent_param", None)
                sr = getattr(p, "_gmoe_slice_range", None)
                if parent is not None and sr is not None:
                    pg = parent.grad
                    p.grad = None if pg is None else pg[sr[0] : sr[1]]

    @property
    def param_groups(self) -> list[dict[str, Any]]:
        """Dynamically return live sub-optimizer `param_groups` dicts (never orphaned across `load_state_dict`)."""
        groups: list[dict[str, Any]] = []
        for opt in self.sub_optimizers:
            for g in opt.param_groups:
                g.setdefault("base_lr", float(g["lr"]))
                groups.append(g)
        return groups

    def _refresh_param_groups(self) -> list[dict[str, Any]]:
        for opt in self.sub_optimizers:
            fn = getattr(opt, "_refresh_param_groups", None)
            if callable(fn):
                fn()
        return self.param_groups

    def set_fused_clip_scale(self, clip_scale: torch.Tensor | None) -> None:
        for opt in self.sub_optimizers:
            fn = getattr(opt, "set_fused_clip_scale", None)
            if callable(fn):
                fn(clip_scale)

    def record_post_trunk_grad_stream(self, stream: torch.cuda.Stream) -> None:
        """Record deferred `opt_stream`/`side_stream` ownership for Phase-2 aux gradients."""
        if self.post_aux_conv_opt is not None:
            for grp in self.post_aux_conv_opt.param_groups:
                for p in grp["params"]:
                    if p.grad is not None and p.grad.is_cuda:
                        p.grad.record_stream(stream)
        if self.post_aux_expert_opt is not None:
            seen: set[int] = set()
            for grp in self.post_aux_expert_opt.param_groups:
                for p in grp["params"]:
                    owner_p = getattr(p, "_gmoe_parent_param", p)
                    if id(owner_p) not in seen and owner_p.grad is not None and owner_p.grad.is_cuda:
                        seen.add(id(owner_p))
                        owner_p.grad.record_stream(stream)

    def zero_grad_pre_trunk_only(self, set_to_none: bool = True) -> None:
        """Clear ONLY Phase-1 (`CautiousAdamW` + `pre_aux_conv_opt`) gradients.

        Leaves Phase-2 (`post_aux_conv_opt` + `post_aux_expert_opt` / sharded expert) grads
        intact while deferred `side_stream`/`opt_stream` steps are in flight!
        """
        for opt in (self.aux_adam_opt, self.pre_aux_conv_opt):
            if opt is not None:
                opt.zero_grad(set_to_none=set_to_none)
        if (
            self.post_aux_conv_opt is None
            and self.aux_conv_sharding is not None
            and self.aux_conv_sharding.world_size > 1
        ):
            for spec in self.aux_conv_sharding.all_specs:
                if set_to_none:
                    spec.param.grad = None
                elif spec.param.grad is not None:
                    spec.param.grad.zero_()
        if (
            self.post_aux_expert_opt is None
            and self.gmoe_expert_sharding is not None
            and int(self.gmoe_expert_sharding.world_size) > 1
        ):
            for p in self.gmoe_expert_parent_params:
                if set_to_none:
                    p.grad = None
                elif p.grad is not None:
                    p.grad.zero_()

    def zero_grad_post_trunk(self, set_to_none: bool = True) -> None:
        """Clear ONLY Phase-2 (`post_aux_conv_opt` + `post_aux_expert_opt` + sharded) gradients."""
        if self.post_aux_conv_opt is not None:
            self.post_aux_conv_opt.zero_grad(set_to_none=set_to_none)
        if (
            self.post_aux_conv_opt is not None
            and self.aux_conv_sharding is not None
            and self.aux_conv_sharding.world_size > 1
        ):
            for spec in self.aux_conv_sharding.all_specs:
                if set_to_none:
                    spec.param.grad = None
                elif spec.param.grad is not None:
                    spec.param.grad.zero_()
        if self.post_aux_expert_opt is not None:
            self.post_aux_expert_opt.zero_grad(set_to_none=set_to_none)
            for p in self.gmoe_expert_parent_params:
                if set_to_none:
                    p.grad = None
                elif p.grad is not None:
                    p.grad.zero_()

    def zero_grad(self, set_to_none: bool = True) -> None:
        for opt in self.sub_optimizers:
            opt.zero_grad(set_to_none=set_to_none)
        if self.aux_conv_sharding is not None and self.aux_conv_sharding.world_size > 1:
            for spec in self.aux_conv_sharding.all_specs:
                if set_to_none:
                    spec.param.grad = None
                elif spec.param.grad is not None:
                    spec.param.grad.zero_()
        for p in self.gmoe_expert_parent_params:
            if set_to_none:
                p.grad = None
            elif p.grad is not None:
                p.grad.zero_()

    def close(self) -> None:
        for opt in self.sub_optimizers:
            if hasattr(opt, "close"):
                opt.close()

    def on_precision_switch(self, *args: Any, **kwargs: Any) -> int:
        refreshed = 0
        for opt in self.sub_optimizers:
            fn = getattr(opt, "on_precision_switch", None) or getattr(opt, "request_refresh", None)
            if callable(fn):
                res = fn(*args, **kwargs)
                if isinstance(res, int):
                    refreshed += res
        return refreshed

    request_refresh = on_precision_switch

    def _launch_aux_conv_sync_async(
        self,
        *,
        conv_opt: torch.optim.Optimizer | None,
        sharding: Any | None,
        do_sync: bool,
    ) -> Any | None:
        from second_opt.distributed import SplitPhaseShardingPlan

        want_aux_sync = bool(
            do_sync
            and self.aux_conv_sharding is not None
            and self.aux_conv_sharding.world_size > 1
        )
        if not want_aux_sync:
            return None
        if isinstance(sharding, SplitPhaseShardingPlan) and sharding.has_aux_conv:
            aux_packed = bool(getattr(conv_opt, "_sendbuf_packed_this_step", False))
            return sharding.sync_phase_async(
                "aux_conv",
                skip_pack=aux_packed,
                comm_dtype=sharding.default_comm_dtype,
            )
        if self.aux_conv_sharding is not None:
            return self.aux_conv_sharding.sync_parameters_async()
        return None

    def _launch_gmoe_expert_sync_async(
        self,
        *,
        sharding: Any | None,
        do_sync: bool,
    ) -> Any | None:
        from second_opt.distributed import SplitPhaseShardingPlan

        want_exp_sync = bool(
            do_sync
            and self.gmoe_expert_sharding is not None
            and int(self.gmoe_expert_sharding.world_size) > 1
        )
        if not want_exp_sync or self.gmoe_expert_sharding is None:
            return None
        if (
            self.post_aux_expert_opt is None
            and self._ev_cadamw_recorded
            and self._ev_cadamw_done is not None
            and torch.cuda.is_available()
        ):
            dev = next(
                (s.param.device for s in self.gmoe_expert_sharding.all_specs if s.param.is_cuda),
                None,
            )
            if dev is not None:
                torch.cuda.current_stream(device=dev).wait_event(self._ev_cadamw_done)
        if isinstance(sharding, SplitPhaseShardingPlan) and sharding.has_gmoe_experts:
            return sharding.sync_phase_async(
                "gmoe_experts",
                skip_pack=False,
                comm_dtype=sharding.default_comm_dtype,
            )
        return self.gmoe_expert_sharding.sync_parameters_async(comm_dtype=torch.bfloat16)

    @torch.no_grad()
    def step_pre_trunk(
        self,
        *,
        sharding: Any | None = None,
        do_sync: bool = True,
    ) -> None:
        """Phase 1: run `CautiousAdamW` (high-prio `aux_side_stream`) || `pre_aux_conv_opt` (`main_stream`).

        When `has_post_trunk` is True (`W3-1c` / GMoE expert ZeRO-1), executes ZERO NCCL collectives
        on `main_stream`!
        """
        adam_opt = self.aux_adam_opt
        pre_opt = self.pre_aux_conv_opt
        sync_conv_here = self.post_aux_conv_opt is None
        self._ev_cadamw_recorded = False

        if (
            adam_opt is not None
            and pre_opt is not None
            and torch.cuda.is_available()
            and not torch.cuda.is_current_stream_capturing()
        ):
            dev = next(
                (p.device for g in self.param_groups for p in g["params"] if p.is_cuda),
                None,
            )
            if dev is not None:
                main_stream = torch.cuda.current_stream(device=dev)
                if self._aux_side_stream is None or self._aux_side_stream.device != dev:
                    try:
                        self._aux_side_stream = torch.cuda.Stream(device=dev, priority=-1)
                    except Exception:
                        self._aux_side_stream = torch.cuda.Stream(device=dev)
                    self._ev_aux_start = torch.cuda.Event()
                    self._ev_cadamw_done = torch.cuda.Event()
                assert self._ev_aux_start is not None and self._ev_cadamw_done is not None
                self._ev_aux_start.record(main_stream)
                self._aux_side_stream.wait_event(self._ev_aux_start)
                with torch.cuda.stream(self._aux_side_stream):
                    adam_opt.step()
                    self._ev_cadamw_done.record(self._aux_side_stream)
                    self._ev_cadamw_recorded = True
                pre_opt.step()
                if sync_conv_here:
                    h = self._launch_aux_conv_sync_async(
                        conv_opt=pre_opt, sharding=sharding, do_sync=do_sync
                    )
                    if h is not None:
                        h.wait()
                main_stream.wait_event(self._ev_cadamw_done)
                return

        if adam_opt is not None:
            adam_opt.step()
            if torch.cuda.is_available() and not torch.cuda.is_current_stream_capturing():
                dev = next(
                    (p.device for g in adam_opt.param_groups for p in g["params"] if p.is_cuda),
                    None,
                )
                if dev is not None:
                    if self._ev_cadamw_done is None:
                        self._ev_cadamw_done = torch.cuda.Event()
                    self._ev_cadamw_done.record(torch.cuda.current_stream(device=dev))
                    self._ev_cadamw_recorded = True
        if pre_opt is not None:
            pre_opt.step()
        if sync_conv_here:
            h = self._launch_aux_conv_sync_async(
                conv_opt=pre_opt, sharding=sharding, do_sync=do_sync
            )
            if h is not None:
                h.wait()

    @torch.no_grad()
    def step_post_trunk_async(
        self,
        *,
        sharding: Any | None = None,
        do_sync: bool = True,
    ) -> Any | None:
        """Phase 2: run sharded `post_aux_conv_opt` + `post_aux_expert_opt` on current stream (`side_stream`/`opt_stream`) + async AGs."""
        handles: list[Any] = []
        if self.post_aux_conv_opt is not None:
            self.post_aux_conv_opt.step()
            h_conv = self._launch_aux_conv_sync_async(
                conv_opt=self.post_aux_conv_opt, sharding=sharding, do_sync=do_sync
            )
            if h_conv is not None:
                handles.append(h_conv)
        if self.post_aux_expert_opt is not None:
            self._bind_expert_slice_grads()
            self.post_aux_expert_opt.step()
        h_exp = self._launch_gmoe_expert_sync_async(sharding=sharding, do_sync=do_sync)
        if h_exp is not None:
            handles.append(h_exp)
        if not handles:
            return None
        if len(handles) == 1:
            return handles[0]
        return _MultiSyncHandle(handles)

    @torch.no_grad()
    def step_with_sync(
        self,
        *,
        sharding: Any | None = None,
        do_sync: bool = True,
    ) -> None:
        """Run full Phase 1 (+ Phase 2 if split) synchronously on current stream."""
        self.step_pre_trunk(sharding=sharding, do_sync=do_sync)
        if self.has_post_trunk:
            h = self.step_post_trunk_async(sharding=sharding, do_sync=do_sync)
            if h is not None:
                h.wait()

    @torch.no_grad()
    def step(self, closure: Callable[[], Any] | None = None) -> None:
        if closure is not None:
            with torch.enable_grad():
                closure()
        self.step_with_sync(sharding=None, do_sync=True)

    def state_dict(self) -> dict[str, Any]:
        return {"sub_optimizers": [opt.state_dict() for opt in self.sub_optimizers]}

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        sub_states = state_dict.get("sub_optimizers", [])
        if len(sub_states) != len(self.sub_optimizers):
            raise ValueError(
                f"_CompositeAuxOptimizer expected {len(self.sub_optimizers)} sub-states, "
                f"got {len(sub_states)}"
            )
        for opt, st in zip(self.sub_optimizers, sub_states):
            _load_state_dict_preserving_groups(opt, st)
        self._refresh_param_groups()


class _RefreshableHybridOptimizer(HybridOptimizer):
    """HybridOptimizer subclass forwarding `on_precision_switch()` / `request_refresh()`."""

    def on_precision_switch(self, *args: Any, **kwargs: Any) -> int:
        return super().on_precision_switch(*args, **kwargs)

    request_refresh = on_precision_switch


def resolve_aux_opt_kwargs(
    kwargs: dict[str, Any],
    *,
    default_aux_opt_mode: str = "adamw",
    default_aux_conv_normuon: bool = False,
    default_aux_conv_ns_mode: str | None = None,
    default_aux_conv_ns_steps: int = 5,
    default_aux_conv_ns_precond: str = "none",
    default_aux_conv_scale_mode: str = "mup_okls",
    default_aux_corr_lr_scale: float = 1.0,
) -> dict[str, Any]:
    """Parse shared auxiliary optimizer kwargs (including CLI aliases) across all optimizer builders."""
    raw_aux_betas = kwargs.get("aux_betas", (0.9, 0.95))
    aux_betas = (float(raw_aux_betas[0]), float(raw_aux_betas[1]))
    aux_eps = float(kwargs.get("aux_eps", 1e-8))

    if "aux_opt_mode" in kwargs:
        aux_opt_mode = str(kwargs["aux_opt_mode"]).lower()
    elif "aux_cautious" in kwargs:
        aux_opt_mode = "cautious_adamw" if bool(kwargs["aux_cautious"]) else "adamw"
    else:
        aux_opt_mode = str(default_aux_opt_mode).lower()

    aux_conv_normuon = bool(
        kwargs.get(
            "aux_conv_normuon",
            kwargs.get("conv_normuon", default_aux_conv_normuon),
        )
    )
    aux_conv_lr_raw = kwargs.get("aux_conv_lr", None)
    aux_conv_lr = None if aux_conv_lr_raw is None else float(aux_conv_lr_raw)
    fallback_conv_ns_mode = (
        default_aux_conv_ns_mode
        if default_aux_conv_ns_mode is not None
        else str(kwargs.get("ns_mode", "jordan"))
    )
    aux_corr_lr_scale = float(
        kwargs.get("aux_corr_lr_scale", kwargs.get("corr_lr_scale", default_aux_corr_lr_scale))
    )
    router_lr_raw = kwargs.get("router_lr", kwargs.get("gmoe_router_lr", None))
    router_lr = None if router_lr_raw is None else float(router_lr_raw)
    expert_wd_raw = kwargs.get("expert_wd", kwargs.get("gmoe_expert_wd", None))
    expert_wd = None if expert_wd_raw is None else float(expert_wd_raw)
    expert_lr_raw = kwargs.get("expert_lr", kwargs.get("gmoe_expert_lr", None))
    expert_lr = None if expert_lr_raw is None else float(expert_lr_raw)
    return {
        "aux_betas": aux_betas,
        "aux_eps": aux_eps,
        "aux_opt_mode": aux_opt_mode,
        "aux_caut_cap": float(kwargs.get("aux_caut_cap", 2.5)),
        "aux_cautious_wd": bool(kwargs.get("aux_cautious_wd", True)),
        "aux_conv_normuon": aux_conv_normuon,
        "aux_conv_lr": aux_conv_lr,
        "aux_conv_wd": float(kwargs.get("aux_conv_wd", 0.04)),
        "aux_conv_ns_mode": str(kwargs.get("aux_conv_ns_mode", fallback_conv_ns_mode)),
        "aux_conv_ns_steps": int(kwargs.get("aux_conv_ns_steps", default_aux_conv_ns_steps)),
        "aux_conv_ns_precond": str(
            kwargs.get("aux_conv_ns_precond", default_aux_conv_ns_precond)
        ),
        "aux_conv_scale_mode": str(
            kwargs.get("aux_conv_scale_mode", default_aux_conv_scale_mode)
        ),
        "aux_conv_nesterov_alpha": float(
            kwargs.get("aux_conv_nesterov_alpha", kwargs.get("nesterov_alpha", 1.0))
        ),
        "aux_corr_lr_scale": aux_corr_lr_scale,
        "aux_conv_max_padded_buckets": int(kwargs.get("aux_conv_max_padded_buckets", 4)),
        "aux_conv_use_cudagraph": bool(kwargs.get("aux_conv_use_cudagraph", True)),
        "aux_use_cudagraph": bool(
            kwargs.get("aux_use_cudagraph", kwargs.get("use_cudagraph", True))
        ),
        "shard_aux_conv": bool(kwargs.get("shard_aux_conv", True)),
        "split_aux_conv_pre_post": (
            None
            if kwargs.get("split_aux_conv_pre_post", None) is None
            else bool(kwargs["split_aux_conv_pre_post"])
        ),
        "pre_aux_conv_ns_mode": kwargs.get("pre_aux_conv_ns_mode", None),
        "router_lr": router_lr,
        "expert_wd": expert_wd,
        "expert_lr": expert_lr,
        "shard_gmoe_experts": bool(kwargs.get("shard_gmoe_experts", True)),
        "gmoe_expert_slice_mode": str(kwargs.get("gmoe_expert_slice_mode", "auto")),
        "split_post_aux_experts": bool(kwargs.get("split_post_aux_experts", True)),
    }


def build_hybrid_matrix_optimizer(
    matrix_opt: Any,
    partition: ParameterPartition,
    sharding: ShardingPlan | None,
    *,
    aux_lr: float,
    embed_weight_decay: float,
    aux_betas: tuple[float, float] = (0.9, 0.95),
    aux_eps: float = 1e-8,
    shard_optimizer: bool = True,
    handles_own_sync: bool = False,
    aux_opt_mode: str = "adamw",
    aux_caut_cap: float = 2.5,
    aux_cautious_wd: bool = True,
    aux_conv_normuon: bool = False,
    aux_conv_lr: float | None = None,
    aux_conv_wd: float = 0.04,
    aux_conv_ns_mode: str = "jordan",
    aux_conv_ns_steps: int = 5,
    aux_conv_ns_precond: str = "none",
    aux_conv_scale_mode: str = "mup_okls",
    aux_conv_nesterov_alpha: float = 1.0,
    aux_corr_lr_scale: float = 1.0,
    aux_conv_max_padded_buckets: int = 4,
    aux_conv_use_cudagraph: bool = True,
    aux_use_cudagraph: bool = True,
    shard_aux_conv: bool = True,
    split_aux_conv_pre_post: bool | None = None,
    pre_aux_conv_ns_mode: str | None = None,
    router_lr: float | None = None,
    expert_wd: float | None = None,
    expert_lr: float | None = None,
    shard_gmoe_experts: bool = True,
    gmoe_expert_slice_mode: str = "auto",
    split_post_aux_experts: bool = True,
) -> HybridOptimizer:
    """Wrap a custom 2D-matrix optimizer with auxiliary AdamW / C-AdamW+CWD (+ optional 4D-Conv NorMuon & GMoE ZeRO-1)."""
    conv_normuon_named: list[tuple[str, nn.Parameter]] = []
    effective_partition = partition
    if aux_conv_normuon and partition.embedding_params:
        rem_emb: list[tuple[str, nn.Parameter]] = []
        for pname, p in partition.embedding_params:
            if _is_aux_conv_normuon_eligible(pname, p):
                conv_normuon_named.append((pname, p))
            else:
                rem_emb.append((pname, p))
        if conv_normuon_named:
            effective_partition = ParameterPartition(
                matrix_params=partition.matrix_params,
                embedding_params=rem_emb,
                norm_params=partition.norm_params,
            )

    aux_groups = build_aux_param_groups(
        effective_partition,
        lr=aux_lr,
        embed_weight_decay=embed_weight_decay,
        router_lr=router_lr,
        expert_wd=expert_wd,
        expert_lr=expert_lr,
    )

    # FP32 Expert ZeRO-1 (`experts.{w1,w2}`): layer-contiguous when uniform, else Dim-0 contiguous
    # expert-slice sharding (1.000x exact balance on H2-K4 & H4-K4!). Splits `aux_experts` into
    # Phase-2 `post_aux_expert_opt` so `main_stream` Phase-1 `opt` stays at 0.3 ms (Dense parity)!
    gmoe_expert_named = [
        (pname, p)
        for pname, p in effective_partition.embedding_params
        if bool(getattr(p, "_gmoe_expert_param", False))
    ]
    gmoe_expert_sharding: ShardingPlan | None = None
    gmoe_expert_parent_params: list[nn.Parameter] = [p for _, p in gmoe_expert_named]
    post_expert_groups: list[dict[str, Any]] = []
    if (
        shard_gmoe_experts
        and shard_optimizer
        and not handles_own_sync
        and sharding is not None
        and int(sharding.world_size) > 1
        and gmoe_expert_named
    ):
        from second_opt.distributed import (
            build_gmoe_expert_sharding_plan,
            register_gmoe_expert_sharding,
        )

        expert_specs = [
            MatrixParamSpec(
                name=pname,
                param=p,
                layer_idx=int(getattr(p, "_gmoe_layer_idx", 0)),
                role=pname.rsplit(".", 1)[-1],
            )
            for pname, p in gmoe_expert_named
        ]
        gmoe_expert_sharding = build_gmoe_expert_sharding_plan(
            expert_specs,
            rank=int(sharding.rank),
            world_size=int(sharding.world_size),
            all_gather_op=getattr(sharding, "_all_gather_op", None),
            slice_mode=str(gmoe_expert_slice_mode),
        )
        register_gmoe_expert_sharding(sharding, gmoe_expert_sharding)

        all_parent_ids = {id(p) for _, p in gmoe_expert_named}
        if gmoe_expert_sharding.is_dim0_sliced:
            owned_slice_by_parent: dict[int, nn.Parameter] = {}
            for s in gmoe_expert_sharding.owned_specs:
                par = getattr(s.param, "_gmoe_parent_param", None)
                if par is not None:
                    owned_slice_by_parent[id(par)] = s.param
            sharded_aux_groups: list[dict[str, Any]] = []
            for g in aux_groups:
                non_exp = [p for p in g["params"] if id(p) not in all_parent_ids]
                exp_slices = [
                    owned_slice_by_parent[id(p)]
                    for p in g["params"]
                    if id(p) in owned_slice_by_parent
                ]
                if exp_slices:
                    eg = dict(g)
                    eg["params"] = exp_slices
                    post_expert_groups.append(eg)
                if non_exp:
                    g["params"] = non_exp
                    sharded_aux_groups.append(g)
            aux_groups = sharded_aux_groups
        else:
            owned_expert_ids = {id(s.param) for s in gmoe_expert_sharding.owned_specs}
            sharded_aux_groups = []
            for g in aux_groups:
                non_exp = [p for p in g["params"] if id(p) not in all_parent_ids]
                owned_exp = [p for p in g["params"] if id(p) in owned_expert_ids]
                if split_post_aux_experts:
                    if owned_exp:
                        eg = dict(g)
                        eg["params"] = owned_exp
                        post_expert_groups.append(eg)
                    if non_exp:
                        g["params"] = non_exp
                        sharded_aux_groups.append(g)
                else:
                    kept = non_exp + owned_exp
                    if kept:
                        g["params"] = kept
                        sharded_aux_groups.append(g)
            aux_groups = sharded_aux_groups

    mode = str(aux_opt_mode).lower()

    def _build_adam_like_opt(groups: list[dict[str, Any]]) -> torch.optim.Optimizer | None:
        if not groups:
            return None
        if mode in ("adamw", "default", "standard"):
            use_fused = bool(
                torch.cuda.is_available()
                and all(p.is_cuda for g in groups for p in g["params"])
            )
            return torch.optim.AdamW(groups, betas=aux_betas, eps=aux_eps, fused=use_fused)
        if mode in ("cautious_adamw", "c_adamw", "cadamw"):
            for g in groups:
                gname = str(g.get("group_name", ""))
                no_caut = gname in (
                    "aux_norms",
                    "aux_lr_scaled",
                    "aux_siren_pos",
                    "aux_no_wd",
                    "aux_router",
                )
                caut = bool(g.get("cautious", not no_caut))
                g["cautious"] = caut
                g["cautious_wd"] = (
                    bool(g.get("cautious_wd", bool(aux_cautious_wd) and caut))
                    and (float(g.get("weight_decay", 0.0)) > 0.0)
                )
                g["caut_cap"] = float(aux_caut_cap)
            return CautiousAdamW(
                groups,
                lr=aux_lr,
                betas=aux_betas,
                eps=aux_eps,
                cautious=True,
                cautious_wd=aux_cautious_wd,
                caut_cap=aux_caut_cap,
                use_cudagraph=aux_use_cudagraph,
            )
        raise ValueError(
            f"Unknown aux_opt_mode {aux_opt_mode!r}. Expected 'adamw' or 'cautious_adamw'."
        )

    aux_adam_opt: torch.optim.Optimizer | None = _build_adam_like_opt(aux_groups)
    post_aux_expert_opt: torch.optim.Optimizer | None = _build_adam_like_opt(post_expert_groups)

    aux_opt: Any = aux_adam_opt
    if conv_normuon_named:
        from second_opt.distributed import build_sharding_plan
        from second_opt.optimizers.muon import NorMuonOptimizer

        eff_conv_lr = float(1.0e-3 if aux_conv_lr is None else aux_conv_lr)
        corr_scale = float(aux_corr_lr_scale)
        if corr_scale <= 0.0:
            raise ValueError(f"aux_corr_lr_scale must be > 0, got {corr_scale}")

        def _make_conv_groups(named_subset: list[tuple[str, nn.Parameter]]) -> list[dict[str, Any]]:
            groups: list[dict[str, Any]] = []
            if not math.isclose(corr_scale, 1.0, rel_tol=0.0, abs_tol=1e-12):
                base_params = [p for n, p in named_subset if not _is_aux_corr_lr_scaled(n)]
                corr_params = [p for n, p in named_subset if _is_aux_corr_lr_scaled(n)]
                if base_params:
                    groups.append(
                        {
                            "params": base_params,
                            "lr": eff_conv_lr,
                            "base_lr": eff_conv_lr,
                            "weight_decay": float(aux_conv_wd),
                            "group_name": "aux_conv_normuon",
                            "is_aux": True,
                        }
                    )
                if corr_params:
                    eff_corr_lr = eff_conv_lr * corr_scale
                    groups.append(
                        {
                            "params": corr_params,
                            "lr": eff_corr_lr,
                            "base_lr": eff_corr_lr,
                            "weight_decay": float(aux_conv_wd),
                            "group_name": "aux_corr_normuon",
                            "is_aux": True,
                        }
                    )
            elif named_subset:
                groups.append(
                    {
                        "params": [p for _, p in named_subset],
                        "lr": eff_conv_lr,
                        "base_lr": eff_conv_lr,
                        "weight_decay": float(aux_conv_wd),
                        "group_name": "aux_conv_normuon",
                        "is_aux": True,
                    }
                )
            return groups

        def _build_conv_opt(
            named_subset: list[tuple[str, nn.Parameter]],
            *,
            ns_mode: str,
            ns_steps: int,
            max_buckets: int,
        ) -> NorMuonOptimizer:
            return NorMuonOptimizer(
                _make_conv_groups(named_subset),
                lr=eff_conv_lr,
                momentum=0.95,
                beta2=0.95,
                nesterov=True,
                nesterov_alpha=float(aux_conv_nesterov_alpha),
                weight_decay=float(aux_conv_wd),
                ns_steps=int(ns_steps),
                ns_mode=str(ns_mode),
                ns_precond=str(aux_conv_ns_precond),
                scale_mode=str(aux_conv_scale_mode),
                mup_gamma=0.5,
                cautious_wd=True,
                adamc_wd=True,
                max_padded_buckets=int(max_buckets),
                use_cudagraph=bool(aux_conv_use_cudagraph),
                profile_timings=False,
            )

        want_sharded_conv = bool(
            shard_aux_conv
            and shard_optimizer
            and not handles_own_sync
            and sharding is not None
            and int(sharding.world_size) > 1
        )
        pre_conv_named = [(n, p) for n, p in conv_normuon_named if not _is_post_trunk_aux_conv(n)]
        post_conv_named = [(n, p) for n, p in conv_normuon_named if _is_post_trunk_aux_conv(n)]
        # Auto-enable W3-1c Pre/Post split whenever multi-rank DDP aux_conv sharding is active
        # (eliminating Collective #1 on main_stream!), or when explicitly requested on 1-GPU.
        eff_split_pre_post = (
            want_sharded_conv if split_aux_conv_pre_post is None else bool(split_aux_conv_pre_post)
        )
        can_split_pre_post = bool(
            eff_split_pre_post
            and pre_conv_named
            and post_conv_named
            and (
                not want_sharded_conv
                or (sharding is not None and len(post_conv_named) >= int(sharding.world_size))
            )
        )

        if can_split_pre_post:
            # Gen 7 W3-1c: Phase 1 keeps ONLY tiny pre-trunk convs replicated (0 collectives!),
            # using polished 5-step `polar_express_aol5` when AOL+PE-6 is active; Phase 2 runs
            # heavy post-trunk (`mid_corr*`/`decoder.*`) convs 8-way sharded on `opt_stream`!
            if pre_aux_conv_ns_mode is not None:
                eff_pre_ns_mode = str(pre_aux_conv_ns_mode)
                eff_pre_ns_steps = (
                    5
                    if eff_pre_ns_mode.lower() in ("polar_express_aol5", "pe_aol5", "pe5_polished")
                    else int(aux_conv_ns_steps)
                )
            elif (
                str(aux_conv_ns_precond).lower().strip() in ("aol", "turbo", "turbo_aol")
                and str(aux_conv_ns_mode).lower().strip() in ("polar_express", "polar_express_6", "pe6")
                and int(aux_conv_ns_steps) == 6
            ):
                eff_pre_ns_mode = "polar_express_aol5"
                eff_pre_ns_steps = 5
            else:
                eff_pre_ns_mode = str(aux_conv_ns_mode)
                eff_pre_ns_steps = int(aux_conv_ns_steps)

            split_buckets = (
                min(3, int(aux_conv_max_padded_buckets)) if int(aux_conv_max_padded_buckets) > 0 else 0
            )
            pre_aux_conv_opt = _build_conv_opt(
                pre_conv_named,
                ns_mode=eff_pre_ns_mode,
                ns_steps=eff_pre_ns_steps,
                max_buckets=split_buckets,
            )

            post_aux_conv_sharding: ShardingPlan | None = None
            active_post_named = post_conv_named
            if want_sharded_conv and sharding is not None:
                post_specs = [
                    MatrixParamSpec(name=pname, param=p, layer_idx=0, role="aux_conv")
                    for pname, p in post_conv_named
                ]
                post_aux_conv_sharding = build_sharding_plan(
                    post_specs,
                    rank=int(sharding.rank),
                    world_size=int(sharding.world_size),
                    cost_mode="muon",
                )
                active_post_named = [(s.name, s.param) for s in post_aux_conv_sharding.owned_specs]

            post_aux_conv_opt = _build_conv_opt(
                active_post_named,
                ns_mode=str(aux_conv_ns_mode),
                ns_steps=int(aux_conv_ns_steps),
                max_buckets=split_buckets,
            )
            post_aux_conv_opt._aux_conv_sharding = post_aux_conv_sharding  # type: ignore[attr-defined]
            sub_list: list[torch.optim.Optimizer] = []
            if aux_adam_opt is not None:
                sub_list.append(aux_adam_opt)
            sub_list.append(pre_aux_conv_opt)
            sub_list.append(post_aux_conv_opt)
            if post_aux_expert_opt is not None:
                sub_list.append(post_aux_expert_opt)
            aux_opt = _CompositeAuxOptimizer(
                sub_list,
                aux_adam_opt=aux_adam_opt,
                pre_aux_conv_opt=pre_aux_conv_opt,
                post_aux_conv_opt=post_aux_conv_opt,
                post_aux_expert_opt=post_aux_expert_opt,
                aux_conv_sharding=post_aux_conv_sharding,
                gmoe_expert_sharding=gmoe_expert_sharding,
                gmoe_expert_parent_params=gmoe_expert_parent_params,
            )
        else:
            aux_conv_sharding: ShardingPlan | None = None
            active_conv_named = conv_normuon_named
            if (
                want_sharded_conv
                and sharding is not None
                and len(conv_normuon_named) >= int(sharding.world_size)
            ):
                aux_conv_specs = [
                    MatrixParamSpec(
                        name=pname,
                        param=p,
                        layer_idx=0,
                        role="aux_conv",
                    )
                    for pname, p in conv_normuon_named
                ]
                aux_conv_sharding = build_sharding_plan(
                    aux_conv_specs,
                    rank=int(sharding.rank),
                    world_size=int(sharding.world_size),
                    cost_mode="muon",
                )
                active_conv_named = [(s.name, s.param) for s in aux_conv_sharding.owned_specs]

            aux_conv_opt = _build_conv_opt(
                active_conv_named,
                ns_mode=str(aux_conv_ns_mode),
                ns_steps=int(aux_conv_ns_steps),
                max_buckets=int(aux_conv_max_padded_buckets),
            )
            aux_conv_opt._aux_conv_sharding = aux_conv_sharding  # type: ignore[attr-defined]
            sub_unsplit: list[torch.optim.Optimizer] = []
            if aux_adam_opt is not None:
                sub_unsplit.append(aux_adam_opt)
            sub_unsplit.append(aux_conv_opt)
            if post_aux_expert_opt is not None:
                sub_unsplit.append(post_aux_expert_opt)
            if (
                len(sub_unsplit) > 1
                or aux_conv_sharding is not None
                or gmoe_expert_sharding is not None
            ):
                aux_opt = _CompositeAuxOptimizer(
                    sub_unsplit,
                    aux_adam_opt=aux_adam_opt,
                    aux_conv_opt=aux_conv_opt,
                    post_aux_expert_opt=post_aux_expert_opt,
                    aux_conv_sharding=aux_conv_sharding,
                    gmoe_expert_sharding=gmoe_expert_sharding,
                    gmoe_expert_parent_params=gmoe_expert_parent_params,
                )
            else:
                aux_opt = aux_conv_opt
    elif gmoe_expert_sharding is not None or post_aux_expert_opt is not None:
        sub_no_conv: list[torch.optim.Optimizer] = []
        if aux_adam_opt is not None:
            sub_no_conv.append(aux_adam_opt)
        if post_aux_expert_opt is not None:
            sub_no_conv.append(post_aux_expert_opt)
        aux_opt = _CompositeAuxOptimizer(
            sub_no_conv,
            aux_adam_opt=aux_adam_opt,
            post_aux_expert_opt=post_aux_expert_opt,
            gmoe_expert_sharding=gmoe_expert_sharding,
            gmoe_expert_parent_params=gmoe_expert_parent_params,
        )

    return _RefreshableHybridOptimizer(
        matrix_opt=matrix_opt,
        aux_opt=aux_opt,
        partition=partition,
        sharding=sharding,
        shard_optimizer=shard_optimizer,
        handles_own_sync=handles_own_sync,
    )


@torch.no_grad()
def exact_eigh_power(
    S: torch.Tensor,
    power: float,
    eps: float = 1e-6,
    *,
    min_eval: float = 1e-12,
) -> torch.Tensor:
    """Compute symmetrized matrix power (sym(S) + eps*I)^power via exact eigh (no TF32).

    Args:
        S: symmetric matrix tensor of shape (..., r, r).
        power: real exponent (e.g. -0.25 for Shampoo, -0.5 for OKLS, -1.0 for K-FAC).
        eps: positive diagonal damping added before eigendecomposition.
        min_eval: separate positive eigenvalue floor (prevents `-1e-7` rounding eigenvalues
            from exploding to `1e38` when `eps=0.0` is passed for pre-damped matrices).
    Returns:
        Symmetric matrix power of shape (..., r, r) in FP32 (or FP64 if S is FP64).
    """
    if S.ndim < 2 or S.shape[-1] != S.shape[-2]:
        raise ValueError(f"Expected square (..., r, r) tensor, got {tuple(S.shape)}")
    work_dtype = torch.float64 if S.dtype == torch.float64 else torch.float32
    A = S.to(work_dtype)
    A = 0.5 * (A + A.mT)
    if eps > 0.0:
        A = A.clone()
        A.diagonal(dim1=-2, dim2=-1).add_(eps)

    with no_tf32():
        evals, evecs = torch.linalg.eigh(A)
        floor = max(float(eps), float(min_eval), torch.finfo(work_dtype).tiny)
        scaled_evals = evals.clamp_min(floor).pow(power)
        out = torch.matmul(evecs * scaled_evals.unsqueeze(-2), evecs.mT)
        out = (0.5 * (out + out.mT)).contiguous()

    return out


# =============================================================================
# B300-Optimized Fused Triton Kernels (Zero-Alloc, Deterministic, CUDA-Graph Safe)
# =============================================================================


def _can_use_triton_fp32(t: torch.Tensor) -> bool:
    return _HAS_TRITON and t.is_cuda and t.dtype == torch.float32 and t.is_contiguous()


if _HAS_TRITON:

    @triton.jit
    def _symmetrize_inplace_kernel(
        S_ptr,
        r,
        diag_add,
        HAS_DIAG_ADD: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """In-place tiled symmetrization S = 0.5 * (S + S^T) (+ diag_add * I), zero allocation."""
        pid_x = tl.program_id(0)
        pid_y = tl.program_id(1)
        if pid_x < pid_y:
            return
        pid_b = tl.program_id(2).to(tl.int64)
        r64 = tl.full((), r, tl.int64)
        base = pid_b * r64 * r64
        rows = pid_y.to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        cols = pid_x.to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        rm = rows < r64
        cm = cols < r64
        m_ij = rm[:, None] & cm[None, :]
        off_ij = base + rows[:, None] * r64 + cols[None, :]
        a_ij = tl.load(S_ptr + off_ij, mask=m_ij, other=0.0).to(tl.float32)

        if pid_x == pid_y:
            sym = 0.5 * (a_ij + tl.trans(a_ij))
            if HAS_DIAG_ADD:
                sym = tl.where(rows[:, None] == cols[None, :], sym + diag_add, sym)
            tl.store(S_ptr + off_ij, sym, mask=m_ij)
        else:
            m_ji = cm[:, None] & rm[None, :]
            off_ji = base + cols[:, None] * r64 + rows[None, :]
            a_ji = tl.load(S_ptr + off_ji, mask=m_ji, other=0.0).to(tl.float32)
            sym_ij = 0.5 * (a_ij + tl.trans(a_ji))
            tl.store(S_ptr + off_ij, sym_ij, mask=m_ij)
            tl.store(S_ptr + off_ji, tl.trans(sym_ij), mask=m_ji)

    @triton.jit
    def _sym_rank4_ema_kernel(
        S_ptr,
        Z_ptr,
        r,
        beta,
        alpha,
        diag_add,
        HAS_DIAG_ADD: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """Symmetric tiled rank-4 covariance EMA: S = beta * S + alpha * (Z @ Z^T) (+ diag_add * I)."""
        pid_x = tl.program_id(0)
        pid_y = tl.program_id(1)
        if pid_x < pid_y:
            return
        pid_b = tl.program_id(2).to(tl.int64)
        r64 = tl.full((), r, tl.int64)
        s_base = pid_b * r64 * r64
        z_base = pid_b * r64 * 4

        rows = pid_y.to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        cols = pid_x.to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        rm = rows < r64
        cm = cols < r64

        zr0 = tl.load(Z_ptr + z_base + rows * 4 + 0, mask=rm, other=0.0).to(tl.float32)
        zr1 = tl.load(Z_ptr + z_base + rows * 4 + 1, mask=rm, other=0.0).to(tl.float32)
        zr2 = tl.load(Z_ptr + z_base + rows * 4 + 2, mask=rm, other=0.0).to(tl.float32)
        zr3 = tl.load(Z_ptr + z_base + rows * 4 + 3, mask=rm, other=0.0).to(tl.float32)

        zc0 = tl.load(Z_ptr + z_base + cols * 4 + 0, mask=cm, other=0.0).to(tl.float32)
        zc1 = tl.load(Z_ptr + z_base + cols * 4 + 1, mask=cm, other=0.0).to(tl.float32)
        zc2 = tl.load(Z_ptr + z_base + cols * 4 + 2, mask=cm, other=0.0).to(tl.float32)
        zc3 = tl.load(Z_ptr + z_base + cols * 4 + 3, mask=cm, other=0.0).to(tl.float32)

        zz = (
            zr0[:, None] * zc0[None, :]
            + zr1[:, None] * zc1[None, :]
            + zr2[:, None] * zc2[None, :]
            + zr3[:, None] * zc3[None, :]
        )

        m_ij = rm[:, None] & cm[None, :]
        off_ij = s_base + rows[:, None] * r64 + cols[None, :]
        s_ij = tl.load(S_ptr + off_ij, mask=m_ij, other=0.0).to(tl.float32)
        new_ij = beta * s_ij + alpha * zz
        if pid_x == pid_y:
            if HAS_DIAG_ADD:
                new_ij = tl.where(rows[:, None] == cols[None, :], new_ij + diag_add, new_ij)
            tl.store(S_ptr + off_ij, new_ij, mask=m_ij)
        else:
            tl.store(S_ptr + off_ij, new_ij, mask=m_ij)
            m_ji = cm[:, None] & rm[None, :]
            off_ji = s_base + cols[:, None] * r64 + rows[None, :]
            s_ji = tl.load(S_ptr + off_ji, mask=m_ji, other=0.0).to(tl.float32)
            new_ji = beta * s_ji + alpha * tl.trans(zz)
            tl.store(S_ptr + off_ji, new_ji, mask=m_ji)

    @triton.jit
    def _sym_rankk_ema_kernel(
        S_ptr,
        Z_ptr,
        r,
        k_cols,
        beta,
        alpha,
        diag_add,
        HAS_DIAG_ADD: tl.constexpr,
        K_PAD: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """Generalized symmetric tiled rank-k covariance EMA (k <= 16, exact FP32 IEEE).

        Uses grid `(nt * nt, B)` so `gridDim.y` never exceeds CUDA's 65535 limit even at r=8192.
        """
        pid_t = tl.program_id(0)
        pid_b = tl.program_id(1).to(tl.int64)
        n_tiles = tl.cdiv(r, BLOCK)
        ti = pid_t // n_tiles
        tj = pid_t % n_tiles
        if ti < tj:
            return

        r64 = tl.full((), r, tl.int64)
        s_base = pid_b * r64 * r64
        z_base = pid_b * r64 * k_cols

        rows = ti.to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        cols = tj.to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        rm = rows < r64
        cm = cols < r64
        lk = tl.arange(0, K_PAD).to(tl.int64)
        km = lk < k_cols

        zi = tl.load(
            Z_ptr + z_base + rows[:, None] * k_cols + lk[None, :],
            mask=rm[:, None] & km[None, :],
            other=0.0,
        ).to(tl.float32)
        zj = tl.load(
            Z_ptr + z_base + cols[:, None] * k_cols + lk[None, :],
            mask=cm[:, None] & km[None, :],
            other=0.0,
        ).to(tl.float32)

        if K_PAD >= 16:
            zz = tl.dot(zi, tl.trans(zj), input_precision="ieee")
        else:
            zz = tl.sum(zi[:, None, :] * zj[None, :, :], axis=2)

        m_ij = rm[:, None] & cm[None, :]
        off_ij = s_base + rows[:, None] * r64 + cols[None, :]
        s_ij = tl.load(S_ptr + off_ij, mask=m_ij, other=0.0).to(tl.float32)
        new_ij = beta * s_ij + alpha * zz
        if ti == tj:
            if HAS_DIAG_ADD:
                new_ij = tl.where(rows[:, None] == cols[None, :], new_ij + diag_add, new_ij)
            tl.store(S_ptr + off_ij, new_ij, mask=m_ij)
        else:
            tl.store(S_ptr + off_ij, new_ij, mask=m_ij)
            m_ji = cm[:, None] & rm[None, :]
            off_ji = s_base + cols[:, None] * r64 + rows[None, :]
            s_ji = tl.load(S_ptr + off_ji, mask=m_ji, other=0.0).to(tl.float32)
            new_ji = beta * s_ji + alpha * tl.trans(zz)
            tl.store(S_ptr + off_ji, new_ji, mask=m_ji)

    @triton.jit
    def _tri_pid_to_mn(pid_tri):
        """Exact branch-free O(1) mapping `pid_tri in [0, nt*(nt+1)//2)` -> `(tm, tn)` with `0 <= tm <= tn`."""
        p64 = pid_tri.to(tl.int64)
        tn = tl.floor((tl.sqrt(8.0 * p64.to(tl.float64) + 1.0) - 1.0) * 0.5).to(tl.int64)
        tri = tn * (tn + 1) // 2
        tn = tl.where(tri + tn + 1 <= p64, tn + 1, tn)
        tri = tn * (tn + 1) // 2
        tn = tl.where(tri > p64, tn - 1, tn)
        tri = tn * (tn + 1) // 2
        tm = p64 - tri
        return tm.to(tl.int32), tn.to(tl.int32)

    @triton.jit
    def _okls_syrk_ema_bf16_2dtma_kernel(
        a_desc,         # 2D TensorDescriptor: [B*R, K] (block=[BLOCK, BLOCK_K]) if !TRANSPOSE_A
                        #                   or [B*K, R] (block=[BLOCK_K, BLOCK]) if TRANSPOSE_A
        s_desc_mn,      # 2D TensorDescriptor: [B*R, R] FP32, block_shape=[BLOCK, HALF]
        s_desc_nm,      # 2D TensorDescriptor: [B*R, R] FP32, block_shape=[HALF, BLOCK]
        alpha_ptr,      # (B,) FP32 when HAS_ALPHA_VEC else dummy
        R,
        K,
        beta,
        diag_add,
        ALPHA_SCALAR,
        HAS_DIAG_ADD: tl.constexpr,
        HAS_ALPHA_VEC: tl.constexpr,
        TRANSPOSE_A: tl.constexpr,
        SYMMETRIZE_S: tl.constexpr,
        BLOCK: tl.constexpr,        # 128 or 64
        HALF: tl.constexpr,         # BLOCK // 2 (64 or 32)
        BLOCK_K: tl.constexpr,      # 64 -> 3 * 2 * 128 * 64 * 2B = 96 KB SMEM <= 99 KB
        NUM_STAGES: tl.constexpr,   # 3
    ):
        """1-launch Blackwell 2D-TMA upper-triangle SYRK + split-half 2D-TMA FP32 EMA + Symmetrize + Diag-Add.

        Preconditions enforced by host dispatcher:
          - `R % BLOCK == 0` (no cross-batch row bleed in `A` or boundary masking in `S`)
          - `K % 8 == 0` if `not TRANSPOSE_A` (16B TMA inner-stride; OOB K zero-padded)
          - `K % BLOCK_K == 0` if `TRANSPOSE_A` (no cross-batch row bleed along `B*K`)
        """
        pid_tri = tl.program_id(0)
        pid_b = tl.program_id(1)
        tm, tn = _tri_pid_to_mn(pid_tri)

        acc = tl.zeros((BLOCK, BLOCK), dtype=tl.float32)

        if TRANSPOSE_A:
            k_base = pid_b * K
            m_col = tm * BLOCK
            n_col = tn * BLOCK
            for k0 in tl.range(0, K, BLOCK_K, num_stages=NUM_STAGES, warp_specialize=False):
                am = a_desc.load([k_base + k0, m_col])
                an = a_desc.load([k_base + k0, n_col])
                acc = tl.dot(tl.trans(am), an, acc)
        else:
            row_base = pid_b * R
            m_off = row_base + tm * BLOCK
            n_off = row_base + tn * BLOCK
            for k0 in tl.range(0, K, BLOCK_K, num_stages=NUM_STAGES, warp_specialize=False):
                am = a_desc.load([m_off, k0])
                an = a_desc.load([n_off, k0])
                acc = tl.dot(am, tl.trans(an), acc)

        alpha_val = tl.load(alpha_ptr + pid_b.to(tl.int64)).to(tl.float32) if HAS_ALPHA_VEC else ALPHA_SCALAR
        s_row_base = pid_b * R
        sm_off = s_row_base + tm * BLOCK
        sn_off = s_row_base + tn * BLOCK
        m_c = tm * BLOCK
        n_c = tn * BLOCK

        if tm == tn:
            acc_sym = 0.5 * (acc + tl.trans(acc))
            a_l, a_r = tl.split(acc_sym.reshape(BLOCK, 2, HALF).permute(0, 2, 1))
            s_l = s_desc_mn.load([sm_off, n_c])
            s_r = s_desc_mn.load([sm_off, n_c + HALF])
            if SYMMETRIZE_S:
                s_l_t = s_desc_nm.load([sm_off, m_c])
                s_r_t = s_desc_nm.load([sm_off + HALF, m_c])
                s_l = 0.5 * (s_l + tl.trans(s_l_t))
                s_r = 0.5 * (s_r + tl.trans(s_r_t))
            o_l = beta * s_l + alpha_val * a_l
            o_r = beta * s_r + alpha_val * a_r
            if HAS_DIAG_ADD:
                r_idx = tl.arange(0, BLOCK)[:, None]
                c_l = tl.arange(0, HALF)[None, :]
                o_l = tl.where(r_idx == c_l, o_l + diag_add, o_l)
                o_r = tl.where(r_idx == (c_l + HALF), o_r + diag_add, o_r)
            s_desc_mn.store([sm_off, n_c], o_l)
            s_desc_mn.store([sm_off, n_c + HALF], o_r)
        else:
            a_l, a_r = tl.split(acc.reshape(BLOCK, 2, HALF).permute(0, 2, 1))
            s_l = s_desc_mn.load([sm_off, n_c])
            if SYMMETRIZE_S:
                s_l_t = s_desc_nm.load([sn_off, m_c])
                s_l = 0.5 * (s_l + tl.trans(s_l_t))
            o_l = beta * s_l + alpha_val * a_l
            s_desc_mn.store([sm_off, n_c], o_l)
            s_desc_nm.store([sn_off, m_c], tl.trans(o_l))

            s_r = s_desc_mn.load([sm_off, n_c + HALF])
            if SYMMETRIZE_S:
                s_r_t = s_desc_nm.load([sn_off + HALF, m_c])
                s_r = 0.5 * (s_r + tl.trans(s_r_t))
            o_r = beta * s_r + alpha_val * a_r
            s_desc_mn.store([sm_off, n_c + HALF], o_r)
            s_desc_nm.store([sn_off + HALF, m_c], tl.trans(o_r))

    @triton.jit
    def _bf16_syrk_ema_kernel(
        S_ptr,
        A_ptr,
        alpha_ptr,
        r,
        k_dim,
        beta,
        diag_add,
        HAS_DIAG_ADD: tl.constexpr,
        HAS_ALPHA_VEC: tl.constexpr,
        ALPHA_SCALAR,
        TRANSPOSE_A: tl.constexpr,
        SYMMETRIZE_S: tl.constexpr,
        BM: tl.constexpr,
        BK: tl.constexpr,
        NUM_STAGES: tl.constexpr,
    ):
        """Universal pointer-based upper-triangle BF16 Tensor Core SYRK EMA into FP32 S (zero extra VRAM!).

        Computes in-place:
          S[b] <- beta * sym(S[b]) + alpha[b] * (A[b] @ A[b]^T) + diag_add * I   (TRANSPOSE_A=False)
          S[b] <- beta * sym(S[b]) + alpha[b] * (A[b]^T @ A[b]) + diag_add * I   (TRANSPOSE_A=True)
        Only computes the upper triangle of tiles (half the FLOPs) and mirrors symmetrically.
        """
        pid_t = tl.program_id(0)
        pid_b = tl.program_id(1).to(tl.int64)
        pid_i, pid_j = _tri_pid_to_mn(pid_t)

        r64 = tl.full((), r, tl.int64)
        k64 = tl.full((), k_dim, tl.int64)
        ri = pid_i.to(tl.int64) * BM + tl.arange(0, BM).to(tl.int64)
        rj = pid_j.to(tl.int64) * BM + tl.arange(0, BM).to(tl.int64)
        mi = ri < r64
        mj = rj < r64

        a_base = pid_b * r64 * k64
        acc = tl.zeros((BM, BM), dtype=tl.float32)
        lk = tl.arange(0, BK).to(tl.int64)

        if TRANSPOSE_A:
            # A has shape (B, k_dim, r); compute A^T @ A
            for k0 in tl.range(0, k_dim, BK, num_stages=NUM_STAGES, warp_specialize=False):
                rk = k0.to(tl.int64) + lk
                mk = rk < k64
                ai = tl.load(
                    A_ptr + a_base + rk[:, None] * r64 + ri[None, :],
                    mask=mk[:, None] & mi[None, :],
                    other=0.0,
                )
                aj = tl.load(
                    A_ptr + a_base + rk[:, None] * r64 + rj[None, :],
                    mask=mk[:, None] & mj[None, :],
                    other=0.0,
                )
                acc = tl.dot(tl.trans(ai), aj, acc)
        else:
            # A has shape (B, r, k_dim); compute A @ A^T
            for k0 in tl.range(0, k_dim, BK, num_stages=NUM_STAGES, warp_specialize=False):
                rk = k0.to(tl.int64) + lk
                mk = rk < k64
                ai = tl.load(
                    A_ptr + a_base + ri[:, None] * k64 + rk[None, :],
                    mask=mi[:, None] & mk[None, :],
                    other=0.0,
                )
                aj = tl.load(
                    A_ptr + a_base + rj[:, None] * k64 + rk[None, :],
                    mask=mj[:, None] & mk[None, :],
                    other=0.0,
                )
                acc = tl.dot(ai, tl.trans(aj), acc)

        alpha_val = tl.load(alpha_ptr + pid_b).to(tl.float32) if HAS_ALPHA_VEC else ALPHA_SCALAR
        s_base = pid_b * r64 * r64
        m_ij = mi[:, None] & mj[None, :]
        off_ij = s_base + ri[:, None] * r64 + rj[None, :]
        s_ij = tl.load(S_ptr + off_ij, mask=m_ij, other=0.0).to(tl.float32)

        if pid_i == pid_j:
            s_sym = 0.5 * (s_ij + tl.trans(s_ij))
            out = beta * s_sym + alpha_val * (0.5 * (acc + tl.trans(acc)))
            if HAS_DIAG_ADD:
                out = tl.where(ri[:, None] == rj[None, :], out + diag_add, out)
            tl.store(S_ptr + off_ij, out, mask=m_ij)
        else:
            m_ji = mj[:, None] & mi[None, :]
            off_ji = s_base + rj[:, None] * r64 + ri[None, :]
            if SYMMETRIZE_S:
                s_ji = tl.load(S_ptr + off_ji, mask=m_ji, other=0.0).to(tl.float32)
                s_sym = 0.5 * (s_ij + tl.trans(s_ji))
            else:
                s_sym = s_ij
            out = beta * s_sym + alpha_val * acc
            tl.store(S_ptr + off_ij, out, mask=m_ij)
            tl.store(S_ptr + off_ji, tl.trans(out), mask=m_ji)

    @triton.jit
    def _kfac_gen_idx_omega_batch_kernel(
        idx_ptr,
        omega_ptr,
        seed,
        n_tok,
        s_eff,
        stride_idx_l,
        stride_om_l,
        k,
        HAS_IDX: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """Generate independent (idx, omega) pairs for all L layers in 1 Triton Philox launch."""
        pid_s = tl.program_id(0)
        pid_l = tl.program_id(1)
        offs = pid_s * BLOCK + tl.arange(0, BLOCK)
        mask = offs < s_eff
        layer_seed = seed + pid_l * 7919

        if HAS_IDX:
            r = tl.randint(layer_seed, offs).to(tl.uint32)
            idx = (r % n_tok.to(tl.uint32)).to(tl.int64)
            tl.store(idx_ptr + pid_l.to(tl.int64) * stride_idx_l + offs.to(tl.int64), idx, mask=mask)

        om_base = omega_ptr + pid_l.to(tl.int64) * stride_om_l + offs.to(tl.int64) * k
        for kk in range(0, k):
            rb = tl.randint(layer_seed + 17 + kk * 31, offs) & 1
            val = tl.where(rb != 0, 1.0, -1.0)
            tl.store(om_base + kk, val, mask=mask)

    @triton.jit
    def _fill_rademacher_philox_kernel(
        out_ptr,
        seed_ptr,
        seed_offset,
        n_elements,
        scale,
        BLOCK: tl.constexpr,
    ):
        """Fill contiguous FP32 buffer with exact {-scale, +scale} Rademacher via Philox PRNG."""
        seed = tl.load(seed_ptr).to(tl.int32) + seed_offset
        pid = tl.program_id(0)
        offs_i32 = pid * BLOCK + tl.arange(0, BLOCK)
        offs = offs_i32.to(tl.int64)
        mask = offs < n_elements
        bits = tl.randint(seed, offs_i32) & 1
        val = tl.where(bits != 0, scale, -scale)
        tl.store(out_ptr + offs, val, mask=mask)

    @triton.jit
    def _fused_ortho_cholesky_trsm_kernel(
        X_ptr,
        Out_ptr,
        scale,
        d,
        k_cols,
        K_PAD: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Single-launch 1-CTA-per-slice Cholesky orthonormalization for 2 <= k <= 16 (zero cuSOLVER!)."""
        pid_b = tl.program_id(0).to(tl.int64)
        d64 = tl.full((), d, tl.int64)
        k64 = tl.full((), k_cols, tl.int64)
        x_base = pid_b * d64 * k64
        lk = tl.arange(0, K_PAD).to(tl.int64)
        km = lk < k64
        ld = tl.arange(0, BLOCK_D).to(tl.int64)

        G = tl.zeros((K_PAD, K_PAD), dtype=tl.float32)
        for d0 in tl.range(0, d, BLOCK_D, num_stages=2):
            rows = d0.to(tl.int64) + ld
            rm = rows < d64
            x_tile = tl.load(
                X_ptr + x_base + rows[:, None] * k64 + lk[None, :],
                mask=rm[:, None] & km[None, :],
                other=0.0,
            ).to(tl.float32)
            if K_PAD >= 16:
                G = tl.dot(tl.trans(x_tile), x_tile, G, input_precision="ieee")
            else:
                G += tl.sum(x_tile[:, :, None] * x_tile[:, None, :], axis=0)

        G = 0.5 * (G + tl.trans(G))
        diag_mask = lk[:, None] == lk[None, :]
        diag_vec = tl.sum(tl.where(diag_mask, G, 0.0), axis=1)
        diag_mean = tl.maximum(tl.sum(tl.where(km, diag_vec, 0.0), axis=0) / k_cols, 1e-12)
        jitter = 1e-6 * diag_mean
        active_sq = km[:, None] & km[None, :]
        G = tl.where(active_sq, G, 0.0)
        G = tl.where(diag_mask, tl.where(km[:, None], G + jitter, 1.0), G)

        L = tl.zeros((K_PAD, K_PAD), dtype=tl.float32)
        Linv = tl.where(diag_mask, 1.0, 0.0).to(tl.float32)
        for j in tl.static_range(0, K_PAD):
            col_j_mask = lk == j
            row_j_L = tl.sum(tl.where(col_j_mask[:, None], L, 0.0), axis=0)
            dots = tl.sum(L * row_j_L[None, :], axis=1)
            g_col_j = tl.sum(tl.where(col_j_mask[None, :], G, 0.0), axis=1)
            rem = g_col_j - dots
            diag_jj = tl.sum(tl.where(col_j_mask, rem, 0.0), axis=0)
            l_jj = tl.sqrt(tl.maximum(diag_jj, 1e-24))
            inv_ljj = 1.0 / l_jj
            l_col_j = tl.where(lk >= j, rem * inv_ljj, 0.0)
            l_col_j = tl.where(col_j_mask, l_jj, l_col_j)
            L = tl.where(col_j_mask[None, :], l_col_j[:, None], L)

            l_row_j = tl.sum(tl.where(col_j_mask[:, None], L, 0.0), axis=0)
            l_row_j_strict = tl.where(lk < j, l_row_j, 0.0)
            sub = tl.sum(l_row_j_strict[:, None] * Linv, axis=0)
            e_j = tl.where(col_j_mask, 1.0, 0.0).to(tl.float32)
            linv_row_j = (e_j - sub) * inv_ljj
            Linv = tl.where(col_j_mask[:, None], linv_row_j[None, :], Linv)

        M_T = tl.trans(Linv) * scale
        for d0 in tl.range(0, d, BLOCK_D, num_stages=2):
            rows = d0.to(tl.int64) + ld
            rm = rows < d64
            x_tile = tl.load(
                X_ptr + x_base + rows[:, None] * k64 + lk[None, :],
                mask=rm[:, None] & km[None, :],
                other=0.0,
            ).to(tl.float32)
            if K_PAD >= 16:
                q_tile = tl.dot(x_tile, M_T, input_precision="ieee")
            else:
                q_tile = tl.sum(x_tile[:, :, None] * M_T[None, :, :], axis=1)
            tl.store(
                Out_ptr + x_base + rows[:, None] * k64 + lk[None, :],
                q_tile,
                mask=rm[:, None] & km[None, :],
            )

    @triton.jit
    def _fill_ortho_rademacher_philox_kernel(
        Out_ptr,
        Out_bf16_ptr,
        seed_ptr,
        seed_offset,
        scale,
        d,
        k_cols,
        WRITE_BF16: tl.constexpr,
        K_PAD: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Fused Philox Rademacher + Cholesky QR orthonormalization (0 HBM reads, 1 HBM write!)."""
        seed = tl.load(seed_ptr).to(tl.int32) + seed_offset
        pid_b = tl.program_id(0).to(tl.int64)
        d64 = tl.full((), d, tl.int64)
        k64 = tl.full((), k_cols, tl.int64)
        x_base = pid_b * d64 * k64
        lk = tl.arange(0, K_PAD).to(tl.int64)
        km = lk < k64
        ld = tl.arange(0, BLOCK_D).to(tl.int64)

        # Pass 1: generate Rademacher on-the-fly and accumulate G = X^T X
        G = tl.zeros((K_PAD, K_PAD), dtype=tl.float32)
        for d0 in tl.range(0, d, BLOCK_D):
            rows = d0.to(tl.int64) + ld
            rm = rows < d64
            elem_idx = (x_base + rows[:, None] * k64 + lk[None, :]).to(tl.int32)
            bits = tl.randint(seed, elem_idx) & 1
            x_tile = tl.where(rm[:, None] & km[None, :], tl.where(bits != 0, 1.0, -1.0), 0.0)
            if K_PAD >= 16:
                G = tl.dot(tl.trans(x_tile), x_tile, G, input_precision="ieee")
            else:
                G += tl.sum(x_tile[:, :, None] * x_tile[:, None, :], axis=0)

        G = 0.5 * (G + tl.trans(G))
        diag_mask = lk[:, None] == lk[None, :]
        diag_vec = tl.sum(tl.where(diag_mask, G, 0.0), axis=1)
        diag_mean = tl.maximum(tl.sum(tl.where(km, diag_vec, 0.0), axis=0) / k_cols, 1e-12)
        jitter = 1e-6 * diag_mean
        active_sq = km[:, None] & km[None, :]
        G = tl.where(active_sq, G, 0.0)
        G = tl.where(diag_mask, tl.where(km[:, None], G + jitter, 1.0), G)

        L = tl.zeros((K_PAD, K_PAD), dtype=tl.float32)
        Linv = tl.where(diag_mask, 1.0, 0.0).to(tl.float32)
        for j in tl.static_range(0, K_PAD):
            col_j_mask = lk == j
            row_j_L = tl.sum(tl.where(col_j_mask[:, None], L, 0.0), axis=0)
            dots = tl.sum(L * row_j_L[None, :], axis=1)
            g_col_j = tl.sum(tl.where(col_j_mask[None, :], G, 0.0), axis=1)
            rem = g_col_j - dots
            diag_jj = tl.sum(tl.where(col_j_mask, rem, 0.0), axis=0)
            l_jj = tl.sqrt(tl.maximum(diag_jj, 1e-24))
            inv_ljj = 1.0 / l_jj
            l_col_j = tl.where(lk >= j, rem * inv_ljj, 0.0)
            l_col_j = tl.where(col_j_mask, l_jj, l_col_j)
            L = tl.where(col_j_mask[None, :], l_col_j[:, None], L)

            l_row_j = tl.sum(tl.where(col_j_mask[:, None], L, 0.0), axis=0)
            l_row_j_strict = tl.where(lk < j, l_row_j, 0.0)
            sub = tl.sum(l_row_j_strict[:, None] * Linv, axis=0)
            e_j = tl.where(col_j_mask, 1.0, 0.0).to(tl.float32)
            linv_row_j = (e_j - sub) * inv_ljj
            Linv = tl.where(col_j_mask[:, None], linv_row_j[None, :], Linv)

        M_T = tl.trans(Linv) * scale
        # Pass 2: regenerate exact same Philox bits, transform by M_T, write FP32 (and optional BF16)
        for d0 in tl.range(0, d, BLOCK_D):
            rows = d0.to(tl.int64) + ld
            rm = rows < d64
            off = x_base + rows[:, None] * k64 + lk[None, :]
            bits = tl.randint(seed, off.to(tl.int32)) & 1
            x_tile = tl.where(rm[:, None] & km[None, :], tl.where(bits != 0, 1.0, -1.0), 0.0)
            if K_PAD >= 16:
                q_tile = tl.dot(x_tile, M_T, input_precision="ieee")
            else:
                q_tile = tl.sum(x_tile[:, :, None] * M_T[None, :, :], axis=1)
            mask = rm[:, None] & km[None, :]
            tl.store(Out_ptr + off, q_tile, mask=mask)
            if WRITE_BF16:
                tl.store(Out_bf16_ptr + off, q_tile.to(tl.bfloat16), mask=mask)

    @triton.jit
    def _cautious_mask_stage1_kernel(
        U_ptr,
        G_ptr,
        partial_ptr,
        n_per_mat,
        num_blocks,
        BLOCK: tl.constexpr,
    ):
        """Stage-1 deterministic count of aligned coordinates (U * G > 0) per matrix."""
        pid_blk = tl.program_id(0).to(tl.int64)
        pid_b = tl.program_id(1).to(tl.int64)
        n64 = tl.full((), n_per_mat, tl.int64)
        base = pid_b * n64
        stride = tl.full((), num_blocks, tl.int64) * BLOCK

        acc = tl.zeros((BLOCK,), dtype=tl.float32)
        offs = pid_blk * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        while tl.min(offs, axis=0) < n64:
            mask = offs < n64
            idx = base + offs
            u = tl.load(U_ptr + idx, mask=mask, other=0.0).to(tl.float32)
            g = tl.load(G_ptr + idx, mask=mask, other=0.0).to(tl.float32)
            acc += tl.where(mask & ((u * g) > 0.0), 1.0, 0.0)
            offs += stride
        tl.store(partial_ptr + pid_b * num_blocks + pid_blk, tl.sum(acc, axis=0))

    @triton.jit
    def _reduce_rows_cautious_scale_kernel(
        partial_ptr,
        out_scale_ptr,
        n_per_mat,
        num_blocks,
        min_frac,
        BLOCK_R: tl.constexpr,
    ):
        """Stage-2 deterministic reduction: out_scale[b] = 1.0 / max(mean(U*G > 0), min_frac)."""
        pid_b = tl.program_id(0).to(tl.int64)
        cols = tl.arange(0, BLOCK_R).to(tl.int64)
        mask = cols < num_blocks
        vals = tl.load(partial_ptr + pid_b * num_blocks + cols, mask=mask, other=0.0).to(tl.float32)
        frac = tl.sum(vals, axis=0) / tl.full((), n_per_mat, tl.float32)
        tl.store(out_scale_ptr + pid_b, 1.0 / tl.maximum(frac, min_frac))

    @triton.jit
    def _shampoo_mom_graft_stage1_kernel(
        G_ptr,
        M_ptr,
        V_ptr,
        partial_ptr,
        scalars_ptr,
        n_per_mat,
        num_blocks,
        USE_GRAFTING: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """Fused Shampoo momentum + Adam grafting EMA + deterministic block norm-sq reduction.

        scalars_ptr layout:
          [0]=beta1, [1]=beta2_graft, [2]=inv_bc1, [3]=inv_bc2_graft, [4]=eps_graft
        """
        pid_blk = tl.program_id(0).to(tl.int64)
        pid_b = tl.program_id(1).to(tl.int64)
        n64 = tl.full((), n_per_mat, tl.int64)
        base = pid_b * n64
        stride = tl.full((), num_blocks, tl.int64) * BLOCK

        beta1 = tl.load(scalars_ptr + 0).to(tl.float32)
        one_m_b1 = 1.0 - beta1
        if USE_GRAFTING:
            beta2 = tl.load(scalars_ptr + 1).to(tl.float32)
            one_m_b2 = 1.0 - beta2
            inv_bc1 = tl.load(scalars_ptr + 2).to(tl.float32)
            inv_bc2 = tl.load(scalars_ptr + 3).to(tl.float32)
            eps_g = tl.load(scalars_ptr + 4).to(tl.float32)

        acc = tl.zeros((BLOCK,), dtype=tl.float32)
        offs = pid_blk * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        while tl.min(offs, axis=0) < n64:
            mask = offs < n64
            idx = base + offs
            g = tl.load(G_ptr + idx, mask=mask, other=0.0).to(tl.float32)
            m = tl.load(M_ptr + idx, mask=mask, other=0.0).to(tl.float32)
            m_new = beta1 * m + one_m_b1 * g
            tl.store(M_ptr + idx, m_new, mask=mask)
            if USE_GRAFTING:
                v = tl.load(V_ptr + idx, mask=mask, other=0.0).to(tl.float32)
                v_new = beta2 * v + one_m_b2 * (g * g)
                tl.store(V_ptr + idx, v_new, mask=mask)
                m_hat = m_new * inv_bc1
                denom = tl.sqrt(v_new * inv_bc2) + eps_g
                u_g = m_hat / denom
                acc += tl.where(mask, u_g * u_g, 0.0)
            offs += stride

        if USE_GRAFTING:
            blk_sum = tl.sum(acc, axis=0)
            tl.store(partial_ptr + pid_b * num_blocks + pid_blk, blk_sum)

    @triton.jit
    def _reduce_rows_norm_kernel(
        partial_ptr,
        out_ptr,
        num_blocks,
        BLOCK_R: tl.constexpr,
    ):
        """Stage-2 deterministic row reduction: out[b] = sqrt(sum_j partial[b, j])."""
        pid_b = tl.program_id(0).to(tl.int64)
        cols = tl.arange(0, BLOCK_R).to(tl.int64)
        mask = cols < num_blocks
        vals = tl.load(partial_ptr + pid_b * num_blocks + cols, mask=mask, other=0.0).to(tl.float32)
        total = tl.sum(vals, axis=0)
        tl.store(out_ptr + pid_b, tl.sqrt(tl.maximum(total, 0.0)))

    @triton.jit
    def _norm_sq_stage1_kernel(
        X_ptr,
        partial_ptr,
        n_per_mat,
        num_blocks,
        BLOCK: tl.constexpr,
    ):
        """Stage-1 deterministic per-matrix L2 norm-sq reduction."""
        pid_blk = tl.program_id(0).to(tl.int64)
        pid_b = tl.program_id(1).to(tl.int64)
        n64 = tl.full((), n_per_mat, tl.int64)
        base = pid_b * n64
        stride = tl.full((), num_blocks, tl.int64) * BLOCK

        acc = tl.zeros((BLOCK,), dtype=tl.float32)
        offs = pid_blk * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        while tl.min(offs, axis=0) < n64:
            mask = offs < n64
            x = tl.load(X_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
            acc += tl.where(mask, x * x, 0.0)
            offs += stride
        tl.store(partial_ptr + pid_b * num_blocks + pid_blk, tl.sum(acc, axis=0))

    @triton.jit
    def _shampoo_apply_update_kernel(
        param_ptrs_ptr,
        U_ptr,
        G_ptr,
        graft_norms_ptr,
        u_norms_ptr,
        cautious_scales_ptr,
        scalars_ptr,
        n_per_mat,
        USE_GRAFTING: tl.constexpr,
        CAUTIOUS: tl.constexpr,
        CAUTIOUS_WD: tl.constexpr,
        IS_BF16: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """Fused Shampoo graft-rescale + optional cautious mask + decoupled/cautious WD + write-back.

        scalars_ptr layout:
          [5]=eps_norm, [6]=lr, [7]=wd_factor, [8]=u_post_scale (1.0 or 1/bc1 for eigh)
        """
        pid_blk = tl.program_id(0).to(tl.int64)
        pid_b = tl.program_id(1).to(tl.int64)
        n64 = tl.full((), n_per_mat, tl.int64)
        offs = pid_blk * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        mask = offs < n64

        lr = tl.load(scalars_ptr + 6).to(tl.float32)
        wd_factor = tl.load(scalars_ptr + 7).to(tl.float32)
        u_post_scale = tl.load(scalars_ptr + 8).to(tl.float32)
        if USE_GRAFTING:
            eps_norm = tl.load(scalars_ptr + 5).to(tl.float32)
            gn = tl.load(graft_norms_ptr + pid_b).to(tl.float32)
            un = tl.load(u_norms_ptr + pid_b).to(tl.float32) * tl.abs(u_post_scale)
            alpha = -lr * (gn / (un + eps_norm)) * u_post_scale
        else:
            alpha = -lr * u_post_scale

        raw_ptr = tl.load(param_ptrs_ptr + pid_b)
        if IS_BF16:
            p_ptr = raw_ptr.to(tl.pointer_type(tl.bfloat16))
        else:
            p_ptr = raw_ptr.to(tl.pointer_type(tl.float32))

        p_val = tl.load(p_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        u_val = tl.load(U_ptr + pid_b * n64 + offs, mask=mask, other=0.0).to(tl.float32)
        if CAUTIOUS:
            g_val = tl.load(G_ptr + pid_b * n64 + offs, mask=mask, other=0.0).to(tl.float32)
            c_sc = tl.load(cautious_scales_ptr + pid_b).to(tl.float32)
            u_val = tl.where((u_val * g_val) > 0.0, u_val * c_sc, 0.0)
        if CAUTIOUS_WD:
            eff_wd = tl.where((u_val * p_val) > 0.0, wd_factor, 1.0)
        else:
            eff_wd = wd_factor
        p_new = eff_wd * p_val + alpha * u_val

        if IS_BF16:
            tl.store(p_ptr + offs, p_new.to(tl.bfloat16), mask=mask)
        else:
            tl.store(p_ptr + offs, p_new, mask=mask)

    @triton.jit
    def _okls_nesterov_kernel(
        G_ptr,
        M_ptr,
        N_ptr,
        N_bf16_ptr,
        beta1,
        n_beta,
        n_elements,
        WRITE_FP32_N: tl.constexpr,
        WRITE_BF16_N: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """Single-pass OKLS Nesterov/MARS-alpha momentum: M = b1*M + (1-b1)*G; N = n_beta*M + (1-n_beta)*G."""
        offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        mask = offs < n_elements
        one_m_b1 = 1.0 - beta1
        one_m_nb = 1.0 - n_beta
        g = tl.load(G_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        m = tl.load(M_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        m_new = beta1 * m + one_m_b1 * g
        n_new = n_beta * m_new + one_m_nb * g
        tl.store(M_ptr + offs, m_new, mask=mask)
        if WRITE_FP32_N:
            tl.store(N_ptr + offs, n_new, mask=mask)
        if WRITE_BF16_N:
            tl.store(N_bf16_ptr + offs, n_new.to(tl.bfloat16), mask=mask)

    @triton.jit
    def _okls_param_update_kernel(
        param_ptrs_ptr,
        U_ptr,
        G_ptr,
        cautious_scales_ptr,
        scalars_ptr,
        send_buf_ptr,
        send_offs_ptr,
        s_shape,
        n_per_mat,
        CAUTIOUS: tl.constexpr,
        CAUTIOUS_WD: tl.constexpr,
        IS_BF16: tl.constexpr,
        WRITE_SENDBUF: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """Fused OKLS AdamC decay + optional cautious mask/CWD + muP step + optional BF16 send_buf pack.

        scalars_ptr layout:
          [0] = lr * c_mom, [1] = decay_factor (1.0 - wd_eff)
        """
        pid_blk = tl.program_id(0).to(tl.int64)
        pid_b = tl.program_id(1).to(tl.int64)
        n64 = tl.full((), n_per_mat, tl.int64)
        offs = pid_blk * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        mask = offs < n64

        lr_cmom = tl.load(scalars_ptr + 0).to(tl.float32)
        decay_factor = tl.load(scalars_ptr + 1).to(tl.float32)
        alpha = -(lr_cmom * s_shape)

        raw_ptr = tl.load(param_ptrs_ptr + pid_b)
        if IS_BF16:
            p_ptr = raw_ptr.to(tl.pointer_type(tl.bfloat16))
        else:
            p_ptr = raw_ptr.to(tl.pointer_type(tl.float32))

        p_val = tl.load(p_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        u_val = tl.load(U_ptr + pid_b * n64 + offs, mask=mask, other=0.0).to(tl.float32)
        if CAUTIOUS:
            g_val = tl.load(G_ptr + pid_b * n64 + offs, mask=mask, other=0.0).to(tl.float32)
            c_sc = tl.load(cautious_scales_ptr + pid_b).to(tl.float32)
            u_val = tl.where((u_val * g_val) > 0.0, u_val * c_sc, 0.0)
        if CAUTIOUS_WD:
            eff_decay = tl.where((u_val * p_val) > 0.0, decay_factor, 1.0)
        else:
            eff_decay = decay_factor
        p_new = eff_decay * p_val + alpha * u_val

        if IS_BF16:
            p_bf16 = p_new.to(tl.bfloat16)
            tl.store(p_ptr + offs, p_bf16, mask=mask)
            if WRITE_SENDBUF:
                sb_off = tl.load(send_offs_ptr + pid_b)
                tl.store(send_buf_ptr + sb_off + offs, p_bf16, mask=mask)
        else:
            tl.store(p_ptr + offs, p_new, mask=mask)
            if WRITE_SENDBUF:
                sb_off = tl.load(send_offs_ptr + pid_b)
                tl.store(send_buf_ptr + sb_off + offs, p_new.to(tl.bfloat16), mask=mask)

    @triton.jit
    def _cans_step0_init_kernel(
        S_ptr,
        lam_ptr,
        Y_ptr,
        Z_ptr,
        Yh_ptr,
        r,
        s_y0,
        z_scale0,
        z_diag0,
        y_diag_eps,
        BLOCK: tl.constexpr,
    ):
        """Fused CANS Step-0 init: Y = S*(s_y0/lam) + y_diag_eps*I, Z = z_scale0*Y + z_diag0*I, Yh = fp16(Y)."""
        pid_blk = tl.program_id(0).to(tl.int64)
        pid_b = tl.program_id(1).to(tl.int64)
        r64 = tl.full((), r, tl.int64)
        n64 = r64 * r64
        offs = pid_blk * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        mask = offs < n64
        idx = pid_b * n64 + offs

        lam = tl.load(lam_ptr + pid_b).to(tl.float32)
        y_scale = s_y0 / lam
        s_val = tl.load(S_ptr + idx, mask=mask, other=0.0).to(tl.float32)
        row = offs // r64
        col = offs - row * r64
        is_diag = row == col
        y_val = s_val * y_scale + tl.where(is_diag, y_diag_eps, 0.0)
        z_val = y_val * z_scale0 + tl.where(is_diag, z_diag0, 0.0)

        tl.store(Y_ptr + idx, y_val, mask=mask)
        tl.store(Z_ptr + idx, z_val, mask=mask)
        tl.store(Yh_ptr + idx, y_val.to(tl.float16), mask=mask)

    @triton.jit
    def _cans_single_axpby_cast_kernel(
        A_ptr,
        tmp_ptr,
        Ah_ptr,
        beta,
        alpha,
        n_elements,
        BLOCK: tl.constexpr,
    ):
        """Fused CANS residual update + FP16 cast: A = beta*A + alpha*tmp; Ah = fp16(A)."""
        offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        mask = offs < n_elements
        a = tl.load(A_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        t = tl.load(tmp_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        a_new = beta * a + alpha * t
        tl.store(A_ptr + offs, a_new, mask=mask)
        tl.store(Ah_ptr + offs, a_new.to(tl.float16), mask=mask)

    @triton.jit
    def _cans_dual_axpby_cast_kernel(
        Y_ptr,
        tmpY_ptr,
        Yh_ptr,
        Z_ptr,
        tmpZ_ptr,
        Zh_ptr,
        beta_y,
        alpha_y,
        beta_z,
        alpha_z,
        n_elements,
        BLOCK: tl.constexpr,
    ):
        """Fused CANS dual residual update + dual FP16 cast for Y and Z in 1 kernel."""
        offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        mask = offs < n_elements
        y = tl.load(Y_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        ty = tl.load(tmpY_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        y_new = beta_y * y + alpha_y * ty
        tl.store(Y_ptr + offs, y_new, mask=mask)
        tl.store(Yh_ptr + offs, y_new.to(tl.float16), mask=mask)

        z = tl.load(Z_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        tz = tl.load(tmpZ_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        z_new = beta_z * z + alpha_z * tz
        tl.store(Z_ptr + offs, z_new, mask=mask)
        tl.store(Zh_ptr + offs, z_new.to(tl.float16), mask=mask)

    @triton.jit
    def _cans_final_sym_scale_kernel(
        Z_ptr,
        tmpZ_ptr,
        lam_ptr,
        out_ptr,
        r,
        beta_z,
        alpha_z,
        BLOCK: tl.constexpr,
    ):
        """Fused CANS Step-9 update + rsqrt(lam) scaling + symmetrization directly into out_ptr."""
        pid_x = tl.program_id(0)
        pid_y = tl.program_id(1)
        if pid_x < pid_y:
            return
        pid_b = tl.program_id(2).to(tl.int64)
        r64 = tl.full((), r, tl.int64)
        base = pid_b * r64 * r64
        rows = pid_y.to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        cols = pid_x.to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        rm = rows < r64
        cm = cols < r64
        m_ij = rm[:, None] & cm[None, :]
        off_ij = base + rows[:, None] * r64 + cols[None, :]

        rsqrt_lam = tl.rsqrt(tl.load(lam_ptr + pid_b).to(tl.float32))
        z_ij = tl.load(Z_ptr + off_ij, mask=m_ij, other=0.0).to(tl.float32)
        t_ij = tl.load(tmpZ_ptr + off_ij, mask=m_ij, other=0.0).to(tl.float32)
        w_ij = (beta_z * z_ij + alpha_z * t_ij) * rsqrt_lam

        if pid_x == pid_y:
            sym = 0.5 * (w_ij + tl.trans(w_ij))
            tl.store(out_ptr + off_ij, sym, mask=m_ij)
        else:
            m_ji = cm[:, None] & rm[None, :]
            off_ji = base + cols[:, None] * r64 + rows[None, :]
            z_ji = tl.load(Z_ptr + off_ji, mask=m_ji, other=0.0).to(tl.float32)
            t_ji = tl.load(tmpZ_ptr + off_ji, mask=m_ji, other=0.0).to(tl.float32)
            w_ji = (beta_z * z_ji + alpha_z * t_ji) * rsqrt_lam
            sym_ij = 0.5 * (w_ij + tl.trans(w_ji))
            tl.store(out_ptr + off_ij, sym_ij, mask=m_ij)
            tl.store(out_ptr + off_ji, tl.trans(sym_ij), mask=m_ji)

    @triton.jit
    def _kfac_indexed_sketch_mm_k4_kernel(
        X_ptr,
        idx_ptr,
        omega_ptr,
        out_ptr,
        d_feat,
        s_eff,
        stride_xm,
        stride_xd,
        stride_os,
        stride_ok,
        scale,
        HAS_IDX: tl.constexpr,
        ACCUMULATE: tl.constexpr,
        BLOCK_D: tl.constexpr,
        BLOCK_S: tl.constexpr,
    ):
        """Specialized zero-allocation K-FAC sub-block Rademacher sketch for k=4.

        Computes out[d, 0..3] (+)= scale * sum_{s=0..s_eff-1} X[idx[s], d] * omega[s, 0..3]
        directly from BF16/FP32 activations or grad_outputs without allocating X_sub.
        """
        pid_d = tl.program_id(0).to(tl.int64)
        d64 = tl.full((), d_feat, tl.int64)
        cols = pid_d * BLOCK_D + tl.arange(0, BLOCK_D).to(tl.int64)
        col_mask = cols < d64

        acc0 = tl.zeros((BLOCK_D,), dtype=tl.float32)
        acc1 = tl.zeros((BLOCK_D,), dtype=tl.float32)
        acc2 = tl.zeros((BLOCK_D,), dtype=tl.float32)
        acc3 = tl.zeros((BLOCK_D,), dtype=tl.float32)

        s_range = tl.arange(0, BLOCK_S).to(tl.int64)
        for s0 in tl.range(0, s_eff, BLOCK_S):
            s_offs = s0.to(tl.int64) + s_range
            s_mask = s_offs < s_eff
            if HAS_IDX:
                rows = tl.load(idx_ptr + s_offs, mask=s_mask, other=0).to(tl.int64)
            else:
                rows = s_offs

            x_tile = tl.load(
                X_ptr + rows[:, None] * stride_xm + cols[None, :] * stride_xd,
                mask=s_mask[:, None] & col_mask[None, :],
                other=0.0,
            ).to(tl.float32)

            om_base = omega_ptr + s_offs * stride_os
            w0 = tl.load(om_base + 0 * stride_ok, mask=s_mask, other=0.0).to(tl.float32)
            w1 = tl.load(om_base + 1 * stride_ok, mask=s_mask, other=0.0).to(tl.float32)
            w2 = tl.load(om_base + 2 * stride_ok, mask=s_mask, other=0.0).to(tl.float32)
            w3 = tl.load(om_base + 3 * stride_ok, mask=s_mask, other=0.0).to(tl.float32)

            acc0 += tl.sum(x_tile * w0[:, None], axis=0)
            acc1 += tl.sum(x_tile * w1[:, None], axis=0)
            acc2 += tl.sum(x_tile * w2[:, None], axis=0)
            acc3 += tl.sum(x_tile * w3[:, None], axis=0)

        acc0 *= scale
        acc1 *= scale
        acc2 *= scale
        acc3 *= scale

        out_base = out_ptr + cols * 4
        if ACCUMULATE:
            acc0 += tl.load(out_base + 0, mask=col_mask, other=0.0).to(tl.float32)
            acc1 += tl.load(out_base + 1, mask=col_mask, other=0.0).to(tl.float32)
            acc2 += tl.load(out_base + 2, mask=col_mask, other=0.0).to(tl.float32)
            acc3 += tl.load(out_base + 3, mask=col_mask, other=0.0).to(tl.float32)

        tl.store(out_base + 0, acc0, mask=col_mask)
        tl.store(out_base + 1, acc1, mask=col_mask)
        tl.store(out_base + 2, acc2, mask=col_mask)
        tl.store(out_base + 3, acc3, mask=col_mask)

    @triton.jit
    def _kfac_inner_prod_stage1_kernel(
        A_ptr,
        B_ptr,
        U_ptr,
        partial_ptr,
        n_per_mat,
        num_blocks,
        HAS_RMS_CAP: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """Stage-1 deterministic per-matrix inner product <A_b, B_b> (and optional ||U_b||_2^2)."""
        pid_blk = tl.program_id(0).to(tl.int64)
        pid_b = tl.program_id(1).to(tl.int64)
        n64 = tl.full((), n_per_mat, tl.int64)
        nb64 = tl.full((), num_blocks, tl.int64)
        base = pid_b * n64
        stride = nb64 * BLOCK

        acc = tl.zeros((BLOCK,), dtype=tl.float32)
        acc_u = tl.zeros((BLOCK,), dtype=tl.float32)
        offs = pid_blk * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        while tl.min(offs, axis=0) < n64:
            mask = offs < n64
            idx = base + offs
            a = tl.load(A_ptr + idx, mask=mask, other=0.0).to(tl.float32)
            b = tl.load(B_ptr + idx, mask=mask, other=0.0).to(tl.float32)
            acc += tl.where(mask, a * b, 0.0)
            if HAS_RMS_CAP:
                u = tl.load(U_ptr + idx, mask=mask, other=0.0).to(tl.float32)
                acc_u += tl.where(mask, u * u, 0.0)
            offs += stride
        tl.store(partial_ptr + (pid_b * 2) * nb64 + pid_blk, tl.sum(acc, axis=0))
        if HAS_RMS_CAP:
            tl.store(partial_ptr + (pid_b * 2 + 1) * nb64 + pid_blk, tl.sum(acc_u, axis=0))

    @triton.jit
    def _kfac_reduce_phi_kernel(
        partial_ptr,
        out_phi_ptr,
        scalars_ptr,
        n_per_mat,
        num_blocks,
        HAS_RMS_CAP: tl.constexpr,
        BLOCK_R: tl.constexpr,
    ):
        """Stage-2 deterministic reduction: phi[b] = max(sum_j partial[b, j] * s_ema, eps, phi_rms_floor).

        scalars_ptr layout for K-FAC:
          [0]=lr, [1]=beta1, [2]=wd_factor, [3]=kl_clip, [4]=s_ema, [5]=step_size, [6]=eps, [7]=max_u_rms
        """
        pid_b = tl.program_id(0).to(tl.int64)
        nb64 = tl.full((), num_blocks, tl.int64)
        cols = tl.arange(0, BLOCK_R).to(tl.int64)
        mask = cols < num_blocks
        vals = tl.load(
            partial_ptr + (pid_b * 2) * nb64 + cols, mask=mask, other=0.0
        ).to(tl.float32)
        s_ema = tl.load(scalars_ptr + 4).to(tl.float32)
        eps = tl.load(scalars_ptr + 6).to(tl.float32)
        phi = tl.maximum(tl.sum(vals, axis=0) * s_ema, eps)
        if HAS_RMS_CAP:
            u2_vals = tl.load(
                partial_ptr + (pid_b * 2 + 1) * nb64 + cols, mask=mask, other=0.0
            ).to(tl.float32)
            lr = tl.load(scalars_ptr + 0).to(tl.float32)
            kl_clip = tl.load(scalars_ptr + 3).to(tl.float32)
            max_u_rms = tl.load(scalars_ptr + 7).to(tl.float32)
            u_rms_sq = (tl.sum(u2_vals, axis=0) / tl.full((), n_per_mat, tl.float32)) * (s_ema * s_ema)
            denom_rms = tl.maximum(lr * lr * max_u_rms * max_u_rms, 1e-30)
            phi_rms_floor = kl_clip * (u_rms_sq / denom_rms)
            phi = tl.where((lr > 0.0) & (max_u_rms > 0.0), tl.maximum(phi, phi_rms_floor), phi)
        tl.store(out_phi_ptr + pid_b, phi)

    @triton.jit
    def _kfac_clip_mom_update_kernel(
        param_ptrs_ptr,
        U_ptr,
        M_ptr,
        phi_ptr,
        scalars_ptr,
        n_per_mat,
        IS_BF16: tl.constexpr,
        CAUTIOUS_WD: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """Fused K-FAC KL-clip + EMA momentum + decoupled/cautious WD + FP32/BF16 param write-back.

        scalars_ptr layout:
          [0]=lr, [1]=beta1, [2]=wd_factor, [3]=kl_clip, [4]=s_ema, [5]=step_size (-lr/bc1), [6]=eps
        """
        pid_blk = tl.program_id(0).to(tl.int64)
        pid_b = tl.program_id(1).to(tl.int64)
        n64 = tl.full((), n_per_mat, tl.int64)
        offs = pid_blk * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        mask = offs < n64

        lr = tl.load(scalars_ptr + 0).to(tl.float32)
        beta1 = tl.load(scalars_ptr + 1).to(tl.float32)
        wd_factor = tl.load(scalars_ptr + 2).to(tl.float32)
        kl_clip = tl.load(scalars_ptr + 3).to(tl.float32)
        s_ema = tl.load(scalars_ptr + 4).to(tl.float32)
        step_size = tl.load(scalars_ptr + 5).to(tl.float32)

        phi = tl.load(phi_ptr + pid_b).to(tl.float32)
        if lr > 0.0:
            denom = tl.maximum(phi * lr * lr, 1e-30)
            nu = tl.minimum(tl.sqrt(kl_clip / denom), 1.0)
        else:
            nu = 1.0
        u_scale = nu * s_ema
        one_m_b1 = 1.0 - beta1

        idx = pid_b * n64 + offs
        u_val = tl.load(U_ptr + idx, mask=mask, other=0.0).to(tl.float32)
        m_val = tl.load(M_ptr + idx, mask=mask, other=0.0).to(tl.float32)
        m_new = beta1 * m_val + one_m_b1 * (u_scale * u_val)
        tl.store(M_ptr + idx, m_new, mask=mask)

        if lr > 0.0:
            raw_ptr = tl.load(param_ptrs_ptr + pid_b)
            if IS_BF16:
                p_ptr = raw_ptr.to(tl.pointer_type(tl.bfloat16))
            else:
                p_ptr = raw_ptr.to(tl.pointer_type(tl.float32))
            p_val = tl.load(p_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            if CAUTIOUS_WD:
                eff_wd = tl.where((m_new * p_val) > 0.0, wd_factor, 1.0)
            else:
                eff_wd = wd_factor
            p_new = eff_wd * p_val + step_size * m_new
            if IS_BF16:
                tl.store(p_ptr + offs, p_new.to(tl.bfloat16), mask=mask)
            else:
                tl.store(p_ptr + offs, p_new, mask=mask)


# =============================================================================
# Python Wrappers for Shared Fused Kernels (with Automatic CPU/FP64 Fallbacks)
# =============================================================================


def _next_pow2(n: int) -> int:
    return 1 << (max(1, n) - 1).bit_length()


@torch.no_grad()
def symmetrize_inplace_(S: torch.Tensor, diag_add: float = 0.0) -> None:
    """In-place zero-allocation symmetrization S = 0.5*(S + S^T) (+ diag_add*I)."""
    if S.ndim == 2:
        S_3d = S.unsqueeze(0)
    elif S.ndim == 3:
        S_3d = S
    else:
        raise ValueError(f"Expected 2D or 3D square tensor, got {tuple(S.shape)}")
    B, r, r2 = S_3d.shape
    if r != r2:
        raise ValueError(f"Expected square matrix, got {tuple(S.shape)}")
    if B == 0 or r == 0:
        return
    if _can_use_triton_fp32(S_3d):
        block = 64 if r >= 2048 else 32
        n_tiles = triton.cdiv(r, block)
        _symmetrize_inplace_kernel[(n_tiles, n_tiles, B)](
            S_3d,
            r=r,
            diag_add=float(diag_add),
            HAS_DIAG_ADD=bool(diag_add != 0.0),
            BLOCK=block,
            num_warps=4,
        )
        return

    S_3d.copy_(0.5 * (S_3d + S_3d.mT))
    if diag_add != 0.0:
        S_3d.diagonal(dim1=-2, dim2=-1).add_(float(diag_add))


@torch.no_grad()
def fused_sym_rankk_ema_(
    S: torch.Tensor,
    Z: torch.Tensor,
    *,
    beta: float,
    alpha: float,
    diag_add: float = 0.0,
) -> None:
    """In-place covariance EMA `S = beta * S + alpha * (Z @ Z^T) (+ diag_add * I)` (no TF32).

    Uses symmetric tiled Triton kernels for `1 <= k <= 16` on CUDA FP32 (specialized
    register-unrolled path for `k == 4`, exact IEEE `tl.dot` path for `5 <= k <= 16`,
    1.2x-1.6x faster than cuBLAS non-TF32 `baddbmm` at r=4096..8192) and falls back cleanly
    to exact `no_tf32()` `baddbmm` for `k > 16`, CPU, or FP64.
    """
    B, r, _ = S.shape
    k = int(Z.shape[2])
    if B == 0 or r == 0 or k == 0:
        if diag_add != 0.0 and B > 0 and r > 0:
            S.mul_(float(beta))
            S.diagonal(dim1=-2, dim2=-1).add_(float(diag_add))
        return
    if k == 4 and _can_use_triton_fp32(S) and _can_use_triton_fp32(Z):
        block = 64 if r >= 256 else 32
        n_tiles = triton.cdiv(r, block)
        _sym_rank4_ema_kernel[(n_tiles, n_tiles, B)](
            S,
            Z,
            r=r,
            beta=float(beta),
            alpha=float(alpha),
            diag_add=float(diag_add),
            HAS_DIAG_ADD=bool(diag_add != 0.0),
            BLOCK=block,
            num_warps=4,
        )
        return
    if 1 <= k <= 16 and _can_use_triton_fp32(S) and _can_use_triton_fp32(Z):
        block = 64 if r >= 256 else 32
        n_tiles = triton.cdiv(r, block)
        k_pad = 16 if k > 4 else _next_pow2(k)
        _sym_rankk_ema_kernel[(n_tiles * n_tiles, B)](
            S,
            Z,
            r=r,
            k_cols=k,
            beta=float(beta),
            alpha=float(alpha),
            diag_add=float(diag_add),
            HAS_DIAG_ADD=bool(diag_add != 0.0),
            K_PAD=k_pad,
            BLOCK=block,
            num_warps=4,
        )
        return

    with no_tf32():
        S.baddbmm_(Z, Z.mT, beta=float(beta), alpha=float(alpha))
    if diag_add != 0.0:
        S.diagonal(dim1=-2, dim2=-1).add_(float(diag_add))


# Backward-compatible alias (all callers using fused_sym_rank4_ema_ automatically get rank-k support!)
fused_sym_rank4_ema_ = fused_sym_rankk_ema_


def _select_okls_syrk_tile(
    B: int,
    R: int,
    K: int,
    *,
    block_m: int | None = None,
    num_warps: int | None = None,
    num_stages: int | None = None,
) -> tuple[int, int, int, int]:
    """Select `(BLOCK, BLOCK_K, num_warps, num_stages)` with guaranteed `SMEM <= 96 KB`."""
    if block_m is not None:
        bm = int(block_m)
        if bm not in (32, 64, 128):
            raise ValueError(f"Unsupported block_m={bm}; expected 32, 64, or 128")
    elif R >= 128:
        bm = 64 if (B <= 1 and R <= 1024) else 128
    elif R >= 64:
        bm = 64
    else:
        bm = 32

    if bm == 128:
        bk = 64
        nw = 4 if num_warps is None else int(num_warps)
        ns = 3 if num_stages is None else int(num_stages)
    elif bm == 64:
        bk = 64 if K >= 64 else 32
        nw = 4 if num_warps is None else int(num_warps)
        ns = 3 if num_stages is None else int(num_stages)
    else:
        bk = 32
        nw = 4 if num_warps is None else int(num_warps)
        ns = 2 if num_stages is None else int(num_stages)
    return bm, bk, nw, ns


@torch.no_grad()
def fused_bf16_syrk_ema_(
    S: torch.Tensor,
    A_bf16: torch.Tensor,
    *,
    beta: float,
    alpha: float = 1.0,
    alpha_vec: torch.Tensor | None = None,
    diag_add: float = 0.0,
    transpose_a: bool = False,
    assume_symmetric_s: bool = False,
    use_tma: bool = True,
    block_m: int | None = None,
    num_warps: int | None = None,
    num_stages: int | None = None,
) -> None:
    """In-place zero-extra-VRAM symmetric BF16 Tensor Core SYRK EMA into FP32 `S`.

    Computes:
      S[b] <- beta * sym(S[b]) + scale[b] * (A[b] @ A[b]^T) + diag_add * I   (transpose_a=False)
      S[b] <- beta * sym(S[b]) + scale[b] * (A[b]^T @ A[b]) + diag_add * I   (transpose_a=True)
    where `scale[b]` is `alpha_vec[b]` if provided else scalar `alpha`.

    Uses a 1-launch Blackwell/Hopper 2D-TMA upper-triangle kernel with split-half FP32 EMA
    epilogue (`SMEM <= 96 KB`, 2 CTAs/SM, exact `0.0` bitwise symmetry, `0 B` temp VRAM) when
    `use_tma=True` and divisibility/alignment preconditions hold, falling back seamlessly to
    the universal upper-triangle pointer kernel or exact PyTorch path (CPU/FP64/tiny `r < 32`).
    Set `assume_symmetric_s=True` ONLY when `S` is already guaranteed bitwise symmetric (`S == S.mT`)
    to cut off-diagonal `S` HBM reads in half.
    """
    if S.ndim != 3:
        raise ValueError(f"Expected 3D (B, r, r) tensor S, got {tuple(S.shape)}")
    B, r, r2 = S.shape
    if r != r2:
        raise ValueError(f"Expected square (B, r, r) tensor S, got {tuple(S.shape)}")
    if B == 0 or r == 0:
        return
    if A_bf16.ndim != 3:
        raise ValueError(f"Expected 3D A_bf16 tensor, got {tuple(A_bf16.shape)}")
    k_dim = int(A_bf16.shape[1]) if transpose_a else int(A_bf16.shape[2])
    r_a = int(A_bf16.shape[2]) if transpose_a else int(A_bf16.shape[1])
    if A_bf16.shape[0] != B or r_a != r:
        raise ValueError(
            f"Incompatible A_bf16 shape {tuple(A_bf16.shape)} for S {tuple(S.shape)} (transpose_a={transpose_a})"
        )
    if alpha_vec is not None:
        if alpha_vec.ndim != 1 or int(alpha_vec.shape[0]) != B:
            raise ValueError(f"Expected 1D alpha_vec of length {B}, got {tuple(alpha_vec.shape)}")
        if alpha_vec.device != S.device:
            raise ValueError(f"alpha_vec device {alpha_vec.device} != S device {S.device}")

    if k_dim == 0:
        S.copy_(0.5 * (S + S.mT))
        S.mul_(float(beta))
        if diag_add != 0.0:
            S.diagonal(dim1=-2, dim2=-1).add_(float(diag_add))
        return

    if (
        _HAS_TRITON
        and S.is_cuda
        and A_bf16.is_cuda
        and S.device == A_bf16.device
        and S.dtype == torch.float32
        and A_bf16.dtype == torch.bfloat16
        and S.is_contiguous()
        and A_bf16.is_contiguous()
        and r >= 32
        and k_dim >= 16
        and (
            alpha_vec is None
            or (alpha_vec.is_cuda and alpha_vec.dtype == torch.float32 and alpha_vec.is_contiguous())
        )
    ):
        bm, bk, nw, ns = _select_okls_syrk_tile(
            B, r, k_dim, block_m=block_m, num_warps=num_warps, num_stages=num_stages
        )
        nb = triton.cdiv(r, bm)
        grid = (nb * (nb + 1) // 2, B)
        a_arg = alpha_vec if alpha_vec is not None else S
        sym_s = not bool(assume_symmetric_s)

        can_tma = bool(
            use_tma
            and _supports_host_tma(S.device)
            and (A_bf16.data_ptr() % 16 == 0)
            and (S.data_ptr() % 16 == 0)
            and (bm >= 64)
            and (r >= bm)
            and (r % bm == 0)
            and (k_dim >= bk)
            and ((k_dim % bk == 0) if transpose_a else (k_dim % 8 == 0))
        )
        if can_tma:
            if transpose_a:
                a_2d = A_bf16.view(B * k_dim, r)
                a_desc = _TritonTensorDescriptor.from_tensor(a_2d, [bk, bm])
            else:
                a_2d = A_bf16.view(B * r, k_dim)
                a_desc = _TritonTensorDescriptor.from_tensor(a_2d, [bm, bk])
            half = bm // 2
            s_2d = S.view(B * r, r)
            s_desc_mn = _TritonTensorDescriptor.from_tensor(s_2d, [bm, half])
            s_desc_nm = _TritonTensorDescriptor.from_tensor(s_2d, [half, bm])
            _okls_syrk_ema_bf16_2dtma_kernel[grid](
                a_desc,
                s_desc_mn,
                s_desc_nm,
                a_arg,
                r,
                k_dim,
                float(beta),
                float(diag_add),
                float(alpha),
                HAS_DIAG_ADD=bool(diag_add != 0.0),
                HAS_ALPHA_VEC=bool(alpha_vec is not None),
                TRANSPOSE_A=bool(transpose_a),
                SYMMETRIZE_S=sym_s,
                BLOCK=bm,
                HALF=half,
                BLOCK_K=bk,
                NUM_STAGES=ns,
                num_warps=nw,
            )
            return

        _bf16_syrk_ema_kernel[grid](
            S,
            A_bf16,
            a_arg,
            r=r,
            k_dim=k_dim,
            beta=float(beta),
            diag_add=float(diag_add),
            HAS_DIAG_ADD=bool(diag_add != 0.0),
            HAS_ALPHA_VEC=bool(alpha_vec is not None),
            ALPHA_SCALAR=float(alpha),
            TRANSPOSE_A=bool(transpose_a),
            SYMMETRIZE_S=sym_s,
            BM=bm,
            BK=bk,
            NUM_STAGES=ns,
            num_warps=nw,
        )
        return

    # Exact PyTorch fallback (small r, CPU, FP64, or non-contiguous)
    calc_dt = torch.float64 if S.dtype == torch.float64 else torch.float32
    A_w = A_bf16.to(dtype=calc_dt)
    dS = torch.bmm(A_w.mT, A_w) if transpose_a else torch.bmm(A_w, A_w.mT)
    S_sym = 0.5 * (S.to(dtype=calc_dt) + S.to(dtype=calc_dt).mT)
    if alpha_vec is not None:
        out = float(beta) * S_sym + dS * alpha_vec.to(dtype=calc_dt).view(B, 1, 1)
    else:
        out = float(beta) * S_sym + float(alpha) * dS
    out = 0.5 * (out + out.mT)
    if diag_add != 0.0:
        out.diagonal(dim1=-2, dim2=-1).add_(float(diag_add))
    S.copy_(out.to(dtype=S.dtype))


@torch.no_grad()
def orthogonalize_sketch_columns_(
    X: torch.Tensor,
    *,
    scale: float = 1.0,
    out: torch.Tensor | None = None,
    gram_buf: torch.Tensor | None = None,
    eye_k: torch.Tensor | None = None,
) -> torch.Tensor:
    """CUDA-graph-safe batched column orthonormalization `Q = scale * orth(X)` via (B, k, k) Cholesky.

    Avoids `torch.linalg.qr` (which can host-sync under CUDA Graphs) by forming the tiny
    `(B, k, k)` Gram matrix `G = X^T X + jitter * I` under `no_tf32()`, computing its
    Cholesky factor `L`, and solving `L Q^T = X^T` via `solve_triangular`.
    Zero-norm or rank-deficient inputs stay finite and smoothly fall back via adaptive jitter.
    """
    B, d, k = X.shape
    target = X if out is None else out
    if B == 0 or d == 0 or k == 0:
        if out is not None:
            out.copy_(X)
        return target
    if k == 1:
        nrm = torch.linalg.vector_norm(X, dim=1, keepdim=True).clamp_min(1e-12)
        torch.div(X, nrm, out=target)
        if scale != 1.0:
            target.mul_(float(scale))
        return target

    if (
        2 <= k <= 16
        and _can_use_triton_fp32(X)
        and _can_use_triton_fp32(target)
    ):
        k_pad = 4 if k <= 4 else (8 if k <= 8 else 16)
        block_d = 128 if k_pad <= 8 else 64
        _fused_ortho_cholesky_trsm_kernel[(B,)](
            X,
            target,
            scale=float(scale),
            d=d,
            k_cols=k,
            K_PAD=k_pad,
            BLOCK_D=block_d,
            num_warps=4,
        )
        return target

    work_dtype = torch.float64 if X.dtype == torch.float64 else torch.float32
    Xw = X if X.dtype == work_dtype else X.to(work_dtype)
    eye = (
        eye_k
        if (eye_k is not None and eye_k.shape == (1, k, k) and eye_k.device == X.device and eye_k.dtype == work_dtype)
        else torch.eye(k, device=X.device, dtype=work_dtype).unsqueeze(0)
    )
    with no_tf32():
        if gram_buf is not None and gram_buf.shape == (B, k, k) and gram_buf.dtype == work_dtype:
            torch.bmm(Xw.mT, Xw, out=gram_buf)
            G = gram_buf
        else:
            G = torch.bmm(Xw.mT, Xw)
        diag_mean = G.diagonal(dim1=-2, dim2=-1).mean(dim=-1, keepdim=True).clamp_min(1e-12)
        # Relative jitter 1e-6 guarantees strict SPD even for rank-deficient/zero sketches
        G.add_(eye * (1e-6 * diag_mean).unsqueeze(-1))
        L, _ = torch.linalg.cholesky_ex(G)
        Q_t = torch.linalg.solve_triangular(L, Xw.mT, upper=False)
        Q = Q_t.mT
        if scale != 1.0:
            Q = Q * float(scale)
    target.copy_(Q)
    return target


@torch.no_grad()
def fill_ortho_rademacher_philox_(
    out: torch.Tensor,
    seed_buf: torch.Tensor,
    scale: float,
    *,
    seed_offset: int = 0,
    out_bf16: torch.Tensor | None = None,
    gram_buf: torch.Tensor | None = None,
    eye_k: torch.Tensor | None = None,
    fallback_generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Fused Philox Rademacher + Cholesky QR orthonormalization directly into `out` (and optional `out_bf16`).

    On CUDA FP32 with `2 <= k <= 16`, executes in a SINGLE Triton kernel launch with zero
    HBM reads and zero cuSOLVER overhead (~5x faster than separate Philox + cuSOLVER QR!).
    """
    B, d, k = out.shape
    if B == 0 or d == 0 or k == 0:
        return out
    if (
        2 <= k <= 16
        and _can_use_triton_fp32(out)
        and seed_buf.is_cuda
        and (
            out_bf16 is None
            or (
                out_bf16.is_cuda
                and out_bf16.dtype == torch.bfloat16
                and out_bf16.is_contiguous()
                and out_bf16.shape == out.shape
            )
        )
    ):
        k_pad = 4 if k <= 4 else (8 if k <= 8 else 16)
        block_d = 128 if k_pad <= 8 else 64
        bf_arg = out_bf16 if out_bf16 is not None else out
        _fill_ortho_rademacher_philox_kernel[(B,)](
            out,
            bf_arg,
            seed_buf,
            seed_offset=int(seed_offset),
            scale=float(scale),
            d=d,
            k_cols=k,
            WRITE_BF16=(out_bf16 is not None),
            K_PAD=k_pad,
            BLOCK_D=block_d,
            num_warps=4,
        )
        return out

    fill_rademacher_philox_(
        out,
        seed_buf,
        1.0,
        seed_offset=seed_offset,
        fallback_generator=fallback_generator,
    )
    orthogonalize_sketch_columns_(out, scale=scale, gram_buf=gram_buf, eye_k=eye_k)
    if out_bf16 is not None:
        out_bf16.copy_(out)
    return out


@torch.no_grad()
def fused_cautious_mask_scale_(
    U: torch.Tensor,
    G: torch.Tensor,
    partial_buf: torch.Tensor,
    out_scale: torch.Tensor,
    *,
    min_frac: float = 1e-3,
) -> None:
    """Compute per-matrix cautious rescale factor `1.0 / max(mean(U * G > 0), min_frac)` (zero alloc)."""
    K = int(U.shape[0])
    n_per_mat = int(U.numel() // K) if K > 0 else 0
    if K == 0 or n_per_mat == 0:
        return
    if _can_use_triton_fp32(U) and _can_use_triton_fp32(G) and _can_use_triton_fp32(partial_buf):
        block = 1024
        num_blocks = int(partial_buf.shape[1])
        _cautious_mask_stage1_kernel[(num_blocks, K)](
            U,
            G,
            partial_buf,
            n_per_mat=n_per_mat,
            num_blocks=num_blocks,
            BLOCK=block,
            num_warps=4,
        )
        block_r = _next_pow2(num_blocks)
        _reduce_rows_cautious_scale_kernel[(K,)](
            partial_buf,
            out_scale,
            n_per_mat=n_per_mat,
            num_blocks=num_blocks,
            min_frac=float(min_frac),
            BLOCK_R=block_r,
            num_warps=2 if block_r <= 64 else 4,
        )
        return

    frac = ((U * G) > 0).to(torch.float32).mean(dim=(1, 2)).clamp_min(float(min_frac))
    out_scale.copy_(1.0 / frac)


@torch.no_grad()
def fused_kfac_gen_idx_omega_batch_(
    idx_batch: torch.Tensor,
    omega_batch: torch.Tensor,
    *,
    seed: int,
    n_tok: int,
    s_eff: int,
    has_idx: bool,
    fallback_generator: torch.Generator | None = None,
) -> None:
    """Fill `(L, s_eff)` token indices and `(L, s_eff, k)` Rademacher sketches in 1 CUDA launch."""
    num_layers = int(omega_batch.shape[0])
    k = int(omega_batch.shape[2])
    if num_layers == 0 or s_eff == 0:
        return
    if _can_use_triton_fp32(omega_batch) and idx_batch.is_cuda and idx_batch.dtype == torch.int64:
        block = 256
        grid = (triton.cdiv(s_eff, block), num_layers)
        _kfac_gen_idx_omega_batch_kernel[grid](
            idx_batch,
            omega_batch,
            seed=int(seed),
            n_tok=int(n_tok),
            s_eff=int(s_eff),
            stride_idx_l=int(idx_batch.stride(0)),
            stride_om_l=int(omega_batch.stride(0)),
            k=k,
            HAS_IDX=bool(has_idx),
            BLOCK=block,
            num_warps=2,
        )
        return

    if has_idx:
        torch.randint(
            0, n_tok, (num_layers, s_eff), out=idx_batch[:, :s_eff], generator=fallback_generator
        )
    bits = torch.randint(
        0,
        2,
        (num_layers, s_eff, k),
        device=omega_batch.device,
        dtype=torch.int8,
        generator=fallback_generator,
    )
    omega_batch[:, :s_eff, :].copy_(bits.to(omega_batch.dtype).mul_(2.0).sub_(1.0))


@torch.no_grad()
def fill_rademacher_philox_(
    out: torch.Tensor,
    seed_buf: torch.Tensor,
    scale: float,
    *,
    seed_offset: int = 0,
    fallback_generator: torch.Generator | None = None,
) -> None:
    """Fill `out` with uniform {-scale, +scale} Rademacher entries (zero temp alloc on CUDA)."""
    n = out.numel()
    if n == 0:
        return
    if _can_use_triton_fp32(out) and seed_buf.is_cuda:
        block = 1024
        grid = (triton.cdiv(n, block),)
        _fill_rademacher_philox_kernel[grid](
            out,
            seed_buf,
            seed_offset=int(seed_offset),
            n_elements=n,
            scale=float(scale),
            BLOCK=block,
            num_warps=4,
        )
        return

    bits = torch.randint(
        0, 2, out.shape, device=out.device, dtype=torch.int8, generator=fallback_generator
    )
    out.copy_(bits.to(out.dtype).mul_(2.0 * scale).sub_(scale))


@torch.no_grad()
def fused_shampoo_mom_graft_(
    G: torch.Tensor,
    M: torch.Tensor,
    V: torch.Tensor | None,
    partial_buf: torch.Tensor | None,
    out_graft_norm: torch.Tensor | None,
    scalars_buf: torch.Tensor,
    *,
    use_grafting: bool,
) -> None:
    """Fused Shampoo momentum + optional Adam grafting EMA + deterministic norm reduction."""
    K, m, n = G.shape
    n_per_mat = m * n
    if (
        _can_use_triton_fp32(G)
        and _can_use_triton_fp32(M)
        and (not use_grafting or (V is not None and _can_use_triton_fp32(V)))
        and scalars_buf.is_cuda
    ):
        block = 1024
        if use_grafting:
            assert V is not None and partial_buf is not None and out_graft_norm is not None
            num_blocks = int(partial_buf.shape[1])
            _shampoo_mom_graft_stage1_kernel[(num_blocks, K)](
                G,
                M,
                V,
                partial_buf,
                scalars_buf,
                n_per_mat=n_per_mat,
                num_blocks=num_blocks,
                USE_GRAFTING=True,
                BLOCK=block,
                num_warps=4,
            )
            block_r = _next_pow2(num_blocks)
            _reduce_rows_norm_kernel[(K,)](
                partial_buf,
                out_graft_norm,
                num_blocks=num_blocks,
                BLOCK_R=block_r,
                num_warps=2 if block_r <= 64 else 4,
            )
        else:
            num_blocks = min(256, triton.cdiv(n_per_mat, block))
            _shampoo_mom_graft_stage1_kernel[(num_blocks, K)](
                G,
                M,
                M,  # unused
                M,  # unused
                scalars_buf,
                n_per_mat=n_per_mat,
                num_blocks=num_blocks,
                USE_GRAFTING=False,
                BLOCK=block,
                num_warps=4,
            )
        return

    # CPU / FP64 fallback
    beta1 = float(scalars_buf[0].item())
    M.lerp_(G, 1.0 - beta1)
    if use_grafting:
        assert V is not None and out_graft_norm is not None
        beta2_graft = float(scalars_buf[1].item())
        inv_bc1 = float(scalars_buf[2].item())
        inv_bc2 = float(scalars_buf[3].item())
        eps_graft = float(scalars_buf[4].item())
        V.mul_(beta2_graft).addcmul_(G, G, value=1.0 - beta2_graft)
        denom = (V * inv_bc2).sqrt_().add_(eps_graft)
        u_graft = (M * inv_bc1) / denom
        out_graft_norm.copy_(torch.linalg.vector_norm(u_graft, dim=(1, 2)))


@torch.no_grad()
def fused_norm_deterministic_(
    X: torch.Tensor,
    partial_buf: torch.Tensor,
    out_norm: torch.Tensor,
) -> None:
    """Deterministic per-matrix L2 norm ||X[b]||_F into `out_norm[b]` (zero allocation)."""
    K = int(X.shape[0])
    n_per_mat = int(X.numel() // K) if K > 0 else 0
    if K == 0 or n_per_mat == 0:
        return
    if _can_use_triton_fp32(X) and _can_use_triton_fp32(partial_buf):
        block = 1024
        num_blocks = int(partial_buf.shape[1])
        _norm_sq_stage1_kernel[(num_blocks, K)](
            X,
            partial_buf,
            n_per_mat=n_per_mat,
            num_blocks=num_blocks,
            BLOCK=block,
            num_warps=4,
        )
        block_r = _next_pow2(num_blocks)
        _reduce_rows_norm_kernel[(K,)](
            partial_buf,
            out_norm,
            num_blocks=num_blocks,
            BLOCK_R=block_r,
            num_warps=2 if block_r <= 64 else 4,
        )
        return

    out_norm.copy_(torch.linalg.vector_norm(X, dim=(1, 2)))


@torch.no_grad()
def fused_shampoo_apply_update_(
    params: list[torch.nn.Parameter],
    param_ptrs: torch.Tensor | None,
    U: torch.Tensor,
    graft_norms: torch.Tensor | None,
    u_norms: torch.Tensor | None,
    scalars_buf: torch.Tensor,
    *,
    use_grafting: bool,
    all_fp32: bool,
    all_bf16: bool,
    G: torch.Tensor | None = None,
    cautious_scales: torch.Tensor | None = None,
    cautious: bool = False,
    cautious_wd: bool = False,
) -> None:
    """Fused Shampoo graft rescale + optional cautious mask/CWD + decoupled weight decay + write-back."""
    K = len(params)
    n_per_mat = int(U.numel() // K) if K > 0 else 0
    if K == 0 or n_per_mat == 0:
        return
    use_caut = bool(cautious and G is not None and cautious_scales is not None)
    if (
        _can_use_triton_fp32(U)
        and (not use_caut or (_can_use_triton_fp32(G) and cautious_scales is not None and cautious_scales.is_cuda))
        and param_ptrs is not None
        and param_ptrs.is_cuda
        and (all_fp32 or all_bf16)
        and all(p.is_contiguous() for p in params)
    ):
        block = 1024
        grid = (triton.cdiv(n_per_mat, block), K)
        gn_arg = graft_norms if use_grafting and graft_norms is not None else scalars_buf
        un_arg = u_norms if use_grafting and u_norms is not None else scalars_buf
        g_arg = G if use_caut and G is not None else U
        cs_arg = cautious_scales if use_caut and cautious_scales is not None else scalars_buf
        _shampoo_apply_update_kernel[grid](
            param_ptrs,
            U,
            g_arg,
            gn_arg,
            un_arg,
            cs_arg,
            scalars_buf,
            n_per_mat=n_per_mat,
            USE_GRAFTING=use_grafting,
            CAUTIOUS=use_caut,
            CAUTIOUS_WD=bool(cautious_wd),
            IS_BF16=all_bf16,
            BLOCK=block,
            num_warps=4,
        )
        return

    # Fallback path (CPU / FP64 / mixed dtypes / non-contiguous): always do WD+update in FP32 for non-FP32 params
    eps_norm = float(scalars_buf[5].item())
    lr = float(scalars_buf[6].item())
    wd_factor = float(scalars_buf[7].item())
    u_post_scale = float(scalars_buf[8].item())
    if use_grafting:
        assert graft_norms is not None and u_norms is not None
        eff_scales = -lr * (graft_norms / (u_norms * abs(u_post_scale) + eps_norm)) * u_post_scale
    else:
        eff_scales = None
    for i, p in enumerate(params):
        alpha_i = float(eff_scales[i].item()) if eff_scales is not None else (-lr * u_post_scale)
        u_i = U[i]
        if use_caut and G is not None and cautious_scales is not None:
            u_i = torch.where((u_i * G[i]) > 0.0, u_i * cautious_scales[i], torch.zeros_like(u_i))
        p_2d = param_as_2d(p.data, allow_conv2d=True)
        if p.dtype in (torch.float32, torch.float64):
            u_p = u_i.to(dtype=p.dtype)
            if wd_factor != 1.0:
                if cautious_wd:
                    p_2d.mul_(torch.where((u_p * p_2d) > 0.0, wd_factor, 1.0))
                else:
                    p_2d.mul_(wd_factor)
            p_2d.add_(u_p, alpha=alpha_i)
        else:
            p_fp32 = p_2d.float()
            if wd_factor != 1.0:
                if cautious_wd:
                    p_fp32.mul_(torch.where((u_i * p_fp32) > 0.0, wd_factor, 1.0))
                else:
                    p_fp32.mul_(wd_factor)
            p_fp32.add_(u_i, alpha=alpha_i)
            p_2d.copy_(p_fp32)


@torch.no_grad()
def fused_okls_nesterov_(
    G: torch.Tensor,
    M: torch.Tensor,
    N_out: torch.Tensor,
    beta1: float,
    nesterov_alpha: float = 1.0,
    *,
    N_bf16_out: torch.Tensor | None = None,
    write_fp32_n: bool = True,
) -> None:
    """Single-pass OKLS Nesterov / zero-buffer MARS-alpha momentum update into `N_out` and/or `N_bf16_out`.

    Uses exact convex MARS-alpha blend `n_beta = beta1 / (beta1 + alpha * (1 - beta1))` so
    `nesterov_alpha=1.0` gives bit-exact canonical OKLS Nesterov (`n_beta == beta1`),
    `nesterov_alpha=0.5` gives exact MARS-M (`gamma ~= 0.025` at `beta1=0.95`), and
    `nesterov_alpha=0.0` gives pure Heavy-Ball EMA (`N_out = M`).
    When `N_bf16_out` is provided with `write_fp32_n=False`, writes BF16 directly from registers
    (saving 160 MB HBM traffic per step on 2048x2048 OKLS steady apply!).
    """
    n = G.numel()
    if n == 0:
        return
    b1 = float(beta1)
    alpha = float(nesterov_alpha)
    denom = b1 + alpha * (1.0 - b1)
    n_beta = (b1 / denom) if denom > 0.0 else 0.0
    use_bf16 = (
        N_bf16_out is not None
        and N_bf16_out.is_cuda
        and N_bf16_out.dtype == torch.bfloat16
        and N_bf16_out.is_contiguous()
        and N_bf16_out.numel() == n
    )
    if _can_use_triton_fp32(G) and _can_use_triton_fp32(M) and _can_use_triton_fp32(N_out):
        block = 1024
        bf16_arg = N_bf16_out if use_bf16 and N_bf16_out is not None else N_out
        _okls_nesterov_kernel[(triton.cdiv(n, block),)](
            G,
            M,
            N_out,
            bf16_arg,
            beta1=b1,
            n_beta=n_beta,
            n_elements=n,
            WRITE_FP32_N=bool(write_fp32_n),
            WRITE_BF16_N=use_bf16,
            BLOCK=block,
            num_warps=4,
        )
        return

    M.lerp_(G, 1.0 - b1)
    torch.lerp(G, M, n_beta, out=N_out)
    if N_bf16_out is not None:
        N_bf16_out.copy_(N_out)


@torch.no_grad()
def fused_okls_param_update_(
    params: list[torch.nn.Parameter],
    param_ptrs: torch.Tensor | None,
    U: torch.Tensor,
    scalars_buf: torch.Tensor,
    s_shape: float,
    *,
    all_fp32: bool,
    all_bf16: bool,
    G: torch.Tensor | None = None,
    cautious_scales: torch.Tensor | None = None,
    cautious: bool = False,
    cautious_wd: bool = False,
    send_buf: torch.Tensor | None = None,
    send_offsets: torch.Tensor | None = None,
) -> bool:
    """Fused OKLS AdamC decay + optional cautious mask/CWD + muP update (+ optional BF16 send_buf).

    Returns True iff `send_buf` was populated directly in-register for every parameter in `params`.
    """
    K = len(params)
    n_per_mat = int(U.numel() // K) if K > 0 else 0
    if K == 0 or n_per_mat == 0:
        return False
    use_caut = bool(cautious and G is not None and cautious_scales is not None)
    write_sb = bool(
        send_buf is not None
        and send_offsets is not None
        and send_buf.is_cuda
        and send_buf.dtype == torch.bfloat16
        and send_offsets.is_cuda
    )
    if (
        _can_use_triton_fp32(U)
        and (not use_caut or (_can_use_triton_fp32(G) and cautious_scales is not None and cautious_scales.is_cuda))
        and param_ptrs is not None
        and param_ptrs.is_cuda
        and (all_fp32 or all_bf16)
        and all(p.is_contiguous() for p in params)
    ):
        block = 1024
        grid = (triton.cdiv(n_per_mat, block), K)
        g_arg = G if use_caut and G is not None else U
        cs_arg = cautious_scales if use_caut and cautious_scales is not None else scalars_buf
        sb_arg = send_buf if write_sb and send_buf is not None else U
        sb_offs_arg = send_offsets if write_sb and send_offsets is not None else param_ptrs
        _okls_param_update_kernel[grid](
            param_ptrs,
            U,
            g_arg,
            cs_arg,
            scalars_buf,
            sb_arg,
            sb_offs_arg,
            s_shape=float(s_shape),
            n_per_mat=n_per_mat,
            CAUTIOUS=use_caut,
            CAUTIOUS_WD=bool(cautious_wd),
            IS_BF16=all_bf16,
            WRITE_SENDBUF=write_sb,
            BLOCK=block,
            num_warps=4,
        )
        return write_sb

    lr_cmom = float(scalars_buf[0].item())
    decay_factor = float(scalars_buf[1].item())
    step_scale = lr_cmom * s_shape
    for i, p in enumerate(params):
        u_i = U[i]
        if use_caut and G is not None and cautious_scales is not None:
            u_i = torch.where((u_i * G[i]) > 0.0, u_i * cautious_scales[i], torch.zeros_like(u_i))
        p_2d = param_as_2d(p.data, allow_conv2d=True)
        if p.dtype in (torch.float32, torch.float64):
            u_p = u_i.to(dtype=p.dtype)
            if decay_factor != 1.0:
                if cautious_wd:
                    p_2d.mul_(torch.where((u_p * p_2d) > 0.0, decay_factor, 1.0))
                else:
                    p_2d.mul_(decay_factor)
            p_2d.add_(u_p, alpha=-step_scale)
        else:
            p_fp32 = p_2d.float()
            if decay_factor != 1.0:
                if cautious_wd:
                    p_fp32.mul_(torch.where((u_i * p_fp32) > 0.0, decay_factor, 1.0))
                else:
                    p_fp32.mul_(decay_factor)
            p_fp32.add_(u_i, alpha=-step_scale)
            p_2d.copy_(p_fp32)
    return False


@torch.no_grad()
def fused_cans_step0_init_(
    S: torch.Tensor,
    lam: torch.Tensor,
    Y: torch.Tensor,
    Z: torch.Tensor,
    Yh: torch.Tensor,
    *,
    s_y0: float,
    z_scale0: float,
    z_diag0: float,
    y_diag_eps: float = 0.0,
) -> None:
    B, r, _ = S.shape
    if _can_use_triton_fp32(S) and _can_use_triton_fp32(Y) and _can_use_triton_fp32(Z):
        block = 1024
        grid = (triton.cdiv(r * r, block), B)
        _cans_step0_init_kernel[grid](
            S,
            lam,
            Y,
            Z,
            Yh,
            r=r,
            s_y0=float(s_y0),
            z_scale0=float(z_scale0),
            z_diag0=float(z_diag0),
            y_diag_eps=float(y_diag_eps),
            BLOCK=block,
            num_warps=4,
        )
        return
    torch.mul(S, (s_y0 / lam).view(B, 1, 1), out=Y)
    if y_diag_eps != 0.0:
        Y.diagonal(dim1=-2, dim2=-1).add_(float(y_diag_eps))
    torch.mul(Y, z_scale0, out=Z)
    Z.diagonal(dim1=-2, dim2=-1).add_(z_diag0)
    Yh.copy_(Y)


@torch.no_grad()
def fused_cans_single_axpby_cast_(
    A: torch.Tensor,
    tmp: torch.Tensor,
    Ah: torch.Tensor,
    *,
    beta: float,
    alpha: float,
) -> None:
    n = A.numel()
    if _can_use_triton_fp32(A) and _can_use_triton_fp32(tmp):
        block = 1024
        _cans_single_axpby_cast_kernel[(triton.cdiv(n, block),)](
            A, tmp, Ah, beta=float(beta), alpha=float(alpha), n_elements=n, BLOCK=block, num_warps=4
        )
        return
    A.mul_(beta).add_(tmp, alpha=alpha)
    Ah.copy_(A)


@torch.no_grad()
def fused_cans_dual_axpby_cast_(
    Y: torch.Tensor,
    tmpY: torch.Tensor,
    Yh: torch.Tensor,
    Z: torch.Tensor,
    tmpZ: torch.Tensor,
    Zh: torch.Tensor,
    *,
    beta_y: float,
    alpha_y: float,
    beta_z: float,
    alpha_z: float,
) -> None:
    n = Y.numel()
    if (
        _can_use_triton_fp32(Y)
        and _can_use_triton_fp32(tmpY)
        and _can_use_triton_fp32(Z)
        and _can_use_triton_fp32(tmpZ)
    ):
        block = 1024
        _cans_dual_axpby_cast_kernel[(triton.cdiv(n, block),)](
            Y,
            tmpY,
            Yh,
            Z,
            tmpZ,
            Zh,
            beta_y=float(beta_y),
            alpha_y=float(alpha_y),
            beta_z=float(beta_z),
            alpha_z=float(alpha_z),
            n_elements=n,
            BLOCK=block,
            num_warps=4,
        )
        return
    Y.mul_(beta_y).add_(tmpY, alpha=alpha_y)
    Z.mul_(beta_z).add_(tmpZ, alpha=alpha_z)
    Yh.copy_(Y)
    Zh.copy_(Z)


@torch.no_grad()
def fused_cans_final_sym_scale_(
    Z: torch.Tensor,
    tmpZ: torch.Tensor,
    lam: torch.Tensor,
    out_P: torch.Tensor,
    *,
    beta_z: float,
    alpha_z: float,
) -> None:
    B, r, _ = Z.shape
    if _can_use_triton_fp32(Z) and _can_use_triton_fp32(tmpZ) and _can_use_triton_fp32(out_P):
        block = 64 if r >= 2048 else 32
        n_tiles = triton.cdiv(r, block)
        _cans_final_sym_scale_kernel[(n_tiles, n_tiles, B)](
            Z,
            tmpZ,
            lam,
            out_P,
            r=r,
            beta_z=float(beta_z),
            alpha_z=float(alpha_z),
            BLOCK=block,
            num_warps=4,
        )
        return
    W = (Z * beta_z + tmpZ * alpha_z) * torch.rsqrt(lam).view(B, 1, 1)
    out_P.copy_(0.5 * (W + W.mT))


@torch.no_grad()
def fused_kfac_indexed_sketch_mm_(
    X_2d: torch.Tensor,
    idx: torch.Tensor | None,
    omega: torch.Tensor,
    out_Z: torch.Tensor,
    *,
    scale: float,
    accumulate: bool,
) -> None:
    """Fused K-FAC sub-block row-gather + FP32 upcast + Rademacher sketch projection.

    Writes (or accumulates) `scale * (X_sub^T @ omega)` directly into `out_Z` `(d, k)`.
    """
    d_feat = int(X_2d.shape[1])
    s_eff = int(omega.shape[0])
    k = int(omega.shape[1])
    if (
        _HAS_TRITON
        and X_2d.is_cuda
        and out_Z.is_cuda
        and out_Z.dtype == torch.float32
        and out_Z.is_contiguous()
        and omega.dtype == torch.float32
        and k == 4
        and X_2d.dtype in (torch.float32, torch.bfloat16, torch.float16)
    ):
        block_d = 64
        block_s = 64
        grid = (triton.cdiv(d_feat, block_d),)
        idx_arg = idx if idx is not None else out_Z  # unused when HAS_IDX=False
        _kfac_indexed_sketch_mm_k4_kernel[grid](
            X_2d,
            idx_arg,
            omega,
            out_Z,
            d_feat=d_feat,
            s_eff=s_eff,
            stride_xm=int(X_2d.stride(0)),
            stride_xd=int(X_2d.stride(1)),
            stride_os=int(omega.stride(0)),
            stride_ok=int(omega.stride(1)),
            scale=float(scale),
            HAS_IDX=(idx is not None),
            ACCUMULATE=bool(accumulate),
            BLOCK_D=block_d,
            BLOCK_S=block_s,
            num_warps=4,
        )
        return

    # Fallback (CPU, FP64, or k != 4)
    X_sub = X_2d.index_select(0, idx) if idx is not None else X_2d
    with torch.amp.autocast(X_2d.device.type, enabled=False):
        X_w = X_sub.to(out_Z.dtype)
        if accumulate:
            out_Z.addmm_(X_w.t(), omega, beta=1.0, alpha=float(scale))
        else:
            torch.mm(X_w.t(), omega, out=out_Z)
            out_Z.mul_(float(scale))


@torch.no_grad()
def fused_kfac_inner_prod_phi_(
    Gt: torch.Tensor,
    AwGtAw: torch.Tensor,
    partial_buf: torch.Tensor,
    out_phi: torch.Tensor,
    scalars_buf: torch.Tensor,
    *,
    U: torch.Tensor | None = None,
    has_rms_cap: bool = False,
) -> None:
    """Deterministic per-matrix phi[b] = max(s_ema * <Gt[b], AwGtAw[b]>, eps) + optional RMS cap."""
    K = int(Gt.shape[0])
    n_per_mat = int(Gt.numel() // K) if K > 0 else 0
    if K == 0 or n_per_mat == 0:
        return
    use_cap = bool(has_rms_cap and U is not None)
    if (
        _can_use_triton_fp32(Gt)
        and _can_use_triton_fp32(AwGtAw)
        and _can_use_triton_fp32(partial_buf)
        and (not use_cap or _can_use_triton_fp32(U))
    ):
        block = 1024
        num_blocks = int(partial_buf.shape[-1])
        u_arg = U if use_cap and U is not None else Gt
        _kfac_inner_prod_stage1_kernel[(num_blocks, K)](
            Gt,
            AwGtAw,
            u_arg,
            partial_buf,
            n_per_mat=n_per_mat,
            num_blocks=num_blocks,
            HAS_RMS_CAP=use_cap,
            BLOCK=block,
            num_warps=4,
        )
        block_r = _next_pow2(num_blocks)
        _kfac_reduce_phi_kernel[(K,)](
            partial_buf,
            out_phi,
            scalars_buf,
            n_per_mat=n_per_mat,
            num_blocks=num_blocks,
            HAS_RMS_CAP=use_cap,
            BLOCK_R=block_r,
            num_warps=2 if block_r <= 64 else 4,
        )
        return

    s_ema = float(scalars_buf[4].item())
    eps = float(scalars_buf[6].item())
    phi = ((Gt * AwGtAw).sum(dim=(1, 2)) * s_ema).clamp_min(eps)
    if use_cap and U is not None:
        lr = float(scalars_buf[0].item())
        kl_clip = float(scalars_buf[3].item())
        max_u_rms = float(scalars_buf[7].item())
        if lr > 0.0 and max_u_rms > 0.0:
            u_rms_sq = U.square().mean(dim=(1, 2)) * (s_ema * s_ema)
            denom_rms = max(lr * lr * max_u_rms * max_u_rms, 1e-30)
            phi_rms_floor = kl_clip * (u_rms_sq / denom_rms)
            phi = torch.maximum(phi, phi_rms_floor)
    out_phi.copy_(phi)


@torch.no_grad()
def fused_kfac_clip_mom_update_(
    params: list[torch.nn.Parameter],
    param_ptrs: torch.Tensor | None,
    U: torch.Tensor,
    M: torch.Tensor,
    phi: torch.Tensor,
    scalars_buf: torch.Tensor,
    *,
    all_fp32: bool,
    all_bf16: bool,
    cautious_wd: bool = False,
) -> None:
    """Fused K-FAC KL trust-region clip + momentum EMA + decoupled/cautious WD + FP32/BF16 param step."""
    K = len(params)
    n_per_mat = int(U.numel() // K) if K > 0 else 0
    if K == 0 or n_per_mat == 0:
        return
    if (
        _can_use_triton_fp32(U)
        and _can_use_triton_fp32(M)
        and param_ptrs is not None
        and param_ptrs.is_cuda
        and (all_fp32 or all_bf16)
        and all(p.is_contiguous() for p in params)
    ):
        block = 1024
        grid = (triton.cdiv(n_per_mat, block), K)
        _kfac_clip_mom_update_kernel[grid](
            param_ptrs,
            U,
            M,
            phi,
            scalars_buf,
            n_per_mat=n_per_mat,
            IS_BF16=all_bf16,
            CAUTIOUS_WD=bool(cautious_wd),
            BLOCK=block,
            num_warps=4,
        )
        return

    # Fallback (CPU / FP64 / mixed dtypes / non-contiguous)
    lr = float(scalars_buf[0].item())
    beta1 = float(scalars_buf[1].item())
    wd_factor = float(scalars_buf[2].item())
    kl_clip = float(scalars_buf[3].item())
    s_ema = float(scalars_buf[4].item())
    step_size = float(scalars_buf[5].item())

    if lr > 0.0:
        denom = (phi * (lr * lr)).clamp_min(1e-30)
        nu = torch.sqrt(kl_clip / denom).clamp_max(1.0)
        u_scales = nu * s_ema
    else:
        u_scales = torch.full_like(phi, s_ema)

    M.mul_(beta1).add_(U * u_scales[:, None, None], alpha=1.0 - beta1)
    if lr > 0.0:
        for i, p in enumerate(params):
            if p.dtype in (torch.float32, torch.float64):
                m_p = M[i].to(p.dtype)
                if wd_factor != 1.0:
                    if cautious_wd:
                        p.data.mul_(torch.where((m_p * p.data) > 0.0, wd_factor, 1.0))
                    else:
                        p.data.mul_(wd_factor)
                p.data.add_(m_p, alpha=step_size)
            else:
                p_fp32 = p.data.float()
                m_f = M[i].float()
                if wd_factor != 1.0:
                    if cautious_wd:
                        p_fp32.mul_(torch.where((m_f * p_fp32) > 0.0, wd_factor, 1.0))
                    else:
                        p_fp32.mul_(wd_factor)
                p_fp32.add_(m_f, alpha=step_size)
                p.data.copy_(p_fp32)


__all__ = [
    "CautiousAdamW",
    "DeferredTimingDict",
    "StepTimingRecorder",
    "is_flat_contiguous",
    "same_flat_layout",
    "matrix_shape_2d",
    "param_as_2d",
    "partition_generic_model",
    "select_owned_specs",
    "resolve_aux_opt_kwargs",
    "build_hybrid_matrix_optimizer",
    "exact_eigh_power",
    "symmetrize_inplace_",
    "fused_sym_rank4_ema_",
    "fused_sym_rankk_ema_",
    "fused_bf16_syrk_ema_",
    "orthogonalize_sketch_columns_",
    "fill_ortho_rademacher_philox_",
    "fused_cautious_mask_scale_",
    "fused_kfac_gen_idx_omega_batch_",
    "fill_rademacher_philox_",
    "fused_shampoo_mom_graft_",
    "fused_norm_deterministic_",
    "fused_shampoo_apply_update_",
    "fused_okls_nesterov_",
    "fused_okls_param_update_",
    "fused_cans_step0_init_",
    "fused_cans_single_axpby_cast_",
    "fused_cans_dual_axpby_cast_",
    "fused_cans_final_sym_scale_",
    "fused_kfac_indexed_sketch_mm_",
    "fused_kfac_inner_prod_phi_",
    "fused_kfac_clip_mom_update_",
]
