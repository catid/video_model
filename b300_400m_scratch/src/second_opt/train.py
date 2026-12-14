"""Optimizer-agnostic 8-GPU DDP training & benchmarking harness.

Features:
  - Pluggable optimizer registry (`register_optimizer`) with automatic discovery of
    `second_opt.optimizers` (AdamW, Muon, Shampoo, OKLS, K-FAC).
  - Supports custom optimizers returning granular per-step timing breakdowns:
    {"stats_ms", "decomp_ms", "apply_ms", "sync_ms", "aux_ms"} and non-double-counted
    K-FAC hook timings {"hook_fwd_ms", "hook_bwd_ms"}.
  - Balanced ZeRO-1 layer/matrix sharding across 8 GPUs with async `_foreach_copy_`
    `all_gather` parameter sync overlapped concurrently with `aux_opt.step()`.
  - BF16 DDP gradient compression (`bf16_compress_hook`), `broadcast_buffers=False`,
    `static_graph=True`, tuned NV18 bucket size, double-buffered async CUDA stream
    data prefetching, and deferred CUDA event resolution (zero mid-step sync stalls).
  - Ultra-low-overhead multi-decay bias-corrected Model Weight EMA (`_foreach_lerp_`)
    with raw & EMA validation evaluation, position-bucketed final validation loss,
    training health diagnostics, and optional downstream eval hook.
"""

from __future__ import annotations

import argparse
import contextlib
import importlib
import inspect
import json
import math
import os
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator, Protocol

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.distributed.algorithms.ddp_comm_hooks import default_hooks as ddp_default_hooks
from torch.nn.parallel import DistributedDataParallel as DDP

from second_opt.data import (
    AsyncBatchPrefetcher,
    DistributedTokenLoader,
    FixedValidationLoader,
    discover_shards,
)
from second_opt.distributed import (
    CudaStepTimer,
    DistContext,
    RunningStats,
    ShardingPlan,
    broadcast_model_state,
    build_sharding_plan,
    cleanup_distributed,
    setup_distributed,
)
from second_opt.model import LlamaLM, ModelConfig, ParameterPartition, partition_parameters

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False

if _HAS_TRITON:

    @triton.jit
    def _dual_ema_kernel(
        w_ptr,
        s1_ptr,
        s2_ptr,
        n_elements,
        omb1,
        omb2,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elements
        w = tl.load(w_ptr + offs, mask=mask, other=0.0)
        s1 = tl.load(s1_ptr + offs, mask=mask, other=0.0)
        s2 = tl.load(s2_ptr + offs, mask=mask, other=0.0)
        tl.store(s1_ptr + offs, s1 + omb1 * (w - s1), mask=mask)
        tl.store(s2_ptr + offs, s2 + omb2 * (w - s2), mask=mask)

    @triton.jit
    def _triple_ema_kernel(
        w_ptr,
        s1_ptr,
        s2_ptr,
        s3_ptr,
        n_elements,
        omb1,
        omb2,
        omb3,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elements
        w = tl.load(w_ptr + offs, mask=mask, other=0.0)
        s1 = tl.load(s1_ptr + offs, mask=mask, other=0.0)
        s2 = tl.load(s2_ptr + offs, mask=mask, other=0.0)
        s3 = tl.load(s3_ptr + offs, mask=mask, other=0.0)
        tl.store(s1_ptr + offs, s1 + omb1 * (w - s1), mask=mask)
        tl.store(s2_ptr + offs, s2 + omb2 * (w - s2), mask=mask)
        tl.store(s3_ptr + offs, s3 + omb3 * (w - s3), mask=mask)


TIMING_KEYS = ("stats_ms", "decomp_ms", "apply_ms", "sync_ms", "aux_ms")
_HOOK_KEYS = ("hook_fwd_ms", "hook_bwd_ms", "hook_ms")


class ManagedOptimizer(Protocol):
    """Contract for pluggable optimizers used by the training harness."""

    param_groups: list[dict[str, Any]]

    def zero_grad(self, set_to_none: bool = True) -> None: ...

    def step(self) -> dict[str, float] | None: ...


OptimizerFactory = Callable[..., Any]
OPTIMIZER_REGISTRY: dict[str, OptimizerFactory] = {}


def register_optimizer(name: str) -> Callable[[OptimizerFactory], OptimizerFactory]:
    key = name.lower()

    def _decorator(fn: OptimizerFactory) -> OptimizerFactory:
        OPTIMIZER_REGISTRY[key] = fn
        return fn

    return _decorator


def discover_external_optimizers() -> None:
    """Import `second_opt.optimizers` if present so custom optimizers auto-register."""
    try:
        importlib.import_module("second_opt.optimizers")
    except ModuleNotFoundError as exc:
        if exc.name not in ("second_opt.optimizers", "second_opt"):
            raise


def _load_state_dict_preserving_groups(opt: Any, state_dict: dict[str, Any]) -> None:
    """Load `state_dict` into `opt` while preserving `param_groups` dict identity on leaf optimizers."""
    if isinstance(opt, torch.optim.Optimizer):
        old_pg_list = opt.param_groups
        old_groups = list(old_pg_list)
        opt.load_state_dict(state_dict)
        if len(old_groups) == len(opt.param_groups):
            for old_g, new_g in zip(old_groups, opt.param_groups):
                if old_g is not new_g:
                    old_g.clear()
                    old_g.update(new_g)
                old_g.setdefault("base_lr", float(old_g["lr"]))
            old_pg_list[:] = old_groups
            opt.param_groups = old_pg_list
        else:
            for g in opt.param_groups:
                g.setdefault("base_lr", float(g["lr"]))
    else:
        opt.load_state_dict(state_dict)


class HybridOptimizer:
    """Pairs a 2D-matrix optimizer with an auxiliary AdamW optimizer and async sharded sync.

    Overlaps `sharding.sync_parameters_async()` (NCCL `all_gather_into_tensor`) concurrently
    with `aux_opt.step()` (embeddings + RMSNorm) and exposes `step_async()` so the training
    loop avoids mid-step `torch.cuda.synchronize()` stalls.
    """

    def __init__(
        self,
        matrix_opt: Any | None,
        aux_opt: torch.optim.Optimizer | None,
        partition: ParameterPartition,
        sharding: ShardingPlan | None,
        shard_optimizer: bool,
        handles_own_sync: bool = False,
        *,
        graft_opt: torch.optim.Optimizer | None = None,
        donor_update_enabled: bool = True,
    ) -> None:
        self.matrix_opt = matrix_opt
        self.aux_opt = aux_opt
        self.graft_opt = graft_opt
        self.donor_update_enabled: bool = bool(donor_update_enabled)
        self.router_update_enabled: bool = True
        self.partition = partition
        self.sharding = sharding
        self.shard_optimizer = shard_optimizer
        self.handles_own_sync = handles_own_sync
        self._dual_stream_enabled: bool = False
        self._side_stream: torch.cuda.Stream | None = None
        self._opt_stream: torch.cuda.Stream | None = None
        self._opt_dev: torch.device | None = None
        self._ev_start: torch.cuda.Event | None = None
        self._ev_mlp_done: torch.cuda.Event | None = None
        self._ev_zclip_done: torch.cuda.Event | None = None
        self._ev_aux_done: torch.cuda.Event | None = None
        self._ev_trunk_ready: torch.cuda.Event | None = None
        self._trunk_pending: bool = False
        self.profile_timings: bool = True

        self._refresh_param_groups()

    def set_donor_update_enabled(self, enabled: bool) -> None:
        """Toggle DDP-safe Phase-1 donor freeze mask (skips donor weight/moment/WD updates when False)."""
        self.donor_update_enabled = bool(enabled)

    def set_router_update_enabled(self, enabled: bool) -> None:
        """Toggle GMoE `aux_router` optimizer state freeze (skips AdamW/CautiousAdamW moment & step updates when False)."""
        self.router_update_enabled = bool(enabled)

    @property
    def param_groups(self) -> list[dict[str, Any]]:
        """Dynamically return live child `param_groups` dicts (never orphaned across `load_state_dict`)."""
        groups: list[dict[str, Any]] = []
        if self.matrix_opt is not None:
            for g in self.matrix_opt.param_groups:
                g.setdefault("base_lr", float(g["lr"]))
                groups.append(g)
        if self.aux_opt is not None:
            for g in self.aux_opt.param_groups:
                g.setdefault("base_lr", float(g["lr"]))
                groups.append(g)
        if self.graft_opt is not None:
            for g in self.graft_opt.param_groups:
                g.setdefault("base_lr", float(g["lr"]))
                groups.append(g)
        return groups

    def _refresh_param_groups(self) -> list[dict[str, Any]]:
        """Refresh child wrappers and ensure `base_lr` is populated on every live group dict."""
        for sub in (self.matrix_opt, self.aux_opt, self.graft_opt):
            fn = getattr(sub, "_refresh_param_groups", None)
            if callable(fn):
                fn()
        return self.param_groups

    def state_dict(self) -> dict[str, Any]:
        sd: dict[str, Any] = {
            "matrix_opt": self.matrix_opt.state_dict() if self.matrix_opt is not None else None,
            "aux_opt": self.aux_opt.state_dict() if self.aux_opt is not None else None,
        }
        if self.graft_opt is not None:
            sd["graft_opt"] = self.graft_opt.state_dict()
        return sd

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        self.wait_trunk_ready(zero_matrix_grads=False)
        if self.matrix_opt is not None and state_dict.get("matrix_opt") is not None:
            _load_state_dict_preserving_groups(self.matrix_opt, state_dict["matrix_opt"])
        if self.aux_opt is not None and state_dict.get("aux_opt") is not None:
            _load_state_dict_preserving_groups(self.aux_opt, state_dict["aux_opt"])
        if self.graft_opt is not None and state_dict.get("graft_opt") is not None:
            _load_state_dict_preserving_groups(self.graft_opt, state_dict["graft_opt"])
        self._refresh_param_groups()

    def set_profile_timings(self, enabled: bool) -> None:
        """Toggle per-phase CUDA timing on matrix sub-optimizers without invalidating CUDAGraphs."""
        en = bool(enabled)
        self.profile_timings = en
        if self.matrix_opt is not None:
            fn = getattr(self.matrix_opt, "set_profile_timings", None)
            if callable(fn):
                fn(en)

    def on_precision_switch(self, *args: Any, **kwargs: Any) -> int:
        """Forward precision-switch refresh hooks (e.g. MXFP8 -> BF16 cooldown) to all sub-opts."""
        self.wait_trunk_ready(zero_matrix_grads=False)
        refreshed = 0
        for sub in (self.matrix_opt, self.aux_opt, self.graft_opt):
            if sub is None:
                continue
            fn = getattr(sub, "on_precision_switch", None) or getattr(sub, "request_refresh", None)
            if callable(fn):
                res = fn(*args, **kwargs)
                if isinstance(res, int):
                    refreshed += res
        return refreshed

    request_refresh = on_precision_switch

    def set_fused_clip_scale(self, clip_scale: torch.Tensor | None) -> None:
        """Bind or clear a static 0-D GPU `clip_scale` buffer across sub-optimizers."""
        for sub in (self.matrix_opt, self.aux_opt, self.graft_opt):
            if sub is None:
                continue
            fn = getattr(sub, "set_fused_clip_scale", None)
            if callable(fn):
                fn(clip_scale)

    def enable_dual_stream(self, enabled: bool = True) -> None:
        """Enable concurrent `mlp_opt` (side stream) || `attn_opt` (opt stream) execution."""
        self._dual_stream_enabled = bool(enabled)
        fn = getattr(self.matrix_opt, "enable_dual_stream", None)
        if callable(fn):
            fn(enabled)

    def _zero_matrix_grads(self, set_to_none: bool = True) -> None:
        if self.matrix_opt is not None:
            self.matrix_opt.zero_grad(set_to_none=set_to_none)
        if self.shard_optimizer and self.sharding is not None:
            for spec in self.partition.matrix_params:
                if set_to_none:
                    spec.param.grad = None
                elif spec.param.grad is not None:
                    spec.param.grad.zero_()
        if self.aux_opt is not None and getattr(self.aux_opt, "has_post_trunk", False):
            z_post = getattr(self.aux_opt, "zero_grad_post_trunk", None)
            if callable(z_post):
                z_post(set_to_none=set_to_none)

    def zero_grad_aux_only(self, set_to_none: bool = True) -> None:
        """Zero ONLY Phase-1 auxiliary + graft gradients (safe while deferred trunk + post_aux_conv are in flight)."""
        if self.aux_opt is not None:
            z_pre = getattr(self.aux_opt, "zero_grad_pre_trunk_only", None)
            if callable(z_pre):
                z_pre(set_to_none=set_to_none)
            else:
                self.aux_opt.zero_grad(set_to_none=set_to_none)
        if self.graft_opt is not None:
            self.graft_opt.zero_grad(set_to_none=set_to_none)

    def wait_trunk_ready(self, *, zero_matrix_grads: bool = False) -> None:
        """Idempotently join deferred trunk optimizer (`opt_stream`) onto `current_stream`."""
        if not self._trunk_pending:
            return
        self._trunk_pending = False
        if self._ev_trunk_ready is not None and torch.cuda.is_available():
            dev = self._opt_dev
            stream = (
                torch.cuda.current_stream(device=dev)
                if dev is not None
                else torch.cuda.current_stream()
            )
            stream.wait_event(self._ev_trunk_ready)
        if zero_matrix_grads:
            self._zero_matrix_grads(set_to_none=True)

    def launch_pending_bg_refresh(
        self, *, after_event: torch.cuda.Event | None = None
    ) -> int:
        """Launch any queued G9-S3c low-priority background OKLS Cholesky refresh."""
        fn = getattr(self.matrix_opt, "launch_pending_bg_refresh", None)
        return int(fn(after_event=after_event)) if callable(fn) else 0

    def set_refresh_freq(self, refresh_freq: int) -> None:
        """Update OKLS `refresh_freq` dynamically without invalidating CUDAGraphs (`CG == 1`)."""
        fn = getattr(self.matrix_opt, "set_refresh_freq", None)
        if callable(fn):
            fn(refresh_freq)

    set_okls_refresh_freq = set_refresh_freq

    def zero_grad(self, set_to_none: bool = True) -> None:
        if self._trunk_pending:
            self.wait_trunk_ready(zero_matrix_grads=False)
        self._zero_matrix_grads(set_to_none=set_to_none)
        self.zero_grad_aux_only(set_to_none=set_to_none)

    def close(self) -> None:
        """Release any optimizer resources (e.g. K-FAC forward/backward hooks)."""
        self.wait_trunk_ready(zero_matrix_grads=False)
        if self.matrix_opt is not None and hasattr(self.matrix_opt, "close"):
            self.matrix_opt.close()
        if self.aux_opt is not None and hasattr(self.aux_opt, "close"):
            self.aux_opt.close()
        if self.graft_opt is not None and hasattr(self.graft_opt, "close"):
            self.graft_opt.close()

    def step_async(
        self,
        *,
        ema: Any | None = None,
        ema_step: int | None = None,
        ema_progress: float | None = None,
        ema_prox_gamma: float = 0.0,
        ema_freeze_router: bool | None = None,
        ema_skip_param_ids: set[int] | None = None,
        ema_skip_data_ptrs: set[int] | None = None,
        defer_trunk_wait: bool = False,
    ) -> Callable[[], dict[str, float]]:
        """Launch Phase-1 aux update (`CautiousAdamW || sharded aux_conv + AG`) and Phase-2 trunk.

        Supports:
          - `W3-1b`: Concurrent `CautiousAdamW` (`aux_side_stream`) || 8-way ZeRO-1 sharded
            `aux_conv_normuon` + `"aux_conv"` BF16 `all_gather` (Collective #1) on `main_stream`.
          - Dual-stream split-phase trunk (`mlp_opt` + Collective #2 on `side_stream` ||
            `attn_opt` + Collective #3 + `ShardedPowerModelEMA.update()` + GPU-side waits on
            `opt_stream`). Deterministic NCCL order across all ranks:
            `#1 aux_conv AG -> #2 MLP AG -> #3 Attn AG`.
          - `W3-4` (`defer_trunk_wait=True`): returns immediately after Phase 1 (`ev_aux_done`)
            so Step `t+1` `stem + corr_enc` runs on `main_stream` concurrently with Phase 2 on
            `side_stream`/`opt_stream`; caller invokes idempotent `wait_trunk_ready(zero_matrix_grads=True)`
            right before `blocks[0]`!

        Returns a zero-argument `resolve()` closure to be invoked AFTER CUDA has been
        synchronized, returning the exact phase timing dict (plus `"ema_ms"` / `"trunk_bg_ms"`).
        """
        from second_opt.distributed import SplitPhaseShardingPlan

        if self._trunk_pending:
            self.wait_trunk_ready(zero_matrix_grads=False)

        # A rejected graft must never advance donor moments or EMA, even in phase 2.
        if self.graft_opt is not None and getattr(self.graft_opt, "should_skip", lambda: False)():
            self.graft_opt.record_skip()
            return lambda: {k: 0.0 for k in TIMING_KEYS}

        use_cuda = torch.cuda.is_available()
        cuda_dev = (
            next(
                (p.device for g in self.param_groups for p in g["params"] if p.is_cuda),
                None,
            )
            if use_cuda
            else None
        )
        do_sync = bool(
            self.shard_optimizer
            and self.sharding is not None
            and self.sharding.world_size > 1
            and not self.handles_own_sync
        )
        run_ema_here = ema is not None and ema_step is not None and float(ema_prox_gamma) <= 0.0
        can_overlap_ema = bool(run_ema_here and getattr(ema, "is_sharded", False))

        donor_en = bool(self.donor_update_enabled)
        router_en = bool(self.router_update_enabled)
        freeze_router_ema = (not router_en) if ema_freeze_router is None else bool(ema_freeze_router)

        eff_ema_skip_ids: set[int] = set(ema_skip_param_ids) if ema_skip_param_ids else set()
        eff_ema_skip_ptrs: set[int] = set(ema_skip_data_ptrs) if ema_skip_data_ptrs else set()
        if freeze_router_ema and run_ema_here:
            for pg in getattr(self, "param_groups", ()) or ():
                if str(pg.get("group_name", "")) == "aux_router":
                    for p in pg.get("params", ()) or ():
                        if isinstance(p, torch.Tensor):
                            eff_ema_skip_ids.add(id(p))
                            ptr = ModelEMA._safe_data_ptr(p)
                            if ptr != 0:
                                eff_ema_skip_ptrs.add(ptr)

        def _invoke_ema() -> None:
            assert ema is not None and ema_step is not None
            upd_fn = ema.update
            try:
                upd_params = inspect.signature(upd_fn).parameters
            except (TypeError, ValueError):
                upd_params = {}
            kw_ema: dict[str, Any] = {}
            if ema_progress is not None and "progress" in upd_params:
                kw_ema["progress"] = ema_progress
            if eff_ema_skip_ids and "skip_param_ids" in upd_params:
                kw_ema["skip_param_ids"] = eff_ema_skip_ids
            if eff_ema_skip_ptrs and "skip_data_ptrs" in upd_params:
                kw_ema["skip_data_ptrs"] = eff_ema_skip_ptrs
            if kw_ema:
                upd_fn(ema_step, **kw_ema)
                return
            if ema_progress is not None:
                try:
                    upd_fn(ema_step, progress=ema_progress)
                    return
                except TypeError:
                    pass
            upd_fn(ema_step)

        def _call_with_router_gate(fn: Callable[[], None]) -> None:
            if router_en or self.aux_opt is None:
                fn()
                return
            saved_router_grads: list[tuple[torch.nn.Parameter, torch.Tensor]] = []
            for pg in getattr(self.aux_opt, "param_groups", ()) or ():
                if str(pg.get("group_name", "")) == "aux_router":
                    for p in pg.get("params", ()) or ():
                        if p.grad is not None:
                            saved_router_grads.append((p, p.grad))
                            p.grad = None
            try:
                fn()
            finally:
                for p, g in saved_router_grads:
                    p.grad = g

        def _run_aux_step() -> None:
            if not donor_en or self.aux_opt is None:
                return
            step_sync_fn = getattr(self.aux_opt, "step_with_sync", None)
            if callable(step_sync_fn):
                _call_with_router_gate(
                    lambda: step_sync_fn(sharding=self.sharding if do_sync else None, do_sync=do_sync)
                )
            else:
                _call_with_router_gate(self.aux_opt.step)

        def _run_graft_step() -> None:
            if self.graft_opt is not None:
                self.graft_opt.step()

        if not use_cuda or cuda_dev is None:
            timings: dict[str, float] = {k: 0.0 for k in TIMING_KEYS}
            custom_breakdown: dict[str, float] | None = None

            if donor_en and self.matrix_opt is not None:
                t0 = time.perf_counter()
                ret = self.matrix_opt.step()
                mat_ms = (time.perf_counter() - t0) * 1000.0
                if isinstance(ret, dict):
                    custom_breakdown = ret
                    for k in TIMING_KEYS:
                        if k in ret:
                            timings[k] = float(ret[k])
                    for hk in _HOOK_KEYS:
                        if hk in ret:
                            timings[hk] = float(ret[hk])
                    if not any(k in ret for k in ("stats_ms", "decomp_ms", "apply_ms")):
                        timings["apply_ms"] = mat_ms
                else:
                    timings["apply_ms"] = mat_ms

            do_aux = donor_en and self.aux_opt is not None and (
                custom_breakdown is None or "aux_ms" not in custom_breakdown
            )
            sync_handle = None
            if donor_en and do_sync and self.sharding is not None:
                ts0 = time.perf_counter()
                sync_handle = self.sharding.sync_parameters_async()
                timings["sync_ms"] += (time.perf_counter() - ts0) * 1000.0
            if do_aux and self.aux_opt is not None:
                ta0 = time.perf_counter()
                _run_aux_step()
                timings["aux_ms"] = (time.perf_counter() - ta0) * 1000.0
            if self.graft_opt is not None:
                tg0 = time.perf_counter()
                _run_graft_step()
                timings["aux_ms"] += (time.perf_counter() - tg0) * 1000.0
            if can_overlap_ema:
                te0 = time.perf_counter()
                _invoke_ema()
                timings["ema_ms"] = (time.perf_counter() - te0) * 1000.0
            if sync_handle is not None:
                tw0 = time.perf_counter()
                sync_handle.wait()
                timings["sync_ms"] += (time.perf_counter() - tw0) * 1000.0
            if run_ema_here and not can_overlap_ema:
                te0 = time.perf_counter()
                _invoke_ema()
                timings["ema_ms"] = (time.perf_counter() - te0) * 1000.0

            return lambda: timings

        # CUDA async path: zero mid-step host synchronization!
        mat_evs: tuple[torch.cuda.Event, torch.cuda.Event] | None = None
        pack_evs: tuple[torch.cuda.Event, torch.cuda.Event] | None = None
        aux_evs: tuple[torch.cuda.Event, torch.cuda.Event] | None = None
        ema_evs: tuple[torch.cuda.Event, torch.cuda.Event] | None = None
        wait_evs: tuple[torch.cuda.Event, torch.cuda.Event] | None = None
        bg_evs: tuple[torch.cuda.Event, torch.cuda.Event] | None = None

        custom_breakdown_cuda: dict[str, float] | None = None
        has_composite = (
            self.matrix_opt is not None
            and getattr(self.matrix_opt, "mlp_opt", None) is not None
            and getattr(self.matrix_opt, "attn_opt", None) is not None
        )
        is_split = bool(
            do_sync
            and isinstance(self.sharding, SplitPhaseShardingPlan)
            and self.sharding.has_split
            and has_composite
        )
        can_defer = bool(
            donor_en
            and defer_trunk_wait
            and self.matrix_opt is not None
            and not self.handles_own_sync
            and float(ema_prox_gamma) <= 0.0
        )

        want_ev = bool(self.profile_timings)
        early_wait_evs: tuple[torch.cuda.Event, torch.cuda.Event] | None = None
        has_post_aux = bool(
            self.aux_opt is not None and getattr(self.aux_opt, "has_post_trunk", False)
        )

        # Legacy self-syncing optimizer path (e.g. K-FAC handles_own_sync=True)
        if self.handles_own_sync:
            if donor_en and self.matrix_opt is not None:
                if want_ev:
                    m0 = torch.cuda.Event(enable_timing=True)
                    m1 = torch.cuda.Event(enable_timing=True)
                    m0.record()
                ret = self.matrix_opt.step()
                if want_ev:
                    m1.record()
                    mat_evs = (m0, m1)
                if isinstance(ret, dict):
                    custom_breakdown_cuda = ret

            do_aux = donor_en and self.aux_opt is not None and (
                custom_breakdown_cuda is None or "aux_ms" not in custom_breakdown_cuda
            )
            if (do_aux and self.aux_opt is not None) or (self.graft_opt is not None):
                if want_ev:
                    a0 = torch.cuda.Event(enable_timing=True)
                    a1 = torch.cuda.Event(enable_timing=True)
                    a0.record()
                if do_aux and self.aux_opt is not None:
                    _run_aux_step()
                _run_graft_step()
                if want_ev:
                    a1.record()
                    aux_evs = (a0, a1)
            if run_ema_here:
                if want_ev:
                    e0 = torch.cuda.Event(enable_timing=True)
                    e1 = torch.cuda.Event(enable_timing=True)
                    e0.record()
                _invoke_ema()
                if want_ev:
                    e1.record()
                    ema_evs = (e0, e1)
        else:
            dev = cuda_dev
            self._opt_dev = dev
            main_stream = torch.cuda.current_stream(device=dev)

            if self._opt_stream is None or self._opt_stream.device != dev:
                self._opt_stream = torch.cuda.Stream(device=dev)
                self._ev_zclip_done = torch.cuda.Event()
                self._ev_aux_done = torch.cuda.Event()
                self._ev_trunk_ready = torch.cuda.Event()
            assert (
                self._ev_zclip_done is not None
                and self._ev_aux_done is not None
                and self._ev_trunk_ready is not None
            )
            opt_stream = self._opt_stream
            self._ev_zclip_done.record(main_stream)

            # Phase 1 (Pre-Stem on main_stream || high-prio aux_side_stream):
            # Runs Phase-1 aux (when donor_en) + replicated graft_opt strictly BEFORE _ev_aux_done & EMA!
            if (donor_en and self.aux_opt is not None) or (self.graft_opt is not None):
                if want_ev:
                    a0 = torch.cuda.Event(enable_timing=True)
                    a1 = torch.cuda.Event(enable_timing=True)
                    a0.record(main_stream)
                if donor_en and self.aux_opt is not None:
                    if has_post_aux and self.matrix_opt is not None:
                        _call_with_router_gate(
                            lambda: self.aux_opt.step_pre_trunk(  # type: ignore[union-attr]
                                sharding=self.sharding if do_sync else None,
                                do_sync=do_sync,
                            )
                        )
                    else:
                        _run_aux_step()
                _run_graft_step()
                if want_ev:
                    a1.record(main_stream)
                    aux_evs = (a0, a1)
            self._ev_aux_done.record(main_stream)

            # Phase 2 (Background on side_stream || opt_stream):
            # - On deferred steps (`can_defer=True`), gate Phase 2 on `_ev_aux_done` so Phase 1
            #   runs on 100% uncontested B300 SMs (~0.30 ms exposed!), then Phase 2 hides completely
            #   behind Step t+1 `stem`!
            # - Deterministic NCCL order across all ranks: #1 post_aux_conv AG -> #2 MLP AG -> #3 Attn AG.
            if donor_en and self.matrix_opt is not None:
                phase2_start_ev = self._ev_aux_done if can_defer else self._ev_zclip_done

                use_dual = bool(self._dual_stream_enabled and has_composite)
                if use_dual:
                    if self._side_stream is None or self._side_stream.device != dev:
                        self._side_stream = torch.cuda.Stream(device=dev)
                        self._ev_start = torch.cuda.Event()
                        self._ev_mlp_done = torch.cuda.Event()
                    assert self._ev_mlp_done is not None
                    side_stream = self._side_stream
                    mlp_opt = self.matrix_opt.mlp_opt  # type: ignore[union-attr]
                    attn_opt = self.matrix_opt.attn_opt  # type: ignore[union-attr]

                    # Trap #2 belt-and-suspenders: record stream ownership for deferred Phase-2 grads.
                    # Under W3-4b, `post_aux_conv_opt` and `mlp_opt` execute on `side_stream`,
                    # while `attn_opt` executes concurrently on `opt_stream`.
                    if can_defer:
                        if has_post_aux and self.aux_opt is not None:
                            rec_post = getattr(self.aux_opt, "record_post_trunk_grad_stream", None)
                            if callable(rec_post):
                                rec_post(side_stream)
                        for grp in mlp_opt.param_groups:
                            for p in grp["params"]:
                                if p.grad is not None and p.grad.is_cuda:
                                    p.grad.record_stream(side_stream)
                        for grp in attn_opt.param_groups:
                            for p in grp["params"]:
                                if p.grad is not None and p.grad.is_cuda:
                                    p.grad.record_stream(opt_stream)

                    sub_dicts: list[dict[str, float]] = []
                    opt_stream.wait_event(phase2_start_ev)
                    side_stream.wait_event(phase2_start_ev)

                    bg0: torch.cuda.Event | None = None
                    bg1: torch.cuda.Event | None = None
                    if want_ev:
                        bg0 = torch.cuda.Event(enable_timing=True)
                        bg1 = torch.cuda.Event(enable_timing=True)
                        bg0.record(opt_stream)

                    # W3-4c (`#891` Lever 2B): Deterministic NCCL order across ALL 8 ranks:
                    #   #1 "mlp" AG (side_stream, 0->1.7ms -> NVLink 1.7->2.7ms)
                    #   #2 "attn" AG (opt_stream, 0->1.8ms -> NVLink 2.7->3.25ms, 0 bubble!)
                    #   #3 "aux_conv" AG (side_stream post_aux 1.7->2.9ms -> NVLink 3.25->3.33ms)
                    # Matches `SplitPhaseShardingPlan.sync_parameters()` order (`distributed.py:781-783`).
                    mlp_handle = None
                    attn_handle = None
                    post_aux_handle = None
                    full_handle = None

                    # 1. Side stream (first half): mlp_opt + Collective #1 ("mlp" AG FIRST!)
                    with torch.cuda.stream(side_stream):
                        mlp_ret = mlp_opt.step()
                        if is_split:
                            assert isinstance(self.sharding, SplitPhaseShardingPlan)
                            mlp_packed = bool(getattr(mlp_opt, "_sendbuf_packed_this_step", False))
                            mlp_handle = self.sharding.sync_phase_async(
                                "mlp",
                                skip_pack=mlp_packed,
                                comm_dtype=self.sharding.default_comm_dtype,
                            )
                    if isinstance(mlp_ret, dict):
                        sub_dicts.append(mlp_ret)

                    # 2. Opt stream (concurrent with side_stream): attn_opt + Collective #2 ("attn" AG SECOND!)
                    with torch.cuda.stream(opt_stream):
                        if want_ev:
                            m0 = torch.cuda.Event(enable_timing=True)
                            m1 = torch.cuda.Event(enable_timing=True)
                            m0.record(opt_stream)
                        attn_ret = attn_opt.step()
                        if want_ev:
                            m1.record(opt_stream)
                            mat_evs = (m0, m1)
                        if isinstance(attn_ret, dict):
                            sub_dicts.append(attn_ret)
                        if sub_dicts:
                            custom_breakdown_cuda = {"_sub_dicts": sub_dicts}  # type: ignore[dict-item]

                        if is_split:
                            assert isinstance(self.sharding, SplitPhaseShardingPlan)
                            if want_ev:
                                p0 = torch.cuda.Event(enable_timing=True)
                                p1 = torch.cuda.Event(enable_timing=True)
                                p0.record(opt_stream)
                            attn_packed = bool(getattr(attn_opt, "_sendbuf_packed_this_step", False))
                            attn_handle = self.sharding.sync_phase_async(
                                "attn",
                                skip_pack=attn_packed,
                                comm_dtype=self.sharding.default_comm_dtype,
                            )
                            if want_ev:
                                p1.record(opt_stream)
                                pack_evs = (p0, p1)

                    # 3. Side stream (second half, overlapped with AG #1+#2): post_aux_conv_opt + Collective #3 ("aux_conv" AG THIRD!)
                    with torch.cuda.stream(side_stream):
                        if has_post_aux and self.aux_opt is not None:
                            post_aux_handle = self.aux_opt.step_post_trunk_async(  # type: ignore[union-attr]
                                sharding=self.sharding if do_sync else None,
                                do_sync=do_sync,
                            )
                        # Record AFTER BOTH mlp_opt AND post_aux_conv_opt local owned writes finish
                        # so ShardedPowerModelEMA on opt_stream sees updated owned weights for both!
                        self._ev_mlp_done.record(side_stream)

                    # 4. Opt stream tail (W3-4d): overlap mlp+attn AG waits & BF16->FP32 unpacks
                    #    concurrently with side_stream's post_aux_conv_opt BEFORE waiting _ev_mlp_done!
                    #    (Remote mlp/attn params are strictly disjoint from post_aux_conv_opt & owned EMA.)
                    with torch.cuda.stream(opt_stream):
                        if mlp_handle is not None or attn_handle is not None:
                            if want_ev:
                                ew0 = torch.cuda.Event(enable_timing=True)
                                ew1 = torch.cuda.Event(enable_timing=True)
                                ew0.record(opt_stream)
                            if mlp_handle is not None:
                                mlp_handle.wait()
                            if attn_handle is not None:
                                attn_handle.wait()
                            if want_ev:
                                ew1.record(opt_stream)
                                early_wait_evs = (ew0, ew1)

                        opt_stream.wait_event(self._ev_mlp_done)
                        if not can_defer:
                            opt_stream.wait_event(self._ev_aux_done)

                        if do_sync and not is_split and self.sharding is not None:
                            if want_ev:
                                p0 = torch.cuda.Event(enable_timing=True)
                                p1 = torch.cuda.Event(enable_timing=True)
                                p0.record(opt_stream)
                            full_handle = self.sharding.sync_parameters_async()
                            if want_ev:
                                p1.record(opt_stream)
                                pack_evs = (p0, p1)

                        if run_ema_here and (can_overlap_ema or not do_sync):
                            if want_ev:
                                e0 = torch.cuda.Event(enable_timing=True)
                                e1 = torch.cuda.Event(enable_timing=True)
                                e0.record(opt_stream)
                            _invoke_ema()
                            if want_ev:
                                e1.record(opt_stream)
                                ema_evs = (e0, e1)

                        if post_aux_handle is not None or full_handle is not None:
                            if want_ev:
                                w0 = torch.cuda.Event(enable_timing=True)
                                w1 = torch.cuda.Event(enable_timing=True)
                                w0.record(opt_stream)
                            if post_aux_handle is not None:
                                post_aux_handle.wait()
                            if full_handle is not None:
                                full_handle.wait()
                            if want_ev:
                                w1.record(opt_stream)
                                wait_evs = (w0, w1)

                        if run_ema_here and not can_overlap_ema and do_sync:
                            if want_ev:
                                e0 = torch.cuda.Event(enable_timing=True)
                                e1 = torch.cuda.Event(enable_timing=True)
                                e0.record(opt_stream)
                            _invoke_ema()
                            if want_ev:
                                e1.record(opt_stream)
                                ema_evs = (e0, e1)

                        if want_ev and bg0 is not None and bg1 is not None:
                            bg1.record(opt_stream)
                            bg_evs = (bg0, bg1)
                        self._ev_trunk_ready.record(opt_stream)
                else:
                    # Single-stream trunk (non-dual composite or standalone matrix_opt) on opt_stream
                    if can_defer:
                        if has_post_aux and self.aux_opt is not None:
                            rec_post = getattr(self.aux_opt, "record_post_trunk_grad_stream", None)
                            if callable(rec_post):
                                rec_post(opt_stream)
                        for grp in self.matrix_opt.param_groups:
                            for p in grp["params"]:
                                if p.grad is not None and p.grad.is_cuda:
                                    p.grad.record_stream(opt_stream)

                    opt_stream.wait_event(phase2_start_ev)
                    with torch.cuda.stream(opt_stream):
                        bg0 = None
                        bg1 = None
                        if want_ev:
                            bg0 = torch.cuda.Event(enable_timing=True)
                            bg1 = torch.cuda.Event(enable_timing=True)
                            bg0.record(opt_stream)

                        mlp_handle = None
                        attn_handle = None
                        sync_handle = None
                        post_aux_handle = None
                        if is_split:
                            assert isinstance(self.sharding, SplitPhaseShardingPlan)
                            mlp_opt = self.matrix_opt.mlp_opt  # type: ignore[union-attr]
                            attn_opt = self.matrix_opt.attn_opt  # type: ignore[union-attr]
                            sub_dicts = []
                            if want_ev:
                                m0 = torch.cuda.Event(enable_timing=True)
                                m1 = torch.cuda.Event(enable_timing=True)
                                m0.record(opt_stream)
                            mlp_ret = mlp_opt.step()
                            if isinstance(mlp_ret, dict):
                                sub_dicts.append(mlp_ret)
                            mlp_packed = bool(getattr(mlp_opt, "_sendbuf_packed_this_step", False))
                            mlp_handle = self.sharding.sync_phase_async(
                                "mlp",
                                skip_pack=mlp_packed,
                                comm_dtype=self.sharding.default_comm_dtype,
                            )
                            attn_ret = attn_opt.step()
                            if isinstance(attn_ret, dict):
                                sub_dicts.append(attn_ret)
                            if want_ev:
                                m1.record(opt_stream)
                                mat_evs = (m0, m1)
                            if sub_dicts:
                                custom_breakdown_cuda = {"_sub_dicts": sub_dicts}  # type: ignore[dict-item]
                            if want_ev:
                                p0 = torch.cuda.Event(enable_timing=True)
                                p1 = torch.cuda.Event(enable_timing=True)
                                p0.record(opt_stream)
                            attn_packed = bool(getattr(attn_opt, "_sendbuf_packed_this_step", False))
                            attn_handle = self.sharding.sync_phase_async(
                                "attn",
                                skip_pack=attn_packed,
                                comm_dtype=self.sharding.default_comm_dtype,
                            )
                            if want_ev:
                                p1.record(opt_stream)
                                pack_evs = (p0, p1)
                        else:
                            if want_ev:
                                m0 = torch.cuda.Event(enable_timing=True)
                                m1 = torch.cuda.Event(enable_timing=True)
                                m0.record(opt_stream)
                            ret = self.matrix_opt.step()
                            if want_ev:
                                m1.record(opt_stream)
                                mat_evs = (m0, m1)
                            if isinstance(ret, dict):
                                custom_breakdown_cuda = ret
                            if do_sync and self.sharding is not None:
                                if want_ev:
                                    p0 = torch.cuda.Event(enable_timing=True)
                                    p1 = torch.cuda.Event(enable_timing=True)
                                    p0.record(opt_stream)
                                if isinstance(self.sharding, SplitPhaseShardingPlan):
                                    mat_packed = bool(
                                        getattr(self.matrix_opt, "_sendbuf_packed_this_step", False)
                                    )
                                    sync_handle = self.sharding.sync_phase_async(
                                        "full",
                                        skip_pack=mat_packed,
                                        comm_dtype=self.sharding.default_comm_dtype,
                                    )
                                else:
                                    sync_handle = self.sharding.sync_parameters_async()
                                if want_ev:
                                    p1.record(opt_stream)
                                    pack_evs = (p0, p1)

                        # W3-4c: Consistent single-stream collective order (#1 mlp -> #2 attn -> #3 aux_conv)
                        if has_post_aux and self.aux_opt is not None:
                            post_aux_handle = self.aux_opt.step_post_trunk_async(  # type: ignore[union-attr]
                                sharding=self.sharding if do_sync else None,
                                do_sync=do_sync,
                            )

                        if not can_defer:
                            opt_stream.wait_event(self._ev_aux_done)
                        if run_ema_here and (can_overlap_ema or not do_sync):
                            if want_ev:
                                e0 = torch.cuda.Event(enable_timing=True)
                                e1 = torch.cuda.Event(enable_timing=True)
                                e0.record(opt_stream)
                            _invoke_ema()
                            if want_ev:
                                e1.record(opt_stream)
                                ema_evs = (e0, e1)

                        if (
                            mlp_handle is not None
                            or attn_handle is not None
                            or post_aux_handle is not None
                            or sync_handle is not None
                        ):
                            if want_ev:
                                w0 = torch.cuda.Event(enable_timing=True)
                                w1 = torch.cuda.Event(enable_timing=True)
                                w0.record(opt_stream)
                            if mlp_handle is not None:
                                mlp_handle.wait()
                            if attn_handle is not None:
                                attn_handle.wait()
                            if post_aux_handle is not None:
                                post_aux_handle.wait()
                            if sync_handle is not None:
                                sync_handle.wait()
                            if want_ev:
                                w1.record(opt_stream)
                                wait_evs = (w0, w1)

                        if run_ema_here and not can_overlap_ema and do_sync:
                            if want_ev:
                                e0 = torch.cuda.Event(enable_timing=True)
                                e1 = torch.cuda.Event(enable_timing=True)
                                e0.record(opt_stream)
                            _invoke_ema()
                            if want_ev:
                                e1.record(opt_stream)
                                ema_evs = (e0, e1)

                        if want_ev and bg0 is not None and bg1 is not None:
                            bg1.record(opt_stream)
                            bg_evs = (bg0, bg1)
                        self._ev_trunk_ready.record(opt_stream)

                self._trunk_pending = True
                if not can_defer:
                    self.wait_trunk_ready(zero_matrix_grads=False)
            elif run_ema_here:
                if want_ev:
                    e0 = torch.cuda.Event(enable_timing=True)
                    e1 = torch.cuda.Event(enable_timing=True)
                    e0.record(main_stream)
                _invoke_ema()
                if want_ev:
                    e1.record(main_stream)
                    ema_evs = (e0, e1)

        def _elapsed_ms(ev_pair: tuple[torch.cuda.Event, torch.cuda.Event]) -> float:
            if not ev_pair[1].query():
                ev_pair[1].synchronize()
            return float(ev_pair[0].elapsed_time(ev_pair[1]))

        def _resolve() -> dict[str, float]:
            out: dict[str, float] = {k: 0.0 for k in TIMING_KEYS}
            if mat_evs is not None:
                mat_ms = _elapsed_ms(mat_evs)
                if custom_breakdown_cuda is not None:
                    if "_sub_dicts" in custom_breakdown_cuda:
                        for d in custom_breakdown_cuda["_sub_dicts"]:  # type: ignore[union-attr]
                            for k in ("stats_ms", "decomp_ms", "apply_ms"):
                                if k in d:
                                    out[k] += float(d[k])
                    else:
                        for k in TIMING_KEYS:
                            if k in custom_breakdown_cuda:
                                out[k] = float(custom_breakdown_cuda[k])
                        for hk in _HOOK_KEYS:
                            if hk in custom_breakdown_cuda:
                                out[hk] = float(custom_breakdown_cuda[hk])
                        if not any(
                            k in custom_breakdown_cuda for k in ("stats_ms", "decomp_ms", "apply_ms")
                        ):
                            out["apply_ms"] = mat_ms
                else:
                    out["apply_ms"] = mat_ms
            elif custom_breakdown_cuda is not None and "_sub_dicts" in custom_breakdown_cuda:
                for d in custom_breakdown_cuda["_sub_dicts"]:  # type: ignore[union-attr]
                    for k in ("stats_ms", "decomp_ms", "apply_ms"):
                        if k in d:
                            out[k] += float(d[k])

            if pack_evs is not None:
                out["sync_ms"] += _elapsed_ms(pack_evs)
            if early_wait_evs is not None:
                out["sync_ms"] += _elapsed_ms(early_wait_evs)
            if wait_evs is not None:
                out["sync_ms"] += _elapsed_ms(wait_evs)
            if aux_evs is not None:
                out["aux_ms"] = _elapsed_ms(aux_evs)
            if ema_evs is not None:
                out["ema_ms"] = _elapsed_ms(ema_evs)
            if can_defer:
                out["trunk_bg_ms"] = _elapsed_ms(bg_evs) if bg_evs is not None else 0.0
            return out

        return _resolve

    def step(self) -> dict[str, float]:
        resolve = self.step_async()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        return resolve()


class ModelEMA:
    """Ultra-low-overhead multi-decay Model Weight EMA with fused single-pass Triton kernels.

    Maintains deduplicated FP32 shadow copies for one or more decay rates (e.g. `0.985, 0.99, 0.995`).
    For 2 or 3 decays on CUDA, large tensors (`numel >= 65536`) are updated via a single-pass
    fused Triton kernel that reads each model weight tensor ONCE across all shadows (cutting
    weight HBM reads by 2x-3x), while tiny 1D norm weights use `_foreach_lerp_`.
    When `update_every = k > 1`, decay is scaled to `d^k` to preserve exact step-unit half-life.
    """

    _TRITON_MIN_NUMEL = 65536

    def __init__(
        self,
        model: nn.Module,
        decays: list[float],
        *,
        warmup: bool = True,
        warmup_mode: str = "legacy",
        update_every: int = 1,
    ) -> None:
        if not decays:
            raise ValueError("ModelEMA requires at least one decay value")
        for d in decays:
            if not (0.0 < d < 1.0):
                raise ValueError(f"EMA decay must be in (0, 1), got {d}")
        if update_every < 1:
            raise ValueError(f"ema_update_every must be >= 1, got {update_every}")
        if warmup_mode not in ("legacy", "short", "fast", "bias_corrected"):
            raise ValueError(
                f"Unknown ema warmup_mode {warmup_mode!r}; "
                "expected 'legacy', 'short', 'fast', or 'bias_corrected'"
            )

        self.decays: list[float] = [float(d) for d in decays]
        self.warmup = bool(warmup)
        self.warmup_mode = str(warmup_mode)
        self.update_every = int(update_every)

        # Deduplicate tied weights (e.g. tok_emb.weight / lm_head.weight) by id
        seen: set[int] = set()
        self._param_objs: list[nn.Parameter] = []
        self._params: list[torch.Tensor] = []
        for p in model.parameters():
            if id(p) not in seen:
                seen.add(id(p))
                self._param_objs.append(p)
                self._params.append(p.data)

        self.shadows: dict[float, list[torch.Tensor]] = {
            d: [p.detach().clone() for p in self._params] for d in self.decays
        }

        # Partition indices into large contiguous CUDA tensors (Triton single-pass) vs small/fallback
        self._large_indices: list[int] = []
        self._small_indices: list[int] = []
        self._cached_shadow_sig: tuple[Any, ...] | None = None
        self._rebuild_triton_plan()

    @staticmethod
    def _safe_data_ptr(t: torch.Tensor) -> int:
        from torch._subclasses.fake_tensor import FakeTensor

        return 0 if (isinstance(t, FakeTensor) or t.is_meta) else int(t.data_ptr())

    def _shadow_plan_sig(self) -> tuple[Any, ...]:
        return tuple(
            (
                d,
                id(self.shadows[d]),
                tuple(
                    (
                        id(t),
                        self._safe_data_ptr(t),
                        t.device,
                        t.dtype,
                        t.stride(),
                        t.shape,
                        t.is_neg(),
                        t.is_conj(),
                    )
                    for t in self.shadows[d]
                ),
            )
            for d in self.decays
        )

    @staticmethod
    def _is_writable_non_overlapping_shadow(t: torch.Tensor) -> bool:
        if t.numel() <= 1:
            return True
        nz_dims: list[tuple[int, int]] = []
        for sz, st in zip(t.shape, t.stride()):
            if sz > 1:
                if st <= 0:
                    return False
                nz_dims.append((int(st), int(sz)))
        nz_dims.sort()
        max_reach = 0
        for st, sz in nz_dims:
            if st <= max_reach:
                return False
            max_reach += (sz - 1) * st
        return True

    def _rebuild_triton_plan(self) -> None:
        self._large_indices = []
        self._small_indices = []
        # Invalidate cached signature BEFORE validation so failed shape checks never poison retries.
        self._cached_shadow_sig = None
        for idx, p in enumerate(self._params):
            for d in self.decays:
                if self.shadows[d][idx].shape != p.shape:
                    raise ValueError(
                        f"ModelEMA shadow shape mismatch at index {idx} (decay={d}): "
                        f"shadow {tuple(self.shadows[d][idx].shape)} != param {tuple(p.shape)}"
                    )
                if not self._is_writable_non_overlapping_shadow(self.shadows[d][idx]):
                    raise ValueError(
                        f"ModelEMA shadow at index {idx} (decay={d}) has non-writable or overlapping layout "
                        f"(shape={tuple(self.shadows[d][idx].shape)}, stride={tuple(self.shadows[d][idx].stride())})"
                    )
            shadows_ok = all(
                self.shadows[d][idx].is_cuda
                and self.shadows[d][idx].device == p.device
                and self.shadows[d][idx].dtype == p.dtype
                and self.shadows[d][idx].shape == p.shape
                and self.shadows[d][idx].is_contiguous()
                and self.shadows[d][idx].stride() == p.stride()
                and not self.shadows[d][idx].is_neg()
                and not self.shadows[d][idx].is_conj()
                for d in self.decays
            )
            if (
                _HAS_TRITON
                and p.is_cuda
                and p.is_contiguous()
                and not p.is_neg()
                and not p.is_conj()
                and p.numel() >= self._TRITON_MIN_NUMEL
                and len(self.decays) in (2, 3)
                and shadows_ok
            ):
                self._large_indices.append(idx)
            else:
                self._small_indices.append(idx)
        self._cached_shadow_sig = self._shadow_plan_sig()

    def effective_decay(self, decay: float, step: int) -> float:
        d_eff = float(decay) ** self.update_every
        if not self.warmup:
            return d_eff
        if self.warmup_mode == "legacy":
            return min(d_eff, float(1 + step) / float(10 + step))
        if self.warmup_mode == "short":
            return min(d_eff, float(1 + step) / float(5 + step))
        if self.warmup_mode == "fast":
            return min(d_eff, float(1 + step) / float(2 + step))
        # Exact zero-init-bias normalized exponential average:
        #   beta_t = (d^k - d^t) / (1 - d^t), 1 - beta_t = (1 - d^k) / (1 - d^t)
        d_t = float(decay) ** max(step, self.update_every)
        denom = max(1.0 - d_t, 1e-12)
        return max(0.0, min(d_eff, (d_eff - d_t) / denom))

    def _refresh_params(self) -> list[torch.Tensor]:
        """Refresh live `.data` views and cached Triton plans if parameters or shadows changed."""
        shadows_changed = self._shadow_plan_sig() != getattr(self, "_cached_shadow_sig", None)
        p_objs = getattr(self, "_param_objs", None)
        if p_objs is None or len(p_objs) != len(self._params):
            if shadows_changed:
                self._rebuild_triton_plan()
            return self._params
        cur = [p.data for p in p_objs]
        rebound = any(
            self._safe_data_ptr(a) != self._safe_data_ptr(b)
            or (self._safe_data_ptr(a) == 0 and id(a) != id(b))
            or a.stride() != b.stride()
            or a.dtype != b.dtype
            or a.shape != b.shape
            or a.is_neg() != b.is_neg()
            or a.is_conj() != b.is_conj()
            or a.device != b.device
            for a, b in zip(cur, self._params)
        )
        if rebound or shadows_changed:
            if rebound:
                self._params = cur
            self._rebuild_triton_plan()
        return self._params

    @torch.no_grad()
    def update(
        self,
        step: int,
        *,
        skip_param_ids: set[int] | None = None,
        skip_data_ptrs: set[int] | None = None,
    ) -> bool:
        if step % self.update_every != 0:
            return False
        self._refresh_params()
        skip_idx: set[int] = set()
        if skip_param_ids or skip_data_ptrs:
            p_objs = getattr(self, "_param_objs", None)
            if p_objs is not None and len(p_objs) == len(self._params):
                for idx, (p_obj, p_data) in enumerate(zip(p_objs, self._params)):
                    obj_ptr = self._safe_data_ptr(p_obj) if skip_data_ptrs else 0
                    data_ptr = self._safe_data_ptr(p_data) if skip_data_ptrs else 0
                    if (skip_param_ids and id(p_obj) in skip_param_ids) or (
                        skip_data_ptrs
                        and ((obj_ptr != 0 and obj_ptr in skip_data_ptrs) or (data_ptr != 0 and data_ptr in skip_data_ptrs))
                    ):
                        skip_idx.add(idx)
            else:
                for idx, p_data in enumerate(self._params):
                    data_ptr = self._safe_data_ptr(p_data) if skip_data_ptrs else 0
                    if (skip_param_ids and id(p_data) in skip_param_ids) or (
                        skip_data_ptrs and data_ptr != 0 and data_ptr in skip_data_ptrs
                    ):
                        skip_idx.add(idx)
        n_decays = len(self.decays)
        if self._large_indices and n_decays in (2, 3):
            ombs = [1.0 - self.effective_decay(d, step) for d in self.decays]
            large_idx = [i for i in self._large_indices if i not in skip_idx] if skip_idx else self._large_indices
            small_idx = [i for i in self._small_indices if i not in skip_idx] if skip_idx else self._small_indices
            if n_decays == 2:
                s1_list = self.shadows[self.decays[0]]
                s2_list = self.shadows[self.decays[1]]
                omb1, omb2 = ombs
                for idx in large_idx:
                    w = self._params[idx]
                    if s1_list[idx].shape != w.shape or s2_list[idx].shape != w.shape:
                        raise ValueError(f"ModelEMA Triton shadow shape mismatch at index {idx}")
                    n = w.numel()
                    _dual_ema_kernel[(triton.cdiv(n, 4096),)](
                        w, s1_list[idx], s2_list[idx], n, omb1, omb2, BLOCK=4096, num_warps=16
                    )
            else:
                s1_list = self.shadows[self.decays[0]]
                s2_list = self.shadows[self.decays[1]]
                s3_list = self.shadows[self.decays[2]]
                omb1, omb2, omb3 = ombs
                for idx in large_idx:
                    w = self._params[idx]
                    if (
                        s1_list[idx].shape != w.shape
                        or s2_list[idx].shape != w.shape
                        or s3_list[idx].shape != w.shape
                    ):
                        raise ValueError(f"ModelEMA Triton shadow shape mismatch at index {idx}")
                    n = w.numel()
                    _triple_ema_kernel[(triton.cdiv(n, 4096),)](
                        w,
                        s1_list[idx],
                        s2_list[idx],
                        s3_list[idx],
                        n,
                        omb1,
                        omb2,
                        omb3,
                        BLOCK=4096,
                        num_warps=8,
                    )
            if small_idx:
                small_params = [self._params[idx] for idx in small_idx]
                for d, omb in zip(self.decays, ombs):
                    small_sh = [self.shadows[d][idx] for idx in small_idx]
                    if all(
                        s.dtype == p.dtype and s.device == p.device and not s.is_neg() and not s.is_conj()
                        for s, p in zip(small_sh, small_params)
                    ):
                        torch._foreach_lerp_(small_sh, small_params, omb)
                    else:
                        for dst, src in zip(small_sh, small_params):
                            dst.lerp_(src.to(device=dst.device, dtype=dst.dtype), omb)
            return True

        act_idx = [i for i in range(len(self._params)) if i not in skip_idx] if skip_idx else None
        for d in self.decays:
            beta = self.effective_decay(d, step)
            omb = 1.0 - beta
            cur_sh = self.shadows[d] if act_idx is None else [self.shadows[d][i] for i in act_idx]
            cur_p = self._params if act_idx is None else [self._params[i] for i in act_idx]
            if not cur_p:
                continue
            if all(
                s.dtype == p.dtype and s.device == p.device and not s.is_neg() and not s.is_conj()
                for s, p in zip(cur_sh, cur_p)
            ):
                torch._foreach_lerp_(cur_sh, cur_p, omb)
            else:
                for dst, src in zip(cur_sh, cur_p):
                    dst.lerp_(src.to(device=dst.device, dtype=dst.dtype), omb)
        return True

    @contextlib.contextmanager
    def swap_in(self, decay: float) -> Iterator[None]:
        """Temporarily copy EMA shadow weights into `model` and restore exact raw weights on exit."""
        params = self._refresh_params()
        shadow = self.shadows[decay]
        backup = [p.detach().clone() for p in params]
        with torch.no_grad():
            if all(
                p.dtype == s.dtype and p.device == s.device and not p.is_neg() and not p.is_conj()
                for p, s in zip(params, shadow)
            ):
                torch._foreach_copy_(params, shadow)
            else:
                for dst, src in zip(params, shadow):
                    dst.copy_(src.to(device=dst.device, dtype=dst.dtype))
        try:
            yield
        finally:
            with torch.no_grad():
                params_end = self._refresh_params()
                if all(
                    p.dtype == b.dtype and p.device == b.device and not p.is_neg() and not p.is_conj()
                    for p, b in zip(params_end, backup)
                ):
                    torch._foreach_copy_(params_end, backup)
                else:
                    for dst, src in zip(params_end, backup):
                        dst.copy_(src.to(device=dst.device, dtype=dst.dtype))


def parse_ema_decays(ema_decay: float, ema_decays_csv: str) -> list[float]:
    if ema_decays_csv.strip():
        vals = [float(tok.strip()) for tok in ema_decays_csv.split(",") if tok.strip()]
        return [v for v in vals if v > 0.0]
    if ema_decay > 0.0:
        return [float(ema_decay)]
    return []


@register_optimizer("adamw")
def build_adamw_optimizer(
    partition: ParameterPartition,
    sharding: ShardingPlan | None,
    *,
    lr: float,
    aux_lr: float,
    weight_decay: float,
    embed_weight_decay: float,
    betas: tuple[float, float],
    eps: float,
    shard_optimizer: bool,
    kwargs: dict[str, Any],
) -> HybridOptimizer:
    matrix_params = (
        sharding.owned_params
        if (shard_optimizer and sharding is not None)
        else partition.matrix_tensors
    )
    use_fused = bool(
        kwargs.get(
            "fused",
            torch.cuda.is_available()
            and all(p.is_cuda for p in matrix_params + partition.aux_tensors),
        )
    )
    matrix_opt: torch.optim.Optimizer | None = None
    if matrix_params:
        matrix_opt = torch.optim.AdamW(
            [
                {
                    "params": matrix_params,
                    "lr": lr,
                    "weight_decay": weight_decay,
                    "group_name": "matrix_2d",
                    "is_aux": False,
                }
            ],
            betas=betas,
            eps=eps,
            fused=use_fused,
        )
    aux_groups = partition.aux_param_groups(lr=aux_lr, embed_weight_decay=embed_weight_decay)
    aux_opt = (
        torch.optim.AdamW(aux_groups, betas=betas, eps=eps, fused=use_fused)
        if aux_groups
        else None
    )
    return HybridOptimizer(
        matrix_opt=matrix_opt,
        aux_opt=aux_opt,
        partition=partition,
        sharding=sharding,
        shard_optimizer=shard_optimizer,
        handles_own_sync=False,
    )


def create_optimizer(
    name: str,
    partition: ParameterPartition,
    sharding: ShardingPlan | None,
    *,
    lr: float,
    aux_lr: float,
    weight_decay: float,
    embed_weight_decay: float,
    betas: tuple[float, float],
    eps: float,
    shard_optimizer: bool,
    kwargs: dict[str, Any],
) -> ManagedOptimizer:
    discover_external_optimizers()
    key = name.lower()
    if key not in OPTIMIZER_REGISTRY:
        raise ValueError(
            f"Unknown optimizer {name!r}. Registered optimizers: {sorted(OPTIMIZER_REGISTRY)}"
        )
    factory = OPTIMIZER_REGISTRY[key]
    opt = factory(
        partition=partition,
        sharding=sharding,
        lr=lr,
        aux_lr=aux_lr,
        weight_decay=weight_decay,
        embed_weight_decay=embed_weight_decay,
        betas=betas,
        eps=eps,
        shard_optimizer=shard_optimizer,
        kwargs=kwargs,
    )
    # Ensure base_lr is recorded on every param group for LR scaling
    for g in opt.param_groups:
        g.setdefault("base_lr", float(g["lr"]))
    return opt


def lr_multiplier(
    step: int,
    total_steps: int,
    warmup_steps: int,
    min_lr_ratio: float,
    *,
    schedule: str = "cosine",
    wsd_decay_frac: float = 0.2,
    wsd_decay_type: str = "sqrt",
) -> float:
    if warmup_steps > 0 and step < warmup_steps:
        return float(step + 1) / float(warmup_steps)
    if schedule == "cosine":
        if step >= total_steps:
            return min_lr_ratio
        decay_steps = max(1, total_steps - warmup_steps)
        progress = float(step - warmup_steps) / float(decay_steps)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine
    if schedule == "wsd":
        if not (0.0 <= wsd_decay_frac <= 1.0):
            raise ValueError(f"wsd_decay_frac must be in [0, 1], got {wsd_decay_frac}")
        if wsd_decay_type not in ("sqrt", "linear", "cosine"):
            raise ValueError(
                f"Unknown wsd_decay_type {wsd_decay_type!r}; expected 'sqrt', 'linear', or 'cosine'"
            )
        if step >= total_steps:
            return min_lr_ratio
        post_warmup = max(0, total_steps - warmup_steps)
        if wsd_decay_frac <= 0.0 or post_warmup == 0:
            return 1.0
        decay_steps = min(post_warmup, max(1, int(round(total_steps * wsd_decay_frac))))
        decay_start = total_steps - decay_steps
        if step < decay_start:
            return 1.0
        progress = float(step - decay_start + 1) / float(decay_steps)
        if wsd_decay_type == "sqrt":
            decay = 1.0 - math.sqrt(progress)
        elif wsd_decay_type == "linear":
            decay = 1.0 - progress
        else:
            decay = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * decay
    raise ValueError(f"Unknown lr_schedule {schedule!r}; expected 'cosine' or 'wsd'")


def set_lr_scale(optimizer: ManagedOptimizer, scale: float) -> float:
    primary_lr = 0.0
    for g in optimizer.param_groups:
        new_lr = float(g["base_lr"]) * scale
        g["lr"] = new_lr
        if not g.get("is_aux", False) and primary_lr == 0.0:
            primary_lr = new_lr
    if primary_lr == 0.0 and optimizer.param_groups:
        primary_lr = float(optimizer.param_groups[0]["lr"])
    return primary_lr


def _position_bucket_slices(seq_len: int) -> list[tuple[str, int, int]]:
    if seq_len >= 1024:
        buckets = [("0:256", 0, 256), ("256:512", 256, 512), ("512:1024", 512, 1024)]
        if seq_len > 1024:
            buckets.append((f"1024:{seq_len}", 1024, seq_len))
        return buckets
    q1 = max(1, seq_len // 4)
    q2 = max(q1 + 1, seq_len // 2)
    return [(f"0:{q1}", 0, q1), (f"{q1}:{q2}", q1, q2), (f"{q2}:{seq_len}", q2, seq_len)]


@torch.no_grad()
def evaluate_validation(
    model: nn.Module,
    val_loader: FixedValidationLoader,
    ctx: DistContext,
    amp_dtype: torch.dtype | None,
    *,
    return_pos_buckets: bool = False,
) -> tuple[float, float] | tuple[float, float, dict[str, float]]:
    """Evaluate exact fixed-slice validation cross-entropy loss and perplexity across all ranks."""
    was_training = model.training
    model.eval()
    # Unwrap DDP during eval so `return_per_token_loss` passes cleanly with zero DDP overhead
    eval_model = model.module if isinstance(model, DDP) else model
    bucket_defs = _position_bucket_slices(val_loader.seq_len) if return_pos_buckets else []
    bucket_sums = (
        torch.zeros(len(bucket_defs), device=ctx.device, dtype=torch.float64)
        if return_pos_buckets
        else None
    )
    loss_sum = torch.zeros(1, device=ctx.device, dtype=torch.float64)
    count = 0
    amp_ctx = (
        torch.amp.autocast("cuda", dtype=amp_dtype)
        if (amp_dtype is not None and ctx.device.type == "cuda")
        else contextlib.nullcontext()
    )
    try:
        for x_cpu, y_cpu in val_loader.iter_batches(pin_memory=True):
            x = x_cpu.to(ctx.device, non_blocking=True)
            y = y_cpu.to(ctx.device, non_blocking=True)
            with amp_ctx:
                if return_pos_buckets:
                    loss, per_tok = eval_model(x, y, return_per_token_loss=True)
                else:
                    loss = eval_model(x, y)
            loss_sum += loss.detach().to(torch.float64)
            if return_pos_buckets and bucket_sums is not None:
                for bi, (_bname, s_idx, e_idx) in enumerate(bucket_defs):
                    bucket_sums[bi] += per_tok[:, s_idx:e_idx].mean().to(torch.float64)
            count += 1

        mean_loss = loss_sum / max(1, count)
        if ctx.is_distributed:
            dist.all_reduce(mean_loss, op=dist.ReduceOp.AVG)
        val_loss = float(mean_loss.item())
        val_ppl = float(math.exp(min(val_loss, 20.0)))

        if return_pos_buckets and bucket_sums is not None:
            bucket_means = bucket_sums / max(1, count)
            if ctx.is_distributed:
                dist.all_reduce(bucket_means, op=dist.ReduceOp.AVG)
            pos_dict = {
                bname: float(bucket_means[bi].item())
                for bi, (bname, _, _) in enumerate(bucket_defs)
            }
            if len(bucket_defs) >= 3:
                pos_dict["delta_long"] = float(bucket_means[0].item() - bucket_means[2].item())
            return val_loss, val_ppl, pos_dict
        return val_loss, val_ppl
    finally:
        model.train(was_training)


@torch.no_grad()
def manual_allreduce_grads(
    model: nn.Module,
    world_size: int,
    *,
    bf16_compress: bool = False,
) -> float:
    """Explicitly all-reduce all model gradients (for standalone communication profiling)."""
    if world_size <= 1 or not dist.is_initialized():
        return 0.0
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    if not grads:
        return 0.0
    use_cuda = grads[0].is_cuda
    if use_cuda:
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record()
    else:
        t0 = time.perf_counter()

    # Coalesce by dtype into one flat buffer via fused `_foreach_copy_` for true NVLink bandwidth
    by_dtype: dict[torch.dtype, list[torch.Tensor]] = {}
    for g in grads:
        by_dtype.setdefault(g.dtype, []).append(g)
    for dtype, glist in by_dtype.items():
        comm_dtype = torch.bfloat16 if (bf16_compress and use_cuda and dtype == torch.float32) else dtype
        total_numel = sum(g.numel() for g in glist)
        flat = torch.empty(total_numel, device=glist[0].device, dtype=comm_dtype)
        flat_views: list[torch.Tensor] = []
        grad_views: list[torch.Tensor] = []
        offset = 0
        for g in glist:
            n = g.numel()
            flat_views.append(flat[offset : offset + n])
            grad_views.append(g.reshape(-1))
            offset += n
        if all(g.is_contiguous() for g in glist):
            torch._foreach_copy_(flat_views, grad_views)
            dist.all_reduce(flat, op=dist.ReduceOp.AVG)
            torch._foreach_copy_(grad_views, flat_views)
        else:
            for fv, gv in zip(flat_views, grad_views):
                fv.copy_(gv)
            dist.all_reduce(flat, op=dist.ReduceOp.AVG)
            for g, fv in zip(glist, flat_views):
                g.copy_(fv.view_as(g))

    if use_cuda:
        ev1.record()
        torch.cuda.synchronize()
        return float(ev0.elapsed_time(ev1))
    return (time.perf_counter() - t0) * 1000.0


def get_git_commit(repo_dir: Path) -> str | None:
    try:
        out = subprocess.check_output(
            ["git", "-C", str(repo_dir), "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or None
    except Exception:
        return None


def collect_env_metadata(ctx: DistContext) -> dict[str, Any]:
    meta: dict[str, Any] = {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "world_size": ctx.world_size,
        "nccl_nvls_enable": os.environ.get("NCCL_NVLS_ENABLE"),
    }
    if torch.cuda.is_available():
        meta["gpu_name"] = torch.cuda.get_device_name(ctx.local_rank)
        meta["compute_cap"] = list(torch.cuda.get_device_capability(ctx.local_rank))
        meta["cudnn"] = torch.backends.cudnn.version()
        meta["nccl"] = list(torch.cuda.nccl.version())
        try:
            meta["triton"] = __import__("triton").__version__
        except Exception:
            meta["triton"] = None
    return meta


@dataclass
class _PendingStep:
    step: int
    cur_lr: float
    is_profile_allreduce: bool
    is_log_step: bool
    cpu_data_ms: float
    data_evs: list[tuple[torch.cuda.Event, torch.cuda.Event]]
    fwd_evs: list[tuple[torch.cuda.Event, torch.cuda.Event]]
    bwd_evs: list[tuple[torch.cuda.Event, torch.cuda.Event]]
    opt_evs: tuple[torch.cuda.Event, torch.cuda.Event] | None
    ema_evs: tuple[torch.cuda.Event, torch.cuda.Event] | None
    step_evs: tuple[torch.cuda.Event, torch.cuda.Event] | None
    cpu_fwd_ms: float
    cpu_bwd_ms: float
    cpu_opt_ms: float
    cpu_ema_ms: float
    cpu_step_ms: float
    standalone_ar_ms: float | None
    loss_tensor: torch.Tensor
    grad_norm_tensor: torch.Tensor | None
    update_rms_tensor: torch.Tensor | None
    opt_resolver: Callable[[], dict[str, float]]


@dataclass
class TrainResult:
    summary: dict[str, Any]
    metrics_path: Path
    summary_path: Path


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="8-GPU LLM Optimizer Benchmark Harness")
    p.add_argument("--run-name", type=str, required=True)
    p.add_argument("--output-dir", type=Path, default=Path("/home/catid/second/results"))
    p.add_argument("--data-dir", type=Path, default=Path("/home/catid/second/data/finewebedu10B"))

    # Model config
    p.add_argument(
        "--model-preset",
        type=str,
        default="530m",
        choices=ModelConfig.available_presets(),
    )
    p.add_argument("--vocab-size", type=int, default=None)
    p.add_argument("--d-model", type=int, default=None)
    p.add_argument("--n-layers", type=int, default=None)
    p.add_argument("--n-heads", type=int, default=None)
    p.add_argument("--n-kv-heads", type=int, default=None)
    p.add_argument("--head-dim", type=int, default=None)
    p.add_argument("--d-ff", type=int, default=None)
    p.add_argument("--d-emb", type=int, default=None)
    p.add_argument("--seq-len", type=int, default=None)
    p.add_argument("--rope-theta", type=float, default=None)
    p.add_argument("--init-std", type=float, default=None)
    p.add_argument("--resid-init-scale", type=float, default=None)
    p.add_argument("--qk-norm", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--untie-embeddings", dest="tie_embeddings", action="store_false", default=None)
    p.add_argument("--tie-embeddings", dest="tie_embeddings", action="store_true", default=None)
    p.add_argument("--lm-head-zero-init", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--mlp-type", type=str, default=None, choices=["swiglu", "relu2"])
    p.add_argument("--logit-softcap", type=float, default=None)
    p.add_argument("--fused-ce-chunk-size", type=int, default=0)

    # Optimizer config
    p.add_argument("--optimizer", type=str, default="adamw")
    p.add_argument("--optimizer-kwargs", type=str, default="{}")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--aux-lr", type=float, default=None)
    p.add_argument("--min-lr-ratio", type=float, default=0.1)
    p.add_argument("--lr-schedule", type=str, default="cosine", choices=["cosine", "wsd"])
    p.add_argument("--wsd-decay-frac", type=float, default=0.2)
    p.add_argument(
        "--wsd-decay-type",
        type=str,
        default="sqrt",
        choices=["sqrt", "linear", "cosine"],
    )
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--embed-weight-decay", type=float, default=0.0)
    p.add_argument("--beta1", type=float, default=0.9)
    p.add_argument("--beta2", type=float, default=0.95)
    p.add_argument("--eps", type=float, default=1e-8)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--shard-optimizer", action=argparse.BooleanOptionalAction, default=True)

    # Model Weight EMA
    p.add_argument("--ema-decay", type=float, default=0.0)
    p.add_argument(
        "--ema-decays",
        type=str,
        default="",
        help="Comma-separated EMA decays (e.g. '0.985,0.99,0.995'); overrides --ema-decay when set",
    )
    p.add_argument("--ema-warmup", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument(
        "--ema-warmup-mode",
        type=str,
        default="legacy",
        choices=["legacy", "short", "fast", "bias_corrected"],
        help="EMA warmup schedule: legacy=(1+t)/(10+t), short=(1+t)/(5+t), fast=(1+t)/(2+t), bias_corrected=(d^k-d^t)/(1-d^t)",
    )
    p.add_argument("--ema-update-every", type=int, default=1)

    # DDP & B300 performance flags
    p.add_argument(
        "--bf16-allreduce",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable DDP BF16 gradient compression hook (default: auto-ON when --dtype bf16)",
    )
    p.add_argument("--bucket-cap-mb", type=int, default=64)
    p.add_argument("--static-graph", action=argparse.BooleanOptionalAction, default=True)

    # Training loop, batching & iso-time support
    p.add_argument("--steps", type=int, default=1200)
    p.add_argument("--warmup-steps", type=int, default=60)
    p.add_argument(
        "--time-budget-s",
        type=float,
        default=0.0,
        help="Optional hard wall-clock training budget in seconds (excl. eval; 0 = disabled)",
    )
    p.add_argument(
        "--calibrate-steps-for-budget",
        type=float,
        default=0.0,
        help="If > 0, compute recommended deterministic --steps for this wall-clock budget (s) in summary.json",
    )
    p.add_argument("--micro-batch-size", type=int, default=64)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--dtype", type=str, default="bf16", choices=["bf16", "fp32"])
    p.add_argument("--compile", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--compile-mode", type=str, default="default")
    p.add_argument("--seed", type=int, default=42)

    # Logging, eval & profiling
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--eval-every", type=int, default=100)
    p.add_argument("--val-tokens", type=int, default=10_485_760)
    p.add_argument("--warmup-timing-steps", type=int, default=10)
    p.add_argument("--profile-allreduce-every", type=int, default=100)
    p.add_argument("--skip-init-eval", action="store_true")
    p.add_argument("--eval-downstream", action="store_true", default=False)
    p.add_argument(
        "--downstream-data-dir",
        type=Path,
        default=Path("/home/catid/second/data/evals"),
    )
    return p


def build_model_config(args: argparse.Namespace) -> ModelConfig:
    preset_cfg = ModelConfig.from_preset(args.model_preset)
    cfg_dict = preset_cfg.to_dict()

    for attr in (
        "vocab_size",
        "d_model",
        "n_layers",
        "n_heads",
        "n_kv_heads",
        "d_ff",
        "d_emb",
        "rope_theta",
        "init_std",
        "resid_init_scale",
    ):
        val = getattr(args, attr, None)
        if val is not None:
            cfg_dict[attr] = val

    # Recompute head_dim automatically when d_model or n_heads is overridden on a coupled preset
    # unless --head-dim was explicitly passed.
    explicit_head_dim = getattr(args, "head_dim", None)
    if explicit_head_dim is not None:
        cfg_dict["head_dim"] = int(explicit_head_dim)
    elif (
        getattr(args, "d_model", None) is not None or getattr(args, "n_heads", None) is not None
    ) and preset_cfg.d_attn == preset_cfg.d_model:
        cfg_dict["head_dim"] = None

    if getattr(args, "seq_len", None) is not None:
        cfg_dict["max_seq_len"] = int(args.seq_len)
    if getattr(args, "qk_norm", None) is not None:
        cfg_dict["qk_norm"] = bool(args.qk_norm)
    if getattr(args, "tie_embeddings", None) is not None:
        cfg_dict["tie_embeddings"] = bool(args.tie_embeddings)
    elif getattr(args, "untie_embeddings", False):
        cfg_dict["tie_embeddings"] = False
    if getattr(args, "lm_head_zero_init", None) is not None:
        cfg_dict["lm_head_zero_init"] = bool(args.lm_head_zero_init)
    if getattr(args, "mlp_type", None) is not None:
        cfg_dict["mlp_type"] = str(args.mlp_type).lower()
    if getattr(args, "logit_softcap", None) is not None:
        cfg_dict["logit_softcap"] = float(args.logit_softcap)
    if getattr(args, "fused_ce_chunk_size", 0):
        cfg_dict["fused_ce_chunk_size"] = int(args.fused_ce_chunk_size)
    return ModelConfig(**cfg_dict)


def _invoke_downstream_eval(
    raw_model: nn.Module,
    ctx: DistContext,
    data_dir: Path,
    max_seq_len: int,
    amp_dtype: torch.dtype | None,
) -> dict[str, Any]:
    """Dynamically invoke `second_opt.eval_downstream.run_downstream_evals` if available."""
    mod = importlib.import_module("second_opt.eval_downstream")
    fn = getattr(mod, "run_downstream_evals")
    sig = inspect.signature(fn)
    call_kwargs: dict[str, Any] = {}
    if "data_dir" in sig.parameters:
        call_kwargs["data_dir"] = data_dir
    if "max_seq_len" in sig.parameters:
        call_kwargs["max_seq_len"] = max_seq_len
    if "amp_dtype" in sig.parameters:
        call_kwargs["amp_dtype"] = amp_dtype
    return fn(raw_model, ctx, **call_kwargs)


def run_training(args: argparse.Namespace) -> TrainResult:
    ctx = setup_distributed()
    optimizer: ManagedOptimizer | None = None
    train_loader: DistributedTokenLoader | None = None
    val_loader: FixedValidationLoader | None = None
    clean_exit = False
    prev_tf32_matmul: bool | None = None
    prev_tf32_cudnn: bool | None = None
    try:
        if torch.cuda.is_available():
            prev_tf32_matmul = bool(torch.backends.cuda.matmul.allow_tf32)
            prev_tf32_cudnn = bool(torch.backends.cudnn.allow_tf32)
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            torch.cuda.reset_peak_memory_stats(ctx.device)

        torch.manual_seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)

        model_cfg = build_model_config(args)
        seq_len = args.seq_len if args.seq_len is not None else model_cfg.max_seq_len
        amp_dtype = torch.bfloat16 if (args.dtype == "bf16" and ctx.device.type == "cuda") else None
        use_bf16_allreduce = (
            bool(args.bf16_allreduce)
            if args.bf16_allreduce is not None
            else (amp_dtype == torch.bfloat16)
        )

        # Data loaders + async CUDA stream prefetcher
        train_shards = discover_shards(args.data_dir, "train")
        val_shards = discover_shards(args.data_dir, "val")
        train_loader = DistributedTokenLoader(
            shard_paths=train_shards,
            micro_batch_size=args.micro_batch_size,
            seq_len=seq_len,
            rank=ctx.rank,
            world_size=ctx.world_size,
            grad_accum=args.grad_accum,
        )
        val_loader = FixedValidationLoader(
            shard_paths=val_shards,
            micro_batch_size=args.micro_batch_size,
            seq_len=seq_len,
            val_tokens=args.val_tokens,
            rank=ctx.rank,
            world_size=ctx.world_size,
        )
        prefetcher = AsyncBatchPrefetcher(train_loader, ctx.device)

        # Model + exact init broadcast + parameter partitioning
        raw_model = LlamaLM(model_cfg).to(ctx.device)
        broadcast_model_state(raw_model, src=0)
        partition = partition_parameters(raw_model)

        if args.compile:
            raw_model.compile_blocks(mode=args.compile_mode)

        if ctx.is_distributed:
            ddp_kwargs: dict[str, Any] = {
                "device_ids": [ctx.local_rank] if ctx.device.type == "cuda" else None,
                "gradient_as_bucket_view": True,
                "bucket_cap_mb": int(args.bucket_cap_mb),
                "static_graph": bool(args.static_graph),
            }
            if "forward_sync_buffers" in inspect.signature(DDP.__init__).parameters:
                ddp_kwargs["forward_sync_buffers"] = False
            else:
                ddp_kwargs["broadcast_buffers"] = False
            model: nn.Module = DDP(raw_model, **ddp_kwargs)
            if use_bf16_allreduce and ctx.device.type == "cuda":
                model.register_comm_hook(state=None, hook=ddp_default_hooks.bf16_compress_hook)
        else:
            model = raw_model

        # Sharding plan & pluggable optimizer (forwarding seed & grad_accum cleanly)
        shard_opt = bool(args.shard_optimizer and ctx.world_size > 1)
        sharding = build_sharding_plan(
            partition.matrix_params, rank=ctx.rank, world_size=ctx.world_size
        )
        opt_kwargs = json.loads(args.optimizer_kwargs)
        opt_key = args.optimizer.lower()
        if opt_key.startswith("kfac"):
            opt_kwargs.setdefault("grad_accum", int(args.grad_accum))
            opt_kwargs.setdefault("seed", int(args.seed))
        elif opt_key.startswith("shampoo"):
            opt_kwargs.setdefault("seed", int(args.seed))
        elif opt_key.startswith("okls"):
            opt_kwargs.setdefault("sketch_seed", int(args.seed))

        aux_lr = args.aux_lr if args.aux_lr is not None else args.lr
        optimizer = create_optimizer(
            name=args.optimizer,
            partition=partition,
            sharding=sharding,
            lr=args.lr,
            aux_lr=aux_lr,
            weight_decay=args.weight_decay,
            embed_weight_decay=args.embed_weight_decay,
            betas=(args.beta1, args.beta2),
            eps=args.eps,
            shard_optimizer=shard_opt,
            kwargs=opt_kwargs,
        )

        # Optional Model Weight EMA (0, 1, or multiple decays)
        ema_decays = parse_ema_decays(args.ema_decay, args.ema_decays)
        ema_warmup_mode = str(getattr(args, "ema_warmup_mode", "legacy"))
        ema: ModelEMA | None = (
            ModelEMA(
                raw_model,
                ema_decays,
                warmup=args.ema_warmup,
                warmup_mode=ema_warmup_mode,
                update_every=args.ema_update_every,
            )
            if ema_decays
            else None
        )

        # Output paths (rank 0 creates dirs & removes stale metrics + summary.json)
        run_dir = args.output_dir / args.run_name
        metrics_path = run_dir / "metrics.jsonl"
        summary_path = run_dir / "summary.json"
        if ctx.is_main:
            run_dir.mkdir(parents=True, exist_ok=True)
            if metrics_path.exists():
                metrics_path.unlink()
            if summary_path.exists():
                summary_path.unlink()

        total_params = raw_model.num_parameters(non_embedding=False)
        non_emb_params = raw_model.num_parameters(non_embedding=True)
        tokens_per_step = train_loader.tokens_per_global_step
        flops_per_step_per_gpu = 6.0 * non_emb_params * tokens_per_step / ctx.world_size

        lr_schedule = str(getattr(args, "lr_schedule", "cosine")).lower()
        wsd_decay_frac = float(getattr(args, "wsd_decay_frac", 0.2))
        wsd_decay_type = str(getattr(args, "wsd_decay_type", "sqrt")).lower()
        if lr_schedule not in ("cosine", "wsd"):
            raise ValueError(f"Unknown lr_schedule {lr_schedule!r}; expected 'cosine' or 'wsd'")
        if lr_schedule == "wsd":
            if not (0.0 <= wsd_decay_frac <= 1.0):
                raise ValueError(f"wsd_decay_frac must be in [0, 1], got {wsd_decay_frac}")
            if wsd_decay_type not in ("sqrt", "linear", "cosine"):
                raise ValueError(
                    f"Unknown wsd_decay_type {wsd_decay_type!r}; expected 'sqrt', 'linear', or 'cosine'"
                )

        if ctx.is_main:
            ema_str = f" ema={ema_decays}" if ema_decays else ""
            sched_str = (
                f" sched=wsd({wsd_decay_type},{wsd_decay_frac:g})"
                if lr_schedule == "wsd"
                else ""
            )
            sc_str = f" softcap={model_cfg.logit_softcap:g}" if model_cfg.logit_softcap > 0.0 else ""
            print(
                f"[init] run={args.run_name} opt={args.optimizer} preset={args.model_preset} "
                f"mlp={model_cfg.mlp_type}{sc_str}{sched_str} "
                f"params={total_params/1e6:.1f}M (non-emb={non_emb_params/1e6:.1f}M, "
                f"2D={len(partition.matrix_params)}, owned/rank={len(sharding.owned_specs)}) "
                f"world={ctx.world_size} shard_opt={shard_opt} compile={args.compile} "
                f"bf16_ar={use_bf16_allreduce} bucket={args.bucket_cap_mb}MB "
                f"static_graph={args.static_graph}{ema_str} "
                f"global_toks/step={tokens_per_step:,} val_toks={val_loader.actual_val_tokens:,}",
                flush=True,
            )

        def _append_jsonl(record: dict[str, Any]) -> None:
            if ctx.is_main:
                with metrics_path.open("a") as f:
                    f.write(json.dumps(record) + "\n")

        def _run_full_eval(
            eval_step: int,
            tokens_seen: int,
            wall_s: float,
            *,
            is_final: bool = False,
        ) -> dict[str, Any]:
            if is_final:
                raw_loss, raw_ppl, pos_buckets = evaluate_validation(
                    model, val_loader, ctx, amp_dtype, return_pos_buckets=True
                )
            else:
                raw_loss, raw_ppl = evaluate_validation(
                    model, val_loader, ctx, amp_dtype, return_pos_buckets=False
                )
                pos_buckets = None

            entry: dict[str, Any] = {
                "event": "eval",
                "step": eval_step,
                "tokens_seen": tokens_seen,
                "wall_clock_s": round(wall_s, 4),
                "val_loss": raw_loss,
                "val_ppl": raw_ppl,
            }
            if pos_buckets is not None:
                entry["val_pos_buckets"] = pos_buckets

            if ema is not None and eval_step > 0:
                ema_by_decay: dict[str, dict[str, float]] = {}
                best_loss = float("inf")
                best_ppl = float("inf")
                best_decay: float | None = None
                for d in ema.decays:
                    with ema.swap_in(d):
                        el, ep = evaluate_validation(
                            model, val_loader, ctx, amp_dtype, return_pos_buckets=False
                        )
                    ema_by_decay[f"{d:g}"] = {"val_loss": el, "val_ppl": ep}
                    if el < best_loss:
                        best_loss, best_ppl, best_decay = el, ep, d
                entry["ema_val_loss"] = best_loss
                entry["ema_val_ppl"] = best_ppl
                entry["best_ema_decay"] = best_decay
                entry["ema_val_by_decay"] = ema_by_decay

            _append_jsonl(entry)
            if ctx.is_main:
                ema_msg = ""
                if "ema_val_loss" in entry:
                    ema_msg = (
                        f" ema_val_loss={entry['ema_val_loss']:.4f} "
                        f"ema_val_ppl={entry['ema_val_ppl']:.2f} "
                        f"(d={entry['best_ema_decay']:g})"
                    )
                print(
                    f"[eval] step={eval_step} tokens={tokens_seen:,} wall_s={wall_s:.2f} "
                    f"val_loss={raw_loss:.4f} val_ppl={raw_ppl:.2f}{ema_msg}",
                    flush=True,
                )
            return entry

        # Initial step-0 validation (excluded from training wall-clock time)
        init_val_loss: float | None = None
        init_val_ppl: float | None = None
        val_history: list[dict[str, Any]] = []
        if not args.skip_init_eval:
            ev0_entry = _run_full_eval(0, 0, 0.0, is_final=False)
            init_val_loss = float(ev0_entry["val_loss"])
            init_val_ppl = float(ev0_entry["val_ppl"])
            val_history.append({k: v for k, v in ev0_entry.items() if k != "event"})

        timing_stats = RunningStats()
        warmup_timing = min(args.warmup_timing_steps, max(0, args.steps // 2))
        profile_steps: set[int] = set()
        if args.profile_allreduce_every > 0 and ctx.is_distributed:
            for s in range(
                args.profile_allreduce_every, args.steps + 1, args.profile_allreduce_every
            ):
                profile_steps.add(s)
            if args.steps >= 5:
                profile_steps.add(min(15, args.steps))

        cum_train_wall_s = 0.0
        warmup_wall_s = 0.0
        completed_steps = 0
        stopped_by_time_budget = False
        time_budget_s = float(getattr(args, "time_budget_s", 0.0) or 0.0)
        calibrate_budget_s = float(getattr(args, "calibrate_steps_for_budget", 0.0) or 0.0)
        last_train_loss = float("nan")
        last_val_loss = init_val_loss
        last_val_ppl = init_val_ppl
        last_ema_val_loss: float | None = None
        last_ema_val_ppl: float | None = None
        last_best_ema_decay: float | None = None
        final_pos_buckets: dict[str, float] | None = None

        # Lightweight training health trackers
        grad_clip_hits = 0
        grad_clip_total = 0
        loss_spike_count = 0
        running_loss_ema: float | None = None
        update_rms_samples: list[float] = []
        sample_matrix_param = (
            sharding.owned_params[0]
            if sharding.owned_params
            else (partition.matrix_tensors[0] if partition.matrix_tensors else None)
        )

        amp_ctx_factory = (
            (lambda: torch.amp.autocast("cuda", dtype=amp_dtype))
            if (amp_dtype is not None and ctx.device.type == "cuda")
            else contextlib.nullcontext
        )
        use_cuda = ctx.device.type == "cuda"
        has_step_async = hasattr(optimizer, "step_async")

        pending: list[_PendingStep] = []

        def _flush_pending(seg_elapsed_s: float) -> None:
            nonlocal cum_train_wall_s, warmup_wall_s, completed_steps, last_train_loss
            nonlocal grad_clip_hits, grad_clip_total, loss_spike_count, running_loss_ema

            if not pending:
                return

            # One batched loss reduction across ranks for all pending steps
            loss_vec = torch.stack([p.loss_tensor.reshape(()) for p in pending])
            if ctx.is_distributed:
                dist.all_reduce(loss_vec, op=dist.ReduceOp.AVG)
            loss_vals = loss_vec.detach().cpu().tolist()

            # Compute per-step raw GPU/CPU durations and reconcile with true host wall clock
            raw_step_ms: list[float] = []
            for p in pending:
                if use_cuda and p.step_evs is not None:
                    raw_step_ms.append(float(p.step_evs[0].elapsed_time(p.step_evs[1])))
                else:
                    raw_step_ms.append(float(p.cpu_step_ms))

            raw_sum_s = sum(raw_step_ms) / 1000.0
            # Reconcile so sum(step_total_ms) == exact true wall-clock elapsed (never hides CPU overhead)
            if len(pending) == 1:
                wall_step_ms_list = [seg_elapsed_s * 1000.0]
            elif raw_sum_s > 1e-9:
                scale_w = seg_elapsed_s / raw_sum_s
                wall_step_ms_list = [ms * scale_w for ms in raw_step_ms]
            else:
                wall_step_ms_list = [(seg_elapsed_s * 1000.0) / len(pending)] * len(pending)

            if use_cuda:
                peak_alloc_gb = torch.cuda.max_memory_allocated(ctx.device) / (1024**3)
                peak_res_gb = torch.cuda.max_memory_reserved(ctx.device) / (1024**3)
            else:
                peak_alloc_gb = 0.0
                peak_res_gb = 0.0

            for idx, p in enumerate(pending):
                step_total_ms = wall_step_ms_list[idx]
                cum_train_wall_s += step_total_ms / 1000.0
                if p.step <= warmup_timing:
                    warmup_wall_s += step_total_ms / 1000.0
                completed_steps = p.step

                train_loss = float(loss_vals[idx])
                last_train_loss = train_loss
                if not math.isfinite(train_loss):
                    raise RuntimeError(
                        f"Non-finite training loss at step {p.step}: {train_loss}"
                    )

                if running_loss_ema is None:
                    running_loss_ema = train_loss
                else:
                    if p.step > 20 and train_loss > max(
                        running_loss_ema * 1.5, running_loss_ema + 0.5
                    ):
                        loss_spike_count += 1
                    running_loss_ema = 0.95 * running_loss_ema + 0.05 * train_loss

                grad_norm = (
                    float(p.grad_norm_tensor.item()) if p.grad_norm_tensor is not None else 0.0
                )
                if args.grad_clip > 0.0:
                    grad_clip_total += 1
                    if grad_norm > args.grad_clip:
                        grad_clip_hits += 1

                update_rms_ratio: float | None = None
                if p.update_rms_tensor is not None:
                    val_r = float(p.update_rms_tensor.item())
                    if math.isfinite(val_r):
                        update_rms_ratio = val_r
                        update_rms_samples.append(val_r)

                if use_cuda:
                    data_ms = p.cpu_data_ms + sum(
                        float(e0.elapsed_time(e1)) for e0, e1 in p.data_evs
                    )
                    fwd_ms = sum(float(e0.elapsed_time(e1)) for e0, e1 in p.fwd_evs)
                    bwd_ms = sum(float(e0.elapsed_time(e1)) for e0, e1 in p.bwd_evs)
                    if p.standalone_ar_ms is not None:
                        bwd_ms += p.standalone_ar_ms
                    opt_total_ms = (
                        float(p.opt_evs[0].elapsed_time(p.opt_evs[1]))
                        if p.opt_evs is not None
                        else 0.0
                    )
                    ema_ms = (
                        float(p.ema_evs[0].elapsed_time(p.ema_evs[1]))
                        if p.ema_evs is not None
                        else 0.0
                    )
                else:
                    data_ms = p.cpu_data_ms
                    fwd_ms = p.cpu_fwd_ms
                    bwd_ms = p.cpu_bwd_ms + (p.standalone_ar_ms or 0.0)
                    opt_total_ms = p.cpu_opt_ms
                    ema_ms = p.cpu_ema_ms

                opt_ret = p.opt_resolver()
                opt_sub = {k: 0.0 for k in TIMING_KEYS}
                if isinstance(opt_ret, dict):
                    for k in TIMING_KEYS:
                        if k in opt_ret:
                            opt_sub[k] = float(opt_ret[k])
                    # Fix K-FAC hook double-counting (#47 P0 #2): subtract hook time from
                    # fwd_ms / bwd_allreduce_ms and include it in opt_total_ms.
                    hf = float(opt_ret.get("hook_fwd_ms", 0.0))
                    hb = float(opt_ret.get("hook_bwd_ms", 0.0))
                    if hf == 0.0 and hb == 0.0 and "hook_ms" in opt_ret:
                        hb = float(opt_ret["hook_ms"])
                    if hf > 0.0 or hb > 0.0:
                        fwd_ms = max(0.0, fwd_ms - hf)
                        bwd_ms = max(0.0, bwd_ms - hb)
                        opt_total_ms += hf + hb
                else:
                    opt_sub["apply_ms"] = opt_total_ms

                step_s = max(step_total_ms / 1000.0, 1e-9)
                tok_per_s = tokens_per_step / step_s
                tok_per_s_gpu = tok_per_s / ctx.world_size
                tflops_gpu = (flops_per_step_per_gpu / step_s) / 1e12

                timing_record: dict[str, float] = {
                    "data_ms": data_ms,
                    "fwd_ms": fwd_ms,
                    "bwd_allreduce_ms": bwd_ms,
                    "opt_total_ms": opt_total_ms,
                    "opt_stats_ms": opt_sub["stats_ms"],
                    "opt_decomp_ms": opt_sub["decomp_ms"],
                    "opt_apply_ms": opt_sub["apply_ms"],
                    "opt_sync_ms": opt_sub["sync_ms"],
                    "opt_aux_ms": opt_sub["aux_ms"],
                    "t_ema_ms": ema_ms,
                    "step_total_ms": step_total_ms,
                    "tokens_per_sec": tok_per_s,
                    "tflops_per_gpu": tflops_gpu,
                }
                if p.standalone_ar_ms is not None:
                    timing_record["allreduce_standalone_ms"] = p.standalone_ar_ms

                if p.step > warmup_timing:
                    if p.is_profile_allreduce:
                        # Record standalone AR without polluting steady-state step/bwd timings (#47 P1 #6)
                        if p.standalone_ar_ms is not None:
                            timing_stats.add({"allreduce_standalone_ms": p.standalone_ar_ms})
                    else:
                        timing_stats.add(timing_record)

                tokens_seen = p.step * tokens_per_step
                if p.is_log_step:
                    rec: dict[str, Any] = {
                        "event": "train",
                        "step": p.step,
                        "tokens_seen": tokens_seen,
                        "wall_clock_s": round(cum_train_wall_s, 4),
                        "train_loss": train_loss,
                        "lr": p.cur_lr,
                        "grad_norm": grad_norm,
                        "tokens_per_sec": tok_per_s,
                        "tokens_per_sec_per_gpu": tok_per_s_gpu,
                        "tflops_per_gpu": tflops_gpu,
                        "peak_vram_allocated_gb": peak_alloc_gb,
                        "peak_vram_reserved_gb": peak_res_gb,
                        "timing_ms": {
                            k: v for k, v in timing_record.items() if k.endswith("_ms")
                        },
                    }
                    if update_rms_ratio is not None:
                        rec["update_rms_ratio"] = update_rms_ratio
                    _append_jsonl(rec)
                    if ctx.is_main:
                        ar_str = (
                            f" ar={p.standalone_ar_ms:.2f}ms"
                            if p.standalone_ar_ms is not None
                            else ""
                        )
                        ema_t_str = f" ema={ema_ms:.2f}" if ema is not None else ""
                        print(
                            f"[step {p.step:4d}/{args.steps}] loss={train_loss:.4f} "
                            f"lr={p.cur_lr:.2e} gnorm={grad_norm:.2f} "
                            f"step={step_total_ms:.1f}ms (fwd={fwd_ms:.1f} "
                            f"bwd+ar={bwd_ms:.1f} opt={opt_total_ms:.1f} "
                            f"[decomp={opt_sub['decomp_ms']:.1f} sync={opt_sub['sync_ms']:.1f}]"
                            f"{ema_t_str}{ar_str}) "
                            f"tok/s={tok_per_s/1e6:.2f}M ({tflops_gpu:.0f} TF/GPU) "
                            f"vram={peak_alloc_gb:.1f}GB wall={cum_train_wall_s:.1f}s",
                            flush=True,
                        )
            pending.clear()

        # Prime async prefetcher with step 0, micro_step 0 before entering training loop
        model.train()
        if args.steps > 0:
            prefetcher.prefetch(0, 0)

        if use_cuda:
            torch.cuda.synchronize()
        if ctx.is_distributed:
            dist.barrier()
        seg_wall_start = time.perf_counter()

        for step in range(1, args.steps + 1):
            scale = lr_multiplier(
                step - 1,
                args.steps,
                args.warmup_steps,
                args.min_lr_ratio,
                schedule=lr_schedule,
                wsd_decay_frac=wsd_decay_frac,
                wsd_decay_type=wsd_decay_type,
            )
            cur_lr = set_lr_scale(optimizer, scale)
            is_profile_allreduce = step in profile_steps
            is_log_step = step == 1 or step % args.log_every == 0 or step == args.steps
            should_eval = (args.eval_every > 0 and step % args.eval_every == 0) or (
                step == args.steps
            )

            # Flush any prior pending steps right before a standalone AR profile step
            # so the profile step's wall-clock time stays cleanly isolated from steady steps!
            if is_profile_allreduce and pending:
                if use_cuda:
                    torch.cuda.synchronize()
                seg_elapsed = time.perf_counter() - seg_wall_start
                _flush_pending(seg_elapsed)
                seg_wall_start = time.perf_counter()

            step_evs: tuple[torch.cuda.Event, torch.cuda.Event] | None = None
            t_cpu_step0 = time.perf_counter()
            if use_cuda:
                se0 = torch.cuda.Event(enable_timing=True)
                se1 = torch.cuda.Event(enable_timing=True)
                se0.record()
                step_evs = (se0, se1)

            optimizer.zero_grad(set_to_none=True)
            loss_accum = torch.zeros(1, device=ctx.device, dtype=torch.float32)

            cpu_data_ms = 0.0
            cpu_fwd_ms = 0.0
            cpu_bwd_ms = 0.0
            data_evs: list[tuple[torch.cuda.Event, torch.cuda.Event]] = []
            fwd_evs: list[tuple[torch.cuda.Event, torch.cuda.Event]] = []
            bwd_evs: list[tuple[torch.cuda.Event, torch.cuda.Event]] = []
            standalone_ar_ms: float | None = None

            for micro_step in range(args.grad_accum):
                # Fetch prefetched batch on GPU (wait_event only; zero host sync!)
                t_d0 = time.perf_counter()
                if use_cuda:
                    d0 = torch.cuda.Event(enable_timing=True)
                    d1 = torch.cuda.Event(enable_timing=True)
                    d0.record()
                    x, y = prefetcher.next_batch()
                    d1.record()
                    data_evs.append((d0, d1))
                else:
                    x, y = prefetcher.next_batch()
                cpu_data_ms += (time.perf_counter() - t_d0) * 1000.0

                # Kick off async prefetch of the NEXT (step, micro_step) while GPU computes
                if micro_step + 1 < args.grad_accum:
                    prefetcher.prefetch(step - 1, micro_step + 1)
                elif step < args.steps:
                    prefetcher.prefetch(step, 0)

                # Forward pass
                if use_cuda:
                    f0 = torch.cuda.Event(enable_timing=True)
                    f1 = torch.cuda.Event(enable_timing=True)
                    f0.record()
                else:
                    tf0 = time.perf_counter()

                with amp_ctx_factory():
                    loss = model(x, y)
                    scaled_loss = loss / args.grad_accum

                if use_cuda:
                    f1.record()
                    fwd_evs.append((f0, f1))
                else:
                    cpu_fwd_ms += (time.perf_counter() - tf0) * 1000.0
                loss_accum += loss.detach().to(torch.float32) / args.grad_accum

                # Backward (+ overlapped DDP allreduce unless deferred or profiling standalone AR)
                suppress_sync = ctx.is_distributed and (
                    is_profile_allreduce or micro_step < args.grad_accum - 1
                )
                sync_ctx = model.no_sync() if suppress_sync else contextlib.nullcontext()
                if use_cuda:
                    b0 = torch.cuda.Event(enable_timing=True)
                    b1 = torch.cuda.Event(enable_timing=True)
                    b0.record()
                else:
                    tb0 = time.perf_counter()

                with sync_ctx:
                    scaled_loss.backward()

                if use_cuda:
                    b1.record()
                    bwd_evs.append((b0, b1))
                else:
                    cpu_bwd_ms += (time.perf_counter() - tb0) * 1000.0

                prefetcher.mark_consumed()

            if is_profile_allreduce and ctx.is_distributed:
                standalone_ar_ms = manual_allreduce_grads(
                    raw_model, ctx.world_size, bf16_compress=use_bf16_allreduce
                )

            # Gradient clipping (NO .item() host sync!)
            grad_norm_t: torch.Tensor | None = None
            if args.grad_clip > 0.0:
                grad_norm_t = torch.nn.utils.clip_grad_norm_(
                    raw_model.parameters(), args.grad_clip
                )

            # Snapshot 1 owned matrix on log steps for lightweight update_rms_ratio diagnostic
            w_before: torch.Tensor | None = None
            if is_log_step and sample_matrix_param is not None:
                w_before = sample_matrix_param.data.detach().clone()

            # Optimizer step (async overlapped sync + aux step)
            opt_evs: tuple[torch.cuda.Event, torch.cuda.Event] | None = None
            cpu_opt_ms = 0.0
            if use_cuda:
                o0 = torch.cuda.Event(enable_timing=True)
                o1 = torch.cuda.Event(enable_timing=True)
                o0.record()
                if has_step_async:
                    opt_resolver = optimizer.step_async()  # type: ignore[attr-defined]
                else:
                    _ret = optimizer.step()
                    opt_resolver = lambda r=_ret: r  # type: ignore[misc]
                o1.record()
                opt_evs = (o0, o1)
            else:
                to0 = time.perf_counter()
                _ret = optimizer.step()
                cpu_opt_ms = (time.perf_counter() - to0) * 1000.0
                opt_resolver = lambda r=_ret: r  # type: ignore[misc]

            update_rms_t: torch.Tensor | None = None
            if w_before is not None and sample_matrix_param is not None:
                with torch.no_grad():
                    diff_norm = (sample_matrix_param.data - w_before).norm()
                    w_norm = w_before.norm().clamp_min(1e-12)
                    update_rms_t = diff_norm / w_norm

            # Optional Model Weight EMA update (recorded honestly inside step time)
            ema_evs: tuple[torch.cuda.Event, torch.cuda.Event] | None = None
            cpu_ema_ms = 0.0
            if ema is not None:
                if use_cuda:
                    e0 = torch.cuda.Event(enable_timing=True)
                    e1 = torch.cuda.Event(enable_timing=True)
                    e0.record()
                    ema.update(step)
                    e1.record()
                    ema_evs = (e0, e1)
                else:
                    te0 = time.perf_counter()
                    ema.update(step)
                    cpu_ema_ms = (time.perf_counter() - te0) * 1000.0

            if use_cuda and step_evs is not None:
                step_evs[1].record()
            cpu_step_ms = (time.perf_counter() - t_cpu_step0) * 1000.0

            pending.append(
                _PendingStep(
                    step=step,
                    cur_lr=cur_lr,
                    is_profile_allreduce=is_profile_allreduce,
                    is_log_step=is_log_step,
                    cpu_data_ms=cpu_data_ms,
                    data_evs=data_evs,
                    fwd_evs=fwd_evs,
                    bwd_evs=bwd_evs,
                    opt_evs=opt_evs,
                    ema_evs=ema_evs,
                    step_evs=step_evs,
                    cpu_fwd_ms=cpu_fwd_ms,
                    cpu_bwd_ms=cpu_bwd_ms,
                    cpu_opt_ms=cpu_opt_ms,
                    cpu_ema_ms=cpu_ema_ms,
                    cpu_step_ms=cpu_step_ms,
                    standalone_ar_ms=standalone_ar_ms,
                    loss_tensor=loss_accum,
                    grad_norm_tensor=grad_norm_t,
                    update_rms_tensor=update_rms_t,
                    opt_resolver=opt_resolver,
                )
            )

            should_flush = (
                is_log_step
                or should_eval
                or is_profile_allreduce
                or len(pending) >= 10
                or time_budget_s > 0.0
            )
            if should_flush:
                if use_cuda:
                    torch.cuda.synchronize()
                seg_elapsed = time.perf_counter() - seg_wall_start
                _flush_pending(seg_elapsed)

                # Synchronize wall-clock budget decision across ranks (rank 0 decides)
                budget_hit = False
                if time_budget_s > 0.0 and step < args.steps:
                    hit_flag = torch.tensor(
                        [1 if (ctx.is_main and cum_train_wall_s >= time_budget_s) else 0],
                        device=ctx.device,
                        dtype=torch.int32,
                    )
                    if ctx.is_distributed:
                        dist.broadcast(hit_flag, src=0)
                    budget_hit = bool(hit_flag.item())
                    if budget_hit:
                        stopped_by_time_budget = True
                        should_eval = True

                if should_eval:
                    ev_entry = _run_full_eval(
                        step,
                        step * tokens_per_step,
                        cum_train_wall_s,
                        is_final=(step == args.steps or budget_hit),
                    )
                    last_val_loss = float(ev_entry["val_loss"])
                    last_val_ppl = float(ev_entry["val_ppl"])
                    if "ema_val_loss" in ev_entry:
                        last_ema_val_loss = float(ev_entry["ema_val_loss"])
                        last_ema_val_ppl = float(ev_entry["ema_val_ppl"])
                        last_best_ema_decay = float(ev_entry["best_ema_decay"])
                    if "val_pos_buckets" in ev_entry:
                        final_pos_buckets = dict(ev_entry["val_pos_buckets"])
                    val_history.append({k: v for k, v in ev_entry.items() if k != "event"})
                    if use_cuda:
                        torch.cuda.synchronize()
                    if ctx.is_distributed:
                        dist.barrier()

                if budget_hit:
                    if ctx.is_main:
                        print(
                            f"[budget] reached time_budget_s={time_budget_s:.2f}s at "
                            f"step={step}/{args.steps} (wall_s={cum_train_wall_s:.2f}s)",
                            flush=True,
                        )
                    break

                seg_wall_start = time.perf_counter()

        # Optional end-of-training downstream eval (excluded from cum_train_wall_s)
        downstream_raw: dict[str, Any] | None = None
        downstream_ema: dict[str, Any] | None = None
        if args.eval_downstream:
            downstream_raw = _invoke_downstream_eval(
                raw_model, ctx, args.downstream_data_dir, seq_len, amp_dtype
            )
            if ema is not None and last_best_ema_decay is not None:
                with ema.swap_in(last_best_ema_decay):
                    downstream_ema = _invoke_downstream_eval(
                        raw_model, ctx, args.downstream_data_dir, seq_len, amp_dtype
                    )

        # Reduce max peak VRAM across all ranks
        if use_cuda:
            vram_vec = torch.tensor(
                [
                    torch.cuda.max_memory_allocated(ctx.device) / (1024**3),
                    torch.cuda.max_memory_reserved(ctx.device) / (1024**3),
                ],
                device=ctx.device,
                dtype=torch.float64,
            )
            if ctx.is_distributed:
                dist.all_reduce(vram_vec, op=dist.ReduceOp.MAX)
            max_alloc_gb = float(vram_vec[0].item())
            max_res_gb = float(vram_vec[1].item())
        else:
            max_alloc_gb = 0.0
            max_res_gb = 0.0

        grad_clip_frac = (
            float(grad_clip_hits) / float(grad_clip_total) if grad_clip_total > 0 else 0.0
        )
        mean_upd_rms = (
            float(sum(update_rms_samples) / len(update_rms_samples))
            if update_rms_samples
            else None
        )
        last_upd_rms = float(update_rms_samples[-1]) if update_rms_samples else None

        timing_summary = timing_stats.summarize()
        iso_calibration: dict[str, Any] | None = None
        if calibrate_budget_s > 0.0 and "step_total_ms" in timing_summary:
            steady_ms = float(timing_summary["step_total_ms"]["mean"])
            steady_s = max(steady_ms / 1000.0, 1e-6)
            warmup_overhead_s = max(0.0, warmup_wall_s - warmup_timing * steady_s)
            avail_s = max(steady_s, calibrate_budget_s - warmup_overhead_s)
            rec_steps = max(1, int(math.floor(avail_s / steady_s)))
            iso_calibration = {
                "target_budget_s": calibrate_budget_s,
                "steady_step_ms": steady_ms,
                "warmup_timing_steps": warmup_timing,
                "warmup_overhead_s": warmup_overhead_s,
                "recommended_steps": rec_steps,
                "projected_tokens": rec_steps * tokens_per_step,
            }
            if ctx.is_main:
                print(
                    f"[calibrate] target_budget={calibrate_budget_s:.1f}s "
                    f"steady={steady_ms:.2f}ms warmup_overhead={warmup_overhead_s:.2f}s "
                    f"-> recommended_steps={rec_steps} "
                    f"({rec_steps * tokens_per_step / 1e9:.3f}B tok)",
                    flush=True,
                )

        results_dict: dict[str, Any] = {
            "final_train_loss": last_train_loss,
            "init_val_loss": init_val_loss,
            "init_val_ppl": init_val_ppl,
            "final_val_loss": last_val_loss,
            "final_val_ppl": last_val_ppl,
            "train_wall_clock_s": cum_train_wall_s,
            "completed_steps": completed_steps,
            "stopped_by_time_budget": stopped_by_time_budget,
            "peak_vram_allocated_gb": max_alloc_gb,
            "peak_vram_reserved_gb": max_res_gb,
            "val_history": val_history,
            "loss_spike_count": int(loss_spike_count),
            "grad_clip_frac": grad_clip_frac,
            "update_rms_ratio": mean_upd_rms,
            "health": {
                "grad_clip_frac": grad_clip_frac,
                "loss_spike_count": int(loss_spike_count),
                "mean_update_rms_ratio": mean_upd_rms,
                "last_update_rms_ratio": last_upd_rms,
            },
        }
        if iso_calibration is not None:
            results_dict["iso_time_calibration"] = iso_calibration
        if last_ema_val_loss is not None:
            results_dict["final_ema_val_loss"] = last_ema_val_loss
            results_dict["final_ema_val_ppl"] = last_ema_val_ppl
            results_dict["best_ema_decay"] = last_best_ema_decay
        if final_pos_buckets is not None:
            results_dict["val_pos_buckets"] = final_pos_buckets
        if downstream_raw is not None or downstream_ema is not None:
            # Prefer best-EMA downstream results as primary `downstream` when EMA enabled
            results_dict["downstream"] = (
                downstream_ema if downstream_ema is not None else downstream_raw
            )
            if downstream_raw is not None:
                results_dict["downstream_raw"] = downstream_raw
            if downstream_ema is not None:
                results_dict["downstream_ema"] = downstream_ema

        summary: dict[str, Any] = {
            "run_name": args.run_name,
            "optimizer": args.optimizer,
            "optimizer_kwargs": opt_kwargs,
            "shard_optimizer": shard_opt,
            "compile": bool(args.compile),
            "compile_mode": args.compile_mode if args.compile else None,
            "dtype": args.dtype,
            "seed": args.seed,
            "git_commit": get_git_commit(Path("/home/catid/second")),
            "env": collect_env_metadata(ctx),
            "model_config": model_cfg.to_dict(),
            "model_params": {
                "total": total_params,
                "non_embedding": non_emb_params,
                "num_2d_matrices": len(partition.matrix_params),
                "owned_matrices_per_rank": [len(s) for s in sharding.specs_by_rank],
            },
            "training_config": {
                "steps": args.steps,
                "completed_steps": completed_steps,
                "warmup_steps": args.warmup_steps,
                "time_budget_s": time_budget_s,
                "micro_batch_size": args.micro_batch_size,
                "grad_accum": args.grad_accum,
                "seq_len": seq_len,
                "tokens_per_step": tokens_per_step,
                "total_tokens": completed_steps * tokens_per_step,
                "val_tokens": val_loader.actual_val_tokens,
                "lr": args.lr,
                "aux_lr": aux_lr,
                "min_lr_ratio": args.min_lr_ratio,
                "lr_schedule": lr_schedule,
                "wsd_decay_frac": wsd_decay_frac,
                "wsd_decay_type": wsd_decay_type,
                "weight_decay": args.weight_decay,
                "embed_weight_decay": args.embed_weight_decay,
                "betas": [args.beta1, args.beta2],
                "eps": args.eps,
                "grad_clip": args.grad_clip,
                "bf16_allreduce": use_bf16_allreduce,
                "bucket_cap_mb": int(args.bucket_cap_mb),
                "static_graph": bool(args.static_graph),
                "ema_decays": ema_decays,
                "ema_warmup": bool(args.ema_warmup),
                "ema_warmup_mode": ema_warmup_mode,
                "ema_update_every": int(args.ema_update_every),
                "mlp_type": model_cfg.mlp_type,
                "logit_softcap": float(model_cfg.logit_softcap),
                "qk_norm": bool(model_cfg.qk_norm),
                "tie_embeddings": bool(model_cfg.tie_embeddings),
                "lm_head_zero_init": bool(model_cfg.lm_head_zero_init),
                "n_kv_heads": model_cfg.effective_n_kv_heads,
                "head_dim": int(model_cfg.head_dim),
                "d_emb": model_cfg.d_emb,
                "init_std": float(model_cfg.init_std),
                "resid_init_scale": model_cfg.resid_init_scale,
                "rope_theta": float(model_cfg.rope_theta),
            },
            "results": results_dict,
            "timing_summary": timing_summary,
        }

        if ctx.is_main:
            summary_path.write_text(json.dumps(summary, indent=2) + "\n")
            ema_done = (
                f" final_ema_val_loss={last_ema_val_loss:.4f}"
                if last_ema_val_loss is not None
                else ""
            )
            vl_str = f"{last_val_loss:.4f}" if last_val_loss is not None else "None"
            vp_str = f"{last_val_ppl:.2f}" if last_val_ppl is not None else "None"
            print(
                f"[done] run={args.run_name} final_val_loss={vl_str} "
                f"final_val_ppl={vp_str}{ema_done} wall_s={cum_train_wall_s:.2f} "
                f"peak_vram={max_alloc_gb:.1f}GB -> {summary_path}",
                flush=True,
            )
        clean_exit = True
        return TrainResult(summary=summary, metrics_path=metrics_path, summary_path=summary_path)
    finally:
        if prev_tf32_matmul is not None:
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32_matmul
        if prev_tf32_cudnn is not None:
            torch.backends.cudnn.allow_tf32 = prev_tf32_cudnn
        if optimizer is not None and hasattr(optimizer, "close"):
            optimizer.close()
        if train_loader is not None:
            train_loader.close()
        if val_loader is not None:
            val_loader.close()
        cleanup_distributed(ctx, barrier=clean_exit)


def main(argv: list[str] | None = None) -> None:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    run_training(args)


if __name__ == "__main__":
    # Prevent `-m second_opt.train` double-import split of OPTIMIZER_REGISTRY (#29)
    sys.modules.setdefault("second_opt.train", sys.modules[__name__])
    main()
