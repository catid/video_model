"""8-GPU DDP lifecycle, ZeRO-1 layer/matrix sharding, async batched parameter sync, and CUDA timing."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn

from second_opt.model import MatrixParamSpec


@dataclass(frozen=True)
class DistContext:
    rank: int
    local_rank: int
    world_size: int
    is_distributed: bool
    device: torch.device

    @property
    def is_main(self) -> bool:
        return self.rank == 0


def setup_distributed(backend: str | None = None) -> DistContext:
    """Initialize torch.distributed cleanly under torchrun or single-process fallback.

    Automatically defaults NCCL_NVLS_ENABLE=0 on multi-GPU NCCL runs to prevent the
    NVLink SHARP multicast bind error (CUDA error 401) observed on this B300 host.
    """
    os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    use_cuda = torch.cuda.is_available()

    if use_cuda:
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
    else:
        device = torch.device("cpu")

    if world_size > 1:
        chosen_backend = backend or ("nccl" if use_cuda else "gloo")
        if chosen_backend == "nccl":
            os.environ.setdefault("NCCL_NVLS_ENABLE", "0")
        if not dist.is_initialized():
            init_kwargs: dict[str, Any] = {
                "backend": chosen_backend,
                "rank": rank,
                "world_size": world_size,
            }
            if chosen_backend == "nccl" and use_cuda:
                init_kwargs["device_id"] = device
            dist.init_process_group(**init_kwargs)
        return DistContext(
            rank=rank,
            local_rank=local_rank,
            world_size=world_size,
            is_distributed=True,
            device=device,
        )

    return DistContext(
        rank=0,
        local_rank=0,
        world_size=1,
        is_distributed=False,
        device=device,
    )


def cleanup_distributed(ctx: DistContext, *, barrier: bool = True) -> None:
    """Destroy process group cleanly; skip barrier on exception unwind to avoid NCCL deadlocks."""
    if ctx.is_distributed and dist.is_initialized():
        if barrier:
            dist.barrier()
        dist.destroy_process_group()


def broadcast_model_state(model: nn.Module, src: int = 0) -> None:
    """Broadcast all parameters and buffers from `src` so every rank starts bit-identical."""
    if not dist.is_initialized() or dist.get_world_size() == 1:
        return
    with torch.no_grad():
        for p in model.parameters():
            dist.broadcast(p.data, src=src)
        for b in model.buffers():
            dist.broadcast(b.data, src=src)


@dataclass
class _SyncBucketPlan:
    """Pre-sliced buffer views for fused `_foreach_copy_` pack/unpack per (dtype, device)."""

    send_buf: torch.Tensor
    recv_buf: torch.Tensor
    send_views: list[torch.Tensor]
    local_params: list[nn.Parameter]
    recv_views: list[torch.Tensor]
    remote_params: list[nn.Parameter]
    pad_slice: torch.Tensor | None


class AsyncSyncHandle:
    """Handle returned by `ShardingPlan.sync_parameters_async()` for overlapping with aux steps."""

    def __init__(self, pending: list[tuple[Any, _SyncBucketPlan]]) -> None:
        self._pending = pending
        self._waited = False

    @torch.no_grad()
    def wait(self) -> None:
        if self._waited:
            return
        self._waited = True
        for work, plan in self._pending:
            if work is not None:
                work.wait()
            if plan.remote_params:
                remote_views = [p.data.view(-1) for p in plan.remote_params]
                torch._foreach_copy_(remote_views, plan.recv_views)


@dataclass
class ShardingPlan:
    """Balanced ZeRO-1 ownership mapping of 2D Transformer weight matrices across ranks."""

    rank: int
    world_size: int
    specs_by_rank: list[list[MatrixParamSpec]]
    owner_of: dict[int, int]
    _sync_plans: dict[tuple[torch.dtype, torch.device], _SyncBucketPlan] = field(
        default_factory=dict, repr=False
    )

    @property
    def owned_specs(self) -> list[MatrixParamSpec]:
        return self.specs_by_rank[self.rank]

    @property
    def owned_params(self) -> list[nn.Parameter]:
        return [spec.param for spec in self.owned_specs]

    @property
    def all_specs(self) -> list[MatrixParamSpec]:
        return [spec for specs in self.specs_by_rank for spec in specs]

    def rank_numel(self, r: int) -> int:
        return sum(spec.numel for spec in self.specs_by_rank[r])

    def is_uniform_numel(self) -> bool:
        counts = [self.rank_numel(r) for r in range(self.world_size)]
        return len(set(counts)) == 1

    def _get_or_build_sync_plans(self) -> list[_SyncBucketPlan]:
        dtypes = sorted(
            {spec.param.dtype for specs in self.specs_by_rank for spec in specs},
            key=str,
        )
        plans: list[_SyncBucketPlan] = []
        for dtype in dtypes:
            rank_lists = [
                [spec.param for spec in specs if spec.param.dtype == dtype]
                for specs in self.specs_by_rank
            ]
            rank_counts = [sum(p.numel() for p in plist) for plist in rank_lists]
            chunk_numel = max(rank_counts)
            if chunk_numel == 0:
                continue

            sample_param = next(p for plist in rank_lists if plist for p in plist)
            key = (dtype, sample_param.device)
            plan = self._sync_plans.get(key)
            if plan is not None and plan.send_buf.numel() == chunk_numel:
                plans.append(plan)
                continue

            send_buf = torch.empty(chunk_numel, dtype=dtype, device=sample_param.device)
            recv_buf = torch.empty(
                self.world_size * chunk_numel, dtype=dtype, device=sample_param.device
            )

            send_views: list[torch.Tensor] = []
            local_params: list[nn.Parameter] = []
            offset = 0
            for p in rank_lists[self.rank]:
                n = p.numel()
                send_views.append(send_buf[offset : offset + n])
                local_params.append(p)
                offset += n
            pad_slice = send_buf[offset:] if offset < chunk_numel else None
            if pad_slice is not None:
                pad_slice.zero_()

            recv_views: list[torch.Tensor] = []
            remote_params: list[nn.Parameter] = []
            for r, plist in enumerate(rank_lists):
                if r == self.rank:
                    continue
                cur = r * chunk_numel
                for p in plist:
                    n = p.numel()
                    recv_views.append(recv_buf[cur : cur + n])
                    remote_params.append(p)
                    cur += n

            plan = _SyncBucketPlan(
                send_buf=send_buf,
                recv_buf=recv_buf,
                send_views=send_views,
                local_params=local_params,
                recv_views=recv_views,
                remote_params=remote_params,
                pad_slice=pad_slice,
            )
            self._sync_plans[key] = plan
            plans.append(plan)
        return plans

    @torch.no_grad()
    def sync_parameters_async(self, group: dist.ProcessGroup | None = None) -> AsyncSyncHandle:
        """Pack owned params via fused `_foreach_copy_` and launch non-blocking `all_gather_into_tensor`.

        Always communicates in native master parameter dtype (FP32) to guarantee exact bitwise
        equality across all ranks. Call `.wait()` on the returned handle to complete and unpack
        remote parameters via fused `_foreach_copy_`.
        """
        if self.world_size <= 1 or not dist.is_initialized():
            return AsyncSyncHandle([])

        pending: list[tuple[Any, _SyncBucketPlan]] = []
        for plan in self._get_or_build_sync_plans():
            if plan.local_params:
                local_views = [p.data.view(-1) for p in plan.local_params]
                torch._foreach_copy_(plan.send_views, local_views)
            work = dist.all_gather_into_tensor(
                plan.recv_buf, plan.send_buf, group=group, async_op=True
            )
            pending.append((work, plan))
        return AsyncSyncHandle(pending)

    @torch.no_grad()
    def sync_parameters(self, group: dist.ProcessGroup | None = None) -> None:
        """Synchronize all sharded 2D matrix parameters across ranks via batched all_gather."""
        self.sync_parameters_async(group=group).wait()


def build_sharding_plan(
    matrix_specs: list[MatrixParamSpec],
    rank: int,
    world_size: int,
) -> ShardingPlan:
    """Assign 2D weight matrices evenly across `world_size` ranks.

    When `n_layers % world_size == 0` and every layer has the same matrix layout (e.g.
    L=16 layers across W=8 GPUs -> exact 2 layers = 14 matrices per GPU), uses exact
    layer-contiguous sharding for 0% compute and memory imbalance. Otherwise falls back
    to greedy LPT load balancing by cubic decomposition cost `max(m, n)^3`.
    """
    specs_by_rank: list[list[MatrixParamSpec]] = [[] for _ in range(world_size)]
    owner_of: dict[int, int] = {}

    if not matrix_specs:
        return ShardingPlan(
            rank=rank, world_size=world_size, specs_by_rank=specs_by_rank, owner_of=owner_of
        )

    layers = sorted({s.layer_idx for s in matrix_specs})
    by_layer: dict[int, list[MatrixParamSpec]] = {l: [] for l in layers}
    for s in matrix_specs:
        by_layer[s.layer_idx].append(s)

    uniform_layers = len({tuple(s.shape for s in by_layer[l]) for l in layers}) == 1
    if len(layers) >= world_size and len(layers) % world_size == 0 and uniform_layers:
        layers_per_rank = len(layers) // world_size
        for r in range(world_size):
            assigned_layers = layers[r * layers_per_rank : (r + 1) * layers_per_rank]
            for l in assigned_layers:
                for spec in by_layer[l]:
                    specs_by_rank[r].append(spec)
                    owner_of[id(spec.param)] = r
    else:
        # Greedy LPT balancing by approximate eigh cost (m^3 + n^3), breaking ties by numel,
        # followed by cubic-guarded L2 local swap refinement to simultaneously tighten cubic
        # (eigh/CANS), quadratic ("It Cancels"), and numel (all_gather/AdamW) load balance.
        c_loads = [0.0 for _ in range(world_size)]
        n_loads = [0 for _ in range(world_size)]
        ordered = sorted(
            matrix_specs,
            key=lambda s: (s.shape[0] ** 3 + s.shape[1] ** 3, s.numel),
            reverse=True,
        )
        for spec in ordered:
            r = min(
                range(world_size),
                key=lambda i: (c_loads[i], n_loads[i], len(specs_by_rank[i]), i),
            )
            specs_by_rank[r].append(spec)
            c_loads[r] += float(spec.shape[0] ** 3 + spec.shape[1] ** 3)
            n_loads[r] += spec.numel

        if world_size > 1 and len(matrix_specs) >= world_size:
            tot_c = sum(float(s.shape[0] ** 3 + s.shape[1] ** 3) for s in matrix_specs)
            tot_q = sum(float(s.shape[0] ** 2 + s.shape[1] ** 2) for s in matrix_specs)
            tot_n = sum(float(s.numel) for s in matrix_specs)
            avg_c = max(tot_c / world_size, 1.0)
            avg_q = max(tot_q / world_size, 1.0)
            avg_n = max(tot_n / world_size, 1.0)

            def _bin_loads(bins: list[list[MatrixParamSpec]]) -> tuple[list[float], list[float], list[float]]:
                cl = [sum(float(s.shape[0] ** 3 + s.shape[1] ** 3) for s in b) for b in bins]
                ql = [sum(float(s.shape[0] ** 2 + s.shape[1] ** 2) for s in b) for b in bins]
                nl = [sum(float(s.numel) for s in b) for b in bins]
                return cl, ql, nl

            cl0, _, _ = _bin_loads(specs_by_rank)
            min_cl0 = min(cl0)
            cubic_cap = (
                max(1.045, max(cl0) / min_cl0) if min_cl0 > 0.0 else float("inf")
            )

            def _objective(bins: list[list[MatrixParamSpec]]) -> float:
                cl, ql, nl = _bin_loads(bins)
                mn_c = min(cl)
                if mn_c <= 0.0:
                    return 1e18
                if max(cl) / mn_c > cubic_cap + 1e-9:
                    return 1e18
                vc = sum(((x - avg_c) / avg_c) ** 2 for x in cl)
                vq = sum(((x - avg_q) / avg_q) ** 2 for x in ql)
                vn = sum(((x - avg_n) / avg_n) ** 2 for x in nl)
                return 1.0 * vc + 0.5 * vq + 0.5 * vn

            best_val = _objective(specs_by_rank)
            for _ in range(128):
                improved = False
                # 1. Single-item move
                for i in range(world_size):
                    if len(specs_by_rank[i]) <= 1:
                        continue
                    for j in range(world_size):
                        if i == j:
                            continue
                        seen_sh: set[tuple[int, int]] = set()
                        for ia, a in enumerate(specs_by_rank[i]):
                            if a.shape in seen_sh:
                                continue
                            seen_sh.add(a.shape)
                            specs_by_rank[i].pop(ia)
                            specs_by_rank[j].append(a)
                            v = _objective(specs_by_rank)
                            if v < best_val - 1e-12:
                                best_val = v
                                improved = True
                                break
                            specs_by_rank[j].pop()
                            specs_by_rank[i].insert(ia, a)
                        if improved:
                            break
                    if improved:
                        break
                if improved:
                    continue
                # 2. 1-for-1 swap
                for i in range(world_size):
                    for j in range(i + 1, world_size):
                        seen_pairs: set[tuple[tuple[int, int], tuple[int, int]]] = set()
                        for ia, a in enumerate(specs_by_rank[i]):
                            for ib, b in enumerate(specs_by_rank[j]):
                                if a.shape == b.shape or (a.shape, b.shape) in seen_pairs:
                                    continue
                                seen_pairs.add((a.shape, b.shape))
                                specs_by_rank[i][ia], specs_by_rank[j][ib] = b, a
                                v = _objective(specs_by_rank)
                                if v < best_val - 1e-12:
                                    best_val = v
                                    improved = True
                                    break
                                specs_by_rank[i][ia], specs_by_rank[j][ib] = a, b
                            if improved:
                                break
                        if improved:
                            break
                    if improved:
                        break
                if improved:
                    continue
                # 3. 1-for-2 swap (escapes LPT plateaus such as L=4 MHA ff=2816)
                for i in range(world_size):
                    for j in range(world_size):
                        if i == j or len(specs_by_rank[j]) < 2:
                            continue
                        seen_triples: set[
                            tuple[tuple[int, int], tuple[tuple[int, int], tuple[int, int]]]
                        ] = set()
                        for ia, a in enumerate(specs_by_rank[i]):
                            for ib1 in range(len(specs_by_rank[j])):
                                for ib2 in range(ib1 + 1, len(specs_by_rank[j])):
                                    b1 = specs_by_rank[j][ib1]
                                    b2 = specs_by_rank[j][ib2]
                                    s_pair = (
                                        (b1.shape, b2.shape)
                                        if b1.shape <= b2.shape
                                        else (b2.shape, b1.shape)
                                    )
                                    key = (a.shape, s_pair)
                                    if key in seen_triples:
                                        continue
                                    seen_triples.add(key)
                                    specs_by_rank[i].pop(ia)
                                    specs_by_rank[j].pop(ib2)
                                    specs_by_rank[j].pop(ib1)
                                    specs_by_rank[i].extend([b1, b2])
                                    specs_by_rank[j].append(a)
                                    v = _objective(specs_by_rank)
                                    if v < best_val - 1e-12:
                                        best_val = v
                                        improved = True
                                        break
                                    specs_by_rank[j].pop()
                                    specs_by_rank[i].pop()
                                    specs_by_rank[i].pop()
                                    specs_by_rank[j].insert(ib1, b1)
                                    specs_by_rank[j].insert(ib2, b2)
                                    specs_by_rank[i].insert(ia, a)
                                if improved:
                                    break
                            if improved:
                                break
                        if improved:
                            break
                    if improved:
                        break
                if not improved:
                    break

        for r, specs in enumerate(specs_by_rank):
            for spec in specs:
                owner_of[id(spec.param)] = r

    return ShardingPlan(
        rank=rank,
        world_size=world_size,
        specs_by_rank=specs_by_rank,
        owner_of=owner_of,
    )


class CudaStepTimer:
    """Low-overhead per-step CUDA event phase timer (synchronizes once per step)."""

    def __init__(self, enabled: bool = True) -> None:
        self.enabled = enabled and torch.cuda.is_available()
        self._pairs: dict[str, tuple[torch.cuda.Event, torch.cuda.Event]] = {}
        self._cpu_ms: dict[str, float] = {}

    def start(self, name: str) -> None:
        if not self.enabled:
            return
        start_ev = torch.cuda.Event(enable_timing=True)
        end_ev = torch.cuda.Event(enable_timing=True)
        start_ev.record()
        self._pairs[name] = (start_ev, end_ev)

    def stop(self, name: str) -> None:
        if not self.enabled:
            return
        self._pairs[name][1].record()

    def record_value(self, name: str, value_ms: float) -> None:
        self._cpu_ms[name] = float(value_ms)

    def collect(self) -> dict[str, float]:
        out: dict[str, float] = dict(self._cpu_ms)
        if self.enabled and self._pairs:
            torch.cuda.synchronize()
            for name, (start_ev, end_ev) in self._pairs.items():
                out[name] = float(start_ev.elapsed_time(end_ev))
        return out


class RunningStats:
    """Accumulate per-step timing & metric samples (skipping warmup) for mean/p50/p95/p99."""

    def __init__(self) -> None:
        self._series: dict[str, list[float]] = {}

    def add(self, metrics: dict[str, float]) -> None:
        for k, v in metrics.items():
            if v is not None and np.isfinite(v):
                self._series.setdefault(k, []).append(float(v))

    def summarize(self) -> dict[str, dict[str, float]]:
        summary: dict[str, dict[str, float]] = {}
        for k, vals in sorted(self._series.items()):
            arr = np.asarray(vals, dtype=np.float64)
            summary[k] = {
                "count": int(arr.size),
                "mean": float(arr.mean()),
                "p50": float(np.percentile(arr, 50)),
                "p95": float(np.percentile(arr, 95)),
                "p99": float(np.percentile(arr, 99)),
                "min": float(arr.min()),
                "max": float(arr.max()),
            }
        return summary
