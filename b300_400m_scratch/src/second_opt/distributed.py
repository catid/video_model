"""8-GPU DDP lifecycle, ZeRO-1 layer/matrix sharding, async batched parameter sync, and CUDA timing."""

from __future__ import annotations

import os
import threading
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn

from second_opt.model import MatrixParamSpec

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
    def _bf16_pack_from_fp32_kernel(
        P_ptrs_ptr,
        Offsets_ptr,
        Sizes_ptr,
        BlkTIdx_ptr,
        BlkOff_ptr,
        SendBuf_ptr,
        BLOCK: tl.constexpr,
    ):
        """1-launch multi-tensor FP32 params -> flat BF16 `send_buf` pack (int32 LDG.E.128)."""
        pid = tl.program_id(0)
        t_idx = tl.load(BlkTIdx_ptr + pid)
        start = tl.load(BlkOff_ptr + pid)
        n_el = tl.load(Sizes_ptr + t_idx)
        offs = start + tl.arange(0, BLOCK)
        mask = offs < n_el
        p_ptr = tl.load(P_ptrs_ptr + t_idx).to(tl.pointer_type(tl.float32))
        sb_off = tl.load(Offsets_ptr + t_idx)
        val = tl.load(p_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_first")
        tl.store(
            SendBuf_ptr + sb_off + offs.to(tl.int64),
            val.to(tl.bfloat16),
            mask=mask,
            eviction_policy="evict_first",
        )

    @triton.jit
    def _bf16_unpack_to_fp32_kernel(
        P_ptrs_ptr,
        Offsets_ptr,
        Sizes_ptr,
        BlkTIdx_ptr,
        BlkOff_ptr,
        RecvBuf_ptr,
        BLOCK: tl.constexpr,
    ):
        """1-launch multi-tensor flat BF16 `recv_buf` -> remote FP32 params unpack (L2-bypass streaming)."""
        pid = tl.program_id(0)
        t_idx = tl.load(BlkTIdx_ptr + pid)
        start = tl.load(BlkOff_ptr + pid)
        n_el = tl.load(Sizes_ptr + t_idx)
        offs = start + tl.arange(0, BLOCK)
        mask = offs < n_el
        p_ptr = tl.load(P_ptrs_ptr + t_idx).to(tl.pointer_type(tl.float32))
        rb_off = tl.load(Offsets_ptr + t_idx)
        val = tl.load(
            RecvBuf_ptr + rb_off + offs.to(tl.int64),
            mask=mask,
            other=0.0,
            eviction_policy="evict_first",
        ).to(tl.float32)
        tl.store(p_ptr + offs, val, mask=mask, eviction_policy="evict_first")

    @triton.jit
    def _bf16_scatter_shadow_kernel(
        S_ptrs_ptr,
        Offsets_ptr,
        Sizes_ptr,
        BlkTIdx_ptr,
        BlkOff_ptr,
        RecvBuf_ptr,
        BLOCK: tl.constexpr,
    ):
        """1-launch multi-tensor BF16 `recv_buf` -> persistent BF16 shadow scatter (all ranks, 0 FP32 reads)."""
        pid = tl.program_id(0)
        t_idx = tl.load(BlkTIdx_ptr + pid)
        start = tl.load(BlkOff_ptr + pid)
        n_el = tl.load(Sizes_ptr + t_idx)
        offs = start + tl.arange(0, BLOCK)
        mask = offs < n_el
        s_ptr = tl.load(S_ptrs_ptr + t_idx).to(tl.pointer_type(tl.bfloat16))
        rb_off = tl.load(Offsets_ptr + t_idx)
        val = tl.load(
            RecvBuf_ptr + rb_off + offs.to(tl.int64),
            mask=mask,
            other=0.0,
            eviction_policy="evict_first",
        )
        tl.store(s_ptr + offs, val, mask=mask, eviction_policy="evict_first")

    _DIST_TRITON_CK_CACHE: dict[Any, tuple[Any, Any, Any, Any]] = {}

    def _can_use_fast_dist_triton_launch(runtime_args: tuple[Any, ...]) -> bool:
        if not _HAS_TRITON:
            return False
        rt = triton.knobs.runtime
        if rt.debug or getattr(rt, "interpret", False):
            return False
        eh = rt.launch_enter_hook
        if eh is not None and bool(getattr(eh, "calls", True)):
            return False
        xh = rt.launch_exit_hook
        if xh is not None and bool(getattr(xh, "calls", True)):
            return False
        for a in runtime_args:
            if isinstance(a, torch.Tensor) and (a.data_ptr() & 15) != 0:
                return False
        return True

    def _fast_launch_dist_triton(
        jit_fn: Any,
        cache_key: Any,
        grid: tuple[int, ...],
        runtime_args: tuple[Any, ...],
        constexpr_kwargs: dict[str, Any],
        device: torch.device,
    ) -> None:
        """Zero-binder Triton C-launcher fast path for BF16 pack/unpack (~2 us vs ~22 us)."""
        can_fast = _can_use_fast_dist_triton_launch(runtime_args)
        if can_fast:
            entry = _DIST_TRITON_CK_CACHE.get(cache_key)
            if entry is not None:
                run_fn, fn_handle, packed_meta, _ck_keepalive = entry
                g0 = int(grid[0])
                g1 = int(grid[1]) if len(grid) > 1 else 1
                g2 = int(grid[2]) if len(grid) > 2 else 1
                run_fn(
                    g0,
                    g1,
                    g2,
                    torch.cuda.current_stream(device).cuda_stream,
                    fn_handle,
                    packed_meta,
                    None,
                    None,
                    None,
                    *runtime_args,
                )
                return
        ck = jit_fn[grid](*runtime_args, **constexpr_kwargs)
        if (
            ck is not None
            and can_fast
            and cache_key not in _DIST_TRITON_CK_CACHE
            and not torch.cuda.is_current_stream_capturing()
        ):
            # Keep `ck` strongly referenced so its CUmodule (owning `ck.function`) cannot be GC-unloaded!
            _DIST_TRITON_CK_CACHE.setdefault(
                cache_key, (ck.run, ck.function, ck.packed_metadata, ck)
            )


def _is_flat_contig(t: torch.Tensor) -> bool:
    """True iff `t`'s elements occupy `[0, t.numel())` contiguously (supports `channels_last` 4D/5D)."""
    if t.is_contiguous():
        return True
    if t.ndim == 4 and t.is_contiguous(memory_format=torch.channels_last):
        return True
    if t.ndim == 5 and t.is_contiguous(memory_format=torch.channels_last_3d):
        return True
    return False


def _flat_storage_view(t: torch.Tensor) -> torch.Tensor:
    """Return a zero-copy 1D view of flat-contiguous storage (handles `channels_last` 4D/5D)."""
    if t.is_contiguous():
        return t.view(-1)
    if _is_flat_contig(t):
        return t.as_strided((t.numel(),), (1,), t.storage_offset())
    return t.reshape(-1)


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
                if all(_is_flat_contig(p.data) for p in plan.remote_params):
                    remote_views = [_flat_storage_view(p.data) for p in plan.remote_params]
                    torch._foreach_copy_(remote_views, plan.recv_views)
                else:
                    for p, rv in zip(plan.remote_params, plan.recv_views):
                        p.data.copy_(rv.view_as(p.data))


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
    gmoe_expert_sharding: "ShardingPlan | None" = field(default=None, repr=False)
    _all_gather_op: Callable[[torch.Tensor, torch.Tensor, Any, bool], Any] | None = field(
        default=None, repr=False
    )
    _bf16_sync_plan: "_TypedPhasePlan | None" = field(default=None, repr=False)
    slice_of: dict[int, tuple[int, int]] = field(default_factory=dict)
    is_dim0_sliced: bool = False
    parent_params: list[nn.Parameter] = field(default_factory=list, repr=False)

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
    def sync_parameters_async(
        self,
        group: dist.ProcessGroup | None = None,
        comm_dtype: torch.dtype | None = None,
    ) -> Any:
        """Pack owned params and launch non-blocking `all_gather_into_tensor`.

        Supports native FP32 communication (exact bitwise equality across ranks) as well as
        `comm_dtype=torch.bfloat16` (1-launch Triton FP32->BF16 pack + BF16->FP32 unpack into
        STRICTLY remote `r != rank` params, preserving owner FP32 masters unrounded!).
        """
        if self.world_size <= 1 or (self._all_gather_op is None and not dist.is_initialized()):
            return AsyncSyncHandle([])

        if comm_dtype == torch.bfloat16:
            if self._bf16_sync_plan is None:
                self._bf16_sync_plan = _build_typed_phase_plan(
                    self.specs_by_rank,
                    self.rank,
                    self.world_size,
                    torch.bfloat16,
                    refresh_bf16_shadows=bool(self.is_dim0_sliced or any(
                        getattr(getattr(s.param, "_gmoe_parent_param", s.param), "_gmoe_expert_param", False)
                        for s in self.all_specs
                    )),
                )
            plan = self._bf16_sync_plan
            if plan is None:
                return PipelinedAsyncSyncHandle([])
            if plan.local_params:
                if plan.pack_can_triton and plan.pack_blocks > 0:
                    assert (
                        plan.pack_ptrs_dev is not None
                        and plan.pack_offs_dev is not None
                        and plan.pack_sizes_dev is not None
                        and plan.pack_blk_tidx_dev is not None
                        and plan.pack_blk_off_dev is not None
                    )
                    _fast_launch_dist_triton(
                        _bf16_pack_from_fp32_kernel,
                        ("bf16_pack", plan.device.index, int(plan.block_size), 4),
                        (plan.pack_blocks,),
                        (
                            plan.pack_ptrs_dev,
                            plan.pack_offs_dev,
                            plan.pack_sizes_dev,
                            plan.pack_blk_tidx_dev,
                            plan.pack_blk_off_dev,
                            plan.send_buf,
                        ),
                        {"BLOCK": plan.block_size, "num_warps": 4},
                        plan.device,
                    )
                elif all(
                    p.dtype == plan.comm_dtype and _is_flat_contig(p.data)
                    for p in plan.local_params
                ):
                    local_views = [_flat_storage_view(p.data) for p in plan.local_params]
                    torch._foreach_copy_(plan.send_views, local_views)
                else:
                    for sv, p in zip(plan.send_views, plan.local_params):
                        sv.copy_(_flat_storage_view(p.data))
            if self._all_gather_op is not None:
                work = self._all_gather_op(plan.recv_buf, plan.send_buf, group, True)
            else:
                work = dist.all_gather_into_tensor(
                    plan.recv_buf, plan.send_buf, group=group, async_op=True
                )
            return PipelinedAsyncSyncHandle([(work, plan)])

        pending: list[tuple[Any, _SyncBucketPlan]] = []
        for plan in self._get_or_build_sync_plans():
            if plan.local_params:
                local_views = [_flat_storage_view(p.data) for p in plan.local_params]
                torch._foreach_copy_(plan.send_views, local_views)
            if self._all_gather_op is not None:
                work = self._all_gather_op(plan.recv_buf, plan.send_buf, group, True)
            else:
                work = dist.all_gather_into_tensor(
                    plan.recv_buf, plan.send_buf, group=group, async_op=True
                )
            pending.append((work, plan))
        return AsyncSyncHandle(pending)

    @torch.no_grad()
    def sync_parameters(
        self,
        group: dist.ProcessGroup | None = None,
        comm_dtype: torch.dtype | None = None,
    ) -> None:
        """Synchronize all sharded 2D matrix (+ registered GMoE expert) parameters across ranks."""
        self.sync_parameters_async(group=group, comm_dtype=comm_dtype).wait()
        if self.gmoe_expert_sharding is not None and int(self.gmoe_expert_sharding.world_size) > 1:
            if (
                self.gmoe_expert_sharding._all_gather_op is None
                and self._all_gather_op is not None
            ):
                self.gmoe_expert_sharding._all_gather_op = self._all_gather_op
            self.gmoe_expert_sharding.sync_parameters(group=group, comm_dtype=comm_dtype)


@dataclass
class _TypedPhasePlan:
    """Persistent BF16 (or transient FP32) send/recv buffer & Triton pack/unpack schedule."""

    comm_dtype: torch.dtype
    device: torch.device
    chunk_numel: int
    send_buf: torch.Tensor
    recv_buf: torch.Tensor
    local_params: list[nn.Parameter]
    local_offsets: dict[int, int]
    remote_params: list[nn.Parameter]
    remote_offsets: list[int]
    send_views: list[torch.Tensor]
    recv_views: list[torch.Tensor]
    # 1-launch Triton metadata (FP32 params <-> BF16 buffers)
    pack_can_triton: bool = False
    pack_blocks: int = 0
    pack_ptrs_dev: torch.Tensor | None = None
    pack_offs_dev: torch.Tensor | None = None
    pack_sizes_dev: torch.Tensor | None = None
    pack_blk_tidx_dev: torch.Tensor | None = None
    pack_blk_off_dev: torch.Tensor | None = None
    unpack_can_triton: bool = False
    unpack_blocks: int = 0
    unpack_ptrs_dev: torch.Tensor | None = None
    unpack_offs_dev: torch.Tensor | None = None
    unpack_sizes_dev: torch.Tensor | None = None
    unpack_blk_tidx_dev: torch.Tensor | None = None
    unpack_blk_off_dev: torch.Tensor | None = None
    # Optional persistent BF16 shadow scatter (GMoE experts: all ranks from recv_buf -> BF16 shadow)
    shadow_views: list[torch.Tensor] = field(default_factory=list)
    shadow_recv_views: list[torch.Tensor] = field(default_factory=list)
    shadow_offsets: list[int] = field(default_factory=list)
    shadow_owner_modules: list[Any] = field(default_factory=list)
    shadow_can_triton: bool = False
    shadow_blocks: int = 0
    shadow_ptrs_dev: torch.Tensor | None = None
    shadow_offs_dev: torch.Tensor | None = None
    shadow_sizes_dev: torch.Tensor | None = None
    shadow_blk_tidx_dev: torch.Tensor | None = None
    shadow_blk_off_dev: torch.Tensor | None = None
    block_size: int = 2048


def _build_typed_phase_plan(
    specs_by_rank: list[list[MatrixParamSpec]],
    rank: int,
    world_size: int,
    comm_dtype: torch.dtype,
    block_size: int = 2048,
    *,
    refresh_bf16_shadows: bool = False,
) -> _TypedPhasePlan | None:
    rank_lists = [[spec.param for spec in specs] for specs in specs_by_rank]
    rank_counts = [sum(p.numel() for p in plist) for plist in rank_lists]
    chunk_numel = max(rank_counts) if rank_counts else 0
    if chunk_numel == 0:
        return None
    sample_param = next(p for plist in rank_lists if plist for p in plist)
    device = sample_param.device

    send_buf = torch.empty(chunk_numel, dtype=comm_dtype, device=device)
    recv_buf = torch.empty(world_size * chunk_numel, dtype=comm_dtype, device=device)

    local_params: list[nn.Parameter] = []
    local_offsets: dict[int, int] = {}
    send_views: list[torch.Tensor] = []
    offset = 0
    for p in rank_lists[rank]:
        n = int(p.numel())
        local_params.append(p)
        local_offsets[id(p)] = offset
        send_views.append(send_buf[offset : offset + n])
        offset += n
    if offset < chunk_numel:
        send_buf[offset:].zero_()

    remote_params: list[nn.Parameter] = []
    remote_offsets: list[int] = []
    recv_views: list[torch.Tensor] = []
    shadow_views: list[torch.Tensor] = []
    shadow_recv_views: list[torch.Tensor] = []
    shadow_offsets: list[int] = []
    shadow_owner_modules: list[Any] = []
    seen_shadow_mods: set[int] = set()
    want_shadow = bool(refresh_bf16_shadows and comm_dtype == torch.bfloat16)

    for r, plist in enumerate(rank_lists):
        cur = r * chunk_numel
        for p in plist:
            n = int(p.numel())
            if r != rank:
                remote_params.append(p)
                remote_offsets.append(cur)
                recv_views.append(recv_buf[cur : cur + n])
            if want_shadow:
                parent = getattr(p, "_gmoe_parent_param", p)
                owner_mod = getattr(parent, "_gmoe_owner_experts", None)
                sh_full = getattr(parent, "_gmoe_bf16_shadow", None)
                if sh_full is None and owner_mod is not None and device.type == "cuda":
                    owner_mod.allocate_bf16_shadows()
                    sh_full = getattr(parent, "_gmoe_bf16_shadow", None)
                if (
                    isinstance(sh_full, torch.Tensor)
                    and sh_full.dtype == torch.bfloat16
                    and sh_full.device == device
                ):
                    sr = getattr(p, "_gmoe_slice_range", None)
                    sh_slice = sh_full[sr[0] : sr[1]] if sr is not None else sh_full
                    if int(sh_slice.numel()) == n and _is_flat_contig(sh_slice):
                        shadow_views.append(sh_slice)
                        shadow_recv_views.append(recv_buf[cur : cur + n])
                        shadow_offsets.append(cur)
                        if owner_mod is not None and id(owner_mod) not in seen_shadow_mods:
                            seen_shadow_mods.add(id(owner_mod))
                            shadow_owner_modules.append(owner_mod)
            cur += n

    plan = _TypedPhasePlan(
        comm_dtype=comm_dtype,
        device=device,
        chunk_numel=chunk_numel,
        send_buf=send_buf,
        recv_buf=recv_buf,
        local_params=local_params,
        local_offsets=local_offsets,
        remote_params=remote_params,
        remote_offsets=remote_offsets,
        send_views=send_views,
        recv_views=recv_views,
        shadow_views=shadow_views,
        shadow_recv_views=shadow_recv_views,
        shadow_offsets=shadow_offsets,
        shadow_owner_modules=shadow_owner_modules,
        block_size=block_size,
    )

    if _HAS_TRITON and device.type == "cuda" and comm_dtype == torch.bfloat16:
        if local_params and all(
            p.device == device and p.dtype == torch.float32 and _is_flat_contig(p)
            for p in local_params
        ):
            p_ptrs = [p.data_ptr() for p in local_params]
            p_offs = [local_offsets[id(p)] for p in local_params]
            p_sizes = [int(p.numel()) for p in local_params]
            bt: list[int] = []
            bo: list[int] = []
            for tidx, n_el in enumerate(p_sizes):
                for b in range((n_el + block_size - 1) // block_size):
                    bt.append(tidx)
                    bo.append(b * block_size)
            plan.pack_can_triton = True
            plan.pack_blocks = len(bt)
            plan.pack_ptrs_dev = torch.tensor(p_ptrs, device=device, dtype=torch.int64)
            plan.pack_offs_dev = torch.tensor(p_offs, device=device, dtype=torch.int64)
            plan.pack_sizes_dev = torch.tensor(p_sizes, device=device, dtype=torch.int32)
            plan.pack_blk_tidx_dev = torch.tensor(bt, device=device, dtype=torch.int32)
            plan.pack_blk_off_dev = torch.tensor(bo, device=device, dtype=torch.int32)

        if remote_params and all(
            p.device == device and p.dtype == torch.float32 and _is_flat_contig(p)
            for p in remote_params
        ):
            r_ptrs = [p.data_ptr() for p in remote_params]
            r_sizes = [int(p.numel()) for p in remote_params]
            bt = []
            bo = []
            for tidx, n_el in enumerate(r_sizes):
                for b in range((n_el + block_size - 1) // block_size):
                    bt.append(tidx)
                    bo.append(b * block_size)
            plan.unpack_can_triton = True
            plan.unpack_blocks = len(bt)
            plan.unpack_ptrs_dev = torch.tensor(r_ptrs, device=device, dtype=torch.int64)
            plan.unpack_offs_dev = torch.tensor(remote_offsets, device=device, dtype=torch.int64)
            plan.unpack_sizes_dev = torch.tensor(r_sizes, device=device, dtype=torch.int32)
            plan.unpack_blk_tidx_dev = torch.tensor(bt, device=device, dtype=torch.int32)
            plan.unpack_blk_off_dev = torch.tensor(bo, device=device, dtype=torch.int32)

        if shadow_views and all(
            s.device == device and s.dtype == torch.bfloat16 and _is_flat_contig(s)
            for s in shadow_views
        ):
            s_ptrs = [s.data_ptr() for s in shadow_views]
            s_sizes = [int(s.numel()) for s in shadow_views]
            bt = []
            bo = []
            for tidx, n_el in enumerate(s_sizes):
                for b in range((n_el + block_size - 1) // block_size):
                    bt.append(tidx)
                    bo.append(b * block_size)
            plan.shadow_can_triton = True
            plan.shadow_blocks = len(bt)
            plan.shadow_ptrs_dev = torch.tensor(s_ptrs, device=device, dtype=torch.int64)
            plan.shadow_offs_dev = torch.tensor(shadow_offsets, device=device, dtype=torch.int64)
            plan.shadow_sizes_dev = torch.tensor(s_sizes, device=device, dtype=torch.int32)
            plan.shadow_blk_tidx_dev = torch.tensor(bt, device=device, dtype=torch.int32)
            plan.shadow_blk_off_dev = torch.tensor(bo, device=device, dtype=torch.int32)

    return plan


class PipelinedAsyncSyncHandle:
    """Async handle for BF16/FP32 phase `all_gather` with 1-launch Triton unpack."""

    def __init__(self, pending: list[tuple[Any, _TypedPhasePlan]]) -> None:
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
                if plan.unpack_can_triton and plan.unpack_blocks > 0:
                    assert (
                        plan.unpack_ptrs_dev is not None
                        and plan.unpack_offs_dev is not None
                        and plan.unpack_sizes_dev is not None
                        and plan.unpack_blk_tidx_dev is not None
                        and plan.unpack_blk_off_dev is not None
                    )
                    _fast_launch_dist_triton(
                        _bf16_unpack_to_fp32_kernel,
                        ("bf16_unpack", plan.device.index, int(plan.block_size), 4),
                        (plan.unpack_blocks,),
                        (
                            plan.unpack_ptrs_dev,
                            plan.unpack_offs_dev,
                            plan.unpack_sizes_dev,
                            plan.unpack_blk_tidx_dev,
                            plan.unpack_blk_off_dev,
                            plan.recv_buf,
                        ),
                        {"BLOCK": plan.block_size, "num_warps": 4},
                        plan.device,
                    )
                elif all(
                    p.dtype == plan.comm_dtype and _is_flat_contig(p.data)
                    for p in plan.remote_params
                ):
                    remote_views = [_flat_storage_view(p.data) for p in plan.remote_params]
                    torch._foreach_copy_(remote_views, plan.recv_views)
                else:
                    for p, rv in zip(plan.remote_params, plan.recv_views):
                        if _is_flat_contig(p.data):
                            _flat_storage_view(p.data).copy_(rv)
                        else:
                            p.data.copy_(rv.view_as(p.data))
            if plan.shadow_views:
                if plan.shadow_can_triton and plan.shadow_blocks > 0:
                    assert (
                        plan.shadow_ptrs_dev is not None
                        and plan.shadow_offs_dev is not None
                        and plan.shadow_sizes_dev is not None
                        and plan.shadow_blk_tidx_dev is not None
                        and plan.shadow_blk_off_dev is not None
                    )
                    _fast_launch_dist_triton(
                        _bf16_scatter_shadow_kernel,
                        ("bf16_shadow_scatter", plan.device.index, int(plan.block_size), 4),
                        (plan.shadow_blocks,),
                        (
                            plan.shadow_ptrs_dev,
                            plan.shadow_offs_dev,
                            plan.shadow_sizes_dev,
                            plan.shadow_blk_tidx_dev,
                            plan.shadow_blk_off_dev,
                            plan.recv_buf,
                        ),
                        {"BLOCK": plan.block_size, "num_warps": 4},
                        plan.device,
                    )
                else:
                    dst_views = [_flat_storage_view(s) for s in plan.shadow_views]
                    torch._foreach_copy_(dst_views, plan.shadow_recv_views)
                for mod in plan.shadow_owner_modules:
                    mod.mark_bf16_shadows_valid()


class SplitPhaseShardingPlan(ShardingPlan):
    """Split-phase (`mlp` + `attn`) BF16 ZeRO-1 sharding plan with transient FP32 sync.

    Improvements over naive BF16 all_gather:
      - Derives `mlp`/`attn` partition identically across all ranks from the optimizer's
        routing predicate (never hardcoded to one preset; gracefully uses `phase="full"` for
        standalone `NorMuon`/`OKLS` optimizers).
      - Exposes persistent BF16 `send_buf` + offsets for zero-cost register-fused writeback
        inside `MuonOptimizer` and `OKLSOptimizer` apply kernels (`skip_pack=True`).
      - Uses a **transient** FP32 buffer for `sync_parameters(comm_dtype=torch.float32)`
        (e.g. inside `ShardedPowerModelEMA.swap_in()`), immediately freeing temporary FP32
        buffers on exit (saves `+1.73 GiB` steady VRAM vs permanently caching FP32 buffers!).
    """

    def __init__(
        self,
        base_plan: ShardingPlan,
        *,
        route_fn: Callable[[MatrixParamSpec], bool] | None = None,
        mlp_param_ids: set[int] | None = None,
        aux_conv_sharding: ShardingPlan | None = None,
        gmoe_expert_sharding: ShardingPlan | None = None,
        default_comm_dtype: torch.dtype = torch.bfloat16,
        all_gather_op: Callable[[torch.Tensor, torch.Tensor, Any, bool], Any] | None = None,
    ) -> None:
        super().__init__(
            rank=base_plan.rank,
            world_size=base_plan.world_size,
            specs_by_rank=base_plan.specs_by_rank,
            owner_of=dict(base_plan.owner_of),
            slice_of=dict(getattr(base_plan, "slice_of", {})),
        )
        self.default_comm_dtype: torch.dtype = default_comm_dtype
        self._all_gather_op = all_gather_op if all_gather_op is not None else base_plan._all_gather_op
        self._bf16_phase_plans: dict[str, _TypedPhasePlan | None] = {}
        self._sendbuf_offs_cache: dict[tuple[str, tuple[int, ...]], tuple[torch.Tensor, torch.Tensor, bool]] = {}

        if route_fn is not None:
            mlp_by_rank = [
                [s for s in specs if route_fn(s)] for specs in self.specs_by_rank
            ]
            attn_by_rank = [
                [s for s in specs if not route_fn(s)] for specs in self.specs_by_rank
            ]
        elif mlp_param_ids is not None:
            mlp_by_rank = [
                [s for s in specs if id(s.param) in mlp_param_ids] for specs in self.specs_by_rank
            ]
            attn_by_rank = [
                [s for s in specs if id(s.param) not in mlp_param_ids] for specs in self.specs_by_rank
            ]
        else:
            mlp_by_rank = [[] for _ in range(self.world_size)]
            attn_by_rank = [list(specs) for specs in self.specs_by_rank]

        has_mlp = any(bool(s) for s in mlp_by_rank)
        has_attn = any(bool(s) for s in attn_by_rank)
        self.has_split: bool = bool(has_mlp and has_attn)
        self._phase_specs: dict[str, list[list[MatrixParamSpec]]] = {
            "mlp": mlp_by_rank,
            "attn": attn_by_rank,
            "full": self.specs_by_rank,
        }
        self.aux_conv_sharding: ShardingPlan | None = None
        self.has_aux_conv: bool = False
        self.aux_conv_owner_of: dict[int, int] = {}
        self.aux_conv_all_param_ids: set[int] = set()
        self.aux_conv_owned_param_ids: set[int] = set()
        if (
            aux_conv_sharding is not None
            and int(aux_conv_sharding.world_size) == self.world_size
            and any(bool(s) for s in aux_conv_sharding.specs_by_rank)
        ):
            self.aux_conv_sharding = aux_conv_sharding
            self.has_aux_conv = True
            self._phase_specs["aux_conv"] = aux_conv_sharding.specs_by_rank
            self.aux_conv_owner_of = dict(aux_conv_sharding.owner_of)
            self.aux_conv_all_param_ids = set(self.aux_conv_owner_of.keys())
            self.aux_conv_owned_param_ids = {
                id(s.param) for s in aux_conv_sharding.owned_specs
            }

        eff_gmoe = (
            gmoe_expert_sharding
            if gmoe_expert_sharding is not None
            else base_plan.gmoe_expert_sharding
        )
        self.gmoe_expert_sharding: ShardingPlan | None = None
        self.has_gmoe_experts: bool = False
        self.gmoe_expert_owner_of: dict[int, int] = {}
        self.gmoe_expert_all_param_ids: set[int] = set()
        self.gmoe_expert_owned_param_ids: set[int] = set()
        if (
            eff_gmoe is not None
            and int(eff_gmoe.world_size) == self.world_size
            and any(bool(s) for s in eff_gmoe.specs_by_rank)
        ):
            self.gmoe_expert_sharding = eff_gmoe
            self.has_gmoe_experts = True
            self._phase_specs["gmoe_experts"] = eff_gmoe.specs_by_rank
            self.gmoe_expert_owner_of = dict(eff_gmoe.owner_of)
            self.gmoe_expert_all_param_ids = set(self.gmoe_expert_owner_of.keys())
            self.gmoe_expert_owned_param_ids = {
                id(s.param) for s in eff_gmoe.owned_specs
            }
            self.owner_of.update(self.gmoe_expert_owner_of)
            if getattr(eff_gmoe, "slice_of", None):
                self.slice_of.update(eff_gmoe.slice_of)

    @classmethod
    def from_optimizer(
        cls,
        base_plan: ShardingPlan,
        optimizer: Any,
        *,
        default_comm_dtype: torch.dtype = torch.bfloat16,
        all_gather_op: Callable[[torch.Tensor, torch.Tensor, Any, bool], Any] | None = None,
    ) -> "SplitPhaseShardingPlan":
        """Build a `SplitPhaseShardingPlan` using the exact routing of `optimizer.matrix_opt` & `aux_opt`."""
        mat_opt = getattr(optimizer, "matrix_opt", optimizer)
        route_fn = getattr(mat_opt, "route_fn", None)
        aux_opt = getattr(optimizer, "aux_opt", None)
        aux_conv_sharding = (
            getattr(aux_opt, "aux_conv_sharding", None)
            or getattr(aux_opt, "_aux_conv_sharding", None)
        )
        gmoe_expert_sharding = (
            getattr(aux_opt, "gmoe_expert_sharding", None)
            or getattr(aux_opt, "_gmoe_expert_sharding", None)
            or getattr(base_plan, "gmoe_expert_sharding", None)
        )
        return cls(
            base_plan,
            route_fn=route_fn if callable(route_fn) else None,
            aux_conv_sharding=aux_conv_sharding,
            gmoe_expert_sharding=gmoe_expert_sharding,
            default_comm_dtype=default_comm_dtype,
            all_gather_op=all_gather_op,
        )

    def _get_bf16_phase_plan(self, phase: str) -> _TypedPhasePlan | None:
        if phase not in self._phase_specs:
            raise ValueError(
                f"Unknown phase {phase!r}; expected one of {tuple(self._phase_specs.keys())}"
            )
        if phase not in self._bf16_phase_plans:
            self._bf16_phase_plans[phase] = _build_typed_phase_plan(
                self._phase_specs[phase],
                self.rank,
                self.world_size,
                torch.bfloat16,
                refresh_bf16_shadows=(phase == "gmoe_experts"),
            )
        return self._bf16_phase_plans[phase]

    def get_send_buf_and_offsets(
        self,
        phase: str,
        params: list[nn.Parameter],
        *,
        comm_dtype: torch.dtype = torch.bfloat16,
    ) -> tuple[torch.Tensor, torch.Tensor, bool] | None:
        """Return `(send_buf, offsets_i64_dev, all_covered)` for fused apply writeback."""
        if self.world_size <= 1 or comm_dtype != torch.bfloat16:
            return None
        eff_phase = (
            phase
            if (phase == "full" or (phase == "aux_conv" and self.has_aux_conv) or self.has_split)
            else "full"
        )
        p_key = (eff_phase, tuple(id(p) for p in params))
        cached = self._sendbuf_offs_cache.get(p_key)
        if cached is not None:
            return cached
        plan = self._get_bf16_phase_plan(eff_phase)
        if plan is None or plan.device.type != "cuda":
            return None
        offs: list[int] = []
        all_cov = bool(params)
        for p in params:
            off = plan.local_offsets.get(id(p))
            if off is None or p.dtype != torch.float32 or not _is_flat_contig(p):
                all_cov = False
                offs.append(0)
            else:
                offs.append(off)
        offs_dev = torch.tensor(offs, device=plan.device, dtype=torch.int64)
        res = (plan.send_buf, offs_dev, all_cov)
        self._sendbuf_offs_cache[p_key] = res
        return res

    def _run_collective(
        self,
        plan: _TypedPhasePlan,
        *,
        skip_pack: bool,
        group: dist.ProcessGroup | None,
        async_op: bool,
    ) -> Any:
        if not skip_pack and plan.local_params:
            if plan.pack_can_triton and plan.pack_blocks > 0:
                assert (
                    plan.pack_ptrs_dev is not None
                    and plan.pack_offs_dev is not None
                    and plan.pack_sizes_dev is not None
                    and plan.pack_blk_tidx_dev is not None
                    and plan.pack_blk_off_dev is not None
                )
                _fast_launch_dist_triton(
                    _bf16_pack_from_fp32_kernel,
                    ("bf16_pack", plan.device.index, int(plan.block_size), 4),
                    (plan.pack_blocks,),
                    (
                        plan.pack_ptrs_dev,
                        plan.pack_offs_dev,
                        plan.pack_sizes_dev,
                        plan.pack_blk_tidx_dev,
                        plan.pack_blk_off_dev,
                        plan.send_buf,
                    ),
                    {"BLOCK": plan.block_size, "num_warps": 4},
                    plan.device,
                )
            elif all(
                p.dtype == plan.comm_dtype and _is_flat_contig(p.data)
                for p in plan.local_params
            ):
                local_views = [_flat_storage_view(p.data) for p in plan.local_params]
                torch._foreach_copy_(plan.send_views, local_views)
            else:
                for sv, p in zip(plan.send_views, plan.local_params):
                    sv.copy_(_flat_storage_view(p.data))

        if self._all_gather_op is not None:
            return self._all_gather_op(plan.recv_buf, plan.send_buf, group, async_op)
        return dist.all_gather_into_tensor(
            plan.recv_buf, plan.send_buf, group=group, async_op=async_op
        )

    @torch.no_grad()
    def sync_phase_async(
        self,
        phase: str,
        *,
        skip_pack: bool = False,
        comm_dtype: torch.dtype | None = None,
        group: dist.ProcessGroup | None = None,
    ) -> PipelinedAsyncSyncHandle:
        """Launch non-blocking `all_gather_into_tensor` for one phase ('mlp', 'attn', or 'full')."""
        if self.world_size <= 1 or (self._all_gather_op is None and not dist.is_initialized()):
            return PipelinedAsyncSyncHandle([])
        eff_dtype = self.default_comm_dtype if comm_dtype is None else comm_dtype
        if eff_dtype == torch.bfloat16:
            plan = self._get_bf16_phase_plan(phase)
            if plan is None:
                return PipelinedAsyncSyncHandle([])
            work = self._run_collective(plan, skip_pack=skip_pack, group=group, async_op=True)
            return PipelinedAsyncSyncHandle([(work, plan)])

        # Transient non-BF16 (e.g. FP32) buffer — freed as soon as handle.wait() finishes!
        plan = _build_typed_phase_plan(
            self._phase_specs[phase], self.rank, self.world_size, eff_dtype
        )
        if plan is None:
            return PipelinedAsyncSyncHandle([])
        work = self._run_collective(plan, skip_pack=False, group=group, async_op=True)
        return PipelinedAsyncSyncHandle([(work, plan)])

    @torch.no_grad()
    def sync_parameters_async(
        self,
        group: dist.ProcessGroup | None = None,
        comm_dtype: torch.dtype | None = None,
        *,
        skip_pack: bool = False,
    ) -> PipelinedAsyncSyncHandle:
        eff_dtype = self.default_comm_dtype if comm_dtype is None else comm_dtype
        if self.world_size <= 1 or (self._all_gather_op is None and not dist.is_initialized()):
            return PipelinedAsyncSyncHandle([])
        if self.has_split and eff_dtype == torch.bfloat16:
            h1 = self.sync_phase_async("mlp", skip_pack=skip_pack, comm_dtype=eff_dtype, group=group)
            h2 = self.sync_phase_async("attn", skip_pack=skip_pack, comm_dtype=eff_dtype, group=group)
            return PipelinedAsyncSyncHandle(h1._pending + h2._pending)
        return self.sync_phase_async("full", skip_pack=skip_pack, comm_dtype=eff_dtype, group=group)

    @torch.no_grad()
    def sync_parameters(
        self,
        group: dist.ProcessGroup | None = None,
        comm_dtype: torch.dtype | None = None,
    ) -> None:
        """Synchronize all sharded params; uses transient sequential FP32 buffers for FP32 sync."""
        eff_dtype = torch.float32 if comm_dtype is None else comm_dtype
        if self.world_size <= 1 or (self._all_gather_op is None and not dist.is_initialized()):
            return
        if eff_dtype == torch.float32:
            # Transient sequential FP32 phases keep peak temporary VRAM bounded and retain 0 B!
            phases: list[str] = ["mlp", "attn"] if self.has_split else ["full"]
            if self.has_aux_conv:
                phases.append("aux_conv")
            if self.has_gmoe_experts:
                phases.append("gmoe_experts")
            for ph in phases:
                h = self.sync_phase_async(ph, skip_pack=False, comm_dtype=torch.float32, group=group)
                h.wait()
                del h
            return
        self.sync_parameters_async(group=group, comm_dtype=eff_dtype).wait()
        if self.has_aux_conv:
            self.sync_phase_async("aux_conv", skip_pack=False, comm_dtype=eff_dtype, group=group).wait()
        if self.has_gmoe_experts:
            self.sync_phase_async("gmoe_experts", skip_pack=False, comm_dtype=eff_dtype, group=group).wait()


class MockCollectiveAllGather:
    """Thread-safe multi-rank `all_gather_into_tensor` simulator for 1-GPU ZeRO-1 verification."""

    def __init__(self, world_size: int) -> None:
        self.world_size = int(world_size)
        self._lock = threading.Lock()
        self._rank_seq: list[int] = [0] * self.world_size
        self._pending: dict[int, list[tuple[int, torch.Tensor, torch.Tensor, Any]]] = {}
        self._done_events: dict[int, threading.Event] = {}
        self._done_cuda_events: dict[int, Any] = {}
        self.call_count: int = 0
        self.total_send_bytes: int = 0

    def _complete_if_ready_locked(self, seq: int) -> None:
        entries = self._pending.get(seq)
        if entries is None or len(entries) < self.world_size:
            return
        entries_sorted = sorted(entries, key=lambda x: x[0])
        chunk = int(entries_sorted[0][2].numel())
        for _, rb, sb, _ in entries_sorted:
            if sb.numel() != chunk or rb.numel() != self.world_size * chunk:
                raise ValueError(
                    f"MockCollectiveAllGather shape mismatch: send={sb.numel()} recv={rb.numel()}"
                )
        dev = entries_sorted[0][2].device
        if dev.type == "cuda":
            cur_stream = torch.cuda.current_stream(device=dev)
            for _, _, _, ev in entries_sorted:
                if ev is not None:
                    cur_stream.wait_event(ev)
        for _, r_buf, _, _ in entries_sorted:
            for r_src, _, s_buf, _ in entries_sorted:
                r_buf[r_src * chunk : (r_src + 1) * chunk].copy_(s_buf)
        if dev.type == "cuda":
            done_ev = torch.cuda.Event()
            done_ev.record(torch.cuda.current_stream(device=dev))
            self._done_cuda_events[seq] = done_ev
        self.call_count += 1
        self.total_send_bytes += self.world_size * chunk * entries_sorted[0][2].element_size()
        del self._pending[seq]
        ev_t = self._done_events.setdefault(seq, threading.Event())
        ev_t.set()

    def make_rank_op(self, rank: int) -> Callable[[torch.Tensor, torch.Tensor, Any, bool], Any]:
        def _op(recv_buf: torch.Tensor, send_buf: torch.Tensor, _group: Any, _async_op: bool) -> Any:
            src_ev = None
            if send_buf.is_cuda:
                src_ev = torch.cuda.Event()
                src_ev.record(torch.cuda.current_stream(device=send_buf.device))
            with self._lock:
                seq = self._rank_seq[rank]
                self._rank_seq[rank] += 1
                self._done_events.setdefault(seq, threading.Event())
                self._pending.setdefault(seq, []).append((rank, recv_buf, send_buf, src_ev))
                self._complete_if_ready_locked(seq)
                done_thr_ev = self._done_events[seq]

            class _Work:
                def __init__(
                    self,
                    outer: MockCollectiveAllGather,
                    s: int,
                    thr_ev: threading.Event,
                    dev: torch.device,
                ) -> None:
                    self._outer = outer
                    self._seq = s
                    self._thr_ev = thr_ev
                    self._dev = dev

                def wait(self) -> None:
                    if not self._thr_ev.wait(timeout=30.0):
                        raise TimeoutError(
                            f"MockCollectiveAllGather seq={self._seq} timed out waiting for all ranks"
                        )
                    if self._dev.type == "cuda":
                        c_ev = self._outer._done_cuda_events.get(self._seq)
                        if c_ev is not None:
                            torch.cuda.current_stream(device=self._dev).wait_event(c_ev)

            work = _Work(self, seq, done_thr_ev, recv_buf.device)
            if not _async_op:
                work.wait()
            return work

        return _op


def _is_hybrid_normuon_bucket(spec: MatrixParamSpec) -> bool:
    """Match `optimizers._is_normuon_matrix_spec` so hybrid OKLS+NorMuon buckets shard independently."""
    name = spec.name.lower()
    tokens = (
        ".mlp.",
        ".ffn.",
        ".feed_forward.",
        ".moe.",
        ".gmoe.",
        ".w1.",
        ".w2.",
        ".w3.",
        ".fc1.",
        ".fc2.",
        ".gate_proj.",
        ".up_proj.",
        ".down_proj.",
        ".bridges.",
        ".bridge.",
        ".w_bu.",
        ".w_td.",
        ".bu_proj.",
        ".td_proj.",
        ".act_proj.",
        ".scatter_proj.",
    )
    if any(tok in name for tok in tokens):
        return True
    suffixes = (
        "w1.weight",
        "w2.weight",
        "w3.weight",
        "fc1.weight",
        "fc2.weight",
        "gate_proj.weight",
        "up_proj.weight",
        "down_proj.weight",
        "w_bu.weight",
        "w_td.weight",
        "bu_proj.weight",
        "td_proj.weight",
        "act_proj.weight",
        "scatter_proj.weight",
    )
    return name.endswith(suffixes)


def build_sharding_plan(
    matrix_specs: list[MatrixParamSpec],
    rank: int,
    world_size: int,
    *,
    cost_mode: str = "eigh",
    _allow_bucket_split: bool = True,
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
    elif (
        _allow_bucket_split
        and world_size > 1
        and any(_is_hybrid_normuon_bucket(s) for s in matrix_specs)
        and any(not _is_hybrid_normuon_bucket(s) for s in matrix_specs)
    ):
        # Hybrid-layer models (e.g., dense early blocks + GMoE deep blocks) have non-uniform MLP
        # shapes across layers. Sharding OKLS (attn/mixer) and NorMuon (MLP/bridge) buckets
        # independently guarantees 100% uniform OKLS ownership per rank (preventing both
        # 0-OKLS collective deadlocks on H2 and staggered-refresh bwd+ar stalls on H4!).
        attn_specs = [s for s in matrix_specs if not _is_hybrid_normuon_bucket(s)]
        mlp_specs = [s for s in matrix_specs if _is_hybrid_normuon_bucket(s)]
        if len(attn_specs) >= world_size and len(mlp_specs) >= world_size:
            attn_plan = build_sharding_plan(
                attn_specs, rank=rank, world_size=world_size, cost_mode=cost_mode, _allow_bucket_split=False
            )
            mlp_plan = build_sharding_plan(
                mlp_specs, rank=rank, world_size=world_size, cost_mode="muon", _allow_bucket_split=False
            )
            for r in range(world_size):
                for spec in attn_plan.specs_by_rank[r]:
                    specs_by_rank[r].append(spec)
                    owner_of[id(spec.param)] = r
                for spec in mlp_plan.specs_by_rank[r]:
                    specs_by_rank[r].append(spec)
                    owner_of[id(spec.param)] = r
            return ShardingPlan(
                rank=rank,
                world_size=world_size,
                specs_by_rank=specs_by_rank,
                owner_of=owner_of,
            )
        # Fallback to unified LPT if either bucket has fewer specs than world_size.
        return build_sharding_plan(
            matrix_specs, rank=rank, world_size=world_size, cost_mode=cost_mode, _allow_bucket_split=False
        )
    else:
        # Greedy LPT balancing by approximate eigh/NS cost (m^3 + n^3 using flattened 2D shape
        # so 4D/5D conv weights balance accurately), breaking ties by numel, followed by
        # cubic-guarded L2 local swap refinement.
        def _eff_2d_shape(s: MatrixParamSpec) -> tuple[int, int]:
            m = int(s.param.shape[0])
            n = int(s.numel // max(1, m)) if s.param.ndim > 2 else int(s.shape[1])
            return (m, n)

        def _cubic_cost(s: MatrixParamSpec) -> float:
            m, n = _eff_2d_shape(s)
            if cost_mode == "muon":
                r, c = (m, n) if m <= n else (n, m)
                return float(r * r * (r + 2 * c))
            return float(m**3 + n**3)

        def _quad_cost(s: MatrixParamSpec) -> float:
            m, n = _eff_2d_shape(s)
            if cost_mode == "muon":
                r = m if m <= n else n
                return float(r * r)
            return float(m**2 + n**2)

        c_loads = [0.0 for _ in range(world_size)]
        n_loads = [0 for _ in range(world_size)]
        ordered = sorted(
            matrix_specs,
            key=lambda s: (_cubic_cost(s), s.numel),
            reverse=True,
        )
        for spec in ordered:
            r = min(
                range(world_size),
                key=lambda i: (c_loads[i], n_loads[i], len(specs_by_rank[i]), i),
            )
            specs_by_rank[r].append(spec)
            c_loads[r] += _cubic_cost(spec)
            n_loads[r] += spec.numel

        if world_size > 1 and len(matrix_specs) >= world_size:
            tot_c = sum(_cubic_cost(s) for s in matrix_specs)
            tot_q = sum(_quad_cost(s) for s in matrix_specs)
            tot_n = sum(float(s.numel) for s in matrix_specs)
            avg_c = max(tot_c / world_size, 1.0)
            avg_q = max(tot_q / world_size, 1.0)
            avg_n = max(tot_n / world_size, 1.0)

            def _bin_loads(bins: list[list[MatrixParamSpec]]) -> tuple[list[float], list[float], list[float]]:
                cl = [sum(_cubic_cost(s) for s in b) for b in bins]
                ql = [sum(_quad_cost(s) for s in b) for b in bins]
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


def build_gmoe_expert_sharding_plan(
    expert_specs: list[MatrixParamSpec],
    rank: int,
    world_size: int,
    *,
    all_gather_op: Callable[[torch.Tensor, torch.Tensor, Any, bool], Any] | None = None,
    slice_mode: str = "auto",
) -> ShardingPlan:
    """FP32 ZeRO-1 sharding for GMoE routed expert banks (`experts.{w1,w2}`).

    Modes (`slice_mode`):
      - ``"auto"`` (default):
          1. When whole-tensor layer sharding is already 100% uniform (`len(layers) >= world_size`
             and `len(layers) % world_size == 0` with equal per-layer numel, e.g. 8L/8GPU or 4L/4GPU),
             uses exact layer-contiguous whole-tensor ownership.
          2. Otherwise, when `world_size > 1` and every expert tensor has `shape[0] % world_size == 0`
             (e.g. hybrid **H2-K4** `[5,7]` and **H4-K4** `[4,5,6,7]` with `E=256` on 8 GPUs!),
             partitions every expert tensor along Dim 0 into exact contiguous `[e0:e1]` slices (`32`
             experts/rank -> exact **1.000x** balance, **-62.5%** AG bytes on H2-K4 / **-25%** on
             H4-K4, **2.67x/1.33x** faster expert AdamW & smaller rank-0 EMA/AdamW VRAM!).
          3. Fallback: greedy LPT by `numel`.
      - ``"dim0"``: Force contiguous Dim-0 expert-slice sharding whenever `shape[0] % world_size == 0`.
      - ``"whole"``: Force whole-tensor sharding (layer-contiguous or greedy LPT).
    """
    specs_by_rank: list[list[MatrixParamSpec]] = [[] for _ in range(world_size)]
    owner_of: dict[int, int] = {}
    slice_of: dict[int, tuple[int, int]] = {}
    if not expert_specs:
        return ShardingPlan(
            rank=rank,
            world_size=world_size,
            specs_by_rank=specs_by_rank,
            owner_of=owner_of,
            _all_gather_op=all_gather_op,
        )

    ordered = sorted(expert_specs, key=lambda s: (int(s.layer_idx), str(s.role), str(s.name)))
    parent_params = [s.param for s in ordered]
    layers = sorted({int(s.layer_idx) for s in ordered})
    by_layer: dict[int, list[MatrixParamSpec]] = {l: [] for l in layers}
    for s in ordered:
        by_layer[int(s.layer_idx)].append(s)

    layer_numels = {sum(s.numel for s in by_layer[l]) for l in layers}
    whole_uniform = bool(
        len(layers) >= world_size and (len(layers) % world_size) == 0 and len(layer_numels) == 1
    )
    can_dim0_slice = bool(
        world_size > 1
        and all(
            s.param.ndim >= 2
            and int(s.param.shape[0]) >= world_size
            and (int(s.param.shape[0]) % world_size) == 0
            for s in ordered
        )
    )
    mode = str(slice_mode).lower().strip()
    use_dim0_slice = bool(
        can_dim0_slice
        and ((mode == "dim0") or (mode == "auto" and not whole_uniform))
    )

    if use_dim0_slice:
        _copy_attrs = (
            "_gmoe_layer_idx",
            "_lr_scale",
            "_weight_decay",
            "_no_weight_decay",
            "_eps",
            "_cautious",
            "_cautious_wd",
        )
        for spec in ordered:
            parent = spec.param
            e_tot = int(parent.shape[0])
            chunk_e = e_tot // world_size
            for r in range(world_size):
                e0 = r * chunk_e
                e1 = (r + 1) * chunk_e
                slice_p = nn.Parameter(parent.data[e0:e1], requires_grad=bool(parent.requires_grad))
                slice_p._gmoe_parent_param = parent  # type: ignore[attr-defined]
                slice_p._gmoe_slice_range = (e0, e1)  # type: ignore[attr-defined]
                slice_p._gmoe_expert_param = True  # type: ignore[attr-defined]
                for attr in _copy_attrs:
                    val = getattr(parent, attr, None)
                    if val is not None:
                        setattr(slice_p, attr, val)
                s_spec = MatrixParamSpec(
                    name=f"{spec.name}[{e0}:{e1}]",
                    param=slice_p,
                    layer_idx=spec.layer_idx,
                    role=spec.role,
                )
                specs_by_rank[r].append(s_spec)
                owner_of[id(slice_p)] = r
            slice_of[id(parent)] = (rank * chunk_e, (rank + 1) * chunk_e)

        return ShardingPlan(
            rank=rank,
            world_size=world_size,
            specs_by_rank=specs_by_rank,
            owner_of=owner_of,
            _all_gather_op=all_gather_op,
            slice_of=slice_of,
            is_dim0_sliced=True,
            parent_params=parent_params,
        )

    if whole_uniform:
        layers_per_rank = len(layers) // world_size
        for r in range(world_size):
            for l in layers[r * layers_per_rank : (r + 1) * layers_per_rank]:
                for spec in by_layer[l]:
                    specs_by_rank[r].append(spec)
                    owner_of[id(spec.param)] = r
    else:
        n_loads = [0 for _ in range(world_size)]
        lpt = sorted(
            ordered,
            key=lambda s: (-int(s.numel), int(s.layer_idx), str(s.role), str(s.name)),
        )
        for spec in lpt:
            r = min(
                range(world_size),
                key=lambda i: (n_loads[i], len(specs_by_rank[i]), i),
            )
            specs_by_rank[r].append(spec)
            n_loads[r] += int(spec.numel)
            owner_of[id(spec.param)] = r

    return ShardingPlan(
        rank=rank,
        world_size=world_size,
        specs_by_rank=specs_by_rank,
        owner_of=owner_of,
        _all_gather_op=all_gather_op,
        is_dim0_sliced=False,
        parent_params=parent_params,
    )


def register_gmoe_expert_sharding(
    base_plan: ShardingPlan,
    expert_plan: ShardingPlan,
) -> None:
    """Register FP32 GMoE expert ownership (whole-tensor or Dim-0 slice) into `base_plan`.

    Merges `expert_plan.owner_of` & `expert_plan.slice_of` into `base_plan` so `ShardedPowerModelEMA`
    automatically shards GMoE expert EMA & SWA shadows identically to optimizer ownership, and attaches
    `base_plan.gmoe_expert_sharding` for FP32 `swap_in()` and `SplitPhaseShardingPlan` phase registration.
    """
    if int(base_plan.world_size) != int(expert_plan.world_size):
        raise ValueError(
            f"register_gmoe_expert_sharding world_size mismatch: "
            f"base={base_plan.world_size} vs expert={expert_plan.world_size}"
        )
    base_plan.gmoe_expert_sharding = expert_plan
    base_plan.owner_of.update(expert_plan.owner_of)
    if expert_plan.slice_of:
        base_plan.slice_of.update(expert_plan.slice_of)
    if isinstance(base_plan, SplitPhaseShardingPlan) and any(bool(s) for s in expert_plan.specs_by_rank):
        base_plan.has_gmoe_experts = True
        base_plan._phase_specs["gmoe_experts"] = expert_plan.specs_by_rank
        base_plan.gmoe_expert_owner_of = dict(expert_plan.owner_of)
        base_plan.gmoe_expert_all_param_ids = set(base_plan.gmoe_expert_owner_of.keys())
        base_plan.gmoe_expert_owned_param_ids = {
            id(s.param) for s in expert_plan.owned_specs
        }
        base_plan._bf16_phase_plans.pop("gmoe_experts", None)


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
