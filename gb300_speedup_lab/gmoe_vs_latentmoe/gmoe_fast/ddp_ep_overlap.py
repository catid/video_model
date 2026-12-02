"""Pillar 5: 8x B300 DDP + ZeRO-1 Sharded-Expert + Group-Parallel (G=4 x DP2) Async Comm Overlap (walnut-ready).

Exploits GMoE's independent G groups (arXiv:2611.36205 §3.3) & #1197/#1199 roofline findings:
1. **Single-Collective Packed ``last_counts`` ``all_reduce`` (``PackedCountsAllReducer``):**
   Packs all ``L`` layers' ``[G, N']`` counts (plus optional ``frame_counts`` & ``eligible_counts`` for A1)
   into ONE deterministic static-layout ``[L, G, N']`` contiguous tensor (zero-filling absent local counts
   so ranks never mismatch slice layouts or replay stale buffers, and clearing ``_pending_*`` on unpack!).
2. **Group-Parallel (``G=4 x DP2`` on 8x B300, ``9.3x`` less activation comm than EP8 per #1197!):**
   ``GroupParallelGMoEDispatcher`` exploits GMoE's G strictly independent groups: exchanges fixed-shape
   ``[T/GP, G, d_sub] <-> [T, G/GP, d_sub]`` via deterministic static-shape ``all_to_all`` (ZERO token-routing
   imbalance skew, 18 MiB/layer text / 24 MiB/layer video vs 168 / 336 MiB for EP8, 100% CUDAGraph-safe!),
   with exact autograd backward ``all_to_all`` on both real ``dist.ProcessGroup`` and ``SimulatedProcessGroup``.
3. **Async BF16 ZeRO-1 Sharded-Expert Comm Overlap (``AsyncExpertCommOverlap``):**
   - Registers backward post-accumulate hooks issuing async BF16 ``reduce_scatter_tensor`` in a strictly
     deterministic cross-rank bucket order (never cross-wiring reversed branches or deadlocking on unused
     branches!) on a dedicated ``comm_stream`` overlapped with adjacent-layer backward compute, supporting
     both even and uneven expert counts ``E`` across ``world_size``!
   - Local rank updates ONLY its ``1/W`` expert shard via ``FusedShardedExpertAdamW`` (cutting AdamW floor
     5.059 -> 0.632 ms/rank and -9.42 GiB/rank on 8x B300!).
   - **CRITICAL SAFETY (#1197 `expert_normuon.py:1868` hazard avoided):** NEVER copies BF16 gathered slices
     back over FP32 owner masters! Gathered BF16 weights live in a dedicated ``_gmoe_bf16_shadow`` tensor
     while FP32 owner masters remain untouched in full FP32!
   - Prefetches layer ``l+1`` BF16 weights via async ``all_gather_into_tensor`` on ``comm_stream`` overlapped
     with layer ``l`` forward compute!
4. **Deterministic Multi-Rank Simulator & ``gloo``/``nccl`` ProcessGroup Harness + Exact 8x B300 NVLink 5 Model:**
   Verifies bit-exact parity of PackedCounts, Group-Parallel, and ZeRO-1 sharded training against single-GPU
   global-batch training without requiring 8 physical GPUs, plus projects exact 8x B300 walnut step times
   under ``NCCL_NVLS_ENABLE=0`` (617-673 GB/s effective bus bandwidth).
"""
from __future__ import annotations

import contextlib
import inspect
import math
import threading
import weakref
from dataclasses import dataclass
from typing import Any, Callable, Sequence

import torch
import torch.distributed as dist
import torch.nn as nn

from .fused_expert_opt import FusedShardedExpertAdamW, _wait_work_handle, expert_shard_range


def _has_valid_cuda_ordinal(dev: torch.device | None) -> bool:
    if dev is None or dev.type != "cuda" or not torch.cuda.is_available():
        return False
    idx = 0 if dev.index is None else int(dev.index)
    return 0 <= idx < int(torch.cuda.device_count())


def _cuda_device_ctx(dev: torch.device | None):
    if _has_valid_cuda_ordinal(dev):
        return torch.cuda.device(dev)
    return contextlib.nullcontext()


def _is_capturing(dev: torch.device | None) -> bool:
    if not _has_valid_cuda_ordinal(dev):
        return False
    with torch.cuda.device(dev):
        return bool(torch.cuda.is_current_stream_capturing())


def _cdiv(a: int, b: int) -> int:
    return (a + b - 1) // b


def _is_custom_pg(pg: Any) -> bool:
    """Return True iff ``pg`` is a Python simulator/mock PG rather than a C++ ``dist.ProcessGroup`` (#1545)."""
    if pg is None:
        return False
    if dist.is_available() and isinstance(pg, dist.ProcessGroup):
        return False
    return True


def _has_collective_pg(pg: Any) -> bool:
    if _is_custom_pg(pg):
        return True
    return bool(dist.is_available() and dist.is_initialized())


def _require_collective_pg(pg: Any, caller: str) -> None:
    if not _has_collective_pg(pg):
        raise RuntimeError(
            f"{caller} requires an initialized torch.distributed process group or explicit process_group."
        )


# =============================================================================
# 1. Single-Collective Packed last_counts all_reduce (12 Collectives -> 1!)
# =============================================================================


_PENDING_ATTR_FOR_LAST: dict[str, str] = {
    "last_counts": "_pending_counts",
    "last_frame_counts": "_pending_frame_counts",
    "last_eligible_counts": "_pending_eligible_counts",
    "last_fg_frame_counts": "_pending_fg_frame_counts",
}


def _infer_layer_count_shape(m: nn.Module, attr: str) -> tuple[int, ...] | None:
    """Infer deterministic rank-invariant shape for ``(m, attr)`` 100% statically from module attributes (#1635 #5a)."""
    if attr == "last_counts":
        if hasattr(m, "groups") and getattr(m, "n_total", None) is not None:
            return (int(m.groups), int(m.n_total))
        rb = getattr(m, "route_bias", None)
        if isinstance(rb, torch.Tensor):
            return tuple(int(d) for d in rb.shape)
        if hasattr(m, "groups"):
            n_exp = getattr(m, "n", getattr(m, "n_real", None))
            if n_exp is not None:
                return (int(m.groups), int(n_exp))
        if getattr(m, "num_experts", None) is not None:
            return (int(m.num_experts),)
        return None

    if attr in ("last_frame_counts", "last_fg_frame_counts"):
        if getattr(m, "frame_subset_m", None) is None:
            return None
        if hasattr(m, "groups"):
            n_real = getattr(m, "n_real", getattr(m, "n", None))
            if n_real is not None:
                return (int(m.groups), int(n_real))
            frb = getattr(m, "frame_route_bias", None)
            if isinstance(frb, torch.Tensor):
                return tuple(int(d) for d in frb.shape)
        if getattr(m, "num_experts", None) is not None:
            return (int(m.num_experts),)
        return None

    if attr == "last_eligible_counts":
        if getattr(m, "frame_subset_m", None) is None:
            return None
        if hasattr(m, "groups"):
            n_tot = getattr(m, "n_total", getattr(m, "n", getattr(m, "n_real", None)))
            if n_tot is not None:
                return (int(m.groups), int(n_tot))
            rb = getattr(m, "route_bias", None)
            if isinstance(rb, torch.Tensor):
                return tuple(int(d) for d in rb.shape)
        if getattr(m, "num_experts", None) is not None:
            return (int(m.num_experts),)
        return None

    return None


def _infer_module_device(moe_layers: Sequence[nn.Module], names: Sequence[str]) -> torch.device | None:
    for m in moe_layers:
        for attr in names:
            pend_attr = _PENDING_ATTR_FOR_LAST.get(attr)
            if pend_attr is not None and "_pending_counts" in m.__dict__:
                tp = m.__dict__.get(pend_attr)
                if isinstance(tp, torch.Tensor):
                    return tp.device
            t = getattr(m, attr, None)
            if isinstance(t, torch.Tensor):
                return t.device
        rb = getattr(m, "route_bias", None)
        if isinstance(rb, torch.Tensor):
            return rb.device
        seen_sub: set[int] = set()
        stack: list[Any] = [m]
        while stack:
            cur = stack.pop()
            if not isinstance(cur, nn.Module) or id(cur) in seen_sub:
                continue
            seen_sub.add(id(cur))
            for d_attr in ("_parameters", "_buffers"):
                d_obj = getattr(cur, d_attr, None)
                if isinstance(d_obj, dict):
                    for t_cand in d_obj.values():
                        if isinstance(t_cand, torch.Tensor):
                            return t_cand.device
            mods_d = getattr(cur, "_modules", None)
            if isinstance(mods_d, dict):
                for ch in mods_d.values():
                    if ch is not None:
                        stack.append(ch)
    return None


class PackedCountsAllReducer:
    """Packs all ``L`` MoE layers' routing counts into ONE contiguous buffer for a single async ``all_reduce``.

    Supports both Stage-1 T128 (``last_counts`` only -> 98 KiB) and Stage-2 Video A1 (``last_counts`` +
    ``last_frame_counts`` + ``last_eligible_counts`` -> 172 KiB), completely hiding the single ~15 us
    collective behind backward!
    """

    def __init__(
        self,
        moe_layers: Sequence[nn.Module],
        process_group: Any = None,
        *,
        include_fs_counts: bool = False,
        world_size: int | None = None,
    ):
        if world_size is not None and int(world_size) <= 0:
            raise ValueError(f"Invalid world_size={world_size}")
        self.moe_layers = list(moe_layers)
        self.pg = process_group
        self.include_fs_counts = bool(include_fs_counts)
        self.world_size: int | None = None if world_size is None else int(world_size)
        self._packed_buf: torch.Tensor | None = None
        self._slices: list[tuple[int, str, int, int, tuple[int, ...], bool, Any]] = []
        self._work: Any = None
        self._accum_global: dict[tuple[int, str], torch.Tensor] = {}
        self._unreduced_intervening: dict[tuple[int, str], torch.Tensor] = {}
        self._last_unpacked_global: dict[tuple[int, str], tuple[weakref.ReferenceType[torch.Tensor], torch.Tensor]] = {}
        if self.moe_layers:
            init_names = (
                ("last_counts", "last_frame_counts", "last_fg_frame_counts", "last_eligible_counts")
                if self.include_fs_counts
                else ("last_counts",)
            )
            init_off = 0
            for m in self.moe_layers:
                for attr in init_names:
                    shp = _infer_layer_count_shape(m, attr)
                    if shp is not None:
                        init_off += max(0, int(math.prod(shp)))
            if init_off > 0:
                init_dev = _infer_module_device(self.moe_layers, init_names) or torch.device("cpu")
                self._packed_buf = torch.zeros((init_off,), device=init_dev, dtype=torch.int64)

    @staticmethod
    def _non_pending_unchanged(cur_last: Any, orig_meta: Any) -> bool:
        if orig_meta is None:
            return cur_last is None
        orig_ref, launched_ver, launched_snap = orig_meta
        orig_obj = orig_ref() if orig_ref is not None else None
        if cur_last is not orig_obj or not isinstance(cur_last, torch.Tensor):
            return False
        if launched_ver is not None and not cur_last.is_inference():
            # #1901 [P1-5c]: Treat ANY _version increment as dirty even if an intervening microbatch wrote
            # numerically equal counts in-place!
            return int(cur_last._version) == launched_ver
        if isinstance(launched_snap, torch.Tensor) and tuple(cur_last.shape) == tuple(launched_snap.shape):
            return bool(torch.equal(cur_last.detach().to(dtype=torch.int64), launched_snap.to(device=cur_last.device)))
        return False

    @staticmethod
    def _write_attr_inplace_or_set(m: nn.Module, attr: str, val: torch.Tensor, shp: tuple[int, ...]) -> None:
        orig = getattr(m, attr, None)
        if (
            isinstance(orig, torch.Tensor)
            and not orig.is_inference()
            and tuple(orig.shape) == shp
            and orig.dtype == torch.int64
            and orig.device == val.device
            and orig.is_contiguous()
        ):
            orig.copy_(val)
        else:
            setattr(m, attr, val.clone())

    def _drain_inflight_before_relaunch(self) -> None:
        """If an earlier async packed-count collective is still in flight, complete it before overwriting ``_packed_buf``!"""
        if self._work is not None:
            _wait_work_handle(self._work)
            self._work = None
        if self._packed_buf is None or not self._slices:
            self._slices = []
            return
        slices = self._slices
        self._slices = []
        for li, attr, s0, s1, shp, uses_pending, orig_meta in slices:
            m = self.moe_layers[li]
            val = self._packed_buf[s0:s1].view(shp).clone()
            if uses_pending:
                prev_acc = self._accum_global.get((li, attr))
                self._accum_global[(li, attr)] = (
                    val if prev_acc is None else (prev_acc.to(device=val.device, dtype=val.dtype) + val)
                )
            else:
                # #1813 #5d (:229): Verify BOTH identity AND version/contents so in-place reused _gmoe_counts_buf
                # updated by a subsequent forward is NEVER clobbered by the earlier collective!
                cur_last = getattr(m, attr, None)
                if self._non_pending_unchanged(cur_last, orig_meta):
                    self._write_attr_inplace_or_set(m, attr, val, shp)

    def launch_async(self, *, attr_names: Sequence[str] | None = None) -> torch.Tensor | None:
        """Pack current layer counts (zero-filling ``None`` slots) and launch ONE non-blocking ``all_reduce(SUM)``."""
        # #1716 #5 (:180): Never clobber an outstanding collective handle or _packed_buf in flight!
        if self._work is not None or self._slices:
            self._drain_inflight_before_relaunch()
        if not self.moe_layers:
            return None
        if self.world_size is not None and self.world_size > 1:
            _require_collective_pg(self.pg, "PackedCountsAllReducer")

        # #1716 #5 (:187): Include last_fg_frame_counts alongside last_counts, last_frame_counts, & last_eligible_counts!
        names = tuple(attr_names) if attr_names is not None else (
            ("last_counts", "last_frame_counts", "last_fg_frame_counts", "last_eligible_counts")
            if self.include_fs_counts
            else ("last_counts",)
        )
        dev = _infer_module_device(self.moe_layers, names)
        entries: list[tuple[torch.Tensor | None, int, str, int, int, tuple[int, ...], bool, str | None, Any]] = []
        offset = 0
        for li, m in enumerate(self.moe_layers):
            uses_pending = "_pending_counts" in m.__dict__
            for attr in names:
                shp = _infer_layer_count_shape(m, attr)
                if shp is None:
                    continue
                n_el = int(math.prod(shp))
                if n_el <= 0:
                    continue
                pend_attr = _PENDING_ATTR_FOR_LAST.get(attr)
                use_pend_slot = bool(uses_pending and pend_attr is not None and hasattr(m, pend_attr))
                if use_pend_slot and pend_attr is not None:
                    t_cur = m.__dict__.get(pend_attr)
                    prev_unp = self._last_unpacked_global.pop((li, attr), None)
                    stashed_loc = self._unreduced_intervening.pop((li, attr), None)
                    t: torch.Tensor | None = None
                    if isinstance(t_cur, torch.Tensor):
                        if prev_unp is not None and t_cur is prev_unp[0]():
                            # t_cur still holds (or added in-place onto) the previous already-reduced global sum!
                            prev_glob = prev_unp[1].to(device=t_cur.device, dtype=torch.int64)
                            prev_acc = self._accum_global.get((li, attr))
                            self._accum_global[(li, attr)] = (
                                prev_glob if prev_acc is None else (prev_acc.to(device=prev_glob.device, dtype=torch.int64) + prev_glob)
                            )
                            t = t_cur.detach().to(dtype=torch.int64) - prev_glob
                        else:
                            t = t_cur.detach().to(dtype=torch.int64)
                    if isinstance(stashed_loc, torch.Tensor):
                        t = (
                            stashed_loc.to(dtype=torch.int64)
                            if t is None
                            else (t + stashed_loc.to(device=t.device, dtype=torch.int64))
                        )
                    orig_meta = None
                else:
                    t = getattr(m, attr, None)
                    if isinstance(t, torch.Tensor):
                        orig_meta = (
                            weakref.ref(t),
                            None if t.is_inference() else int(t._version),
                            t.detach().to(dtype=torch.int64).clone(),
                        )
                    else:
                        orig_meta = None
                if isinstance(t, torch.Tensor):
                    if tuple(int(d) for d in t.shape) != shp:
                        raise ValueError(
                            f"PackedCountsAllReducer shape mismatch on layer {li}.{attr}: "
                            f"expected {shp}, got {tuple(t.shape)}"
                        )
                    flat: torch.Tensor | None = t.detach().to(dtype=torch.int64).reshape(n_el)
                    if dev is None:
                        dev = flat.device
                else:
                    flat = None
                entries.append((flat, li, attr, offset, offset + n_el, shp, use_pend_slot, pend_attr, orig_meta))
                offset += n_el

        # #1813 #5d (:341, 349): If an earlier drained collective accumulated global counts for attributes NOT in
        # the current attr_names (e.g. _pending_fg_frame_counts), flush them back immediately so they are never stranded!
        active_pend_keys = {(li, attr) for (_fl, li, attr, _s0, _s1, _shp, use_ps, _pa, _om) in entries if use_ps}
        for (acc_li, acc_attr) in list(self._accum_global.keys()):
            if (acc_li, acc_attr) not in active_pend_keys:
                acc_val = self._accum_global.pop((acc_li, acc_attr))
                m_acc = self.moe_layers[acc_li]
                self._write_attr_inplace_or_set(m_acc, acc_attr, acc_val, tuple(int(d) for d in acc_val.shape))
                acc_pa = _PENDING_ATTR_FOR_LAST.get(acc_attr)
                if acc_pa is not None and hasattr(m_acc, acc_pa):
                    cur_iv = m_acc.__dict__.get(acc_pa)
                    if isinstance(cur_iv, torch.Tensor):
                        prev_iv = self._unreduced_intervening.get((acc_li, acc_attr))
                        self._unreduced_intervening[(acc_li, acc_attr)] = (
                            cur_iv.detach().to(dtype=torch.int64).clone()
                            if prev_iv is None
                            else (prev_iv + cur_iv.detach().to(device=prev_iv.device, dtype=torch.int64))
                        )
                    tot_flushed = acc_val.clone()
                    setattr(m_acc, acc_pa, tot_flushed)
                    self._last_unpacked_global[(acc_li, acc_attr)] = (weakref.ref(tot_flushed), tot_flushed.clone())

        if offset == 0:
            return None
        if dev is None:
            dev = torch.device("cpu")
        if self._packed_buf is None or self._packed_buf.numel() != offset or self._packed_buf.device != dev:
            self._packed_buf = torch.empty((offset,), device=dev, dtype=torch.int64)
        for flat, li, _attr, s0, s1, _shp, use_pend_slot, pend_attr, _orig_meta in entries:
            if flat is None:
                self._packed_buf[s0:s1].zero_()
            else:
                self._packed_buf[s0:s1].copy_(flat.to(device=dev))
            # Clear consumed _pending_* slot on launch so any intervening microbatch forward accumulates
            # strictly fresh local deltas!
            if use_pend_slot and pend_attr is not None:
                setattr(self.moe_layers[li], pend_attr, None)
        self._slices = [
            (li, attr, s0, s1, shp, use_pend_slot, orig_meta)
            for (_fl, li, attr, s0, s1, shp, use_pend_slot, _pa, orig_meta) in entries
        ]

        # #1813 #5d (:303): Explicit world_size == 1 MUST stay a local no-op and NEVER enter the default PG!
        if self.world_size == 1:
            self._work = None
        elif _is_custom_pg(self.pg) and hasattr(self.pg, "all_reduce"):
            self._work = self.pg.all_reduce(self._packed_buf, async_op=True)
        elif dist.is_available() and dist.is_initialized():
            self._work = dist.all_reduce(self._packed_buf, op=dist.ReduceOp.SUM, group=self.pg, async_op=True)
        elif self.world_size is None and self.pg is None:
            self._work = None
        else:
            raise RuntimeError(
                "PackedCountsAllReducer requires an initialized torch.distributed process group or explicit process_group."
            )
        return self._packed_buf

    def wait_and_unpack(self) -> int:
        """Wait for the single async ``all_reduce`` and write globally summed counts back to every layer."""
        if self._work is not None:
            _wait_work_handle(self._work)
            self._work = None
        if self._packed_buf is None or not self._slices:
            return 0
        slices = self._slices
        self._slices = []
        for li, attr, s0, s1, shp, use_pend_slot, _orig_meta in slices:
            m = self.moe_layers[li]
            val = self._packed_buf[s0:s1].view(shp)
            if use_pend_slot or self._non_pending_unchanged(getattr(m, attr, None), _orig_meta):
                self._write_attr_inplace_or_set(m, attr, val, shp)
            pend_attr = _PENDING_ATTR_FOR_LAST.get(attr)
            if use_pend_slot and pend_attr is not None:
                prev_acc = self._accum_global.pop((li, attr), None)
                tot_global = (
                    val.clone()
                    if prev_acc is None
                    else (prev_acc.to(device=val.device, dtype=val.dtype) + val)
                )
                # #1813 #5d (:341, 349): NEVER add unreduced rank-local cur_intervening onto tot_global
                # (which desyncs _pending_* across ranks and double-counts tot_global on the next launch)!
                # Stash cur_intervening for the next launch while publishing pure globally-identical tot_global.
                cur_intervening = m.__dict__.get(pend_attr)
                if isinstance(cur_intervening, torch.Tensor):
                    prev_iv = self._unreduced_intervening.get((li, attr))
                    self._unreduced_intervening[(li, attr)] = (
                        cur_intervening.detach().to(dtype=torch.int64).clone()
                        if prev_iv is None
                        else (prev_iv + cur_intervening.detach().to(device=prev_iv.device, dtype=torch.int64))
                    )
                setattr(m, pend_attr, tot_global)
                self._last_unpacked_global[(li, attr)] = (weakref.ref(tot_global), tot_global.clone())

        # Flush any remaining drained global counts from earlier wider attr_names launches
        for (rem_li, rem_attr), rem_val in list(self._accum_global.items()):
            del self._accum_global[(rem_li, rem_attr)]
            m_rem = self.moe_layers[rem_li]
            self._write_attr_inplace_or_set(m_rem, rem_attr, rem_val, tuple(int(d) for d in rem_val.shape))
            rem_pa = _PENDING_ATTR_FOR_LAST.get(rem_attr)
            if rem_pa is not None and hasattr(m_rem, rem_pa):
                cur_iv = m_rem.__dict__.get(rem_pa)
                if isinstance(cur_iv, torch.Tensor):
                    prev_iv = self._unreduced_intervening.get((rem_li, rem_attr))
                    self._unreduced_intervening[(rem_li, rem_attr)] = (
                        cur_iv.detach().to(dtype=torch.int64).clone()
                        if prev_iv is None
                        else (prev_iv + cur_iv.detach().to(device=prev_iv.device, dtype=torch.int64))
                    )
                tot_rem = rem_val.clone()
                setattr(m_rem, rem_pa, tot_rem)
                self._last_unpacked_global[(rem_li, rem_attr)] = (weakref.ref(tot_rem), tot_rem.clone())
        return len(slices)

    def sync_packed_counts(
        self,
        *,
        async_op: bool = True,
        attr_names: Sequence[str] | None = None,
    ) -> torch.Tensor | None:
        buf = self.launch_async(attr_names=attr_names)
        if not async_op:
            self.wait_and_unpack()
        return buf

    pack_and_launch = launch_async
    wait_packed_counts = wait_and_unpack
    wait_and_apply = wait_and_unpack


# =============================================================================
# 2. Group-Parallel (G=4 x DP2 on 8x B300) Static-Shape All-to-All Dispatcher
# =============================================================================


def _pg_all_to_all(
    out_t: torch.Tensor,
    in_t: torch.Tensor,
    pg: Any,
    output_split_sizes: list[int] | None = None,
    input_split_sizes: list[int] | None = None,
) -> None:
    use_splits = output_split_sizes is not None or input_split_sizes is not None
    if _is_custom_pg(pg) and hasattr(pg, "all_to_all_single"):
        fn = pg.all_to_all_single
        if use_splits:
            accepts_splits = False
            try:
                ps = inspect.signature(fn).parameters
                pos_cnt = sum(
                    1
                    for v in ps.values()
                    if v.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
                )
                accepts_splits = (
                    "output_split_sizes" in ps
                    or pos_cnt >= 4
                    or any(v.kind == inspect.Parameter.VAR_POSITIONAL or v.kind == inspect.Parameter.VAR_KEYWORD for v in ps.values())
                )
            except (TypeError, ValueError):
                accepts_splits = False
            if accepts_splits:
                _wait_work_handle(fn(out_t, in_t, output_split_sizes, input_split_sizes))
            else:
                _wait_work_handle(fn(out_t, in_t))
        else:
            _wait_work_handle(fn(out_t, in_t))
    elif dist.is_available() and dist.is_initialized():
        if use_splits:
            dist.all_to_all_single(
                out_t,
                in_t,
                output_split_sizes=output_split_sizes,
                input_split_sizes=input_split_sizes,
                group=pg,
            )
        else:
            dist.all_to_all_single(out_t, in_t, group=pg)
    elif int(in_t.shape[0]) <= 1 or (use_splits and output_split_sizes is not None and len(output_split_sizes) <= 1):
        out_t.copy_(in_t)
    else:
        raise RuntimeError(
            "GroupParallelGMoEDispatcher with gp_size > 1 requires an initialized "
            "torch.distributed process group or explicit gp_group."
        )


def _is_fake_tensor(t: Any) -> bool:
    if not isinstance(t, torch.Tensor):
        return False
    try:
        return bool(torch._subclasses.fake_tensor.is_fake(t))
    except Exception:
        return False


class _GroupParallelAllToAllFnImpl(torch.autograd.Function):
    """Static-shape Group-Parallel All-to-All: ``[GP, T_local, G_local, d_sub] <-> [GP, T_local, G_local, d_sub]``."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, pg: Any):
        ctx.pg = pg
        x_c = x.contiguous()
        out = torch.empty(x_c.shape, dtype=x_c.dtype, device=x_c.device)
        if x_c.numel() > 0:
            _pg_all_to_all(out, x_c, pg)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        grad_c = grad_out.contiguous()
        grad_in = torch.empty(grad_c.shape, dtype=grad_c.dtype, device=grad_c.device)
        if grad_c.numel() > 0:
            _pg_all_to_all(grad_in, grad_c, ctx.pg)
        return grad_in, None


_GroupParallelAllToAllFnImpl.__name__ = "_GroupParallelAllToAllFn"


class _GroupParallelAllToAllFn:
    """Non-``Function`` proxy avoiding Python 3.13 Dynamo ``LOAD_SUPER_ATTR`` crash (#1953) & standalone FakeTensor ``SIGABRT`` (#1891)."""

    @staticmethod
    def apply(x: torch.Tensor, pg: Any):
        if not torch.compiler.is_compiling() and _is_fake_tensor(x):
            if torch.cuda.is_initialized() and not _has_valid_cuda_ordinal(x.device):
                with torch.no_grad():
                    return x.detach().contiguous().clone()
            return x.contiguous().clone()
        return _GroupParallelAllToAllFnImpl.apply(x, pg)


class _GroupParallelVarAllToAllFnImpl(torch.autograd.Function):
    """Variable-token Group-Parallel All-to-All supporting uneven or empty (``T_local == 0``) GP ranks (#1901 [P1-5d])."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, pg: Any, out_splits: list[int], in_splits: list[int]):
        ctx.pg = pg
        ctx.out_splits = list(out_splits)
        ctx.in_splits = list(in_splits)
        x_c = x.contiguous()
        out = torch.empty((sum(out_splits), *x_c.shape[1:]), dtype=x_c.dtype, device=x_c.device)
        if sum(out_splits) > 0 or sum(in_splits) > 0:
            _pg_all_to_all(out, x_c, pg, output_split_sizes=ctx.out_splits, input_split_sizes=ctx.in_splits)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        grad_c = grad_out.contiguous()
        grad_in = torch.empty((sum(ctx.in_splits), *grad_c.shape[1:]), dtype=grad_c.dtype, device=grad_c.device)
        if sum(ctx.in_splits) > 0 or sum(ctx.out_splits) > 0:
            _pg_all_to_all(grad_in, grad_c, ctx.pg, output_split_sizes=ctx.in_splits, input_split_sizes=ctx.out_splits)
        return grad_in, None, None, None


_GroupParallelVarAllToAllFnImpl.__name__ = "_GroupParallelVarAllToAllFn"


class _GroupParallelVarAllToAllFn:
    """Non-``Function`` proxy avoiding Python 3.13 Dynamo ``LOAD_SUPER_ATTR`` crash (#1953) & standalone FakeTensor ``SIGABRT`` (#1891)."""

    @staticmethod
    def apply(x: torch.Tensor, pg: Any, out_splits: list[int], in_splits: list[int]):
        if not torch.compiler.is_compiling() and _is_fake_tensor(x):
            if torch.cuda.is_initialized() and not _has_valid_cuda_ordinal(x.device):
                with torch.no_grad():
                    return x.detach().new_zeros((sum(out_splits), *x.shape[1:]))
            z = x.reshape(-1)[:0].sum() * 0.0
            out_fk = x.new_zeros((sum(out_splits), *x.shape[1:]))
            return out_fk + z
        return _GroupParallelVarAllToAllFnImpl.apply(x, pg, out_splits, in_splits)


class GroupParallelGMoEDispatcher:
    """Group-Parallelism (``GP`` dividing ``G``) for GMoE (arXiv:2611.36205 §3.3 & #1197 ROI #3).

    On 8x B300 with ``G=4``: ``GP=4 x DP=2`` gives:
      - Exact fixed-shape ``All-to-All`` of ``z_tilde`` (18 MiB/layer T128, 24 MiB/layer Video vs 168/336 MiB EP8 = **9.3x less activation comm**!).
      - ZERO token-imbalance skew across GP ranks (every GP rank receives ALL ``GP * T_local`` tokens for its ``G/GP`` groups!).
      - 100% static shape -> directly CUDAGraph-capturable!
    """

    def __init__(
        self,
        groups: int | None = None,
        gp_size: int | None = None,
        gp_rank: int | None = None,
        gp_group: Any = None,
        *,
        total_groups: int | None = None,
        world_size: int | None = None,
        rank: int | None = None,
        process_group: Any = None,
    ):
        eff_groups = total_groups if groups is None else groups
        eff_size = world_size if gp_size is None else gp_size
        eff_rank = rank if gp_rank is None else gp_rank
        eff_pg = process_group if gp_group is None else gp_group
        if eff_groups is None or eff_size is None or eff_rank is None:
            raise TypeError(
                "GroupParallelGMoEDispatcher requires (groups, gp_size, gp_rank) or "
                "(total_groups=..., world_size=..., rank=...)"
            )
        if eff_size <= 0 or eff_groups % eff_size != 0:
            raise ValueError(f"groups={eff_groups} must be divisible by gp_size={eff_size}")
        if not (0 <= eff_rank < eff_size):
            raise ValueError(f"gp_rank={eff_rank} out of [0, {eff_size})")
        self.groups = int(eff_groups)
        self.gp_size = int(eff_size)
        self.gp_rank = int(eff_rank)
        self.g_local = self.groups // self.gp_size
        self.gp_group = eff_pg
        self._last_t_per_rank: list[int] | None = None
        self._t_per_rank_stack: list[list[int]] = []

    def _can_exchange_token_counts(self, z_tgd: torch.Tensor) -> bool:
        if _is_fake_tensor(z_tgd):
            return False
        dev = z_tgd.device
        if _is_capturing(dev):
            return False
        if dev.type == "cuda" and torch.cuda.is_available() and torch.cuda.get_sync_debug_mode() != 0:
            return False
        return True

    def scatter_groups(self, z_tgd: torch.Tensor) -> torch.Tensor:
        """``[T_local, G, d_sub]`` -> ``[sum_r T_r, G_local, d_sub]`` across GP ranks."""
        t_loc, g, d_sub = z_tgd.shape
        if g != self.groups:
            raise ValueError(f"Expected G={self.groups}, got {g}")
        if self.gp_size == 1:
            return z_tgd
        _require_collective_pg(self.gp_group, f"GroupParallelGMoEDispatcher(gp_size={self.gp_size})")
        if self._can_exchange_token_counts(z_tgd):
            sz_send = torch.full((self.gp_size, 1), int(t_loc), device=z_tgd.device, dtype=torch.int64)
            sz_recv = torch.empty_like(sz_send)
            _pg_all_to_all(sz_recv, sz_send, self.gp_group)
            t_per_rank = [int(v) for v in sz_recv.view(-1).tolist()]
            self._last_t_per_rank = t_per_rank
            if any(tr != t_loc for tr in t_per_rank):
                self._t_per_rank_stack.append(t_per_rank)
                send_var = (
                    z_tgd.view(t_loc, self.gp_size, self.g_local, d_sub)
                    .permute(1, 0, 2, 3)
                    .contiguous()
                    .reshape(self.gp_size * t_loc, self.g_local, d_sub)
                )
                return _GroupParallelVarAllToAllFn.apply(
                    send_var, self.gp_group, t_per_rank, [int(t_loc)] * self.gp_size
                )
        # Static homogeneous shape [T_local, GP, G_local, d_sub] -> [GP, T_local, G_local, d_sub]
        send = z_tgd.view(t_loc, self.gp_size, self.g_local, d_sub).permute(1, 0, 2, 3).contiguous()
        recv = _GroupParallelAllToAllFn.apply(send, self.gp_group)
        # recv is [GP, T_local, G_local, d_sub] -> [GP * T_local, G_local, d_sub]
        return recv.reshape(self.gp_size * t_loc, self.g_local, d_sub)

    def gather_groups(self, y_tg_loc: torch.Tensor) -> torch.Tensor:
        """``[sum_r T_r, G_local, d_sub]`` -> ``[T_local, G, d_sub]`` across GP ranks."""
        t_all, g_loc, d_sub = y_tg_loc.shape
        if g_loc != self.g_local:
            raise ValueError(f"Invalid GP gather shape {tuple(y_tg_loc.shape)}")
        if self.gp_size == 1:
            return y_tg_loc
        _require_collective_pg(self.gp_group, f"GroupParallelGMoEDispatcher(gp_size={self.gp_size})")
        t_per_rank: list[int] | None = None
        if self._t_per_rank_stack and sum(self._t_per_rank_stack[-1]) == t_all:
            t_per_rank = self._t_per_rank_stack.pop()
            self._last_t_per_rank = t_per_rank
        elif (
            self._last_t_per_rank is not None
            and sum(self._last_t_per_rank) == t_all
            and any(tr != self._last_t_per_rank[0] for tr in self._last_t_per_rank)
        ):
            t_per_rank = self._last_t_per_rank
        if t_per_rank is not None and any(tr != t_per_rank[0] for tr in t_per_rank):
            t_loc = int(t_per_rank[self.gp_rank])
            recv_var = _GroupParallelVarAllToAllFn.apply(
                y_tg_loc.contiguous(), self.gp_group, [t_loc] * self.gp_size, t_per_rank
            )
            return recv_var.view(self.gp_size, t_loc, g_loc, d_sub).permute(1, 0, 2, 3).reshape(t_loc, self.groups, d_sub)
        if t_all % self.gp_size != 0:
            raise ValueError(f"Invalid GP gather shape {tuple(y_tg_loc.shape)}")
        t_loc = t_all // self.gp_size
        send = y_tg_loc.view(self.gp_size, t_loc, g_loc, d_sub).contiguous()
        recv = _GroupParallelAllToAllFn.apply(send, self.gp_group)
        # recv is [GP, T_local, G_local, d_sub] -> [T_local, GP, G_local, d_sub] -> [T_local, G, d_sub]
        return recv.permute(1, 0, 2, 3).reshape(t_loc, self.groups, d_sub)

    def scale_group_grads_(self, group_sharded_params: Sequence[nn.Parameter]) -> None:
        """Divide group-sharded expert/router parameter gradients by ``gp_size`` (#1223 P0 #2).

        Each GP rank receives tokens from all ``GP`` ranks' local mean losses ``L_0..L_{GP-1}``,
        so local group-sharded weights accumulate ``sum_r dL_r/dW_g = GP * dL_global/dW_g``, while
        upstream replicated weights receive ``AVG`` across ``GP`` via DDP. Scaling group-sharded
        parameter grads by ``1 / gp_size`` restores exact mathematical parity with single-rank
        full-batch training (without distorting ``x.grad``!).
        """
        if self.gp_size <= 1:
            return
        inv = 1.0 / float(self.gp_size)
        with torch.no_grad():
            for p in group_sharded_params:
                if p.grad is not None:
                    p.grad.mul_(inv)

    def attach_group_grad_hooks(self, group_sharded_params: Sequence[nn.Parameter]) -> list[Any]:
        """Attach automatic ``1 / gp_size`` backward hooks to group-sharded expert/router params."""
        hooks: list[Any] = []
        if self.gp_size <= 1:
            return hooks
        inv = 1.0 / float(self.gp_size)
        for p in group_sharded_params:
            hooks.append(p.register_hook(lambda g, s=inv: g * s))
        return hooks


    slice_local_groups = scatter_groups
    gather_group_outputs = gather_groups


GroupParallelMoEWrapper = GroupParallelGMoEDispatcher


# =============================================================================
# 3. Async BF16 ZeRO-1 Sharded-Expert Comm Overlap (Zero FP32 Owner Corruption!)
# =============================================================================


class AsyncExpertCommOverlap:
    """Overlaps BF16 expert ``reduce_scatter`` with backward and BF16 ``all_gather`` weight prefetch with forward.

    Strictly avoids the #1197 ``expert_normuon.py:1868`` hazard:
      - FP32 owner masters stay strictly untouched in ``FusedShardedExpertAdamW`` (never overwritten by BF16!).
      - Full-bank gathered BF16 weights live in a dedicated ``p._gmoe_bf16_shadow`` tensor used by forward!
      - Launches backward ``reduce_scatter`` collectives in a deterministic rank-invariant bucket order
        (reverse registration order, matching natural backward traversal) and zero-flushes any unused
        branch in ``finish_reduce_scatters()`` so ranks NEVER cross-wire or deadlock (#1545).
      - Supports both divisible and uneven ``num_experts`` across ``world_size`` (#1545).
    """

    def __init__(
        self,
        expert_params: Sequence[nn.Parameter],
        *,
        rank: int,
        world_size: int,
        process_group: Any = None,
        comm_dtype: torch.dtype = torch.bfloat16,
        eager_hook_collectives: bool = False,
        mode: str = "zero1",
    ):
        if world_size <= 0 or not (0 <= rank < world_size):
            raise ValueError(f"Invalid rank={rank}, world_size={world_size}")
        self.mode = str(mode)
        dedup_params: list[nn.Parameter] = []
        seen_ids: set[int] = set()
        for p in expert_params:
            if id(p) not in seen_ids:
                seen_ids.add(id(p))
                dedup_params.append(p)
        self.expert_params = dedup_params
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.pg = process_group
        self.comm_dtype = comm_dtype
        self.eager_hook_collectives = bool(eager_hook_collectives)
        self._comm_stream: torch.cuda.Stream | None = None
        if self.expert_params and self.expert_params[0].is_cuda and torch.cuda.is_available():
            with torch.cuda.device(self.expert_params[0].device):
                self._comm_stream = torch.cuda.Stream(device=self.expert_params[0].device)

        # #1716 #5 (:587, 679): Strictly deterministic registration-ordered collective cursor (0, 1, ..., N-1).
        # By default (eager_hook_collectives=False), backward hooks overlap FP32->BF16 cast/pack on _comm_stream
        # without touching a shared PG mid-backward (where an unused branch on one rank skips its autograd hook
        # and would cross-wire against DDP / GP / PackedCounts collectives on the same PG!), and finish_reduce_scatters
        # issues all N collectives strictly in index order 0..N-1!
        n_p = len(self.expert_params)
        self._issue_order: tuple[nn.Parameter, ...] = tuple(self.expert_params)
        self._param_to_bucket: dict[int, int] = {id(p): bi for bi, p in enumerate(self._issue_order)}
        self._bucket_ready: list[bool] = [False] * n_p
        self._bucket_had_local_grad: list[bool] = [False] * n_p
        self._staged_rs: list[tuple[torch.Tensor, torch.Tensor, torch.cuda.Event | None, Any] | None] = [None] * n_p
        self._next_comm_idx: int = 0
        self._reduced_grad_sigs: list[Any] | None = None

        self._shard_grads: dict[int, torch.Tensor] = {}
        self._pending_rs: list[tuple[nn.Parameter, torch.Tensor, Any, torch.cuda.Event | None]] = []
        self._pending_ag: dict[int, tuple[Any, torch.cuda.Event | None, torch.Tensor | None, int, torch.Tensor]] = {}
        self._hooks: list[Any] = []
        # Gate backward reduce_scatter hook on final microbatch when gradient accumulation > 1 (#1223 P0 #2)!
        self.is_final_microbatch: bool = True

        # Allocate or reuse dedicated non-aliasing shadows (NEVER alias live p storage! #1636 P1 #1 + #1716 #5 :478 + #1813-5c)
        for p in self.expert_params:
            if p.ndim != 3 or int(p.shape[0]) <= 0:
                raise ValueError(f"AsyncExpertCommOverlap expects 3D [E>=1, ...] expert params, got {tuple(p.shape)}")
            self._init_expert_shadow(p)

    @staticmethod
    def _grad_pack_sig(g: torch.Tensor | None) -> tuple[Any, ...] | None:
        if g is None or g.is_inference():
            return None
        if _is_fake_tensor(g):
            st_id = id(g)
        else:
            st = g.untyped_storage()
            st_id = int(getattr(st, "_cdata", 0) or st.data_ptr())
        return (
            id(g),
            st_id,
            int(g.storage_offset()),
            tuple(int(d) for d in g.shape),
            tuple(int(s) for s in g.stride()),
            int(g._version),
            bool(g.is_neg()),
            bool(g.is_conj()),
            g.dtype,
            g.device,
        )

    def _can_reuse_existing_shadow(self, p: nn.Parameter, existing_sh: Any) -> bool:
        if not isinstance(existing_sh, torch.Tensor):
            return False
        if existing_sh.is_inference() or existing_sh.requires_grad or existing_sh.is_neg() or existing_sh.is_conj():
            return False
        if existing_sh.device != p.device or tuple(existing_sh.shape) != tuple(p.shape):
            return False
        if not existing_sh.is_contiguous():
            return False
        if p.numel() == 0 or _is_fake_tensor(p) or _is_fake_tensor(existing_sh):
            if existing_sh is p:
                return False
        elif existing_sh.untyped_storage().data_ptr() == p.untyped_storage().data_ptr():
            return False
        # Only reuse an existing shadow if it matches comm_dtype OR was explicitly attached by FusedExpertAdamW
        # (#1813-5c: arbitrary user-attached BF16 shadows on one rank must NOT skew wire dtype or bypass comm_dtype!)
        return bool(
            existing_sh.dtype == self.comm_dtype
            or (
                existing_sh.dtype == torch.bfloat16
                and bool(getattr(existing_sh, "_gmoe_from_opt_shadow", False))
            )
        )

    def _init_expert_shadow(self, p: nn.Parameter) -> torch.Tensor:
        existing_sh = getattr(p, "_gmoe_bf16_shadow", None)
        p_ver = -1 if p.is_inference() else int(p._version)
        if self._can_reuse_existing_shadow(p, existing_sh):
            sh = existing_sh
            already_fresh_ag = (
                p_ver >= 0
                and getattr(p, "_gmoe_bf16_shadow_ver", -1) == p_ver
                and (self.world_size <= 1 or bool(getattr(p, "_gmoe_shadow_from_ag", False)))
            )
            if not already_fresh_ag:
                if self.world_size <= 1:
                    sh.copy_(p.detach().to(sh.dtype))
                    p._gmoe_bf16_shadow_ver = p_ver  # type: ignore[attr-defined]
                    p._gmoe_shadow_from_ag = True  # type: ignore[attr-defined]
                else:
                    e0, e1 = expert_shard_range(int(p.shape[0]), self.rank, self.world_size)
                    if e1 > e0:
                        sh[e0:e1].copy_(p.detach()[e0:e1].to(sh.dtype))
                    p._gmoe_bf16_shadow_ver = -1  # type: ignore[attr-defined]
                    p._gmoe_shadow_from_ag = False  # type: ignore[attr-defined]
            if not p.is_inference():
                p._gmoe_is_expert = True  # type: ignore[attr-defined]
            return sh

        # #1716 #5 (:478) + #1813-5c: .clone() guarantees separate storage even when comm_dtype == p.dtype (FP32);
        # when world_size > 1, local p only holds this rank's shard until all_gather completes, so NEVER mark
        # _gmoe_bf16_shadow_ver fresh or _gmoe_shadow_from_ag=True before prefetch/all_gather!
        sh = p.detach().to(dtype=self.comm_dtype).contiguous().clone()
        p._gmoe_bf16_shadow = sh  # type: ignore[attr-defined]
        if not p.is_inference():
            p._gmoe_is_expert = True  # type: ignore[attr-defined]
        if self.world_size <= 1:
            p._gmoe_bf16_shadow_ver = p_ver  # type: ignore[attr-defined]
            p._gmoe_shadow_from_ag = True  # type: ignore[attr-defined]
        else:
            p._gmoe_bf16_shadow_ver = -1  # type: ignore[attr-defined]
            p._gmoe_shadow_from_ag = False  # type: ignore[attr-defined]
        return sh

    def _ensure_expert_shadow(self, p: nn.Parameter) -> torch.Tensor:
        existing_sh = getattr(p, "_gmoe_bf16_shadow", None)
        if self._can_reuse_existing_shadow(p, existing_sh):
            return existing_sh
        return self._init_expert_shadow(p)

    class _NoSyncCtx:
        def __init__(self, parent: "AsyncExpertCommOverlap"):
            self._parent = parent
            self._prev = True

        def __enter__(self):
            self._prev = self._parent.is_final_microbatch
            self._parent.is_final_microbatch = False
            return self._parent

        def __exit__(self, *args):
            self._parent.is_final_microbatch = self._prev
            return False

    def no_sync(self):
        """Context manager (like ``DDP.no_sync()``) suppressing ``reduce_scatter`` on non-final microbatches."""
        return self._NoSyncCtx(self)

    def _require_collective(self, reason: str) -> None:
        if self.world_size > 1:
            _require_collective_pg(
                self.pg, f"AsyncExpertCommOverlap(world_size={self.world_size}) {reason}"
            )

    def _reset_bucket_state(self) -> None:
        n_p = len(self._issue_order)
        self._bucket_ready = [False] * n_p
        self._bucket_had_local_grad = [False] * n_p
        self._staged_rs = [None] * n_p
        self._next_comm_idx = 0

    def attach_backward_hooks(self) -> None:
        """Register post-accumulate grad hooks that stage/issue BF16 ``reduce_scatter`` in deterministic index order."""
        self.remove_hooks()
        self._reset_bucket_state()
        self._reduced_grad_sigs = None
        for p in self.expert_params:
            bi = self._param_to_bucket[id(p)]
            h = p.register_post_accumulate_grad_hook(lambda param, b=bi: self._on_bucket_grad_ready(b, param))
            self._hooks.append(h)

    def remove_hooks(self) -> None:
        for h in self._hooks:
            h.remove()
        self._hooks.clear()

    def _pack_rs_input(self, p: nn.Parameter, g_full: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Prepare ``(out_shard, g_comm)`` padded per-rank to ``max_e = ceil(E / W)`` when ``E % W != 0``."""
        e_tot = int(p.shape[0])
        w_sz = self.world_size
        g_clean = g_full.detach().resolve_neg().resolve_conj()
        if e_tot % w_sz == 0:
            e_loc = e_tot // w_sz
            out_shard = torch.empty((e_loc, *p.shape[1:]), device=p.device, dtype=self.comm_dtype)
            g_comm = g_clean.to(dtype=self.comm_dtype).contiguous().clone()
            return out_shard, g_comm

        max_e = _cdiv(e_tot, w_sz)
        out_shard = torch.empty((max_e, *p.shape[1:]), device=p.device, dtype=self.comm_dtype)
        g_comm = torch.zeros((w_sz * max_e, *p.shape[1:]), device=p.device, dtype=self.comm_dtype)
        g_cast = g_clean.to(dtype=self.comm_dtype)
        for r in range(w_sz):
            er0, er1 = expert_shard_range(e_tot, r, w_sz)
            if er1 > er0:
                g_comm[r * max_e : r * max_e + (er1 - er0)].copy_(g_cast[er0:er1])
        return out_shard, g_comm

    def _stage_bucket_pack(
        self,
        bucket_idx: int,
        p: nn.Parameter,
        g_full: torch.Tensor,
        *,
        grad_sig: Any = None,
    ) -> None:
        """Stage ``(out_shard, g_comm)`` on ``_comm_stream`` (overlapping cast/pack with backward compute)."""
        if self._comm_stream is not None and p.is_cuda:
            with torch.cuda.device(p.device):
                ev_in = torch.cuda.Event(enable_timing=False)
                ev_in.record(torch.cuda.current_stream(p.device))
                with torch.cuda.stream(self._comm_stream):
                    self._comm_stream.wait_event(ev_in)
                    g_full.record_stream(self._comm_stream)
                    out_shard, g_comm = self._pack_rs_input(p, g_full)
                    ev_packed = torch.cuda.Event(enable_timing=False)
                    ev_packed.record(self._comm_stream)
                self._staged_rs[bucket_idx] = (out_shard, g_comm, ev_packed, grad_sig)
        else:
            out_shard, g_comm = self._pack_rs_input(p, g_full)
            self._staged_rs[bucket_idx] = (out_shard, g_comm, None, grad_sig)

    def _issue_staged_bucket_rs(self, bucket_idx: int) -> None:
        p = self._issue_order[bucket_idx]
        staged = self._staged_rs[bucket_idx]
        self._staged_rs[bucket_idx] = None
        assert staged is not None
        out_shard, g_comm, ev_packed, _grad_sig = staged
        if self._comm_stream is not None and p.is_cuda:
            with torch.cuda.device(p.device):
                with torch.cuda.stream(self._comm_stream):
                    if ev_packed is not None:
                        self._comm_stream.wait_event(ev_packed)
                    g_comm.record_stream(self._comm_stream)
                    out_shard.record_stream(self._comm_stream)
                    work = self._launch_reduce_scatter(out_shard, g_comm)
                    ev_done = torch.cuda.Event(enable_timing=False)
                    ev_done.record(self._comm_stream)
                self._pending_rs.append((p, out_shard, work, ev_done))
        else:
            work = self._launch_reduce_scatter(out_shard, g_comm)
            self._pending_rs.append((p, out_shard, work, None))

    def _drain_ready_in_order(self) -> None:
        n_p = len(self._issue_order)
        while self._next_comm_idx < n_p and self._bucket_ready[self._next_comm_idx]:
            bi = self._next_comm_idx
            self._next_comm_idx += 1
            self._issue_staged_bucket_rs(bi)

    def _on_bucket_grad_ready(self, bucket_idx: int, p: nn.Parameter) -> None:
        if (not self.is_final_microbatch) or p.grad is None:
            return
        # #1813-5a & #1813-5b + #1901 [P1-5a,5b]: Re-stage whenever register_post_accumulate_grad_hook fires again,
        # record full tensor identity+layout signature on p.grad itself, and invalidate completed-generation marker!
        self._reduced_grad_sigs = None
        self._bucket_ready[bucket_idx] = True
        self._bucket_had_local_grad[bucket_idx] = True
        self._stage_bucket_pack(bucket_idx, p, p.grad.detach(), grad_sig=self._grad_pack_sig(p.grad))

    def _on_grad_ready(self, p: nn.Parameter) -> None:
        bi = self._param_to_bucket.get(id(p))
        if bi is not None:
            self._on_bucket_grad_ready(bi, p)

    def _launch_reduce_scatter(self, out_shard: torch.Tensor, g_comm: torch.Tensor) -> Any:
        if self.world_size > 1:
            self._require_collective("reduce_scatter_tensor")
        if _is_custom_pg(self.pg) and hasattr(self.pg, "reduce_scatter_tensor"):
            return self.pg.reduce_scatter_tensor(out_shard, g_comm, async_op=True)
        if dist.is_available() and dist.is_initialized() and self.world_size > 1:
            return dist.reduce_scatter_tensor(out_shard, g_comm, op=dist.ReduceOp.AVG, group=self.pg, async_op=True)
        if self.world_size > 1:
            raise RuntimeError(
                f"AsyncExpertCommOverlap(world_size={self.world_size}) process_group does not support reduce_scatter_tensor."
            )
        if int(g_comm.shape[0]) == self.world_size * int(out_shard.shape[0]):
            s = int(out_shard.shape[0])
            out_shard.copy_(g_comm[self.rank * s : (self.rank + 1) * s])
        else:
            e0, e1 = expert_shard_range(int(g_comm.shape[0]), self.rank, self.world_size)
            out_shard.copy_(g_comm[e0:e1])
        return None

    def _launch_all_gather(self, full_shadow: torch.Tensor, local_shard: torch.Tensor) -> Any:
        if self.world_size > 1:
            self._require_collective("all_gather_into_tensor")
        if _is_custom_pg(self.pg) and hasattr(self.pg, "all_gather_into_tensor"):
            return self.pg.all_gather_into_tensor(full_shadow, local_shard, async_op=True)
        if dist.is_available() and dist.is_initialized() and self.world_size > 1:
            return dist.all_gather_into_tensor(full_shadow, local_shard, group=self.pg, async_op=True)
        if self.world_size > 1:
            raise RuntimeError(
                f"AsyncExpertCommOverlap(world_size={self.world_size}) process_group does not support all_gather_into_tensor."
            )
        if int(full_shadow.shape[0]) == self.world_size * int(local_shard.shape[0]):
            s = int(local_shard.shape[0])
            full_shadow[self.rank * s : (self.rank + 1) * s].copy_(local_shard)
        else:
            e0, e1 = expert_shard_range(int(full_shadow.shape[0]), self.rank, self.world_size)
            full_shadow[e0:e1].copy_(local_shard)
        return None

    def _all_reduce_int_sum_(self, vec: torch.Tensor) -> None:
        if self.world_size <= 1:
            return
        self._require_collective("all_reduce(had_grad)")
        if _is_custom_pg(self.pg):
            if hasattr(self.pg, "all_reduce"):
                w = self.pg.all_reduce(vec, async_op=False)
                _wait_work_handle(w)
                return
            if hasattr(self.pg, "all_gather_into_tensor"):
                flat = vec.reshape(-1).contiguous()
                gathered = torch.empty((self.world_size, flat.numel()), device=vec.device, dtype=vec.dtype)
                w = self.pg.all_gather_into_tensor(gathered.view(-1), flat, async_op=False)
                _wait_work_handle(w)
                vec.copy_(gathered.sum(dim=0).view_as(vec))
                return
            raise RuntimeError(
                f"AsyncExpertCommOverlap(world_size={self.world_size}) process_group does not support all_reduce."
            )
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(vec, op=dist.ReduceOp.SUM, group=self.pg)
        else:
            raise RuntimeError(
                f"AsyncExpertCommOverlap(world_size={self.world_size}) process_group does not support all_reduce."
            )

    @torch.no_grad()
    def finish_reduce_scatters(self) -> None:
        """Flush any unfired buckets in strict deterministic order, wait for all overlapped reduce_scatters,
        and place averaged shards into owned slices of ``p.grad`` (keeping ``p.grad = None`` on globally unused banks!)."""
        if not self.is_final_microbatch:
            return
        if self.world_size > 1:
            self._require_collective("finish_reduce_scatters")
        if not self._issue_order:
            return

        # #1901 [P1-5a]: Make wait_all() + finish_backward_and_step() idempotent within the same backward generation!
        if (
            self._reduced_grad_sigs is not None
            and not self._pending_rs
            and self._next_comm_idx == 0
            and not any(self._bucket_ready)
        ):
            if any(p.grad is not None and p.grad.is_inference() for p in self._issue_order):
                local_same = False
            else:
                cur_sigs = [self._grad_pack_sig(p.grad) for p in self._issue_order]
                local_same = cur_sigs == self._reduced_grad_sigs
            if self.world_size <= 1:
                if local_same:
                    return
                self._reduced_grad_sigs = None
            else:
                dirty_vec = torch.tensor(
                    [0 if local_same else 1],
                    device=self._issue_order[0].device,
                    dtype=torch.int32,
                )
                self._all_reduce_int_sum_(dirty_vec)
                if int(dirty_vec.item()) == 0:
                    return
                self._reduced_grad_sigs = None

        need_flush = (
            len(self._hooks) > 0
            or self._next_comm_idx > 0
            or any(self._bucket_ready)
            or any(p.grad is not None for p in self._issue_order)
            or self.world_size > 1
        )
        if not need_flush and not self._pending_rs:
            return

        for bi in range(self._next_comm_idx, len(self._issue_order)):
            p_cur = self._issue_order[bi]
            if not self._bucket_ready[bi]:
                if p_cur.grad is not None:
                    self._bucket_had_local_grad[bi] = True
                    g_buf = p_cur.grad.detach()
                    g_sig = self._grad_pack_sig(p_cur.grad)
                else:
                    self._bucket_had_local_grad[bi] = False
                    g_buf = torch.zeros_like(p_cur)
                    g_sig = None
                self._bucket_ready[bi] = True
                self._stage_bucket_pack(bi, p_cur, g_buf, grad_sig=g_sig)
            else:
                # #1901 [P1-5b]: Re-stage if p.grad was replaced, transposed/restrided, or mutated in-place
                # after its backward hook fired (even when data_ptr() & _version stayed identical!).
                staged = self._staged_rs[bi]
                if p_cur.grad is None:
                    self._bucket_had_local_grad[bi] = False
                    self._stage_bucket_pack(bi, p_cur, torch.zeros_like(p_cur), grad_sig=None)
                else:
                    cur_sig = self._grad_pack_sig(p_cur.grad)
                    if staged is None or staged[3] is None or cur_sig is None or staged[3] != cur_sig:
                        self._bucket_had_local_grad[bi] = True
                        self._stage_bucket_pack(bi, p_cur, p_cur.grad.detach(), grad_sig=cur_sig)
        self._drain_ready_in_order()

        shard_by_id: dict[int, torch.Tensor] = {}
        for p, out_shard, work, ev_done in self._pending_rs:
            _wait_work_handle(work)
            if ev_done is not None and p.is_cuda:
                with torch.cuda.device(p.device):
                    torch.cuda.current_stream(p.device).wait_event(ev_done)
            shard_by_id[id(p)] = out_shard
        self._pending_rs.clear()

        # #1635 P1 #5c: Single tiny int32[N] all_reduce(SUM) distinguishes globally unused banks (0 ranks had grad ->
        # keep p.grad = None so AdamW skips step/WD!) from locally unused banks (>=1 rank had grad -> update all ranks!).
        any_missed_locally = not all(self._bucket_had_local_grad)
        if self.world_size > 1:
            had_grad_vec = torch.tensor(
                [1 if h else 0 for h in self._bucket_had_local_grad],
                device=self._issue_order[0].device,
                dtype=torch.int32,
            )
            self._all_reduce_int_sum_(had_grad_vec)
            global_had_grad = [int(v) > 0 for v in had_grad_vec.tolist()]
        elif any_missed_locally:
            global_had_grad = list(self._bucket_had_local_grad)
        else:
            global_had_grad = [True] * len(self._issue_order)

        for bi, p in enumerate(self._issue_order):
            out_shard = shard_by_id.get(id(p))
            if not global_had_grad[bi]:
                p.grad = None
                self._shard_grads.pop(id(p), None)
                continue
            if p.grad is None:
                p.grad = torch.zeros_like(p)
            if out_shard is not None:
                e0, e1 = expert_shard_range(int(p.shape[0]), self.rank, self.world_size)
                owned_e = e1 - e0
                valid_shard = out_shard[:owned_e]
                if owned_e > 0:
                    p.grad[e0:e1].copy_(valid_shard.to(p.grad.dtype))
                self._shard_grads[id(p)] = valid_shard

        self._reset_bucket_state()
        if any(p.grad is not None and p.grad.is_inference() for p in self._issue_order):
            self._reduced_grad_sigs = None
        else:
            self._reduced_grad_sigs = [self._grad_pack_sig(p.grad) for p in self._issue_order]

    wait_all = finish_reduce_scatters

    def finish_backward_and_step(self, opt: Any, *args: Any, **kwargs: Any):
        """Flush all ``0..N-1`` expert ``reduce_scatter``s in strict registration order, then call ``opt.step``."""
        self.finish_reduce_scatters()
        return opt.step(*args, **kwargs)

    def prefetch_all_weights(self, opt: FusedShardedExpertAdamW | None = None) -> None:
        """Launch async weight prefetches across all managed 3D expert banks."""
        for p in self.expert_params:
            self.prefetch_weight_async(p, opt=opt)

    def wait_all_weight_prefetches(self) -> list[torch.Tensor]:
        """Wait for all in-flight expert weight prefetches and return gathered shadows."""
        return [self.wait_weight_prefetch(p) for p in self.expert_params]

    @torch.no_grad()
    def prefetch_weight_async(self, p: nn.Parameter, opt: FusedShardedExpertAdamW | None = None) -> None:
        """Launch async ``all_gather`` on ``self.comm_dtype`` wire into ``p._gmoe_bf16_shadow`` (NEVER mutates FP32 owner master!)."""
        if self.world_size > 1:
            self._require_collective("prefetch_weight_async")
        capturing = _is_capturing(p.device)
        if opt is not None:
            if hasattr(opt, "_init_state_and_plan") and not getattr(opt, "_plan_built", True) and not capturing:
                opt._init_state_and_plan()
            # #1900-2: Sync any external p.data / load_state_dict edits into master_param BEFORE reading master_param!
            if hasattr(opt, "_sync_external_live_bf16_to_master"):
                opt._sync_external_live_bf16_to_master([p], allow_host_sync=not capturing)
        e_tot = int(p.shape[0])
        w_sz = self.world_size
        e0, e1 = expert_shard_range(e_tot, self.rank, w_sz)
        owned_e = e1 - e0
        shadow = self._ensure_expert_shadow(p)
        use_opt_bf16_sh = bool(opt is not None and getattr(opt, "bf16_weight_shadows", False))
        # #1901 [P1-5d]: When not paired with an active bf16_weight_shadows optimizer, keep shadow.dtype == comm_dtype
        # across all ranks so FP32 wire weights are never asymmetrically rounded to BF16 on one rank!
        if not use_opt_bf16_sh and shadow.dtype != self.comm_dtype:
            shadow = p.detach().to(dtype=self.comm_dtype).contiguous().clone()
            p._gmoe_bf16_shadow = shadow  # type: ignore[attr-defined]
        # #1813-5c: ALWAYS transmit self.comm_dtype on the collective wire across all ranks so per-rank shadow
        # dtype differences NEVER mismatch Gloo/NCCL all_gather_into_tensor!
        wire_dtype = self.comm_dtype
        launch_ver = -1 if p.is_inference() else int(p._version)

        if opt is not None and p in opt.state and "master_param" in opt.state[p] and owned_e > 0:
            # Cast owned FP32 master slice directly to wire_dtype without touching master_param!
            owned_wire = opt.state[p]["master_param"].view(owned_e, *p.shape[1:]).to(dtype=wire_dtype).contiguous().clone()
        elif owned_e > 0:
            owned_wire = p.detach()[e0:e1].to(dtype=wire_dtype).contiguous().clone()
        else:
            owned_wire = torch.empty((0, *p.shape[1:]), device=p.device, dtype=wire_dtype)

        if e_tot % w_sz == 0 and shadow.dtype == wire_dtype:
            local_wire = owned_wire
            gather_target = shadow
            ag_pad_buf: torch.Tensor | None = None
        elif e_tot % w_sz == 0:
            local_wire = owned_wire
            ag_pad_buf = torch.empty((e_tot, *p.shape[1:]), device=p.device, dtype=wire_dtype)
            gather_target = ag_pad_buf
        else:
            max_e = _cdiv(e_tot, w_sz)
            local_wire = torch.zeros((max_e, *p.shape[1:]), device=p.device, dtype=wire_dtype)
            if owned_e > 0:
                local_wire[:owned_e].copy_(owned_wire)
            ag_pad_buf = torch.empty((w_sz * max_e, *p.shape[1:]), device=p.device, dtype=wire_dtype)
            gather_target = ag_pad_buf

        if self._comm_stream is not None and p.is_cuda:
            with torch.cuda.device(p.device):
                ev_s = torch.cuda.Event(enable_timing=False)
                ev_s.record(torch.cuda.current_stream(p.device))
                with torch.cuda.stream(self._comm_stream):
                    self._comm_stream.wait_event(ev_s)
                    local_wire.record_stream(self._comm_stream)
                    gather_target.record_stream(self._comm_stream)
                    work = self._launch_all_gather(gather_target, local_wire)
                    ev_d = torch.cuda.Event(enable_timing=False)
                    ev_d.record(self._comm_stream)
                self._pending_ag[id(p)] = (work, ev_d, ag_pad_buf, launch_ver, shadow)
        else:
            work = self._launch_all_gather(gather_target, local_wire)
            self._pending_ag[id(p)] = (work, None, ag_pad_buf, launch_ver, shadow)

    @torch.no_grad()
    def wait_weight_prefetch(self, p: nn.Parameter) -> torch.Tensor:
        """Wait for layer's prefetched shadow before forward compute."""
        entry = self._pending_ag.pop(id(p), None)
        if entry is not None:
            work, ev_d, ag_pad_buf, launch_ver, shadow = entry
            _wait_work_handle(work)
            if ev_d is not None and p.is_cuda:
                with torch.cuda.device(p.device):
                    torch.cuda.current_stream(p.device).wait_event(ev_d)
            if ag_pad_buf is not None:
                e_tot = int(p.shape[0])
                w_sz = self.world_size
                if int(ag_pad_buf.shape[0]) == e_tot:
                    shadow.copy_(ag_pad_buf.to(shadow.dtype))
                else:
                    max_e = _cdiv(e_tot, w_sz)
                    for r in range(w_sz):
                        er0, er1 = expert_shard_range(e_tot, r, w_sz)
                        if er1 > er0:
                            shadow[er0:er1].copy_(
                                ag_pad_buf[r * max_e : r * max_e + (er1 - er0)].to(shadow.dtype)
                            )
            p._gmoe_bf16_shadow = shadow  # type: ignore[attr-defined]
            if not p.is_inference() and launch_ver >= 0 and int(p._version) == launch_ver:
                p._gmoe_bf16_shadow_ver = launch_ver  # type: ignore[attr-defined]
                p._gmoe_shadow_from_ag = True  # type: ignore[attr-defined]
            else:
                p._gmoe_bf16_shadow_ver = -1  # type: ignore[attr-defined]
                p._gmoe_shadow_from_ag = False  # type: ignore[attr-defined]
            return shadow
        return self._ensure_expert_shadow(p)


# =============================================================================
# 4. Deterministic Multi-Rank ProcessGroup Simulator (Bit-Exact Parity Testing)
# =============================================================================


class _ImmediateWork:
    def wait(self) -> bool:
        return True


class SimulatedProcessGroup:
    """Deterministic in-process multi-rank collective simulator for verifying bit-exact DDP/ZeRO-1/GP parity."""

    def __init__(self, world_size: int):
        if int(world_size) <= 0:
            raise ValueError(f"Invalid world_size={world_size}")
        self.world_size = int(world_size)
        self._lock = threading.Lock()
        self._slot: dict[int, Any] = {}
        self._active_barrier = threading.Barrier(self.world_size)
        self._ranks = [_SimulatedRankPG(self, r) for r in range(self.world_size)]
        self._barriers: dict[str, list[Any]] = {}

    def rank_pg(self, rank: int) -> "_SimulatedRankPG":
        return self._ranks[rank]

    def run_all_ranks(self, fn: Callable[[int, "_SimulatedRankPG"], Any]) -> list[Any]:
        """Run lockstep multi-rank simulation using lightweight barrier-synchronized threads."""
        results: list[Any] = [None] * self.world_size
        errors: list[BaseException | None] = [None] * self.world_size
        barrier = threading.Barrier(self.world_size)
        self._active_barrier = barrier
        self._slot = {}
        self._lock = threading.Lock()

        def _worker(r: int):
            try:
                results[r] = fn(r, self._ranks[r])
            except BaseException as exc:
                errors[r] = exc
                barrier.abort()

        threads = [threading.Thread(target=_worker, args=(r,)) for r in range(self.world_size)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        for err in errors:
            if err is not None and not isinstance(err, threading.BrokenBarrierError):
                raise err
        for err in errors:
            if err is not None:
                raise err
        return results


class _SimulatedRankPG:
    def __init__(self, parent: SimulatedProcessGroup, rank: int):
        self.parent = parent
        self.rank = rank
        self.world_size = parent.world_size

    def all_reduce(self, tensor: torch.Tensor, async_op: bool = False):
        p = self.parent
        with p._lock:
            p._slot[self.rank] = tensor.clone()
        p._active_barrier.wait()
        # Deterministic fixed rank-order sum (0 + 1 + ... + W-1)
        acc = p._slot[0].clone()
        for r in range(1, self.world_size):
            acc = acc + p._slot[r]
        tensor.copy_(acc)
        p._active_barrier.wait()
        return _ImmediateWork() if async_op else None

    def reduce_scatter_tensor(self, out_shard: torch.Tensor, full_in: torch.Tensor, async_op: bool = False):
        p = self.parent
        with p._lock:
            p._slot[self.rank] = full_in.float().clone()
        p._active_barrier.wait()
        if int(full_in.shape[0]) == self.world_size * int(out_shard.shape[0]):
            s = int(out_shard.shape[0])
            e0, e1 = self.rank * s, (self.rank + 1) * s
        else:
            e0, e1 = expert_shard_range(int(full_in.shape[0]), self.rank, self.world_size)
        acc = p._slot[0][e0:e1].clone()
        for r in range(1, self.world_size):
            acc = acc + p._slot[r][e0:e1]
        acc = acc / float(self.world_size)
        out_shard.copy_(acc.to(out_shard.dtype))
        p._active_barrier.wait()
        return _ImmediateWork() if async_op else None

    def all_gather_into_tensor(self, full_out: torch.Tensor, local_in: torch.Tensor, async_op: bool = False):
        p = self.parent
        with p._lock:
            p._slot[self.rank] = local_in.clone()
        p._active_barrier.wait()
        equal_slices = all(
            int(full_out.shape[0]) == self.world_size * int(p._slot[r].shape[0])
            for r in range(self.world_size)
        )
        for r in range(self.world_size):
            if equal_slices:
                s = int(p._slot[r].shape[0])
                e0, e1 = r * s, (r + 1) * s
            else:
                e0, e1 = expert_shard_range(int(full_out.shape[0]), r, self.world_size)
            if e1 > e0:
                full_out[e0:e1].copy_(p._slot[r].to(full_out.dtype))
        p._active_barrier.wait()
        return _ImmediateWork() if async_op else None

    def all_to_all_single(
        self,
        out_t: torch.Tensor,
        in_t: torch.Tensor,
        output_split_sizes: list[int] | None = None,
        input_split_sizes: list[int] | None = None,
        async_op: bool = False,
    ):
        p = self.parent
        in_splits = (
            [int(s) for s in input_split_sizes]
            if input_split_sizes is not None
            else [int(in_t.shape[0]) // self.world_size] * self.world_size
        )
        out_splits = (
            [int(s) for s in output_split_sizes]
            if output_split_sizes is not None
            else [int(out_t.shape[0]) // self.world_size] * self.world_size
        )
        with p._lock:
            p._slot[self.rank] = (in_t.clone(), in_splits)
        p._active_barrier.wait()
        out_off = 0
        for src in range(self.world_size):
            src_t, src_in_splits = p._slot[src]
            src_off = sum(src_in_splits[: self.rank])
            cnt = src_in_splits[self.rank]
            if cnt != out_splits[src]:
                raise ValueError(
                    f"all_to_all_single split mismatch from rank {src} -> {self.rank}: "
                    f"sent {cnt} vs expected {out_splits[src]}"
                )
            if cnt > 0:
                if input_split_sizes is None and output_split_sizes is None and int(src_t.shape[0]) == self.world_size:
                    out_t[src].copy_(src_t[self.rank])
                else:
                    out_t[out_off : out_off + cnt].copy_(src_t[src_off : src_off + cnt])
            out_off += cnt
        p._active_barrier.wait()
        return _ImmediateWork() if async_op else None


# =============================================================================
# 5. Exact 8x B300 NVLink 5 (NCCL_NVLS_ENABLE=0) Analytical Scaling Model
# =============================================================================


@dataclass(frozen=True)
class EightB300ScalingReport:
    workload: str
    world_size: int
    gp_size: int
    dp_size: int
    nvlink_bus_gb_s: float
    single_gpu_step_ms: float
    single_gpu_opt_ms: float
    zero1_opt_ms: float
    gp_act_comm_mib_per_layer: float
    ep8_act_comm_mib_per_layer: float
    gp_vs_ep8_comm_reduction: float
    expert_rs_bf16_ms_per_layer: float
    expert_ag_bf16_ms_per_layer: float
    packed_counts_kib: float
    packed_counts_ms: float
    exposed_comm_ms: float
    projected_8xb300_step_ms: float
    projected_scaling_efficiency: float
    zero1_state_saved_gib_per_rank: float

    def __getitem__(self, key: str) -> Any:
        try:
            return getattr(self, key)
        except AttributeError as exc:
            raise KeyError(key) from exc

    def get(self, key: str, default: Any = None) -> Any:
        return getattr(self, key, default)

    def keys(self) -> tuple[str, ...]:
        return tuple(self.__dataclass_fields__.keys())


def model_8xb300_scaling(
    *,
    workload: str = "T128_GMoE_G4",
    single_gpu_step_ms: float = 95.0,
    single_gpu_opt_ms: float = 4.5,
    n_moe_layers: int = 12,
    tokens_per_rank: int = 32768,
    groups: int = 4,
    experts_per_group: int = 256,
    d_sub: int = 192,
    expert_ffn: int = 192,
    top_k: int = 8,
    act: str = "swiglu",
    world_size: int = 8,
    nvlink_bus_gb_s: float = 650.0,  # Measured walnut NCCL_NVLS_ENABLE=0 bus BW (617-673 GB/s per #1197)
) -> EightB300ScalingReport:
    """Compute exact 8x B300 ZeRO-1 + Group-Parallel (G=4 x DP2) + PackedCounts step-time model."""
    gp_size = min(groups, world_size) if (world_size % min(groups, world_size) == 0) else 1
    dp_size = world_size // gp_size
    w_mult = 3 if act == "swiglu" else 2
    expert_params_per_layer = groups * experts_per_group * w_mult * d_sub * expert_ffn
    total_expert_params = n_moe_layers * expert_params_per_layer

    # ZeRO-1 sharded AdamW cuts optimizer compute & HBM traffic linearly by world_size
    zero1_opt_ms = single_gpu_opt_ms / float(world_size)
    # 12 B/param state (FP32 master+m+v) saved on (W-1)/W fraction
    zero1_saved_gib = (total_expert_params * 12.0 * (world_size - 1) / world_size) / (1024.0 ** 3)

    # Activation comm per layer (BF16 = 2 B, 4 all-to-alls per MoE layer: fwd scatter+gather & bwd gather+scatter! #1716 #5):
    #   Single GP (G=4) all-to-all sends (G-1)/G of [T, G*d_sub] BF16 -> 4x per fwd+bwd layer
    gp_act_bytes = ((gp_size - 1) / max(gp_size, 1)) * tokens_per_rank * groups * d_sub * 2.0
    #   Single EP8 token all-to-all sends (7/8) of T * G * top_k * d_sub * 2B -> 4x per fwd+bwd layer
    ep8_act_bytes = ((world_size - 1) / float(world_size)) * tokens_per_rank * groups * top_k * d_sub * 2.0
    gp_mib = (4.0 * gp_act_bytes) / (1024.0 * 1024.0)
    ep8_mib = (4.0 * ep8_act_bytes) / (1024.0 * 1024.0)

    # Weight comm per layer (BF16 = 2 B) over DP/ZeRO-1 ring: (W-1)/W * bytes
    layer_w_bf16_bytes = expert_params_per_layer * 2.0
    rs_bytes = layer_w_bf16_bytes * (world_size - 1) / float(world_size)
    rs_ms_layer = (rs_bytes / (nvlink_bus_gb_s * 1e9)) * 1e3
    ag_ms_layer = rs_ms_layer

    # Packed last_counts single collective: [L, G, N'] int64
    packed_kib = (n_moe_layers * groups * experts_per_group * 8.0) / 1024.0
    packed_ms = 0.015 + (packed_kib * 1024.0 / (nvlink_bus_gb_s * 1e9)) * 1e3  # 15 us NCCL launch floor

    # Overlap accounting:
    # - Layer 1..L-1 reduce_scatter hidden behind adjacent layer bwd; only layer 0 tail rs_ms_layer exposed!
    # - Layer 1..L-1 all_gather hidden behind adjacent layer fwd; only layer 0 prefetch ag_ms_layer exposed!
    # - Packed counts all_reduce hidden behind backward (0 exposed)!
    # - GP All-to-All: 4 collectives per MoE layer (fwd scatter + fwd gather + bwd gather + bwd scatter! #1716 #6)
    gp_comm_ms_total = n_moe_layers * 4.0 * ((gp_act_bytes / (nvlink_bus_gb_s * 1e9)) * 1e3 + 0.012)
    exposed_comm = rs_ms_layer + ag_ms_layer + (gp_comm_ms_total if gp_size > 1 else 0.0)

    compute_ms = max(0.0, single_gpu_step_ms - single_gpu_opt_ms)
    proj_step_ms = compute_ms + zero1_opt_ms + exposed_comm
    eff = single_gpu_step_ms / max(proj_step_ms, 1e-9)

    return EightB300ScalingReport(
        workload=workload,
        world_size=world_size,
        gp_size=gp_size,
        dp_size=dp_size,
        nvlink_bus_gb_s=nvlink_bus_gb_s,
        single_gpu_step_ms=single_gpu_step_ms,
        single_gpu_opt_ms=single_gpu_opt_ms,
        zero1_opt_ms=zero1_opt_ms,
        gp_act_comm_mib_per_layer=gp_mib,
        ep8_act_comm_mib_per_layer=ep8_mib,
        gp_vs_ep8_comm_reduction=ep8_mib / max(gp_mib, 1e-9),
        expert_rs_bf16_ms_per_layer=rs_ms_layer,
        expert_ag_bf16_ms_per_layer=ag_ms_layer,
        packed_counts_kib=packed_kib,
        packed_counts_ms=packed_ms,
        exposed_comm_ms=exposed_comm,
        projected_8xb300_step_ms=proj_step_ms,
        projected_scaling_efficiency=min(1.0, eff),
        zero1_state_saved_gib_per_rank=zero1_saved_gib,
    )


estimate_8xb300_scaling = model_8xb300_scaling

__all__ = [
    "AsyncExpertCommOverlap",
    "EightB300ScalingReport",
    "GroupParallelGMoEDispatcher",
    "PackedCountsAllReducer",
    "SimulatedProcessGroup",
    "estimate_8xb300_scaling",
    "model_8xb300_scaling",
]
