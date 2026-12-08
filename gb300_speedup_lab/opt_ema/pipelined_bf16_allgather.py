"""Split-Phase Pipelined BF16 `all_gather` + Fused Apply-to-SendBuf + 1-Launch Triton Unpack (Milestone 2).

Implements Opt 1.2 (`speedup_optimizers_b300.md`):
  - **Bit-Exactness Proof under `autocast(bf16)` / `MXFP8`:**
    Owning rank `r` updates its full exact FP32 master weight `W_fp32` in-place and writes
    `bf16(W_fp32)` directly into the flat BF16 `send_buf` inside the optimizer apply kernel
    (`0.00 ms` pack!). Non-owning ranks `r' != r` receive `bf16(W_fp32)` via `all_gather_into_tensor`
    (halving NVLink wire traffic `2.0x`) and unpack to FP32 `fp32(bf16(W_fp32))` in a single
    flat-block-table Triton launch (`_unpack_to_fp32_ptrs_kernel`). Under `autocast(bf16)` /
    `MXFP8`, `bf16(fp32(bf16(W_fp32))) === bf16(W_fp32)` — exact 0-ULP bitwise identity across all
    ranks! Supports `comm_dtype=torch.float32` automatically for FP32 mode / eval / `ShardedPowerModelEMA`.
  - **Split-Phase Pipeline (`MLP` `65.2%` + `Attn` `34.8%`):**
    `SplitPhaseShardingPlan` partitions owned matrices into `mlp_plan` (`NorMuon` MLP/bridges) and
    `attn_plan` (`NorOKLS` mixers). `PipelinedHybridOptimizer.step_async()` fires `MLP` BF16
    `all_gather` the instant `mlp_opt` finishes (overlapping 100% behind `attn_opt`), fires `Attn`
    BF16 `all_gather` the instant `attn_opt` finishes (overlapping 100% behind `aux_opt` +
    `ShardedPowerModelEMA`), exposing only the final Attn unpack tail (`~0.09-0.25 ms`)!

Strictly read-only imports from `second_opt`; never modifies `b300_400m_scratch/`.
"""

from __future__ import annotations

import inspect
import time
import types
from dataclasses import dataclass, field
from typing import Any, Callable

import torch
import torch.distributed as dist
import torch.nn as nn

from second_opt.distributed import ShardingPlan
from second_opt.model import MatrixParamSpec, ParameterPartition
from second_opt.optimizers import CompositeMatrixOptimizer, _is_normuon_matrix_spec
from second_opt.optimizers.common import is_flat_contiguous
from second_opt.train import TIMING_KEYS, HybridOptimizer, _HOOK_KEYS

from gb300_speedup_lab.opt_ema.batched_sharded_ema import all_params_local_in_sharding

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False


_SYNC_BLOCK = 2048


if _HAS_TRITON:

    @triton.jit
    def _pack_fp32_ptrs_kernel(
        SendBuf_ptr,      # (chunk_numel,) BF16 or FP32 flat send buffer
        P_ptrs_ptr,       # (T,) int64 pointers to local owned FP32 params
        SendOffs_ptr,     # (T,) int64 starting offset in SendBuf_ptr per param
        Sizes_ptr,        # (T,) int64 numels
        BlkTIdx_ptr,      # (total_blocks,) int32 tensor index per CTA
        BlkOff_ptr,       # (total_blocks,) int64 element offset per CTA
        DST_BF16: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """1-launch flat-block-table FP32 -> BF16/FP32 pack into `send_buf`."""
        pid = tl.program_id(0).to(tl.int64)
        t_idx = tl.load(BlkTIdx_ptr + pid).to(tl.int64)
        start = tl.load(BlkOff_ptr + pid).to(tl.int64)
        n_el = tl.load(Sizes_ptr + t_idx)
        offs = start + tl.arange(0, BLOCK).to(tl.int64)
        mask = offs < n_el

        p_ptr = tl.load(P_ptrs_ptr + t_idx).to(tl.pointer_type(tl.float32))
        s_off = tl.load(SendOffs_ptr + t_idx)
        val = tl.load(p_ptr + offs, mask=mask, other=0.0)
        if DST_BF16:
            tl.store(SendBuf_ptr + s_off + offs, val.to(tl.bfloat16), mask=mask)
        else:
            tl.store(SendBuf_ptr + s_off + offs, val, mask=mask)

    @triton.jit
    def _unpack_to_fp32_ptrs_kernel(
        RecvBuf_ptr,      # (world_size * chunk_numel,) BF16 or FP32 flat recv buffer
        P_ptrs_ptr,       # (T,) int64 pointers to remote FP32 params
        RecvOffs_ptr,     # (T,) int64 starting offset in RecvBuf_ptr per param
        Sizes_ptr,        # (T,) int64 numels
        BlkTIdx_ptr,      # (total_blocks,) int32 tensor index per CTA
        BlkOff_ptr,       # (total_blocks,) int64 element offset per CTA
        SRC_BF16: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """1-launch flat-block-table BF16/FP32 -> FP32 unpack from `recv_buf` into remote params."""
        pid = tl.program_id(0).to(tl.int64)
        t_idx = tl.load(BlkTIdx_ptr + pid).to(tl.int64)
        start = tl.load(BlkOff_ptr + pid).to(tl.int64)
        n_el = tl.load(Sizes_ptr + t_idx)
        offs = start + tl.arange(0, BLOCK).to(tl.int64)
        mask = offs < n_el

        p_ptr = tl.load(P_ptrs_ptr + t_idx).to(tl.pointer_type(tl.float32))
        r_off = tl.load(RecvOffs_ptr + t_idx)
        val = tl.load(RecvBuf_ptr + r_off + offs, mask=mask, other=0.0)
        if SRC_BF16:
            val = val.to(tl.float32)
        tl.store(p_ptr + offs, val, mask=mask)

    # -------------------------------------------------------------------------
    # Fused Apply-to-`send_buf_bf16` Kernels (0.00 ms pack, zero extra HBM read!)
    # -------------------------------------------------------------------------

    @triton.jit
    def _okls_param_update_sendbuf_kernel(
        param_ptrs_ptr,
        U_ptr,
        G_ptr,
        cautious_scales_ptr,
        scalars_ptr,
        SendBuf_ptr,      # flat BF16 send buffer
        SendOffs_ptr,     # (K,) int64 offsets into SendBuf_ptr (<0 disables send write for slice)
        s_shape,
        n_per_mat,
        CAUTIOUS: tl.constexpr,
        CAUTIOUS_WD: tl.constexpr,
        IS_BF16: tl.constexpr,
        WRITE_SENDBUF: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """Fused OKLS param update + register-direct BF16 write to `send_buf`."""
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
        else:
            tl.store(p_ptr + offs, p_new, mask=mask)

        if WRITE_SENDBUF:
            s_off = tl.load(SendOffs_ptr + pid_b)
            if s_off >= 0:
                tl.store(SendBuf_ptr + s_off + offs, p_new.to(tl.bfloat16), mask=mask)

    @triton.jit
    def _muon_apply_contig_sendbuf_kernel(
        P_ptrs_ptr,
        G_ptrs_ptr,
        U_ptr,
        Scale_ptr,
        Caut_ptr,
        SendBuf_ptr,
        SendOffs_ptr,
        m,
        n,
        MN,
        wd_factor,
        neg_eff_lr,
        HAS_NORMUON: tl.constexpr,
        NORM_ROW: tl.constexpr,
        CAUTIOUS: tl.constexpr,
        CAUTIOUS_WD: tl.constexpr,
        WRITE_SENDBUF: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """Fused canonical Muon contig apply + register-direct BF16 write to `send_buf`."""
        pid_b = tl.program_id(0)
        pid_k = tl.program_id(1)
        offs = pid_b.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < MN

        p_ptr = tl.load(P_ptrs_ptr + pid_k).to(tl.pointer_type(tl.float32))
        slice_off = pid_k.to(tl.int64) * MN

        pv = tl.load(p_ptr + offs, mask=mask, other=0.0)
        uv = tl.load(U_ptr + slice_off + offs, mask=mask, other=0.0).to(tl.float32)
        if HAS_NORMUON:
            if NORM_ROW:
                idx_v = offs // n
                sv = tl.load(Scale_ptr + pid_k.to(tl.int64) * m + idx_v, mask=mask, other=1.0)
            else:
                idx_v = offs - (offs // n) * n
                sv = tl.load(Scale_ptr + pid_k.to(tl.int64) * n + idx_v, mask=mask, other=1.0)
            uv = uv * sv
        if CAUTIOUS:
            g_ptr = tl.load(G_ptrs_ptr + pid_k).to(tl.pointer_type(tl.float32))
            gv = tl.load(g_ptr + offs, mask=mask, other=0.0)
            c_sc = tl.load(Caut_ptr + pid_k)
            uv = tl.where((uv * gv) > 0.0, uv * c_sc, 0.0)
        if CAUTIOUS_WD:
            eff_wd = tl.where((uv * pv) > 0.0, wd_factor, 1.0)
        else:
            eff_wd = wd_factor
        p_new = pv * eff_wd + neg_eff_lr * uv
        tl.store(p_ptr + offs, p_new, mask=mask)
        if WRITE_SENDBUF:
            s_off = tl.load(SendOffs_ptr + pid_k)
            if s_off >= 0:
                tl.store(SendBuf_ptr + s_off + offs, p_new.to(tl.bfloat16), mask=mask)

    @triton.jit
    def _muon_apply_trans_sendbuf_kernel(
        P_ptrs_ptr,
        G_ptrs_ptr,
        U_ptr,
        Scale_ptr,
        Caut_ptr,
        SendBuf_ptr,
        SendOffs_ptr,
        m,
        n,
        mn,
        wd_factor,
        neg_eff_lr,
        HAS_NORMUON: tl.constexpr,
        CAUTIOUS: tl.constexpr,
        CAUTIOUS_WD: tl.constexpr,
        WRITE_SENDBUF: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        """Fused canonical Muon transposed apply + register-direct BF16 write to `send_buf`."""
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        pid_k = tl.program_id(2)

        rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask = (rm[:, None] < m) & (rn[None, :] < n)

        p_ptr = tl.load(P_ptrs_ptr + pid_k).to(tl.pointer_type(tl.float32))
        slice_off = pid_k.to(tl.int64) * mn
        u_base = U_ptr + slice_off

        u_tile_t = tl.load(
            u_base + rn[:, None].to(tl.int64) * m + rm[None, :].to(tl.int64),
            mask=tl.trans(mask),
            other=0.0,
        ).to(tl.float32)
        u_tile = tl.trans(u_tile_t)

        if HAS_NORMUON:
            s_m = tl.load(
                Scale_ptr + pid_k.to(tl.int64) * m + rm.to(tl.int64),
                mask=rm < m,
                other=1.0,
            )
            u_tile = u_tile * s_m[:, None]

        flat_offs = rm[:, None].to(tl.int64) * n + rn[None, :].to(tl.int64)
        if CAUTIOUS:
            g_ptr = tl.load(G_ptrs_ptr + pid_k).to(tl.pointer_type(tl.float32))
            g_tile = tl.load(g_ptr + flat_offs, mask=mask, other=0.0)
            c_sc = tl.load(Caut_ptr + pid_k)
            u_tile = tl.where((u_tile * g_tile) > 0.0, u_tile * c_sc, 0.0)

        p_ptrs = p_ptr + flat_offs
        pv = tl.load(p_ptrs, mask=mask, other=0.0)
        if CAUTIOUS_WD:
            eff_wd = tl.where((u_tile * pv) > 0.0, wd_factor, 1.0)
        else:
            eff_wd = wd_factor
        p_new = pv * eff_wd + neg_eff_lr * u_tile
        tl.store(p_ptrs, p_new, mask=mask)
        if WRITE_SENDBUF:
            s_off = tl.load(SendOffs_ptr + pid_k)
            if s_off >= 0:
                tl.store(SendBuf_ptr + s_off + flat_offs, p_new.to(tl.bfloat16), mask=mask)

    @triton.jit
    def _sb_unpack_apply_sendbuf_kernel(
        P_ptrs_ptr,
        U_canon_ptr,
        Scale_flat_ptr,
        V_offs_ptr,
        Orig_m_ptr,
        Orig_n_ptr,
        Trans_ptr,
        Norm_row_ptr,
        ScaleFac_ptr,
        Scalars_ptr,      # (3,) FP32: [lr, wd_factor, inv_bc2]
        SendBuf_ptr,      # flat BF16 send buffer
        SendOffs_ptr,     # (K,) int64 offsets into SendBuf_ptr (<0 skips)
        R,
        C,
        HAS_NORMUON: tl.constexpr,
        CAUTIOUS_WD: tl.constexpr,
        WRITE_SENDBUF: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """Super-bucket Pass 3c apply + register-direct BF16 write to `send_buf`."""
        pid_r = tl.program_id(0)
        pid_c = tl.program_id(1)
        pid_k = tl.program_id(2).to(tl.int64)

        m_k = tl.load(Orig_m_ptr + pid_k)
        n_k = tl.load(Orig_n_ptr + pid_k)
        is_tr = tl.load(Trans_ptr + pid_k)
        r_k = tl.where(is_tr != 0, n_k, m_k)
        c_k = tl.where(is_tr != 0, m_k, n_k)

        if (pid_r * BLOCK >= r_k) | (pid_c * BLOCK >= c_k):
            return

        rr = pid_r * BLOCK + tl.arange(0, BLOCK)
        cc = pid_c * BLOCK + tl.arange(0, BLOCK)
        in_mask = (rr[:, None] < r_k) & (cc[None, :] < c_k)

        u_base = U_canon_ptr + pid_k * (tl.full((), R, tl.int64) * tl.full((), C, tl.int64))
        u_tile = tl.load(
            u_base + rr[:, None].to(tl.int64) * C + cc[None, :].to(tl.int64),
            mask=in_mask,
            other=0.0,
        ).to(tl.float32)

        if HAS_NORMUON:
            v_off = tl.load(V_offs_ptr + pid_k)
            norm_row = tl.load(Norm_row_ptr + pid_k)
            reduce_r = (is_tr != 0) | (norm_row == 0)
            if reduce_r:
                s_c = tl.load(Scale_flat_ptr + v_off + cc, mask=cc < c_k, other=1.0)
                u_tile = u_tile * s_c[None, :]
            else:
                s_r = tl.load(Scale_flat_ptr + v_off + rr, mask=rr < r_k, other=1.0)
                u_tile = u_tile * s_r[:, None]

        lr = tl.load(Scalars_ptr + 0)
        wd_factor = tl.load(Scalars_ptr + 1)
        scale_fac = tl.load(ScaleFac_ptr + pid_k)
        neg_eff_lr = -(lr * scale_fac)
        p_ptr = tl.load(P_ptrs_ptr + pid_k).to(tl.pointer_type(tl.float32))
        s_off = tl.load(SendOffs_ptr + pid_k) if WRITE_SENDBUF else tl.full((), -1, tl.int64)

        if is_tr != 0:
            u_orig = tl.trans(u_tile)
            p_mask = (cc[:, None] < m_k) & (rr[None, :] < n_k)
            flat_offs = cc[:, None].to(tl.int64) * n_k + rr[None, :].to(tl.int64)
            pv = tl.load(p_ptr + flat_offs, mask=p_mask, other=0.0)
            if CAUTIOUS_WD:
                eff_wd = tl.where((u_orig * pv) > 0.0, wd_factor, 1.0)
            else:
                eff_wd = wd_factor
            p_new = pv * eff_wd + neg_eff_lr * u_orig
            tl.store(p_ptr + flat_offs, p_new, mask=p_mask)
            if WRITE_SENDBUF:
                if s_off >= 0:
                    tl.store(SendBuf_ptr + s_off + flat_offs, p_new.to(tl.bfloat16), mask=p_mask)
        else:
            flat_offs = rr[:, None].to(tl.int64) * n_k + cc[None, :].to(tl.int64)
            pv = tl.load(p_ptr + flat_offs, mask=in_mask, other=0.0)
            if CAUTIOUS_WD:
                eff_wd = tl.where((u_tile * pv) > 0.0, wd_factor, 1.0)
            else:
                eff_wd = wd_factor
            p_new = pv * eff_wd + neg_eff_lr * u_tile
            tl.store(p_ptr + flat_offs, p_new, mask=in_mask)
            if WRITE_SENDBUF:
                if s_off >= 0:
                    tl.store(SendBuf_ptr + s_off + flat_offs, p_new.to(tl.bfloat16), mask=in_mask)


def _build_sync_block_schedule(
    sizes: list[int],
    block: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    t_indices: list[int] = []
    elem_offs: list[int] = []
    for idx, n_el in enumerate(sizes):
        if n_el <= 0:
            continue
        n_blk = (n_el + block - 1) // block
        t_indices.extend([idx] * n_blk)
        elem_offs.extend(range(0, n_blk * block, block))
    sizes_dev = torch.tensor(sizes, device=device, dtype=torch.int64)
    blk_tidx_dev = torch.tensor(t_indices, device=device, dtype=torch.int32)
    blk_off_dev = torch.tensor(elem_offs, device=device, dtype=torch.int64)
    return sizes_dev, blk_tidx_dev, blk_off_dev, len(t_indices)


@dataclass
class _PhaseBucketPlan:
    """Flat BF16/FP32 `send_buf` & `recv_buf` + 1-launch Triton pack/unpack tables for one phase."""

    comm_dtype: torch.dtype
    device: torch.device
    chunk_numel: int
    world_size: int
    send_buf: torch.Tensor
    recv_buf: torch.Tensor
    local_params: list[nn.Parameter]
    send_views: list[torch.Tensor]
    send_offsets: dict[int, int]
    remote_params: list[nn.Parameter]
    recv_views: list[torch.Tensor]
    pad_slice: torch.Tensor | None

    # 1-launch Triton pack tables (local owned FP32 params -> send_buf)
    can_triton_pack: bool = False
    local_p_ptrs_dev: torch.Tensor | None = None
    local_offs_dev: torch.Tensor | None = None
    local_sizes_dev: torch.Tensor | None = None
    local_blk_tidx_dev: torch.Tensor | None = None
    local_blk_off_dev: torch.Tensor | None = None
    local_total_blocks: int = 0
    cached_local_ptrs: tuple[int, ...] = ()

    # 1-launch Triton unpack tables (recv_buf -> remote FP32 params)
    can_triton_unpack: bool = False
    remote_p_ptrs_dev: torch.Tensor | None = None
    remote_offs_dev: torch.Tensor | None = None
    remote_sizes_dev: torch.Tensor | None = None
    remote_blk_tidx_dev: torch.Tensor | None = None
    remote_blk_off_dev: torch.Tensor | None = None
    remote_total_blocks: int = 0
    cached_remote_ptrs: tuple[int, ...] = ()


class PipelinedAsyncSyncHandle:
    """Async handle executing 1-launch Triton BF16/FP32 -> FP32 unpack upon `.wait()`."""

    def __init__(
        self,
        pending: list[tuple[Any, _PhaseBucketPlan]],
        *,
        block_size: int = _SYNC_BLOCK,
    ) -> None:
        self._pending = pending
        self._block_size = int(block_size)
        self._waited = False

    @torch.no_grad()
    def wait(self) -> None:
        if self._waited:
            return
        self._waited = True
        for work, plan in self._pending:
            if work is not None:
                work.wait()
            if not plan.remote_params:
                continue
            if plan.can_triton_unpack and _HAS_TRITON and plan.remote_total_blocks > 0:
                cur_ptrs = tuple(p.data_ptr() for p in plan.remote_params)
                assert plan.remote_p_ptrs_dev is not None
                if cur_ptrs != plan.cached_remote_ptrs:
                    plan.remote_p_ptrs_dev.copy_(
                        torch.tensor(cur_ptrs, device=plan.device, dtype=torch.int64)
                    )
                    plan.cached_remote_ptrs = cur_ptrs
                assert (
                    plan.remote_offs_dev is not None
                    and plan.remote_sizes_dev is not None
                    and plan.remote_blk_tidx_dev is not None
                    and plan.remote_blk_off_dev is not None
                )
                _unpack_to_fp32_ptrs_kernel[(plan.remote_total_blocks,)](
                    plan.recv_buf,
                    plan.remote_p_ptrs_dev,
                    plan.remote_offs_dev,
                    plan.remote_sizes_dev,
                    plan.remote_blk_tidx_dev,
                    plan.remote_blk_off_dev,
                    SRC_BF16=(plan.comm_dtype == torch.bfloat16),
                    BLOCK=self._block_size,
                    num_warps=8,
                )
            else:
                remote_views = [p.data.view(-1) for p in plan.remote_params]
                if plan.recv_buf.dtype == remote_views[0].dtype:
                    torch._foreach_copy_(remote_views, plan.recv_views)
                else:
                    for dst, src in zip(remote_views, plan.recv_views):
                        dst.copy_(src)


class _PhaseSyncEngine:
    """Manages flat BF16/FP32 sync buffers & 1-launch Triton pack/unpack for one phase (MLP or Attn)."""

    def __init__(
        self,
        name: str,
        rank: int,
        world_size: int,
        specs_by_rank: list[list[MatrixParamSpec]],
        *,
        all_gather_op: Callable[[torch.Tensor, torch.Tensor, Any, bool], Any] | None = None,
        block_size: int = _SYNC_BLOCK,
    ) -> None:
        self.name = name
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.specs_by_rank = specs_by_rank
        self._all_gather_op = all_gather_op
        self._block_size = int(block_size)
        self._plans: dict[tuple[torch.dtype, torch.device], _PhaseBucketPlan] = {}
        self.last_wire_rx_bytes: int = 0
        self.total_wire_rx_bytes: int = 0

    @property
    def is_empty(self) -> bool:
        return not any(self.specs_by_rank)

    def get_or_build_plan(self, comm_dtype: torch.dtype) -> _PhaseBucketPlan | None:
        if self.is_empty:
            return None
        rank_lists = [[spec.param for spec in specs] for specs in self.specs_by_rank]
        rank_counts = [sum(p.numel() for p in plist) for plist in rank_lists]
        chunk_numel = max(rank_counts)
        if chunk_numel == 0:
            return None

        sample_param = next(p for plist in rank_lists if plist for p in plist)
        dev = sample_param.device
        key = (comm_dtype, dev)
        cached = self._plans.get(key)
        if cached is not None and cached.chunk_numel == chunk_numel:
            return cached

        send_buf = torch.empty(chunk_numel, dtype=comm_dtype, device=dev)
        recv_buf = torch.empty(self.world_size * chunk_numel, dtype=comm_dtype, device=dev)

        send_views: list[torch.Tensor] = []
        local_params: list[nn.Parameter] = []
        send_offsets: dict[int, int] = {}
        local_offs_list: list[int] = []
        offset = 0
        for p in rank_lists[self.rank]:
            n = p.numel()
            send_views.append(send_buf[offset : offset + n])
            local_params.append(p)
            send_offsets[id(p)] = offset
            local_offs_list.append(offset)
            offset += n

        pad_slice = send_buf[offset:] if offset < chunk_numel else None
        if pad_slice is not None:
            pad_slice.zero_()

        recv_views: list[torch.Tensor] = []
        remote_params: list[nn.Parameter] = []
        remote_offs_list: list[int] = []
        for r, plist in enumerate(rank_lists):
            if r == self.rank:
                continue
            cur = r * chunk_numel
            for p in plist:
                n = p.numel()
                recv_views.append(recv_buf[cur : cur + n])
                remote_params.append(p)
                remote_offs_list.append(cur)
                cur += n

        can_triton_pack = bool(
            _HAS_TRITON
            and dev.type == "cuda"
            and comm_dtype in (torch.bfloat16, torch.float32)
            and local_params
            and all(p.dtype == torch.float32 and is_flat_contiguous(p) for p in local_params)
        )
        local_p_ptrs_dev = local_offs_dev = local_sizes_dev = None
        local_blk_tidx_dev = local_blk_off_dev = None
        local_total_blocks = 0
        cached_local_ptrs: tuple[int, ...] = ()
        if can_triton_pack:
            cached_local_ptrs = tuple(p.data_ptr() for p in local_params)
            local_p_ptrs_dev = torch.tensor(cached_local_ptrs, device=dev, dtype=torch.int64)
            local_offs_dev = torch.tensor(local_offs_list, device=dev, dtype=torch.int64)
            (
                local_sizes_dev,
                local_blk_tidx_dev,
                local_blk_off_dev,
                local_total_blocks,
            ) = _build_sync_block_schedule([p.numel() for p in local_params], self._block_size, dev)

        can_triton_unpack = bool(
            _HAS_TRITON
            and dev.type == "cuda"
            and comm_dtype in (torch.bfloat16, torch.float32)
            and remote_params
            and all(p.dtype == torch.float32 and is_flat_contiguous(p) for p in remote_params)
        )
        remote_p_ptrs_dev = remote_offs_dev = remote_sizes_dev = None
        remote_blk_tidx_dev = remote_blk_off_dev = None
        remote_total_blocks = 0
        cached_remote_ptrs: tuple[int, ...] = ()
        if can_triton_unpack:
            cached_remote_ptrs = tuple(p.data_ptr() for p in remote_params)
            remote_p_ptrs_dev = torch.tensor(cached_remote_ptrs, device=dev, dtype=torch.int64)
            remote_offs_dev = torch.tensor(remote_offs_list, device=dev, dtype=torch.int64)
            (
                remote_sizes_dev,
                remote_blk_tidx_dev,
                remote_blk_off_dev,
                remote_total_blocks,
            ) = _build_sync_block_schedule([p.numel() for p in remote_params], self._block_size, dev)

        plan = _PhaseBucketPlan(
            comm_dtype=comm_dtype,
            device=dev,
            chunk_numel=chunk_numel,
            world_size=self.world_size,
            send_buf=send_buf,
            recv_buf=recv_buf,
            local_params=local_params,
            send_views=send_views,
            send_offsets=send_offsets,
            remote_params=remote_params,
            recv_views=recv_views,
            pad_slice=pad_slice,
            can_triton_pack=can_triton_pack,
            local_p_ptrs_dev=local_p_ptrs_dev,
            local_offs_dev=local_offs_dev,
            local_sizes_dev=local_sizes_dev,
            local_blk_tidx_dev=local_blk_tidx_dev,
            local_blk_off_dev=local_blk_off_dev,
            local_total_blocks=local_total_blocks,
            cached_local_ptrs=cached_local_ptrs,
            can_triton_unpack=can_triton_unpack,
            remote_p_ptrs_dev=remote_p_ptrs_dev,
            remote_offs_dev=remote_offs_dev,
            remote_sizes_dev=remote_sizes_dev,
            remote_blk_tidx_dev=remote_blk_tidx_dev,
            remote_blk_off_dev=remote_blk_off_dev,
            remote_total_blocks=remote_total_blocks,
            cached_remote_ptrs=cached_remote_ptrs,
        )
        self._plans[key] = plan
        return plan

    @torch.no_grad()
    def pack(self, plan: _PhaseBucketPlan) -> None:
        if not plan.local_params:
            return
        if plan.can_triton_pack and _HAS_TRITON and plan.local_total_blocks > 0:
            cur_ptrs = tuple(p.data_ptr() for p in plan.local_params)
            assert plan.local_p_ptrs_dev is not None
            if cur_ptrs != plan.cached_local_ptrs:
                plan.local_p_ptrs_dev.copy_(
                    torch.tensor(cur_ptrs, device=plan.device, dtype=torch.int64)
                )
                plan.cached_local_ptrs = cur_ptrs
            assert (
                plan.local_offs_dev is not None
                and plan.local_sizes_dev is not None
                and plan.local_blk_tidx_dev is not None
                and plan.local_blk_off_dev is not None
            )
            _pack_fp32_ptrs_kernel[(plan.local_total_blocks,)](
                plan.send_buf,
                plan.local_p_ptrs_dev,
                plan.local_offs_dev,
                plan.local_sizes_dev,
                plan.local_blk_tidx_dev,
                plan.local_blk_off_dev,
                DST_BF16=(plan.comm_dtype == torch.bfloat16),
                BLOCK=self._block_size,
                num_warps=8,
            )
        else:
            local_views = [p.data.view(-1) for p in plan.local_params]
            if plan.send_buf.dtype == local_views[0].dtype:
                torch._foreach_copy_(plan.send_views, local_views)
            else:
                for dst, src in zip(plan.send_views, local_views):
                    dst.copy_(src)

    @torch.no_grad()
    def sync_async(
        self,
        *,
        comm_dtype: torch.dtype = torch.bfloat16,
        already_packed: bool = False,
        group: dist.ProcessGroup | None = None,
    ) -> PipelinedAsyncSyncHandle:
        if self.world_size <= 1:
            return PipelinedAsyncSyncHandle([], block_size=self._block_size)
        if self._all_gather_op is None and not dist.is_initialized():
            return PipelinedAsyncSyncHandle([], block_size=self._block_size)

        plan = self.get_or_build_plan(comm_dtype)
        if plan is None:
            return PipelinedAsyncSyncHandle([], block_size=self._block_size)

        if not already_packed:
            self.pack(plan)

        rx_bytes = (self.world_size - 1) * plan.chunk_numel * plan.send_buf.element_size()
        self.last_wire_rx_bytes = rx_bytes
        self.total_wire_rx_bytes += rx_bytes

        if self._all_gather_op is not None:
            work = self._all_gather_op(plan.recv_buf, plan.send_buf, group, True)
        else:
            work = dist.all_gather_into_tensor(
                plan.recv_buf, plan.send_buf, group=group, async_op=True
            )
        return PipelinedAsyncSyncHandle([(work, plan)], block_size=self._block_size)


class SplitPhaseShardingPlan:
    """Drop-in `ShardingPlan` wrapper adding split-phase (`MLP` + `Attn`) BF16/FP32 pipelined sync.

    Preserves 100% of `ShardingPlan`'s public interface (`owned_specs`, `owned_params`, `all_specs`,
    `owner_of`, `specs_by_rank`, `rank`, `world_size`, `sync_parameters`, `sync_parameters_async`)
    while exposing:
      - `sync_mlp_async(comm_dtype=torch.bfloat16, already_packed=...)`
      - `sync_attn_async(comm_dtype=torch.bfloat16, already_packed=...)`
      - `get_send_buf_and_offsets(phase, params, comm_dtype=torch.bfloat16)` for fused apply kernels!
    """

    _sync_parameters_covers_gmoe_expert_sharding = True

    def __init__(
        self,
        base_plan: ShardingPlan,
        *,
        default_comm_dtype: torch.dtype = torch.bfloat16,
        route_fn: Callable[[MatrixParamSpec], bool] = _is_normuon_matrix_spec,
        all_gather_op: Callable[[torch.Tensor, torch.Tensor, Any, bool], Any] | None = None,
        block_size: int = _SYNC_BLOCK,
    ) -> None:
        self.base_plan = base_plan
        self.rank = int(base_plan.rank)
        self.world_size = int(base_plan.world_size)
        self.specs_by_rank = base_plan.specs_by_rank
        self.owner_of = base_plan.owner_of
        self._aux_conv_owner_of: dict[int, int] | None = None
        self._aux_conv_sharding: Any = None
        self._gmoe_expert_owner_of: dict[int, int] | None = None
        self._gmoe_expert_sharding: Any = None
        self.default_comm_dtype = default_comm_dtype
        self._route_fn = route_fn
        self._all_gather_op = all_gather_op
        self._block_size = int(block_size)

        mlp_by_rank = [[s for s in specs if route_fn(s)] for specs in self.specs_by_rank]
        attn_by_rank = [[s for s in specs if not route_fn(s)] for specs in self.specs_by_rank]

        self.mlp_engine = _PhaseSyncEngine(
            "mlp",
            self.rank,
            self.world_size,
            mlp_by_rank,
            all_gather_op=all_gather_op,
            block_size=block_size,
        )
        self.attn_engine = _PhaseSyncEngine(
            "attn",
            self.rank,
            self.world_size,
            attn_by_rank,
            all_gather_op=all_gather_op,
            block_size=block_size,
        )
        self.full_engine = _PhaseSyncEngine(
            "full",
            self.rank,
            self.world_size,
            self.specs_by_rank,
            all_gather_op=all_gather_op,
            block_size=block_size,
        )

    @property
    def aux_conv_owner_of(self) -> dict[int, int] | None:
        # #1088/#1173 [P1]: Cycle-safe forwarding of `aux_conv_owner_of` from wrapped `base_plan` unless overridden.
        if self._aux_conv_owner_of is not None:
            return self._aux_conv_owner_of
        seen: set[int] = {id(self)}
        cur: Any = self.base_plan
        while cur is not None and id(cur) not in seen:
            seen.add(id(cur))
            d = getattr(cur, "__dict__", None)
            if isinstance(d, dict):
                if "_aux_conv_owner_of" in d and d["_aux_conv_owner_of"] is not None:
                    return d["_aux_conv_owner_of"]
                if "aux_conv_owner_of" in d and d["aux_conv_owner_of"] is not None:
                    return d["aux_conv_owner_of"]
            if not isinstance(cur, SplitPhaseShardingPlan):
                return getattr(cur, "aux_conv_owner_of", None)
            cur = getattr(cur, "base_plan", None)
        return None

    @aux_conv_owner_of.setter
    def aux_conv_owner_of(self, val: dict[int, int] | None) -> None:
        self._aux_conv_owner_of = val

    @property
    def aux_conv_sharding(self) -> Any:
        if self._aux_conv_sharding is not None:
            return self._aux_conv_sharding
        seen: set[int] = {id(self)}
        cur: Any = self.base_plan
        while cur is not None and id(cur) not in seen:
            seen.add(id(cur))
            d = getattr(cur, "__dict__", None)
            if isinstance(d, dict):
                if "_aux_conv_sharding" in d and d["_aux_conv_sharding"] is not None:
                    return d["_aux_conv_sharding"]
                if "aux_conv_sharding" in d and d["aux_conv_sharding"] is not None:
                    return d["aux_conv_sharding"]
            if not isinstance(cur, SplitPhaseShardingPlan):
                return getattr(cur, "aux_conv_sharding", None)
            cur = getattr(cur, "base_plan", None)
        return None

    @aux_conv_sharding.setter
    def aux_conv_sharding(self, val: Any) -> None:
        self._aux_conv_sharding = val

    @property
    def gmoe_expert_owner_of(self) -> dict[int, int] | None:
        if self._gmoe_expert_owner_of is not None:
            return self._gmoe_expert_owner_of
        seen: set[int] = {id(self)}
        cur: Any = self.base_plan
        while cur is not None and id(cur) not in seen:
            seen.add(id(cur))
            d = getattr(cur, "__dict__", None)
            if isinstance(d, dict):
                if "_gmoe_expert_owner_of" in d and d["_gmoe_expert_owner_of"] is not None:
                    return d["_gmoe_expert_owner_of"]
                if "gmoe_expert_owner_of" in d and d["gmoe_expert_owner_of"] is not None:
                    return d["gmoe_expert_owner_of"]
            if not isinstance(cur, SplitPhaseShardingPlan):
                return getattr(cur, "gmoe_expert_owner_of", None)
            cur = getattr(cur, "base_plan", None)
        return None

    @gmoe_expert_owner_of.setter
    def gmoe_expert_owner_of(self, val: dict[int, int] | None) -> None:
        self._gmoe_expert_owner_of = val

    @property
    def gmoe_expert_sharding(self) -> Any:
        if self._gmoe_expert_sharding is not None:
            return self._gmoe_expert_sharding
        seen: set[int] = {id(self)}
        cur: Any = self.base_plan
        while cur is not None and id(cur) not in seen:
            seen.add(id(cur))
            d = getattr(cur, "__dict__", None)
            if isinstance(d, dict):
                if "_gmoe_expert_sharding" in d and d["_gmoe_expert_sharding"] is not None:
                    return d["_gmoe_expert_sharding"]
                if "gmoe_expert_sharding" in d and d["gmoe_expert_sharding"] is not None:
                    return d["gmoe_expert_sharding"]
            if not isinstance(cur, SplitPhaseShardingPlan):
                return getattr(cur, "gmoe_expert_sharding", None)
            cur = getattr(cur, "base_plan", None)
        return None

    @gmoe_expert_sharding.setter
    def gmoe_expert_sharding(self, val: Any) -> None:
        self._gmoe_expert_sharding = val

    @property
    def owned_specs(self) -> list[MatrixParamSpec]:
        return self.base_plan.owned_specs

    @property
    def owned_params(self) -> list[nn.Parameter]:
        return self.base_plan.owned_params

    @property
    def all_specs(self) -> list[MatrixParamSpec]:
        return self.base_plan.all_specs

    def rank_numel(self, r: int) -> int:
        return self.base_plan.rank_numel(r)

    def is_uniform_numel(self) -> bool:
        return self.base_plan.is_uniform_numel()

    @property
    def total_wire_rx_bytes(self) -> int:
        return (
            self.mlp_engine.total_wire_rx_bytes
            + self.attn_engine.total_wire_rx_bytes
            + self.full_engine.total_wire_rx_bytes
        )

    def get_send_buf_and_offsets(
        self,
        phase: str,
        params: list[nn.Parameter],
        *,
        comm_dtype: torch.dtype | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, bool] | None:
        """Return `(send_buf, offsets_dev, all_matched)` for fusing apply-to-sendbuf."""
        dt = self.default_comm_dtype if comm_dtype is None else comm_dtype
        if phase == "mlp":
            engine = self.mlp_engine
        elif phase == "attn":
            engine = self.attn_engine
        else:
            engine = self.full_engine

        plan = engine.get_or_build_plan(dt)
        if plan is None:
            return None
        offs = [plan.send_offsets.get(id(p), -1) for p in params]
        all_matched = all(o >= 0 for o in offs)
        offs_dev = torch.tensor(offs, device=plan.device, dtype=torch.int64)
        return plan.send_buf, offs_dev, all_matched

    @torch.no_grad()
    def sync_mlp_async(
        self,
        *,
        comm_dtype: torch.dtype | None = None,
        already_packed: bool = False,
        group: dist.ProcessGroup | None = None,
    ) -> PipelinedAsyncSyncHandle:
        dt = self.default_comm_dtype if comm_dtype is None else comm_dtype
        return self.mlp_engine.sync_async(
            comm_dtype=dt, already_packed=already_packed, group=group
        )

    @torch.no_grad()
    def sync_attn_async(
        self,
        *,
        comm_dtype: torch.dtype | None = None,
        already_packed: bool = False,
        group: dist.ProcessGroup | None = None,
    ) -> PipelinedAsyncSyncHandle:
        dt = self.default_comm_dtype if comm_dtype is None else comm_dtype
        return self.attn_engine.sync_async(
            comm_dtype=dt, already_packed=already_packed, group=group
        )

    @torch.no_grad()
    def sync_parameters_async(
        self,
        group: dist.ProcessGroup | None = None,
        *,
        comm_dtype: torch.dtype | None = None,
        already_packed: bool = False,
    ) -> PipelinedAsyncSyncHandle:
        dt = self.default_comm_dtype if comm_dtype is None else comm_dtype
        return self.full_engine.sync_async(
            comm_dtype=dt, already_packed=already_packed, group=group
        )

    @torch.no_grad()
    def sync_parameters(
        self,
        group: dist.ProcessGroup | None = None,
        *,
        comm_dtype: torch.dtype = torch.float32,
    ) -> None:
        """Full synchronous parameter sync (defaults to exact FP32 for eval / EMA / checkpoint)."""
        self.sync_parameters_async(group=group, comm_dtype=comm_dtype, already_packed=False).wait()
        gmoe_sh = self.gmoe_expert_sharding
        if gmoe_sh is not None and gmoe_sh is not self and int(getattr(gmoe_sh, "world_size", 1)) > 1:
            if getattr(gmoe_sh, "_all_gather_op", None) is None and self._all_gather_op is not None:
                gmoe_sh._all_gather_op = self._all_gather_op
            sync_fn = gmoe_sh.sync_parameters
            if "comm_dtype" in inspect.signature(sync_fn).parameters:
                sync_fn(group=group, comm_dtype=comm_dtype)
            else:
                sync_fn(group=group)


def attach_fused_sendbuf_to_muon(
    mlp_opt: Any,
    split_sharding: SplitPhaseShardingPlan,
    *,
    phase: str = "mlp",
) -> bool:
    """Attach fused apply-to-`send_buf_bf16` write onto a `MuonOptimizer`/`NorMuonOptimizer`."""
    from second_opt.optimizers.muon import (
        _muon_cautious_count_contig_kernel,
        _muon_cautious_count_trans_kernel,
        _sb_normuon_vema_kernel,
        _sb_normuon_vmean_kernel,
    )

    if split_sharding.default_comm_dtype != torch.bfloat16 or not _HAS_TRITON:
        return False

    # Prefer upstream native `set_fused_sendbuf` (present on `ed592bc+` MuonOptimizer) unless
    # M3 canonical CG (`_canonical_cg_enabled`) already replaced `mlp_opt.step`!
    set_native = getattr(mlp_opt, "set_fused_sendbuf", None)
    if callable(set_native) and not getattr(mlp_opt, "_canonical_cg_enabled", False):
        set_native(split_sharding, phase=phase)
        mlp_opt._last_step_packed_sendbuf = False
        if not getattr(mlp_opt, "_native_sendbuf_flag_shimmed", False):
            orig_native_step = mlp_opt.step

            @torch.no_grad()
            def _muon_step_sync_packed_flag(self: Any, closure: Any = None) -> dict[str, float]:
                ret = orig_native_step(closure=closure)
                self._last_step_packed_sendbuf = bool(
                    getattr(self, "_sendbuf_packed_this_step", False)
                )
                return ret

            mlp_opt.step = types.MethodType(_muon_step_sync_packed_flag, mlp_opt)
            mlp_opt._native_sendbuf_flag_shimmed = True
        return True

    mlp_opt._sendbuf_sharding = split_sharding
    mlp_opt._sendbuf_phase = phase
    mlp_opt._sendbuf_cache = {}
    mlp_opt._last_step_packed_sendbuf = False

    # Invalidate any pre-existing CUDAGraphs so they capture the fused sendbuf apply kernel
    for plan in getattr(mlp_opt, "_group_plans", {}).values():
        plan.cg_graph = None
        plan.cg_phase_graphs = None
        plan.cg_key = None

    orig_apply_slice = mlp_opt._run_apply_slice
    orig_launch_sb_apply = mlp_opt._launch_sb_apply
    orig_sb_fallback = mlp_opt._step_superbucket_fallback
    mlp_opt._sendbuf_captured_graph_ids = set()
    mlp_opt._sendbuf_packed_params_this_step = 0

    def _get_sendbuf_entry(self: Any, key: int, params: list[nn.Parameter]) -> tuple[torch.Tensor, torch.Tensor, bool] | None:
        cached = self._sendbuf_cache.get(key)
        p_ids = tuple(id(p) for p in params)
        if cached is not None and cached[0] == p_ids:
            return cached[1]
        res = self._sendbuf_sharding.get_send_buf_and_offsets(
            self._sendbuf_phase, params, comm_dtype=torch.bfloat16
        )
        self._sendbuf_cache[key] = (p_ids, res)
        return res

    def _run_apply_slice_sendbuf(
        self: Any,
        bucket: Any,
        sub: Any,
        lr: float,
        wd_factor: float,
        active_mask: list[bool] | None,
    ) -> None:
        can_triton = active_mask is None and self._can_use_triton_apply(sub)
        sb_entry = _get_sendbuf_entry(self, id(sub), sub.params) if can_triton else None
        if not can_triton or sb_entry is None or not sb_entry[2]:
            self._last_step_packed_sendbuf = False
            orig_apply_slice(bucket, sub, lr, wd_factor, active_mask)
            return

        eff_lr = lr * sub.scale_factor
        u_canon = bucket.out_buf[sub.bucket_slice]
        scale_vec = self._update_normuon_scales(sub, u_canon, active_mask) if self.normuon else None

        if self.cautious:
            from second_opt.optimizers.common import same_flat_layout

            grads_opt = [p.grad for p in sub.params]
            if not (
                sub.g_ptrs_dev is not None
                and all(
                    g is not None and g.dtype == torch.float32 and same_flat_layout(p, g)
                    for p, g in zip(sub.params, grads_opt)
                )
            ):
                self._last_step_packed_sendbuf = False
                orig_apply_slice(bucket, sub, lr, wd_factor, active_mask)
                return
            cur_g_ptrs = tuple(g.data_ptr() for g in grads_opt if g is not None)
            sub.cached_g_ptrs = self._refresh_ptr_table(
                cur_g_ptrs, sub.cached_g_ptrs, sub.g_ptrs_dev, sub.g_ptrs_cpu
            )

        assert sub.p_ptrs_dev is not None
        cur_p_ptrs = tuple(p.data_ptr() for p in sub.params)
        sub.cached_p_ptrs = self._refresh_ptr_table(
            cur_p_ptrs, sub.cached_p_ptrs, sub.p_ptrs_dev, sub.p_ptrs_cpu
        )
        k_sub = len(sub.params)
        mn = sub.m * sub.n
        g_ptrs_arg = sub.g_ptrs_dev if (self.cautious and sub.g_ptrs_dev is not None) else sub.p_ptrs_dev
        scale_arg = scale_vec if scale_vec is not None else sub.M_buf
        caut_arg = sub.cautious_buf if (self.cautious and sub.cautious_buf is not None) else sub.M_buf

        if self.cautious:
            assert sub.cautious_buf is not None and sub.g_ptrs_dev is not None
            sub.cautious_buf.zero_()
            if sub.transposed:
                _muon_cautious_count_trans_kernel[
                    (triton.cdiv(sub.m, 64), triton.cdiv(sub.n, 64), k_sub)
                ](
                    u_canon,
                    sub.g_ptrs_dev,
                    sub.cautious_buf,
                    sub.m,
                    sub.n,
                    mn,
                    BLOCK_M=64,
                    BLOCK_N=64,
                    num_warps=8,
                )
            else:
                _muon_cautious_count_contig_kernel[(triton.cdiv(mn, 1024), k_sub)](
                    u_canon,
                    sub.g_ptrs_dev,
                    sub.cautious_buf,
                    mn,
                    BLOCK=1024,
                    num_warps=8,
                )
            sub.cautious_buf.div_(float(mn)).clamp_min_(1e-3).reciprocal_()

        send_buf, send_offs_dev, _ = sb_entry
        if sub.transposed:
            _muon_apply_trans_sendbuf_kernel[
                (triton.cdiv(sub.m, 64), triton.cdiv(sub.n, 64), k_sub)
            ](
                sub.p_ptrs_dev,
                g_ptrs_arg,
                u_canon,
                scale_arg,
                caut_arg,
                send_buf,
                send_offs_dev,
                sub.m,
                sub.n,
                mn,
                wd_factor,
                -eff_lr,
                HAS_NORMUON=self.normuon,
                CAUTIOUS=self.cautious,
                CAUTIOUS_WD=self.cautious_wd,
                WRITE_SENDBUF=True,
                BLOCK_M=64,
                BLOCK_N=64,
                num_warps=8,
            )
        else:
            block = 1024
            _muon_apply_contig_sendbuf_kernel[(triton.cdiv(mn, block), k_sub)](
                sub.p_ptrs_dev,
                g_ptrs_arg,
                u_canon,
                scale_arg,
                caut_arg,
                send_buf,
                send_offs_dev,
                sub.m,
                sub.n,
                mn,
                wd_factor,
                -eff_lr,
                HAS_NORMUON=self.normuon,
                NORM_ROW=sub.norm_row_wise,
                CAUTIOUS=self.cautious,
                CAUTIOUS_WD=self.cautious_wd,
                WRITE_SENDBUF=True,
                BLOCK=block,
                num_warps=8,
            )
        self._sendbuf_packed_params_this_step += k_sub

    def _launch_sb_apply_sendbuf(self: Any, plan: Any) -> None:
        assert plan.cg_scalars_dev is not None
        # Validate ALL super-buckets upfront before launching ANY kernel (prevents partial double-update!)
        sb_entries: list[tuple[torch.Tensor, torch.Tensor, bool]] = []
        for sb in plan.super_buckets:
            entry = _get_sendbuf_entry(self, id(sb), sb.params)
            if entry is None or not entry[2]:
                self._last_step_packed_sendbuf = False
                orig_launch_sb_apply(plan)
                return
            sb_entries.append(entry)

        for sb, (send_buf, send_offs_dev, _) in zip(plan.super_buckets, sb_entries):
            scale_arg = sb.Scale_flat if (self.normuon and sb.Scale_flat is not None) else sb.M_flat
            if self.normuon:
                _sb_normuon_vmean_kernel[(triton.cdiv(sb.max_vlen, 64), sb.count)](
                    sb.out_buf,
                    sb.V_mean_flat,
                    sb.v_offs_dev,
                    sb.v_len_dev,
                    sb.orig_m_dev,
                    sb.orig_n_dev,
                    sb.trans_dev,
                    sb.norm_row_dev,
                    sb.R,
                    sb.C,
                    BLOCK_V=64,
                    BLOCK_J=64,
                    num_warps=4,
                )
                _sb_normuon_vema_kernel[(sb.count,)](
                    sb.V_mean_flat,
                    sb.V_flat,
                    sb.Scale_flat,
                    sb.v_offs_dev,
                    sb.v_len_dev,
                    plan.cg_scalars_dev,
                    self.beta2,
                    self.normuon_eps,
                    BLOCK_V=1024,
                    num_warps=4,
                )
            _sb_unpack_apply_sendbuf_kernel[(triton.cdiv(sb.R, 64), triton.cdiv(sb.C, 64), sb.count)](
                sb.p_ptrs_dev,
                sb.out_buf,
                scale_arg,
                sb.v_offs_dev,
                sb.orig_m_dev,
                sb.orig_n_dev,
                sb.trans_dev,
                sb.norm_row_dev,
                sb.scale_fac_dev,
                plan.cg_scalars_dev,
                send_buf,
                send_offs_dev,
                sb.R,
                sb.C,
                HAS_NORMUON=self.normuon,
                CAUTIOUS_WD=self.cautious_wd,
                WRITE_SENDBUF=True,
                BLOCK=64,
                num_warps=8,
            )
            self._sendbuf_packed_params_this_step += sb.count

    def _sb_fallback_clear_flag(self: Any, *args: Any, **kwargs: Any) -> Any:
        self._last_step_packed_sendbuf = False
        self._sendbuf_used_fallback = True
        return orig_sb_fallback(*args, **kwargs)

    orig_step = mlp_opt.step

    @torch.no_grad()
    def _step_track_sendbuf(self: Any, closure: Any = None) -> dict[str, float]:
        # Default False (pessimistic!); only set True if sendbuf kernels or sendbuf-captured CG ran for ALL params
        self._last_step_packed_sendbuf = False
        self._sendbuf_used_fallback = False
        self._sendbuf_packed_params_this_step = 0
        expected_total = sum(len(g["params"]) for g in self.param_groups)
        ret = orig_step(closure=closure)

        if self._sendbuf_used_fallback or expected_total == 0:
            self._last_step_packed_sendbuf = False
            self._sendbuf_packed_this_step = False
            return ret

        # Record any CUDAGraph captured during this step when sendbuf kernels packed all params
        if self._sendbuf_packed_params_this_step == expected_total:
            self._last_step_packed_sendbuf = True
            self._sendbuf_packed_this_step = True
            for pl in getattr(self, "_group_plans", {}).values():
                if pl.cg_graph is not None:
                    self._sendbuf_captured_graph_ids.add(id(pl.cg_graph))
                if pl.cg_phase_graphs is not None:
                    self._sendbuf_captured_graph_ids.add(id(pl.cg_phase_graphs[2]))
            return ret

        # Check if a sendbuf-captured CUDAGraph replayed cleanly across all groups on this step
        if self._sendbuf_packed_params_this_step == 0 and getattr(self, "_group_plans", None):
            all_replayed_sendbuf_cg = all(
                (pl.cg_graph is not None and id(pl.cg_graph) in self._sendbuf_captured_graph_ids)
                or (
                    pl.cg_phase_graphs is not None
                    and id(pl.cg_phase_graphs[2]) in self._sendbuf_captured_graph_ids
                )
                for pl in self._group_plans.values()
            )
            self._last_step_packed_sendbuf = all_replayed_sendbuf_cg
            self._sendbuf_packed_this_step = all_replayed_sendbuf_cg
        return ret

    mlp_opt._run_apply_slice = types.MethodType(_run_apply_slice_sendbuf, mlp_opt)
    mlp_opt._launch_sb_apply = types.MethodType(_launch_sb_apply_sendbuf, mlp_opt)
    mlp_opt._step_superbucket_fallback = types.MethodType(_sb_fallback_clear_flag, mlp_opt)
    # If M3 canonical CG is already enabled, its `_step_with_canonical_cg` natively tracks
    # `_last_step_packed_sendbuf` across canonical CG & super-bucket groups; do not double-wrap!
    if not getattr(mlp_opt, "_canonical_cg_enabled", False):
        mlp_opt.step = types.MethodType(_step_track_sendbuf, mlp_opt)
    return True


def attach_fused_sendbuf_to_okls(
    attn_opt: Any,
    split_sharding: SplitPhaseShardingPlan,
    *,
    phase: str = "attn",
) -> bool:
    """Attach fused apply-to-`send_buf_bf16` write onto an `OKLSOptimizer` instance."""
    import second_opt.optimizers.okls as _okls_mod

    if split_sharding.default_comm_dtype != torch.bfloat16 or not _HAS_TRITON:
        return False

    # Prefer upstream native `set_fused_sendbuf` (present on `ed592bc+` OKLSOptimizer)
    # to avoid global module monkeypatching and support steady_mono_graph natively.
    set_native = getattr(attn_opt, "set_fused_sendbuf", None)
    if callable(set_native):
        set_native(split_sharding, phase=phase)
        attn_opt._last_step_packed_sendbuf = False
        if not getattr(attn_opt, "_native_sendbuf_flag_shimmed", False):
            orig_native_step = attn_opt.step

            @torch.no_grad()
            def _step_sync_packed_flag(self: Any, closure: Any = None) -> dict[str, float]:
                ret = orig_native_step(closure=closure)
                self._last_step_packed_sendbuf = bool(
                    getattr(self, "_sendbuf_packed_this_step", False)
                )
                return ret

            attn_opt.step = types.MethodType(_step_sync_packed_flag, attn_opt)
            attn_opt._native_sendbuf_flag_shimmed = True
        return True

    attn_opt._sendbuf_sharding = split_sharding
    attn_opt._sendbuf_phase = phase
    attn_opt._sendbuf_cache = {}
    attn_opt._last_step_packed_sendbuf = False
    attn_opt._sendbuf_captured_apply_graph_ids = set()

    # Invalidate pre-existing steady CUDAGraphs so apply graph captures sendbuf kernel
    for plan in getattr(attn_opt, "_group_plans", {}).values():
        plan.steady_graphs = None
        plan.steady_graph_meta = None

    orig_step = attn_opt.step
    orig_fused_update = _okls_mod.fused_okls_param_update_

    @torch.no_grad()
    def _okls_step_with_sendbuf(self: Any, closure: Any = None) -> dict[str, float]:
        can_all = all(
            p.grad is not None and p.is_cuda and p.dtype == torch.float32 and p.is_contiguous()
            for g in self.param_groups
            for p in g["params"]
        )
        self._last_step_packed_sendbuf = False
        if not can_all:
            return orig_step(closure=closure)

        # Snapshot pre-step steady-graph eligibility per plan so refresh steps NEVER falsely claim CG replay!
        plans_before = list(getattr(self, "_group_plans", {}).values())
        all_plans_eligible_for_cg_replay = bool(plans_before) and all(
            pl.step > 0
            and not pl.force_refresh
            and (self.decomp_mode != "it_cancels" or (pl.step % self.refresh_freq != 0))
            and not any(db.dt >= self.refresh_freq for db in pl.dim_buckets)
            and not any(db.has_degenerate_anchor for db in pl.dim_buckets)
            and pl.steady_graphs is not None
            and id(pl.steady_graphs[2]) in self._sendbuf_captured_apply_graph_ids
            for pl in plans_before
        )

        # Resolve expected bucket param lists for this OKLS instance
        packed_count = [0]
        expected_total = sum(len(g["params"]) for g in self.param_groups)

        def _intercept_update(
            params: list[nn.Parameter],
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
        ) -> None:
            key = tuple(id(p) for p in params)
            sb_entry = self._sendbuf_cache.get(key)
            if sb_entry is None:
                sb_entry = self._sendbuf_sharding.get_send_buf_and_offsets(
                    self._sendbuf_phase, params, comm_dtype=torch.bfloat16
                )
                self._sendbuf_cache[key] = sb_entry
            K = len(params)
            n_per_mat = int(U.numel() // K) if K > 0 else 0
            use_caut = bool(cautious and G is not None and cautious_scales is not None)
            if (
                sb_entry is not None
                and sb_entry[2]
                and K > 0
                and n_per_mat > 0
                and U.is_cuda
                and U.dtype == torch.float32
                and U.is_contiguous()
                and param_ptrs is not None
                and param_ptrs.is_cuda
                and (all_fp32 or all_bf16)
                and all(p.is_contiguous() for p in params)
            ):
                send_buf, send_offs_dev, _ = sb_entry
                block = 1024
                grid = (triton.cdiv(n_per_mat, block), K)
                g_arg = G if use_caut and G is not None else U
                cs_arg = cautious_scales if use_caut and cautious_scales is not None else scalars_buf
                _okls_param_update_sendbuf_kernel[grid](
                    param_ptrs,
                    U,
                    g_arg,
                    cs_arg,
                    scalars_buf,
                    send_buf,
                    send_offs_dev,
                    s_shape=float(s_shape),
                    n_per_mat=n_per_mat,
                    CAUTIOUS=use_caut,
                    CAUTIOUS_WD=bool(cautious_wd),
                    IS_BF16=all_bf16,
                    WRITE_SENDBUF=True,
                    BLOCK=block,
                    num_warps=4,
                )
                packed_count[0] += K
                return
            orig_fused_update(
                params,
                param_ptrs,
                U,
                scalars_buf,
                s_shape,
                all_fp32=all_fp32,
                all_bf16=all_bf16,
                G=G,
                cautious_scales=cautious_scales,
                cautious=cautious,
                cautious_wd=cautious_wd,
            )

        _okls_mod.fused_okls_param_update_ = _intercept_update  # type: ignore[assignment]
        try:
            ret = orig_step(closure=closure)
            if packed_count[0] == expected_total:
                # Eager or CUDAGraph-capture step wrote all params via _okls_param_update_sendbuf_kernel
                self._last_step_packed_sendbuf = True
                for pl in getattr(self, "_group_plans", {}).values():
                    if pl.steady_graphs is not None:
                        self._sendbuf_captured_apply_graph_ids.add(id(pl.steady_graphs[2]))
            elif packed_count[0] == 0 and all_plans_eligible_for_cg_replay:
                # True steady CUDAGraph replay of a sendbuf-captured apply graph
                self._last_step_packed_sendbuf = True
            else:
                # Partial fallback or refresh fallback -> force safe pack() before all_gather!
                self._last_step_packed_sendbuf = False
            return ret
        finally:
            _okls_mod.fused_okls_param_update_ = orig_fused_update  # type: ignore[assignment]

    attn_opt.step = types.MethodType(_okls_step_with_sendbuf, attn_opt)
    return True


class PipelinedHybridOptimizer(HybridOptimizer):
    """Drop-in `HybridOptimizer` with split-phase pipelined BF16 `all_gather` + fused apply-to-sendbuf.

    Execution schedule (overlapping NVLink transfers behind compute):
      1. Run `mlp_opt.step()` (with fused BF16 write to `mlp_plan.send_buf` -> `0.00 ms` pack).
      2. Immediately fire `mlp_handle = sharding.sync_mlp_async(already_packed=...)` (`65.2%` of bytes).
      3. Run `attn_opt.step()` (overlapped with `MLP` `all_gather`; fused BF16 write to `attn_plan.send_buf`).
      4. Immediately fire `attn_handle = sharding.sync_attn_async(already_packed=...)` (`34.8%` of bytes).
      5. Run `aux_opt.step()` (overlapped with `Attn` `all_gather`).
      6. Complete `mlp_handle.wait()` (1-launch BF16->FP32 Triton unpack).
      7. Optionally run `ema.update(ema_step)` (Sharded EMA touches only local owned+aux params -> 0 race!).
      8. Complete `attn_handle.wait()` (1-launch BF16->FP32 Triton unpack — only tiny exposed tail!).
    """

    def __init__(
        self,
        base_optimizer: HybridOptimizer,
        split_sharding: SplitPhaseShardingPlan | None = None,
        *,
        comm_dtype: torch.dtype = torch.bfloat16,
        fuse_apply_to_sendbuf: bool = True,
        all_gather_op: Callable[[torch.Tensor, torch.Tensor, Any, bool], Any] | None = None,
    ) -> None:
        if split_sharding is None and base_optimizer.sharding is not None:
            if isinstance(base_optimizer.sharding, SplitPhaseShardingPlan):
                split_sharding = base_optimizer.sharding
            else:
                split_sharding = SplitPhaseShardingPlan(
                    base_optimizer.sharding,
                    default_comm_dtype=comm_dtype,
                    all_gather_op=all_gather_op,
                )

        super().__init__(
            matrix_opt=base_optimizer.matrix_opt,
            aux_opt=base_optimizer.aux_opt,
            partition=base_optimizer.partition,
            sharding=split_sharding,  # type: ignore[arg-type]
            shard_optimizer=base_optimizer.shard_optimizer,
            handles_own_sync=base_optimizer.handles_own_sync,
        )
        # #1208 [P2] #4: Preserve base_optimizer's profile_timings flag instead of re-enabling CUDA events!
        if hasattr(base_optimizer, "profile_timings"):
            self.profile_timings = bool(base_optimizer.profile_timings)
        self.split_sharding: SplitPhaseShardingPlan | None = split_sharding
        self.comm_dtype: torch.dtype = comm_dtype
        self._mlp_sendbuf_fused: bool = False
        self._attn_sendbuf_fused: bool = False

        if (
            fuse_apply_to_sendbuf
            and split_sharding is not None
            and comm_dtype == torch.bfloat16
            and isinstance(self.matrix_opt, CompositeMatrixOptimizer)
        ):
            if self.matrix_opt.mlp_opt is not None:
                self._mlp_sendbuf_fused = attach_fused_sendbuf_to_muon(
                    self.matrix_opt.mlp_opt, split_sharding, phase="mlp"
                )
            if self.matrix_opt.attn_opt is not None:
                self._attn_sendbuf_fused = attach_fused_sendbuf_to_okls(
                    self.matrix_opt.attn_opt, split_sharding, phase="attn"
                )

    def on_precision_switch(self, *args: Any, **kwargs: Any) -> int:
        refreshed = 0
        for sub in (self.matrix_opt, self.aux_opt):
            if sub is None:
                continue
            fn = getattr(sub, "on_precision_switch", None) or getattr(sub, "request_refresh", None)
            if callable(fn):
                res = fn(*args, **kwargs)
                if isinstance(res, int):
                    refreshed += res
        return refreshed

    request_refresh = on_precision_switch

    def _can_split_phase(self) -> bool:
        return (
            self.split_sharding is not None
            and isinstance(self.matrix_opt, CompositeMatrixOptimizer)
            and self.matrix_opt.mlp_opt is not None
            and self.matrix_opt.attn_opt is not None
        )

    def _ema_safe_for_early_overlap(self, ema: Any) -> bool:
        """#988 [P1] #2 & #1054/#1088 [P1] #3: Allow early EMA before gather completion ONLY when EVERY
        exposed tracking list (`_local_param_objs` AND `_tracked_params`) has 100% locally owned params
        across trunk, `aux_conv_owner_of`, `aux_conv_sharding`, and wrapped `base_plan`."""
        if ema is None or not bool(getattr(ema, "is_sharded", False)):
            return False
        if not bool(getattr(ema, "_strict_local_ownership", True)):
            return False
        sh = self.split_sharding
        if sh is None or int(getattr(sh, "world_size", 1)) <= 1:
            return True
        tracked_lists: list[Any] = []
        for attr in ("_local_param_objs", "_tracked_params"):
            lst = getattr(ema, attr, None)
            if lst is not None:
                tracked_lists.append(lst)
        if not tracked_lists:
            return False
        return all_params_local_in_sharding(sh, tracked_lists)

    def step_async(
        self,
        *,
        ema: Any = None,
        ema_step: int | None = None,
        ema_progress: float | None = None,
        ema_prox_gamma: float = 0.0,
        defer_trunk_wait: bool = False,
    ) -> Callable[[], dict[str, float]]:
        use_cuda = torch.cuda.is_available()
        do_sync = bool(
            self.shard_optimizer
            and self.split_sharding is not None
            and self.split_sharding.world_size > 1
            and not self.handles_own_sync
        )

        run_ema_here = ema is not None and ema_step is not None and float(ema_prox_gamma) <= 0.0
        ema_early_safe = bool(run_ema_here and self._ema_safe_for_early_overlap(ema))

        def _ema_progress_spec(ema_obj: Any) -> tuple[str, tuple[Any, ...]]:
            """Resolve exact `ema.update` signature, filling intervening defaults for positional-only `progress` (#1117 [P2] #3)."""
            upd = getattr(ema_obj, "update", None)
            upd_key = getattr(upd, "__func__", upd)
            cached_p = getattr(self, "_pipelined_ema_prog_cache", None)
            if isinstance(cached_p, tuple) and len(cached_p) == 3 and cached_p[0] is ema_obj and cached_p[1] is upd_key:
                return cached_p[2]
            spec: tuple[str, tuple[Any, ...]] = ("none", ())
            try:
                params = list(inspect.signature(ema_obj.update).parameters.values())
                for idx, p in enumerate(params):
                    if p.name == "progress":
                        if p.kind == inspect.Parameter.POSITIONAL_ONLY:
                            if idx >= 1 and all(
                                q.default is not inspect.Parameter.empty for q in params[1:idx]
                            ):
                                spec = ("pos", tuple(q.default for q in params[1:idx]))
                            else:
                                spec = ("none", ())
                        else:
                            spec = ("kw", ())
                        break
                    if p.kind == inspect.Parameter.VAR_KEYWORD:
                        spec = ("kw", ())
                        break
            except (TypeError, ValueError):
                spec = ("none", ())
            self._pipelined_ema_prog_cache = (ema_obj, upd_key, spec)  # type: ignore[attr-defined]
            return spec

        def _invoke_ema() -> None:
            assert ema is not None and ema_step is not None
            # #1054/#1088/#1117 [P2]: Bind actual signature (keyword OR arbitrary-position positional-only
            # `progress`) and NEVER catch `TypeError` around `ema.update(...)` so internal TypeErrors never double-update!
            if ema_progress is not None:
                mode, prefix_defaults = _ema_progress_spec(ema)
                if mode == "kw":
                    ema.update(ema_step, progress=ema_progress)
                    return
                if mode == "pos":
                    ema.update(ema_step, *prefix_defaults, ema_progress)
                    return
            ema.update(ema_step)

        if not self._can_split_phase() or not do_sync or defer_trunk_wait:
            # #988 [P1] #2 & #1088/#1117 [P2]: Delegate with `ema=None` whenever `run_ema_here` so native
            # `HybridOptimizer.step_async` can neither overlap unproven EMAs nor double-invoke on TypeError,
            # and merge measured `ema_ms` into the returned resolver dict!
            if run_ema_here:
                eff_defer = False if (do_sync and not ema_early_safe) else defer_trunk_wait
                resolve_super = super().step_async(
                    ema=None,
                    ema_step=None,
                    ema_progress=None,
                    ema_prox_gamma=ema_prox_gamma,
                    defer_trunk_wait=eff_defer,
                )
                ema_evs_fb: tuple[torch.cuda.Event, torch.cuda.Event] | None = None
                ema_ms_cpu: float | None = None
                has_cuda_p = bool(
                    use_cuda and any(p.is_cuda for g in self.param_groups for p in g["params"])
                )
                want_ev = bool(getattr(self, "profile_timings", False))
                use_cuda_ev = bool(
                    has_cuda_p and want_ev and not torch.cuda.is_current_stream_capturing()
                )

                def _run_ema_timed(stream: Any = None) -> None:
                    nonlocal ema_evs_fb, ema_ms_cpu
                    if use_cuda_ev:
                        st = stream if stream is not None else torch.cuda.current_stream()
                        e0 = torch.cuda.Event(enable_timing=True)
                        e1 = torch.cuda.Event(enable_timing=True)
                        e0.record(st)
                        _invoke_ema()
                        e1.record(st)
                        ema_evs_fb = (e0, e1)
                    elif not has_cuda_p:
                        te0 = time.perf_counter()
                        _invoke_ema()
                        ema_ms_cpu = (time.perf_counter() - te0) * 1000.0
                    else:
                        _invoke_ema()

                if getattr(self, "_trunk_pending", False):
                    if do_sync and not ema_early_safe:
                        self.wait_trunk_ready(zero_matrix_grads=False)
                        _run_ema_timed()
                    elif getattr(self, "_opt_stream", None) is not None and torch.cuda.is_available():
                        with torch.cuda.stream(self._opt_stream):
                            _run_ema_timed(self._opt_stream)
                            if getattr(self, "_ev_trunk_ready", None) is not None:
                                self._ev_trunk_ready.record(self._opt_stream)
                    else:
                        self.wait_trunk_ready(zero_matrix_grads=False)
                        _run_ema_timed()
                else:
                    _run_ema_timed()

                def _resolve_with_ema() -> dict[str, float]:
                    out = resolve_super()
                    if isinstance(out, dict):
                        if ema_evs_fb is not None:
                            if not ema_evs_fb[1].query():
                                ema_evs_fb[1].synchronize()
                            out["ema_ms"] = float(ema_evs_fb[0].elapsed_time(ema_evs_fb[1]))
                        elif ema_ms_cpu is not None:
                            out["ema_ms"] = float(ema_ms_cpu)
                    return out

                return _resolve_with_ema
            return super().step_async(
                ema=ema,
                ema_step=ema_step,
                ema_progress=ema_progress,
                ema_prox_gamma=ema_prox_gamma,
                defer_trunk_wait=defer_trunk_wait,
            )

        assert self.split_sharding is not None
        assert isinstance(self.matrix_opt, CompositeMatrixOptimizer)
        mlp_opt = self.matrix_opt.mlp_opt
        attn_opt = self.matrix_opt.attn_opt
        assert mlp_opt is not None and attn_opt is not None

        ema_is_sharded = ema_early_safe

        if not use_cuda:
            timings: dict[str, float] = {k: 0.0 for k in TIMING_KEYS}
            t0 = time.perf_counter()
            ret_mlp = mlp_opt.step()
            mlp_ms = (time.perf_counter() - t0) * 1000.0
            ts0 = time.perf_counter()
            mlp_handle = self.split_sharding.sync_mlp_async(
                comm_dtype=self.comm_dtype,
                already_packed=bool(getattr(mlp_opt, "_last_step_packed_sendbuf", False)),
            )
            timings["sync_ms"] += (time.perf_counter() - ts0) * 1000.0

            t1 = time.perf_counter()
            ret_attn = attn_opt.step()
            attn_ms = (time.perf_counter() - t1) * 1000.0
            ts1 = time.perf_counter()
            attn_handle = self.split_sharding.sync_attn_async(
                comm_dtype=self.comm_dtype,
                already_packed=bool(getattr(attn_opt, "_last_step_packed_sendbuf", False)),
            )
            timings["sync_ms"] += (time.perf_counter() - ts1) * 1000.0

            if self.aux_opt is not None:
                ta0 = time.perf_counter()
                self.aux_opt.step()
                timings["aux_ms"] = (time.perf_counter() - ta0) * 1000.0

            tw0 = time.perf_counter()
            mlp_handle.wait()
            timings["sync_ms"] += (time.perf_counter() - tw0) * 1000.0
            if run_ema_here and ema_is_sharded:
                te0 = time.perf_counter()
                _invoke_ema()
                timings["ema_ms"] = (time.perf_counter() - te0) * 1000.0
            tw1 = time.perf_counter()
            attn_handle.wait()
            timings["sync_ms"] += (time.perf_counter() - tw1) * 1000.0
            if run_ema_here and not ema_is_sharded:
                te0 = time.perf_counter()
                _invoke_ema()
                timings["ema_ms"] = (time.perf_counter() - te0) * 1000.0

            for ret, fallback_ms in ((ret_mlp, mlp_ms), (ret_attn, attn_ms)):
                if isinstance(ret, dict) and any(
                    k in ret for k in ("stats_ms", "decomp_ms", "apply_ms")
                ):
                    for k in ("stats_ms", "decomp_ms", "apply_ms"):
                        if k in ret:
                            timings[k] += float(ret[k])
                else:
                    timings["apply_ms"] += fallback_ms
            return lambda: timings

        # CUDA Split-Phase Pipelined Path (#1208 [P2] #5 & #1213 [P2] #2: allocate ZERO events when
        # `profile_timings=False` or capturing; synchronize every recorded pair before `.elapsed_time()`!)
        want_ev = bool(
            getattr(self, "profile_timings", False) and not torch.cuda.is_current_stream_capturing()
        )
        m_evs: tuple[torch.cuda.Event, torch.cuda.Event] | None = None
        p_mlp_evs: tuple[torch.cuda.Event, torch.cuda.Event] | None = None
        a_opt_evs: tuple[torch.cuda.Event, torch.cuda.Event] | None = None
        p_attn_evs: tuple[torch.cuda.Event, torch.cuda.Event] | None = None
        aux_evs: tuple[torch.cuda.Event, torch.cuda.Event] | None = None
        w_mlp_evs: tuple[torch.cuda.Event, torch.cuda.Event] | None = None
        ema_evs: tuple[torch.cuda.Event, torch.cuda.Event] | None = None
        w_attn_evs: tuple[torch.cuda.Event, torch.cuda.Event] | None = None

        # Phase 1: MLP step + immediate MLP BF16 all_gather launch
        if want_ev:
            m0 = torch.cuda.Event(enable_timing=True)
            m1 = torch.cuda.Event(enable_timing=True)
            m0.record()
            ret_mlp = mlp_opt.step()
            m1.record()
            m_evs = (m0, m1)

            p_mlp0 = torch.cuda.Event(enable_timing=True)
            p_mlp1 = torch.cuda.Event(enable_timing=True)
            p_mlp0.record()
            mlp_handle = self.split_sharding.sync_mlp_async(
                comm_dtype=self.comm_dtype,
                already_packed=bool(getattr(mlp_opt, "_last_step_packed_sendbuf", False)),
            )
            p_mlp1.record()
            p_mlp_evs = (p_mlp0, p_mlp1)
        else:
            ret_mlp = mlp_opt.step()
            mlp_handle = self.split_sharding.sync_mlp_async(
                comm_dtype=self.comm_dtype,
                already_packed=bool(getattr(mlp_opt, "_last_step_packed_sendbuf", False)),
            )

        # Phase 2: Attn step (overlaps MLP all_gather!) + immediate Attn BF16 all_gather launch
        if want_ev:
            a_opt0 = torch.cuda.Event(enable_timing=True)
            a_opt1 = torch.cuda.Event(enable_timing=True)
            a_opt0.record()
            ret_attn = attn_opt.step()
            a_opt1.record()
            a_opt_evs = (a_opt0, a_opt1)

            p_attn0 = torch.cuda.Event(enable_timing=True)
            p_attn1 = torch.cuda.Event(enable_timing=True)
            p_attn0.record()
            attn_handle = self.split_sharding.sync_attn_async(
                comm_dtype=self.comm_dtype,
                already_packed=bool(getattr(attn_opt, "_last_step_packed_sendbuf", False)),
            )
            p_attn1.record()
            p_attn_evs = (p_attn0, p_attn1)
        else:
            ret_attn = attn_opt.step()
            attn_handle = self.split_sharding.sync_attn_async(
                comm_dtype=self.comm_dtype,
                already_packed=bool(getattr(attn_opt, "_last_step_packed_sendbuf", False)),
            )

        # Phase 3: aux_opt step (overlaps Attn all_gather!)
        if self.aux_opt is not None:
            if want_ev:
                ax0 = torch.cuda.Event(enable_timing=True)
                ax1 = torch.cuda.Event(enable_timing=True)
                ax0.record()
                self.aux_opt.step()
                ax1.record()
                aux_evs = (ax0, ax1)
            else:
                self.aux_opt.step()

        # Phase 4: MLP unpack + optional ShardedEMA overlap (only if sharded!) + Attn unpack
        if want_ev:
            w_mlp0 = torch.cuda.Event(enable_timing=True)
            w_mlp1 = torch.cuda.Event(enable_timing=True)
            w_mlp0.record()
            mlp_handle.wait()
            w_mlp1.record()
            w_mlp_evs = (w_mlp0, w_mlp1)
        else:
            mlp_handle.wait()

        if run_ema_here and ema_is_sharded:
            if want_ev:
                e_m0 = torch.cuda.Event(enable_timing=True)
                e_m1 = torch.cuda.Event(enable_timing=True)
                e_m0.record()
                _invoke_ema()
                e_m1.record()
                ema_evs = (e_m0, e_m1)
            else:
                _invoke_ema()

        if want_ev:
            w_attn0 = torch.cuda.Event(enable_timing=True)
            w_attn1 = torch.cuda.Event(enable_timing=True)
            w_attn0.record()
            attn_handle.wait()
            w_attn1.record()
            w_attn_evs = (w_attn0, w_attn1)
        else:
            attn_handle.wait()

        if run_ema_here and not ema_is_sharded:
            if want_ev:
                e_m0 = torch.cuda.Event(enable_timing=True)
                e_m1 = torch.cuda.Event(enable_timing=True)
                e_m0.record()
                _invoke_ema()
                e_m1.record()
                ema_evs = (e_m0, e_m1)
            else:
                _invoke_ema()

        def _elapsed_ms(evs: tuple[torch.cuda.Event, torch.cuda.Event] | None) -> float:
            if evs is None:
                return 0.0
            if not evs[1].query():
                evs[1].synchronize()
            return float(evs[0].elapsed_time(evs[1]))

        def _resolve() -> dict[str, float]:
            out: dict[str, float] = {k: 0.0 for k in TIMING_KEYS}
            for ret, evs in ((ret_mlp, m_evs), (ret_attn, a_opt_evs)):
                if isinstance(ret, dict) and any(
                    k in ret for k in ("stats_ms", "decomp_ms", "apply_ms")
                ):
                    for k in ("stats_ms", "decomp_ms", "apply_ms"):
                        if k in ret:
                            out[k] += float(ret[k])
                    for hk in _HOOK_KEYS:
                        if hk in ret:
                            out[hk] = out.get(hk, 0.0) + float(ret[hk])
                elif evs is not None:
                    out["apply_ms"] += _elapsed_ms(evs)
            if want_ev:
                out["sync_ms"] = (
                    _elapsed_ms(p_mlp_evs)
                    + _elapsed_ms(p_attn_evs)
                    + _elapsed_ms(w_mlp_evs)
                    + _elapsed_ms(w_attn_evs)
                )
            if aux_evs is not None:
                out["aux_ms"] = _elapsed_ms(aux_evs)
            if ema_evs is not None:
                out["ema_ms"] = _elapsed_ms(ema_evs)
            return out

        return _resolve


class MockCollectiveAllGather:
    """In-process simulated `world_size`-rank `all_gather_into_tensor` for 1-GPU unit verification.

    Tracks exact call counts and total wire bytes transferred per phase across all simulated ranks.
    """

    def __init__(self, world_size: int) -> None:
        self.world_size = int(world_size)
        self._rank_seq: list[int] = [0 for _ in range(self.world_size)]
        self._pending: dict[int, list[tuple[int, torch.Tensor, torch.Tensor]]] = {}
        self.call_count: int = 0
        self.total_send_bytes: int = 0
        self.total_rx_bytes: int = 0

    def _complete_if_ready(self, seq: int) -> None:
        entries = self._pending.get(seq)
        if not entries or len(entries) < self.world_size:
            return
        entries_sorted = sorted(entries, key=lambda x: x[0])
        chunk = entries_sorted[0][2].numel()
        dt = entries_sorted[0][2].dtype
        for _r, _rb, sb in entries_sorted:
            if sb.numel() != chunk or sb.dtype != dt:
                raise ValueError(
                    f"MockCollectiveAllGather mismatch at seq={seq}: expected ({chunk}, {dt}), "
                    f"got ({sb.numel()}, {sb.dtype})"
                )
        b_per_chunk = chunk * entries_sorted[0][2].element_size()
        for _r_dst, r_buf, _s_buf in entries_sorted:
            for r_src, _rb, s_buf in entries_sorted:
                r_buf[r_src * chunk : (r_src + 1) * chunk].copy_(s_buf)
        self.call_count += 1
        self.total_send_bytes += self.world_size * b_per_chunk
        self.total_rx_bytes += self.world_size * (self.world_size - 1) * b_per_chunk
        del self._pending[seq]

    def make_rank_op(self, rank: int) -> Callable[[torch.Tensor, torch.Tensor, Any, bool], Any]:
        def _op(
            recv_buf: torch.Tensor,
            send_buf: torch.Tensor,
            _group: Any,
            _async_op: bool,
        ) -> Any:
            seq = self._rank_seq[rank]
            self._rank_seq[rank] += 1
            bucket = self._pending.setdefault(seq, [])
            bucket.append((rank, recv_buf, send_buf))
            self._complete_if_ready(seq)

            class _Work:
                def __init__(self, outer: MockCollectiveAllGather, s: int) -> None:
                    self._outer = outer
                    self._seq = s

                def wait(self) -> None:
                    self._outer._complete_if_ready(self._seq)

            return _Work(self, seq)

        return _op


__all__ = [
    "SplitPhaseShardingPlan",
    "PipelinedAsyncSyncHandle",
    "PipelinedHybridOptimizer",
    "MockCollectiveAllGather",
    "attach_fused_sendbuf_to_muon",
    "attach_fused_sendbuf_to_okls",
]
