#!/usr/bin/env python3
"""Task G13-A (P0): deterministic 2-pass partial-sum patcher for the Walnut optimizer stack (NorMuon / OKLS hybrid
`hyb_norokls_normuon_v3` + C-AdamW aux + `FusedGPUZClip`).

Audit (`b300_400m_scratch/src/second_opt/optimizers/*` + `gb300_speedup_lab/opt_ema/fused_zclip.py`, read-only).
Every cross-CTA `tl.atomic_add` found in those files:

  module        kernel                                   target               kind     verdict
  muon          _sb_mom_normsq_kernel            (L743)  NormSq[k]  ||U_k||^2  float    NON-DETERMINISTIC (fp add order)
  muon          _muon_cautious_count_contig_kernel(L643) count[k]             float    exact only while < 2^24
  muon          _muon_cautious_count_trans_kernel (L675) count[k]             float    exact only while < 2^24
  common        _cadamw_batched_pass1_kernel     (L1293) Cnt[t]               float    exact only while < 2^24
  common        _cadamw_caut_pass1_flat_block_kernel(L1501) Cnt[t]            float    exact only while < 2^24
  fused_zclip   _sb_mom_normsq_scaled_kernel     (L384)  NormSq[k]  ||U_k||^2  float    NON-DETERMINISTIC (fp add order)
  fused_zclip   _cadamw_batched_pass1_scaled_kernel(L425) Cnt[t]              float    exact only while < 2^24
  fused_zclip   _fused_zclip_norm_finalize_kernel (L99)  arrival counter      int32    deterministic (last CTA sums the
                                                                                          per-CTA partials in fixed order)
  okls / kfac / shampoo / psgd_kron / it_cancels / __init__: no atomics, no scatter/index_add reductions.

Out of scope but noted: `opt_ema/opt_wave2.py:_wave2_cadamw_pass1_flat_kernel` (float counts) and
`opt_ema/ddp_bf16_zclip_hook.py:_ddp_bf16_unpack_and_norm_sq_kernel` (float atomic unless `deterministic_norm=True`).

Fix: each flagged kernel object is replaced, in every loaded module namespace that references it (including
`from ... import` aliases such as `unified_aux_conv_normuon._sb_mom_normsq_scaled_kernel`), by a launch-compatible
shim (`shim[grid](*same_args, **same_kwargs)`) that runs
  pass 1: a cleanroom copy of the original kernel body (bit-identical element-wise math and stores) that writes its
          per-CTA partial into a scratch row instead of the atomic (early-exit CTAs write 0.0), and
  pass 2: a fixed-order reduction of the partial rows, ADDED to the target buffer (same `+=` semantics as the
          original atomics into a zero-initialised buffer).
0 atomics, 0 host syncs, CUDA-graph capturable, deterministic run-to-run and across ranks.

Also covered (production DDP path): `second_opt.vos.ema_clip.register_bf16_zclip_comm_hook` -> deterministic BF16 +
ZClip comm hook (per-bucket private slots, fixed-order sums). INSTALL BEFORE DDP / COMM-HOOK SETUP (DDP accepts one
hook); `g13_verify_ddp_deterministic(ddp_model)` raises if a non-deterministic A5 ZClip hook is registered.

API: `install_g13_det_muon_zclip()` / `uninstall_g13_det_muon_zclip()` (refcounted, buried-safe: a shim that was
re-wrapped by a later patch stays a pass-through to the original after uninstall), `g13_det_muon_zclip()` context
manager, `g13_det_muon_zclip_status()`, `g13_verify_ddp_deterministic(ddp_model)`. The FINAL uninstall invalidates the
cached CUDA graphs of every live `MuonOptimizer` / `CautiousAdamW` (WeakSet registry + gc sweep) BEFORE releasing the
partial-sum scratch `_BUFS`; `invalidate_optimizer_cudagraphs(opt)` / `g13_register_optimizer(opt)` are public.
"""

from __future__ import annotations

import contextlib
import functools
import importlib
import sys
import threading
import weakref
from typing import Any, Callable

import torch
import triton
import triton.language as tl

# =============================================================================
# Pass-1 kernels (cleanroom copies of the original bodies; atomic -> per-CTA partial store)
# =============================================================================


@triton.jit
def _g13_sb_mom_normsq_partial_kernel(
    G_ptrs_ptr, M_flat_ptr, U_flat_ptr, M_offs_ptr, MN_ptr, Part_ptr, ClipScale_ptr, momentum, nesterov_alpha, NB,
    NESTEROV: tl.constexpr, HAS_CLIP_SCALE: tl.constexpr, BLOCK: tl.constexpr,
):
    pid_b = tl.program_id(0).to(tl.int64)
    pid_k = tl.program_id(1).to(tl.int64)
    mn = tl.load(MN_ptr + pid_k)
    start = pid_b * BLOCK
    # branchless tail CTAs (start >= mn): every lane masked off -> no memory traffic, partial = 0. No early return:
    # a branch on a loaded value around the reduction barrier would be a (CTA-uniform) divergent-barrier pattern.
    offs = start + tl.arange(0, BLOCK)
    mask = offs < mn
    g_ptr = tl.load(G_ptrs_ptr + pid_k).to(tl.pointer_type(tl.float32))
    m_off = tl.load(M_offs_ptr + pid_k)
    g = tl.load(g_ptr + offs, mask=mask, other=0.0)
    if HAS_CLIP_SCALE:
        cs = tl.load(ClipScale_ptr)
        g = tl.where(cs == 0.0, 0.0, g * cs)
    m = tl.load(M_flat_ptr + m_off + offs, mask=mask, other=0.0)
    m_new = momentum * m + g
    tl.store(M_flat_ptr + m_off + offs, m_new, mask=mask)
    if NESTEROV:
        u = nesterov_alpha * g + momentum * m_new
        tl.store(U_flat_ptr + m_off + offs, u, mask=mask)
    else:
        u = m_new
    nsq = tl.sum(tl.where(mask, u * u, 0.0), axis=0)
    tl.store(Part_ptr + pid_k * NB + pid_b, nsq)


@triton.jit
def _g13_muon_count_contig_partial_kernel(U_ptr, G_ptrs_ptr, Part_ptr, MN, NB, BLOCK: tl.constexpr):
    pid_b = tl.program_id(0)
    pid_k = tl.program_id(1)
    offs = pid_b.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < MN
    g_ptr = tl.load(G_ptrs_ptr + pid_k).to(tl.pointer_type(tl.float32))
    uv = tl.load(U_ptr + pid_k.to(tl.int64) * MN + offs, mask=mask, other=0.0).to(tl.float32)
    gv = tl.load(g_ptr + offs, mask=mask, other=0.0)
    cnt = tl.sum(tl.where(mask & ((uv * gv) > 0.0), 1.0, 0.0), axis=0)
    tl.store(Part_ptr + pid_k.to(tl.int64) * NB + pid_b, cnt)


@triton.jit
def _g13_muon_count_trans_partial_kernel(U_ptr, G_ptrs_ptr, Part_ptr, m, n, mn, NB, BLOCK_M: tl.constexpr,
                                         BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_k = tl.program_id(2)
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = (rm[:, None] < m) & (rn[None, :] < n)
    g_ptr = tl.load(G_ptrs_ptr + pid_k).to(tl.pointer_type(tl.float32))
    u_t = tl.load(
        U_ptr + pid_k.to(tl.int64) * mn + rn[:, None].to(tl.int64) * m + rm[None, :].to(tl.int64),
        mask=tl.trans(mask),
        other=0.0,
    ).to(tl.float32)
    g_tile = tl.load(g_ptr + rm[:, None].to(tl.int64) * n + rn[None, :].to(tl.int64), mask=mask, other=0.0)
    cnt = tl.sum(tl.where(mask & ((tl.trans(u_t) * g_tile) > 0.0), 1.0, 0.0))
    tl.store(Part_ptr + pid_k.to(tl.int64) * NB + (pid_m * tl.num_programs(1) + pid_n), cnt)


@triton.jit
def _g13_cadamw_batched_pass1_partial_kernel(
    Ptrs_ptr, Sizes_ptr, Part_ptr, ClipScale_ptr, n_tensors, beta1, beta2, inv_bc1, inv_bc2, eps, NB,
    HAS_CLIP_SCALE: tl.constexpr, BLOCK: tl.constexpr,
):
    pid_b = tl.program_id(0).to(tl.int64)
    pid_t = tl.program_id(1).to(tl.int64)
    n_el = tl.load(Sizes_ptr + pid_t)
    start = pid_b * BLOCK
    offs = start + tl.arange(0, BLOCK)                     # branchless tail CTAs (all lanes masked -> partial 0)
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
    tl.store(Part_ptr + pid_t * NB + pid_b, aligned)


@triton.jit
def _g13_cadamw_caut_flat_pass1_partial_kernel(
    G_ptrs_ptr, M_ptrs_ptr, V_ptrs_ptr, Sizes_ptr, Grp_idx_ptr, Blk_tidx_ptr, Blk_off_ptr, Part_ptr, Grp_scalars_ptr,
    Clip_scale_ptr, BLOCK: tl.constexpr,
):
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
    tl.store(Part_ptr + pid, cnt)


@triton.jit
def _g13_cadamw_batched_pass1_scaled_partial_kernel(
    Ptrs_ptr, Sizes_ptr, Part_ptr, ClipScale_ptr, n_tensors, beta1, beta2, inv_bc1, inv_bc2, eps, NB, BLOCK: tl.constexpr,
):
    pid_b = tl.program_id(0).to(tl.int64)
    pid_t = tl.program_id(1).to(tl.int64)
    n_el = tl.load(Sizes_ptr + pid_t)
    start = pid_b * BLOCK
    offs = start + tl.arange(0, BLOCK)                     # branchless tail CTAs (all lanes masked -> partial 0)
    mask = offs < n_el
    scale = tl.load(ClipScale_ptr)
    g_ptr = tl.load(Ptrs_ptr + n_tensors + pid_t).to(tl.pointer_type(tl.float32))
    m_ptr = tl.load(Ptrs_ptr + 2 * n_tensors + pid_t).to(tl.pointer_type(tl.float32))
    v_ptr = tl.load(Ptrs_ptr + 3 * n_tensors + pid_t).to(tl.pointer_type(tl.float32))
    g_raw = tl.load(g_ptr + offs, mask=mask, other=0.0)
    g = tl.where(scale == 0.0, 0.0, g_raw * scale)
    m = tl.load(m_ptr + offs, mask=mask, other=0.0)
    v = tl.load(v_ptr + offs, mask=mask, other=0.0)
    m_new = beta1 * m + (1.0 - beta1) * g
    v_new = beta2 * v + (1.0 - beta2) * (g * g)
    tl.store(m_ptr + offs, m_new, mask=mask)
    tl.store(v_ptr + offs, v_new, mask=mask)
    u = (m_new * inv_bc1) / (tl.sqrt(v_new * inv_bc2) + eps)
    aligned = tl.sum(tl.where(mask & ((u * g) > 0.0), 1.0, 0.0), axis=0)
    tl.store(Part_ptr + pid_t * NB + pid_b, aligned)


# =============================================================================
# Pass-2 fixed-order reductions (no atomics)
# =============================================================================


@triton.jit
def _g13_rowsum_add_kernel(Part_ptr, Out_ptr, NB, BLOCK_NB: tl.constexpr):
    """Out[k] += sum(Part[k, 0:NB]) in a fixed order (sequential chunks, fixed in-chunk tree), FP64 accumulation
    (counts stay exact far beyond 2^24; norms gain accuracy), one final FP32 rounding."""
    k = tl.program_id(0).to(tl.int64)
    acc = tl.zeros((BLOCK_NB,), dtype=tl.float64)
    for c0 in range(0, NB, BLOCK_NB):
        offs = c0 + tl.arange(0, BLOCK_NB)
        acc += tl.load(Part_ptr + k * NB + offs, mask=offs < NB, other=0.0).to(tl.float64)
    tot = tl.sum(acc, axis=0)
    tl.store(Out_ptr + k, (tl.load(Out_ptr + k).to(tl.float64) + tot).to(tl.float32))


@triton.jit
def _g13_segsum_add_kernel(Part_ptr, Out_ptr, Sizes_ptr, Blk_tidx_ptr, total_blocks, BLOCK_SIZE, BLOCK_T: tl.constexpr,
                           BLOCK_NB: tl.constexpr):
    """Flat-block schedule (`common._build_flat_block_schedule`: blocks of tensor t are contiguous, in tensor order):
    Out[t] += sum of the partials of tensor t's blocks, fixed order. The start block of t is recomputed in-kernel from
    the sizes prefix; every partial is additionally gated on `Blk_tidx == t`."""
    t = tl.program_id(0)
    acc_nb = tl.zeros((BLOCK_T,), dtype=tl.int64)
    for i0 in range(0, t, BLOCK_T):
        ii = i0 + tl.arange(0, BLOCK_T)
        sz = tl.load(Sizes_ptr + ii, mask=ii < t, other=0).to(tl.int64)
        acc_nb += (sz + BLOCK_SIZE - 1) // BLOCK_SIZE
    start = tl.sum(acc_nb, axis=0)
    n_t = (tl.load(Sizes_ptr + t).to(tl.int64) + BLOCK_SIZE - 1) // BLOCK_SIZE
    acc = tl.zeros((BLOCK_NB,), dtype=tl.float64)
    # loop bound = total_blocks (a kernel argument, an upper bound on any tensor's block count), NOT the loaded n_t:
    # no loop trip count / branch depends on a loaded value around the reduction barrier (chunks past n_t are fully
    # masked: no memory traffic).
    for c0 in range(0, total_blocks, BLOCK_NB):
        b = start + c0 + tl.arange(0, BLOCK_NB)
        ok = (c0 + tl.arange(0, BLOCK_NB) < n_t) & (b < total_blocks)
        bt = tl.load(Blk_tidx_ptr + b, mask=ok, other=-1)
        acc += tl.load(Part_ptr + b, mask=ok & (bt == t), other=0.0).to(tl.float64)
    tot = tl.sum(acc, axis=0)
    tl.store(Out_ptr + t, (tl.load(Out_ptr + t).to(tl.float64) + tot).to(tl.float32))


# =============================================================================
# Deterministic DDP BF16 + ZClip comm hook kernels (Walnut `train_vos` production path)
# =============================================================================


@triton.jit
def _g13_ddp_pack_kernel(Src_ptr, Dst_ptr, n_el, inv_world_size, BLOCK: tl.constexpr):
    """bf16_rn(x * (1/world_size)): bit-identical to the C++ `fp32_to_bf16_scale_kernel` / Triton pack."""
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_el
    x = tl.load(Src_ptr + offs, mask=mask, other=0.0)
    tl.store(Dst_ptr + offs, (x * inv_world_size).to(tl.bfloat16), mask=mask)


@triton.jit
def _g13_ddp_unpack_partial_kernel(Src_ptr, Dst_ptr, Part_ptr, n_el, BLOCK: tl.constexpr):
    """All-reduced BF16 -> FP32 grad bucket (exact) + per-CTA sum(x^2) partial (no atomics)."""
    pid = tl.program_id(0)
    offs = pid.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_el
    x = tl.load(Src_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    tl.store(Dst_ptr + offs, x, mask=mask)
    tl.store(Part_ptr + pid, tl.sum(tl.where(mask, x * x, 0.0), axis=0))


@triton.jit
def _g13_ddp_bucket_finish_kernel(Part_ptr, NB, Bsq_ptr, b_idx, Slot_ptr, BLOCK_NB: tl.constexpr, WRITE_SLOT: tl.constexpr):
    """Bucket sum of squares in a fixed order (FP64), stored into the bucket's PRIVATE entries only:
    Bsq[b] (always) and ZClip slot b (b < 63). Callbacks of different buckets run on different pool streams, so no
    entry is ever shared between buckets (the C++ hook's cross-CTA `atomicAdd` into the slot is what this removes)."""
    acc = tl.zeros((BLOCK_NB,), dtype=tl.float64)
    for c0 in range(0, NB, BLOCK_NB):
        offs = c0 + tl.arange(0, BLOCK_NB)
        acc += tl.load(Part_ptr + offs, mask=offs < NB, other=0.0).to(tl.float64)
    s = tl.sum(acc, axis=0).to(tl.float32)
    tl.store(Bsq_ptr + b_idx, s)
    if WRITE_SLOT:
        tl.store(Slot_ptr, s)


@triton.jit
def _g13_ddp_fold_overflow_kernel(Bsq_ptr, lo, hi, Slot_ptr, BLOCK: tl.constexpr):
    """ZClip has 64 slots: buckets >= 63 are folded into slot 63 at CONSUMPTION time (main stream, after DDP
    synchronised every callback stream), in bucket-index order."""
    acc = tl.zeros((BLOCK,), dtype=tl.float64)
    for c0 in range(lo, hi, BLOCK):
        offs = c0 + tl.arange(0, BLOCK)
        acc += tl.load(Bsq_ptr + offs, mask=offs < hi, other=0.0).to(tl.float64)
    tl.store(Slot_ptr, tl.sum(acc, axis=0).to(tl.float32))


def _rowsum_blk(nb: int) -> int:
    return max(16, min(1024, triton.next_power_of_2(max(1, nb))))


def _rowsum_add(part: torch.Tensor, out: torch.Tensor, rows: int, nb: int) -> Any:
    return _g13_rowsum_add_kernel[(rows,)](part, out, nb, BLOCK_NB=_rowsum_blk(nb), num_warps=4)


_BUFS: dict[tuple, torch.Tensor] = {}


def _scratch(out: torch.Tensor, rows: int, nb: int) -> torch.Tensor:
    """Per-call-site partial scratch (keyed by the target buffer), reused across steps (no per-launch alloc).
    A call site's launches are stream-ordered (the original zero-then-accumulate contract needs that too)."""
    key = (out.device.index, out.data_ptr(), rows, nb)
    buf = _BUFS.get(key)
    if buf is None:
        # never evicted while active: a scratch may be baked into an already-captured optimizer CUDA graph (keys are the
        # data_ptrs of persistent optimizer buffers, so the set is bounded by the number of call sites). Released only
        # by the FINAL uninstall, after every live Muon / C-AdamW graph was invalidated (`_release_graphs_and_scratch`).
        buf = _BUFS[key] = torch.empty((rows, nb), device=out.device, dtype=torch.float32)
    return buf


# =============================================================================
# Launch-compatible shims
# =============================================================================

_LOCK = threading.RLock()
_REFS = 0
_ACTIVE = False
_BURIED = False
_PATCHES: list[tuple[Any, str, Any, Any]] = []      # (module, attr, original, shim)
_STATS = {"det_launches": 0, "passthrough_launches": 0, "exact_count_launches": 0}
_EXACT_F32_INT = 1 << 24      # every integer <= 2^24 is exact in FP32 -> float count atomics are order-independent
_FAST_PATH = True             # cached CompiledKernel launches for repeat call sites (identical specialization key)


def _bind(orig: Any, args: tuple, kwargs: dict) -> tuple[dict[str, Any], dict[str, Any]]:
    names = list(orig.arg_names)
    vals: dict[str, Any] = dict(zip(names, args))
    opts: dict[str, Any] = {}
    for k, v in kwargs.items():
        if k in names:
            vals[k] = v
        else:
            opts[k] = v
    missing = [n for n in names if n not in vals]
    if missing:
        raise TypeError(f"{orig.fn.__name__} launch missing args {missing}")
    return vals, opts


def _grid3(grid: Any, meta: dict[str, Any]) -> tuple[int, int, int]:
    g = grid(meta) if callable(grid) else grid
    g = tuple(int(x) for x in g)
    return (g + (1, 1, 1))[:3]


class _DetShim:
    """`shim[grid](*args, **kwargs)` == the original kernel launch, made deterministic while the patcher is active."""

    def __init__(self, name: str, orig: Any, run: Callable[[tuple, dict, dict], Any],
                 count_bound: Callable[[tuple, dict], int] | None = None) -> None:
        self.name, self.orig, self._run, self._count_bound = name, orig, run, count_bound
        self._fast: dict[tuple, Callable[[tuple], None]] = {}

    @staticmethod
    def _spec(args: tuple) -> tuple:
        out = []
        for a in args:
            if isinstance(a, torch.Tensor):
                out.append((a.dtype, a.data_ptr() % 16 == 0, a.device.index))
            elif isinstance(a, bool) or isinstance(a, int):
                out.append(("i", a))
            else:
                out.append(type(a).__name__)
        return tuple(out)

    def __getitem__(self, grid: Any) -> Callable[..., None]:
        def launch(*args: Any, **kwargs: Any) -> None:
            if not _ACTIVE:
                _STATS["passthrough_launches"] += 1
                return self.orig[grid](*args, **kwargs)
            key = None
            if isinstance(grid, tuple) and len(args) == self._n_rt_args():
                key = (grid, tuple(sorted(kwargs.items())), self._spec(args))
                fast = self._fast.get(key)
                if fast is not None:
                    _STATS["det_launches"] += 1
                    _STATS["fast_launches"] = _STATS.get("fast_launches", 0) + 1
                    fast(args)
                    return None
            vals, opts = _bind(self.orig, args, kwargs)
            g = _grid3(grid, vals)
            if self._count_bound is not None and self._count_bound(g, vals) <= _EXACT_F32_INT:
                # integer-valued FP32 count atomics whose every running total is provably <= 2^24 are exact, hence
                # order-independent: the original single launch is already bitwise deterministic (no extra pass).
                _STATS["exact_count_launches"] += 1
                return self.orig[grid](*args, **kwargs)
            _STATS["det_launches"] += 1
            fast = self._run(g, vals, opts)
            if key is not None and callable(fast) and _FAST_PATH:
                self._fast[key] = fast
            return None

        return launch

    def _n_rt_args(self) -> int:
        n = getattr(self, "_nrt", None)
        if n is None:
            n = self._nrt = sum(1 for p in self.orig.params if not p.is_constexpr)
        return n

    def __getattr__(self, item: str) -> Any:
        return getattr(self.orig, item)

    def __repr__(self) -> str:
        return f"<G13 deterministic shim for {self.name}>"


def _opts(opts: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in opts.items() if k in ("num_warps", "num_stages")}


def _run_sb_mom_normsq(g: tuple[int, int, int], v: dict[str, Any], o: dict[str, Any], *, scaled: bool) -> Any:
    nb, K = g[0], g[1]
    out = v["NormSq_ptr"]
    part = _scratch(out, K, nb)
    has_cs = True if scaled else bool(v["HAS_CLIP_SCALE"])
    nest, block = bool(v["NESTEROV"]), int(v["BLOCK"])
    ck_p = _g13_sb_mom_normsq_partial_kernel[(nb, K)](
        v["G_ptrs_ptr"], v["M_flat_ptr"], v["U_flat_ptr"], v["M_offs_ptr"], v["MN_ptr"], part, v["ClipScale_ptr"],
        v["momentum"], v["nesterov_alpha"], nb, NESTEROV=nest, HAS_CLIP_SCALE=has_cs, BLOCK=block, **_opts(o))
    blk = _rowsum_blk(nb)
    ck_r = _rowsum_add(part, out, K, nb)
    if ck_p is None or ck_r is None:
        return None
    run_p, run_r = ck_p[(nb, K, 1)], ck_r[(K, 1, 1)]

    def fast(a: tuple) -> None:
        # positional runtime args of the original: G, M, U, offs, MN, NormSq, ClipScale, momentum, nesterov_alpha
        prt = _scratch(a[5], K, nb)
        run_p(a[0], a[1], a[2], a[3], a[4], prt, a[6], a[7], a[8], nb, nest, has_cs, block)
        run_r(prt, a[5], nb, blk)

    return fast


def _run_count_contig(g: tuple[int, int, int], v: dict[str, Any], o: dict[str, Any]) -> None:
    nb, K = g[0], g[1]
    part = _scratch(v["Out_count_ptr"], K, nb)
    _g13_muon_count_contig_partial_kernel[(nb, K)](v["U_ptr"], v["G_ptrs_ptr"], part, v["MN"], nb, BLOCK=v["BLOCK"], **_opts(o))
    _rowsum_add(part, v["Out_count_ptr"], K, nb)


def _run_count_trans(g: tuple[int, int, int], v: dict[str, Any], o: dict[str, Any]) -> None:
    gm, gn, K = g
    nb = gm * gn
    part = _scratch(v["Out_count_ptr"], K, nb)
    _g13_muon_count_trans_partial_kernel[(gm, gn, K)](v["U_ptr"], v["G_ptrs_ptr"], part, v["m"], v["n"], v["mn"], nb,
                                                      BLOCK_M=v["BLOCK_M"], BLOCK_N=v["BLOCK_N"], **_opts(o))
    _rowsum_add(part, v["Out_count_ptr"], K, nb)


def _run_cadamw_batched(g: tuple[int, int, int], v: dict[str, Any], o: dict[str, Any], *, scaled: bool) -> None:
    nb, T = g[0], g[1]
    part = _scratch(v["Cnt_ptr"], T, nb)
    if scaled:
        _g13_cadamw_batched_pass1_scaled_partial_kernel[(nb, T)](
            v["Ptrs_ptr"], v["Sizes_ptr"], part, v["ClipScale_ptr"], v["n_tensors"], v["beta1"], v["beta2"], v["inv_bc1"],
            v["inv_bc2"], v["eps"], nb, BLOCK=v["BLOCK"], **_opts(o))
    else:
        _g13_cadamw_batched_pass1_partial_kernel[(nb, T)](
            v["Ptrs_ptr"], v["Sizes_ptr"], part, v["ClipScale_ptr"], v["n_tensors"], v["beta1"], v["beta2"], v["inv_bc1"],
            v["inv_bc2"], v["eps"], nb, HAS_CLIP_SCALE=v["HAS_CLIP_SCALE"], BLOCK=v["BLOCK"], **_opts(o))
    _rowsum_add(part, v["Cnt_ptr"], T, nb)


def _run_cadamw_caut_flat(g: tuple[int, int, int], v: dict[str, Any], o: dict[str, Any]) -> None:
    tot = g[0]
    cnt = v["Cnt_ptr"]
    N = int(cnt.numel())
    part = _scratch(cnt, 1, max(1, tot)).view(-1)
    _g13_cadamw_caut_flat_pass1_partial_kernel[(tot,)](
        v["G_ptrs_ptr"], v["M_ptrs_ptr"], v["V_ptrs_ptr"], v["Sizes_ptr"], v["Grp_idx_ptr"], v["Blk_tidx_ptr"],
        v["Blk_off_ptr"], part, v["Grp_scalars_ptr"], v["Clip_scale_ptr"], BLOCK=v["BLOCK"], **_opts(o))
    _g13_segsum_add_kernel[(N,)](part, cnt, v["Sizes_ptr"], v["Blk_tidx_ptr"], tot, int(v["BLOCK"]), BLOCK_T=128,
                                 BLOCK_NB=1024, num_warps=4)


# upper bounds on any single count target of a launch (elements that can contribute to one counter)
def _bound_mn(g: tuple, v: dict) -> int:
    return int(v["MN"])


def _bound_trans(g: tuple, v: dict) -> int:
    return int(v["m"]) * int(v["n"])


def _bound_blocks(g: tuple, v: dict) -> int:
    return int(g[0]) * int(v["BLOCK"])


# (module, attr, runner, count_bound or None for float sum-of-squares targets that must always be 2-pass)
_TARGETS: tuple[tuple[str, str, Callable[..., None], Any], ...] = (
    ("second_opt.optimizers.muon", "_sb_mom_normsq_kernel", functools.partial(_run_sb_mom_normsq, scaled=False), None),
    ("second_opt.optimizers.muon", "_muon_cautious_count_contig_kernel", _run_count_contig, _bound_mn),
    ("second_opt.optimizers.muon", "_muon_cautious_count_trans_kernel", _run_count_trans, _bound_trans),
    ("second_opt.optimizers.common", "_cadamw_batched_pass1_kernel", functools.partial(_run_cadamw_batched, scaled=False),
     _bound_blocks),
    ("second_opt.optimizers.common", "_cadamw_caut_pass1_flat_block_kernel", _run_cadamw_caut_flat, _bound_blocks),
    ("gb300_speedup_lab.opt_ema.fused_zclip", "_sb_mom_normsq_scaled_kernel", functools.partial(_run_sb_mom_normsq, scaled=True),
     None),
    ("gb300_speedup_lab.opt_ema.fused_zclip", "_cadamw_batched_pass1_scaled_kernel",
     functools.partial(_run_cadamw_batched, scaled=True), _bound_blocks),
)
# =============================================================================
# Deterministic replacement for `second_opt.vos.ema_clip.register_bf16_zclip_comm_hook`
# =============================================================================

_DDP_BLOCK = 4096
_MAX_BUCKETS = 4096
_ZCLIP_SLOTS = 64
_ZCLIP_SLOT_STRIDE = 32


def _ema_clip() -> Any:
    return importlib.import_module("second_opt.vos.ema_clip")


def _make_det_state_class() -> Any:
    ec = _ema_clip()

    class G13DetBF16ZClipHookState(ec.DDPBF16ZClipHookState):
        """`DDPBF16ZClipHookState`-compatible state for the deterministic hook (A5-cpp `uses_bucket_sq_buf`
        contract: one private ZClip slot per bucket, summed by `_zclip_finalize_from_buckets_kernel` in a fixed
        order). Counters / reset / `zclip` attribute semantics match the C++ facade."""

        is_cpp_hook = False
        is_g13_deterministic = True

        def __init__(self, process_group: Any = None, zclip: Any = None, *, expected_trainable_numel: int,
                     world_size: int | None = None, all_reduce_fn: Any = None) -> None:
            super().__init__(process_group, zclip, expected_trainable_numel=expected_trainable_numel, world_size=world_size,
                             all_reduce_fn=all_reduce_fn)
            self._bsq: torch.Tensor | None = None
            self._parts: dict[int, torch.Tensor] = {}
            self._fast: dict[int, dict[str, Any]] = {}
            self.max_bucket_idx = -1

        @property
        def uses_bucket_sq_buf(self) -> bool:
            # Read by `FusedGPUZClip.finalize_from_hook_accum` on the main stream right before it sums the 64 slots
            # (DDP has synchronised every callback stream by then): fold buckets >= 63 into slot 63 in index order.
            self._fold_overflow()
            return True

        def _bsq_buf(self, dev: torch.device) -> torch.Tensor:
            if self._bsq is None or self._bsq.device != dev:
                self._bsq = torch.zeros(_MAX_BUCKETS, device=dev, dtype=torch.float32)
            return self._bsq

        def _fold_overflow(self) -> None:
            z = self.zclip
            if self.max_bucket_idx < _ZCLIP_SLOTS - 1 or z is None or self._bsq is None:
                return
            slot = z._bucket_sq_buf.view(-1)[(_ZCLIP_SLOTS - 1) * _ZCLIP_SLOT_STRIDE:]
            _g13_ddp_fold_overflow_kernel[(1,)](self._bsq, _ZCLIP_SLOTS - 1, self.max_bucket_idx + 1, slot, BLOCK=256,
                                                num_warps=4)

        def reset_step(self) -> None:
            if self._dirty_gpu_accum and self.zclip is not None:
                self.zclip._bucket_sq_buf.zero_()
                self._dirty_gpu_accum = False
            # UNCONDITIONAL (G17-A1 #3): a successful ZClip finalize clears `_dirty_gpu_accum` (and zeroes only its 64
            # slots), so the private per-bucket sums and the per-step max bucket index are reset here every step --
            # a stale Bsq[b] / max index (bucket that does not fire next step, DDP bucket rebuild shrinking the count)
            # would otherwise be folded into slot 63. In-place: the fast-path records keep the same `_bsq` pointer.
            if self._bsq is not None:
                self._bsq.zero_()
            self.max_bucket_idx = -1
            self.buckets_accumulated = 0
            self.accum_numel = 0
            self.fallback_required = False

    return G13DetBF16ZClipHookState


_DET_STATE_CLS: Any = None


def g13_det_state_class() -> Any:
    global _DET_STATE_CLS
    if _DET_STATE_CLS is None:
        _DET_STATE_CLS = _make_det_state_class()
    return _DET_STATE_CLS


def g13_det_bf16_zclip_comm_hook(state: Any, bucket: Any) -> Any:
    """Deterministic DDP comm hook: BF16 all-reduce (bit-identical pack / unpack to the A5 hooks) + ZClip bucket
    sum-of-squares via per-CTA partials and a fixed-order per-bucket sum into the bucket's private slot.

    Steady state uses a per-bucket record of cached CompiledKernel launchers + persistent scratch (validated by
    bucket numel / buffer / scratch pointers / zclip identity), so the per-bucket host cost is 3 direct launches."""
    import torch.distributed as dist

    group = state.process_group if state.process_group is not None else dist.group.WORLD
    buf = bucket.buffer()
    b_idx = int(bucket.index())
    fr = state._fast.get(b_idx) if _FAST_PATH else None
    if fr is not None and fr["key"] == (int(buf.numel()), buf.data_ptr(), id(state.zclip)):
        fr["pack"](buf, fr["comp"], fr["n_el"], fr["inv_ws"], _DDP_BLOCK)
        comp = fr["comp"]
        fut = state._all_reduce_fn(comp, group) if state._all_reduce_fn is not None else \
            dist.all_reduce(comp, group=group, async_op=True).get_future()

        def decompress_fast(f: Any) -> torch.Tensor:
            raw = f.value()
            val = raw[0] if isinstance(raw, (list, tuple)) else raw
            if val.data_ptr() == comp.data_ptr() and val.dtype == torch.bfloat16:
                fr["unpack"](val, buf, fr["part"], fr["n_el"], _DDP_BLOCK)
                fr["finish"](fr["part"], fr["nb"], fr["bsq"], b_idx, fr["slot"], fr["blk"], fr["write_slot"])
                state.buckets_accumulated += 1
                state.accum_numel += fr["n_el"]
                state._dirty_gpu_accum = True
                if b_idx > state.max_bucket_idx:
                    state.max_bucket_idx = b_idx
                _STATS["det_hook_fast"] = _STATS.get("det_hook_fast", 0) + 1
            else:                                                   # unexpected result tensor: generic path
                _decompress_slow(state, buf, val, b_idx, True)
            return buf

        return fut.then(decompress_fast)

    world_size = state._world_size_override if state._world_size_override is not None else int(group.size())
    n_el = int(buf.numel())
    if b_idx >= _MAX_BUCKETS:
        raise RuntimeError(f"G13 deterministic hook supports < {_MAX_BUCKETS} DDP buckets")
    can = bool(buf.is_cuda and buf.dtype == torch.float32 and buf.is_contiguous() and 0 < n_el < (1 << 31) - _DDP_BLOCK)
    ck_pack = None
    if can:
        compressed = state.get_bf16_scratch(b_idx, buf)
        ck_pack = _g13_ddp_pack_kernel[(triton.cdiv(n_el, _DDP_BLOCK),)](buf, compressed, n_el, 1.0 / float(world_size),
                                                                         BLOCK=_DDP_BLOCK, num_warps=8)
    else:
        compressed = buf.to(torch.bfloat16).div_(world_size)
        state.fallback_required = True
    fut = state._all_reduce_fn(compressed, group) if state._all_reduce_fn is not None else \
        dist.all_reduce(compressed, group=group, async_op=True).get_future()

    def decompress(f: Any) -> torch.Tensor:
        raw = f.value()
        val = raw[0] if isinstance(raw, (list, tuple)) else raw
        cks = _decompress_slow(state, buf, val, b_idx, can)
        if cks is not None and ck_pack is not None and val.data_ptr() == compressed.data_ptr():
            ck_u, ck_f, part, nb, blk, slot, write_slot = cks
            state._fast[b_idx] = {
                "key": (n_el, buf.data_ptr(), id(state.zclip)), "comp": compressed, "n_el": n_el, "inv_ws": 1.0 / float(world_size),
                "pack": ck_pack[(triton.cdiv(n_el, _DDP_BLOCK), 1, 1)], "unpack": ck_u[(nb, 1, 1)], "finish": ck_f[(1, 1, 1)],
                "part": part, "nb": nb, "blk": blk, "bsq": state._bsq_buf(buf.device), "slot": slot, "write_slot": write_slot,
            }
        return buf

    return fut.then(decompress)


def _decompress_slow(state: Any, buf: torch.Tensor, val: torch.Tensor, b_idx: int, can: bool) -> Any:
    n_el = int(buf.numel())
    z = state.zclip
    can_unpack = bool(can and val.is_cuda and val.device == buf.device and val.dtype == torch.bfloat16
                      and val.is_contiguous() and int(val.numel()) == n_el)
    accum = bool(can_unpack and z is not None and getattr(z, "use_triton", False) and z.device == buf.device
                 and hasattr(z, "_bucket_sq_buf"))
    if not accum:
        buf.copy_(val)
        state.fallback_required = True
        return None
    nb = triton.cdiv(n_el, _DDP_BLOCK)
    part = state._parts.get(b_idx)
    if part is None or part.numel() < nb or part.device != buf.device:
        part = state._parts[b_idx] = torch.empty(nb, device=buf.device, dtype=torch.float32)
    ck_u = _g13_ddp_unpack_partial_kernel[(nb,)](val, buf, part, n_el, BLOCK=_DDP_BLOCK, num_warps=8)
    bsq = state._bsq_buf(buf.device)
    write_slot = b_idx < _ZCLIP_SLOTS - 1
    slot = z._bucket_sq_buf.view(-1)[min(b_idx, _ZCLIP_SLOTS - 1) * _ZCLIP_SLOT_STRIDE:]
    blk = max(16, min(1024, triton.next_power_of_2(nb)))
    ck_f = _g13_ddp_bucket_finish_kernel[(1,)](part, nb, bsq, b_idx, slot, BLOCK_NB=blk, WRITE_SLOT=write_slot, num_warps=4)
    state.buckets_accumulated += 1
    state.accum_numel += n_el
    state._dirty_gpu_accum = True
    state.max_bucket_idx = max(state.max_bucket_idx, b_idx)
    if ck_u is None or ck_f is None:
        return None
    return ck_u, ck_f, part, nb, blk, slot, write_slot


def _annotate_hook() -> None:
    try:
        import torch.distributed as dist

        g13_det_bf16_zclip_comm_hook.__annotations__["bucket"] = dist.GradBucket
        g13_det_bf16_zclip_comm_hook.__annotations__["return"] = torch.futures.Future[torch.Tensor]
    except Exception:  # pragma: no cover
        pass


_annotate_hook()


def g13_register_det_bf16_zclip_comm_hook(ddp_model: Any, *, expected_trainable_numel: int, zclip: Any = None,
                                          prefer_cpp: bool = True) -> Any:
    """Drop-in for `ema_clip.register_bf16_zclip_comm_hook` (same signature / return contract). While G13 is active it
    always registers the deterministic Python hook (the A5-cpp extension's per-bucket `atomicAdd` is the
    non-determinism being removed); when G13 is inactive (buried after uninstall) it delegates to the original."""
    if not _ACTIVE:
        return _TRUE_ORIG_PY[("second_opt.vos.ema_clip", "register_bf16_zclip_comm_hook")](
            ddp_model, expected_trainable_numel=expected_trainable_numel, zclip=zclip, prefer_cpp=prefer_cpp)
    st = g13_det_state_class()(getattr(ddp_model, "process_group", None), zclip, expected_trainable_numel=expected_trainable_numel)
    ddp_model.register_comm_hook(state=st, hook=g13_det_bf16_zclip_comm_hook)
    _DDP_REGISTRY[id(ddp_model)] = weakref.ref(st)
    logger_obj = getattr(ddp_model, "logger", None)
    if logger_obj is not None and hasattr(logger_obj, "_set_comm_hook_name"):
        logger_obj._set_comm_hook_name(G13_HOOK_NAME)
    _STATS["det_comm_hooks_registered"] = _STATS.get("det_comm_hooks_registered", 0) + 1
    return st


_DDP_REGISTRY: dict[int, Any] = {}             # id(ddp_model) -> weakref(G13DetBF16ZClipHookState)
G13_HOOK_NAME = "g13_det_bf16_zclip_hook"


def g13_verify_ddp_deterministic(ddp_model: Any) -> dict[str, Any]:
    """Fail loudly if `ddp_model` carries a NON-deterministic ZClip comm hook.

    DDP accepts exactly one `register_comm_hook`, so a hook registered BEFORE `install_g13_det_muon_zclip()` (e.g. by
    Walnut's train_vos DDP setup) keeps the A5 `atomicAdd` norm even though the optimizer shims are active. Install
    G13 before DDP / comm-hook setup and call this after it. Default all-reduce and torch's builtin hooks are
    deterministic and pass."""
    name = None
    try:
        name = ddp_model._get_ddp_logging_data().get("comm_hook")
    except Exception:
        name = None
    ref = _DDP_REGISTRY.get(id(ddp_model))
    st = ref() if ref is not None else None
    # the DDP-logged hook name is authoritative whenever available (a stale registry entry for a reused id can never
    # mask an A5 hook); the registry is only the fallback when DDP logging data is unavailable
    g13 = (name == G13_HOOK_NAME) if name else st is not None
    if name and "zclip" in str(name).lower() and name != G13_HOOK_NAME:
        raise RuntimeError(f"DDP comm hook {name!r} is the non-deterministic A5 ZClip hook: install_g13_det_muon_zclip() "
                           "must run before the DDP comm hook is registered")
    return {"comm_hook": name, "g13_hook": g13}


_PY_TARGETS: tuple[tuple[str, str, Any], ...] = (
    ("second_opt.vos.ema_clip", "register_bf16_zclip_comm_hook", g13_register_det_bf16_zclip_comm_hook),
)
_TRUE_ORIG_PY: dict[tuple[str, str], Any] = {}
_COVER_COMM_HOOK = True          # test knob: False -> only the optimizer kernel shims (hook negative control)

_SHIMS: dict[int, _DetShim] = {}                    # id(original kernel) -> shim (stable across install cycles)
_TRUE_ORIG: dict[tuple[str, str], Any] = {}         # first-seen original JITFunction per target (never re-recorded)


def _originals() -> list[tuple[str, str, Any, Callable[..., None], Any]]:
    out = []
    for mod_name, attr, run, bound in _TARGETS:
        key = (mod_name, attr)
        if key not in _TRUE_ORIG:
            cur = getattr(importlib.import_module(mod_name), attr)
            if isinstance(cur, _DetShim):
                cur = cur.orig
            if not hasattr(cur, "arg_names"):
                raise RuntimeError(f"{mod_name}.{attr} is not a Triton JITFunction (foreign patch?): {cur!r}")
            _TRUE_ORIG[key] = cur
        out.append((mod_name, attr, _TRUE_ORIG[key], run, bound))
    return out


def install_g13_det_muon_zclip() -> int:
    """Activate the deterministic shims (refcounted). Returns the new refcount."""
    global _REFS, _ACTIVE, _BURIED
    with _LOCK:
        if _REFS == 0:
            _install_step_registry_hook()
            pairs: list[tuple[Any, Any]] = []
            for _mod, attr, orig, run, bound in _originals():
                pairs.append((orig, _SHIMS.setdefault(id(orig), _DetShim(attr, orig, run, bound))))
            if _COVER_COMM_HOOK:
                for mod_name, attr, repl in _PY_TARGETS:
                    key = (mod_name, attr)
                    if key not in _TRUE_ORIG_PY:
                        try:
                            cur = getattr(importlib.import_module(mod_name), attr)
                        except Exception:          # module unavailable: nothing to cover
                            continue
                        if cur is repl:
                            continue
                        _TRUE_ORIG_PY[key] = cur
                    pairs.append((_TRUE_ORIG_PY[key], repl))
            mods = list(sys.modules.values())
            for orig, shim in pairs:
                for m in mods:
                    d = getattr(m, "__dict__", None)
                    if not isinstance(d, dict):
                        continue
                    for name, val in list(d.items()):
                        if val is orig:
                            setattr(m, name, shim)
                            _PATCHES.append((m, name, orig, shim))
            _ACTIVE = True
            _BURIED = False
        _REFS += 1
        return _REFS


def uninstall_g13_det_muon_zclip() -> int:
    """Deactivate (refcounted). Restores every patched name that still holds our shim; a shim that was re-wrapped
    by a later patch is left in place as a pure pass-through to the original (buried-safe). Returns the refcount.

    The FINAL uninstall also (G17-A1 #3) invalidates the cached CUDA graphs of every live `MuonOptimizer` (incl.
    NorMuon / UnifiedAuxConv subclasses) and `CautiousAdamW` -- graphs captured while active bake in the shim kernels
    and the `_BUFS` partial scratch -- and only THEN releases `_BUFS` (after a device sync). The next step of each
    optimizer runs one eager warm-up with the restored original kernels and recaptures."""
    global _REFS, _ACTIVE, _BURIED
    with _LOCK:
        if _REFS == 0:
            return 0
        _REFS -= 1
        if _REFS == 0:
            _ACTIVE = False
            for m, name, orig, shim in _PATCHES:
                if getattr(m, name, None) is shim:
                    setattr(m, name, orig)
                else:
                    _BURIED = True
            _PATCHES.clear()
            _release_graphs_and_scratch()
        return _REFS


# =============================================================================
# Final-uninstall CUDA-graph invalidation + scratch release (G17-A1 #3)
# =============================================================================
#
# Graph caches (read-only audit):
#   MuonOptimizer (second_opt/optimizers/muon.py `_GroupPlan`, per `self._group_plans[k]`): `cg_graph` (mono),
#     `cg_phase_graphs` (stats/decomp/apply triple), keys `cg_key` / `cg_phase_key` / `cg_last_key`, capture caps
#     `cg_capture_count` / `cg_mono_capture_count` / `cg_phase_capture_count` (< 4), warm-up gate `cg_warmup_done` +
#     `cg_warmed_streams`; `MuonOptimizer._invalidate_cudagraphs()` resets graphs / keys / counts but NOT the warm-up
#     gate. Lab variants on the same plans: `_canon_warmed_streams` (dual_stream_cg_opt canonical CG) and
#     `_sb_warmed_streams` (opt_wave2 / unified_aux_conv_normuon super-bucket CG).
#   CautiousAdamW (second_opt/optimizers/common.py `_FastCAdamWPlan` at `self._fast_plan`; also driven by the gb300
#     `opt_ema/opt_wave6_fused_step.py` `_wave6_cadamw_step`, which calls `CautiousAdamW.step`): `cg_graph`, `cg_key`,
#     `cg_capture_count` (< 4), `warmed_streams`. `opt_ema/opt_wave2.py` keeps the same fields on
#     `self._wave2_cadamw_plan` (`warmed_streams` may be None).
# Registry: a WeakSet fed by a global optimizer step pre-hook while active (every Muon / C-AdamW whose wrapped
# `step` runs) plus a `gc` sweep at the final uninstall (instances driven through a replaced instance `step` that
# bypasses the class wrapper, or created before install). Weak: never keeps an optimizer alive.

_OPT_REGISTRY: "weakref.WeakSet[Any]" = weakref.WeakSet()
_STEP_HOOK: list[Any] = []                 # [RemovableHandle] while installed
_GC_SWEEP_ON_UNINSTALL = True              # test knob: False -> invalidate the step-hook registry only
_GRAPH_NONE_ATTRS = ("cg_graph", "cg_phase_graphs", "cg_key", "cg_phase_key", "cg_last_key")
_GRAPH_COUNT_ATTRS = ("cg_capture_count", "cg_mono_capture_count", "cg_phase_capture_count")
_WARM_SET_ATTRS = ("cg_warmed_streams", "warmed_streams", "_canon_warmed_streams", "_sb_warmed_streams")
_CADAMW_PLAN_ATTRS = ("_fast_plan", "_wave2_cadamw_plan")


def _graph_opt_types() -> tuple[type, ...]:
    """(MuonOptimizer, CautiousAdamW) among the LOADED modules (an unloaded module has no live instances)."""
    out = []
    for mod_name, cls_name in (("second_opt.optimizers.muon", "MuonOptimizer"), ("second_opt.optimizers.common", "CautiousAdamW")):
        c = getattr(sys.modules.get(mod_name), cls_name, None)
        if isinstance(c, type):
            out.append(c)
    return tuple(out)


def _registry_step_pre_hook(opt: Any, _args: Any, _kwargs: Any) -> None:
    if _ACTIVE:
        t = _graph_opt_types()
        if t and isinstance(opt, t):
            try:
                _OPT_REGISTRY.add(opt)
            except TypeError:                  # not weak-referenceable / unhashable: the gc sweep still finds it
                pass
    return None


def _install_step_registry_hook() -> None:
    if not _STEP_HOOK:
        from torch.optim.optimizer import register_optimizer_step_pre_hook
        _STEP_HOOK.append(register_optimizer_step_pre_hook(_registry_step_pre_hook))


def g13_register_optimizer(opt: Any) -> None:
    """Explicitly register an optimizer (any Muon / C-AdamW) for final-uninstall graph invalidation."""
    _OPT_REGISTRY.add(opt)


def _drop_plan_graphs(pl: Any) -> None:
    for a in _GRAPH_NONE_ATTRS:
        if hasattr(pl, a):
            setattr(pl, a, None)
    for a in _GRAPH_COUNT_ATTRS:
        if hasattr(pl, a):
            setattr(pl, a, 0)
    if hasattr(pl, "cg_warmup_done"):
        pl.cg_warmup_done = False
    for a in _WARM_SET_ATTRS:
        s = getattr(pl, a, None)
        if isinstance(s, set):
            s.clear()


def invalidate_optimizer_cudagraphs(opt: Any) -> int:
    """Drop every cached CUDA graph (+ keys, capture caps, warm-up gates) of one Muon / C-AdamW. Returns #plans."""
    n = 0
    muon_t = getattr(sys.modules.get("second_opt.optimizers.muon"), "MuonOptimizer", None)
    if isinstance(muon_t, type) and isinstance(opt, muon_t):
        inv = getattr(opt, "_invalidate_cudagraphs", None)
        if callable(inv):
            inv()
        plans = getattr(opt, "_group_plans", None)
        for pl in (plans.values() if isinstance(plans, dict) else ()):
            _drop_plan_graphs(pl)
            n += 1
    cad_t = getattr(sys.modules.get("second_opt.optimizers.common"), "CautiousAdamW", None)
    if isinstance(cad_t, type) and isinstance(opt, cad_t):
        for a in _CADAMW_PLAN_ATTRS:
            pl = getattr(opt, a, None)
            if pl is not None:
                _drop_plan_graphs(pl)
                n += 1
    return n


def _live_graph_optimizers() -> list[Any]:
    found: dict[int, Any] = {id(o): o for o in list(_OPT_REGISTRY)}
    t = _graph_opt_types()
    if _GC_SWEEP_ON_UNINSTALL and t:
        import gc
        for o in gc.get_objects():
            if issubclass(type(o), t):
                found.setdefault(id(o), o)
    return list(found.values())


def _release_graphs_and_scratch() -> None:
    """Final uninstall (under `_LOCK`): sync -> invalidate every live Muon / C-AdamW graph -> `_BUFS.clear()`."""
    capturing = bool(torch.cuda.is_available() and torch.cuda.is_initialized() and torch.cuda.is_current_stream_capturing())
    if not capturing:
        for dev in sorted({k[0] for k in _BUFS if isinstance(k[0], int)}):
            torch.cuda.synchronize(dev)        # no in-flight replay / launch still reads a scratch we are freeing
    opts = _live_graph_optimizers()
    plans = sum(invalidate_optimizer_cudagraphs(o) for o in opts)
    _STATS["graph_invalidated_optimizers"] = _STATS.get("graph_invalidated_optimizers", 0) + len(opts)
    _STATS["graph_invalidated_plans"] = _STATS.get("graph_invalidated_plans", 0) + plans
    if capturing:                              # never free memory a capture in progress may reference
        _STATS["bufs_kept_capturing"] = _STATS.get("bufs_kept_capturing", 0) + 1
    else:
        _STATS["bufs_released"] = _STATS.get("bufs_released", 0) + len(_BUFS)
        _BUFS.clear()
    _OPT_REGISTRY.clear()
    while _STEP_HOOK:
        _STEP_HOOK.pop().remove()


@contextlib.contextmanager
def g13_det_muon_zclip() -> Any:
    install_g13_det_muon_zclip()
    try:
        yield g13_det_muon_zclip_status()
    finally:
        uninstall_g13_det_muon_zclip()


def g13_det_muon_zclip_status() -> dict[str, Any]:
    with _LOCK:
        return {"active": _ACTIVE, "refs": _REFS, "buried": _BURIED,
                "patched": sorted({(getattr(m, "__name__", "?"), n) for m, n, _o, _s in _PATCHES}),
                "launches": dict(_STATS)}


__all__ = ["install_g13_det_muon_zclip", "uninstall_g13_det_muon_zclip", "g13_det_muon_zclip", "g13_det_muon_zclip_status",
           "g13_register_det_bf16_zclip_comm_hook", "g13_det_bf16_zclip_comm_hook", "g13_det_state_class",
           "g13_verify_ddp_deterministic", "G13_HOOK_NAME", "invalidate_optimizer_cudagraphs", "g13_register_optimizer"]
