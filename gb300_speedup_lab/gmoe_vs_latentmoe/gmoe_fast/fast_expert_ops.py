"""Blackwell sm_103 high-occupancy zero-padding routed-expert FFN & zero-copy GMoE-FS inference kernels.

Disjoint custom-op namespace: ``gb300_gmoe_fast::*``.

Key bottlenecks eliminated vs ``triton_grouped`` / ``triton_fullf`` / ``expert_ops``:
1. **High-Occupancy ``BM=64`` Chunked ``dau + dAct + dgate`` Backward (``_fast_dau_chunked_kernel``):**
   - Halves per-CTA accumulator footprint vs ``BM=128`` (doubles SM occupancy to hide ``H/dH/Aw`` HBM traffic).
   - Eliminates ``expert_bwd_misc`` completely: loads ``gate[src*K + slot]`` in-kernel (NO ``gate.index_select``!),
     scatters ``dgate[src*K + slot]`` directly (NO ``dgate.index_select(inv)`` + sentinel ``where``!), and emits
     ``src_w2 = where(gate==0, -1, src)`` in-kernel (exact ``gate==0`` with ``dY=inf`` safety, NO extra kernel!).
2. **Exact-Dividing ``BM=64/128, BN=64`` ``wgrad`` & ``grouped_rows`` Kernels:**
   - Eliminates 43.75% padding waste on T128 ``wgrad2`` (``192x192``) and 25% padding waste on ``fc2`` /
     ``dgrad_fc1`` / ``wgrad1`` (``64`` divides ``128, 192, 256, 384, 512`` with 0% waste!).
   - Native ``src < 0`` masking in ``wgrad`` so zero-gate rows contribute exact ``0.0`` even if ``dY`` has ``inf``.
3. **Full-D Single-CTA Deterministic Combine (``_fast_combine_kernel``):**
   - 1 CTA covers full ``D <= 256`` with fixed-order ``j=0..K-1`` FP32 accumulation (bitwise deterministic, no atomics).
4. **Zero-Copy Compact ``GMoE-FS`` ``active_map`` Inference (``HAS_ACTIVE_MAP`` ``_fast_gather_fc1_act_kernel`` + ``_fast_grouped_rows_kernel``):**
   - Takes ``active_experts [G, M]`` int32 directly via ``active_map`` indirection (eliminates 448 MiB/frame
     ``gather_active_expert_weights`` copy and 4x FC1 recompute across ``M=32`` L2-resident video frames!).
5. **Hybrid Peer Kernel Composition (Read-Only):**
   - Uses ``fused_router_sort.fused_counting_sort_route_meta`` (3-kernel atomic-free stable counting sort).
   - Optionally composes ``gluon_tcgen05_moe.gluon_fc2_combine_fwd`` / ``expert_resident_infer_fwd`` (for decode)
     and ``blackwell_fp8_nvfp4_moe.ExpertWeightCache`` (for MXFP8/W4A8 cached inference).

All custom ops register non-aliasing ``register_fake``, FP64-preserving ``AutocastCUDA``, zero host syncs,
and pass ``ptxas-blackwell --gpu-name=sm_103a -v`` with 0 B spills and SMEM <= 99 KiB.
"""
from __future__ import annotations

import importlib
import sys
import weakref
from typing import Any

import torch

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False

NS = "gb300_gmoe_fast"
ACT_SWIGLU = 0
ACT_RELU2 = 1
ACTS = {"swiglu": ACT_SWIGLU, "relu2": ACT_RELU2}

_EXPERT_COMPILED_AUDIT: dict[Any, Any] = {}


def _cdiv(a: int, b: int) -> int:
    return (a + b - 1) // b


def _next_pow2(n: int) -> int:
    if n <= 1:
        return 1
    return 1 << (n - 1).bit_length()


class _nullcontext:
    def __enter__(self):
        return None

    def __exit__(self, *args):
        return False


def _is_fake_or_compiling(t: torch.Tensor) -> bool:
    if torch.compiler.is_compiling():
        return True
    try:
        return bool(torch._subclasses.fake_tensor.is_fake(t))
    except Exception:
        return False


def _resolve_neg_conj(t: torch.Tensor) -> torch.Tensor:
    return t.resolve_neg().resolve_conj()


def _cuda_device_ctx(dev: torch.device, t: torch.Tensor | None = None):
    if dev.type == "cuda" and (t is None or not _is_fake_or_compiling(t)) and torch.cuda.is_available():
        return torch.cuda.device(dev)
    return _nullcontext()


def _is_capturing(device: torch.device | None) -> bool:
    if device is None or device.type != "cuda" or not torch.cuda.is_available():
        return False
    with torch.cuda.device(device):
        return bool(torch.cuda.is_current_stream_capturing())


def _import_moe_bench_submodule(submod: str):
    """Resolve ``moe_bench.<submod>`` across standalone and repo-root ``PYTHONPATH`` without duplicate loads."""
    short_name = f"moe_bench.{submod}"
    long_name = f"gb300_speedup_lab.gmoe_vs_latentmoe.moe_bench.{submod}"
    mod_s = sys.modules.get(short_name)
    if mod_s is not None and not getattr(getattr(mod_s, "__spec__", None), "_initializing", False):
        return mod_s
    mod_l = sys.modules.get(long_name)
    if mod_l is not None and not getattr(getattr(mod_l, "__spec__", None), "_initializing", False):
        return mod_l
    if mod_s is not None:
        order = (short_name, long_name)
    elif mod_l is not None:
        order = (long_name, short_name)
    elif "gb300_speedup_lab.gmoe_vs_latentmoe.moe_bench" in sys.modules and "moe_bench" not in sys.modules:
        order = (long_name, short_name)
    else:
        order = (short_name, long_name)
    last_exc: Exception | None = None
    for name in order:
        try:
            return importlib.import_module(name)
        except ImportError as exc:
            last_exc = exc
    assert last_exc is not None
    raise last_exc


_I32_LIM = (1 << 31) - 1


def _contig_16b(t: torch.Tensor) -> torch.Tensor:
    t = _resolve_neg_conj(t)
    c = t if t.is_contiguous() else t.contiguous()
    if _is_fake_or_compiling(c):
        return c
    return c if (c.data_ptr() & 15) == 0 else c.clone(memory_format=torch.contiguous_format)


def _sanitize_src_i32(src: torch.Tensor, s: int) -> torch.Tensor:
    src = _resolve_neg_conj(src)
    if src.dtype == torch.int32:
        return src.contiguous()
    s64 = src.to(torch.int64)
    lim = min(int(s), _I32_LIM)
    return torch.where((s64 >= 0) & (s64 < lim), s64, torch.full_like(s64, -1)).to(torch.int32).contiguous()


def _sanitize_slot_i32(slot: torch.Tensor, k: int) -> torch.Tensor:
    slot = _resolve_neg_conj(slot)
    if slot.dtype == torch.int32:
        return slot.contiguous()
    s64 = slot.to(torch.int64)
    lim = min(int(k), _I32_LIM)
    return torch.where((s64 >= 0) & (s64 < lim), s64, torch.full_like(s64, -1)).to(torch.int32).contiguous()


def _sanitize_inv_i32(inv: torch.Tensor, r_lim: int) -> torch.Tensor:
    inv = _resolve_neg_conj(inv)
    if inv.dtype == torch.int32:
        return inv.contiguous()
    i64 = inv.to(torch.int64)
    lim = min(int(r_lim), _I32_LIM)
    return torch.where((i64 >= 0) & (i64 < lim), i64, torch.full_like(i64, -1)).to(torch.int32).contiguous()


_MONOTONIC_OFFS_MAP: weakref.WeakKeyDictionary[Any, tuple[int, int, int, int]] = weakref.WeakKeyDictionary()


def _mark_offs_monotonic(offs: torch.Tensor, r_lim: int) -> torch.Tensor:
    if (
        isinstance(offs, torch.Tensor)
        and offs.dtype == torch.int32
        and not _is_fake_or_compiling(offs)
        and not offs.is_inference()
        and not offs.is_neg()
        and not offs.is_conj()
    ):
        try:
            _MONOTONIC_OFFS_MAP[offs.untyped_storage()] = (
                int(offs.storage_offset()),
                int(offs._version),
                int(offs.numel()),
                int(r_lim),
            )
        except Exception:
            pass
    return offs


def _is_offs_monotonic(offs: torch.Tensor, r_lim: int) -> bool:
    if (
        not isinstance(offs, torch.Tensor)
        or offs.dtype != torch.int32
        or _is_fake_or_compiling(offs)
        or offs.is_inference()
        or offs.is_neg()
        or offs.is_conj()
    ):
        return False
    try:
        ent = _MONOTONIC_OFFS_MAP.get(offs.untyped_storage())
        if ent is None:
            return False
        off0, ver0, nel0, r0 = ent
        return (
            off0 == int(offs.storage_offset())
            and ver0 == int(offs._version)
            and nel0 == int(offs.numel())
            and r0 <= int(r_lim)
        )
    except Exception:
        return False


def _sanitize_offs_i32(offs: torch.Tensor, r_lim, *, checked: bool = False) -> torch.Tensor:
    offs = _resolve_neg_conj(offs)
    if (checked or (isinstance(r_lim, int) and _is_offs_monotonic(offs, r_lim))) and offs.dtype == torch.int32:
        return offs.contiguous()
    if isinstance(offs.shape[0], int) and int(offs.shape[0]) == 0:
        return _mark_offs_monotonic(offs.to(torch.int32).contiguous(), int(r_lim) if isinstance(r_lim, int) else 0)
    if isinstance(r_lim, int):
        lim = min(max(int(r_lim), 0), _I32_LIM)
        o64 = offs.to(torch.int64).clamp(0, lim)
    else:
        o64 = offs.to(torch.int64).clamp_min(0).clamp_max(r_lim).clamp_max(_I32_LIM)
    out = torch.cummax(o64, dim=0).values.to(torch.int32).contiguous()
    return _mark_offs_monotonic(out, min(int(r_lim), _I32_LIM)) if isinstance(r_lim, int) else out


def _sanitize_te_i32(te: torch.Tensor, e_lim: int, *, checked: bool = False) -> torch.Tensor:
    te = _resolve_neg_conj(te)
    # All Triton tile-map consumers guard `(e < 0) | (e >= E)` in-kernel (zero extra HBM launch for int32!).
    if te.dtype == torch.int32:
        return te.contiguous()
    t64 = te.to(torch.int64)
    lim = min(max(int(e_lim), 0), _I32_LIM)
    return torch.where((t64 >= 0) & (t64 < lim), t64, torch.full_like(t64, -1)).to(torch.int32).contiguous()


def _sanitize_ts_i32(ts: torch.Tensor, r_lim: int, *, checked: bool = False) -> torch.Tensor:
    ts = _resolve_neg_conj(ts)
    # All Triton tile-map consumers clamp `r0` to `[0, R]` in-kernel (zero extra HBM launch for int32!).
    if ts.dtype == torch.int32:
        return ts.contiguous()
    lim = min(max(int(r_lim), 0), _I32_LIM)
    return ts.to(torch.int64).clamp(0, lim).to(torch.int32).contiguous()


def _record_compiled(key: Any, ck: Any, device: torch.device | None = None) -> None:
    if ck is not None and not _is_capturing(device):
        _EXPERT_COMPILED_AUDIT[key] = ck


def get_expert_ops_compiled_kernels() -> dict[Any, Any]:
    return dict(_EXPERT_COMPILED_AUDIT)


def clear_expert_ops_caches() -> None:
    _EXPERT_COMPILED_AUDIT.clear()
    _MONOTONIC_OFFS_MAP.clear()


def _check_int32_limits(r, e, w1: torch.Tensor, w2: torch.Tensor) -> None:
    # Ensure (o - prev + BM - 1) in _fast_tile_map_kernel and cdiv(r, bm) + e NEVER overflow signed int32!
    if isinstance(r, int) and isinstance(e, int):
        if r + 128 * max(e, 1) >= (1 << 31) - 4096:
            raise ValueError("fast_expert_ffn: routed rows + tile pad and per-expert weight size must fit signed int32")
    if isinstance(w1.shape[1], int) and isinstance(w1.shape[2], int):
        if w1.shape[1] * w1.shape[2] >= (1 << 31):
            raise ValueError("fast_expert_ffn: routed rows + tile pad and per-expert weight size must fit signed int32")
    if isinstance(w2.shape[1], int) and isinstance(w2.shape[2], int):
        if w2.shape[1] * w2.shape[2] >= (1 << 31):
            raise ValueError("fast_expert_ffn: routed rows + tile pad and per-expert weight size must fit signed int32")


def _try_counting_sort(idx: torch.Tensor, num_experts: int):
    """Run peer 3-kernel atomic-free counting sort with sentinel bucket E (supports idx in [0, E])."""
    fused_counting_sort_route_meta = _import_moe_bench_submodule(
        "kernels.fused_router_sort"
    ).fused_counting_sort_route_meta

    idx_c = _resolve_neg_conj(idx)
    with _cuda_device_ctx(idx_c.device, idx_c):
        # Allocate E+1 buckets so zero-expert sentinels (idx == E) sort cleanly into bucket E (rows >= offs[E-1])!
        perm, src, slot, inv, offs_e1, _cnt = fused_counting_sort_route_meta(idx_c, num_experts + 1)
    offs_out = _mark_offs_monotonic(offs_e1[:num_experts].contiguous(), int(idx_c.numel()))
    return perm, src, slot, inv, offs_out


# =============================================================================
# Triton Kernels (Blackwell sm_103, 0 B spills, SMEM <= 99 KiB)
# =============================================================================

if _HAS_TRITON:

    @triton.jit
    def _i32_max_scan_op(a, b):
        return tl.maximum(a, b)

    @triton.jit
    def _fast_tile_map_kernel(
        offs_ptr, te_ptr, ts_ptr, E, R, P,
        BM: tl.constexpr,
        BLOCK_E: tl.constexpr,
        BLOCK_J: tl.constexpr,
    ):
        """Device-only monotonic tile map for BM=64 or BM=128 (cummax-clamped to [0, R], int64-safe cnt + BM - 1)."""
        e = tl.program_id(0)
        i = tl.arange(0, BLOCK_E)
        m = i < E
        raw_o = tl.load(offs_ptr + i, mask=m, other=0)
        raw_prev = tl.load(offs_ptr + i - 1, mask=m & (i > 0), other=0)
        p_cl = tl.where(m & (i > 0), tl.minimum(tl.maximum(raw_prev, 0), R), 0)
        o_cl = tl.where(m, tl.minimum(tl.maximum(raw_o, 0), R), 0)
        r0_all = tl.associative_scan(p_cl, 0, _i32_max_scan_op)
        r1_all = tl.associative_scan(o_cl, 0, _i32_max_scan_op)
        cnt = tl.where(m, r1_all - r0_all, 0)
        tiles = tl.where(cnt > 0, ((cnt.to(tl.int64) + (BM - 1)) // BM).to(tl.int32), 0)
        incl = tl.cumsum(tiles, 0)
        sel = i == e
        my_tiles = tl.sum(tl.where(sel, tiles, 0), 0)
        start64 = (tl.sum(tl.where(sel, incl, 0), 0) - my_tiles).to(tl.int64)
        row0_64 = tl.sum(tl.where(sel, r0_all, 0), 0).to(tl.int64)
        P64 = tl.full((), 0, tl.int64) + P
        for j0 in range(0, my_tiles, BLOCK_J):
            j = j0 + tl.arange(0, BLOCK_J)
            j64 = j.to(tl.int64)
            out_idx = start64 + j64
            jm = (j < my_tiles) & (out_idx >= 0) & (out_idx < P64)
            tl.store(te_ptr + out_idx, tl.zeros([BLOCK_J], dtype=tl.int32) + e, mask=jm)
            tl.store(ts_ptr + out_idx, (row0_64 + j64 * BM).to(tl.int32), mask=jm)

    @triton.jit(do_not_specialize=["R", "C", "E", "stride_m"])
    def _zero_tail_rows_kernel(
        buf_ptr, offs_ptr, R, C, E, stride_m,
        BLOCK_C: tl.constexpr,
    ):
        """1-load early-exit zeroing of unrouted/sentinel tail rows [offs[E-1], R) (0 HBM traffic when offs[E-1] >= R)."""
        has_e = E > 0
        raw_nv = tl.load(offs_ptr + tl.maximum(E - 1, 0), mask=has_e, other=0)
        nvalid = tl.where(has_e, tl.minimum(tl.maximum(raw_nv, 0), R), 0)
        if nvalid >= R:
            return
        R64 = tl.full((), 0, tl.int64) + R
        nv64 = nvalid.to(tl.int64)
        n_tail = R64 - nv64
        n_col_tiles = tl.cdiv(C, BLOCK_C)
        tot = n_tail * n_col_tiles
        pid = tl.program_id(0).to(tl.int64)
        step = tl.num_programs(0).to(tl.int64)
        z = tl.zeros([BLOCK_C], dtype=buf_ptr.dtype.element_ty)
        while pid < tot:
            r_idx = nv64 + (pid // n_col_tiles)
            c_tile = pid % n_col_tiles
            cols = c_tile * BLOCK_C + tl.arange(0, BLOCK_C)
            tl.store(buf_ptr + r_idx * stride_m + cols, z, mask=(r_idx < R64) & (cols < C))
            pid += step

    @triton.jit
    def _fast_gather_fc1_act_kernel(
        x_ptr, src_ptr, w1_ptr, offs_ptr, te_ptr, ts_ptr, active_map_ptr, nan_flag_ptr, h_ptr, a_ptr,
        D, Fdim, S, R, E, E_W, stride_x, stride_w1e, stride_h, stride_a,
        HAS_ACTIVE_MAP: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
        SAVE_H: tl.constexpr,
        ACT: tl.constexpr,
    ):
        """High-occupancy gather + FC1 + SwiGLU/ReLU^2 (exact BN=64 divides 192/256 with 0% padding waste).

        Supports zero-copy ``active_map`` indirection for ``GMoE-FS`` inference (0 weight gather copy!),
        in-kernel ``[0, E_W)`` expert weight bounds safety, and epilogue ``nan_flag`` for ``0*Inf -> 0.0`` repair.
        """
        nch = tl.cdiv(Fdim, BN)
        pid = tl.program_id(0)
        pid_m = pid // nch
        pid_n = pid % nch
        e = tl.load(te_ptr + pid_m)
        if (e < 0) | (e >= E):
            return
        r0 = tl.minimum(tl.maximum(tl.load(ts_ptr + pid_m), 0), R)
        r1 = tl.minimum(tl.maximum(tl.load(offs_ptr + e), r0), R)
        rows = r0 + tl.arange(0, BM)
        rm = (rows >= 0) & (rows < r1) & (rows < R)
        rows64 = rows.to(tl.int64)
        n = pid_n * BN + tl.arange(0, BN)
        nm = n < Fdim
        if HAS_ACTIVE_MAP:
            e_w = tl.load(active_map_ptr + e).to(tl.int64)
        else:
            e_w = e.to(tl.int64)
        if (e_w < 0) | (e_w >= E_W):
            om0 = rm[:, None] & nm[None, :]
            if SAVE_H:
                hp0 = h_ptr + rows64[:, None] * stride_h + n[None, :]
                zh = tl.zeros([BM, BN], dtype=h_ptr.dtype.element_ty)
                tl.store(hp0, zh, mask=om0)
                if ACT == 0:
                    tl.store(hp0 + Fdim, zh, mask=om0)
            tl.store(
                a_ptr + rows64[:, None] * stride_a + n[None, :],
                tl.zeros([BM, BN], dtype=a_ptr.dtype.element_ty),
                mask=om0,
            )
            return
        src32 = tl.load(src_ptr + rows64, mask=rm, other=-1)
        valid_r = rm & (src32 >= 0) & (src32 < S)
        src = tl.where(valid_r, src32, 0).to(tl.int64)
        wbase = w1_ptr + e_w * stride_w1e
        accg = tl.zeros([BM, BN], dtype=tl.float32)
        if ACT == 0:
            accu = tl.zeros([BM, BN], dtype=tl.float32)
        for k0 in range(0, D, BK):
            kk = k0 + tl.arange(0, BK)
            km = kk < D
            xa = tl.load(x_ptr + src[:, None] * stride_x + kk[None, :], mask=valid_r[:, None] & km[None, :], other=0.0)
            wg = tl.load(wbase + n[None, :] * D + kk[:, None], mask=km[:, None] & nm[None, :], other=0.0)
            accg = tl.dot(xa, wg, accg)
            if ACT == 0:
                wu = tl.load(wbase + (n + Fdim)[None, :] * D + kk[:, None], mask=km[:, None] & nm[None, :], other=0.0)
                accu = tl.dot(xa, wu, accu)
        hg = accg.to(h_ptr.dtype.element_ty)
        om = rm[:, None] & nm[None, :]
        if ACT == 0:
            hu = accu.to(h_ptr.dtype.element_ty)
            if BK == 32:
                if nan_flag_ptr.dtype.is_ptr():
                    if tl.max(tl.max((om & ((hg != hg) | (hu != hu))).to(tl.int32), axis=1), axis=0) != 0:
                        tl.store(nan_flag_ptr, 1)
            if SAVE_H:
                hp = h_ptr + rows64[:, None] * stride_h + n[None, :]
                tl.store(hp, hg, mask=om)
                tl.store(hp + Fdim, hu, mask=om)
            g = hg.to(tl.float32)
            u = hu.to(tl.float32)
            a = g * tl.sigmoid(g) * u
        else:
            if BK == 32:
                if nan_flag_ptr.dtype.is_ptr():
                    if tl.max(tl.max((om & (hg != hg)).to(tl.int32), axis=1), axis=0) != 0:
                        tl.store(nan_flag_ptr, 1)
            if SAVE_H:
                hp = h_ptr + rows64[:, None] * stride_h + n[None, :]
                tl.store(hp, hg, mask=om)
            g = hg.to(tl.float32)
            rl = tl.where(g != g, g, tl.maximum(g, 0.0))
            a = rl * rl
        a_out = a.to(a_ptr.dtype.element_ty)
        tl.store(a_ptr + rows64[:, None] * stride_a + n[None, :], a_out, mask=om)
        if BK != 32:
            if nan_flag_ptr.dtype.is_ptr():
                if tl.sum((om & (a_out != a_out)).to(tl.int32)) != 0:
                    tl.store(nan_flag_ptr, 1)

    @triton.jit
    def _repair_nan_fc1_kernel(
        x_ptr, src_ptr, w1_ptr, offs_ptr, te_ptr, ts_ptr, active_map_ptr, nan_flag_ptr, h_ptr, a_ptr,
        D, Fdim, S, R, E, E_W, n_tiles_m, stride_x, stride_w1e, stride_h, stride_a,
        HAS_ACTIVE_MAP: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        SAVE_H: tl.constexpr,
        ACT: tl.constexpr,
    ):
        """Early-exit (1-load no-op when finite) element-level ``0 * Inf -> 0.0`` repair for ``_fast_gather_fc1_act_kernel``."""
        if tl.load(nan_flag_ptr) == 0:
            return
        nch = tl.cdiv(Fdim, BN)
        tot_tiles = n_tiles_m * nch
        pid = tl.program_id(0)
        step = tl.num_programs(0)
        while pid < tot_tiles:
            pid_m = pid // nch
            pid_n = pid % nch
            e = tl.load(te_ptr + pid_m)
            if (e >= 0) & (e < E):
                r0_base = tl.minimum(tl.maximum(tl.load(ts_ptr + pid_m), 0), R)
                r1 = tl.minimum(tl.maximum(tl.load(offs_ptr + e), r0_base), R)
                n = pid_n * BN + tl.arange(0, BN)
                nm = n < Fdim
                e_w = tl.load(active_map_ptr + e).to(tl.int64) if HAS_ACTIVE_MAP else e.to(tl.int64)
                if (e_w >= 0) & (e_w < E_W):
                    wbase = w1_ptr + e_w * stride_w1e
                    r1_tile = tl.minimum(r1, r0_base + BM)
                    rs = r0_base
                    while rs < r1_tile:
                        row_ok = (rs >= 0) & (rs < R)
                        rs64 = tl.where(row_ok, rs, 0).to(tl.int64)
                        om = row_ok & nm
                        cur_a = tl.load(a_ptr + rs64 * stride_a + n, mask=om, other=0.0)
                        has_nan = tl.sum((om & (cur_a != cur_a)).to(tl.int32), axis=0) != 0
                        src32 = tl.load(src_ptr + rs64, mask=row_ok & has_nan, other=-1)
                        valid_r = row_ok & has_nan & (src32 >= 0) & (src32 < S)
                        src = tl.where(valid_r, src32, 0).to(tl.int64)
                        accg = tl.zeros([BN], dtype=tl.float32)
                        accu = tl.zeros([BN], dtype=tl.float32)
                        ks = 0
                        k_lim = tl.where(has_nan, D, 0)
                        while ks < k_lim:
                            x_s = tl.load(x_ptr + src * stride_x + ks, mask=valid_r, other=0.0).to(tl.float32)
                            wg_s = tl.load(wbase + n.to(tl.int64) * D + ks, mask=nm & valid_r, other=0.0).to(tl.float32)
                            accg += tl.where((x_s == 0.0) | (wg_s == 0.0), 0.0, x_s * wg_s)
                            if ACT == 0:
                                wu_s = tl.load(wbase + (n + Fdim).to(tl.int64) * D + ks, mask=nm & valid_r, other=0.0).to(tl.float32)
                                accu += tl.where((x_s == 0.0) | (wu_s == 0.0), 0.0, x_s * wu_s)
                            ks += 1
                        hg = accg.to(h_ptr.dtype.element_ty)
                        om_w = om & has_nan
                        if SAVE_H:
                            tl.store(h_ptr + rs64 * stride_h + n, hg, mask=om_w)
                        if ACT == 0:
                            hu = accu.to(h_ptr.dtype.element_ty)
                            if SAVE_H:
                                tl.store(h_ptr + rs64 * stride_h + (n + Fdim), hu, mask=om_w)
                            g = hg.to(tl.float32)
                            a_rep = g * tl.sigmoid(g) * hu.to(tl.float32)
                        else:
                            g = hg.to(tl.float32)
                            rl = tl.where(g != g, g, tl.maximum(g, 0.0))
                            a_rep = rl * rl
                        tl.store(a_ptr + rs64 * stride_a + n, a_rep.to(a_ptr.dtype.element_ty), mask=om_w)
                        rs += 1
            pid += step

    @triton.jit
    def _fast_dau_epi(
        acc, rows64, rm, n, Fdim, h_ptr, gr, dh_ptr, aw_ptr, aw_flag_ptr,
        stride_h, stride_dh, stride_aw,
        ACT: tl.constexpr,
        COMPUTE_DGATE: tl.constexpr = True,
    ):
        nm = n < Fdim
        om = rm[:, None] & nm[None, :]
        hp = h_ptr + rows64[:, None] * stride_h + n[None, :]
        g = tl.load(hp, mask=om, other=0.0).to(tl.float32)
        dhp = dh_ptr + rows64[:, None] * stride_dh + n[None, :]
        gr0 = gr[:, None] == 0.0
        da_ = tl.where(gr0 | (acc == 0.0), 0.0, acc * gr[:, None])
        if ACT == 0:
            u = tl.load(hp + Fdim, mask=om, other=0.0).to(tl.float32)
            s = tl.sigmoid(g)
            silu = g * s
            a = silu * u
            dg_f = u * (s * (1.0 + g * (1.0 - s)))
            dg = tl.where((da_ == 0.0) | (dg_f == 0.0), 0.0, da_ * dg_f)
            du = tl.where((da_ == 0.0) | (silu == 0.0), 0.0, da_ * silu)
            tl.store(dhp, dg.to(dh_ptr.dtype.element_ty), mask=om)
            tl.store(dhp + Fdim, du.to(dh_ptr.dtype.element_ty), mask=om)
        else:
            rl = tl.where(g != g, g, tl.maximum(g, 0.0))
            a = rl * rl
            tl.store(dhp, tl.where((da_ == 0.0) | (g <= 0.0), 0.0, da_ * 2.0 * rl).to(dh_ptr.dtype.element_ty), mask=om)
        # Round activation to forward's stored BF16 precision before aw & dgate dot (#1545 :216)!
        a_rnd = a.to(dh_ptr.dtype.element_ty).to(tl.float32)
        aw_val = tl.where(gr0 | (a_rnd == 0.0), 0.0, a_rnd * gr[:, None])
        aw_bf16 = aw_val.to(aw_ptr.dtype.element_ty)
        tl.store(aw_ptr + rows64[:, None] * stride_aw + n[None, :], aw_bf16, mask=om)
        if aw_flag_ptr.dtype.is_ptr():
            aw_f = aw_bf16.to(tl.float32)
            bad_m = om & (
                ((acc - acc) != 0.0)
                | ((~gr0) & (a_rnd != 0.0) & (~((tl.abs(aw_f) >= 1.1754944e-38) & (tl.abs(aw_f) < float("inf")))))
            )
            if tl.max(tl.max(bad_m.to(tl.int32), axis=1), axis=0) != 0:
                tl.store(aw_flag_ptr, 1)
        return tl.sum(tl.where(om & (a_rnd != 0.0) & (acc != 0.0), acc * a_rnd, 0.0), axis=1)

    @triton.jit(do_not_specialize=["S", "R", "E", "K_slots", "n_chunks"])
    def _dgate_reduce_scatter_kernel(
        dgp_ptr, src_ptr, slot_ptr, offs_ptr, dgate_out_ptr,
        S, R, E, K_slots, n_chunks,
        BLOCK_R: tl.constexpr,
        MAX_NCH: tl.constexpr,
    ):
        """1-launch deterministic sum over n_chunks + direct scatter into dgate[src*K + slot] (sentinel-safe!)."""
        pid = tl.program_id(0).to(tl.int64)
        rows = pid * BLOCK_R + tl.arange(0, BLOCK_R).to(tl.int64)
        R64 = tl.full((), 0, tl.int64) + R
        has_e = E > 0
        raw_nv = tl.load(offs_ptr + tl.maximum(E - 1, 0), mask=has_e, other=0).to(tl.int64)
        nvalid = tl.where(has_e, tl.minimum(tl.maximum(raw_nv, 0), R64), 0)
        rm = (rows >= 0) & (rows < R64) & (rows < nvalid)
        acc = tl.zeros([BLOCK_R], dtype=tl.float32)
        for c in range(0, MAX_NCH):
            if c < n_chunks:
                acc += tl.load(dgp_ptr + rows * n_chunks + c, mask=rm, other=0.0)
        src32 = tl.load(src_ptr + rows, mask=rm, other=-1)
        slot32 = tl.load(slot_ptr + rows, mask=rm, other=-1)
        ok = rm & (src32 >= 0) & (src32 < S) & (slot32 >= 0) & (slot32 < K_slots)
        src = tl.where(ok, src32, 0).to(tl.int64)
        slot = tl.where(ok, slot32, 0).to(tl.int64)
        tl.store(dgate_out_ptr + src * (tl.full((), 0, tl.int64) + K_slots) + slot, acc, mask=ok)

    @triton.jit
    def _fast_dau_chunked_kernel(
        dy_ptr, src_ptr, slot_ptr, w2_ptr, offs_ptr, te_ptr, ts_ptr,
        h_ptr, gate_ptr, dh_ptr, aw_ptr, dgp_ptr, src_w2_ptr, aw_flag_ptr,
        Dout, Fdim, S, R, E, K_slots, stride_dy, stride_w2e, stride_h, stride_dh, stride_aw, n_chunks,
        BM: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
        ACT: tl.constexpr,
        COMPUTE_DGATE: tl.constexpr = True,
    ):
        """Chunked high-occupancy BM=64 dau + dAct + direct gate load (<128 regs -> >=2 CTAs/SM, 0 B spills)."""
        pid = tl.program_id(0)
        pid_m = pid // n_chunks
        pid_n = pid % n_chunks
        e = tl.load(te_ptr + pid_m)
        if (e < 0) | (e >= E):
            return
        r0 = tl.minimum(tl.maximum(tl.load(ts_ptr + pid_m), 0), R)
        r1 = tl.minimum(tl.maximum(tl.load(offs_ptr + e), r0), R)
        rows = r0 + tl.arange(0, BM)
        rm = (rows >= 0) & (rows < r1) & (rows < R)
        rows64 = rows.to(tl.int64)
        src32 = tl.load(src_ptr + rows64, mask=rm, other=-1)
        slot32 = tl.load(slot_ptr + rows64, mask=rm, other=-1)
        valid_r = rm & (src32 >= 0) & (src32 < S) & (slot32 >= 0) & (slot32 < K_slots)
        src = tl.where(valid_r, src32, 0).to(tl.int64)
        slot64 = tl.where(valid_r, slot32, 0).to(tl.int64)
        g_idx = src * (tl.full((), 0, tl.int64) + K_slots) + slot64
        n = pid_n * BN + tl.arange(0, BN)
        nm = n < Fdim
        wbase = w2_ptr + e.to(tl.int64) * stride_w2e
        acc = tl.zeros([BM, BN], dtype=tl.float32)
        dy_nz = tl.zeros([BM], dtype=tl.int32)
        for k0 in range(0, Dout, BK):
            kk = k0 + tl.arange(0, BK)
            km = kk < Dout
            da = tl.load(dy_ptr + src[:, None] * stride_dy + kk[None, :], mask=valid_r[:, None] & km[None, :], other=0.0)
            dy_nz = dy_nz | tl.max((da != 0.0).to(tl.int32), axis=1)
            w = tl.load(wbase + kk[:, None] * Fdim + n[None, :], mask=km[:, None] & nm[None, :], other=0.0)
            acc = tl.dot(da, w, acc)
        row_dead = (dy_nz == 0) | (~valid_r)
        acc = tl.where(row_dead[:, None], 0.0, acc)
        gr = tl.where(row_dead, 0.0, tl.load(gate_ptr + g_idx, mask=valid_r, other=0.0).to(tl.float32))
        if pid_n == 0:
            tl.store(src_w2_ptr + rows64, tl.where((gr == 0.0) | row_dead, -1, src32), mask=rm)
        part = _fast_dau_epi(acc, rows64, rm, n, Fdim, h_ptr, gr, dh_ptr, aw_ptr, aw_flag_ptr, stride_h, stride_dh, stride_aw, ACT, COMPUTE_DGATE)
        if COMPUTE_DGATE:
            tl.store(dgp_ptr + rows64 * n_chunks + pid_n, tl.where(row_dead, 0.0, part), mask=rm)

    @triton.jit
    def _repair_dau_chunked_kernel(
        dy_ptr, src_ptr, slot_ptr, w2_ptr, offs_ptr, te_ptr, ts_ptr,
        h_ptr, gate_ptr, dh_ptr, dgp_ptr, aw_flag_ptr,
        Dout, Fdim, S, R, E, K_slots, n_tiles_m, stride_dy, stride_w2e, stride_h, stride_dh, n_chunks,
        BM: tl.constexpr,
        BN: tl.constexpr,
        ACT: tl.constexpr,
        COMPUTE_DGATE: tl.constexpr = True,
    ):
        """Early-exit (1-load no-op when finite) zero-safe FP32 ``acc`` & ``(dy * gate) @ w2`` repair for ``_fast_dau_chunked_kernel``."""
        if tl.load(aw_flag_ptr) == 0:
            return
        tot_tiles = n_tiles_m * n_chunks
        pid = tl.program_id(0)
        step = tl.num_programs(0)
        K64 = tl.full((), 0, tl.int64) + K_slots
        while pid < tot_tiles:
            pid_m = pid // n_chunks
            pid_n = pid % n_chunks
            e = tl.load(te_ptr + pid_m)
            if (e >= 0) & (e < E):
                r0_base = tl.minimum(tl.maximum(tl.load(ts_ptr + pid_m), 0), R)
                r1 = tl.minimum(tl.maximum(tl.load(offs_ptr + e), r0_base), R)
                n = pid_n * BN + tl.arange(0, BN)
                nm = n < Fdim
                wbase = w2_ptr + e.to(tl.int64) * stride_w2e
                r1_tile = tl.minimum(r1, r0_base + BM)
                rs = r0_base
                while rs < r1_tile:
                    row_ok = (rs >= 0) & (rs < R)
                    rs64 = tl.where(row_ok, rs, 0).to(tl.int64)
                    src32 = tl.load(src_ptr + rs64, mask=row_ok, other=-1)
                    slot32 = tl.load(slot_ptr + rs64, mask=row_ok, other=-1)
                    valid_r = row_ok & (src32 >= 0) & (src32 < S) & (slot32 >= 0) & (slot32 < K_slots)
                    src = tl.where(valid_r, src32, 0).to(tl.int64)
                    slot64 = tl.where(valid_r, slot32, 0).to(tl.int64)
                    gr = tl.where(valid_r, tl.load(gate_ptr + src * K64 + slot64, mask=valid_r, other=0.0).to(tl.float32), 0.0)
                    gr0 = (gr == 0.0) | (~valid_r)
                    acc = tl.zeros([BN], dtype=tl.float32)
                    da_ = tl.zeros([BN], dtype=tl.float32)
                    dy_nz = 0
                    ks = 0
                    while ks < Dout:
                        da_s = tl.load(dy_ptr + src * stride_dy + ks, mask=valid_r, other=0.0).to(tl.float32)
                        dy_nz = dy_nz | tl.where(da_s != 0.0, 1, 0)
                        w_s = tl.load(wbase + ks * Fdim + n, mask=nm & valid_r, other=0.0).to(tl.float32)
                        acc += tl.where((da_s == 0.0) | (w_s == 0.0), 0.0, da_s * w_s)
                        dy_g = tl.where((da_s == 0.0) | gr0, 0.0, da_s * gr)
                        p_da = tl.where(
                            tl.abs(dy_g) < float("inf"),
                            dy_g * w_s,
                            da_s * (w_s * gr),
                        )
                        da_ += tl.where((da_s == 0.0) | gr0 | (w_s == 0.0), 0.0, p_da)
                        ks += 1
                    dead = (dy_nz == 0) | (~valid_r)
                    acc = tl.where(dead, 0.0, acc)
                    da_ = tl.where(dead, 0.0, da_)
                    om = row_ok & nm
                    hp = h_ptr + rs64 * stride_h + n
                    dhp = dh_ptr + rs64 * stride_dh + n
                    g = tl.load(hp, mask=om & valid_r, other=0.0).to(tl.float32)
                    if ACT == 0:
                        u = tl.load(hp + Fdim, mask=om & valid_r, other=0.0).to(tl.float32)
                        s_v = tl.sigmoid(g)
                        silu = g * s_v
                        a_v = silu * u
                        dg_f = u * (s_v * (1.0 + g * (1.0 - s_v)))
                        dg = tl.where((da_ == 0.0) | (dg_f == 0.0) | dead, 0.0, da_ * dg_f)
                        du = tl.where((da_ == 0.0) | (silu == 0.0) | dead, 0.0, da_ * silu)
                        tl.store(dhp, dg.to(dh_ptr.dtype.element_ty), mask=om)
                        tl.store(dhp + Fdim, du.to(dh_ptr.dtype.element_ty), mask=om)
                    else:
                        rl = tl.where(g != g, g, tl.maximum(g, 0.0))
                        a_v = rl * rl
                        tl.store(dhp, tl.where((da_ == 0.0) | (g <= 0.0) | dead, 0.0, da_ * 2.0 * rl).to(dh_ptr.dtype.element_ty), mask=om)
                    if COMPUTE_DGATE:
                        a_rnd = a_v.to(dh_ptr.dtype.element_ty).to(tl.float32)
                        part = tl.sum(tl.where(om & (~dead) & (a_rnd != 0.0) & (acc != 0.0), acc * a_rnd, 0.0), axis=0)
                        tl.store(dgp_ptr + rs64 * n_chunks + pid_n, tl.where(dead, 0.0, part), mask=row_ok)
                    rs += 1
            pid += step

    @triton.jit
    def _fast_grouped_rows_kernel(
        a_ptr, b_ptr, out_ptr, offs_ptr, te_ptr, ts_ptr, active_map_ptr, nan_flag_ptr,
        K, N, R, E, E_W, stride_a, stride_be, stride_bk, stride_bn, stride_o,
        HAS_ACTIVE_MAP: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
    ):
        """Row-grouped GEMM with exact-dividing BN=64 + optional zero-copy active_map indirection."""
        nch = tl.cdiv(N, BN)
        pid = tl.program_id(0)
        pid_m = pid // nch
        pid_n = pid % nch
        e = tl.load(te_ptr + pid_m)
        if (e < 0) | (e >= E):
            return
        r0 = tl.minimum(tl.maximum(tl.load(ts_ptr + pid_m), 0), R)
        r1 = tl.minimum(tl.maximum(tl.load(offs_ptr + e), r0), R)
        rows = r0 + tl.arange(0, BM)
        rm = (rows >= 0) & (rows < r1) & (rows < R)
        rows64 = rows.to(tl.int64)
        n = (pid_n * BN + tl.arange(0, BN)).to(tl.int64)
        nm = n < N
        if HAS_ACTIVE_MAP:
            e_w = tl.load(active_map_ptr + e).to(tl.int64)
        else:
            e_w = e.to(tl.int64)
        if (e_w < 0) | (e_w >= E_W):
            tl.store(
                out_ptr + rows64[:, None] * stride_o + n[None, :],
                tl.zeros([BM, BN], dtype=out_ptr.dtype.element_ty),
                mask=rm[:, None] & nm[None, :],
            )
            return
        bbase = b_ptr + e_w * stride_be
        acc = tl.zeros([BM, BN], dtype=tl.float32)
        for k0 in range(0, K, BK):
            kk = (k0 + tl.arange(0, BK)).to(tl.int64)
            km = kk < K
            a = tl.load(a_ptr + rows64[:, None] * stride_a + kk[None, :], mask=rm[:, None] & km[None, :], other=0.0)
            b = tl.load(
                bbase + kk[:, None] * stride_bk + n[None, :] * stride_bn,
                mask=km[:, None] & nm[None, :],
                other=0.0,
            )
            acc = tl.dot(a, b, acc)
        tile_m = rm[:, None] & nm[None, :]
        if tl.sum((tile_m & (acc != acc)).to(tl.int32)) != 0:
            tl.store(nan_flag_ptr, 1)
        tl.store(
            out_ptr + rows64[:, None] * stride_o + n[None, :],
            acc.to(out_ptr.dtype.element_ty),
            mask=tile_m,
        )

    @triton.jit
    def _fast_wgrad_exact_kernel(
        a_ptr, b_ptr, srca_ptr, srcb_ptr, offs_ptr, out_ptr, nan_flag_ptr,
        M, N, R, S_A, S_B, e_base, stride_a, stride_b, stride_oe, stride_om,
        BM: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
        GA: tl.constexpr,
        GB: tl.constexpr,
    ):
        """Exact-dividing K-grouped wgrad (BM=64/128, BN=64 -> 0% padding waste on 192x192 & 384x192!).

        Supports ``src < 0`` negative mask (from zero-gate/zero-dout rows) -> exact 0.0 (never loads inf*0!).
        Grid is ``(n_tiles_mn, e_chunk)`` so ``grid.y <= 65535`` always.
        """
        pid = tl.program_id(0)
        e = e_base + tl.program_id(1)
        nt_n = tl.cdiv(N, BN)
        pm = pid // nt_n
        pn = pid % nt_n
        r_beg = tl.minimum(tl.maximum(tl.load(offs_ptr + e - 1, mask=e > 0, other=0), 0), R)
        r_end = tl.minimum(tl.maximum(tl.load(offs_ptr + e), r_beg), R)
        m = pm * BM + tl.arange(0, BM)
        n = pn * BN + tl.arange(0, BN)
        mm = m < M
        nm = n < N
        acc = tl.zeros([BM, BN], dtype=tl.float32)
        for r0 in tl.range(
            r_beg, r_end, BK,
            num_stages=(1 if (BM == 128 and out_ptr.dtype.element_ty == tl.float32) else None),
        ):
            rows = r0 + tl.arange(0, BK)
            rk = (rows >= 0) & (rows < r_end) & (rows < R)
            if GA:
                ra32 = tl.load(srca_ptr + rows, mask=rk, other=-1)
                rka = rk & (ra32 >= 0) & (ra32 < S_A)
                ra = tl.where(rka, ra32, 0).to(tl.int64)
            else:
                rka = rk & (rows < S_A)
                ra = rows.to(tl.int64)
            if GB:
                rb32 = tl.load(srcb_ptr + rows, mask=rk, other=-1)
                rkb = rk & (rb32 >= 0) & (rb32 < S_B)
                rb = tl.where(rkb, rb32, 0).to(tl.int64)
            else:
                rkb = rk & (rows < S_B)
                rb = rows.to(tl.int64)
            row_live = rka & rkb
            at = tl.load(a_ptr + ra[None, :] * stride_a + m[:, None], mask=mm[:, None] & row_live[None, :], other=0.0)
            b = tl.load(b_ptr + rb[:, None] * stride_b + n[None, :], mask=row_live[:, None] & nm[None, :], other=0.0)
            acc = tl.dot(at, b, acc)
        tile_m = mm[:, None] & nm[None, :]
        if tl.sum((tile_m & (acc != acc)).to(tl.int32)) != 0:
            tl.store(nan_flag_ptr, 1)
        tl.store(
            out_ptr + e.to(tl.int64) * stride_oe + m.to(tl.int64)[:, None] * stride_om + n[None, :],
            acc.to(out_ptr.dtype.element_ty),
            mask=tile_m,
        )

    @triton.jit
    def _repair_nan_grouped_rows_kernel(
        a_ptr, b_ptr, out_ptr, offs_ptr, te_ptr, ts_ptr, active_map_ptr, nan_flag_ptr,
        K, N, R, E, E_W, n_tiles_m, stride_a, stride_be, stride_bk, stride_bn, stride_o,
        HAS_ACTIVE_MAP: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
    ):
        """Early-exit (1-load no-op when finite) element-level ``0 * Inf -> 0.0`` repair for ``_fast_grouped_rows_kernel``."""
        if tl.load(nan_flag_ptr) == 0:
            return
        nch = tl.cdiv(N, BN)
        tot_tiles = n_tiles_m * nch
        pid = tl.program_id(0)
        step = tl.num_programs(0)
        while pid < tot_tiles:
            pid_m = pid // nch
            pid_n = pid % nch
            e = tl.load(te_ptr + pid_m)
            if (e >= 0) & (e < E):
                r0 = tl.minimum(tl.maximum(tl.load(ts_ptr + pid_m), 0), R)
                r1 = tl.minimum(tl.maximum(tl.load(offs_ptr + e), r0), R)
                rows = r0 + tl.arange(0, BM)
                rm = (rows >= 0) & (rows < r1) & (rows < R)
                rows64 = rows.to(tl.int64)
                n = (pid_n * BN + tl.arange(0, BN)).to(tl.int64)
                nm = n < N
                e_w = tl.load(active_map_ptr + e).to(tl.int64) if HAS_ACTIVE_MAP else e.to(tl.int64)
                if (e_w >= 0) & (e_w < E_W):
                    cur = tl.load(
                        out_ptr + rows64[:, None] * stride_o + n[None, :],
                        mask=rm[:, None] & nm[None, :],
                        other=0.0,
                    ).to(tl.float32)
                    if tl.sum((cur != cur).to(tl.int32)) != 0:
                        bbase = b_ptr + e_w * stride_be
                        acc = tl.zeros([BM, BN], dtype=tl.float32)
                        ks = 0
                        while ks < K:
                            ks64 = tl.full((), 0, tl.int64) + ks
                            a_s = tl.load(a_ptr + rows64 * stride_a + ks64, mask=rm, other=0.0).to(tl.float32)
                            b_s = tl.load(bbase + ks64 * stride_bk + n * stride_bn, mask=nm, other=0.0).to(tl.float32)
                            acc += tl.where((a_s[:, None] == 0.0) | (b_s[None, :] == 0.0), 0.0, a_s[:, None] * b_s[None, :])
                            ks += 1
                        tl.store(
                            out_ptr + rows64[:, None] * stride_o + n[None, :],
                            acc.to(out_ptr.dtype.element_ty),
                            mask=rm[:, None] & nm[None, :],
                        )
            pid += step

    @triton.jit
    def _repair_aw_wgrad2_kernel(
        dy_ptr, h_ptr, gate_ptr, src_ptr, slot_ptr, offs_ptr, out_ptr, aw_flag_ptr,
        M, N, R, S, K_slots, E, n_tiles_mn, stride_dy, stride_h, stride_oe, stride_om,
        BM: tl.constexpr,
        BN: tl.constexpr,
        ACT: tl.constexpr,
    ):
        """Early-exit (1-load no-op when normal) FP32 ``(dy * gate) * a_rnd`` repair when BF16 ``aw`` underflows/overflows."""
        if tl.load(aw_flag_ptr) == 0:
            return
        nt_n = tl.cdiv(N, BN)
        tot = n_tiles_mn * E
        idx = tl.program_id(0)
        step = tl.num_programs(0)
        K64 = tl.full((), 0, tl.int64) + K_slots
        while idx < tot:
            e = idx // n_tiles_mn
            pid = idx % n_tiles_mn
            pm = pid // nt_n
            pn = pid % nt_n
            m = pm * BM + tl.arange(0, BM)
            n = pn * BN + tl.arange(0, BN)
            mm = m < M
            nm = n < N
            r_beg = tl.minimum(tl.maximum(tl.load(offs_ptr + e - 1, mask=e > 0, other=0), 0), R)
            r_end = tl.minimum(tl.maximum(tl.load(offs_ptr + e), r_beg), R)
            if r_end > r_beg:
                acc = tl.zeros([BM, BN], dtype=tl.float32)
                rs = r_beg
                while rs < r_end:
                    row_ok = (rs >= 0) & (rs < R)
                    src_s = tl.load(src_ptr + rs, mask=row_ok, other=-1)
                    slot_s = tl.load(slot_ptr + rs, mask=row_ok, other=-1)
                    ok = row_ok & (src_s >= 0) & (src_s < S) & (slot_s >= 0) & (slot_s < K_slots)
                    s64 = tl.where(ok, src_s, 0).to(tl.int64)
                    sl64 = tl.where(ok, slot_s, 0).to(tl.int64)
                    gr_s = tl.where(ok, tl.load(gate_ptr + s64 * K64 + sl64, mask=ok, other=0.0).to(tl.float32), 0.0)
                    ok_g = ok & (gr_s != 0.0)
                    dy_s = tl.load(dy_ptr + s64 * stride_dy + m, mask=mm & ok_g, other=0.0).to(tl.float32)
                    rs64 = tl.where(ok_g, rs, 0).to(tl.int64)
                    g_h = tl.load(h_ptr + rs64 * stride_h + n, mask=nm & ok_g, other=0.0).to(tl.float32)
                    if ACT == 0:
                        u_h = tl.load(h_ptr + rs64 * stride_h + N + n, mask=nm & ok_g, other=0.0).to(tl.float32)
                        a_raw = g_h * tl.sigmoid(g_h) * u_h
                    else:
                        rl_h = tl.where(g_h != g_h, g_h, tl.maximum(g_h, 0.0))
                        a_raw = rl_h * rl_h
                    a_s = a_raw.to(h_ptr.dtype.element_ty).to(tl.float32)
                    dy_g = dy_s * gr_s
                    prod = tl.where(
                        tl.abs(dy_g[:, None]) < float("inf"),
                        dy_g[:, None] * a_s[None, :],
                        dy_s[:, None] * (gr_s * a_s[None, :]),
                    )
                    acc += tl.where((dy_s[:, None] == 0.0) | (a_s[None, :] == 0.0) | (~ok_g), 0.0, prod)
                    rs += 1
                optr = out_ptr + e.to(tl.int64) * stride_oe + m.to(tl.int64)[:, None] * stride_om + n[None, :]
                tl.store(optr, acc.to(out_ptr.dtype.element_ty), mask=mm[:, None] & nm[None, :])
            idx += step

    @triton.jit
    def _repair_nan_wgrad_kernel(
        a_ptr, b_ptr, srca_ptr, srcb_ptr, offs_ptr, out_ptr, nan_flag_ptr,
        M, N, R, S_A, S_B, E, n_tiles_mn, stride_a, stride_b, stride_oe, stride_om,
        BM: tl.constexpr,
        BN: tl.constexpr,
        GA: tl.constexpr,
        GB: tl.constexpr,
    ):
        """Early-exit (1-load no-op when finite) element-level ``0 * Inf -> 0.0`` repair for ``_fast_wgrad_exact_kernel``."""
        if tl.load(nan_flag_ptr) == 0:
            return
        nt_n = tl.cdiv(N, BN)
        tot = n_tiles_mn * E
        idx = tl.program_id(0)
        step = tl.num_programs(0)
        while idx < tot:
            e = idx // n_tiles_mn
            pid = idx % n_tiles_mn
            pm = pid // nt_n
            pn = pid % nt_n
            m = pm * BM + tl.arange(0, BM)
            n = pn * BN + tl.arange(0, BN)
            mm = m < M
            nm = n < N
            optr = out_ptr + e.to(tl.int64) * stride_oe + m.to(tl.int64)[:, None] * stride_om + n[None, :]
            cur = tl.load(optr, mask=mm[:, None] & nm[None, :], other=0.0).to(tl.float32)
            if tl.sum((cur != cur).to(tl.int32)) != 0:
                r_beg = tl.minimum(tl.maximum(tl.load(offs_ptr + e - 1, mask=e > 0, other=0), 0), R)
                r_end = tl.minimum(tl.maximum(tl.load(offs_ptr + e), r_beg), R)
                acc = tl.zeros([BM, BN], dtype=tl.float32)
                rs = r_beg
                while rs < r_end:
                    row_ok = (rs >= 0) & (rs < R)
                    if GA:
                        ra_s = tl.load(srca_ptr + rs, mask=row_ok, other=-1)
                        oka = row_ok & (ra_s >= 0) & (ra_s < S_A)
                        ia = tl.where(oka, ra_s, 0).to(tl.int64)
                    else:
                        oka = row_ok & (rs < S_A)
                        ia = rs.to(tl.int64)
                    if GB:
                        rb_s = tl.load(srcb_ptr + rs, mask=row_ok, other=-1)
                        okb = row_ok & (rb_s >= 0) & (rb_s < S_B)
                        ib = tl.where(okb, rb_s, 0).to(tl.int64)
                    else:
                        okb = row_ok & (rs < S_B)
                        ib = rs.to(tl.int64)
                    ok_ab = oka & okb
                    a_s = tl.load(a_ptr + ia * stride_a + m, mask=mm & ok_ab, other=0.0).to(tl.float32)
                    b_s = tl.load(b_ptr + ib * stride_b + n, mask=nm & ok_ab, other=0.0).to(tl.float32)
                    acc += tl.where((a_s[:, None] == 0.0) | (b_s[None, :] == 0.0), 0.0, a_s[:, None] * b_s[None, :])
                    rs += 1
                tl.store(optr, acc.to(out_ptr.dtype.element_ty), mask=mm[:, None] & nm[None, :])
            idx += step

    @triton.jit(do_not_specialize=["R", "Fdim"])
    def _fast_act_from_h_kernel(
        h_ptr, a_ptr, R, Fdim, stride_h, stride_a,
        ACT: tl.constexpr,
        BLOCK_F: tl.constexpr,
    ):
        """Reconstruct BF16-rounded activation ``a`` from saved ``h`` for exact ``dgate`` FC2 parity (#1813 #3b)."""
        pid = tl.program_id(0).to(tl.int64)
        F64 = tl.full((), 0, tl.int64) + Fdim
        n_fb = tl.cdiv(F64, BLOCK_F)
        row = pid // n_fb
        cols = (pid % n_fb) * BLOCK_F + tl.arange(0, BLOCK_F).to(tl.int64)
        m = (row < R) & (cols < F64)
        hp = h_ptr + row * stride_h + cols
        g = tl.load(hp, mask=m, other=0.0).to(tl.float32)
        if ACT == 0:
            u = tl.load(hp + F64, mask=m, other=0.0).to(tl.float32)
            a = g * tl.sigmoid(g) * u
        else:
            rl = tl.where(g != g, g, tl.maximum(g, 0.0))
            a = rl * rl
        tl.store(a_ptr + row * stride_a + cols, a.to(a_ptr.dtype.element_ty), mask=m)

    @triton.jit(do_not_specialize=["S", "R", "E", "Dout", "K_slots"])
    def _fast_dgate_dot_o_kernel(
        dy_ptr, o_ptr, src_ptr, slot_ptr, offs_ptr, dgate_out_ptr,
        S, R, E, Dout, K_slots, stride_dy, stride_o,
        BLOCK_R: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Exact ``dgate[src*K + slot] = <dy[src], o_bf16[row]>`` matching BF16 forward FC2 rounding (#1813 #3b)."""
        pid = tl.program_id(0).to(tl.int64)
        rows = pid * BLOCK_R + tl.arange(0, BLOCK_R).to(tl.int64)
        R64 = tl.full((), 0, tl.int64) + R
        has_e = E > 0
        raw_nv = tl.load(offs_ptr + tl.maximum(E - 1, 0), mask=has_e, other=0).to(tl.int64)
        nvalid = tl.where(has_e, tl.minimum(tl.maximum(raw_nv, 0), R64), 0)
        rm = (rows >= 0) & (rows < R64) & (rows < nvalid)
        src32 = tl.load(src_ptr + rows, mask=rm, other=-1)
        slot32 = tl.load(slot_ptr + rows, mask=rm, other=-1)
        ok = rm & (src32 >= 0) & (src32 < S) & (slot32 >= 0) & (slot32 < K_slots)
        src = tl.where(ok, src32, 0).to(tl.int64)
        slot = tl.where(ok, slot32, 0).to(tl.int64)
        acc = tl.zeros([BLOCK_R], dtype=tl.float32)
        for d0 in range(0, Dout, BLOCK_D):
            dd = d0 + tl.arange(0, BLOCK_D)
            m2 = ok[:, None] & (dd[None, :] < Dout)
            dy_v = tl.load(dy_ptr + src[:, None] * stride_dy + dd[None, :], mask=m2, other=0.0).to(tl.float32)
            o_v = tl.load(o_ptr + rows[:, None] * stride_o + dd[None, :], mask=m2, other=0.0).to(tl.float32)
            acc += tl.sum(tl.where((dy_v != 0.0) & (o_v != 0.0), dy_v * o_v, 0.0), axis=1)
        tl.store(dgate_out_ptr + src * (tl.full((), 0, tl.int64) + K_slots) + slot, acc, mask=ok)

    @triton.jit(do_not_specialize=["S", "R", "E", "Dout", "K_slots"])
    def _fast_dgate_from_inv_kernel(
        dy_ptr, o_ptr, inv_ptr, offs_ptr, dgate_out_ptr,
        S, R, E, Dout, K_slots, stride_dy, stride_o,
        ONE_D_TILE: tl.constexpr,
        BLOCK_S: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Token-order ``dgate[tok, j] = <dy[tok], o_bf16[inv[tok, j]]>`` (loads ``dy`` once coalesced, 0 memset/scatter!)."""
        pid = tl.program_id(0).to(tl.int64)
        tok = pid * BLOCK_S + tl.arange(0, BLOCK_S).to(tl.int64)
        S64 = tl.full((), 0, tl.int64) + S
        R64 = tl.full((), 0, tl.int64) + R
        K64 = tl.full((), 0, tl.int64) + K_slots
        rm = (tok >= 0) & (tok < S64)
        has_e = E > 0
        raw_nv = tl.load(offs_ptr + tl.maximum(E - 1, 0), mask=has_e, other=0).to(tl.int64)
        nvalid = tl.where(has_e, tl.minimum(tl.maximum(raw_nv, 0), R64), 0)
        if ONE_D_TILE:
            dd = tl.arange(0, BLOCK_D)
            m_d = rm[:, None] & (dd[None, :] < Dout)
            dy_v = tl.load(dy_ptr + tok[:, None] * stride_dy + dd[None, :], mask=m_d, other=0.0).to(tl.float32)
            dy_nz = m_d & (dy_v != 0.0)
            j = 0
            while j < K_slots:
                row32 = tl.load(inv_ptr + tok * K64 + j, mask=rm, other=-1)
                row64 = row32.to(tl.int64)
                ok = rm & (row32 >= 0) & (row64 < nvalid)
                r_safe = tl.where(ok, row64, 0)
                m_o = ok[:, None] & dy_nz
                o_v = tl.load(o_ptr + r_safe[:, None] * stride_o + dd[None, :], mask=m_o, other=0.0).to(tl.float32)
                dot = tl.sum(tl.where(m_o & (o_v != 0.0), dy_v * o_v, 0.0), axis=1)
                tl.store(dgate_out_ptr + tok * K64 + j, tl.where(ok, dot, 0.0), mask=rm)
                j += 1
        else:
            j = 0
            while j < K_slots:
                row32 = tl.load(inv_ptr + tok * K64 + j, mask=rm, other=-1)
                row64 = row32.to(tl.int64)
                ok = rm & (row32 >= 0) & (row64 < nvalid)
                r_safe = tl.where(ok, row64, 0)
                acc = tl.zeros([BLOCK_S], dtype=tl.float32)
                for d0 in range(0, Dout, BLOCK_D):
                    dd = d0 + tl.arange(0, BLOCK_D)
                    m2 = ok[:, None] & (dd[None, :] < Dout)
                    dy_v = tl.load(dy_ptr + tok[:, None] * stride_dy + dd[None, :], mask=m2, other=0.0).to(tl.float32)
                    o_v = tl.load(o_ptr + r_safe[:, None] * stride_o + dd[None, :], mask=m2, other=0.0).to(tl.float32)
                    acc += tl.sum(tl.where((dy_v != 0.0) & (o_v != 0.0), dy_v * o_v, 0.0), axis=1)
                tl.store(dgate_out_ptr + tok * K64 + j, tl.where(ok, acc, 0.0), mask=rm)
                j += 1

    @triton.jit
    def _fast_combine_kernel(
        o_ptr, inv_ptr, gate_ptr, out_ptr, offs_ptr,
        S, D, E, O_ROWS, stride_o, stride_out,
        K: tl.constexpr,
        HAS_GATE: tl.constexpr,
        HAS_LIMIT: tl.constexpr,
        BLOCK_S: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Full-D single-CTA deterministic FP32 gather-sum combine (no atomics, inv<0 & 0*Inf safe!)."""
        pid_s = tl.program_id(0).to(tl.int64)
        pid_d = tl.program_id(1)
        rows = pid_s * BLOCK_S + tl.arange(0, BLOCK_S).to(tl.int64)
        cols = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        rm = rows < S
        m = rm[:, None] & (cols[None, :] < D)
        acc = tl.zeros([BLOCK_S, BLOCK_D], dtype=tl.float32)
        o_rows64 = tl.full((), 0, tl.int64) + O_ROWS
        if HAS_LIMIT:
            has_e = E > 0
            lim64 = tl.load(offs_ptr + tl.maximum(E - 1, 0), mask=has_e, other=0).to(tl.int64)
            nvalid = tl.where(has_e, tl.minimum(tl.maximum(lim64, 0), o_rows64), 0)
        else:
            nvalid = o_rows64
        for j in range(K):
            src = tl.load(inv_ptr + rows * K + j, mask=rm, other=-1).to(tl.int64)
            valid_src = (src >= 0) & (src < nvalid)
            mj = m & valid_src[:, None]
            if HAS_GATE:
                gw = tl.load(gate_ptr + rows * K + j, mask=rm, other=0.0).to(tl.float32)
                mj_load = mj & (gw[:, None] != 0.0)
                v = tl.load(o_ptr + src[:, None] * stride_o + cols[None, :], mask=mj_load, other=0.0).to(tl.float32)
                v = tl.where(mj_load, v * gw[:, None], 0.0)
            else:
                v = tl.load(o_ptr + src[:, None] * stride_o + cols[None, :], mask=mj, other=0.0).to(tl.float32)
            acc += v
        tl.store(out_ptr + rows[:, None] * stride_out + cols[None, :], acc.to(out_ptr.dtype.element_ty), mask=m)


# =============================================================================
# Python Launchers (Device-Only, Zero Host Syncs)
# =============================================================================


def build_fast_tile_map(
    offs: torch.Tensor, r: int, bm: int, p_len: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if offs.ndim != 1 or offs.is_floating_point() or offs.is_complex() or offs.dtype == torch.bool:
        raise ValueError(f"offs must be a 1D integer tensor, got shape={tuple(offs.shape)} dtype={offs.dtype}")
    r_i = int(r)
    bm_i = int(bm)
    if r_i < 0 or bm_i <= 0:
        raise ValueError(f"Invalid r={r_i} or bm={bm_i}")
    e = int(offs.numel())
    p = (_cdiv(r_i, bm_i) + e) if p_len is None else int(p_len)
    if p < 0:
        raise ValueError(f"Invalid p_len={p}")
    te = torch.full((p,), -1, device=offs.device, dtype=torch.int32)
    ts = torch.zeros((p,), device=offs.device, dtype=torch.int32)
    if e == 0 or r_i == 0 or p == 0:
        return te, ts
    if (
        _HAS_TRITON
        and offs.is_cuda
        and e <= 8192
        and r_i <= _I32_LIM
        and p <= _I32_LIM
        and not _is_fake_or_compiling(offs)
        and torch.cuda.is_available()
    ):
        # _fast_tile_map_kernel performs associative_scan cummax + [0, R] clamp + int64 tile div in-kernel!
        offs_c = _resolve_neg_conj(offs).contiguous() if offs.dtype == torch.int32 else _sanitize_offs_i32(offs, r_i)
        be = _next_pow2(e)
        nw = 8 if be >= 4096 else 4  # 8 warps at BLOCK_E>=4096 guarantees 0/0 B spills on sm_103a (#1555)
        with torch.cuda.device(offs.device):
            ck = _fast_tile_map_kernel[(e,)](
                offs_c, te, ts, e, r_i, p, BM=bm_i, BLOCK_E=be, BLOCK_J=128, num_warps=nw,
            )
            _record_compiled(("fast_tile_map", bm_i, be), ck, offs.device)
        return te, ts
    # Int64-safe monotonic PyTorch tile map cummax-clamped to [0, r] returning exact length p (zero host syncs)
    o64 = torch.cummax(_resolve_neg_conj(offs).to(torch.int64).clamp(0, r_i), dim=0).values
    r0_vec = torch.cat((torch.zeros((1,), device=offs.device, dtype=torch.int64), o64[:-1]), dim=0)
    r1_vec = o64
    counts = r1_vec - r0_vec
    tiles = torch.where(counts > 0, (counts + (bm_i - 1)) // bm_i, torch.zeros_like(counts))
    tile_offs = torch.cumsum(tiles, dim=0)
    total_tiles = tile_offs[-1]
    pid = torch.arange(p, device=offs.device, dtype=torch.int64)
    te64 = torch.searchsorted(tile_offs, pid, right=True)
    valid = (pid < total_tiles) & (te64 < e)
    te_c = te64.clamp(0, max(e - 1, 0))
    prev_tiles = (tile_offs - tiles)[te_c]
    prev_rows = r0_vec[te_c]
    ts = torch.where(valid, prev_rows + (pid - prev_tiles) * bm_i, torch.zeros_like(pid)).to(torch.int32).contiguous()
    te = torch.where(valid, te64, torch.full_like(pid, -1)).to(torch.int32).contiguous()
    return te, ts


_COMBINE_DTYPE_TO_CODE: dict[torch.dtype, int] = {
    torch.float16: 0,
    torch.bfloat16: 1,
    torch.float32: 2,
    torch.float64: 3,
}
_COMBINE_CODE_TO_DTYPE: dict[int, torch.dtype] = {v: k for k, v in _COMBINE_DTYPE_TO_CODE.items()}


def _validate_fast_combine_args(
    o: torch.Tensor,
    inv: torch.Tensor,
    gate: torch.Tensor | None,
    s: int,
    k: int,
    out_dtype: torch.dtype,
    offs: torch.Tensor | None = None,
) -> None:
    if o.ndim != 2:
        raise ValueError(f"fast_combine expects 2D o, got shape {tuple(o.shape)}")
    if o.dtype not in _SUPPORTED_FLOATS or out_dtype not in _SUPPORTED_FLOATS:
        raise ValueError(f"fast_combine expects supported float dtypes, got o={o.dtype}, out_dtype={out_dtype}")
    if (isinstance(s, int) and s < 0) or (isinstance(k, int) and k < 0):
        raise ValueError(f"fast_combine expects non-negative s={s}, k={k}")
    if (
        inv.ndim not in (1, 2)
        or inv.device != o.device
        or inv.is_floating_point()
        or inv.is_complex()
        or inv.dtype == torch.bool
        or inv.numel() != s * k
    ):
        raise ValueError(
            f"fast_combine inv mismatch: shape={tuple(inv.shape)} dtype={inv.dtype} device={inv.device}, "
            f"expected integer of numel {s * k} on {o.device}"
        )
    if gate is not None and (
        gate.device != o.device
        or gate.dtype not in _SUPPORTED_FLOATS
        or gate.numel() != s * k
    ):
        raise ValueError(
            f"fast_combine gate mismatch: shape={tuple(gate.shape)} dtype={gate.dtype} device={gate.device}, "
            f"expected float of numel {s * k} on {o.device}"
        )
    if offs is not None:
        if (
            offs.ndim != 1
            or offs.device != o.device
            or offs.is_floating_point()
            or offs.is_complex()
            or offs.dtype == torch.bool
        ):
            raise ValueError(
                f"fast_combine offs mismatch: shape={tuple(offs.shape)} dtype={offs.dtype} device={offs.device}, "
                f"expected 1D integer on {o.device}"
            )
        if (
            o.device.type == "cpu"
            and not _is_fake_or_compiling(offs)
            and isinstance(o.shape[0], int)
            and isinstance(offs.shape[0], int)
            and int(offs.shape[0]) > 0
        ):
            o64 = _resolve_neg_conj(offs).to(torch.int64)
            prev64 = torch.cat((o64.new_zeros((1,)), o64[:-1]), dim=0)
            if not bool(((o64 >= 0) & (o64 <= int(o.shape[0])) & (o64 >= prev64)).all()):
                raise ValueError("fast_combine offs must be monotonic non-decreasing within [0, o.shape[0]]")


def _fast_combine_impl(
    o: torch.Tensor,
    inv: torch.Tensor,
    gate: torch.Tensor | None,
    s: int,
    k: int,
    out_dtype: torch.dtype,
    offs: torch.Tensor | None = None,
    *,
    offs_checked: bool = False,
) -> torch.Tensor:
    _validate_fast_combine_args(o, inv, gate, s, k, out_dtype, offs)
    o = _resolve_neg_conj(o)
    inv = _resolve_neg_conj(inv)
    if gate is not None:
        gate = _resolve_neg_conj(gate)
    if offs is not None:
        offs = _resolve_neg_conj(offs)
    d = o.shape[1]
    out = torch.empty((s, d), device=o.device, dtype=out_dtype)
    if (isinstance(s, int) and s == 0) or (isinstance(d, int) and d == 0) or (isinstance(k, int) and k == 0):
        return out.zero_() if (isinstance(s, int) and s > 0 and isinstance(d, int) and d > 0) else out
    o_rows = o.shape[0]
    if isinstance(o_rows, int) and o_rows == 0:
        return out.zero_()
    if offs is not None and isinstance(offs.shape[0], int) and int(offs.shape[0]) == 0:
        return out.zero_()
    has_limit = offs is not None
    if (
        _HAS_TRITON
        and o.is_cuda
        and not _is_fake_or_compiling(o)
        and torch.cuda.is_available()
        and isinstance(o_rows, int)
        and int(o_rows) <= _I32_LIM
        and isinstance(s, int)
        and int(s) <= _I32_LIM
        and isinstance(d, int)
        and _cdiv(int(d), 256) <= 65535
        and o.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and out_dtype in (torch.bfloat16, torch.float16, torch.float32)
        and (gate is None or gate.dtype != torch.float64)
    ):
        s_i, d_i, k_i, o_rows_i = int(s), int(d), int(k), int(o_rows)
        oc = _contig_16b(o)
        bd = _next_pow2(min(max(d_i, 32), 256))
        bs = 16 if (bd >= 128 or (bd >= 64 and oc.dtype == torch.float32)) else 32
        nw = 4 if (oc.dtype == torch.float32 and gate is None) else 8  # 0/0 B spills across all *bf16/*fp16/*fp32 specs (#1555)
        ic = _sanitize_inv_i32(inv.reshape(-1), o_rows_i)
        gc = (gate if gate.dtype == torch.float32 else gate.float()).reshape(-1).contiguous() if gate is not None else ic
        offs_c = _sanitize_offs_i32(offs, o_rows_i, checked=offs_checked) if (has_limit and offs is not None) else ic
        with torch.cuda.device(o.device):
            ck = _fast_combine_kernel[(_cdiv(s_i, bs), _cdiv(d_i, bd))](
                oc, ic, gc, out, offs_c,
                s_i, d_i, int(offs_c.numel()) if has_limit else 1, o_rows_i, oc.stride(0), out.stride(0),
                K=k_i, HAS_GATE=gate is not None, HAS_LIMIT=has_limit, BLOCK_S=bs, BLOCK_D=bd, num_warps=nw,
            )
            _record_compiled(("fast_combine", oc.dtype, bd, bs, gate is not None, has_limit), ck, o.device)
        return out

    # Clean sentinel-safe (inv < 0 & >= limit) and 0*Inf-safe PyTorch gather-sum fallback (#1545 :399, :541)
    if has_limit and offs is not None:
        offs_mono = torch.cummax(offs.to(torch.int64).clamp(min=0, max=o_rows), dim=0).values
        lim_t = offs_mono[-1]
    else:
        lim_t = o_rows
    inv2 = inv.reshape(s, k).to(torch.int64)
    valid = (inv2 >= 0) & (inv2 < lim_t) & (inv2 < o_rows)
    max_row = (o_rows - 1) if (not isinstance(o_rows, int) or o_rows > 0) else 0
    safe_idx = torch.where(valid, inv2, torch.zeros_like(inv2)).clamp(min=0, max=max_row)
    acc_dt = torch.float64 if (o.dtype == torch.float64 or out_dtype == torch.float64 or (gate is not None and gate.dtype == torch.float64)) else torch.float32
    zero_s = torch.zeros((1, 1, 1), device=o.device, dtype=acc_dt)
    if gate is not None:
        g_raw = gate.reshape(s, k).to(acc_dt)
        g2 = torch.where(valid, g_raw, torch.zeros_like(g_raw))
        live = valid & (g2 != 0.0)
        v_sel = torch.where(live.unsqueeze(-1), o.index_select(0, safe_idx.reshape(-1)).view(s, k, d).to(acc_dt), zero_s)
        g_clean = torch.where(live, g2, torch.zeros_like(g2)).unsqueeze(-1)
        v_all = torch.where(live.unsqueeze(-1), v_sel * g_clean, torch.zeros_like(v_sel))
    else:
        v_all = torch.where(valid.unsqueeze(-1), o.index_select(0, safe_idx.reshape(-1)).view(s, k, d).to(acc_dt), zero_s)
    acc = v_all[:, 0, :]
    for j in range(1, int(k)):
        acc = acc + v_all[:, j, :]
    return acc.to(out_dtype).contiguous()


@torch.library.custom_op(f"{NS}::fast_combine_fwd", mutates_args=())
def _fast_combine_fwd_op(
    o: torch.Tensor,
    inv: torch.Tensor,
    gate: torch.Tensor,
    has_gate: bool,
    s: int,
    k: int,
    out_dtype_code: int,
    offs: torch.Tensor,
    has_offs: bool,
) -> torch.Tensor:
    out_dt = _COMBINE_CODE_TO_DTYPE[int(out_dtype_code)]
    return _fast_combine_impl(
        o,
        inv,
        gate if has_gate else None,
        s,
        k,
        out_dt,
        offs if has_offs else None,
    )


@_fast_combine_fwd_op.register_fake
def _(o, inv, gate, has_gate, s, k, out_dtype_code, offs, has_offs):
    out_dt = _COMBINE_CODE_TO_DTYPE[int(out_dtype_code)]
    _validate_fast_combine_args(
        o, inv, (gate if has_gate else None), s, k, out_dt, (offs if has_offs else None),
    )
    return torch.empty((s, o.shape[1]), device=o.device, dtype=out_dt)


def _validate_fast_combine_bwd_args(
    dout: torch.Tensor,
    o: torch.Tensor,
    inv: torch.Tensor,
    gate: torch.Tensor,
    has_gate: bool,
    s: int,
    k: int,
    offs: torch.Tensor,
    has_offs: bool,
) -> None:
    _validate_fast_combine_args(o, inv, (gate if has_gate else None), s, k, o.dtype, (offs if has_offs else None))
    if (
        dout.ndim != 2
        or dout.device != o.device
        or dout.dtype not in _SUPPORTED_FLOATS
        or dout.shape[0] != s
        or dout.shape[1] != o.shape[1]
    ):
        raise ValueError(
            f"fast_combine_bwd dout mismatch: shape={tuple(dout.shape)} dtype={dout.dtype} device={dout.device}, "
            f"expected ({s}, {o.shape[1]}) float on {o.device}"
        )


@torch.library.custom_op(f"{NS}::fast_combine_bwd", mutates_args=())
def _fast_combine_bwd_op(
    dout: torch.Tensor,
    o: torch.Tensor,
    inv: torch.Tensor,
    gate: torch.Tensor,
    has_gate: bool,
    s: int,
    k: int,
    offs: torch.Tensor,
    has_offs: bool,
    need_do: bool,
    need_dgate: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    _validate_fast_combine_bwd_args(dout, o, inv, gate, has_gate, s, k, offs, has_offs)
    dev = o.device
    dev_type = dev.type
    ac_ctx = torch.amp.autocast(dev_type, enabled=False) if dev_type in ("cuda", "cpu") else _nullcontext()
    with ac_ctx:
        o_r = _resolve_neg_conj(o)
        dout_r = _resolve_neg_conj(dout)
        inv_r = _resolve_neg_conj(inv)
        gate_r = _resolve_neg_conj(gate) if has_gate else gate
        offs_r = _resolve_neg_conj(offs) if has_offs else offs

        o_rows, d = o_r.shape[0], o_r.shape[1]
        empty_do = torch.empty((0,), device=dev, dtype=o_r.dtype)
        empty_dg = torch.empty((0,), device=dev, dtype=gate_r.dtype if has_gate else torch.float32)

        zero_early = (
            (isinstance(s, int) and s == 0)
            or (isinstance(k, int) and k == 0)
            or (isinstance(o_rows, int) and o_rows == 0)
            or (has_offs and isinstance(offs_r.shape[0], int) and int(offs_r.shape[0]) == 0)
        )
        if zero_early:
            do_z = torch.zeros_like(o_r) if need_do else empty_do
            dg_z = torch.zeros_like(gate_r) if (has_gate and need_dgate) else empty_dg
            return do_z.contiguous(), dg_z.contiguous()

        acc_dt = (
            torch.float64
            if (
                o_r.dtype == torch.float64
                or dout_r.dtype == torch.float64
                or (has_gate and gate_r.dtype == torch.float64)
            )
            else torch.float32
        )
        if has_offs:
            offs_mono = torch.cummax(offs_r.to(torch.int64).clamp(min=0, max=o_rows), dim=0).values
            lim_t = offs_mono[-1]
        else:
            lim_t = o_rows

        inv2 = inv_r.reshape(s, k).to(torch.int64)
        valid_all = (inv2 >= 0) & (inv2 < lim_t) & (inv2 < o_rows)
        max_row = (o_rows - 1) if (not isinstance(o_rows, int) or o_rows > 0) else 0

        do_acc = torch.zeros((o_rows + 1, d), device=dev, dtype=acc_dt) if need_do else None
        dg_chunks: list[torch.Tensor] = []

        step_s = 4096 if (isinstance(s, int) and not _is_fake_or_compiling(o_r) and s > 4096) else s
        s_ranges = range(0, int(s), int(step_s)) if isinstance(s, int) else (0,)
        for s0 in s_ranges:
            s1 = min(s0 + int(step_s), int(s)) if isinstance(s, int) else s
            sc = s1 - s0
            val_c = valid_all[s0:s1]
            inv_c = inv2[s0:s1]
            dout_c = dout_r[s0:s1].to(acc_dt).unsqueeze(1).expand(sc, k, d)

            if has_gate and need_dgate:
                if isinstance(d, int) and d == 0:
                    dg_chunks.append(torch.zeros((sc, k), device=dev, dtype=acc_dt))
                else:
                    sidx = torch.where(val_c, inv_c, torch.zeros_like(inv_c)).clamp(min=0, max=max_row)
                    o_sel = o_r.index_select(0, sidx.reshape(-1)).view(sc, k, d).to(acc_dt)
                    # NEVER mask dgate by gate != 0! Mask o by dout != 0 (and dout by o != 0) so 0*NaN -> exact 0!
                    dg_elem = torch.where(
                        val_c.unsqueeze(-1) & (dout_c != 0.0) & (o_sel != 0.0),
                        dout_c * o_sel,
                        torch.zeros((1, 1, 1), device=dev, dtype=acc_dt),
                    )
                    dg_chunks.append(dg_elem.sum(dim=-1))

            if need_do and do_acc is not None:
                if not (isinstance(d, int) and d == 0):
                    if has_gate:
                        g_c = gate_r.reshape(s, k)[s0:s1].to(acc_dt)
                        g_sel = torch.where(val_c, g_c, torch.zeros_like(g_c)).unsqueeze(-1)
                        contrib = torch.where(
                            val_c.unsqueeze(-1) & (g_sel != 0.0) & (dout_c != 0.0),
                            dout_c * g_sel,
                            torch.zeros((1, 1, 1), device=dev, dtype=acc_dt),
                        )
                    else:
                        contrib = torch.where(
                            val_c.unsqueeze(-1) & (dout_c != 0.0),
                            dout_c,
                            torch.zeros((1, 1, 1), device=dev, dtype=acc_dt),
                        )
                    dst = torch.where(val_c, inv_c, torch.full_like(inv_c, o_rows)).reshape(-1)
                    do_acc.index_add_(0, dst, contrib.reshape(sc * k, d))

        do_out = do_acc[:o_rows].to(o_r.dtype).contiguous() if (need_do and do_acc is not None) else empty_do
        if has_gate and need_dgate:
            dg_cat = dg_chunks[0] if len(dg_chunks) == 1 else torch.cat(dg_chunks, dim=0)
            dg_out = dg_cat.reshape(gate_r.shape).to(gate_r.dtype).contiguous()
        else:
            dg_out = empty_dg
        return do_out, dg_out


@_fast_combine_bwd_op.register_fake
def _(dout, o, inv, gate, has_gate, s, k, offs, has_offs, need_do, need_dgate):
    _validate_fast_combine_bwd_args(dout, o, inv, gate, has_gate, s, k, offs, has_offs)
    do_out = torch.empty(o.shape, device=o.device, dtype=o.dtype) if need_do else torch.empty((0,), device=o.device, dtype=o.dtype)
    dg_out = (
        torch.empty(gate.shape, device=o.device, dtype=gate.dtype)
        if (has_gate and need_dgate)
        else torch.empty((0,), device=o.device, dtype=gate.dtype if has_gate else torch.float32)
    )
    return do_out, dg_out


def _combine_bwd_setup_ctx(ctx, inputs, output):
    dout, o, inv, gate, has_gate, s, k, offs, has_offs, need_do, need_dgate = inputs
    ctx.set_materialize_grads(False)
    ctx.save_for_backward(dout, o, inv, gate, offs)
    ctx.has_gate = bool(has_gate)
    ctx.has_offs = bool(has_offs)
    ctx.s = int(s)
    ctx.k = int(k)
    ctx.need_do = bool(need_do)
    ctx.need_dgate = bool(need_dgate)


def _combine_bwd_bwd(ctx, ddo, ddg):
    if ddo is None and ddg is None:
        return (None,) * 11
    dout, o, inv, gate, offs = ctx.saved_tensors
    want_ddout = bool(ctx.needs_input_grad[0])
    want_do = bool(ctx.needs_input_grad[1])
    want_dg = bool(ctx.has_gate and ctx.needs_input_grad[3])
    if not (want_ddout or want_do or want_dg):
        return (None,) * 11
    dev = o.device
    s, k = ctx.s, ctx.k
    o_rows, d = int(o.shape[0]), int(o.shape[1])
    fdt = (
        torch.float64
        if _has_fp64(dout, o, gate if ctx.has_gate else None, ddo, ddg)
        else torch.float32
    )
    if s == 0 or k == 0 or o_rows == 0 or (ctx.has_offs and int(offs.numel()) == 0):
        return (
            torch.zeros_like(dout) if want_ddout else None,
            torch.zeros_like(o) if want_do else None,
            None,
            torch.zeros_like(gate) if want_dg else None,
            None, None, None, None, None, None, None,
        )
    if ctx.has_offs:
        lim_t = torch.cummax(offs.to(torch.int64).clamp(min=0, max=o_rows), dim=0).values[-1]
    else:
        lim_t = o_rows
    inv2 = inv.reshape(s, k).to(torch.int64)
    val = (inv2 >= 0) & (inv2 < lim_t) & (inv2 < o_rows)
    sidx = torch.where(val, inv2, torch.zeros_like(inv2)).clamp(min=0, max=max(o_rows - 1, 0))
    dst = torch.where(val, inv2, torch.full_like(inv2, o_rows)).reshape(-1)
    dout_f = dout.to(fdt)
    ddout_acc = torch.zeros((s, d), device=dev, dtype=fdt) if want_ddout else None
    do_acc = torch.zeros((o_rows + 1, d), device=dev, dtype=fdt) if want_do else None
    dg_acc = torch.zeros((s, k), device=dev, dtype=fdt) if want_dg else None
    z3 = torch.zeros((1, 1, 1), device=dev, dtype=fdt)

    if ctx.need_do and ddo is not None and d > 0:
        ddo_sel = ddo.index_select(0, sidx.reshape(-1)).view(s, k, d).to(fdt)
        if ctx.has_gate:
            g_f = torch.where(val, gate.reshape(s, k).to(fdt), torch.zeros((s, k), device=dev, dtype=fdt))
            if ddout_acc is not None:
                term = torch.where(val.unsqueeze(-1) & (ddo_sel != 0.0) & (g_f.unsqueeze(-1) != 0.0), ddo_sel * g_f.unsqueeze(-1), z3)
                ddout_acc = ddout_acc + term.sum(dim=1)
            if dg_acc is not None:
                dout_e = dout_f.unsqueeze(1).expand(s, k, d)
                term_g = torch.where(val.unsqueeze(-1) & (ddo_sel != 0.0) & (dout_e != 0.0), ddo_sel * dout_e, z3)
                dg_acc = dg_acc + term_g.sum(dim=-1)
        elif ddout_acc is not None:
            ddout_acc = ddout_acc + torch.where(val.unsqueeze(-1), ddo_sel, z3).sum(dim=1)

    if ctx.has_gate and ctx.need_dgate and ddg is not None and d > 0:
        ddg_f = torch.where(val, ddg.reshape(s, k).to(fdt), torch.zeros((s, k), device=dev, dtype=fdt)).unsqueeze(-1)
        if ddout_acc is not None:
            o_sel = o.index_select(0, sidx.reshape(-1)).view(s, k, d).to(fdt)
            term2 = torch.where(val.unsqueeze(-1) & (o_sel != 0.0) & (ddg_f != 0.0), o_sel * ddg_f, z3)
            ddout_acc = ddout_acc + term2.sum(dim=1)
        if do_acc is not None:
            dout_e = dout_f.unsqueeze(1).expand(s, k, d)
            contrib_o = torch.where(val.unsqueeze(-1) & (dout_e != 0.0) & (ddg_f != 0.0), dout_e * ddg_f, z3)
            do_acc = do_acc.index_add(0, dst, contrib_o.reshape(s * k, d))

    return (
        ddout_acc.to(dout.dtype).contiguous() if ddout_acc is not None else None,
        do_acc[:o_rows].to(o.dtype).contiguous() if do_acc is not None else None,
        None,
        dg_acc.reshape(gate.shape).to(gate.dtype).contiguous() if dg_acc is not None else None,
        None, None, None, None, None, None, None,
    )


_fast_combine_bwd_op.register_autograd(_combine_bwd_bwd, setup_context=_combine_bwd_setup_ctx)


def _combine_setup_ctx(ctx, inputs, output):
    o, inv, gate, has_gate, s, k, _odt_code, offs, has_offs = inputs
    ctx.set_materialize_grads(False)
    ctx.save_for_backward(o, inv, gate, offs)
    ctx.has_gate = bool(has_gate)
    ctx.has_offs = bool(has_offs)
    ctx.s = s
    ctx.k = int(k)


def _combine_bwd(ctx, dout):
    if dout is None:
        return (None,) * 9
    o, inv, gate, offs = ctx.saved_tensors
    need_do = bool(ctx.needs_input_grad[0])
    need_dg = bool(ctx.has_gate and ctx.needs_input_grad[2])
    if not (need_do or need_dg):
        return (None,) * 9
    do_out, dg_out = _fast_combine_bwd_op(
        dout, o, inv, gate, ctx.has_gate, ctx.s, ctx.k, offs, ctx.has_offs, need_do, need_dg,
    )
    return (
        do_out if need_do else None,
        None,
        dg_out if need_dg else None,
        None,
        None,
        None,
        None,
        None,
        None,
    )


_fast_combine_fwd_op.register_autograd(_combine_bwd, setup_context=_combine_setup_ctx)


def fast_combine(
    o: torch.Tensor,
    inv: torch.Tensor,
    gate: torch.Tensor | None = None,
    s: int | None = None,
    k: int | None = None,
    out_dtype: torch.dtype | None = None,
    offs: torch.Tensor | None = None,
) -> torch.Tensor:
    # Support both (o, inv, gate, s, k, out_dtype, offs) and shorthand (o, gate, inv[, out_dtype, offs])
    if (
        s is None
        and isinstance(inv, torch.Tensor)
        and (inv.is_floating_point() or inv.is_complex())
        and isinstance(gate, torch.Tensor)
        and not gate.is_floating_point()
        and not gate.is_complex()
        and gate.dtype != torch.bool
    ):
        inv, gate = gate, inv
    if s is None or k is None:
        if gate is not None and gate.ndim == 2:
            s_eff = gate.shape[0] if s is None else s
            k_eff = int(gate.shape[1]) if k is None else int(k)
        elif inv.ndim == 2:
            s_eff = inv.shape[0] if s is None else s
            k_eff = int(inv.shape[1]) if k is None else int(k)
        elif s is not None:
            s_eff = s
            k_eff = (int(inv.numel()) // max(int(s), 1)) if k is None else int(k)
        elif k is not None and int(k) > 0:
            s_eff = inv.numel() // int(k)
            k_eff = int(k)
        else:
            raise ValueError("fast_combine requires (s, k) when gate and inv are not 2D [S, K]")
    else:
        s_eff = s
        k_eff = int(k)
    eff_dtype = o.dtype if out_dtype is None else out_dtype
    _validate_fast_combine_args(o, inv, gate, s_eff, k_eff, eff_dtype, offs)
    has_gate = gate is not None
    has_offs = offs is not None
    gate_arg = gate if has_gate else o.new_empty((0,), dtype=torch.float32)
    offs_arg = offs if has_offs else inv.new_empty((0,))
    return _fast_combine_fwd_op(
        o, inv, gate_arg, has_gate, s_eff, k_eff, _COMBINE_DTYPE_TO_CODE[eff_dtype], offs_arg, has_offs,
    )


def _choose_bm(r: int, e: int) -> int:
    # BM=128 halves W1/W2 weight tile loads whenever avg rows/expert >= 128 (e.g. Video GMoE-FS 385+ & T128 1024)!
    avg = r // max(e, 1)
    return 64 if avg < 128 else 128


def _aligned_bf16_dims(w1: torch.Tensor, w2: torch.Tensor) -> bool:
    if not (isinstance(w1.shape[2], int) and isinstance(w2.shape[1], int) and isinstance(w2.shape[2], int)):
        return False
    d_in = int(w1.shape[2])
    dout, fdim = int(w2.shape[1]), int(w2.shape[2])
    return bool(
        d_in >= 16
        and fdim >= 16
        and dout >= 16
        and (d_in % 16 == 0)
        and (fdim % 16 == 0)
        and (dout % 16 == 0)
    )


def _has_fp64(*tensors: torch.Tensor | None) -> bool:
    return any(isinstance(t, torch.Tensor) and t.dtype == torch.float64 for t in tensors)


def _cast_expert_w_for_x(w: torch.Tensor, x_dtype: torch.dtype) -> torch.Tensor:
    if w.dtype == x_dtype or w.dtype == torch.float64:
        return w
    return w.to(x_dtype)


def _can_use_fast_bf16(
    x: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor, gate: torch.Tensor | None = None,
) -> bool:
    if _has_fp64(x, w1, w2, gate):
        return False
    return bool(
        _HAS_TRITON
        and x.is_cuda
        and not _is_fake_or_compiling(x)
        and torch.cuda.is_available()
        and x.dtype == torch.bfloat16
        and w1.dtype == torch.bfloat16
        and w2.dtype == torch.bfloat16
        and _aligned_bf16_dims(w1, w2)
    )


def _will_use_fast_bf16_for_op(
    x: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor, gate: torch.Tensor | None = None,
) -> bool:
    """Exact predicate matching custom-op forward after non-FP64 w1/w2 are cast to x.dtype."""
    if _has_fp64(x, w1, w2, gate):
        return False
    return bool(_HAS_TRITON and x.is_cuda and x.dtype == torch.bfloat16 and _aligned_bf16_dims(w1, w2))


def _bm_for_op(
    x: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor, r: int, e: int, gate: torch.Tensor | None = None,
) -> int:
    return (_choose_bm(r, e) if _will_use_fast_bf16_for_op(x, w1, w2, gate) else 128) if r > 0 else 128


def _sanitize_active_map(active_map: torch.Tensor, e_tot: int) -> torch.Tensor:
    am64 = _resolve_neg_conj(active_map).to(torch.int64)
    return torch.where((am64 >= 0) & (am64 < e_tot), am64, torch.full_like(am64, -1)).to(torch.int32).contiguous()


def _launch_fc1(x: torch.Tensor, src: torch.Tensor, w1: torch.Tensor, offs: torch.Tensor,
                te: torch.Tensor, ts: torch.Tensor, bm: int, save_h: bool, act: int,
                active_map: torch.Tensor | None = None, am_checked: bool = False,
                offs_checked: bool = False, nan_flag: torch.Tensor | None = None):
    s_rows = int(x.shape[0])
    r = int(src.numel())
    e_tot, hw, d = int(w1.shape[0]), int(w1.shape[1]), int(w1.shape[2])
    fdim = hw // 2 if act == ACT_SWIGLU else hw
    a = torch.empty((r, fdim), device=x.device, dtype=x.dtype)
    h = torch.empty((r, hw), device=x.device, dtype=x.dtype) if save_h else a
    if r == 0 or int(offs.numel()) == 0 or e_tot == 0 or fdim == 0:
        if r > 0 and fdim > 0:
            a.zero_()
            if save_h:
                h.zero_()
        return (h if save_h else None), a
    xc = _contig_16b(x)
    w1c = _contig_16b(w1)
    src_c = _sanitize_src_i32(src, s_rows)
    offs_c = _sanitize_offs_i32(offs, r, checked=offs_checked)
    e_offs = int(offs_c.numel())
    te_c = _sanitize_te_i32(te, e_offs)
    ts_c = _sanitize_ts_i32(ts, r)
    if int(te_c.numel()) == 0:
        a.zero_()
        if save_h:
            h.zero_()
        return (h if save_h else None), a
    has_am = active_map is not None
    bn = 64
    if bm == 64:
        bk, nw, st = 64, 8, 2  # 0/0 B spills, 169-194 regs, 32-49 KiB SMEM
    else:
        bk, nw, st = 32, 8, (1 if (has_am and save_h) else 3)  # 0/0 B spills under both al0 & div16
    am_arg = (_sanitize_active_map(active_map, e_tot) if (has_am and not am_checked) else _resolve_neg_conj(active_map).contiguous()) if has_am else offs_c
    grid = (int(te_c.numel()) * _cdiv(fdim, bn),)
    with torch.cuda.device(x.device):
        nf = nan_flag if nan_flag is not None else torch.zeros((1,), device=x.device, dtype=torch.int32)
        ck = _fast_gather_fc1_act_kernel[grid](
            xc, src_c, w1c, offs_c, te_c, ts_c, am_arg, nf, h, a,
            d, fdim, s_rows, r, e_offs, e_tot, xc.stride(0), w1c.stride(0), h.stride(0), a.stride(0),
            HAS_ACTIVE_MAP=has_am, BM=bm, BN=bn, BK=bk, SAVE_H=save_h, ACT=act,
            num_warps=nw, num_stages=st,
        )
        _record_compiled(("fast_fc1", has_am, bm, bn, bk, save_h, act), ck, x.device)
        n_rep_fc1 = max(1, min(grid[0], 16))
        ck_rp_fc1 = _repair_nan_fc1_kernel[(n_rep_fc1,)](
            xc, src_c, w1c, offs_c, te_c, ts_c, am_arg, nf, h, a,
            d, fdim, s_rows, r, e_offs, e_tot, int(te_c.numel()), xc.stride(0), w1c.stride(0), h.stride(0), a.stride(0),
            HAS_ACTIVE_MAP=has_am, BM=bm, BN=bn, SAVE_H=save_h, ACT=act,
            num_warps=4,
        )
        _record_compiled(("repair_nan_fc1", has_am, bm, bn, save_h, act), ck_rp_fc1, x.device)
        if save_h:
            ck_zt_h = _zero_tail_rows_kernel[(min(r, 32),)](
                h, offs_c, r, hw, e_offs, h.stride(0), BLOCK_C=256, num_warps=4,
            )
            _record_compiled(("zero_tail_rows", h.dtype, 256), ck_zt_h, x.device)
    return (h if save_h else None), a


def _launch_grouped_rows(a: torch.Tensor, b: torch.Tensor, offs: torch.Tensor, te: torch.Tensor, ts: torch.Tensor,
                         bm: int, stride_bk: int, stride_bn: int, n_out: int, k_dim: int,
                         active_map: torch.Tensor | None = None, am_checked: bool = False,
                         offs_checked: bool = False, nan_flag: torch.Tensor | None = None,
                         zero_tail: bool = False) -> torch.Tensor:
    r = int(a.shape[0])
    out = torch.empty((r, n_out), device=a.device, dtype=a.dtype)
    if r == 0 or n_out == 0:
        return out
    if k_dim == 0 or int(offs.numel()) == 0 or int(b.shape[0]) == 0:
        return out.zero_()
    ac = _contig_16b(a)
    bc = _contig_16b(b)
    e_w_lim = int(bc.shape[0])
    offs_c = _sanitize_offs_i32(offs, r, checked=offs_checked)
    te_c = _sanitize_te_i32(te, int(offs_c.numel()))
    ts_c = _sanitize_ts_i32(ts, r)
    if int(te_c.numel()) == 0:
        return out.zero_()
    bn = 64  # exact divisor of 192, 256, 384, 512 -> 0% padding waste!
    bk = 64
    nw = 4 if bm == 64 else 8
    st = 3
    has_am = active_map is not None
    am_arg = (_sanitize_active_map(active_map, e_w_lim) if (has_am and not am_checked) else _resolve_neg_conj(active_map).contiguous()) if has_am else offs_c
    grid = (int(te_c.numel()) * _cdiv(n_out, bn),)
    e_offs_gr = int(offs_c.numel())
    with torch.cuda.device(a.device):
        nf = nan_flag if nan_flag is not None else torch.zeros((1,), device=a.device, dtype=torch.int32)
        ck = _fast_grouped_rows_kernel[grid](
            ac, bc, out, offs_c, te_c, ts_c, am_arg, nf,
            k_dim, n_out, r, e_offs_gr, e_w_lim, ac.stride(0), bc.stride(0), stride_bk, stride_bn, out.stride(0),
            HAS_ACTIVE_MAP=has_am, BM=bm, BN=bn, BK=bk, num_warps=nw, num_stages=st,
        )
        _record_compiled(("fast_grouped_rows", has_am, bm, bn, bk, stride_bk == 1), ck, a.device)
        n_rep_gr = max(1, min(grid[0], 64))
        ck_rp = _repair_nan_grouped_rows_kernel[(n_rep_gr,)](
            ac, bc, out, offs_c, te_c, ts_c, am_arg, nf,
            k_dim, n_out, r, e_offs_gr, e_w_lim, int(te_c.numel()), ac.stride(0), bc.stride(0), stride_bk, stride_bn, out.stride(0),
            HAS_ACTIVE_MAP=has_am, BM=bm, BN=bn, num_warps=nw,
        )
        _record_compiled(("repair_nan_grouped_rows", has_am, bm, bn), ck_rp, a.device)
        if zero_tail:
            ck_zt_o = _zero_tail_rows_kernel[(min(r, 32),)](
                out, offs_c, r, n_out, e_offs_gr, out.stride(0), BLOCK_C=256, num_warps=4,
            )
            _record_compiled(("zero_tail_rows", out.dtype, 256), ck_zt_o, a.device)
    return out


def _launch_act_from_h(h: torch.Tensor, act: int) -> torch.Tensor:
    r, hw = int(h.shape[0]), int(h.shape[1])
    fdim = hw // 2 if act == ACT_SWIGLU else hw
    a = torch.empty((r, fdim), device=h.device, dtype=h.dtype)
    if r == 0 or fdim == 0:
        return a
    hc = _contig_16b(h)
    bf = min(512, max(128, _next_pow2(fdim)))
    nw = 4 if bf <= 256 else 8
    n_fb = _cdiv(fdim, bf)
    with torch.cuda.device(h.device):
        ck = _fast_act_from_h_kernel[(r * n_fb,)](
            hc, a, r, fdim, hc.stride(0), a.stride(0),
            ACT=act, BLOCK_F=bf, num_warps=nw,
        )
        _record_compiled(("fast_act_from_h", act, bf), ck, h.device)
    return a


def _launch_dgate_dot_o(
    dy: torch.Tensor,
    o: torch.Tensor,
    src: torch.Tensor,
    slot: torch.Tensor,
    offs: torch.Tensor,
    s: int,
    k_slots: int,
    *,
    checked: bool = False,
) -> torch.Tensor:
    r = int(src.numel())
    dout = int(o.shape[1])
    dgate_out = torch.zeros((s, k_slots), device=o.device, dtype=torch.float32)
    e = int(offs.numel())
    if r == 0 or s == 0 or k_slots == 0 or dout == 0 or e == 0:
        return dgate_out
    dyc = _contig_16b(dy)
    oc = _contig_16b(o)
    src_c = src.contiguous() if (checked and src.dtype == torch.int32) else _sanitize_src_i32(src, s)
    slot_c = slot.contiguous() if (checked and slot.dtype == torch.int32) else _sanitize_slot_i32(slot, k_slots)
    offs_c = _sanitize_offs_i32(offs, r, checked=checked)
    br, bd, nw_dg = (64, 128, 8) if r >= 4096 else (16, 128, 4)
    with torch.cuda.device(o.device):
        ck = _fast_dgate_dot_o_kernel[(_cdiv(r, br),)](
            dyc, oc, src_c, slot_c, offs_c, dgate_out,
            s, r, int(offs_c.numel()), dout, k_slots, dyc.stride(0), oc.stride(0),
            BLOCK_R=br, BLOCK_D=bd, num_warps=nw_dg,
        )
        _record_compiled(("fast_dgate_dot_o", br, bd), ck, o.device)
    return dgate_out


def _launch_dgate_from_inv(
    dy: torch.Tensor,
    o: torch.Tensor,
    inv: torch.Tensor,
    offs: torch.Tensor,
    s: int,
    k_slots: int,
    *,
    checked: bool = False,
) -> torch.Tensor:
    r = int(o.shape[0])
    dout = int(o.shape[1])
    e = int(offs.numel())
    if r == 0 or s == 0 or k_slots == 0 or dout == 0 or e == 0:
        return torch.zeros((s, k_slots), device=o.device, dtype=torch.float32)
    dgate_out = torch.empty((s, k_slots), device=o.device, dtype=torch.float32)
    dyc = _contig_16b(dy)
    oc = _contig_16b(o)
    inv_c = inv.reshape(-1).contiguous() if (checked and inv.dtype == torch.int32) else _sanitize_inv_i32(inv.reshape(-1), r)
    offs_c = _sanitize_offs_i32(offs, r, checked=checked)
    one_d = dout <= 256
    bs = 8
    bd = (256 if dout > 128 else 128) if one_d else 128
    nw_dg = 8 if (one_d and bd == 256) else 4
    with torch.cuda.device(o.device):
        ck = _fast_dgate_from_inv_kernel[(_cdiv(s, bs),)](
            dyc, oc, inv_c, offs_c, dgate_out,
            s, r, int(offs_c.numel()), dout, k_slots, dyc.stride(0), oc.stride(0),
            ONE_D_TILE=one_d, BLOCK_S=bs, BLOCK_D=bd, num_warps=nw_dg,
        )
        _record_compiled(("fast_dgate_from_inv", one_d, bs, bd), ck, o.device)
    return dgate_out


def _launch_dau_bwd(
    dy: torch.Tensor, src: torch.Tensor, slot: torch.Tensor, w2: torch.Tensor, offs: torch.Tensor,
    h: torch.Tensor, gate: torch.Tensor, s: int, k_slots: int, act: int,
    te64: torch.Tensor | None = None, ts64: torch.Tensor | None = None,
    compute_dgate: bool = True, checked: bool = False,
    aw_flag: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    r = int(src.numel())
    _e, dout, fdim = int(w2.shape[0]), int(w2.shape[1]), int(w2.shape[2])
    dh = torch.empty((r, int(h.shape[1])), device=h.device, dtype=h.dtype)
    aw = torch.empty((r, fdim), device=h.device, dtype=h.dtype)
    dgate_out = torch.zeros((s, k_slots), device=h.device, dtype=torch.float32) if compute_dgate else torch.empty((0,), device=h.device, dtype=torch.float32)
    src_w2 = torch.full((r,), -1, device=h.device, dtype=torch.int32)
    if r == 0 or _e == 0 or int(offs.numel()) == 0 or dout == 0 or fdim == 0:
        if r > 0:
            dh.zero_()
            aw.zero_()
        return dh, aw, dgate_out, src_w2

    dyc = _contig_16b(dy)
    w2c = _contig_16b(w2)
    hc = _contig_16b(h)
    src_c = src.contiguous() if (checked and src.dtype == torch.int32) else _sanitize_src_i32(src, s)
    slot_c = slot.contiguous() if (checked and slot.dtype == torch.int32) else _sanitize_slot_i32(slot, k_slots)
    offs_c = _sanitize_offs_i32(offs, r, checked=checked)
    gate_r = _resolve_neg_conj(gate)
    gate_f32 = (gate_r if gate_r.dtype == torch.float32 else gate_r.float()).reshape(-1).contiguous()

    # Proven 0/0 B spill, high-occupancy BM=64 BN=64 BK=64 chunked kernel + 1-launch dgate reduce-scatter!
    bm, bn, bk = 64, 64, 64
    if te64 is None or ts64 is None:
        te64, ts64 = build_fast_tile_map(offs_c, r, bm)
    else:
        te64 = _sanitize_te_i32(te64, int(offs_c.numel()))
        ts64 = _sanitize_ts_i32(ts64, r)
    if int(te64.numel()) == 0:
        dh.zero_()
        aw.zero_()
        return dh, aw, dgate_out, src_w2
    nch = _cdiv(fdim, bn)
    dgp = torch.empty((r, nch) if compute_dgate else (0,), device=h.device, dtype=torch.float32)
    e_offs_dau = int(offs_c.numel())
    with torch.cuda.device(h.device):
        af = aw_flag if aw_flag is not None else torch.zeros((1,), device=h.device, dtype=torch.int32)
        n_tiles_dau = int(te64.numel())
        ck = _fast_dau_chunked_kernel[(n_tiles_dau * nch,)](
            dyc, src_c, slot_c, w2c, offs_c, te64, ts64,
            hc, gate_f32, dh, aw, dgp, src_w2, af,
            dout, fdim, s, r, e_offs_dau, k_slots, dyc.stride(0), w2c.stride(0), hc.stride(0), dh.stride(0), aw.stride(0), nch,
            BM=bm, BN=bn, BK=bk, ACT=act, COMPUTE_DGATE=bool(compute_dgate), num_warps=8, num_stages=2,
        )
        _record_compiled(("fast_dau_chunked", bm, bn, bk, act, bool(compute_dgate)), ck, h.device)
        n_rep_dau = max(1, min(n_tiles_dau * nch, 16))
        ck_rp_dau = _repair_dau_chunked_kernel[(n_rep_dau,)](
            dyc, src_c, slot_c, w2c, offs_c, te64, ts64,
            hc, gate_f32, dh, dgp, af,
            dout, fdim, s, r, e_offs_dau, k_slots, n_tiles_dau,
            dyc.stride(0), w2c.stride(0), hc.stride(0), dh.stride(0), nch,
            BM=bm, BN=bn, ACT=act, COMPUTE_DGATE=bool(compute_dgate), num_warps=4,
        )
        _record_compiled(("repair_dau_chunked", bm, bn, act, bool(compute_dgate)), ck_rp_dau, h.device)
        if compute_dgate:
            max_nch = max(4, _next_pow2(nch))
            br = 256
            ck_dg = _dgate_reduce_scatter_kernel[(_cdiv(r, br),)](
                dgp, src_c, slot_c, offs_c, dgate_out,
                s, r, int(offs_c.numel()), k_slots, nch,
                BLOCK_R=br, MAX_NCH=max_nch, num_warps=4,
            )
            _record_compiled(("dgate_reduce_scatter", max_nch), ck_dg, h.device)
    return dh, aw, dgate_out, src_w2


def _launch_repair_aw_wgrad2(
    dy: torch.Tensor, h: torch.Tensor, gate: torch.Tensor, src: torch.Tensor, slot: torch.Tensor,
    offs: torch.Tensor, dw2: torch.Tensor, aw_flag: torch.Tensor, s: int, k_slots: int, act: int,
) -> None:
    e, m_dim, n_dim = int(dw2.shape[0]), int(dw2.shape[1]), int(dw2.shape[2])
    r = int(src.numel())
    if e == 0 or m_dim == 0 or n_dim == 0 or r == 0:
        return
    bm = 128 if (m_dim % 128 == 0 and m_dim >= 128) else 64
    bn = 64
    nw = 8 if bm == 128 else 4
    n_tiles_mn = _cdiv(m_dim, bm) * _cdiv(n_dim, bn)
    if n_tiles_mn > _I32_LIM or (m_dim % 16 != 0) or (n_dim % 16 != 0):
        return
    dyc = _contig_16b(dy)
    hc = _contig_16b(h)
    gate_r = _resolve_neg_conj(gate)
    gate_f32 = (gate_r if gate_r.dtype == torch.float32 else gate_r.float()).reshape(-1).contiguous()
    n_rep = max(1, min(n_tiles_mn * e, 16))
    with torch.cuda.device(dw2.device):
        ck = _repair_aw_wgrad2_kernel[(n_rep,)](
            dyc, hc, gate_f32, src, slot, offs, dw2, aw_flag,
            m_dim, n_dim, r, s, k_slots, e, n_tiles_mn,
            dyc.stride(0), hc.stride(0), dw2.stride(0), dw2.stride(1),
            BM=bm, BN=bn, ACT=act, num_warps=nw,
        )
        _record_compiled(("repair_aw_wgrad2", bm, bn, act, dw2.dtype), ck, dw2.device)


def _launch_wgrad(a: torch.Tensor, b: torch.Tensor, offs: torch.Tensor, e: int,
                  src_a: torch.Tensor | None = None, src_b: torch.Tensor | None = None,
                  out_dtype: torch.dtype | None = None,
                  offs_checked: bool = False, src_checked: bool = False,
                  nan_flag: torch.Tensor | None = None) -> torch.Tensor:
    m_dim, n_dim = int(a.shape[1]), int(b.shape[1])
    odt = out_dtype or b.dtype
    out = torch.empty((e, m_dim, n_dim), device=b.device, dtype=odt)
    if e == 0 or m_dim == 0 or n_dim == 0:
        return out
    s_a, s_b = int(a.shape[0]), int(b.shape[0])
    if s_a == 0 or s_b == 0 or int(offs.numel()) == 0:
        return out.zero_()
    r = int(src_a.numel()) if src_a is not None else (int(src_b.numel()) if src_b is not None else min(s_a, s_b))
    if r == 0:
        return out.zero_()
    ac = _contig_16b(a)
    bc = _contig_16b(b)
    offs_c = _sanitize_offs_i32(offs, r, checked=offs_checked)
    # Exact-dividing tiles: BM=128 only if M % 128 == 0 (and not GA=False, GB=False, *fp32 -> #1819 #1b), else BM=64!
    bm = (
        128
        if (
            m_dim % 128 == 0
            and m_dim >= 128
            and not (src_a is None and src_b is None and odt == torch.float32)
        )
        else 64
    )
    bn = 64
    bk = 64
    nw = 8 if bm == 128 else 4
    st = 2 if (bm == 128 and odt == torch.float32) else 3  # 0/0 B spills on *fp32 out_ptr (#1555, #1819 #1b)
    n_tiles_mn = _cdiv(m_dim, bm) * _cdiv(n_dim, bn)
    if n_tiles_mn > (1 << 31) - 1 or (m_dim % 16 != 0) or (n_dim % 16 != 0):
        # Pure PyTorch fallback if M*N tiles ever exceeded grid.x int32 limit
        out.zero_()
        o64 = offs_c.to(torch.int64)
        prev = torch.cat((o64.new_zeros((1,)), o64[:-1]), dim=0).clamp(0, r)
        end = torch.maximum(o64, prev).clamp(0, r)
        for ex in range(e):
            r0, r1 = int(prev[ex].item()), int(end[ex].item())
            if r1 > r0:
                rows = torch.arange(r0, r1, device=out.device, dtype=torch.int64)
                ra = _resolve_neg_conj(src_a)[rows].to(torch.int64) if src_a is not None else rows
                rb = _resolve_neg_conj(src_b)[rows].to(torch.int64) if src_b is not None else rows
                ok = (ra >= 0) & (ra < s_a) & (rb >= 0) & (rb < s_b)
                if bool(ok.any()):
                    aa = ac.index_select(0, ra[ok]).float()
                    bb = bc.index_select(0, rb[ok]).float()
                    prod = torch.where((aa.unsqueeze(2) == 0.0) | (bb.unsqueeze(1) == 0.0), 0.0, aa.unsqueeze(2) * bb.unsqueeze(1))
                    out[ex] = prod.sum(dim=0).to(odt)
        return out
    dummy = offs_c
    sa_arg = (src_a.contiguous() if (src_checked and src_a.dtype == torch.int32) else _sanitize_src_i32(src_a, s_a)) if src_a is not None else dummy
    sb_arg = (src_b.contiguous() if (src_checked and src_b.dtype == torch.int32) else _sanitize_src_i32(src_b, s_b)) if src_b is not None else dummy
    # Swap grid to (n_tiles_mn, e_chunk) with e_chunk <= 65535 so grid.y NEVER exceeds 65535 (#1635 P1 #3d)!
    with torch.cuda.device(b.device):
        nf_wg = nan_flag if nan_flag is not None else torch.zeros((1,), device=b.device, dtype=torch.int32)
        for e_base in range(0, e, 65535):
            e_chunk = min(65535, e - e_base)
            grid = (n_tiles_mn, e_chunk)
            ck = _fast_wgrad_exact_kernel[grid](
                ac, bc, sa_arg, sb_arg,
                offs_c, out, nf_wg, m_dim, n_dim, r, s_a, s_b, e_base,
                ac.stride(0), bc.stride(0), out.stride(0), out.stride(1),
                BM=bm, BN=bn, BK=bk, GA=src_a is not None, GB=src_b is not None,
                num_warps=nw, num_stages=st,
            )
            _record_compiled(("fast_wgrad", bm, bn, bk, src_a is not None, src_b is not None, odt), ck, b.device)
        n_rep_wg = max(1, min(n_tiles_mn * e, 64))
        ck_rpw = _repair_nan_wgrad_kernel[(n_rep_wg,)](
            ac, bc, sa_arg, sb_arg, offs_c, out, nf_wg,
            m_dim, n_dim, r, s_a, s_b, e, n_tiles_mn,
            ac.stride(0), bc.stride(0), out.stride(0), out.stride(1),
            BM=bm, BN=bn, GA=src_a is not None, GB=src_b is not None,
            num_warps=nw,
        )
        _record_compiled(("repair_nan_wgrad", bm, bn, src_a is not None, src_b is not None, odt), ck_rpw, b.device)
    return out


# =============================================================================
# Validation + Sentinel-NaN-Safe Exact Fallback (CPU, FP16/FP32/FP64, Unaligned)
# =============================================================================


_SUPPORTED_FLOATS = (torch.float16, torch.bfloat16, torch.float32, torch.float64)


def _validate_expert_shapes(
    x: torch.Tensor, gate: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor, act: int,
    idx: torch.Tensor | None = None,
):
    if act not in (ACT_SWIGLU, ACT_RELU2):
        raise ValueError(f"Unsupported activation code {act!r}; expected {ACT_SWIGLU} (swiglu) or {ACT_RELU2} (relu2)")
    if x.ndim != 2 or gate.ndim != 2 or w1.ndim != 3 or w2.ndim != 3:
        raise ValueError(
            f"Expected 2D x/gate and 3D w1/w2, got x={tuple(x.shape)} gate={tuple(gate.shape)} "
            f"w1={tuple(w1.shape)} w2={tuple(w2.shape)}"
        )
    if x.device != gate.device or x.device != w1.device or x.device != w2.device:
        raise ValueError(
            f"Device mismatch: x={x.device}, gate={gate.device}, w1={w1.device}, w2={w2.device}"
        )
    if (
        x.dtype not in _SUPPORTED_FLOATS
        or gate.dtype not in _SUPPORTED_FLOATS
        or w1.dtype not in _SUPPORTED_FLOATS
        or w2.dtype not in _SUPPORTED_FLOATS
    ):
        raise ValueError(
            f"x, gate, w1, and w2 must be float16/bfloat16/float32/float64, got "
            f"{x.dtype}, {gate.dtype}, {w1.dtype}, {w2.dtype}"
        )
    s, k = gate.shape[0], gate.shape[1]
    if x.shape[0] != s:
        raise ValueError(f"x.shape[0] ({x.shape[0]}) != gate.shape[0] ({s})")
    if idx is not None:
        if idx.ndim != 2 or idx.shape[0] != s or idx.shape[1] != k:
            raise ValueError(f"idx shape {tuple(idx.shape)} != ({s}, {k})")
        if idx.device != x.device:
            raise ValueError(f"idx.device ({idx.device}) != x.device ({x.device})")
        if idx.is_floating_point() or idx.is_complex() or idx.dtype == torch.bool:
            raise ValueError(f"idx must be an integer tensor, got {idx.dtype}")
    e, hw, d_in = w1.shape[0], w1.shape[1], w1.shape[2]
    e2, _dout, fdim = w2.shape[0], w2.shape[1], w2.shape[2]
    if e != e2 or d_in != x.shape[1]:
        raise ValueError(f"Weight/input dim mismatch: x={tuple(x.shape)}, w1={tuple(w1.shape)}, w2={tuple(w2.shape)}")
    exp_hw = (2 if act == ACT_SWIGLU else 1) * fdim
    if hw != exp_hw:
        raise ValueError(f"w1.shape[1]={hw} != expected {exp_hw} for act={act} and w2.shape[2]={fdim}")
    _check_int32_limits((int(s) * int(k)) if (isinstance(s, int) and isinstance(k, int)) else None, e, w1, w2)
    return s, k, e


def _validate_presorted_meta(
    perm: torch.Tensor,
    src: torch.Tensor,
    slot: torch.Tensor,
    inv: torch.Tensor,
    offs: torch.Tensor,
    s,
    k,
    e,
    dev: torch.device,
) -> None:
    for name, t in (("perm", perm), ("src", src), ("slot", slot), ("inv", inv), ("offs", offs)):
        if t.ndim != 1:
            raise ValueError(f"{name} must be 1D, got shape {tuple(t.shape)}")
        if t.device != dev:
            raise ValueError(f"{name}.device ({t.device}) != x.device ({dev})")
        if t.is_floating_point() or t.is_complex() or t.dtype == torch.bool:
            raise ValueError(f"{name} must be an integer tensor, got {t.dtype}")
    if offs.shape[0] != e:
        raise ValueError(f"offs.numel() ({offs.shape[0]}) != E ({e})")
    r = s * k
    if isinstance(e, int) and e == 0:
        if perm.shape[0] not in (0, r) or src.shape[0] not in (0, r) or slot.shape[0] not in (0, r) or inv.shape[0] not in (0, r):
            raise ValueError("Presorted metadata length mismatch for E=0")
    elif (
        perm.shape[0] != r
        or src.shape[0] != r
        or slot.shape[0] != r
        or inv.shape[0] != r
    ):
        raise ValueError(
            f"Presorted metadata length mismatch for R={r}: perm={perm.shape[0]}, src={src.shape[0]}, "
            f"slot={slot.shape[0]}, inv={inv.shape[0]}"
        )
    if (
        dev.type == "cpu"
        and not _is_fake_or_compiling(offs)
        and isinstance(e, int)
        and e > 0
        and isinstance(r, int)
        and isinstance(s, int)
        and isinstance(k, int)
    ):
        o64 = _resolve_neg_conj(offs).to(torch.int64)
        prev64 = torch.cat((o64.new_zeros((1,)), o64[:-1]), dim=0)
        if not bool(((o64 >= 0) & (o64 <= r) & (o64 >= prev64)).all()):
            raise ValueError("presorted offs must be monotonic non-decreasing within [0, R]")
        if r > 0:
            nval = int(o64[-1].item())
            s64 = _resolve_neg_conj(src).to(torch.int64)
            sl64 = _resolve_neg_conj(slot).to(torch.int64)
            p64 = _resolve_neg_conj(perm).to(torch.int64)
            i64 = _resolve_neg_conj(inv).to(torch.int64)
            if not bool(((i64 >= -1) & (i64 < r)).all()):
                raise ValueError(f"presorted inv must lie in [-1, {r})")
            live = torch.arange(r, dtype=torch.int64) < nval
            if nval > 0:
                in_rng = (s64 >= 0) & (s64 < s) & (sl64 >= 0) & (sl64 < k) & (p64 >= 0) & (p64 < r)
                if not bool(((~live) | in_rng).all()):
                    raise ValueError("presorted perm/src/slot out of range on routed rows")
                p_cl = p64.clamp(0, r - 1)
                j_ar = torch.arange(r, dtype=torch.int64)
                fwd_bij = (p64 == s64 * k + sl64) & (i64.index_select(0, p_cl) == j_ar)
                if not bool(((~live) | fwd_bij).all()):
                    raise ValueError("presorted perm/src/slot/inv are not a consistent bijection on routed rows")
            inv_live = (i64 >= 0) & (i64 < nval)
            if bool(inv_live.any()):
                i_cl = i64.clamp(0, r - 1)
                j_ar = torch.arange(r, dtype=torch.int64)
                bwd_bij = p64.index_select(0, i_cl) == j_ar
                if not bool(((~inv_live) | bwd_bij).all()):
                    raise ValueError("presorted inv disagrees with perm on routed rows")


def _canonicalize_presorted_meta(
    perm: torch.Tensor | None,
    src: torch.Tensor,
    slot: torch.Tensor | None,
    offs: torch.Tensor,
    s,
    k,
    r,
    *,
    inv: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Zero-host-sync, SymInt-safe device canonicalizer guaranteeing monotonic offs & exact (src, slot) <-> inv bijection."""
    dev = src.device
    offs_c = _sanitize_offs_i32(offs, r)
    zero_early = (
        (isinstance(r, int) and r == 0)
        or (isinstance(offs_c.shape[0], int) and int(offs_c.shape[0]) == 0)
        or (isinstance(s, int) and s == 0)
        or (isinstance(k, int) and k == 0)
    )
    if zero_early:
        return (
            torch.full((r,), -1, device=dev, dtype=torch.int64),
            torch.full((r,), -1, device=dev, dtype=torch.int32),
            torch.full((r,), -1, device=dev, dtype=torch.int32),
            torch.full((r,), -1, device=dev, dtype=torch.int32),
            offs_c,
        )
    has_offs_el = offs_c.shape[0] > 0 if isinstance(offs_c.shape[0], int) else True
    nval = offs_c[-1].to(torch.int64) if has_offs_el else torch.zeros((), device=dev, dtype=torch.int64)
    r_idx = torch.arange(r, device=dev, dtype=torch.int64)
    s64 = _resolve_neg_conj(src).reshape(-1).to(torch.int64)
    if slot is not None:
        sl64 = _resolve_neg_conj(slot).reshape(-1).to(torch.int64)
    elif inv is not None and inv.numel() == r:
        # Derive slot from inv when sorted_slot was omitted in inference route dict
        i_tmp = _resolve_neg_conj(inv).reshape(-1).to(torch.int64)
        v_i = (i_tmp >= 0) & (i_tmp < r)
        sl_buf = torch.full((r + 1,), -1, device=dev, dtype=torch.int64).scatter(
            0, torch.where(v_i, i_tmp, torch.full_like(i_tmp, r)), r_idx % k,
        )
        sl64 = sl_buf[:r]
    else:
        sl64 = torch.zeros_like(s64)
    row_in = (r_idx < nval) & (s64 >= 0) & (s64 < s) & (sl64 >= 0) & (sl64 < k)
    if perm is not None and perm.numel() == r:
        p64 = _resolve_neg_conj(perm).reshape(-1).to(torch.int64)
        row_in = row_in & ((p64 == s64 * k + sl64) | (p64 < 0) | (p64 >= r))
    # Wherever row_in is True, 0 <= s64*k + sl64 < s*k == r (and 0 is safe for gather whenever r > 0)!
    flat_cand = torch.where(row_in, s64 * k + sl64, torch.zeros_like(r_idx))
    if inv is not None and inv.numel() == r:
        i64 = _resolve_neg_conj(inv).reshape(-1).to(torch.int64)
        row_in = row_in & (i64.gather(0, flat_cand) == r_idx)
    flat_pos = torch.where(row_in, flat_cand, torch.full_like(r_idx, r))
    inv_buf = torch.full((r + 1,), -1, device=dev, dtype=torch.int32).scatter(0, flat_pos, r_idx.to(torch.int32))
    owner = inv_buf.gather(0, flat_pos)
    uniq = row_in & (owner == r_idx.to(torch.int32))
    src_c = torch.where(uniq, s64, torch.full_like(s64, -1)).to(torch.int32).contiguous()
    slot_c = torch.where(uniq, sl64, torch.full_like(sl64, -1)).to(torch.int32).contiguous()
    perm_c = torch.where(uniq, flat_pos, torch.full_like(flat_pos, -1)).contiguous()
    inv_c = inv_buf[:r].contiguous()
    return perm_c, src_c, slot_c, inv_c, offs_c


def _validate_bwd_companions(
    dout: torch.Tensor,
    x: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    h: torch.Tensor,
    te: torch.Tensor,
    ts: torch.Tensor,
    s,
    k,
    e,
    gate: torch.Tensor | None = None,
    o_saved: torch.Tensor | None = None,
) -> None:
    if dout.ndim != 2 or dout.device != x.device or dout.shape[0] != s or dout.shape[1] != w2.shape[1]:
        raise ValueError(
            f"dout mismatch: got {tuple(dout.shape)} on {dout.device}, expected ({s}, {w2.shape[1]}) on {x.device}"
        )
    if dout.dtype not in _SUPPORTED_FLOATS:
        raise ValueError(f"dout must be float16/bfloat16/float32/float64, got {dout.dtype}")
    r_exp = 0 if ((isinstance(e, int) and e == 0) or (isinstance(k, int) and k == 0)) else (s * k)
    if o_saved is not None:
        if (
            o_saved.ndim != 2
            or o_saved.device != x.device
            or o_saved.dtype != x.dtype
            or o_saved.shape[1] != w2.shape[1]
            or (isinstance(o_saved.shape[0], int) and isinstance(r_exp, int) and o_saved.shape[0] not in (0, r_exp))
        ):
            raise ValueError(
                f"o_saved mismatch: got shape={tuple(o_saved.shape)} dtype={o_saved.dtype} device={o_saved.device}, "
                f"expected (0|{r_exp}, {w2.shape[1]}) dtype={x.dtype} on {x.device}"
            )
    if (
        h.ndim != 2
        or h.device != x.device
        or h.dtype != x.dtype
        or h.shape[0] != r_exp
        or h.shape[1] != w1.shape[1]
    ):
        raise ValueError(
            f"h mismatch: got shape={tuple(h.shape)} dtype={h.dtype} device={h.device}, "
            f"expected ({r_exp}, {w1.shape[1]}) dtype={x.dtype} on {x.device}"
        )
    if (
        te.ndim != 1
        or ts.ndim != 1
        or te.device != x.device
        or ts.device != x.device
        or te.dtype != torch.int32
        or ts.dtype != torch.int32
        or te.shape[0] != ts.shape[0]
    ):
        raise ValueError(
            f"te/ts mismatch: te=({tuple(te.shape)}, {te.dtype}, {te.device}), "
            f"ts=({tuple(ts.shape)}, {ts.dtype}, {ts.device})"
        )
    if isinstance(e, int) and e == 0:
        if te.shape[0] != 0:
            raise ValueError(f"te/ts expected length 0 for E=0, got {te.shape[0]}")
    else:
        p64 = _cdiv(r_exp, 64) + e
        if isinstance(r_exp, int) and isinstance(e, int) and isinstance(te.shape[0], int):
            bm_op = _bm_for_op(x, w1, w2, r_exp, e, gate)
            p_bm = _cdiv(r_exp, bm_op) + e
            if te.shape[0] not in (p64, p_bm):
                raise ValueError(f"te/ts length {te.shape[0]} not in expected ({p64}, {p_bm})")
        else:
            if te.shape[0] != p64:
                raise ValueError(f"te/ts length {te.shape[0]} != expected {p64}")
        if (
            x.device.type == "cpu"
            and not _is_fake_or_compiling(te)
            and isinstance(e, int)
            and isinstance(r_exp, int)
            and int(te.numel()) > 0
        ):
            te64 = _resolve_neg_conj(te).to(torch.int64)
            ts64 = _resolve_neg_conj(ts).to(torch.int64)
            if not bool((((te64 == -1) | ((te64 >= 0) & (te64 < e))) & (ts64 >= 0) & (ts64 <= r_exp)).all()):
                raise ValueError("te/ts values out of range for (E, R)")


_ROUTE_SIG_KEYS = (
    "flat_idx",
    "global_idx",
    "compact_idx",
    "idx",
    "perm",
    "sorted_tok",
    "sorted_slot",
    "inv",
    "offs",
    "expert_offs",
    "sort_offs",
    "sort_counts",
    "tile_expert",
    "tile_m_base",
    "num_tiles",
    "active_experts",
)


class _StorageTrustRef:
    __slots__ = ("_gmoe_st_ref",)

    def __init__(self, st: Any) -> None:
        self._gmoe_st_ref = weakref.ref(st) if st is not None else None

    def __eq__(self, other: object) -> bool:
        r1 = self._gmoe_st_ref
        r2 = getattr(other, "_gmoe_st_ref", None)
        if r1 is None or r2 is None:
            return False
        s1 = r1()
        return s1 is not None and (s1 is r2())

    def __getstate__(self) -> None:
        return None

    def __setstate__(self, _state: Any) -> None:
        self._gmoe_st_ref = None


def _tensor_trust_sig(t: Any) -> tuple[Any, ...] | None:
    if (
        not isinstance(t, torch.Tensor)
        or _is_fake_or_compiling(t)
        or t.is_inference()
        or t.is_neg()
        or t.is_conj()
    ):
        return None
    if not all(isinstance(x, int) for x in t.shape) or not all(isinstance(x, int) for x in t.stride()):
        return None
    st = t.untyped_storage()
    return (
        t.device,
        t.dtype,
        _StorageTrustRef(st),
        int(st.data_ptr()),
        int(t.storage_offset()),
        int(t._version),
        tuple(int(x) for x in t.shape),
        tuple(int(x) for x in t.stride()),
    )


def _is_trusted_sorted_route(
    route: dict[str, Any] | None,
    *,
    s: int | None = None,
    k: int | None = None,
    e_sort: int | None = None,
    idx: torch.Tensor | None = None,
    active_experts: torch.Tensor | None = None,
    use_active: bool = False,
    n_pg: int | None = None,
) -> bool:
    if route is None:
        return False
    meta = route.get("_gmoe_fast_sorted_meta")
    sig = route.get("_gmoe_fast_sorted_sig")
    if not isinstance(meta, dict) or sig is None or sig != meta.get("sig_tuple"):
        return False
    if s is not None and meta.get("s") != int(s):
        return False
    if k is not None and meta.get("k") != int(k):
        return False
    if e_sort is not None and meta.get("e_sort") != int(e_sort):
        return False
    if bool(meta.get("sort_is_compact", False)) != bool(use_active):
        return False
    stamped_sigs = meta.get("sigs")
    if not isinstance(stamped_sigs, dict):
        return False
    for k_name in ("sorted_tok", "sorted_slot", "inv", "offs"):
        if k_name not in stamped_sigs:
            return False
    for k_name in _ROUTE_SIG_KEYS:
        cur_val = route.get(k_name)
        if k_name in stamped_sigs:
            if cur_val is None or _tensor_trust_sig(cur_val) != stamped_sigs[k_name]:
                return False
        elif cur_val is not None:
            return False
    if idx is not None:
        idx_sig = _tensor_trust_sig(idx)
        if idx_sig is None:
            return False
        if use_active:
            if idx_sig != stamped_sigs.get("compact_idx") and idx_sig != stamped_sigs.get("global_idx"):
                return False
        else:
            exp_idx_sig = stamped_sigs.get("flat_idx") or stamped_sigs.get("global_idx") or stamped_sigs.get("idx")
            if exp_idx_sig is None or idx_sig != exp_idx_sig:
                return False
    if use_active:
        if active_experts is None:
            return False
        ae_sig = _tensor_trust_sig(active_experts)
        if ae_sig is None or ae_sig != stamped_sigs.get("active_experts"):
            return False
        if n_pg is not None and meta.get("n_pg") != int(n_pg):
            return False
    if s is not None and k is not None and isinstance(route.get("offs"), torch.Tensor):
        _mark_offs_monotonic(route["offs"], int(s) * int(k))
    return True


def _extract_route_offs(route: dict[str, Any], e_expected: int, dev: torch.device) -> torch.Tensor | None:
    offs_raw = route.get("offs")
    offs_key = "offs"
    if offs_raw is None and "expert_offs" in route:
        offs_raw = route.get("expert_offs")
        offs_key = "expert_offs"
    if offs_raw is None and "sort_offs" in route:
        offs_raw = route.get("sort_offs")
        offs_key = "sort_offs"
    if offs_raw is None:
        return None
    if not isinstance(offs_raw, torch.Tensor):
        raise ValueError(f"route[{offs_key!r}] must be a Tensor, got {type(offs_raw).__name__}")
    if offs_raw.device != dev:
        raise ValueError(f"route[{offs_key!r}].device ({offs_raw.device}) != x.device ({dev})")
    if offs_raw.is_floating_point() or offs_raw.is_complex() or offs_raw.dtype == torch.bool:
        raise ValueError(f"route[{offs_key!r}] must be an integer tensor, got {offs_raw.dtype}")
    offs_r = _resolve_neg_conj(offs_raw)
    if offs_r.ndim != 1:
        raise ValueError(f"route[{offs_key!r}] must be 1D, got shape {tuple(offs_r.shape)}")
    if isinstance(e_expected, int) and isinstance(offs_r.shape[0], int):
        if int(offs_r.shape[0]) == e_expected + 1:
            if dev.type == "cpu" and not _is_fake_or_compiling(offs_r) and int(offs_r[0].item()) != 0:
                raise ValueError(f"route[{offs_key!r}] of length E+1 must have {offs_key}[0] == 0")
            return offs_r[1:]
        if int(offs_r.shape[0]) != e_expected:
            raise ValueError(f"route[{offs_key!r}] expected length {e_expected}, got {tuple(offs_r.shape)}")
    return offs_r


def _aliases_route_tensor(t: torch.Tensor, ref: Any) -> bool:
    if not isinstance(ref, torch.Tensor):
        return False
    if torch.compiler.is_compiling():
        return t is ref
    if t.is_neg() or t.is_conj() or ref.is_neg() or ref.is_conj():
        return False
    if t is ref:
        return True
    if t.device != ref.device or t.dtype != ref.dtype:
        return False
    same_layout = (t.shape == ref.shape and t.stride() == ref.stride()) or (
        t.is_contiguous() and ref.is_contiguous() and t.numel() == ref.numel()
    )
    if not same_layout:
        return False
    if isinstance(t.numel(), int) and int(t.numel()) == 0:
        return False
    try:
        same_storage = (
            getattr(t, "_base", None) is ref
            or getattr(ref, "_base", None) is t
            or int(t.untyped_storage()._cdata) == int(ref.untyped_storage()._cdata)
        )
        return bool(same_storage and t.storage_offset() == ref.storage_offset() and t.numel() == ref.numel())
    except Exception:
        return False


def _resolve_untrusted_source_idx(
    idx: torch.Tensor | None,
    route: dict[str, Any] | None,
    *,
    use_active: bool,
) -> tuple[torch.Tensor | None, bool]:
    """Resolve authoritative source expert IDs when ``route`` is untrusted (or None if sorted-only route)."""
    if route is None:
        return idx, use_active
    meta = route.get("_gmoe_fast_sorted_meta")
    stamped_sigs = meta.get("sigs", {}) if isinstance(meta, dict) else {}
    if idx is not None:
        idx_sig = _tensor_trust_sig(idx)
        # If caller explicitly passed a mutated, negated-view, or distinct idx tensor, honor caller's idx!
        is_unchanged_route_idx = (
            idx_sig is not None
            and (
                idx_sig == stamped_sigs.get("global_idx")
                or idx_sig == stamped_sigs.get("flat_idx")
                or idx_sig == stamped_sigs.get("compact_idx")
                or idx_sig == stamped_sigs.get("idx")
            )
        )
        if not is_unchanged_route_idx:
            is_glob = _aliases_route_tensor(idx, route.get("global_idx")) or _aliases_route_tensor(idx, route.get("flat_idx"))
            return idx, (False if is_glob else use_active)
    if use_active and route.get("compact_idx") is not None:
        return route["compact_idx"], True
    if (not use_active) and route.get("flat_idx") is not None:
        return route["flat_idx"], False
    if (not use_active) and route.get("global_idx") is not None:
        return route["global_idx"], False
    if idx is not None:
        is_glob = _aliases_route_tensor(idx, route.get("global_idx")) or _aliases_route_tensor(idx, route.get("flat_idx"))
        return idx, (False if is_glob else use_active)
    if route.get("idx") is not None:
        return route["idx"], use_active
    if route.get("compact_idx") is not None:
        return route["compact_idx"], use_active
    if route.get("global_idx") is not None:
        return route["global_idx"], False
    if route.get("flat_idx") is not None:
        return route["flat_idx"], False
    return None, use_active


def _validate_route_tile_companions(
    route: dict[str, Any], e_expected, r_expected, dev: torch.device,
) -> None:
    has_te = route.get("tile_expert") is not None
    has_ts = route.get("tile_m_base") is not None
    for tk in ("tile_expert", "tile_m_base", "num_tiles"):
        if tk in route and route[tk] is not None:
            t = route[tk]
            if not isinstance(t, torch.Tensor):
                raise ValueError(f"route[{tk!r}] must be a Tensor, got {type(t).__name__}")
            if t.device != dev:
                raise ValueError(f"route[{tk!r}].device ({t.device}) != x.device ({dev})")
            if t.is_floating_point() or t.is_complex() or t.dtype == torch.bool:
                raise ValueError(f"route[{tk!r}] must be an integer tensor, got {t.dtype}")
    if has_te or has_ts:
        if not (has_te and has_ts):
            raise ValueError("route must provide both 'tile_expert' and 'tile_m_base' together")
        te = _resolve_neg_conj(route["tile_expert"])
        ts = _resolve_neg_conj(route["tile_m_base"])
        if te.ndim != 1 or ts.ndim != 1 or te.shape[0] != ts.shape[0]:
            raise ValueError(
                f"route tile_expert/tile_m_base shape mismatch: {tuple(te.shape)} vs {tuple(ts.shape)}"
            )
        if (
            dev.type == "cpu"
            and not _is_fake_or_compiling(te)
            and isinstance(e_expected, int)
            and isinstance(r_expected, int)
            and int(te.numel()) > 0
        ):
            te64 = te.to(torch.int64)
            ts64 = ts.to(torch.int64)
            if not bool((((te64 == -1) | ((te64 >= 0) & (te64 < e_expected))) & (ts64 >= 0) & (ts64 <= r_expected)).all()):
                raise ValueError("route tile_expert/tile_m_base values out of range for (E, R)")


def _zero_safe_mv(
    mat: torch.Tensor, vec: torch.Tensor, live_mask: torch.Tensor, z_c: torch.Tensor, *, smooth: bool = False,
) -> torch.Tensor:
    """Element-level ``0 * Inf / 0 * NaN -> 0.0`` batched matrix-vector product ``mat [B, M, K] @ vec [B, K]``."""
    if smooth:
        prod = torch.bmm(mat, vec.unsqueeze(-1)).squeeze(-1)
        return torch.where(live_mask.unsqueeze(-1), prod, z_c)
    v_u = vec.unsqueeze(1)
    m_zero = (~live_mask.view(-1, 1, 1)) | (mat == 0.0) | (v_u == 0.0)
    return torch.where(m_zero, z_c.unsqueeze(-1), mat * v_u).sum(dim=-1)


def _zero_safe_mm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Zero-host-sync element-level ``0 * Inf / 0 * NaN -> 0.0`` matrix multiply ``a [M, K] @ b [K, N]``."""
    m, k = int(a.shape[0]), int(a.shape[1])
    n = int(b.shape[1])
    if m == 0 or n == 0 or k == 0:
        return torch.zeros((m, n), device=a.device, dtype=a.dtype)
    if a.device.type == "cpu" and not _is_fake_or_compiling(a) and not _is_fake_or_compiling(b):
        if bool(torch.isfinite(a).all()) and bool(torch.isfinite(b).all()):
            return torch.mm(a, b)
    elem_sz = 8 if a.dtype == torch.float64 else 4
    k_blk = max(1, min(k, (16 * 1024 * 1024) // max(m * n * elem_sz, 1)))
    z = torch.zeros((1, 1, 1), device=a.device, dtype=a.dtype)
    acc = torch.zeros((m, n), device=a.device, dtype=a.dtype)
    for k0 in range(0, k, k_blk):
        ak = a[:, k0 : k0 + k_blk].unsqueeze(2)
        bk = b[k0 : k0 + k_blk, :].unsqueeze(0)
        acc = acc + torch.where((ak == 0.0) | (bk == 0.0), z, ak * bk).sum(dim=1)
    return acc


def _sentinel_safe_exact_fwd(
    x: torch.Tensor,
    gate: torch.Tensor,
    w1x: torch.Tensor,
    w2x: torch.Tensor,
    src: torch.Tensor,
    slot: torch.Tensor,
    inv: torch.Tensor,
    offs: torch.Tensor,
    act: int,
    *,
    save_h: bool = True,
    save_o: bool = False,
) -> tuple[torch.Tensor, ...]:
    """Zero-host-sync, sentinel-NaN-safe & 0*Inf-safe grouped FFN forward (byte-capped / expert-grouped, low temp RAM)."""
    x = _resolve_neg_conj(x)
    gate = _resolve_neg_conj(gate)
    w1x = _resolve_neg_conj(w1x)
    w2x = _resolve_neg_conj(w2x)
    src = _resolve_neg_conj(src)
    slot = _resolve_neg_conj(slot)
    inv = _resolve_neg_conj(inv)
    offs = _resolve_neg_conj(offs)

    s, k = int(gate.shape[0]), int(gate.shape[1])
    e, hw, _d_in = int(w1x.shape[0]), int(w1x.shape[1]), int(w1x.shape[2])
    dout, fdim = int(w2x.shape[1]), int(w2x.shape[2])
    r = int(src.numel())
    dev = x.device
    ac_ctx = torch.amp.autocast(dev.type, enabled=False) if dev.type in ("cuda", "cpu") else _nullcontext()
    with ac_ctx:
        if e == 0 or s == 0 or k == 0 or r == 0:
            z_out = torch.zeros((s, dout), device=dev, dtype=x.dtype)
            h_emp = torch.empty((0, hw), device=dev, dtype=x.dtype)
            if save_o:
                return z_out, h_emp, torch.empty((0, dout), device=dev, dtype=x.dtype)
            return z_out, h_emp
        cdtype = torch.float64 if _has_fp64(x, gate, w1x, w2x) else torch.float32
        ffn_lp = (x.dtype in (torch.bfloat16, torch.float16)) and not _has_fp64(w1x, w2x)
        o_dt = torch.float64 if _has_fp64(x, w1x, w2x) else x.dtype
        offs64_raw = offs.to(torch.int64)
        offs64 = torch.cummax(offs64_raw.clamp(0, r), dim=0).values
        prev_offs = torch.cat((offs64.new_zeros((1,)), offs64[:-1]), dim=0)
        exp_active = offs64 > prev_offs
        nvalid = offs64[-1]

        h_out = torch.zeros((r, hw), device=dev, dtype=x.dtype) if save_h else torch.empty((0, hw), device=dev, dtype=x.dtype)
        o_out = torch.zeros((r, dout), device=dev, dtype=o_dt)
        z_x = torch.zeros((1, 1), device=dev, dtype=x.dtype)
        z_c = torch.zeros((1, 1), device=dev, dtype=cdtype)

        if dev.type == "cpu":
            # Active-expert slice GEMM on CPU: 0 B weight-gather overhead & exact sentinel/unrouted-NaN isolation
            offs_list = offs64.tolist()
            a0 = 0
            for ex, a1_raw in enumerate(offs_list):
                a1 = int(a1_raw)
                if a1 <= a0:
                    a0 = a1
                    continue
                w1_e_t = w1x[ex].to(cdtype).t().contiguous()
                w2_e_t = w2x[ex].to(cdtype).t().contiguous()
                for c0 in range(a0, a1, 512):
                    c1 = min(c0 + 512, a1)
                    src64 = src[c0:c1].to(torch.int64)
                    slot64 = slot[c0:c1].to(torch.int64)
                    valid = (src64 >= 0) & (src64 < s) & (slot64 >= 0) & (slot64 < k)
                    src_safe = torch.where(valid, src64, torch.zeros_like(src64))
                    xs = torch.where(valid.unsqueeze(-1), x.index_select(0, src_safe), z_x).to(cdtype)
                    h_c = torch.where(valid.unsqueeze(-1), _zero_safe_mm(xs, w1_e_t), z_c)
                    if save_h:
                        h_out[c0:c1] = h_c.to(x.dtype)
                    h_f = h_c.to(x.dtype).to(cdtype) if ffn_lp else h_c
                    if act == ACT_SWIGLU:
                        hg, hu = h_f.chunk(2, dim=-1)
                        a_raw = hg * torch.sigmoid(hg) * hu
                    else:
                        rl = torch.where(h_f != h_f, h_f, torch.clamp_min(h_f, 0.0))
                        a_raw = rl * rl
                    a_f = a_raw.to(x.dtype).to(cdtype) if ffn_lp else a_raw
                    o_c = torch.where(valid.unsqueeze(-1), _zero_safe_mm(a_f, w2_e_t), z_c)
                    o_out[c0:c1] = o_c.to(o_dt)
                a0 = a1
        else:
            elem_sz = 8 if cdtype == torch.float64 else 4
            row_w_bytes = max((hw * _d_in + dout * fdim) * elem_sz, 1)
            chunk = max(1, min(512, (64 * 1024 * 1024) // row_w_bytes))
            if e < _cdiv(r, chunk):
                # Zero-host-sync expert-loop when [hw, d_in] is large (avoids multi-GiB per-row weight gather)
                z_w1_e = torch.zeros((1, 1), device=dev, dtype=w1x.dtype)
                z_w2_e = torch.zeros((1, 1), device=dev, dtype=w2x.dtype)
                row_act_bytes = max((hw + fdim + dout + _d_in) * elem_sz, 1)
                r_blk = max(16, min(4096, (32 * 1024 * 1024) // row_act_bytes))
                for r0 in range(0, r, r_blk):
                    r1 = min(r0 + r_blk, r)
                    row_pos = torch.arange(r0, r1, device=dev, dtype=torch.int64)
                    src64 = src[r0:r1].to(torch.int64)
                    slot64 = slot[r0:r1].to(torch.int64)
                    row_e = torch.searchsorted(offs64, row_pos, right=True)
                    valid = (row_pos < nvalid) & (row_e < e) & (src64 >= 0) & (src64 < s) & (slot64 >= 0) & (slot64 < k)
                    src_safe = torch.where(valid, src64, torch.zeros_like(src64))
                    xs_blk = torch.where(valid.unsqueeze(-1), x.index_select(0, src_safe), z_x).to(cdtype)
                    h_blk = h_out[r0:r1] if save_h else None
                    o_blk = o_out[r0:r1]
                    for ex in range(e):
                        m_ex = valid & (row_e == ex)
                        ea = exp_active[ex]
                        w1_e = torch.where(ea, w1x[ex], z_w1_e).to(cdtype)
                        w2_e = torch.where(ea, w2x[ex], z_w2_e).to(cdtype)
                        xs_e = torch.where(m_ex.unsqueeze(-1), xs_blk, z_c)
                        h_c = torch.where(m_ex.unsqueeze(-1), _zero_safe_mm(xs_e, w1_e.t()), z_c)
                        if save_h and h_blk is not None:
                            h_blk = torch.where(m_ex.unsqueeze(-1), h_c.to(x.dtype), h_blk)
                        h_f = h_c.to(x.dtype).to(cdtype) if ffn_lp else h_c
                        if act == ACT_SWIGLU:
                            hg, hu = h_f.chunk(2, dim=-1)
                            a_raw = hg * torch.sigmoid(hg) * hu
                        else:
                            rl = torch.where(h_f != h_f, h_f, torch.clamp_min(h_f, 0.0))
                            a_raw = rl * rl
                        a_f = a_raw.to(x.dtype).to(cdtype) if ffn_lp else a_raw
                        a_e = torch.where(m_ex.unsqueeze(-1), a_f, z_c)
                        o_c = torch.where(m_ex.unsqueeze(-1), _zero_safe_mm(a_e, w2_e.t()), z_c)
                        o_blk = torch.where(m_ex.unsqueeze(-1), o_c.to(o_dt), o_blk)
                    if save_h and h_blk is not None:
                        h_out[r0:r1] = h_blk
                    o_out[r0:r1] = o_blk
            else:
                z_w1_x = torch.zeros((1, 1, 1), device=dev, dtype=w1x.dtype)
                z_w2_x = torch.zeros((1, 1, 1), device=dev, dtype=w2x.dtype)
                for r0 in range(0, r, chunk):
                    r1 = min(r0 + chunk, r)
                    row_pos = torch.arange(r0, r1, device=dev, dtype=torch.int64)
                    src64 = src[r0:r1].to(torch.int64)
                    slot64 = slot[r0:r1].to(torch.int64)
                    row_e = torch.searchsorted(offs64, row_pos, right=True)
                    valid = (row_pos < nvalid) & (row_e < e) & (src64 >= 0) & (src64 < s) & (slot64 >= 0) & (slot64 < k)
                    src_safe = torch.where(valid, src64, torch.zeros_like(src64))
                    e_safe = torch.where(valid, row_e, torch.zeros_like(row_e)).clamp(0, max(e - 1, 0))
                    ea_c = (valid & exp_active.index_select(0, e_safe)).view(-1, 1, 1)

                    xs = torch.where(valid.unsqueeze(-1), x.index_select(0, src_safe), z_x).to(cdtype)
                    w1_c = torch.where(ea_c, w1x.index_select(0, e_safe), z_w1_x).to(cdtype)
                    h_c = _zero_safe_mv(w1_c, xs, valid, z_c)
                    if save_h:
                        h_out[r0:r1] = h_c.to(x.dtype)
                    h_f = h_c.to(x.dtype).to(cdtype) if ffn_lp else h_c
                    if act == ACT_SWIGLU:
                        hg, hu = h_f.chunk(2, dim=-1)
                        a_raw = hg * torch.sigmoid(hg) * hu
                    else:
                        rl = torch.where(h_f != h_f, h_f, torch.clamp_min(h_f, 0.0))
                        a_raw = rl * rl
                    a_f = a_raw.to(x.dtype).to(cdtype) if ffn_lp else a_raw
                    w2_c = torch.where(ea_c, w2x.index_select(0, e_safe), z_w2_x).to(cdtype)
                    o_c = _zero_safe_mv(w2_c, a_f, valid, z_c)
                    o_out[r0:r1] = o_c.to(o_dt)

        out = _fast_combine_impl(o_out, inv, gate, s, k, x.dtype, offs64)
        if save_o:
            return out, h_out, o_out.to(x.dtype)
        return out, h_out


def _sentinel_safe_exact_bwd(
    dout: torch.Tensor,
    x: torch.Tensor,
    gate: torch.Tensor,
    w1x: torch.Tensor,
    w2x: torch.Tensor,
    src: torch.Tensor,
    slot: torch.Tensor,
    offs: torch.Tensor,
    k: int,
    act: int,
    *,
    w1_out_dtype: torch.dtype,
    w2_out_dtype: torch.dtype,
    out_of_place: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Zero-host-sync, sentinel-NaN-safe & element-level 0*NaN/0*Inf-safe grouped FFN backward (byte-capped chunks)."""
    dout = _resolve_neg_conj(dout)
    x = _resolve_neg_conj(x)
    gate = _resolve_neg_conj(gate)
    w1x = _resolve_neg_conj(w1x)
    w2x = _resolve_neg_conj(w2x)
    src = _resolve_neg_conj(src)
    slot = _resolve_neg_conj(slot)
    offs = _resolve_neg_conj(offs)

    s = int(x.shape[0])
    e, hw, d_in = int(w1x.shape[0]), int(w1x.shape[1]), int(w1x.shape[2])
    dout_dim, fdim = int(w2x.shape[1]), int(w2x.shape[2])
    r = int(src.numel())
    dev = x.device
    ac_ctx = torch.amp.autocast(dev.type, enabled=False) if dev.type in ("cuda", "cpu") else _nullcontext()
    with ac_ctx:
        if e == 0 or s == 0 or k == 0 or r == 0:
            return (
                torch.zeros(x.shape, device=dev, dtype=x.dtype),
                torch.zeros(gate.shape, device=dev, dtype=gate.dtype),
                torch.zeros(w1x.shape, device=dev, dtype=w1_out_dtype),
                torch.zeros(w2x.shape, device=dev, dtype=w2_out_dtype),
            )
        cdtype = torch.float64 if _has_fp64(dout, x, gate, w1x, w2x) else torch.float32
        round_out_lp = x.dtype in (torch.bfloat16, torch.float16)
        ffn_lp = round_out_lp and not _has_fp64(w1x, w2x)
        o_dt = torch.float64 if _has_fp64(x, w1x, w2x) else x.dtype
        offs64_raw = offs.to(torch.int64)
        offs64 = torch.cummax(offs64_raw.clamp(0, r), dim=0).values
        prev_offs = torch.cat((offs64.new_zeros((1,)), offs64[:-1]), dim=0)
        exp_active = offs64 > prev_offs
        nvalid = offs64[-1]

        dx_acc = torch.zeros(x.shape, device=dev, dtype=cdtype)
        dg_acc = torch.zeros((s * k,), device=dev, dtype=cdtype)
        dw1_acc = torch.zeros(w1x.shape, device=dev, dtype=cdtype)
        dw2_acc = torch.zeros(w2x.shape, device=dev, dtype=cdtype)
        gf = gate.reshape(s * k).to(cdtype)

        z_x = torch.zeros((1, 1), device=dev, dtype=x.dtype)
        z_dy = torch.zeros((1, 1), device=dev, dtype=dout.dtype)
        z_c = torch.zeros((1, 1), device=dev, dtype=cdtype)
        z_g = torch.zeros((1,), device=dev, dtype=cdtype)
        z_w1_x = torch.zeros((1, 1, 1), device=dev, dtype=w1x.dtype)
        z_w2_x = torch.zeros((1, 1, 1), device=dev, dtype=w2x.dtype)
        z_dw1 = torch.zeros((1, hw, d_in), device=dev, dtype=cdtype)
        z_dw2 = torch.zeros((1, dout_dim, fdim), device=dev, dtype=cdtype)

        elem_sz = 8 if cdtype == torch.float64 else 4
        row_w_bytes = max((hw * d_in + dout_dim * fdim) * elem_sz, 1)
        chunk = max(1, min(512, (64 * 1024 * 1024) // row_w_bytes))

        for r0 in range(0, r, chunk):
            r1 = min(r0 + chunk, r)
            row_pos = torch.arange(r0, r1, device=dev, dtype=torch.int64)
            src64 = src[r0:r1].to(torch.int64)
            slot64 = slot[r0:r1].to(torch.int64)
            row_e = torch.searchsorted(offs64, row_pos, right=True)
            valid = (row_pos < nvalid) & (row_e < e) & (src64 >= 0) & (src64 < s) & (slot64 >= 0) & (slot64 < k)
            src_safe = torch.where(valid, src64, torch.zeros_like(src64))
            slot_safe = torch.where(valid, slot64, torch.zeros_like(slot64))
            gidx_safe = src_safe * k + slot_safe
            e_safe = torch.where(valid, row_e, torch.zeros_like(row_e)).clamp(0, max(e - 1, 0))
            ea_c = (valid & exp_active.index_select(0, e_safe)).view(-1, 1, 1)

            xs = torch.where(valid.unsqueeze(-1), x.index_select(0, src_safe), z_x).to(cdtype)
            dys = torch.where(valid.unsqueeze(-1), dout.index_select(0, src_safe), z_dy).to(cdtype)
            if round_out_lp and dout.dtype == x.dtype:
                dys = dys.to(x.dtype).to(cdtype)
            dy_has_nz = valid if out_of_place else (valid & (dys != 0.0).any(dim=-1))
            gs = torch.where(valid, gf.index_select(0, gidx_safe), z_g)

            w1_c = torch.where(ea_c, w1x.index_select(0, e_safe), z_w1_x).to(cdtype)
            w2_c = torch.where(ea_c, w2x.index_select(0, e_safe), z_w2_x).to(cdtype)
            xs_live = torch.where(dy_has_nz.unsqueeze(-1), xs, z_c)
            hr = _zero_safe_mv(w1_c, xs_live, dy_has_nz, z_c, smooth=out_of_place)
            if ffn_lp:
                hr = hr.to(x.dtype).to(cdtype)
            if act == ACT_SWIGLU:
                hg, hu = hr.chunk(2, dim=-1)
                sig = torch.sigmoid(hg)
                silu = hg * sig
                ar_raw = silu * hu
            else:
                rl = torch.where(hr != hr, hr, torch.clamp_min(hr, 0.0))
                ar_raw = rl * rl
            ar = ar_raw.to(x.dtype).to(cdtype) if ffn_lp else ar_raw
            ar_live = torch.where(dy_has_nz.unsqueeze(-1), ar, z_c)
            w2_for_or = w2_c if out_of_place else torch.where((dys != 0.0).unsqueeze(-1), w2_c, z_dw2)
            or_ = _zero_safe_mv(w2_for_or, ar_live, dy_has_nz, z_c, smooth=out_of_place)
            if o_dt != cdtype:
                or_ = or_.to(o_dt).to(cdtype)

            if out_of_place:
                dg_part = torch.where(valid, (dys * or_).sum(dim=-1), torch.zeros_like(gs))
                dg_acc = dg_acc.index_add(0, gidx_safe, dg_part)
                g_clean = torch.where(valid, gs, torch.zeros_like(gs)).unsqueeze(-1)
                dy_sc = torch.where(valid.unsqueeze(-1), dys * g_clean, torch.zeros_like(dys))
                dar = _zero_safe_mv(w2_c.transpose(1, 2), dy_sc, valid, z_c, smooth=True)
                if act == ACT_SWIGLU:
                    dg_f = hu * (sig * (1.0 + hg * (1.0 - sig)))
                    dhg = torch.where(valid.unsqueeze(-1), dar * dg_f, torch.zeros_like(dar))
                    dhu = torch.where(valid.unsqueeze(-1), dar * silu, torch.zeros_like(dar))
                    dhr = torch.cat((dhg, dhu), dim=-1)
                else:
                    dhr = torch.where(valid.unsqueeze(-1) & (hr > 0.0), dar * (2.0 * rl), torch.zeros_like(dar))
                if ffn_lp:
                    dhr = dhr.to(x.dtype).to(cdtype)
                dxr = _zero_safe_mv(w1_c.transpose(1, 2), dhr, valid, z_c, smooth=True)
                dx_acc = dx_acc.index_add(0, src_safe, dxr)
                dw2_part = torch.where(valid.view(-1, 1, 1), dy_sc.unsqueeze(-1) * ar_live.unsqueeze(1), z_dw2)
                dw1_part = torch.where(valid.view(-1, 1, 1), dhr.unsqueeze(-1) * xs_live.unsqueeze(1), z_dw1)
                dw2_acc = dw2_acc.index_add(0, e_safe, dw2_part)
                dw1_acc = dw1_acc.index_add(0, e_safe, dw1_part)
                continue

            dg_prod = torch.where((~dy_has_nz.unsqueeze(-1)) | (dys == 0.0) | (or_ == 0.0), torch.zeros_like(dys), dys * or_)
            dg_part = torch.where(dy_has_nz, dg_prod.sum(dim=-1), torch.zeros_like(gs))
            dg_acc.index_add_(0, gidx_safe, dg_part)

            live_bwd = dy_has_nz & (gs != 0.0)
            g_clean = torch.where(live_bwd, gs, torch.zeros_like(gs)).unsqueeze(-1)
            dy_sc = torch.where(
                live_bwd.unsqueeze(-1) & (dys != 0.0) & (g_clean != 0.0),
                dys * g_clean,
                torch.zeros_like(dys),
            )
            dar = _zero_safe_mv(w2_c.transpose(1, 2), dy_sc, live_bwd, z_c)
            if act == ACT_SWIGLU:
                dg_f = hu * (sig * (1.0 + hg * (1.0 - sig)))
                dhg = torch.where((~live_bwd.unsqueeze(-1)) | (dar == 0.0) | (dg_f == 0.0), torch.zeros_like(dar), dar * dg_f)
                dhu = torch.where((~live_bwd.unsqueeze(-1)) | (dar == 0.0) | (silu == 0.0), torch.zeros_like(dar), dar * silu)
                dhr = torch.cat((dhg, dhu), dim=-1)
            else:
                dhr = torch.where((~live_bwd.unsqueeze(-1)) | (dar == 0.0) | (hr <= 0.0), torch.zeros_like(dar), dar * (2.0 * rl))
            if ffn_lp:
                dhr = dhr.to(x.dtype).to(cdtype)

            dxr = _zero_safe_mv(w1_c.transpose(1, 2), dhr, live_bwd, z_c)
            dx_acc.index_add_(0, src_safe, dxr)

            dy_u = dy_sc.unsqueeze(-1)
            ar_u = ar_live.unsqueeze(1)
            dw2_part = torch.where((~live_bwd.view(-1, 1, 1)) | (dy_u == 0.0) | (ar_u == 0.0), z_dw2, dy_u * ar_u)
            dh_u = dhr.unsqueeze(-1)
            xs_u = xs_live.unsqueeze(1)
            dw1_part = torch.where((~live_bwd.view(-1, 1, 1)) | (dh_u == 0.0) | (xs_u == 0.0), z_dw1, dh_u * xs_u)
            dw2_acc.index_add_(0, e_safe, dw2_part)
            dw1_acc.index_add_(0, e_safe, dw1_part)

        return (
            dx_acc.to(x.dtype).contiguous(),
            dg_acc.view(s, k).to(gate.dtype).contiguous(),
            dw1_acc.to(w1_out_dtype).contiguous(),
            dw2_acc.to(w2_out_dtype).contiguous(),
        )


# =============================================================================
# Custom Ops: Training Forward & Backward (Drop-In for expert_ffn)
# =============================================================================


@torch.library.custom_op(f"{NS}::fast_expert_ffn_fwd", mutates_args=())
def _fast_expert_ffn_fwd_op(
    x: torch.Tensor,
    idx: torch.Tensor,
    gate: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    act: int,
    use_gluon_fc2: bool,
    save_o: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
           torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    x = _resolve_neg_conj(x)
    idx = _resolve_neg_conj(idx)
    gate = _resolve_neg_conj(gate)
    w1 = _resolve_neg_conj(w1)
    w2 = _resolve_neg_conj(w2)
    s_sym, k_sym, e_sym = _validate_expert_shapes(x, gate, w1, w2, act, idx=idx)
    s, k, e = int(s_sym), int(k_sym), int(e_sym)
    dev = x.device
    dout = int(w2.shape[1])
    if e == 0 or s == 0 or k == 0:
        return (
            torch.zeros((s, dout), device=dev, dtype=x.dtype),
            torch.empty((0, int(w1.shape[1])), device=dev, dtype=x.dtype),
            torch.empty((0, dout), device=dev, dtype=x.dtype),
            torch.empty((0,), device=dev, dtype=torch.int64),
            torch.empty((0,), device=dev, dtype=torch.int32),
            torch.empty((0,), device=dev, dtype=torch.int32),
            torch.empty((0,), device=dev, dtype=torch.int32),
            torch.zeros((e,), device=dev, dtype=torch.int32),
            torch.full((e,), -1, device=dev, dtype=torch.int32),
            torch.zeros((e,), device=dev, dtype=torch.int32),
        )
    w1x = _cast_expert_w_for_x(w1, x.dtype)
    w2x = _cast_expert_w_for_x(w2, x.dtype)
    idx64 = idx.to(torch.int64)
    # Clamp negative OR >= e indices into sentinel bucket e (idx == e is out-of-range! #1549 §4)
    idx_safe = torch.where((idx64 >= 0) & (idx64 < e), idx64, torch.full_like(idx64, e)).to(torch.int32).contiguous()
    perm, src, slot, inv, offs = _try_counting_sort(idx_safe, e)
    r = s * k
    bm = _bm_for_op(x, w1, w2, r, e, gate)
    p_cap = _cdiv(r, 64) + e
    te, ts = build_fast_tile_map(offs, r, bm, p_len=p_cap)
    if not _can_use_fast_bf16(x, w1x, w2x, gate):
        if save_o:
            out, h, o_sv = _sentinel_safe_exact_fwd(x, gate, w1x, w2x, src, slot, inv, offs, act, save_o=True)
        else:
            out, h = _sentinel_safe_exact_fwd(x, gate, w1x, w2x, src, slot, inv, offs, act)
            o_sv = torch.empty((0, dout), device=dev, dtype=x.dtype)
        return (
            out,
            h,
            o_sv,
            perm.contiguous(),
            src.contiguous(),
            slot.contiguous(),
            inv.contiguous(),
            offs.contiguous(),
            te,
            ts,
        )

    with torch.cuda.device(dev):
        xc = _contig_16b(x)
        w1c = _contig_16b(w1x)
        w2c = _contig_16b(w2x)
        p_bm = _cdiv(r, bm) + e
        te_bm, ts_bm = (te[:p_bm], ts[:p_bm]) if p_bm < p_cap else (te, ts)
        nan_flags_fwd = torch.zeros((2,), device=dev, dtype=torch.int32)
        h, a = _launch_fc1(
            xc, src, w1c, offs, te_bm, ts_bm, bm=bm, save_h=True, act=act,
            offs_checked=True, nan_flag=nan_flags_fwd[0:1],
        )
        assert h is not None
        if use_gluon_fc2 and (not save_o) and bm == 128:
            try:
                gm = _import_moe_bench_submodule("kernels.gluon_tcgen05_moe")
                if gm.is_gluon_moe_available(xc.device):
                    tm_gm = gm.gluon_build_tile_map(offs, r, 128)
                    out = gm.gluon_fc2_combine_fwd(
                        a, w2c, offs, src, slot, inv, gate, s, k, tile_map=tm_gm, mode="tma_combine",
                    ).contiguous()
                    o_emp = torch.empty((0, dout), device=dev, dtype=x.dtype)
                    return out, h, o_emp, perm.contiguous(), src.contiguous(), slot.contiguous(), inv.contiguous(), offs.contiguous(), te, ts
            except Exception:
                pass
        o = _launch_grouped_rows(
            a, w2c, offs, te_bm, ts_bm, bm=bm, stride_bk=1, stride_bn=int(w2c.shape[2]),
            n_out=dout, k_dim=int(w2c.shape[2]), offs_checked=True,
            nan_flag=nan_flags_fwd[1:2], zero_tail=bool(save_o),
        )
        out = _fast_combine_impl(o, inv, gate, s, k, xc.dtype, offs, offs_checked=True)
        o_sv = o if save_o else torch.empty((0, dout), device=dev, dtype=x.dtype)
        return out, h, o_sv, perm.contiguous(), src.contiguous(), slot.contiguous(), inv.contiguous(), offs.contiguous(), te, ts


@_fast_expert_ffn_fwd_op.register_fake
def _(x, idx, gate, w1, w2, act, use_gluon_fc2, save_o=False):
    s, k, e = _validate_expert_shapes(x, gate, w1, w2, act, idx=idx)
    if (isinstance(e, int) and e == 0) or (isinstance(k, int) and k == 0):
        r = 0
        p = e
    else:
        r = s * k
        p = _cdiv(r, 64) + e
    dev = x.device
    o_rows = r if save_o else 0
    return (
        torch.empty((s, w2.shape[1]), device=dev, dtype=x.dtype),
        torch.empty((r, w1.shape[1]), device=dev, dtype=x.dtype),
        torch.empty((o_rows, w2.shape[1]), device=dev, dtype=x.dtype),
        torch.empty((r,), device=dev, dtype=torch.int64),
        torch.empty((r,), device=dev, dtype=torch.int32),
        torch.empty((r,), device=dev, dtype=torch.int32),
        torch.empty((r,), device=dev, dtype=torch.int32),
        torch.empty((e,), device=dev, dtype=torch.int32),
        torch.empty((p,), device=dev, dtype=torch.int32),
        torch.empty((p,), device=dev, dtype=torch.int32),
    )


@torch.library.custom_op(f"{NS}::fast_expert_ffn_bwd", mutates_args=())
def _fast_expert_ffn_bwd_op(
    dout: torch.Tensor,
    x: torch.Tensor,
    gate: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    h: torch.Tensor,
    perm: torch.Tensor,
    src: torch.Tensor,
    slot: torch.Tensor,
    inv: torch.Tensor,
    offs: torch.Tensor,
    te: torch.Tensor,
    ts: torch.Tensor,
    k: int,
    act: int,
    o_saved: torch.Tensor | None = None,
    need_dgate: bool = True,
    bijection_checked: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    dout = _resolve_neg_conj(dout)
    x = _resolve_neg_conj(x)
    gate = _resolve_neg_conj(gate)
    w1 = _resolve_neg_conj(w1)
    w2 = _resolve_neg_conj(w2)
    h = _resolve_neg_conj(h)
    perm = _resolve_neg_conj(perm)
    src = _resolve_neg_conj(src)
    slot = _resolve_neg_conj(slot)
    inv = _resolve_neg_conj(inv)
    offs = _resolve_neg_conj(offs)
    te = _resolve_neg_conj(te)
    ts = _resolve_neg_conj(ts)
    o_sv = _resolve_neg_conj(o_saved) if o_saved is not None else None

    s_sym, k_chk, e_sym = _validate_expert_shapes(x, gate, w1, w2, act)
    s, e = int(s_sym), int(e_sym)
    if int(k) != int(k_chk):
        raise ValueError(f"k ({k}) != gate.shape[1] ({k_chk})")
    _validate_presorted_meta(perm, src, slot, inv, offs, s, int(k_chk), e, x.device)
    _validate_bwd_companions(dout, x, w1, w2, h, te, ts, s, int(k_chk), e, gate, o_sv)
    dev = x.device
    if e == 0 or s == 0 or k == 0 or int(h.shape[0]) == 0:
        return (
            torch.zeros(x.shape, device=dev, dtype=x.dtype),
            torch.zeros(gate.shape, device=dev, dtype=gate.dtype),
            torch.zeros(w1.shape, device=dev, dtype=w1.dtype),
            torch.zeros(w2.shape, device=dev, dtype=w2.dtype),
        )
    w1x = _cast_expert_w_for_x(w1, x.dtype)
    w2x = _cast_expert_w_for_x(w2, x.dtype)
    if not _can_use_fast_bf16(x, w1x, w2x, gate) or dout.dtype != x.dtype:
        return _sentinel_safe_exact_bwd(
            dout, x, gate, w1x, w2x, src, slot, offs, k, act,
            w1_out_dtype=w1.dtype, w2_out_dtype=w2.dtype,
        )

    with torch.cuda.device(dev):
        dyc = _contig_16b(dout.to(x.dtype))
        xc = _contig_16b(x)
        w1c = _contig_16b(w1x)
        w2c = _contig_16b(w2x)
        hc = _contig_16b(h)
        r = int(src.numel())
        offs_c = _sanitize_offs_i32(offs, r, checked=bijection_checked)
        src_c = src.contiguous() if (bijection_checked and src.dtype == torch.int32) else _sanitize_src_i32(src, s)
        slot_c = slot.contiguous() if (bijection_checked and slot.dtype == torch.int32) else _sanitize_slot_i32(slot, k)
        bm_fwd = _choose_bm(r, e)
        p_bm = _cdiv(r, bm_fwd) + e
        te_bm = te[:p_bm] if int(te.numel()) > p_bm else te
        ts_bm = ts[:p_bm] if int(ts.numel()) > p_bm else ts
        te64, ts64 = (te_bm, ts_bm) if bm_fwd == 64 else (None, None)
        nan_flags = torch.zeros((5,), device=dev, dtype=torch.int32)

        # 1. High-occupancy BM=64 dau + dAct + direct gate load / src_w2 mask!
        dh, aw, _dg_unused, src_w2 = _launch_dau_bwd(
            dyc, src_c, slot_c, w2c, offs_c, hc, gate, s, k, act,
            te64=te64, ts64=ts64, compute_dgate=False, checked=True, aw_flag=nan_flags[4:5],
        )
        # 2. Exact BF16-rounded FC2 dgate parity (<dy[tok], o_bf16[inv[tok, j]]>, #1813 #3b) — reuses saved o!
        if not need_dgate:
            dgate_f32 = torch.zeros((s, k), device=dev, dtype=torch.float32)
        elif o_sv is not None and int(o_sv.shape[0]) == r:
            if bijection_checked:
                dgate_f32 = _launch_dgate_from_inv(dyc, o_sv, inv, offs_c, s, k, checked=True)
            else:
                dgate_f32 = _launch_dgate_dot_o(dyc, o_sv, src_c, slot_c, offs_c, s, k, checked=True)
        else:
            a_bf16 = _launch_act_from_h(hc, act)
            o_bf16 = _launch_grouped_rows(
                a_bf16, w2c, offs_c, te_bm, ts_bm, bm=bm_fwd, stride_bk=1, stride_bn=int(w2c.shape[2]),
                n_out=int(w2c.shape[1]), k_dim=int(w2c.shape[2]), offs_checked=True, nan_flag=nan_flags[3:4],
            )
            if bijection_checked:
                dgate_f32 = _launch_dgate_from_inv(dyc, o_bf16, inv, offs_c, s, k, checked=True)
            else:
                dgate_f32 = _launch_dgate_dot_o(dyc, o_bf16, src_c, slot_c, offs_c, s, k, checked=True)
        # 3. Exact-dividing zero-padding wgrad2 (directly writes w2.dtype -> BF16 when live weights are BF16!)
        dw2 = _launch_wgrad(
            dyc, aw, offs_c, e, src_a=src_w2, out_dtype=w2.dtype,
            offs_checked=True, src_checked=True, nan_flag=nan_flags[0:1],
        )
        _launch_repair_aw_wgrad2(dyc, hc, gate, src_c, slot_c, offs_c, dw2, nan_flags[4:5], s, k, act)
        # 4. Exact-dividing dgrad_fc1 + full-D deterministic combine
        dxs = _launch_grouped_rows(
            dh, w1c, offs_c, te_bm, ts_bm, bm=bm_fwd, stride_bk=int(w1c.shape[2]), stride_bn=1,
            n_out=int(w1c.shape[2]), k_dim=int(w1c.shape[1]), offs_checked=True, nan_flag=nan_flags[1:2],
        )
        dx = _fast_combine_impl(dxs, inv, None, s, k, xc.dtype, offs_c, offs_checked=True)
        # 5. Exact-dividing zero-padding wgrad1 (src_b=src_w2 masks dead/sentinel/gr==0/dy==0 rows so 0*Inf never occurs!)
        dw1 = _launch_wgrad(
            dh, xc, offs_c, e, src_b=src_w2, out_dtype=w1.dtype,
            offs_checked=True, src_checked=True, nan_flag=nan_flags[2:3],
        )
        return dx, dgate_f32.to(gate.dtype).contiguous(), dw1, dw2


@_fast_expert_ffn_bwd_op.register_fake
def _(dout, x, gate, w1, w2, h, perm, src, slot, inv, offs, te, ts, k, act, o_saved=None, need_dgate=True, bijection_checked=False):
    s, k_chk, e = _validate_expert_shapes(x, gate, w1, w2, act)
    if k != k_chk:
        raise ValueError(f"k ({k}) != gate.shape[1] ({k_chk})")
    _validate_presorted_meta(perm, src, slot, inv, offs, s, k_chk, e, x.device)
    _validate_bwd_companions(dout, x, w1, w2, h, te, ts, s, k_chk, e, gate, o_saved)
    return (
        torch.empty(x.shape, device=x.device, dtype=x.dtype),
        torch.empty(gate.shape, device=gate.device, dtype=gate.dtype),
        torch.empty(w1.shape, device=w1.device, dtype=w1.dtype),
        torch.empty(w2.shape, device=w2.device, dtype=w2.dtype),
    )


def _ffn_bwd_op_setup_ctx(ctx, inputs, output):
    dout, x, gate, w1, w2, _h, _perm, src, slot, _inv, offs, _te, _ts, k, act, _osv, need_dg, *_ = inputs
    ctx.set_materialize_grads(False)
    ctx.save_for_backward(dout, x, gate, w1, w2, src, slot, offs)
    ctx.k = int(k)
    ctx.act = int(act)
    ctx.need_dgate = bool(need_dg)


def _ffn_bwd_op_bwd(ctx, d_dx, d_dg, d_dw1, d_dw2):
    if d_dx is None and d_dg is None and d_dw1 is None and d_dw2 is None:
        return (None,) * 18
    dout, x, gate, w1, w2, src, slot, offs = ctx.saved_tensors
    req_flags = [bool(ctx.needs_input_grad[i]) for i in range(5)]
    if not any(req_flags):
        return (None,) * 18
    with torch.enable_grad():
        ins = [
            t.detach().requires_grad_(req)
            for t, req in zip((dout, x, gate, w1, w2), req_flags)
        ]
        dout_d, x_d, gate_d, w1_d, w2_d = ins
        w1x_d = _cast_expert_w_for_x(w1_d, x_d.dtype)
        w2x_d = _cast_expert_w_for_x(w2_d, x_d.dtype)
        dx_r, dg_r, dw1_r, dw2_r = _sentinel_safe_exact_bwd(
            dout_d, x_d, gate_d, w1x_d, w2x_d, src, slot, offs, ctx.k, ctx.act,
            w1_out_dtype=w1_d.dtype, w2_out_dtype=w2_d.dtype, out_of_place=True,
        )
        outs_live = []
        gouts_live = []
        for o_t, go_t, keep in (
            (dx_r, d_dx, True),
            (dg_r, d_dg, ctx.need_dgate),
            (dw1_r, d_dw1, True),
            (dw2_r, d_dw2, True),
        ):
            if keep and go_t is not None and o_t.requires_grad:
                outs_live.append(o_t)
                gouts_live.append(go_t)
        req_ins = [t for t, req in zip(ins, req_flags) if req]
        if outs_live and req_ins:
            grads = torch.autograd.grad(
                outs_live, req_ins, gouts_live,
                create_graph=torch.is_grad_enabled(), allow_unused=True,
            )
        else:
            grads = (None,) * len(req_ins)
    it = iter(grads)
    out_grads = [(next(it) if req else None) for req in req_flags]
    out_grads = [
        (torch.zeros_like(ref) if (req and g is None) else g)
        for g, ref, req in zip(out_grads, (dout, x, gate, w1, w2), req_flags)
    ]
    return (*out_grads, *([None] * 13))


_fast_expert_ffn_bwd_op.register_autograd(_ffn_bwd_op_bwd, setup_context=_ffn_bwd_op_setup_ctx)


def _ffn_setup_ctx(ctx, inputs, output):
    x, idx, gate, w1, w2, act, *_rest = inputs
    _, h, o_sv, perm, src, slot, inv, offs, te, ts = output
    ctx.mark_non_differentiable(h, o_sv, perm, src, slot, inv, offs, te, ts)
    ctx.set_materialize_grads(False)
    ctx.save_for_backward(x, gate, w1, w2, h, o_sv, perm, src, slot, inv, offs, te, ts)
    ctx.k = int(idx.shape[1])
    ctx.act = int(act)


def _ffn_bwd(ctx, dout, *_rest):
    x, gate, w1, w2, h, o_sv, perm, src, slot, inv, offs, te, ts = ctx.saved_tensors
    if dout is None:
        return (None,) * 8
    need_dg = bool(ctx.needs_input_grad[2])
    dx, dgate, dw1, dw2 = _fast_expert_ffn_bwd_op(
        dout, x, gate, w1, w2, h, perm, src, slot, inv, offs, te, ts, ctx.k, ctx.act, o_sv, need_dg, True,
    )
    return dx, None, (dgate if need_dg else None), dw1, dw2, None, None, None


_fast_expert_ffn_fwd_op.register_autograd(_ffn_bwd, setup_context=_ffn_setup_ctx)

# Public AutocastCUDA & AutocastCPU registrations (FP64-preserving)
_AUTOCAST_LIB = torch.library.Library(NS, "IMPL")


def _ac_cast(t: torch.Tensor, dt: torch.dtype) -> torch.Tensor:
    return t.to(dt) if t.dtype in (torch.float16, torch.bfloat16, torch.float32) else t


def _ac_gate(t: torch.Tensor) -> torch.Tensor:
    return t.float() if t.dtype in (torch.float16, torch.bfloat16) else t


def _make_ffn_autocast_impls(dev_type: str):
    def _ac_ffn_fwd(x, idx, gate, w1, w2, act, use_gluon_fc2, save_o=False):
        dt = torch.get_autocast_dtype(dev_type)
        with torch.amp.autocast(dev_type, enabled=False):
            return _fast_expert_ffn_fwd_op(
                _ac_cast(x, dt), idx, _ac_gate(gate),
                _ac_cast(w1, dt), _ac_cast(w2, dt), act, use_gluon_fc2, save_o,
            )

    def _ac_ffn_bwd(
        dout, x, gate, w1, w2, h, perm, src, slot, inv, offs, te, ts, k, act,
        o_saved=None, need_dgate=True, bijection_checked=False,
    ):
        with torch.amp.autocast(dev_type, enabled=False):
            return _fast_expert_ffn_bwd_op(
                dout, x, gate, w1, w2, h, perm, src, slot, inv, offs, te, ts, k, act,
                o_saved, need_dgate, bijection_checked,
            )

    def _ac_combine_fwd(o, inv, gate, has_gate, s, k, out_dtype_code, offs, has_offs):
        with torch.amp.autocast(dev_type, enabled=False):
            return _fast_combine_fwd_op(o, inv, gate, has_gate, s, k, out_dtype_code, offs, has_offs)

    def _ac_combine_bwd(dout, o, inv, gate, has_gate, s, k, offs, has_offs, need_do, need_dgate):
        with torch.amp.autocast(dev_type, enabled=False):
            return _fast_combine_bwd_op(dout, o, inv, gate, has_gate, s, k, offs, has_offs, need_do, need_dgate)

    return _ac_ffn_fwd, _ac_ffn_bwd, _ac_combine_fwd, _ac_combine_bwd


for _ac_dev, _ac_key in (("cuda", "AutocastCUDA"), ("cpu", "AutocastCPU")):
    _ef_ac, _eb_ac, _cf_ac, _cb_ac = _make_ffn_autocast_impls(_ac_dev)
    _AUTOCAST_LIB.impl("fast_expert_ffn_fwd", _ef_ac, _ac_key)
    _AUTOCAST_LIB.impl("fast_expert_ffn_bwd", _eb_ac, _ac_key)
    _AUTOCAST_LIB.impl("fast_combine_fwd", _cf_ac, _ac_key)
    _AUTOCAST_LIB.impl("fast_combine_bwd", _cb_ac, _ac_key)


# =============================================================================
# Public APIs: Training + Zero-Copy GMoE-FS & Decode Inference
# =============================================================================


@torch.library.custom_op(f"{NS}::fast_expert_ffn_presorted_fwd", mutates_args=())
def _fast_expert_ffn_presorted_fwd_op(
    x: torch.Tensor,
    gate: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    perm: torch.Tensor,
    src: torch.Tensor,
    slot: torch.Tensor,
    inv: torch.Tensor,
    offs: torch.Tensor,
    act: int,
    use_gluon_fc2: bool,
    save_o: bool = False,
    bijection_checked: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single-sort training forward reusing caller-supplied counting-sort metadata (zero double-sort, #1197!)."""
    x = _resolve_neg_conj(x)
    gate = _resolve_neg_conj(gate)
    w1 = _resolve_neg_conj(w1)
    w2 = _resolve_neg_conj(w2)
    perm = _resolve_neg_conj(perm)
    src = _resolve_neg_conj(src)
    slot = _resolve_neg_conj(slot)
    inv = _resolve_neg_conj(inv)
    offs = _resolve_neg_conj(offs)

    s_sym, k_sym, e_sym = _validate_expert_shapes(x, gate, w1, w2, act)
    s, k, e = int(s_sym), int(k_sym), int(e_sym)
    _validate_presorted_meta(perm, src, slot, inv, offs, s, k, e, x.device)
    dev = x.device
    dout = int(w2.shape[1])
    if e == 0 or s == 0 or k == 0:
        return (
            torch.zeros((s, dout), device=dev, dtype=x.dtype),
            torch.empty((0, int(w1.shape[1])), device=dev, dtype=x.dtype),
            torch.empty((0, dout), device=dev, dtype=x.dtype),
            torch.full((e,), -1, device=dev, dtype=torch.int32),
            torch.zeros((e,), device=dev, dtype=torch.int32),
        )
    w1x = _cast_expert_w_for_x(w1, x.dtype)
    w2x = _cast_expert_w_for_x(w2, x.dtype)
    r = s * k
    bm = _bm_for_op(x, w1, w2, r, e, gate)
    p_cap = _cdiv(r, 64) + e
    te, ts = build_fast_tile_map(offs, r, bm, p_len=p_cap)
    if not _can_use_fast_bf16(x, w1x, w2x, gate):
        if save_o:
            out, h, o_sv = _sentinel_safe_exact_fwd(x, gate, w1x, w2x, src, slot, inv, offs, act, save_o=True)
        else:
            out, h = _sentinel_safe_exact_fwd(x, gate, w1x, w2x, src, slot, inv, offs, act)
            o_sv = torch.empty((0, dout), device=dev, dtype=x.dtype)
        return out, h, o_sv, te, ts

    with torch.cuda.device(dev):
        xc = _contig_16b(x)
        w1c = _contig_16b(w1x)
        w2c = _contig_16b(w2x)
        offs_c = _sanitize_offs_i32(offs, r, checked=bijection_checked)
        p_bm = _cdiv(r, bm) + e
        te_bm, ts_bm = (te[:p_bm], ts[:p_bm]) if p_bm < p_cap else (te, ts)
        nan_flags_pf = torch.zeros((2,), device=dev, dtype=torch.int32)
        h, a = _launch_fc1(
            xc, src, w1c, offs_c, te_bm, ts_bm, bm=bm, save_h=True, act=act,
            offs_checked=True, nan_flag=nan_flags_pf[0:1],
        )
        assert h is not None
        if use_gluon_fc2 and (not save_o) and bm == 128 and (bijection_checked or _is_offs_monotonic(offs, r)):
            try:
                gm = _import_moe_bench_submodule("kernels.gluon_tcgen05_moe")
                if gm.is_gluon_moe_available(xc.device):
                    tm_gm = gm.gluon_build_tile_map(offs_c, r, 128)
                    out = gm.gluon_fc2_combine_fwd(
                        a, w2c, offs_c, src, slot, inv, gate, s, k, tile_map=tm_gm, mode="tma_combine",
                    ).contiguous()
                    return out, h, torch.empty((0, dout), device=dev, dtype=x.dtype), te, ts
            except Exception:
                pass
        o = _launch_grouped_rows(
            a, w2c, offs_c, te_bm, ts_bm, bm=bm, stride_bk=1, stride_bn=int(w2c.shape[2]),
            n_out=dout, k_dim=int(w2c.shape[2]), offs_checked=True,
            nan_flag=nan_flags_pf[1:2], zero_tail=bool(save_o),
        )
        out = _fast_combine_impl(o, inv, gate, s, k, xc.dtype, offs_c, offs_checked=True)
        o_sv = o if save_o else torch.empty((0, dout), device=dev, dtype=x.dtype)
        return out, h, o_sv, te, ts


@_fast_expert_ffn_presorted_fwd_op.register_fake
def _(x, gate, w1, w2, perm, src, slot, inv, offs, act, use_gluon_fc2, save_o=False, bijection_checked=False):
    s, k, e = _validate_expert_shapes(x, gate, w1, w2, act)
    _validate_presorted_meta(perm, src, slot, inv, offs, s, k, e, x.device)
    if (isinstance(e, int) and e == 0) or (isinstance(k, int) and k == 0):
        r = 0
        p = e
    else:
        r = s * k
        p = _cdiv(r, 64) + e
    dev = x.device
    o_rows = r if save_o else 0
    return (
        torch.empty((s, w2.shape[1]), device=dev, dtype=x.dtype),
        torch.empty((r, w1.shape[1]), device=dev, dtype=x.dtype),
        torch.empty((o_rows, w2.shape[1]), device=dev, dtype=x.dtype),
        torch.empty((p,), device=dev, dtype=torch.int32),
        torch.empty((p,), device=dev, dtype=torch.int32),
    )


def _presorted_setup_ctx(ctx, inputs, output):
    x, gate, w1, w2, perm, src, slot, inv, offs, act, _ug, _svo, *rest = inputs
    _, h, o_sv, te, ts = output
    ctx.mark_non_differentiable(h, o_sv, te, ts)
    ctx.set_materialize_grads(False)
    ctx.save_for_backward(x, gate, w1, w2, h, o_sv, perm, src, slot, inv, offs, te, ts)
    ctx.k = int(gate.shape[1])
    ctx.act = int(act)
    ctx.bijection_checked = bool(rest[0]) if rest else False


def _presorted_bwd(ctx, dout, *_rest):
    x, gate, w1, w2, h, o_sv, perm, src, slot, inv, offs, te, ts = ctx.saved_tensors
    if dout is None:
        return (None,) * 13
    need_dg = bool(ctx.needs_input_grad[1])
    dx, dgate, dw1, dw2 = _fast_expert_ffn_bwd_op(
        dout, x, gate, w1, w2, h, perm, src, slot, inv, offs, te, ts, ctx.k, ctx.act,
        o_sv, need_dg, ctx.bijection_checked,
    )
    return dx, (dgate if need_dg else None), dw1, dw2, None, None, None, None, None, None, None, None, None


_fast_expert_ffn_presorted_fwd_op.register_autograd(_presorted_bwd, setup_context=_presorted_setup_ctx)


def _make_presorted_autocast_impl(dev_type: str):
    def _ac_presorted_fwd(x, gate, w1, w2, perm, src, slot, inv, offs, act, use_gluon_fc2, save_o=False, bijection_checked=False):
        dt = torch.get_autocast_dtype(dev_type)
        with torch.amp.autocast(dev_type, enabled=False):
            return _fast_expert_ffn_presorted_fwd_op(
                _ac_cast(x, dt), _ac_gate(gate),
                _ac_cast(w1, dt), _ac_cast(w2, dt), perm, src, slot, inv, offs, act,
                use_gluon_fc2, save_o, bijection_checked,
            )

    return _ac_presorted_fwd


for _ac_dev, _ac_key in (("cuda", "AutocastCUDA"), ("cpu", "AutocastCPU")):
    _AUTOCAST_LIB.impl("fast_expert_ffn_presorted_fwd", _make_presorted_autocast_impl(_ac_dev), _ac_key)


def fast_expert_ffn(
    x: torch.Tensor,
    idx: torch.Tensor | None,
    gate: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    act: str | int = "swiglu",
    *,
    use_gluon_fc2: bool = False,
    use_gluon_experts: bool = False,
    presorted_route: dict[str, torch.Tensor] | None = None,
    _internal_fresh_route: bool = False,
) -> torch.Tensor:
    """Drop-in accelerated replacement for ``expert_ops.expert_ffn`` (SwiGLU & ReLU^2, sentinel-safe).

    When ``presorted_route`` carries a verified ``_gmoe_fast_sorted_sig`` (or sorted-only metadata), skips
    sorting (eliminating double-sort per #1197!); when untrusted alongside source indices, rebuilds cleanly.
    """
    if isinstance(act, str):
        if act not in ACTS:
            raise ValueError(f"Unsupported activation {act!r}; expected one of {tuple(ACTS)}")
        a = ACTS[act]
    else:
        a = int(act)

    x_r = _resolve_neg_conj(x)
    gate_r = _resolve_neg_conj(gate)
    w1_r = _resolve_neg_conj(w1)
    w2_r = _resolve_neg_conj(w2)
    idx_r = _resolve_neg_conj(idx) if idx is not None else None

    has_offs_key = presorted_route is not None and any(
        presorted_route.get(ok) is not None for ok in ("offs", "expert_offs", "sort_offs")
    )
    has_presorted_keys = (
        presorted_route is not None
        and has_offs_key
        and all(presorted_route.get(k_name) is not None for k_name in ("perm", "sorted_tok", "sorted_slot", "inv"))
    )
    idx_from_route, _ = (
        _resolve_untrusted_source_idx(None, presorted_route, use_active=False)
        if (idx_r is None and presorted_route is not None)
        else (None, False)
    )
    if idx_r is None and not has_presorted_keys and idx_from_route is None:
        raise ValueError("fast_expert_ffn requires idx when presorted_route is not provided")

    idx_for_shape = idx_r if idx_r is not None else (_resolve_neg_conj(idx_from_route) if idx_from_route is not None else None)
    s, k, e = _validate_expert_shapes(x_r, gate_r, w1_r, w2_r, a, idx=idx_for_shape)

    trusted_presorted = bool(
        has_presorted_keys
        and (
            _internal_fresh_route
            or (
                isinstance(s, int)
                and isinstance(k, int)
                and isinstance(e, int)
                and _is_trusted_sorted_route(
                    presorted_route, s=int(s), k=int(k), e_sort=int(e), idx=idx, use_active=False,
                )
            )
        )
    )

    use_presorted = False
    offs_pr: torch.Tensor | None = None
    if trusted_presorted:
        assert presorted_route is not None
        offs_pr = presorted_route["offs"]
        use_presorted = True
    elif has_presorted_keys:
        assert presorted_route is not None
        idx_untrusted, _ = _resolve_untrusted_source_idx(idx, presorted_route, use_active=False)
        if idx_untrusted is not None:
            # Untrusted / mutated presorted_route with source indices available -> rebuild from source IDs (#1716 #1)!
            idx_r = _resolve_neg_conj(idx_untrusted)
            _validate_expert_shapes(x_r, gate_r, w1_r, w2_r, a, idx=idx_r)
            use_presorted = False
        else:
            offs_pr = _extract_route_offs(presorted_route, e, x_r.device)
            assert offs_pr is not None
            _validate_route_tile_companions(presorted_route, e, s * k, x_r.device)
            _validate_presorted_meta(
                presorted_route["perm"],
                presorted_route["sorted_tok"],
                presorted_route["sorted_slot"],
                presorted_route["inv"],
                offs_pr,
                s, k, e, x_r.device,
            )
            use_presorted = True
    elif idx_r is None and idx_from_route is not None:
        idx_r = _resolve_neg_conj(idx_from_route)
        _validate_expert_shapes(x_r, gate_r, w1_r, w2_r, a, idx=idx_r)

    if isinstance(e, int) and e == 0:
        tie = x_r[:0].sum() + gate_r[:0].sum() + w1_r.sum() * 0.0 + w2_r.sum() * 0.0
        return torch.zeros((s, w2_r.shape[1]), device=x_r.device, dtype=x_r.dtype) + tie.to(x_r.dtype)
    if (
        use_gluon_experts
        and x_r.is_cuda
        and not _is_fake_or_compiling(x_r)
        and torch.cuda.is_available()
        and not _is_capturing(x_r.device)
        and x_r.dtype == torch.bfloat16
        and w1_r.dtype == torch.bfloat16
        and w2_r.dtype == torch.bfloat16
        and gate_r.dtype != torch.float64
        and isinstance(w1_r.shape[2], int)
        and isinstance(w2_r.shape[1], int)
        and isinstance(w2_r.shape[2], int)
        and (trusted_presorted or (not use_presorted and idx_r is not None))
    ):
        d_in = int(w1_r.shape[2])
        dout, fdim = int(w2_r.shape[1]), int(w2_r.shape[2])
        if (
            64 <= d_in <= 256
            and 64 <= dout <= 256
            and fdim >= 64
            and (d_in % 16 == 0)
            and (fdim % 64 == 0)
            and (dout % 64 == 0)
        ):
            gm = _import_moe_bench_submodule("kernels.gluon_tcgen05_moe")
            with torch.cuda.device(x_r.device):
                if gm.is_gluon_moe_available(x_r.device):
                    if trusted_presorted:
                        return gm.gluon_expert_ffn(x_r, None, gate_r, w1_r, w2_r, act=a, route=presorted_route)
                    assert idx_r is not None
                    idx64 = idx_r.to(torch.int64)
                    idx_gm = torch.where((idx64 >= 0) & (idx64 < e), idx64, torch.full_like(idx64, -1)).to(torch.int32).contiguous()
                    return gm.gluon_expert_ffn(x_r, idx_gm, gate_r, w1_r, w2_r, act=a)
    save_o = bool(
        torch.is_grad_enabled()
        and gate_r.requires_grad
        and x_r.is_cuda
        and (not _has_fp64(x_r, w1_r, w2_r, gate_r))
        and _aligned_bf16_dims(w1_r, w2_r)
        and not (
            isinstance(s, int)
            and isinstance(k, int)
            and isinstance(w2_r.shape[1], int)
            and int(s) * int(k) * int(w2_r.shape[1]) > 512 * 1024 * 1024
        )
    )
    if use_presorted:
        assert presorted_route is not None and offs_pr is not None
        if trusted_presorted:
            perm_p = _resolve_neg_conj(presorted_route["perm"]).contiguous()
            src_p = _resolve_neg_conj(presorted_route["sorted_tok"]).contiguous()
            slot_p = _resolve_neg_conj(presorted_route["sorted_slot"]).contiguous()
            inv_p = _resolve_neg_conj(presorted_route["inv"]).contiguous()
            offs_p = _resolve_neg_conj(offs_pr).contiguous()
        else:
            perm_p, src_p, slot_p, inv_p, offs_p = _canonicalize_presorted_meta(
                presorted_route["perm"],
                presorted_route["sorted_tok"],
                presorted_route["sorted_slot"],
                offs_pr,
                s,
                k,
                s * k,
                inv=presorted_route["inv"],
            )
        return _fast_expert_ffn_presorted_fwd_op(
            x_r.contiguous(), gate_r.contiguous(), w1_r.contiguous(), w2_r.contiguous(),
            perm_p, src_p, slot_p, inv_p, offs_p,
            a, bool(use_gluon_fc2), save_o, True,
        )[0]
    assert idx_r is not None
    idx64 = idx_r.to(torch.int64)
    idx_safe = torch.where((idx64 >= 0) & (idx64 < e), idx64, torch.full_like(idx64, e)).to(torch.int32).contiguous()
    return _fast_expert_ffn_fwd_op(
        x_r.contiguous(), idx_safe, gate_r.contiguous(), w1_r.contiguous(), w2_r.contiguous(), a, bool(use_gluon_fc2), save_o,
    )[0]


def _reconstruct_idx_from_route(
    route: dict[str, torch.Tensor], s, k, e_expected, dev: torch.device,
) -> torch.Tensor | None:
    """Device-only, SymInt-safe reconstruction of [S, K] expert ids from sorted route metadata (0 host syncs)."""
    r = s * k
    offs_r = _extract_route_offs(route, e_expected, dev)
    if offs_r is None:
        return None
    if isinstance(offs_r.shape[0], int) and int(offs_r.shape[0]) == 0:
        return torch.full((s, k), -1, device=dev, dtype=torch.int64)
    has_inv = "inv" in route and route["inv"] is not None
    has_st = "sorted_tok" in route and route["sorted_tok"] is not None
    has_ss = "sorted_slot" in route and route["sorted_slot"] is not None
    if has_st and (has_inv or has_ss):
        _p_c, _src_c, _ss_c, inv_c, offs_c = _canonicalize_presorted_meta(
            route.get("perm"),
            route["sorted_tok"],
            route.get("sorted_slot"),
            offs_r,
            s,
            k,
            r,
            inv=route.get("inv"),
        )
        offs64 = offs_c.to(dev, dtype=torch.int64).contiguous()
        e_cnt = offs64.shape[0]
        inv64 = inv_c.to(dev, dtype=torch.int64).reshape(s, k)
        nvalid = offs64[-1]
        valid_inv = (inv64 >= 0) & (inv64 < nvalid) & (inv64 < r)
        ex_id = torch.searchsorted(offs64, inv64.clamp_min(0), right=True)
        return torch.where(valid_inv & (ex_id < e_cnt), ex_id, torch.full_like(inv64, -1))
    if has_inv:
        offs_c = _sanitize_offs_i32(offs_r, r)
        offs64 = offs_c.to(dev, dtype=torch.int64).contiguous()
        e_cnt = offs64.shape[0]
        nvalid = offs64[-1]
        inv64 = _resolve_neg_conj(route["inv"]).to(dev, dtype=torch.int64).reshape(s, k)
        valid_inv = (inv64 >= 0) & (inv64 < nvalid) & (inv64 < r)
        # Enforce uniqueness across inv-only route slots
        r_idx = torch.arange(r, device=dev, dtype=torch.int64)
        inv_flat = inv64.reshape(-1)
        pos = torch.where(valid_inv.reshape(-1), inv_flat, torch.full_like(r_idx, r))
        owner_buf = torch.full((r + 1,), -1, device=dev, dtype=torch.int64).scatter(0, pos, r_idx)
        uniq = valid_inv.reshape(-1) & (owner_buf.gather(0, pos) == r_idx)
        ex_id = torch.searchsorted(offs64, inv64.clamp_min(0), right=True)
        return torch.where(uniq.view(s, k) & (ex_id < e_cnt), ex_id, torch.full_like(inv64, -1))
    return None


def _validate_infer_route_dict(
    route: dict[str, Any],
    s,
    k,
    r,
    e_sort,
    dev: torch.device,
    *,
    check_sorted: bool = True,
) -> torch.Tensor | None:
    for rk in (
        "sorted_tok",
        "sorted_slot",
        "inv",
        "offs",
        "expert_offs",
        "sort_offs",
        "perm",
        "compact_idx",
        "global_idx",
        "flat_idx",
        "idx",
        "tile_expert",
        "tile_m_base",
        "num_tiles",
    ):
        if rk in route and route[rk] is not None:
            t = route[rk]
            if not isinstance(t, torch.Tensor):
                raise ValueError(f"route[{rk!r}] must be a Tensor, got {type(t).__name__}")
            if t.device != dev:
                raise ValueError(f"route[{rk!r}].device ({t.device}) != x.device ({dev})")
            if t.is_floating_point() or t.is_complex() or t.dtype == torch.bool:
                raise ValueError(f"route[{rk!r}] must be an integer tensor, got {t.dtype}")
    if not check_sorted:
        return None
    _validate_route_tile_companions(route, e_sort, r, dev)
    for rk in ("sorted_tok", "sorted_slot", "perm"):
        if rk in route and route[rk] is not None:
            if route[rk].ndim != 1 or route[rk].shape[0] != r:
                raise ValueError(f"route[{rk!r}] expected shape ({r},), got {tuple(route[rk].shape)}")
    if "inv" in route and route["inv"] is not None:
        if route["inv"].ndim not in (1, 2) or route["inv"].numel() != r:
            raise ValueError(f"route['inv'] expected numel {r}, got shape {tuple(route['inv'].shape)}")
    offs_r = _extract_route_offs(route, e_sort, dev)
    if (
        offs_r is not None
        and dev.type == "cpu"
        and not _is_fake_or_compiling(offs_r)
        and isinstance(e_sort, int)
        and isinstance(r, int)
        and isinstance(s, int)
        and isinstance(k, int)
    ):
        if e_sort > 0:
            o64 = offs_r.to(torch.int64)
            prev64 = torch.cat((o64.new_zeros((1,)), o64[:-1]), dim=0)
            if not bool(((o64 >= 0) & (o64 <= r) & (o64 >= prev64)).all()):
                raise ValueError("route['offs'] must be monotonic non-decreasing within [0, R]")
            nval = int(o64[-1].item())
        else:
            nval = 0
        if r > 0 and route.get("inv") is not None and route.get("sorted_tok") is None:
            i64_only = _resolve_neg_conj(route["inv"]).reshape(-1).to(torch.int64)
            if not bool(((i64_only >= -1) & (i64_only < r)).all()):
                raise ValueError(f"route inv must lie in [-1, {r})")
        if r > 0 and route.get("inv") is not None and route.get("sorted_tok") is not None:
            i64 = _resolve_neg_conj(route["inv"]).reshape(-1).to(torch.int64)
            st64 = _resolve_neg_conj(route["sorted_tok"]).reshape(-1).to(torch.int64)
            ss64 = (
                _resolve_neg_conj(route["sorted_slot"]).reshape(-1).to(torch.int64)
                if route.get("sorted_slot") is not None
                else None
            )
            r_ar = torch.arange(r, dtype=torch.int64)
            live = r_ar < nval
            if bool(live.any()):
                in_rng = (st64 >= 0) & (st64 < s)
                if ss64 is not None:
                    in_rng = in_rng & (ss64 >= 0) & (ss64 < k)
                if not bool(((~live) | in_rng).all()):
                    raise ValueError("route sorted_tok/sorted_slot out of range on routed rows")
                if ss64 is not None:
                    p_exp = (st64 * k + ss64).clamp(0, r - 1)
                    if route.get("perm") is not None:
                        p64 = _resolve_neg_conj(route["perm"]).reshape(-1).to(torch.int64)
                        if not bool(((~live) | (p64 == st64 * k + ss64)).all()):
                            raise ValueError("route perm disagrees with sorted_tok*k + sorted_slot")
                    if not bool(((~live) | (i64.index_select(0, p_exp) == r_ar)).all()):
                        raise ValueError("route sorted_tok/sorted_slot/inv are not a consistent bijection")
            if not bool(((i64 >= -1) & (i64 < r)).all()):
                raise ValueError(f"route inv must lie in [-1, {r})")
            inv_live = (i64 >= 0) & (i64 < nval)
            if bool(inv_live.any()):
                i_cl = i64.clamp(0, r - 1)
                tok_grid = (r_ar // k)
                bij_ok = st64.index_select(0, i_cl) == tok_grid
                if ss64 is not None:
                    bij_ok = bij_ok & (ss64.index_select(0, i_cl) == (r_ar % k))
                if not bool(((~inv_live) | bij_ok).all()):
                    raise ValueError("route inv disagrees with sorted_tok/sorted_slot")
    return offs_r


@torch.library.custom_op(f"{NS}::fast_expert_infer_resolved_fwd", mutates_args=())
def _fast_expert_infer_resolved_fwd_op(
    x: torch.Tensor,
    gidx: torch.Tensor,
    gate: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    act: int,
    prefer_gluon_decode: bool,
) -> torch.Tensor:
    """Opaque compiled/eager inference forward custom op (eliminates multi-GiB [R, 2F, D] Inductor gathers)."""
    x = _resolve_neg_conj(x)
    gidx = _resolve_neg_conj(gidx)
    gate = _resolve_neg_conj(gate)
    w1 = _resolve_neg_conj(w1)
    w2 = _resolve_neg_conj(w2)
    s_sym, k_sym, e_sym = _validate_expert_shapes(x, gate, w1, w2, act, idx=gidx)
    s, k, e_tot = int(s_sym), int(k_sym), int(e_sym)
    d_i, dout_i, fdim_i = int(w1.shape[2]), int(w2.shape[1]), int(w2.shape[2])
    if s == 0 or dout_i == 0:
        return torch.empty((s, dout_i), device=x.device, dtype=x.dtype)
    r = s * k
    if r == 0 or e_tot == 0:
        return torch.zeros((s, dout_i), device=x.device, dtype=x.dtype)

    w1x = _cast_expert_w_for_x(w1, x.dtype)
    w2x = _cast_expert_w_for_x(w2, x.dtype)
    i64 = gidx.to(x.device, dtype=torch.int64).reshape(s, k)

    if not _can_use_fast_bf16(x, w1x, w2x, gate):
        gidx_safe = torch.where((i64 >= 0) & (i64 < e_tot), i64, torch.full_like(i64, e_tot)).to(torch.int32).contiguous()
        _, src_f, slot_f, inv_f, offs_f = _try_counting_sort(gidx_safe, e_tot)
        out_f, _ = _sentinel_safe_exact_fwd(x, gate, w1x, w2x, src_f, slot_f, inv_f, offs_f, act, save_h=False)
        return out_f

    with torch.cuda.device(x.device), torch.amp.autocast("cuda", enabled=False):
        if (
            prefer_gluon_decode
            and s <= 256
            and w1.dtype == torch.bfloat16
            and w2.dtype == torch.bfloat16
            and gate.dtype != torch.float64
            and 64 <= d_i <= 256
            and 64 <= dout_i <= 256
            and fdim_i >= 64
            and (d_i % 16 == 0)
            and (fdim_i % 64 == 0)
            and (dout_i % 64 == 0)
        ):
            gm = _import_moe_bench_submodule("kernels.gluon_tcgen05_moe")
            if gm.is_gluon_moe_available(x.device):
                idx_gm = torch.where((i64 >= 0) & (i64 < e_tot), i64, torch.full_like(i64, -1)).to(torch.int32).contiguous()
                return gm.expert_resident_infer_fwd(
                    x, idx_gm, gate, w1, w2, act=act, route=None, active_experts=None, experts_per_group=e_tot,
                )
        xc = _contig_16b(x)
        w1c = _contig_16b(w1x)
        w2c = _contig_16b(w2x)
        idx_safe = torch.where((i64 >= 0) & (i64 < e_tot), i64, torch.full_like(i64, e_tot)).to(torch.int32).contiguous()
        _, src, _, inv, offs = _try_counting_sort(idx_safe, e_tot)
        bm = _choose_bm(r, e_tot)
        te, ts = build_fast_tile_map(offs, r, bm)
        _, a_act = _launch_fc1(xc, src, w1c, offs, te, ts, bm=bm, save_h=False, act=act)
        o = _launch_grouped_rows(
            a_act, w2c, offs, te, ts, bm=bm, stride_bk=1, stride_bn=fdim_i, n_out=dout_i, k_dim=fdim_i,
        )
        return _fast_combine_impl(o, inv, gate, s, k, x.dtype, offs)


@_fast_expert_infer_resolved_fwd_op.register_fake
def _(x, gidx, gate, w1, w2, act, prefer_gluon_decode):
    s, _k, _e = _validate_expert_shapes(x, gate, w1, w2, act, idx=gidx)
    return torch.empty((s, w2.shape[1]), device=x.device, dtype=x.dtype)


@torch.library.custom_op(f"{NS}::fast_expert_infer_alias_fwd", mutates_args=())
def _fast_expert_infer_alias_fwd_op(
    x: torch.Tensor,
    idx: torch.Tensor,
    glob1: torch.Tensor,
    has_glob1: bool,
    glob2: torch.Tensor,
    has_glob2: bool,
    active_map: torch.Tensor,
    e_sort: int,
    gate: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    act: int,
    prefer_gluon_decode: bool,
) -> torch.Tensor:
    """Resolve global-vs-compact ``idx`` storage/view aliasing & ``is_neg()`` inside an opaque runtime op (#1901 P1-1a)."""
    is_glob = (bool(has_glob1) and _aliases_route_tensor(idx, glob1)) or (
        bool(has_glob2) and _aliases_route_tensor(idx, glob2)
    )
    idx_val = _resolve_neg_conj(idx)
    s_sym, k_sym, e_sym = _validate_expert_shapes(x, gate, w1, w2, act, idx=None)
    s, k, e_tot = int(s_sym), int(k_sym), int(e_sym)
    r = s * k
    if idx_val.numel() != r:
        raise ValueError(f"Resolved expert indices numel ({idx_val.numel()}) != S*K ({r})")
    i64 = idx_val.to(x.device, dtype=torch.int64).reshape(s, k)
    if (not is_glob) and int(e_sort) >= 0:
        v_c = (i64 >= 0) & (i64 < int(e_sort))
        mapped = active_map.to(torch.int64)[i64.clamp(0, max(int(e_sort) - 1, 0))]
        gidx_i32 = torch.where(
            v_c & (mapped >= 0) & (mapped < e_tot), mapped, torch.full_like(i64, e_tot)
        ).to(torch.int32)
    else:
        gidx_i32 = torch.where((i64 >= 0) & (i64 < e_tot), i64, torch.full_like(i64, e_tot)).to(torch.int32)
    return _fast_expert_infer_resolved_fwd_op(
        x, gidx_i32.contiguous(), gate, w1, w2, act, bool(prefer_gluon_decode),
    )


@_fast_expert_infer_alias_fwd_op.register_fake
def _(x, idx, glob1, has_glob1, glob2, has_glob2, active_map, e_sort, gate, w1, w2, act, prefer_gluon_decode):
    s, k, _e = _validate_expert_shapes(x, gate, w1, w2, act, idx=None)
    if idx.numel() != s * k:
        raise ValueError(f"Resolved expert indices numel ({idx.numel()}) != S*K ({s * k})")
    return torch.empty((s, w2.shape[1]), device=x.device, dtype=x.dtype)


def _make_infer_autocast_impl(dev_type: str):
    def _ac_infer_fwd(x, gidx, gate, w1, w2, act, prefer_gluon_decode):
        with torch.amp.autocast(dev_type, enabled=False):
            return _fast_expert_infer_resolved_fwd_op(x, gidx, gate, w1, w2, act, prefer_gluon_decode)

    def _ac_infer_alias_fwd(x, idx, glob1, has_glob1, glob2, has_glob2, active_map, e_sort, gate, w1, w2, act, prefer_gluon_decode):
        with torch.amp.autocast(dev_type, enabled=False):
            return _fast_expert_infer_alias_fwd_op(
                x, idx, glob1, has_glob1, glob2, has_glob2, active_map, e_sort, gate, w1, w2, act, prefer_gluon_decode,
            )

    return _ac_infer_fwd, _ac_infer_alias_fwd


for _ac_dev, _ac_key in (("cuda", "AutocastCUDA"), ("cpu", "AutocastCPU")):
    _inf_f1, _inf_f2 = _make_infer_autocast_impl(_ac_dev)
    _AUTOCAST_LIB.impl("fast_expert_infer_resolved_fwd", _inf_f1, _ac_key)
    _AUTOCAST_LIB.impl("fast_expert_infer_alias_fwd", _inf_f2, _ac_key)


@torch.no_grad()
def fast_expert_infer_fwd(
    x: torch.Tensor,
    idx: torch.Tensor | None,
    gate: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    act: str | int = "relu2",
    *,
    route: dict[str, torch.Tensor] | None = None,
    active_experts: torch.Tensor | None = None,
    experts_per_group: int = 0,
    prefer_gluon_decode: bool = True,
    _internal_fresh_route: bool = False,
) -> torch.Tensor:
    """Zero-copy inference routed-expert FFN (Blackwell sm_103 Expert-Resident Gluon + zero-copy active_map fallback).

    - Preserves full FP32/FP64/FP16 precision and supports route-only + compact ``active_experts`` on both CPU and CUDA.
    - Out-of-range ``active_experts`` (``< 0`` or ``>= n_pg``) and out-of-range ``idx`` (``< 0`` or ``>= E``) map to
      clean zero-expert sentinels (NEVER clamped onto expert 0 or E-1).
    - For aligned CUDA BF16, runs zero-copy ``HAS_ACTIVE_MAP`` ``_launch_fc1`` + ``_launch_grouped_rows`` (or
      peer ``expert_resident_infer_fwd`` on low-batch ``S <= 256`` decode).
    """
    if isinstance(act, str):
        if act not in ACTS:
            raise ValueError(f"Unsupported activation {act!r}; expected one of {tuple(ACTS)}")
        a = ACTS[act]
    else:
        a = int(act)

    x_r = _resolve_neg_conj(x)
    idx_r = _resolve_neg_conj(idx) if idx is not None else None
    gate_r = _resolve_neg_conj(gate)
    w1_r = _resolve_neg_conj(w1)
    w2_r = _resolve_neg_conj(w2)

    s, k, e_tot = _validate_expert_shapes(x_r, gate_r, w1_r, w2_r, a, idx=idx_r)
    d = w1_r.shape[2]
    dout, fdim = w2_r.shape[1], w2_r.shape[2]
    if (isinstance(s, int) and s == 0) or (isinstance(dout, int) and dout == 0):
        return torch.empty((s, dout), device=x_r.device, dtype=x_r.dtype)
    r = s * k
    if (isinstance(r, int) and r == 0) or (isinstance(e_tot, int) and e_tot == 0):
        return torch.zeros((s, dout), device=x_r.device, dtype=x_r.dtype)

    # Resolve compact GMoE-FS active_experts mapping cleanly BEFORE CPU/CUDA dispatch (0 host syncs! #1545)
    use_active = active_experts is not None
    if use_active and active_experts is not None:
        if active_experts.device != x_r.device:
            raise ValueError(f"active_experts.device ({active_experts.device}) != x.device ({x_r.device})")
        if active_experts.is_floating_point() or active_experts.is_complex() or active_experts.dtype == torch.bool:
            raise ValueError(f"active_experts must be an integer tensor, got {active_experts.dtype}")
        if route is not None and "sort_is_compact" in route:
            use_active = bool(route["sort_is_compact"])
        elif active_experts.ndim == 3 and isinstance(active_experts.shape[0], int) and int(active_experts.shape[0]) > 1:
            raw_o = route.get("offs") if route is not None else None
            if raw_o is None and route is not None:
                raw_o = route.get("expert_offs") if route.get("expert_offs") is not None else route.get("sort_offs")
            if route is not None and (
                (route.get("sort_num_experts") is not None and int(route["sort_num_experts"]) == e_tot)
                or (isinstance(raw_o, torch.Tensor) and raw_o.ndim == 1 and raw_o.shape[0] in (e_tot, e_tot + 1))
            ):
                use_active = False
            else:
                raise ValueError(
                    f"active_experts expects [G, M] or [1, G, M] (or global-sorted route with sort_is_compact=False), "
                    f"got {tuple(active_experts.shape)}"
                )
        elif route is not None and route.get("sort_num_experts") is not None:
            if int(route["sort_num_experts"]) == e_tot and active_experts.numel() != e_tot:
                use_active = False
            elif (
                int(route["sort_num_experts"]) == e_tot
                and active_experts.numel() == e_tot
                and "compact_idx" not in route
                and "global_idx" in route
            ):
                use_active = False

    ae_sanitized: torch.Tensor | None = None
    active_map: torch.Tensor | None = None
    g_cnt = 0
    e_sort = e_tot
    n_pg = e_tot
    trusted_route = False
    offs_validated: torch.Tensor | None = None
    idx_src_untrusted: torch.Tensor | None = None
    need_map_untrusted: bool = use_active

    if use_active and active_experts is not None:
        ae_r = _resolve_neg_conj(active_experts)
        if ae_r.ndim == 3 and ae_r.shape[0] == 1:
            ae2 = ae_r[0]
        elif ae_r.ndim == 2:
            ae2 = ae_r
        else:
            raise ValueError(f"active_experts must have shape [G, M] or [1, G, M], got {tuple(ae_r.shape)}")
        g_cnt, m_cnt = int(ae2.shape[0]), int(ae2.shape[1])
        if g_cnt == 0 or m_cnt == 0:
            return torch.zeros((s, dout), device=x_r.device, dtype=x_r.dtype)
        n_pg = int(experts_per_group) if int(experts_per_group) > 0 else (int(e_tot) // g_cnt)
        if g_cnt < 0 or m_cnt < 0 or n_pg <= 0 or g_cnt * n_pg > int(e_tot):
            raise ValueError(f"Invalid active_experts geometry: shape={tuple(ae2.shape)}, n_pg={n_pg}, e_tot={e_tot}")
        e_sort = g_cnt * m_cnt
        has_sorted_infer_keys = (
            route is not None
            and route.get("sorted_tok") is not None
            and route.get("inv") is not None
            and route.get("offs") is not None
        )
        trusted_route = bool(
            has_sorted_infer_keys
            and not _is_fake_or_compiling(x_r)
            and (
                _internal_fresh_route
                or (
                    isinstance(s, int)
                    and isinstance(k, int)
                    and _is_trusted_sorted_route(
                        route,
                        s=int(s),
                        k=int(k),
                        e_sort=e_sort,
                        idx=idx,
                        active_experts=active_experts,
                        use_active=True,
                        n_pg=int(n_pg),
                    )
                )
            )
        )
        idx_src_untrusted, need_map_untrusted = (
            (None, True) if trusted_route else _resolve_untrusted_source_idx(idx, route, use_active=True)
        )
        if route is not None:
            offs_validated = _validate_infer_route_dict(
                route, s, k, r, e_sort, x_r.device, check_sorted=(trusted_route or idx_src_untrusted is None),
            )
        if _internal_fresh_route and g_cnt * int(n_pg) <= int(e_tot):
            ae_i32 = ae2 if ae2.dtype == torch.int32 else ae2.to(torch.int32)
            ae_sanitized = ae_i32.unsqueeze(0).contiguous() if ae_r.ndim == 3 else ae_i32.contiguous()
            goff_i32 = (torch.arange(g_cnt, device=x_r.device, dtype=torch.int32) * int(n_pg)).view(g_cnt, 1)
            active_map = (ae_i32 + goff_i32).reshape(g_cnt * m_cnt).contiguous()
        else:
            ae64 = ae2.to(torch.int64)
            goff = (torch.arange(g_cnt, device=x_r.device, dtype=torch.int64) * int(n_pg)).view(g_cnt, 1)
            ae_glob64 = ae64 + goff
            ae_valid = (ae64 >= 0) & (ae64 < n_pg) & (ae_glob64 >= 0) & (ae_glob64 < int(e_tot))
            # Out-of-range active_experts map to -1 sentinel on BOTH trusted & untrusted external routes (#1545, #1901 P0)!
            ae_i32 = torch.where(ae_valid, ae64, torch.full_like(ae64, -1)).to(torch.int32)
            ae_sanitized = ae_i32.unsqueeze(0).contiguous() if ae_r.ndim == 3 else ae_i32.contiguous()
            active_map = (
                torch.where(ae_valid, ae_glob64, torch.full_like(ae_glob64, -1))
                .reshape(g_cnt * m_cnt)
                .to(torch.int32)
                .contiguous()
            )
    else:
        has_sorted_infer_keys = (
            route is not None
            and route.get("sorted_tok") is not None
            and route.get("inv") is not None
            and route.get("offs") is not None
        )
        trusted_route = bool(
            has_sorted_infer_keys
            and not _is_fake_or_compiling(x_r)
            and (
                _internal_fresh_route
                or (
                    isinstance(s, int)
                    and isinstance(k, int)
                    and isinstance(e_tot, int)
                    and _is_trusted_sorted_route(
                        route, s=int(s), k=int(k), e_sort=int(e_tot), idx=idx, use_active=False,
                    )
                )
            )
        )
        idx_src_untrusted, need_map_untrusted = (
            (None, False) if trusted_route else _resolve_untrusted_source_idx(idx, route, use_active=False)
        )
        if route is not None:
            offs_validated = _validate_infer_route_dict(
                route, s, k, r, e_tot, x_r.device, check_sorted=(trusted_route or idx_src_untrusted is None),
            )

    # Compiled / FakeTensor path: resolve [S, K] global expert indices via elementwise ops + opaque custom op (#1716 #2c)!
    if _is_fake_or_compiling(x_r):
        dev_type = x_r.device.type
        ac_ctx = torch.amp.autocast(dev_type, enabled=False) if dev_type in ("cuda", "cpu") else _nullcontext()
        with ac_ctx:
            if (
                use_active
                and active_map is not None
                and idx is not None
                and route is not None
                and (route.get("global_idx") is not None or route.get("flat_idx") is not None)
            ):
                g1_raw = route.get("global_idx")
                g2_raw = route.get("flat_idx")
                empty_i = x_r.new_empty((0,), dtype=torch.int32)
                return _fast_expert_infer_alias_fwd_op(
                    x_r,
                    idx,
                    g1_raw if isinstance(g1_raw, torch.Tensor) else empty_i,
                    isinstance(g1_raw, torch.Tensor),
                    g2_raw if isinstance(g2_raw, torch.Tensor) else empty_i,
                    isinstance(g2_raw, torch.Tensor),
                    active_map,
                    int(e_sort),
                    gate_r,
                    w1_r,
                    w2_r,
                    a,
                    bool(prefer_gluon_decode),
                )
            idx_raw_c = idx_src_untrusted
            need_map_c = need_map_untrusted
            if idx_raw_c is None and route is not None:
                idx_raw_c = _reconstruct_idx_from_route(route, s, k, e_sort, x_r.device)
                need_map_c = use_active
            if idx_raw_c is None:
                raise ValueError("fast_expert_infer_fwd requires idx or route metadata")
            idx_raw_c = _resolve_neg_conj(idx_raw_c)
            if idx_raw_c.numel() != r:
                raise ValueError(f"Resolved expert indices numel ({idx_raw_c.numel()}) != S*K ({r})")
            i64_c = idx_raw_c.to(x_r.device, dtype=torch.int64).reshape(s, k)
            if need_map_c and active_map is not None:
                v_c = (i64_c >= 0) & (i64_c < e_sort)
                mapped = active_map.to(torch.int64)[i64_c.clamp(0, max(int(e_sort) - 1, 0))]
                gidx_i32 = torch.where(v_c & (mapped >= 0) & (mapped < e_tot), mapped, torch.full_like(i64_c, int(e_tot))).to(torch.int32)
            else:
                gidx_i32 = torch.where((i64_c >= 0) & (i64_c < e_tot), i64_c, torch.full_like(i64_c, int(e_tot))).to(torch.int32)
            return _fast_expert_infer_resolved_fwd_op(
                x_r, gidx_i32.contiguous(), gate_r, w1_r, w2_r, a, bool(prefer_gluon_decode),
            )

    w1x = _cast_expert_w_for_x(w1_r, x_r.dtype)
    w2x = _cast_expert_w_for_x(w2_r, x_r.dtype)

    # Exact precision-preserving path for CPU, FP32/FP64/FP16 CUDA, and unaligned BF16 dims (#1545)
    if not _can_use_fast_bf16(x_r, w1x, w2x, gate_r):
        dev_type = x_r.device.type
        ac_ctx = torch.amp.autocast(dev_type, enabled=False) if dev_type in ("cuda", "cpu") else _nullcontext()
        with ac_ctx:
            if trusted_route and route is not None and not use_active:
                src_t = _resolve_neg_conj(route["sorted_tok"]).reshape(-1).contiguous()
                slot_t = _resolve_neg_conj(route["sorted_slot"]).reshape(-1).contiguous()
                inv_t = _resolve_neg_conj(route["inv"]).reshape(-1).contiguous()
                offs_t = _resolve_neg_conj(route["offs"]).reshape(-1).contiguous()
                out_t, _ = _sentinel_safe_exact_fwd(x_r, gate_r, w1x, w2x, src_t, slot_t, inv_t, offs_t, a, save_h=False)
                return out_t
            if trusted_route and route is not None and use_active:
                idx_raw, need_map = _resolve_untrusted_source_idx(idx, route, use_active=True)
            else:
                idx_raw, need_map = idx_src_untrusted, need_map_untrusted
            if idx_raw is None and route is not None:
                idx_raw = _reconstruct_idx_from_route(route, int(s), int(k), int(e_sort), x_r.device)
                need_map = use_active
            if idx_raw is None:
                raise ValueError("fast_expert_infer_fwd requires idx or route metadata")
            idx_raw = _resolve_neg_conj(idx_raw)
            if idx_raw.numel() != r:
                raise ValueError(f"Resolved expert indices numel ({idx_raw.numel()}) != S*K ({r})")
            i64 = idx_raw.to(x_r.device, dtype=torch.int64).reshape(s, k)
            if need_map and active_map is not None:
                v_c = (i64 >= 0) & (i64 < e_sort)
                mapped = active_map.to(torch.int64)[i64.clamp(0, max(int(e_sort) - 1, 0))]
                gidx64 = torch.where(v_c & (mapped >= 0) & (mapped < e_tot), mapped, torch.full_like(i64, int(e_tot)))
            else:
                gidx64 = torch.where((i64 >= 0) & (i64 < e_tot), i64, torch.full_like(i64, int(e_tot)))
            _, src_f, slot_f, inv_f, offs_f = _try_counting_sort(gidx64.to(torch.int32).contiguous(), int(e_tot))
            out_f, _ = _sentinel_safe_exact_fwd(x_r, gate_r, w1x, w2x, src_f, slot_f, inv_f, offs_f, a, save_h=False)
            return out_f

    s_i, k_i, e_tot_i, e_sort_i = int(s), int(k), int(e_tot), int(e_sort)
    d_i, dout_i, fdim_i = int(d), int(dout), int(fdim)
    r_i = s_i * k_i
    with torch.cuda.device(x_r.device), torch.amp.autocast("cuda", enabled=False):
        # Single-launch Expert-Resident Gluon path ONLY for low-batch decode (S <= 256, non-compact, trusted/unsorted).
        if (
            prefer_gluon_decode
            and s_i <= 256
            and not use_active
            and active_experts is None
            and w1_r.dtype == torch.bfloat16
            and w2_r.dtype == torch.bfloat16
            and gate_r.dtype != torch.float64
            and 64 <= d_i <= 256
            and 64 <= dout_i <= 256
            and fdim_i >= 64
            and (d_i % 16 == 0)
            and (fdim_i % 64 == 0)
            and (dout_i % 64 == 0)
            and (trusted_route or idx_src_untrusted is not None)
        ):
            gm = _import_moe_bench_submodule("kernels.gluon_tcgen05_moe")
            if gm.is_gluon_moe_available(x_r.device):
                idx_gm: torch.Tensor | None = None
                if not trusted_route:
                    assert idx_src_untrusted is not None
                    src_u = _resolve_neg_conj(idx_src_untrusted)
                    if src_u.numel() != r_i:
                        raise ValueError(f"Resolved expert indices numel ({src_u.numel()}) != S*K ({r_i})")
                    i64 = src_u.reshape(s_i, k_i).to(torch.int64)
                    idx_gm = torch.where((i64 >= 0) & (i64 < e_tot_i), i64, torch.full_like(i64, -1)).to(torch.int32).contiguous()
                return gm.expert_resident_infer_fwd(
                    x_r, idx_gm, gate_r, w1_r, w2_r, act=a,
                    route=route if trusted_route else None,
                    active_experts=ae_sanitized, experts_per_group=int(n_pg),
                )

        xc = _contig_16b(x_r)
        w1c = _contig_16b(w1x)
        w2c = _contig_16b(w2x)

        ss_san: torch.Tensor | None = None
        if trusted_route and route is not None:
            src = _resolve_neg_conj(route["sorted_tok"]).reshape(-1).contiguous()
            inv = _resolve_neg_conj(route["inv"]).reshape(-1).contiguous()
            offs = _resolve_neg_conj(route["offs"]).reshape(-1).contiguous()
            if "sorted_slot" in route and route["sorted_slot"] is not None:
                ss_san = _resolve_neg_conj(route["sorted_slot"]).reshape(-1).contiguous()
            if active_map is not None and e_sort_i > 0 and not (_internal_fresh_route and g_cnt * int(n_pg) <= int(e_tot)):
                inv64_t = inv.to(torch.int64)
                offs64_t = offs.to(torch.int64)
                e_of_inv_t = torch.searchsorted(offs64_t, inv64_t.clamp(0, max(r_i - 1, 0)), right=True)
                am_inv_ok_t = active_map[e_of_inv_t.clamp(0, max(e_sort_i - 1, 0))] >= 0
                inv = torch.where(
                    (inv64_t >= 0) & (e_of_inv_t < e_sort_i) & am_inv_ok_t,
                    inv64_t,
                    torch.full_like(inv64_t, -1),
                ).to(torch.int32).contiguous()
        elif idx_src_untrusted is not None:
            # Untrusted route alongside source indices -> ALWAYS rebuild from source IDs (#1716 #1)!
            src_u = _resolve_neg_conj(idx_src_untrusted)
            if src_u.numel() != r_i:
                raise ValueError(f"Resolved expert indices numel ({src_u.numel()}) != S*K ({r_i})")
            i64 = src_u.reshape(s_i, k_i).to(x_r.device, dtype=torch.int64)
            if need_map_untrusted and active_map is not None and e_sort_i > 0:
                # Invalidate compact slots mapped to -1 BEFORE sorting so 0 * Inf/NaN gate -> exact 0.0 (#1635 P1 #2c)!
                v_c = (i64 >= 0) & (i64 < e_sort_i)
                am_ok = active_map[i64.clamp(0, max(e_sort_i - 1, 0))] >= 0
                idx_safe = torch.where(v_c & am_ok, i64, torch.full_like(i64, e_sort_i)).to(torch.int32).contiguous()
                _, src, _, inv, offs = _try_counting_sort(idx_safe, e_sort_i)
            elif (not need_map_untrusted) and active_map is not None:
                # Global idx provided alongside untrusted compact route -> dispatch directly over global experts!
                active_map = None
                e_sort_i = e_tot_i
                v_g = (i64 >= 0) & (i64 < e_tot_i)
                idx_safe = torch.where(v_g, i64, torch.full_like(i64, e_tot_i)).to(torch.int32).contiguous()
                _, src, _, inv, offs = _try_counting_sort(idx_safe, e_tot_i)
            else:
                v_c = (i64 >= 0) & (i64 < e_sort_i)
                idx_safe = torch.where(v_c, i64, torch.full_like(i64, e_sort_i)).to(torch.int32).contiguous()
                _, src, _, inv, offs = _try_counting_sort(idx_safe, e_sort_i)
        elif (
            route is not None
            and route.get("sorted_tok") is not None
            and (route.get("inv") is not None or route.get("sorted_slot") is not None)
            and offs_validated is not None
        ):
            # Sorted-only manual route dict (no source idx): canonicalize 64-bit bounds + bijection!
            _p_c, src, ss_c, inv_c, offs = _canonicalize_presorted_meta(
                route.get("perm"),
                route["sorted_tok"],
                route.get("sorted_slot"),
                offs_validated,
                s_i,
                k_i,
                r_i,
                inv=route.get("inv"),
            )
            ss_san = ss_c
            if active_map is not None and e_sort_i > 0:
                inv64 = inv_c.to(torch.int64)
                offs64 = offs.to(torch.int64)
                e_of_inv = torch.searchsorted(offs64, inv64.clamp(0, max(r_i - 1, 0)), right=True)
                am_inv_ok = active_map[e_of_inv.clamp(0, max(e_sort_i - 1, 0))] >= 0
                inv = torch.where((inv64 >= 0) & (e_of_inv < e_sort_i) & am_inv_ok, inv64, torch.full_like(inv64, -1)).to(torch.int32).contiguous()
            else:
                inv = inv_c
        elif (
            route is not None
            and route.get("inv") is not None
            and offs_validated is not None
        ):
            # inv + offs route-only dict (no sorted_tok): derive unique (src, slot, inv) on device (#1901 P1-1c(i))!
            offs = _sanitize_offs_i32(offs_validated, r_i)
            nval64 = offs[-1].to(torch.int64) if e_sort_i > 0 else torch.zeros((), device=x_r.device, dtype=torch.int64)
            inv64_raw = _resolve_neg_conj(route["inv"]).reshape(-1).to(torch.int64)
            r_idx = torch.arange(r_i, device=x_r.device, dtype=torch.int64)
            valid_inv = (inv64_raw >= 0) & (inv64_raw < nval64) & (inv64_raw < r_i)
            pos = torch.where(valid_inv, inv64_raw, torch.full_like(r_idx, r_i))
            owner_buf = torch.full((r_i + 1,), -1, device=x_r.device, dtype=torch.int64).scatter(0, pos, r_idx)
            uniq = valid_inv & (owner_buf.gather(0, pos) == r_idx)
            pos_uniq = torch.where(uniq, inv64_raw, torch.full_like(r_idx, r_i))
            st_buf = torch.full((r_i + 1,), -1, device=x_r.device, dtype=torch.int32).scatter(0, pos_uniq, (r_idx // k_i).to(torch.int32))
            ss_buf = torch.full((r_i + 1,), -1, device=x_r.device, dtype=torch.int32).scatter(0, pos_uniq, (r_idx % k_i).to(torch.int32))
            src = st_buf[:r_i].contiguous()
            ss_san = ss_buf[:r_i].contiguous()
            inv_c = torch.where(uniq, inv64_raw, torch.full_like(inv64_raw, -1)).to(torch.int32).contiguous()
            if active_map is not None and e_sort_i > 0:
                inv64 = inv_c.to(torch.int64)
                offs64 = offs.to(torch.int64)
                e_of_inv = torch.searchsorted(offs64, inv64.clamp(0, max(r_i - 1, 0)), right=True)
                am_inv_ok = active_map[e_of_inv.clamp(0, max(e_sort_i - 1, 0))] >= 0
                inv = torch.where((inv64 >= 0) & (e_of_inv < e_sort_i) & am_inv_ok, inv64, torch.full_like(inv64, -1)).to(torch.int32).contiguous()
            else:
                inv = inv_c
        else:
            raise ValueError("fast_expert_infer_fwd requires idx when sorted route metadata is not provided")

        # Zero-copy 1x-compute FC1 + FC2 via active_map indirection (eliminates BOTH 448 MiB weight gather copy AND 4x FC1 recompute!)
        bm = _choose_bm(r_i, e_sort_i)
        te, ts = build_fast_tile_map(offs, r_i, bm)
        _, a_act = _launch_fc1(
            xc, src, w1c, offs, te, ts, bm=bm, save_h=False, act=a,
            active_map=active_map, am_checked=True, offs_checked=trusted_route,
        )
        if active_map is None and bm == 128 and trusted_route and ss_san is not None:
            try:
                gm = _import_moe_bench_submodule("kernels.gluon_tcgen05_moe")
                if gm.is_gluon_moe_available(xc.device):
                    tm_gm = gm.gluon_build_tile_map(offs, r_i, 128)
                    return gm.gluon_fc2_combine_fwd(
                        a_act, w2c, offs, src, ss_san, inv, gate_r, s_i, k_i,
                        tile_map=tm_gm, mode="tma_combine",
                    ).to(x_r.dtype).contiguous()
            except Exception:
                pass
        o = _launch_grouped_rows(
            a_act, w2c, offs, te, ts, bm=bm, stride_bk=1, stride_bn=fdim_i, n_out=dout_i, k_dim=fdim_i,
            active_map=active_map, am_checked=True, offs_checked=trusted_route,
        )
        return _fast_combine_impl(o, inv, gate_r, s_i, k_i, x_r.dtype, offs, offs_checked=trusted_route)


__all__ = [
    "ACTS",
    "ACT_RELU2",
    "ACT_SWIGLU",
    "NS",
    "build_fast_tile_map",
    "clear_expert_ops_caches",
    "fast_combine",
    "fast_expert_ffn",
    "fast_expert_infer_fwd",
    "get_expert_ops_compiled_kernels",
]
